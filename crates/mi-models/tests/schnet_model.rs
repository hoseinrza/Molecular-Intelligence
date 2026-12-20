//! SchNet model tests: configuration, deterministic initialization and
//! parameter snapshots, forward shapes, edge-less batches, end-to-end
//! gradients (every parameter, embedding accumulation, multi-block flow),
//! a finite-difference gradient check, invariance (translation, rotation,
//! atom permutation, edge ordering), molecule/batch isolation, edge
//! consistency, and a minimal training smoke test through the shared
//! optimizer and `train_batches` loop.
use mi_chemistry::{Atom, ChemicalElement, Molecule, Position};
use mi_featurization::schnet::{cutoff_graph, pack_graphs};
use mi_models::{
    ModelError, ParameterUpdate, SchNet, SchNetBatch, SchNetConfig, SchNetHostBatch, Trainable,
};
use mi_tensor::operations::{div, mul, sub, sum_all};
use mi_tensor::{Cpu, Device, Gradients, Tensor};
use mi_training::{LrSchedule, Optimizer, Sgd, TrainConfig, train_batches};

/// Cutoff used by the tiny test models (Ångström).
const CUTOFF: f64 = 1.5;

fn element(symbol: &str) -> ChemicalElement {
    ChemicalElement::from_symbol(symbol).unwrap()
}

fn placed(symbol: &str, x: f64, y: f64, z: f64) -> Atom {
    Atom::new(element(symbol)).with_position(Position::new(x, y, z).unwrap())
}

fn water() -> Molecule {
    let mut molecule = Molecule::new().with_name("water");
    molecule.add_atom(placed("O", 0.0, 0.0, 0.0));
    molecule.add_atom(placed("H", 0.0, 0.7572, 0.0));
    molecule.add_atom(placed("H", 0.0, -0.7572, 0.0));
    molecule
}

/// Tetrahedral methane: C–H = 1.0 Å, H–H ≈ 1.633 Å.
fn methane() -> Molecule {
    let mut molecule = Molecule::new().with_name("methane");
    let s = 1.0 / 3.0_f64.sqrt();
    molecule.add_atom(placed("C", 0.0, 0.0, 0.0));
    for (x, y, z) in [(s, s, s), (s, -s, -s), (-s, s, -s), (-s, -s, s)] {
        molecule.add_atom(placed("H", x, y, z));
    }
    molecule
}

fn helium() -> Molecule {
    let mut molecule = Molecule::new().with_name("helium");
    molecule.add_atom(placed("He", 0.0, 0.0, 0.0));
    molecule
}

fn neon() -> Molecule {
    let mut molecule = Molecule::new().with_name("neon");
    molecule.add_atom(placed("Ne", 0.0, 0.0, 0.0));
    molecule
}

/// Packs molecules into the model's host batch at `cutoff`.
fn host_from(molecules: &[Molecule], cutoff: f64) -> SchNetHostBatch {
    let graphs: Vec<_> = molecules
        .iter()
        .map(|molecule| cutoff_graph(molecule, cutoff).unwrap())
        .collect();
    let packed = pack_graphs(&graphs);
    SchNetHostBatch {
        atomic_numbers: packed.atomic_numbers,
        edge_src: packed.edge_src,
        edge_dst: packed.edge_dst,
        distances: packed.distances,
        batch_index: packed.batch_index,
        num_molecules: packed.num_molecules,
    }
}

/// Builds a batch from a host batch with deterministic finite targets and
/// an all-ones mask.
fn batch_from_host(host: &SchNetHostBatch, target_width: usize, device: &Device) -> SchNetBatch {
    let count = host.num_molecules * target_width;
    let values: Vec<f32> = (0..count)
        .map(|index| ((index % 5) as f32 - 2.0) * 0.3 + 0.2)
        .collect();
    let mask = vec![1.0; count];
    SchNetBatch::from_host(host, values, mask, target_width, device).unwrap()
}

fn batch_for(
    molecules: &[Molecule],
    cutoff: f64,
    target_width: usize,
    device: &Device,
) -> SchNetBatch {
    batch_from_host(&host_from(molecules, cutoff), target_width, device)
}

/// A small config with filter width different from the hidden width, so
/// tests exercise the filter-space projections.
fn tiny_config(num_interactions: usize) -> SchNetConfig {
    SchNetConfig {
        num_atom_embeddings: 119,
        hidden_channels: 4,
        num_interactions,
        num_gaussians: 5,
        cutoff: CUTOFF as f32,
        num_filters: 3,
        num_targets: 2,
    }
}

/// Expected parameter shapes in the documented snapshot order.
fn expected_parameter_shapes(config: &SchNetConfig) -> Vec<Vec<usize>> {
    let f = config.hidden_channels;
    let filters = config.num_filters;
    let r = config.num_gaussians;
    let t = config.num_targets;
    let mut shapes = vec![vec![config.num_atom_embeddings, f]];
    for _ in 0..config.num_interactions {
        shapes.push(vec![f, f]); // input_transform.weight
        shapes.push(vec![f, filters]); // cfconv.input.weight
        shapes.push(vec![r, filters]); // cfconv.filter.0.weight
        shapes.push(vec![1, filters]); // cfconv.filter.0.bias
        shapes.push(vec![filters, filters]); // cfconv.filter.2.weight
        shapes.push(vec![filters, f]); // cfconv.output.weight
        shapes.push(vec![f, f]); // output_transform.weight
        shapes.push(vec![1, f]); // output_transform.bias
    }
    shapes.push(vec![f, f]); // readout.0.weight
    shapes.push(vec![1, f]); // readout.0.bias
    shapes.push(vec![f, f]); // readout.2.weight
    shapes.push(vec![1, f]); // readout.2.bias
    shapes.push(vec![f, t]); // readout.4.weight
    shapes.push(vec![1, t]); // readout.4.bias
    shapes
}

fn masked_mse(prediction: &Tensor<2>, batch: &SchNetBatch) -> Tensor<1> {
    let difference = sub(prediction, batch.values()).unwrap();
    let squared = mul(&difference, &difference).unwrap();
    let masked = mul(&squared, batch.mask()).unwrap();
    let numerator = sum_all(&masked).unwrap();
    let denominator = sum_all(batch.mask()).unwrap();
    div(&numerator, &denominator).unwrap()
}

/// Runs `update_with` with an identity updater while capturing each
/// parameter's gradient into a slot indexed by the stable parameter
/// index. Parameters absent from `gradients` (for example the filter
/// weights on an edge-less batch) stay `None`.
fn capture_gradients(
    model: &mut SchNet,
    gradients: &Gradients,
    parameter_count: usize,
) -> Vec<Option<Vec<f32>>> {
    let mut captured = vec![None; parameter_count];
    model
        .update_with(gradients, |index, parameter, gradient| {
            assert!(
                index < parameter_count,
                "parameter index {index} exceeds the declared count {parameter_count}"
            );
            captured[index] = Some(gradient.to_vec()?);
            Ok(parameter.clone())
        })
        .unwrap();
    captured
}

fn assert_vec_close(actual: &[f32], expected: &[f32], tolerance: f32, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance + tolerance * e.abs(),
            "{context}: element {index}: actual {a} versus expected {e}"
        );
    }
}

fn assert_embedding_grad_rows(grad: &[f32], width: usize, present: &[usize]) {
    assert_eq!(grad.len(), 119 * width);
    for row in 0..119 {
        let slice = &grad[row * width..(row + 1) * width];
        if present.contains(&row) {
            assert!(
                slice.iter().any(|g| g.abs() > 0.0),
                "atomic number {row} should receive gradient"
            );
        } else {
            assert!(
                slice.iter().all(|&g| g == 0.0),
                "atomic number {row} is absent from the batch but got gradient"
            );
        }
    }
}

#[test]
fn config_defaults_and_validation() {
    let defaults = SchNetConfig::default();
    assert_eq!(defaults.num_atom_embeddings, 119);
    assert_eq!(defaults.hidden_channels, 128);
    assert_eq!(defaults.num_interactions, 6);
    assert_eq!(defaults.num_gaussians, 50);
    assert_eq!(defaults.cutoff, 5.0);
    assert_eq!(defaults.num_filters, 128);
    assert_eq!(defaults.num_targets, 3);
    defaults.validate().unwrap();

    let device = Cpu::inference();
    let cases: Vec<(&str, SchNetConfig)> = vec![
        ("embedding rows below 119", {
            let mut config = defaults.clone();
            config.num_atom_embeddings = 118;
            config
        }),
        ("zero hidden channels", {
            let mut config = defaults.clone();
            config.hidden_channels = 0;
            config
        }),
        ("zero interactions", {
            let mut config = defaults.clone();
            config.num_interactions = 0;
            config
        }),
        ("zero gaussians", {
            let mut config = defaults.clone();
            config.num_gaussians = 0;
            config
        }),
        ("zero filters", {
            let mut config = defaults.clone();
            config.num_filters = 0;
            config
        }),
        ("zero targets", {
            let mut config = defaults.clone();
            config.num_targets = 0;
            config
        }),
        ("zero cutoff", {
            let mut config = defaults.clone();
            config.cutoff = 0.0;
            config
        }),
        ("negative cutoff", {
            let mut config = defaults.clone();
            config.cutoff = -1.0;
            config
        }),
        ("NaN cutoff", {
            let mut config = defaults.clone();
            config.cutoff = f32::NAN;
            config
        }),
        ("infinite cutoff", {
            let mut config = defaults.clone();
            config.cutoff = f32::INFINITY;
            config
        }),
    ];
    for (name, config) in cases {
        assert!(
            matches!(config.validate(), Err(ModelError::InvalidConfig { .. })),
            "{name}: validate should reject"
        );
        assert!(
            matches!(
                SchNet::new(config, &device),
                Err(ModelError::InvalidConfig { .. })
            ),
            "{name}: constructor should reject"
        );
    }
}

#[test]
fn initialization_is_deterministic_and_snapshots_round_trip() {
    let config = tiny_config(2);
    let training_device = Cpu::training();
    let inference_device = Cpu::inference();

    let first = SchNet::new_with_seed(config.clone(), &training_device, 42).unwrap();
    let second = SchNet::new_with_seed(config.clone(), &training_device, 42).unwrap();
    let different = SchNet::new_with_seed(config.clone(), &training_device, 43).unwrap();
    let values = first.parameter_values().unwrap();
    assert_eq!(values, second.parameter_values().unwrap());
    assert_ne!(values, different.parameter_values().unwrap());

    // `new` is `new_with_seed(..., 0)`.
    let default_seeded = SchNet::new(config.clone(), &training_device).unwrap();
    assert_eq!(
        default_seeded.parameter_values().unwrap(),
        SchNet::new_with_seed(config.clone(), &training_device, 0)
            .unwrap()
            .parameter_values()
            .unwrap()
    );

    // Parameter count and shapes follow the documented layout.
    let shapes = expected_parameter_shapes(&config);
    assert_eq!(shapes.len(), 1 + 8 * 2 + 6);
    assert_eq!(values.len(), shapes.len());
    for (index, (tensor, shape)) in values.iter().zip(&shapes).enumerate() {
        assert_eq!(
            tensor.len(),
            shape.iter().product::<usize>(),
            "parameter {index} has the wrong number of values"
        );
        assert!(tensor.iter().all(|v| v.is_finite()));
    }

    // Snapshot round trip: same parameters, same predictions.
    let rebuilt =
        SchNet::with_parameters(config.clone(), values.clone(), &inference_device).unwrap();
    assert_eq!(rebuilt.parameter_values().unwrap(), values);
    let batch = batch_for(
        &[water(), methane()],
        CUTOFF,
        config.num_targets,
        &training_device,
    );
    let original_prediction = first.forward(&batch).unwrap().to_vec().unwrap();
    let inference_batch = batch_for(
        &[water(), methane()],
        CUTOFF,
        config.num_targets,
        &inference_device,
    );
    let rebuilt_prediction = rebuilt.forward(&inference_batch).unwrap().to_vec().unwrap();
    assert_vec_close(
        &rebuilt_prediction,
        &original_prediction,
        1e-6,
        "snapshot round trip",
    );

    // Malformed snapshots are rejected with a typed error.
    assert!(matches!(
        SchNet::with_parameters(
            config.clone(),
            values[..values.len() - 1].to_vec(),
            &inference_device
        ),
        Err(ModelError::InvalidConfig { .. })
    ));
    let mut extra = values.clone();
    extra.push(vec![0.0; 4]);
    assert!(matches!(
        SchNet::with_parameters(config.clone(), extra, &inference_device),
        Err(ModelError::InvalidConfig { .. })
    ));
    let mut wrong_length = values.clone();
    wrong_length[0].pop();
    assert!(matches!(
        SchNet::with_parameters(config.clone(), wrong_length, &inference_device),
        Err(ModelError::InvalidConfig { .. })
    ));

    // Forward rejects a batch whose target width differs from num_targets.
    let wrong_width = batch_for(&[water()], CUTOFF, config.num_targets + 1, &training_device);
    assert!(matches!(
        first.forward(&wrong_width),
        Err(ModelError::InvalidConfig { .. })
    ));
}

#[test]
fn forward_produces_finite_predictions_for_config_variants() {
    let device = Cpu::training();
    let mut variants = vec![tiny_config(1), tiny_config(3)];
    // Filter width equal to the hidden width, and the single-Gaussian path.
    let mut equal_width = tiny_config(2);
    equal_width.num_filters = equal_width.hidden_channels;
    variants.push(equal_width);
    let mut single_gaussian = tiny_config(1);
    single_gaussian.num_gaussians = 1;
    variants.push(single_gaussian);

    for config in variants {
        let model = SchNet::new_with_seed(config.clone(), &device, 3).unwrap();
        let batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
        let prediction = model.forward(&batch).unwrap();
        assert_eq!(
            prediction.shape().dims(),
            &[2, config.num_targets],
            "config {config:?}"
        );
        assert!(prediction.to_vec().unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn edgeless_batches_still_produce_predictions_and_gradients() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let width = config.num_targets;
    let model_seed = 5;
    let mut model = SchNet::new_with_seed(config.clone(), &device, model_seed).unwrap();

    // Two isolated single-atom molecules: no neighbor pairs at all.
    let host = host_from(&[helium(), neon()], CUTOFF);
    assert!(host.edge_src.is_empty());
    let batch = batch_from_host(&host, width, &device);
    assert!(batch.edges().is_none());

    let prediction = model.forward(&batch).unwrap();
    assert_eq!(prediction.shape().dims(), &[2, width]);
    assert!(prediction.to_vec().unwrap().iter().all(|v| v.is_finite()));

    let loss = masked_mse(&prediction, &batch);
    let loss_value = loss.item().unwrap();
    assert!(loss_value.is_finite(), "loss is not finite: {loss_value}");
    let gradients = loss.backward().unwrap();
    let captured = capture_gradients(&mut model, &gradients, 1 + 8 * 2 + 6);
    assert_eq!(captured.len(), 1 + 8 * 2 + 6);

    // Only helium (2) and neon (10) are present in the batch.
    let embedding_grad = captured[0].as_ref().expect("embedding gradient missing");
    assert_embedding_grad_rows(embedding_grad, config.hidden_channels, &[2, 10]);

    // The readout path and the output-transform biases still act on the
    // atoms, so their gradients must be present and finite.
    for (index, grad) in captured.iter().enumerate() {
        if let Some(grad) = grad {
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "parameter {index} has a non-finite gradient"
            );
        }
    }
    let readout_start = 1 + 8 * config.num_interactions;
    for (offset, name) in [
        "readout.0.weight",
        "readout.0.bias",
        "readout.2.weight",
        "readout.2.bias",
        "readout.4.weight",
        "readout.4.bias",
    ]
    .iter()
    .enumerate()
    {
        let grad = captured[readout_start + offset]
            .as_ref()
            .unwrap_or_else(|| panic!("{name} received no gradient on an edge-less batch"));
        assert!(
            grad.iter().any(|g| g.abs() > 0.0),
            "{name} gradient is identically zero"
        );
    }
}

#[test]
fn all_parameters_receive_finite_nonzero_gradients_across_blocks() {
    let device = Cpu::training();
    let config = tiny_config(3);
    let mut model = SchNet::new_with_seed(config.clone(), &device, 11).unwrap();
    let batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);

    let prediction = model.forward(&batch).unwrap();
    assert_eq!(prediction.shape().dims(), &[2, config.num_targets]);
    let loss = masked_mse(&prediction, &batch);
    let loss_value = loss.item().unwrap();
    assert!(loss_value.is_finite(), "loss is not finite: {loss_value}");
    assert!(
        loss_value > 0.0,
        "loss should be positive at initialization"
    );

    let gradients = loss.backward().unwrap();
    let shapes = expected_parameter_shapes(&config);
    let captured = capture_gradients(&mut model, &gradients, shapes.len());
    assert_eq!(captured.len(), shapes.len());
    assert_eq!(captured.len(), 1 + 8 * 3 + 6);

    for (index, (grad, shape)) in captured.iter().zip(&shapes).enumerate() {
        let grad = grad
            .as_ref()
            .unwrap_or_else(|| panic!("parameter {index} received no gradient"));
        assert_eq!(grad.len(), shape.iter().product::<usize>());
        assert!(
            grad.iter().all(|g| g.is_finite()),
            "parameter {index} has a non-finite gradient"
        );
        assert!(
            grad.iter().any(|g| g.abs() > 0.0),
            "parameter {index} gradient is identically zero"
        );
    }
}

#[test]
fn embedding_gradients_cover_only_present_atomic_numbers() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let mut model = SchNet::new_with_seed(config.clone(), &device, 53).unwrap();
    // Water + methane: atomic numbers 1 (H), 6 (C), 8 (O).
    let batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
    let prediction = model.forward(&batch).unwrap();
    let loss = masked_mse(&prediction, &batch);
    let gradients = loss.backward().unwrap();
    let captured = capture_gradients(&mut model, &gradients, 1 + 8 * 2 + 6);
    let embedding_grad = captured[0].as_ref().expect("embedding gradient missing");
    assert_embedding_grad_rows(embedding_grad, config.hidden_channels, &[1, 6, 8]);
}

#[test]
fn finite_difference_matches_autodiff_for_the_largest_gradient_component() {
    let train_device = Cpu::training();
    let config = tiny_config(2);
    let mut model = SchNet::new_with_seed(config.clone(), &train_device, 41).unwrap();
    let batch = batch_for(
        &[water(), methane()],
        CUTOFF,
        config.num_targets,
        &train_device,
    );
    let values = model.parameter_values().unwrap();
    let prediction = model.forward(&batch).unwrap();
    let loss = masked_mse(&prediction, &batch);
    let gradients = loss.backward().unwrap();
    let captured = capture_gradients(&mut model, &gradients, 1 + 8 * 2 + 6);

    let mut best: Option<(usize, usize, f32)> = None;
    for (parameter_index, grad) in captured.iter().enumerate() {
        let grad = grad.as_ref().expect("all parameters receive gradients");
        for (flat_index, &component) in grad.iter().enumerate() {
            if best.is_none_or(|(_, _, current)| component.abs() > current.abs()) {
                best = Some((parameter_index, flat_index, component));
            }
        }
    }
    let (parameter_index, flat_index, analytic) = best.expect("no gradient components");
    assert!(
        analytic.abs() > 1e-4,
        "largest gradient component too small: {analytic}"
    );

    let step = 1e-2f32;
    let loss_at = |perturbed: &[Vec<f32>]| -> f32 {
        let device = Cpu::inference();
        let model = SchNet::with_parameters(config.clone(), perturbed.to_vec(), &device).unwrap();
        let batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
        let prediction = model.forward(&batch).unwrap();
        masked_mse(&prediction, &batch).item().unwrap()
    };
    let mut plus = values.clone();
    plus[parameter_index][flat_index] += step;
    let mut minus = values.clone();
    minus[parameter_index][flat_index] -= step;
    let numeric = (loss_at(&plus) - loss_at(&minus)) / (2.0 * step);
    let tolerance = 5e-2 * analytic.abs() + 1e-3;
    assert!(
        (numeric - analytic).abs() <= tolerance,
        "finite difference {numeric} versus autodiff {analytic} at parameter {parameter_index}, element {flat_index}"
    );
}

#[test]
fn predictions_are_translation_invariant() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let model = SchNet::new_with_seed(config.clone(), &device, 17).unwrap();

    let base_batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
    let shift = |x: f64, y: f64, z: f64| (x + 1.5, y - 2.25, z + 0.75);
    let translated = [
        transform_molecule(&water(), shift),
        transform_molecule(&methane(), shift),
    ];
    let translated_batch = batch_for(&translated, CUTOFF, config.num_targets, &device);

    let base = model.forward(&base_batch).unwrap().to_vec().unwrap();
    let moved = model.forward(&translated_batch).unwrap().to_vec().unwrap();
    assert_vec_close(&moved, &base, 1e-4, "translation invariance");
}

#[test]
fn predictions_are_rotation_invariant() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let model = SchNet::new_with_seed(config.clone(), &device, 19).unwrap();

    let base_batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
    // Rotate about z by 0.6 rad, then about x by 0.35 rad.
    let (sa, ca) = (0.6f64.sin(), 0.6f64.cos());
    let (sb, cb) = (0.35f64.sin(), 0.35f64.cos());
    let rotate = move |x: f64, y: f64, z: f64| {
        let (x1, y1, z1) = (ca * x - sa * y, sa * x + ca * y, z);
        (x1, cb * y1 - sb * z1, sb * y1 + cb * z1)
    };
    let rotated = [
        transform_molecule(&water(), rotate),
        transform_molecule(&methane(), rotate),
    ];
    let rotated_host = host_from(&rotated, CUTOFF);
    let base_host = host_from(&[water(), methane()], CUTOFF);
    assert_eq!(
        rotated_host.edge_src.len(),
        base_host.edge_src.len(),
        "rotation must preserve the neighbor graph"
    );
    let rotated_batch = batch_from_host(&rotated_host, config.num_targets, &device);

    let base = model.forward(&base_batch).unwrap().to_vec().unwrap();
    let turned = model.forward(&rotated_batch).unwrap().to_vec().unwrap();
    assert_vec_close(&turned, &base, 1e-4, "rotation invariance");
}

#[test]
fn predictions_are_permutation_invariant() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let model = SchNet::new_with_seed(config.clone(), &device, 23).unwrap();

    let host = host_from(&[water(), methane()], CUTOFF);
    let num_atoms = host.num_atoms();
    let base = model
        .forward(&batch_from_host(&host, config.num_targets, &device))
        .unwrap()
        .to_vec()
        .unwrap();

    // Reverse the atom order across the whole packed batch, remapping
    // edges and molecule membership accordingly.
    let reversed_order: Vec<usize> = (0..num_atoms).rev().collect();
    let permuted = permute_host(&host, &reversed_order);
    assert_ne!(permuted.atomic_numbers, host.atomic_numbers);
    let permuted_prediction = model
        .forward(&batch_from_host(&permuted, config.num_targets, &device))
        .unwrap()
        .to_vec()
        .unwrap();
    assert_vec_close(
        &permuted_prediction,
        &base,
        1e-4,
        "atom permutation invariance",
    );
}

#[test]
fn molecules_in_a_packed_batch_are_isolated_and_batch_order_independent() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let width = config.num_targets;
    let model = SchNet::new_with_seed(config.clone(), &device, 43).unwrap();

    let packed = batch_for(&[water(), methane()], CUTOFF, width, &device);
    let water_only = batch_for(&[water()], CUTOFF, width, &device);
    let methane_only = batch_for(&[methane()], CUTOFF, width, &device);

    let packed_prediction = model.forward(&packed).unwrap().to_vec().unwrap();
    let water_prediction = model.forward(&water_only).unwrap().to_vec().unwrap();
    let methane_prediction = model.forward(&methane_only).unwrap().to_vec().unwrap();

    assert_eq!(packed_prediction.len(), 2 * width);
    assert_vec_close(
        &packed_prediction[..width],
        &water_prediction,
        1e-5,
        "water packed versus alone",
    );
    assert_vec_close(
        &packed_prediction[width..],
        &methane_prediction,
        1e-5,
        "methane packed versus alone",
    );

    // Swapping the molecule order swaps the rows, nothing else.
    let swapped = batch_for(&[methane(), water()], CUTOFF, width, &device);
    let swapped_prediction = model.forward(&swapped).unwrap().to_vec().unwrap();
    assert_vec_close(
        &swapped_prediction[..width],
        &methane_prediction,
        1e-5,
        "methane first",
    );
    assert_vec_close(
        &swapped_prediction[width..],
        &water_prediction,
        1e-5,
        "water second",
    );
}

#[test]
fn edge_ordering_is_invariant_and_edge_content_is_respected() {
    let device = Cpu::training();
    let config = tiny_config(1);
    let width = config.num_targets;
    let model = SchNet::new_with_seed(config.clone(), &device, 47).unwrap();

    // Shuffling the edge list leaves the prediction unchanged.
    let host = host_from(&[water(), methane()], CUTOFF);
    let base = model
        .forward(&batch_from_host(&host, width, &device))
        .unwrap()
        .to_vec()
        .unwrap();
    let mut shuffled = host.clone();
    shuffled.edge_src.reverse();
    shuffled.edge_dst.reverse();
    shuffled.distances.reverse();
    let shuffled_prediction = model
        .forward(&batch_from_host(&shuffled, width, &device))
        .unwrap()
        .to_vec()
        .unwrap();
    assert_vec_close(&shuffled_prediction, &base, 1e-5, "edge ordering");

    // A single directed edge on a two-atom molecule: direction, presence,
    // and distance all matter.
    let predict = |host: &SchNetHostBatch| -> Vec<f32> {
        model
            .forward(&batch_from_host(host, width, &device))
            .unwrap()
            .to_vec()
            .unwrap()
    };
    let forward_edge = predict(&two_atom_host(0, 1, 0.9));
    let reversed_edge = predict(&two_atom_host(1, 0, 0.9));
    let farther_edge = predict(&two_atom_host(0, 1, 1.1));
    let no_edge_host = SchNetHostBatch {
        edge_src: vec![],
        edge_dst: vec![],
        distances: vec![],
        ..two_atom_host(0, 1, 0.9)
    };
    let no_edge = predict(&no_edge_host);
    let differs = |left: &[f32], right: &[f32]| -> bool {
        left.iter().zip(right).any(|(a, b)| (a - b).abs() > 1e-5)
    };
    assert!(
        differs(&forward_edge, &reversed_edge),
        "reversing the edge direction must change the prediction"
    );
    assert!(
        differs(&forward_edge, &no_edge),
        "removing the edge must change the prediction"
    );
    assert!(
        differs(&forward_edge, &farther_edge),
        "changing the edge distance must change the prediction"
    );
}

#[test]
fn schnet_implements_the_shared_trainable_contract() {
    let device = Cpu::training();
    let config = tiny_config(1);
    let mut model = SchNet::new_with_seed(config.clone(), &device, 37).unwrap();
    let batch = batch_for(&[water()], CUTOFF, config.num_targets, &device);

    fn forward_generic<M: Trainable<Batch = B>, B>(model: &M, batch: &B) -> Tensor<2> {
        model.forward(batch).unwrap()
    }
    let output = forward_generic(&model, &batch);
    assert_eq!(output.shape().dims(), &[1, config.num_targets]);
    assert_eq!(
        Trainable::parameter_values(&model).unwrap(),
        SchNet::parameter_values(&model).unwrap()
    );

    let loss = masked_mse(&output, &batch);
    let gradients = loss.backward().unwrap();
    let update: &mut dyn ParameterUpdate = &mut model;
    update
        .update_with(&gradients, &mut |_index, parameter, _gradient| {
            Ok(parameter.clone())
        })
        .unwrap();
    let after = SchNet::forward(&model, &batch).unwrap();
    assert_eq!(after.shape().dims(), &[1, config.num_targets]);
}

#[test]
fn one_optimizer_step_updates_parameters_and_keeps_them_finite() {
    let device = Cpu::training();
    let config = tiny_config(2);
    let mut model = SchNet::new_with_seed(config.clone(), &device, 29).unwrap();
    let batch = batch_for(&[water(), methane()], CUTOFF, config.num_targets, &device);
    let before = model.parameter_values().unwrap();

    let prediction = model.forward(&batch).unwrap();
    let loss = masked_mse(&prediction, &batch);
    let loss_value = loss.item().unwrap();
    assert!(loss_value.is_finite(), "loss is not finite: {loss_value}");
    let gradients = loss.backward().unwrap();

    let mut optimizer = Sgd::new(0.0).unwrap();
    optimizer
        .step(&mut model, &gradients, 0.05, &device)
        .unwrap();

    let after = model.parameter_values().unwrap();
    assert_eq!(before.len(), after.len());
    let mut changed = 0usize;
    for (before_tensor, after_tensor) in before.iter().zip(&after) {
        assert_eq!(before_tensor.len(), after_tensor.len());
        assert!(
            after_tensor.iter().all(|v| v.is_finite()),
            "optimizer step produced a non-finite parameter"
        );
        if before_tensor
            .iter()
            .zip(after_tensor)
            .any(|(old, new)| (old - new).abs() > 0.0)
        {
            changed += 1;
        }
    }
    assert!(changed > 0, "optimizer step changed no parameter");

    // The updated model still produces finite predictions and loss.
    let updated_prediction = model.forward(&batch).unwrap();
    let updated_loss = masked_mse(&updated_prediction, &batch).item().unwrap();
    assert!(updated_loss.is_finite(), "updated loss is not finite");
}

#[test]
fn train_batches_integrates_with_a_tiny_schnet() {
    let device = Cpu::training();
    let config = tiny_config(1);
    let width = config.num_targets;
    let mut model = SchNet::new_with_seed(config.clone(), &device, 31).unwrap();
    let initial = model.parameter_values().unwrap();

    let batch = batch_for(&[water(), methane()], CUTOFF, width, &device);
    // Second batch: every mask entry is zero, so the loop must skip it on
    // the host and count its sample.
    let host = host_from(&[methane()], CUTOFF);
    let masked =
        SchNetBatch::from_host(&host, vec![0.0; width], vec![0.0; width], width, &device).unwrap();
    assert_eq!(masked.mask_sum(), 0.0);
    let batches = vec![batch, masked];

    let mut optimizer = Sgd::new(0.0).unwrap();
    let history = train_batches(
        &mut model,
        &batches,
        &mut optimizer,
        &TrainConfig {
            epochs: 3,
            base_lr: 0.01,
            schedule: LrSchedule::Constant,
            batch_size: 1,
        },
        &device,
    )
    .unwrap();
    assert_eq!(history.len(), 3);
    for metrics in &history {
        assert_eq!(metrics.skipped_samples, 1);
        assert!(
            metrics.mean_loss.is_finite(),
            "epoch {} loss is not finite",
            metrics.epoch
        );
    }

    let final_values = model.parameter_values().unwrap();
    assert_eq!(initial.len(), final_values.len());
    let mut changed = false;
    for (before, after) in initial.iter().zip(&final_values) {
        assert!(after.iter().all(|v| v.is_finite()));
        if before
            .iter()
            .zip(after)
            .any(|(old, new)| (old - new).abs() > 0.0)
        {
            changed = true;
        }
    }
    assert!(changed, "training loop changed no parameter");
}

/// Applies a coordinate map to every atom of `molecule`.
fn transform_molecule(
    molecule: &Molecule,
    transform: impl Fn(f64, f64, f64) -> (f64, f64, f64),
) -> Molecule {
    let mut result = Molecule::new();
    for atom in molecule.atoms() {
        let (x, y, z) = atom
            .position()
            .expect("test molecules have placed atoms")
            .components();
        let (x, y, z) = transform(x, y, z);
        result.add_atom(Atom::new(atom.element()).with_position(Position::new(x, y, z).unwrap()));
    }
    result
}

/// Rewrites a host batch under an atom permutation given as
/// `new_to_old[new_index] = old_index`, remapping edge endpoints and
/// carrying atomic numbers and molecule membership along.
fn permute_host(host: &SchNetHostBatch, new_to_old: &[usize]) -> SchNetHostBatch {
    let num_atoms = host.num_atoms();
    assert_eq!(new_to_old.len(), num_atoms);
    let mut old_to_new = vec![usize::MAX; num_atoms];
    for (new_index, &old_index) in new_to_old.iter().enumerate() {
        assert!(old_index < num_atoms);
        assert_eq!(
            old_to_new[old_index],
            usize::MAX,
            "new_to_old must be a permutation"
        );
        old_to_new[old_index] = new_index;
    }
    SchNetHostBatch {
        atomic_numbers: new_to_old
            .iter()
            .map(|&old| host.atomic_numbers[old])
            .collect(),
        batch_index: new_to_old
            .iter()
            .map(|&old| host.batch_index[old])
            .collect(),
        edge_src: host.edge_src.iter().map(|&s| old_to_new[s]).collect(),
        edge_dst: host.edge_dst.iter().map(|&d| old_to_new[d]).collect(),
        distances: host.distances.clone(),
        num_molecules: host.num_molecules,
    }
}

/// A two-atom molecule (O, H) with one directed edge of the given
/// distance.
fn two_atom_host(src: usize, dst: usize, distance: f32) -> SchNetHostBatch {
    SchNetHostBatch {
        atomic_numbers: vec![8, 1],
        edge_src: vec![src],
        edge_dst: vec![dst],
        distances: vec![distance],
        batch_index: vec![0, 0],
        num_molecules: 1,
    }
}
