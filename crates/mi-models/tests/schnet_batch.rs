//! Packed-graph batch tests: validation, host-to-device conversion, and an
//! end-to-end forward/backward pass through the indexing and scatter-add
//! primitives the SchNet model will be built from.
//!
//! The forward below is intentionally a *probe*, not a SchNet
//! implementation: embedding lookup (`select`) → neighbor gather
//! (`select`) → distance weighting (`broadcast_mul`) → message
//! aggregation (`select_assign_add`) → linear head (`matmul` +
//! `add_bias`) → per-molecule readout (`select_assign_add` over
//! `batch_index`) → masked MSE. If this produces finite gradients on
//! every parameter, the Phase 2 infrastructure contract holds.
use mi_chemistry::{Atom, ChemicalElement, Molecule, Position};
use mi_featurization::schnet::{cutoff_graph, pack_graphs};
use mi_models::{
    Mlp, MlpConfig, ModelError, ParameterUpdate, SchNetBatch, SchNetHostBatch, Trainable,
};
use mi_tensor::operations::{
    add, add_bias, broadcast_mul, div, matmul, mul, select, select_assign_add, sub, sum_all,
    unsqueeze,
};
use mi_tensor::{Cpu, Device, Tensor, TensorShape};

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

/// Host batch for `[water, methane]` at cutoff 1.5 Å.
fn host_batch() -> SchNetHostBatch {
    let graphs: Vec<_> = [water(), methane()]
        .iter()
        .map(|molecule| cutoff_graph(molecule, 1.5).unwrap())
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

fn targets() -> (Vec<f32>, Vec<f32>) {
    let values = vec![-10.0, 2.0, 12.0, -13.0, 3.0, 16.0];
    let mask = vec![1.0; 6];
    (values, mask)
}

fn packed_batch(device: &Device) -> SchNetBatch {
    let (values, mask) = targets();
    SchNetBatch::from_host(&host_batch(), values, mask, 3, device).unwrap()
}

fn tensor2(data: &[f32], rows: usize, cols: usize, device: &Device) -> Tensor<2> {
    Tensor::<2>::from_data(
        data.to_vec(),
        TensorShape::new(vec![rows, cols]).unwrap(),
        device,
    )
    .unwrap()
}

#[test]
fn host_batch_packs_two_molecules_with_isolated_edges() {
    let device = Cpu::inference();
    let batch = packed_batch(&device);

    assert_eq!(batch.num_molecules(), 2);
    assert_eq!(batch.num_atoms(), 8);
    assert_eq!(batch.target_width(), 3);
    assert_eq!(batch.z().to_vec().unwrap(), vec![8, 1, 1, 6, 1, 1, 1, 1]);
    assert_eq!(
        batch.batch_index().to_vec().unwrap(),
        vec![0, 0, 0, 1, 1, 1, 1, 1]
    );

    // Water: 4 directed O–H edges (H–H is 1.5144 Å > 1.5 Å).
    // Methane: 8 directed C–H edges (H–H is 1.633 Å > 1.5 Å).
    let edges = batch.edges().expect("both molecules have neighbors");
    assert_eq!(edges.len(), 12);
    assert_eq!(batch.num_edges(), 12);
    let src = edges.src().to_vec().unwrap();
    let dst = edges.dst().to_vec().unwrap();
    let distances = edges.distances().to_vec().unwrap();
    let membership = batch.batch_index().to_vec().unwrap();
    for edge in 0..edges.len() {
        let (s, d) = (src[edge] as usize, dst[edge] as usize);
        assert!(s < 8 && d < 8, "edge {edge} endpoint out of range");
        assert_ne!(s, d, "no self-loops");
        assert_eq!(
            membership[s], membership[d],
            "edge {edge} crosses molecule boundaries"
        );
        assert!(
            distances[edge] > 0.0 && distances[edge] < 1.5,
            "edge {edge} distance {} outside the cutoff",
            distances[edge]
        );
    }
    assert!((batch.mask_sum() - 6.0).abs() < 1e-6);
    assert_eq!(batch.values().shape().dims(), &[2, 3]);
    assert_eq!(batch.mask().shape().dims(), &[2, 3]);
}

#[test]
fn edge_less_batch_uses_none_for_the_edge_block() {
    let device = Cpu::inference();
    let mut helium = Molecule::new();
    helium.add_atom(placed("He", 0.0, 0.0, 0.0));
    let packed = pack_graphs(&[cutoff_graph(&helium, 2.0).unwrap()]);
    let host = SchNetHostBatch {
        atomic_numbers: packed.atomic_numbers,
        edge_src: packed.edge_src,
        edge_dst: packed.edge_dst,
        distances: packed.distances,
        batch_index: packed.batch_index,
        num_molecules: packed.num_molecules,
    };
    let batch = SchNetBatch::from_host(&host, vec![0.0; 3], vec![1.0; 3], 3, &device).unwrap();
    assert!(batch.edges().is_none());
    assert_eq!(batch.num_edges(), 0);
    assert_eq!(batch.num_atoms(), 1);
    assert_eq!(batch.z().to_vec().unwrap(), vec![2]);
}

/// One rejected-construction case: name, host graph, targets, width.
type InvalidCase = (&'static str, SchNetHostBatch, Vec<f32>, Vec<f32>, usize);

#[test]
fn from_host_rejects_every_invariant_violation() {
    let device = Cpu::inference();
    let good = host_batch();
    let (values, mask) = targets();

    let cases: Vec<InvalidCase> = vec![
        (
            "zero target width",
            good.clone(),
            values.clone(),
            mask.clone(),
            0,
        ),
        (
            "zero molecules",
            SchNetHostBatch {
                num_molecules: 0,
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "no atoms",
            SchNetHostBatch {
                atomic_numbers: vec![],
                edge_src: vec![],
                edge_dst: vec![],
                distances: vec![],
                batch_index: vec![],
                num_molecules: 1,
            },
            vec![0.0; 3],
            vec![1.0; 3],
            3,
        ),
        (
            "batch_index length mismatch",
            SchNetHostBatch {
                batch_index: vec![0, 0, 0],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "atomic number 0",
            SchNetHostBatch {
                atomic_numbers: vec![0, 1, 1, 6, 1, 1, 1, 1],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "atomic number 119",
            SchNetHostBatch {
                atomic_numbers: vec![119, 1, 1, 6, 1, 1, 1, 1],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "batch index out of range",
            SchNetHostBatch {
                batch_index: vec![0, 0, 0, 2, 1, 1, 1, 1],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "edge arrays disagree",
            SchNetHostBatch {
                edge_dst: good.edge_dst[1..].to_vec(),
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "edge endpoint out of range",
            SchNetHostBatch {
                edge_dst: vec![8; good.edge_dst.len()],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "edge crosses molecule boundaries",
            SchNetHostBatch {
                // Atom 0 belongs to molecule 0, atom 3 to molecule 1.
                edge_src: vec![0],
                edge_dst: vec![3],
                distances: vec![1.0],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "non-finite distance",
            SchNetHostBatch {
                distances: vec![f32::NAN; good.distances.len()],
                ..good.clone()
            },
            values.clone(),
            mask.clone(),
            3,
        ),
        (
            "values length mismatch",
            good.clone(),
            values[..3].to_vec(),
            mask.clone(),
            3,
        ),
        (
            "mask length mismatch",
            good.clone(),
            values.clone(),
            mask[..3].to_vec(),
            3,
        ),
        (
            "mask value not 0 or 1",
            good.clone(),
            values.clone(),
            vec![1.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            3,
        ),
    ];

    for (name, host, values, mask, width) in cases {
        let result = SchNetBatch::from_host(&host, values, mask, width, &device);
        assert!(
            matches!(result, Err(ModelError::InvalidConfig { .. })),
            "{name}: expected InvalidConfig, got {result:?}"
        );
    }
}

#[test]
fn packed_forward_and_backward_produce_finite_gradients() {
    let device = Cpu::training();
    let batch = packed_batch(&device);
    let num_atoms = batch.num_atoms();
    let num_molecules = batch.num_molecules();
    let feature_width = 4usize;
    let target_width = 3usize;

    // Deterministic embedding table [119, F] and linear head [F, 3].
    let embedding_data: Vec<f32> = (0..119 * feature_width)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let embedding = tensor2(&embedding_data, 119, feature_width, &device)
        .require_grad()
        .unwrap();
    let head_data: Vec<f32> = (0..feature_width * target_width)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
        .collect();
    let head = tensor2(&head_data, feature_width, target_width, &device)
        .require_grad()
        .unwrap();
    let bias = tensor2(&[0.1, -0.2, 0.3], 1, target_width, &device)
        .require_grad()
        .unwrap();

    // h = embedding[z]                         [N, F]
    let mut h = select(&embedding, 0, batch.z()).unwrap();
    assert_eq!(h.shape().dims(), &[num_atoms, feature_width]);

    // Edge path: neighbor features weighted by distance, scattered into
    // the destination atoms (duplicate destinations accumulate).
    if let Some(edges) = batch.edges() {
        let neighbor = select(&h, 0, edges.src()).unwrap();
        assert_eq!(neighbor.shape().dims(), &[edges.len(), feature_width]);
        let distance_column = unsqueeze::<1, 2>(edges.distances(), 1).unwrap();
        let weighted = broadcast_mul(&neighbor, &distance_column).unwrap();
        assert_eq!(weighted.shape().dims(), &[edges.len(), feature_width]);
        let zeros = Tensor::<2>::zeros(
            TensorShape::new(vec![num_atoms, feature_width]).unwrap(),
            &device,
        )
        .unwrap();
        let messages = select_assign_add(&zeros, 0, edges.dst(), &weighted).unwrap();
        h = add(&h, &messages).unwrap();
    }

    // Atom-wise head, then per-molecule readout over batch_index.
    let atom_output = add_bias(&matmul(&h, &head).unwrap(), &bias).unwrap();
    assert_eq!(atom_output.shape().dims(), &[num_atoms, target_width]);
    let molecule_zeros = Tensor::<2>::zeros(
        TensorShape::new(vec![num_molecules, target_width]).unwrap(),
        &device,
    )
    .unwrap();
    let prediction =
        select_assign_add(&molecule_zeros, 0, batch.batch_index(), &atom_output).unwrap();
    assert_eq!(prediction.shape().dims(), &[num_molecules, target_width]);

    // Masked MSE, the shared recipe.
    let difference = sub(&prediction, batch.values()).unwrap();
    let squared = mul(&difference, &difference).unwrap();
    let masked = mul(&squared, batch.mask()).unwrap();
    let loss = div(&sum_all(&masked).unwrap(), &sum_all(batch.mask()).unwrap()).unwrap();
    let loss_value = loss.item().unwrap();
    assert!(loss_value.is_finite(), "loss is not finite: {loss_value}");

    let gradients = loss.backward().unwrap();
    for (name, parameter) in [("embedding", &embedding), ("head", &head), ("bias", &bias)] {
        let grad = parameter
            .grad(&gradients)
            .unwrap_or_else(|| panic!("{name} received no gradient"))
            .to_vec()
            .unwrap();
        assert!(
            grad.iter().all(|g| g.is_finite()),
            "{name} has a non-finite gradient"
        );
        assert!(
            grad.iter().any(|g| g.abs() > 0.0),
            "{name} gradient is identically zero"
        );
    }

    // Only the atomic numbers present in the batch (1, 6, 8) may receive
    // embedding gradient; every other row must stay exactly zero.
    let embedding_grad = embedding.grad(&gradients).unwrap().to_vec().unwrap();
    for row in 0..119 {
        let row_grad = &embedding_grad[row * feature_width..(row + 1) * feature_width];
        if row == 1 || row == 6 || row == 8 {
            assert!(
                row_grad.iter().any(|g| g.abs() > 0.0),
                "atomic number {row} should receive gradient"
            );
        } else {
            assert!(
                row_grad.iter().all(|&g| g == 0.0),
                "atomic number {row} is absent from the batch but got gradient"
            );
        }
    }
}

#[test]
fn edge_less_batch_forward_still_produces_predictions() {
    // A single helium atom: the edge path is skipped (`edges == None`) and
    // the atom path plus readout must still yield a [1, 3] prediction.
    let device = Cpu::training();
    let host = SchNetHostBatch {
        atomic_numbers: vec![2],
        edge_src: vec![],
        edge_dst: vec![],
        distances: vec![],
        batch_index: vec![0],
        num_molecules: 1,
    };
    let batch = SchNetBatch::from_host(&host, vec![0.0, 0.0, 0.0], vec![1.0, 1.0, 1.0], 3, &device)
        .unwrap();
    assert!(batch.edges().is_none());

    // Embedding table [3, F] (rows 0..=2; helium is atomic number 2).
    let embedding_data: Vec<f32> = (0..3 * 4).map(|i| (i as f32 - 6.0) * 0.1).collect();
    let embedding = tensor2(&embedding_data, 3, 4, &device)
        .require_grad()
        .unwrap();
    let head = tensor2(&[0.1; 12], 4, 3, &device).require_grad().unwrap();
    let bias = tensor2(&[0.0; 3], 1, 3, &device).require_grad().unwrap();

    let h = select(&embedding, 0, batch.z()).unwrap();
    let atom_output = add_bias(&matmul(&h, &head).unwrap(), &bias).unwrap();
    let zeros = Tensor::<2>::zeros(TensorShape::new(vec![1, 3]).unwrap(), &device).unwrap();
    let prediction = select_assign_add(&zeros, 0, batch.batch_index(), &atom_output).unwrap();
    assert_eq!(prediction.shape().dims(), &[1, 3]);
    assert!(prediction.to_vec().unwrap().iter().all(|v| v.is_finite()));

    let loss = sum_all(&prediction).unwrap();
    let gradients = loss.backward().unwrap();
    assert!(embedding.grad(&gradients).is_some());
}

#[test]
fn mlp_implements_the_shared_trainable_contract() {
    let device = Cpu::training();
    let model = Mlp::new(
        MlpConfig {
            input_dim: 2,
            hidden: vec![3],
            output_dim: 1,
        },
        &device,
    )
    .unwrap();

    // Generic forward over `Trainable<Batch = B>` resolves for the MLP's
    // `Tensor<2>` batch.
    fn forward_generic<M: Trainable<Batch = B>, B>(model: &M, batch: &B) -> Tensor<2> {
        model.forward(batch).unwrap()
    }
    let batch = tensor2(&[0.5, -0.25], 1, 2, &device);
    let output = forward_generic(&model, &batch);
    assert_eq!(output.shape().dims(), &[1, 1]);
    assert_eq!(
        Trainable::parameter_values(&model).unwrap(),
        model.parameter_values().unwrap()
    );

    // The update hook is object-safe: an optimizer can hold `&mut dyn
    // ParameterUpdate` and drive any model.
    let mut model = model;
    let loss = sum_all(&output).unwrap();
    let gradients = loss.backward().unwrap();
    let update: &mut dyn ParameterUpdate = &mut model;
    update
        .update_with(&gradients, &mut |_index, parameter, _gradient| {
            Ok(parameter.clone())
        })
        .unwrap();
}
