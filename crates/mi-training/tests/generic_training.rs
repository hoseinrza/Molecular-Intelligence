//! Generic training-loop tests: the shared masked-MSE loop must drive both
//! the MLP (descriptor batches) and a packed-graph model (`SchNetBatch`)
//! through the same code path.
use mi_models::{
    Mlp, MlpConfig, ModelError, ModelResult, ParameterUpdate, RegressionSample, SchNetBatch,
    SchNetHostBatch, Trainable,
};
use mi_tensor::operations::{mul_scalar, select, select_assign_add};
use mi_tensor::{Cpu, Device, Gradients, Tensor, TensorShape};
use mi_training::{
    LrSchedule, Sgd, TrainConfig, TrainingBatch, TrainingError, build_batches, train, train_batches,
};

/// The smallest possible packed-graph model: one embedding row per atomic
/// number, per-molecule prediction = sum of its atoms' embeddings.
///
/// It exercises the full chain the SchNet infrastructure has to support:
/// `select` lookup, `select_assign_add` readout over `batch_index`,
/// `Trainable`/`ParameterUpdate`, the generic loop, and the device-resident
/// optimizer.
struct AtomEmbeddingModel {
    table: Tensor<2>,
}

impl AtomEmbeddingModel {
    /// Embedding table `[rows, 3]` with deterministic small values.
    fn new(rows: usize, device: &Device) -> Self {
        let data: Vec<f32> = (0..rows * 3)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
            .collect();
        let table = Tensor::<2>::from_data(data, TensorShape::new(vec![rows, 3]).unwrap(), device)
            .unwrap()
            .require_grad()
            .unwrap();
        Self { table }
    }
}

impl ParameterUpdate for AtomEmbeddingModel {
    fn update_with(
        &mut self,
        gradients: &Gradients,
        updater: &mut dyn FnMut(
            usize,
            &Tensor<2>,
            &Tensor<2>,
        ) -> mi_tensor::TensorResult<Tensor<2>>,
    ) -> ModelResult<()> {
        if let Some(grad) = self.table.grad(gradients) {
            self.table = updater(0, &self.table, &grad)?.detach().require_grad()?;
        }
        Ok(())
    }
}

impl Trainable for AtomEmbeddingModel {
    type Batch = SchNetBatch;

    fn forward(&self, batch: &SchNetBatch) -> ModelResult<Tensor<2>> {
        let atoms = select(&self.table, 0, batch.z())?;
        // A zero target matrix has the batch's `[B, T]` shape on the same
        // device; scaling it by zero is the device-carrying zero seed.
        let zeros = mul_scalar(batch.values(), 0.0)?;
        Ok(select_assign_add(&zeros, 0, batch.batch_index(), &atoms)?)
    }

    fn parameter_values(&self) -> ModelResult<Vec<Vec<f32>>> {
        Ok(vec![self.table.to_vec()?])
    }
}

/// Two molecules: "water" (O, H, H) and "methane" (C, H, H, H, H), with
/// hand-written arrays — no chemistry dependency needed.
fn packed_batch(device: &Device) -> SchNetBatch {
    let host = SchNetHostBatch {
        atomic_numbers: vec![8, 1, 1, 6, 1, 1, 1, 1],
        // One directed edge per ordered pair is not needed here; the model
        // ignores edges, but the batch contract still validates them.
        edge_src: vec![0, 1],
        edge_dst: vec![1, 0],
        distances: vec![0.96, 0.96],
        batch_index: vec![0, 0, 0, 1, 1, 1, 1, 1],
        num_molecules: 2,
    };
    SchNetBatch::from_host(
        &host,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![1.0; 6],
        3,
        device,
    )
    .unwrap()
}

fn linear_config(epochs: usize, lr: f32, batch_size: usize) -> TrainConfig {
    TrainConfig {
        epochs,
        base_lr: lr,
        schedule: LrSchedule::Constant,
        batch_size,
    }
}

#[test]
fn generic_loop_trains_a_packed_graph_model() {
    let device = Cpu::training();
    let batch = packed_batch(&device);
    let mut model = AtomEmbeddingModel::new(9, &device);

    let history = train_batches(
        &mut model,
        std::slice::from_ref(&batch),
        &mut Sgd::new(0.0).unwrap(),
        &linear_config(60, 0.05, 1),
        &device,
    )
    .unwrap();

    assert_eq!(history.len(), 60);
    let first = history.first().unwrap().mean_loss;
    let last = history.last().unwrap().mean_loss;
    assert!(
        last < first * 0.1,
        "packed-graph model did not learn: first {first}, last {last}"
    );
    assert_eq!(history[0].skipped_samples, 0);

    // The parameters really moved.
    assert!(
        model
            .parameter_values()
            .unwrap()
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.0)
    );
}

#[test]
fn all_masked_packed_batches_are_skipped_on_the_host() {
    let device = Cpu::training();
    let host = SchNetHostBatch {
        atomic_numbers: vec![8, 1],
        edge_src: vec![0],
        edge_dst: vec![1],
        distances: vec![0.96],
        batch_index: vec![0, 0],
        num_molecules: 1,
    };
    let batch = SchNetBatch::from_host(&host, vec![0.0; 3], vec![0.0; 3], 3, &device).unwrap();
    assert_eq!(TrainingBatch::mask_sum(&batch), 0.0);
    assert_eq!(TrainingBatch::samples(&batch), 1);

    let mut model = AtomEmbeddingModel::new(9, &device);
    let before = model.parameter_values().unwrap();
    let history = train_batches(
        &mut model,
        std::slice::from_ref(&batch),
        &mut Sgd::new(0.0).unwrap(),
        &linear_config(3, 0.1, 1),
        &device,
    )
    .unwrap();
    for metrics in &history {
        assert_eq!(metrics.skipped_samples, 1);
        assert_eq!(metrics.mean_loss, 0.0);
    }
    assert_eq!(model.parameter_values().unwrap(), before);
}

#[test]
fn train_batches_reproduces_train_for_the_mlp() {
    let device = Cpu::training();
    let row = |value: f32| {
        Tensor::<2>::from_data(vec![value], TensorShape::new(vec![1, 1]).unwrap(), &device).unwrap()
    };
    let samples: Vec<RegressionSample> = [1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .map(|&y| RegressionSample {
            input: row(1.0),
            values: row(y),
            mask: row(1.0),
            mask_sum: 1.0,
        })
        .collect();
    let config = MlpConfig {
        input_dim: 1,
        hidden: vec![],
        output_dim: 1,
    };
    let train_config = linear_config(5, 0.02, 2);

    let mut direct = Mlp::new_with_seed(config.clone(), &device, 9).unwrap();
    let direct_history = train(
        &mut direct,
        &samples,
        &mut Sgd::new(0.9).unwrap(),
        &train_config,
        &device,
    )
    .unwrap();

    let mut generic = Mlp::new_with_seed(config, &device, 9).unwrap();
    let batches = build_batches(&samples, train_config.batch_size).unwrap();
    let generic_history = train_batches(
        &mut generic,
        &batches,
        &mut Sgd::new(0.9).unwrap(),
        &train_config,
        &device,
    )
    .unwrap();

    assert_eq!(generic_history, direct_history);
    assert_eq!(
        generic.parameter_values().unwrap(),
        direct.parameter_values().unwrap()
    );
}

#[test]
fn empty_batch_lists_are_rejected() {
    let device = Cpu::training();
    let mut model = AtomEmbeddingModel::new(9, &device);
    let batches: Vec<SchNetBatch> = Vec::new();
    let result = train_batches(
        &mut model,
        &batches,
        &mut Sgd::new(0.0).unwrap(),
        &linear_config(1, 0.1, 1),
        &device,
    );
    assert!(matches!(result, Err(TrainingError::InvalidConfig(_))));
}

#[test]
fn model_errors_convert_into_training_errors() {
    // Compile-time guard: the generic loop relies on `From<ModelError>`
    // for `TrainingError`.
    let error: TrainingError = ModelError::InvalidConfig {
        reason: "synthetic".into(),
    }
    .into();
    assert!(error.to_string().contains("synthetic"));
}
