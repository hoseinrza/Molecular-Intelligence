//! SchNet: a continuous-filter convolutional neural network for molecules.
//!
//! This module implements the SchNet architecture (Schütt et al., 2017) on
//! top of the packed-graph batch ([`SchNetBatch`]) and the differentiable
//! tensor primitives of `mi-tensor`. The model maps a packed batch of
//! molecules — atoms, directed neighbor pairs with distances, molecule
//! membership — to per-molecule predictions `[B, num_targets]`.
//!
//! # Architecture
//!
//! ```text
//! z [N]                              atomic numbers
//!  │  AtomicEmbedding (select on axis 0)
//!  ▼
//! x [N, F]                           atom features
//!  │  × num_interactions: InteractionBlock
//!  │      input transform  W_in (F → F, no bias)
//!  │      cfconv           x'_i = Σ_j x_j ⊙ W(r_ij)  (see below)
//!  │      output transform W_out (F → F, bias)
//!  │      residual         x ← x + out
//!  ▼
//! x [N, F]
//!  │  ReadoutNetwork: F → F → F → T, shifted softplus between layers
//!  ▼
//! y_atom [N, T]
//!  │  scatter-add over batch_index into zeros [B, T]
//!  ▼
//! y [B, T]                           molecular predictions
//! ```
//!
//! `N` is the number of atoms in the packed batch, `B` the number of
//! molecules, `T = num_targets`, `F = hidden_channels`, and the filter
//! width is `num_filters` (independent of `F`; the cfconv projects
//! `F → num_filters → F`).
//!
//! ## Radial features and cutoff
//!
//! For `K = num_gaussians` centers over `[0, r_c]` (`r_c = cutoff`):
//!
//! ```text
//! μ_k = k · r_c / (K − 1)            k = 0, …, K − 1     (K ≥ 2)
//! σ   = r_c / (K − 1)
//! γ   = 1 / (2 σ²)
//! φ_k(d) = exp(−γ (d − μ_k)²)
//! f_cut(r) = 0.5 · (cos(π · min(r, r_c) / r_c) + 1)
//! ```
//!
//! For `K = 1` the single center sits at `r_c / 2` with `σ = r_c`. The
//! centers are fixed constants built on the model's device; the cutoff
//! envelope is exactly zero (to f32 rounding) for `r ≥ r_c` and has zero
//! gradient there, and `C¹` at the boundary. Both are pure tensor
//! compositions (differentiable with respect to the distances, no host
//! round-trips).
//!
//! ## Continuous-filter convolution
//!
//! For directed edges `e = (src, dst)` with distance `r_e`:
//!
//! ```text
//! W(r_e) = f_cut(r_e) · FilterNet(φ(r_e))            [E, num_filters]
//! FilterNet(φ) = W₂ · shifted_softplus(W₁ φ + b₁)    (W₁ has bias, W₂ none)
//! p_j    = W_in x_j                                  [N, num_filters]
//! m_e    = p_{src(e)} ⊙ W(r_e)                       [E, num_filters]
//! a_i    = Σ_{e: dst(e) = i} m_e                     [N, num_filters]
//! y_i    = W_out a_i                                 [N, F]
//! ```
//!
//! `W_in` and `W_out` have no bias. The destination sum is a scatter-add
//! (`select_assign_add`): repeated destinations accumulate in the forward
//! pass, and backward routes each edge's gradient to its destination and
//! source. The `src`/`dst` convention is **source → destination**: a
//! message from atom `src` is added into atom `dst`. Edges are validated
//! to lie inside one molecule ([`SchNetBatch::from_host`] rejects
//! cross-molecule edges), so message passing never crosses molecule
//! boundaries. When a batch has no neighbor pairs, `edges == None`: the
//! cfconv term is the zero matrix and the edge path is skipped without
//! any host round-trip.
//!
//! ## Invariance
//!
//! The model consumes **only** atomic numbers, edge distances, and graph
//! indices — never Cartesian coordinates or atom order — so predictions
//! are invariant to translation, rotation, and atom permutation, and
//! independent across the molecules of a packed batch, provided the
//! packed batch encodes the same distances and edges.
//!
//! # Configuration and defaults
//!
//! [`SchNetConfig`] carries every architectural dimension. The defaults
//! are a mid-size QM9-scale SchNet (no QM9-specific values are baked into
//! the code): `num_atom_embeddings = 119` (row 0 reserved, rows 1–118 the
//! elements), `hidden_channels = 128`, `num_interactions = 6`,
//! `num_gaussians = 50`, `cutoff = 5.0` Å, `num_filters = 128`,
//! `num_targets = 3`. [`SchNetConfig::validate`] rejects zero widths, a
//! zero interaction count, a non-finite or non-positive cutoff, and an
//! embedding table too small to cover atomic numbers `1..=118`.
//!
//! # Parameter layout
//!
//! Every parameter is rank two (`[in, out]` weights, `[1, out]` biases),
//! so the rank-two optimizer state in `mi-training` applies unchanged.
//! The order is fixed and shared by [`SchNet::new_with_seed`],
//! [`SchNet::with_parameters`], [`SchNet::parameter_values`], and
//! [`ParameterUpdate::update_with`]:
//!
//! 1. `embedding.weight` — `[num_atom_embeddings, F]`
//! 2. for each interaction block `b = 0..num_interactions`:
//!    1. `interactions.b.input_transform.weight` — `[F, F]`
//!    2. `interactions.b.cfconv.input.weight` — `[F, num_filters]`
//!    3. `interactions.b.cfconv.filter.0.weight` — `[R, num_filters]`
//!    4. `interactions.b.cfconv.filter.0.bias` — `[1, num_filters]`
//!    5. `interactions.b.cfconv.filter.2.weight` — `[num_filters, num_filters]`
//!    6. `interactions.b.cfconv.output.weight` — `[num_filters, F]`
//!    7. `interactions.b.output_transform.weight` — `[F, F]`
//!    8. `interactions.b.output_transform.bias` — `[1, F]`
//! 3. readout: `readout.0.weight` `[F, F]`, `readout.0.bias` `[1, F]`,
//!    `readout.2.weight` `[F, F]`, `readout.2.bias` `[1, F]`,
//!    `readout.4.weight` `[F, T]`, `readout.4.bias` `[1, T]`
//!
//! Total: `1 + 8 · num_interactions + 6` tensors.
//!
//! # Initialization
//!
//! Deterministic per seed (SplitMix64): weights Glorot uniform
//! `U(−b, b)`, `b = √(6 / (fan_in + fan_out))`; biases uniform on
//! `[−1/√fan_in, 1/√fan_in]`. Nonzero biases keep shifted-softplus
//! activations away from their zero point at initialization so every
//! parameter receives gradient on the first step.
//!
//! # Gradients and training
//!
//! [`SchNet`] implements [`Trainable<Batch = SchNetBatch>`] and
//! [`ParameterUpdate`], so `mi_training::train_batches` drives it exactly
//! like the MLP baseline: forward → masked MSE → backward → optimizer
//! step, with each updated parameter renewed as a fresh autodiff leaf.

mod cfconv;
mod embedding;
mod interaction;
mod layers;
mod output;
mod rbf;

use crate::batch::{MAX_ATOMIC_NUMBER, SchNetBatch};
use crate::error::{ModelError, ModelResult};
use crate::init::SplitMix64;
use crate::schnet::embedding::AtomicEmbedding;
use crate::schnet::interaction::InteractionBlock;
use crate::schnet::layers::ParamCursor;
use crate::schnet::output::ReadoutNetwork;
use crate::schnet::rbf::GaussianRbf;
use crate::traits::{ParameterUpdate, Trainable};
use mi_tensor::operations::select_assign_add;
use mi_tensor::{Device, Gradients, Tensor, TensorResult, TensorShape};

/// Architectural configuration of a [`SchNet`].
///
/// Every field has a sensible default via [`SchNetConfig::default`]; the
/// model does not hard-code any dataset. Validate with
/// [`SchNetConfig::validate`] (constructors call it automatically).
#[derive(Debug, Clone, PartialEq)]
pub struct SchNetConfig {
    /// Number of rows in the atomic embedding table. Must be at least
    /// `119` so that atomic numbers `1..=118` are addressable (row `0` is
    /// reserved).
    pub num_atom_embeddings: usize,
    /// Hidden feature width `F` carried between interaction blocks.
    pub hidden_channels: usize,
    /// Number of residual interaction blocks (at least 1).
    pub num_interactions: usize,
    /// Number of Gaussian radial basis functions `R` over the cutoff.
    pub num_gaussians: usize,
    /// Cutoff radius `r_c` in Ångström (finite and positive). Distances
    /// at or beyond the cutoff contribute nothing.
    pub cutoff: f32,
    /// Width of the continuous-filter convolution's filter space
    /// (independent of `hidden_channels`).
    pub num_filters: usize,
    /// Number of predicted target properties `T` per molecule.
    pub num_targets: usize,
}

impl Default for SchNetConfig {
    /// Mid-size SchNet defaults: 119 embedding rows, 128 hidden channels,
    /// 6 interaction blocks, 50 Gaussians, 5 Å cutoff, 128 filters, 3
    /// targets.
    fn default() -> Self {
        Self {
            num_atom_embeddings: 119,
            hidden_channels: 128,
            num_interactions: 6,
            num_gaussians: 50,
            cutoff: 5.0,
            num_filters: 128,
            num_targets: 3,
        }
    }
}

impl SchNetConfig {
    /// Validates every architectural constraint.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when:
    /// - `num_atom_embeddings` is smaller than `119` (cannot address
    ///   atomic numbers `1..=118`);
    /// - `hidden_channels`, `num_interactions`, `num_gaussians`,
    ///   `num_filters`, or `num_targets` is zero;
    /// - `cutoff` is not finite or not positive.
    pub fn validate(&self) -> ModelResult<()> {
        let min_embeddings = usize::from(MAX_ATOMIC_NUMBER) + 1;
        if self.num_atom_embeddings < min_embeddings {
            return Err(invalid(format!(
                "num_atom_embeddings must be at least {min_embeddings} to cover atomic numbers 1..={MAX_ATOMIC_NUMBER}, got {}",
                self.num_atom_embeddings
            )));
        }
        for (name, value) in [
            ("hidden_channels", self.hidden_channels),
            ("num_interactions", self.num_interactions),
            ("num_gaussians", self.num_gaussians),
            ("num_filters", self.num_filters),
            ("num_targets", self.num_targets),
        ] {
            if value == 0 {
                return Err(invalid(format!("{name} must be positive")));
            }
        }
        if !self.cutoff.is_finite() || self.cutoff <= 0.0 {
            return Err(invalid(format!(
                "cutoff must be finite and positive, got {}",
                self.cutoff
            )));
        }
        Ok(())
    }

    /// Number of rank-two parameter tensors: one embedding table, eight
    /// per interaction block, six readout tensors.
    fn parameter_count(&self) -> usize {
        1 + 8 * self.num_interactions + 6
    }
}

/// A SchNet model: atomic embedding, `num_interactions` residual
/// continuous-filter interaction blocks, and an atom-wise readout summed
/// per molecule.
#[derive(Clone)]
pub struct SchNet {
    config: SchNetConfig,
    rbf: GaussianRbf,
    embedding: AtomicEmbedding,
    interactions: Vec<InteractionBlock>,
    readout: ReadoutNetwork,
}

impl std::fmt::Debug for SchNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Tensor values are not printable; the architecture is what matters.
        f.debug_struct("SchNet")
            .field("config", &self.config)
            .field("parameter_tensors", &self.parameter_count())
            .finish()
    }
}

impl SchNet {
    /// Creates a SchNet with deterministic initialization (seed `0`) and
    /// gradient tracking enabled. Use [`SchNet::new_with_seed`] for a
    /// different reproducible draw.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] for an invalid configuration
    /// and [`ModelError::Tensor`] for device ingress or gradient-tracking
    /// failures.
    pub fn new(config: SchNetConfig, device: &Device) -> ModelResult<Self> {
        Self::new_with_seed(config, device, 0)
    }

    /// Creates a SchNet with a specific reproducible initialization seed
    /// and gradient tracking enabled.
    ///
    /// # Errors
    ///
    /// Same as [`SchNet::new`].
    pub fn new_with_seed(config: SchNetConfig, device: &Device, seed: u64) -> ModelResult<Self> {
        config.validate()?;
        let values = initial_values(&config, seed);
        Self::build(config, values, device, true)
    }

    /// Rebuilds a SchNet from a host-side parameter snapshot in the
    /// documented parameter order, without gradient tracking — the
    /// inference and deterministic-construction path.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when the configuration is
    /// invalid or `values` does not match its parameter layout, and
    /// [`ModelError::Tensor`] for device ingress failures.
    pub fn with_parameters(
        config: SchNetConfig,
        values: Vec<Vec<f32>>,
        device: &Device,
    ) -> ModelResult<Self> {
        config.validate()?;
        let expected = config.parameter_count();
        if values.len() != expected {
            return Err(invalid(format!(
                "expected {expected} parameter tensors, got {}",
                values.len()
            )));
        }
        Self::build(config, values, device, false)
    }

    /// The model configuration (architecture).
    pub fn config(&self) -> &SchNetConfig {
        &self.config
    }

    /// Forward pass over one packed molecular graph batch.
    ///
    /// Returns per-molecule predictions `[B, num_targets]`. The batch's
    /// target width must equal `num_targets`; the batch's targets and
    /// mask are not read here (the shared loss consumes them).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when the batch target width
    /// differs from `num_targets`, and [`ModelError::Tensor`] for shape
    /// or backend failures.
    pub fn forward(&self, batch: &SchNetBatch) -> ModelResult<Tensor<2>> {
        if batch.target_width() != self.config.num_targets {
            return Err(invalid(format!(
                "batch target width {} does not match the model's num_targets {}",
                batch.target_width(),
                self.config.num_targets
            )));
        }
        let mut features = self.embedding.forward(batch.z())?;
        for block in &self.interactions {
            features = block.forward(&features, batch.edges(), &self.rbf)?;
        }
        let atom_predictions = self.readout.forward(&features)?;
        let zeros = Tensor::<2>::zeros(
            TensorShape::new(vec![batch.num_molecules(), self.config.num_targets])?,
            &features.device(),
        )?;
        let prediction = select_assign_add(&zeros, 0, batch.batch_index(), &atom_predictions)?;
        Ok(prediction)
    }

    /// Applies a per-parameter update using the gradients of the most
    /// recent backward pass.
    ///
    /// `updater` receives the stable parameter index (documented
    /// parameter order, matching [`SchNet::parameter_values`]), the
    /// current parameter, and its gradient, and returns the updated
    /// values. Every updated parameter is renewed as a fresh autodiff
    /// leaf (`detach` + `require_grad`). Parameters absent from
    /// `gradients` (they did not influence the loss, for example a filter
    /// weight on an edge-less batch) keep their values and their index
    /// slot.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Tensor`] for updater, readback, or renewal
    /// failures.
    pub fn update_with<F>(&mut self, gradients: &Gradients, mut updater: F) -> ModelResult<()>
    where
        F: FnMut(usize, &Tensor<2>, &Tensor<2>) -> TensorResult<Tensor<2>>,
    {
        for (index, parameter) in self.all_parameters_mut().into_iter().enumerate() {
            if let Some(grad) = parameter.grad(gradients) {
                *parameter = updater(index, parameter, &grad)?.detach().require_grad()?;
            }
        }
        Ok(())
    }

    /// Copies every parameter to host memory in the documented parameter
    /// order — the snapshot [`SchNet::with_parameters`] consumes.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Tensor`] when a readback fails.
    pub fn parameter_values(&self) -> ModelResult<Vec<Vec<f32>>> {
        let mut values = Vec::with_capacity(self.parameter_count());
        for parameter in self.all_parameters() {
            values.push(parameter.to_vec()?);
        }
        Ok(values)
    }

    /// Number of parameter tensors (`1 + 8 · num_interactions + 6`).
    fn parameter_count(&self) -> usize {
        self.config.parameter_count()
    }

    /// Builds the model from a host-side parameter snapshot.
    fn build(
        config: SchNetConfig,
        values: Vec<Vec<f32>>,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let mut cursor = ParamCursor::new(&values);
        let embedding = AtomicEmbedding::from_cursor(
            &mut cursor,
            config.num_atom_embeddings,
            config.hidden_channels,
            device,
            tracked,
        )?;
        let mut interactions = Vec::with_capacity(config.num_interactions);
        for index in 0..config.num_interactions {
            interactions.push(InteractionBlock::from_cursor(
                &mut cursor,
                config.num_gaussians,
                config.hidden_channels,
                config.num_filters,
                index,
                device,
                tracked,
            )?);
        }
        let readout = ReadoutNetwork::from_cursor(
            &mut cursor,
            config.hidden_channels,
            config.num_targets,
            device,
            tracked,
        )?;
        if cursor.remaining() != 0 {
            return Err(invalid(format!(
                "{} extra parameter tensors in the snapshot",
                cursor.remaining()
            )));
        }
        let rbf = GaussianRbf::new(config.num_gaussians, config.cutoff, device)?;
        Ok(Self {
            config,
            rbf,
            embedding,
            interactions,
            readout,
        })
    }

    /// Shared references to every parameter, in snapshot order.
    fn all_parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = self.embedding.parameters();
        for block in &self.interactions {
            parameters.extend(block.parameters());
        }
        parameters.extend(self.readout.parameters());
        parameters
    }

    /// Mutable references to every parameter, in snapshot order.
    fn all_parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = self.embedding.parameters_mut();
        for block in &mut self.interactions {
            parameters.extend(block.parameters_mut());
        }
        parameters.extend(self.readout.parameters_mut());
        parameters
    }
}

/// Host-side initial values in the documented parameter order, drawn
/// deterministically from `seed`.
fn initial_values(config: &SchNetConfig, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64::new(seed);
    let mut values = Vec::with_capacity(config.parameter_count());
    AtomicEmbedding::push_values(
        &mut values,
        &mut rng,
        config.num_atom_embeddings,
        config.hidden_channels,
    );
    for _ in 0..config.num_interactions {
        InteractionBlock::push_values(
            &mut values,
            &mut rng,
            config.num_gaussians,
            config.hidden_channels,
            config.num_filters,
        );
    }
    ReadoutNetwork::push_values(
        &mut values,
        &mut rng,
        config.hidden_channels,
        config.num_targets,
    );
    values
}

fn invalid(reason: impl Into<String>) -> ModelError {
    ModelError::InvalidConfig {
        reason: reason.into(),
    }
}

/// `SchNet` implements the shared model contracts: [`ParameterUpdate`]
/// drives the leaf-renewal update hook and [`Trainable`] with
/// `Batch = SchNetBatch` lets `mi_training::train_batches` drive it.
impl ParameterUpdate for SchNet {
    fn update_with(
        &mut self,
        gradients: &Gradients,
        updater: &mut dyn FnMut(usize, &Tensor<2>, &Tensor<2>) -> TensorResult<Tensor<2>>,
    ) -> ModelResult<()> {
        SchNet::update_with(self, gradients, |index, parameter, gradient| {
            updater(index, parameter, gradient)
        })
    }
}

impl Trainable for SchNet {
    /// SchNet consumes a packed molecular graph batch.
    type Batch = SchNetBatch;

    fn forward(&self, batch: &Self::Batch) -> ModelResult<Tensor<2>> {
        SchNet::forward(self, batch)
    }

    fn parameter_values(&self) -> ModelResult<Vec<Vec<f32>>> {
        SchNet::parameter_values(self)
    }
}
