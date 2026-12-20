//! The shared model/training contracts.
//!
//! [`ParameterUpdate`] is the object-safe update hook optimizers drive:
//! the model owns its parameters, hands each parameter and its gradient
//! to the updater, and renews every updated parameter as a fresh autodiff
//! leaf (Burn consumes the recorded graph at `backward`). It is separate
//! from [`Trainable`] so `dyn ParameterUpdate` can be passed to the
//! optimizer without naming the model's batch type.
//!
//! [`Trainable`] adds the forward pass over the model's own batch type and
//! a host-side parameter snapshot. The generic training loop in
//! `mi-training` is written against `Trainable<Batch = B>`; [`Mlp`] uses
//! `Batch = Tensor<2>` (descriptor rows) and [`crate::SchNetBatch`] is the
//! batch type of packed graph models.

use crate::error::ModelResult;
use mi_tensor::{Gradients, Tensor, TensorResult};

/// A model whose parameters can be updated from a gradient container.
///
/// `updater` receives the stable parameter index (the same order as
/// [`Trainable::parameter_values`]), the current parameter, and its
/// gradient, and returns the updated parameter values. Parameters absent
/// from `gradients` keep their values and their index slot.
pub trait ParameterUpdate {
    /// Applies a per-parameter update using the gradients of the most
    /// recent backward pass.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for updater, readback, or
    /// renewal failures.
    fn update_with(
        &mut self,
        gradients: &Gradients,
        updater: &mut dyn FnMut(usize, &Tensor<2>, &Tensor<2>) -> TensorResult<Tensor<2>>,
    ) -> ModelResult<()>;
}

/// A model trainable by the shared masked-MSE regression loop.
///
/// `Batch` is the model's own input contract: descriptor rows for the
/// MLP, a packed molecular graph batch for message-passing models. The
/// forward pass returns per-molecule predictions `[B, target_width]`, so
/// the shared loss, metrics, and optimizer apply unchanged.
pub trait Trainable: ParameterUpdate {
    /// The batch type this model consumes.
    type Batch;

    /// Forward pass over one assembled batch, returning predictions
    /// `[B, target_width]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for shape or backend
    /// failures.
    fn forward(&self, batch: &Self::Batch) -> ModelResult<Tensor<2>>;

    /// Copies every parameter to host memory, in the stable order the
    /// update hook indexes and the model constructor consumes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] when a readback fails.
    fn parameter_values(&self) -> ModelResult<Vec<Vec<f32>>>;
}
