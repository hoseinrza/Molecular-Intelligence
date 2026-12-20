//! Atom-wise readout network.
//!
//! Maps each atom's final hidden vector `[N, F]` to its per-atom target
//! contribution `[N, T]` with a shifted-softplus MLP:
//!
//! ```text
//! h₁ = shifted_softplus(W₀ x + b₀)          F → F
//! h₂ = shifted_softplus(W₁ h₁ + b₁)         F → F
//! y  = W₂ h₂ + b₂                           F → T
//! ```
//!
//! The output layer is linear (regression targets are unbounded). The
//! per-atom predictions are then summed per molecule over `batch_index`
//! with [`select_assign_add`] into a zero `[B, T]` accumulator, giving
//! the `[B, num_targets]` molecular prediction the shared masked-MSE
//! loss consumes:
//!
//! ```text
//! y_molecule[m, :] = Σ_{i: batch_index[i] = m} y_atom[i, :]
//! ```
//!
//! Summing per-atom contributions is the standard SchNet readout: every
//! molecule's prediction is a sum over its atoms, and molecules never
//! mix because each atom belongs to exactly one molecule.
//!
//! # Parameter order
//!
//! `readout.0.weight`, `readout.0.bias`, `readout.2.weight`,
//! `readout.2.bias`, `readout.4.weight`, `readout.4.bias` — six rank-two
//! tensors (the indices mirror the layer positions of the three-linear
//! stack).

use crate::error::ModelResult;
use crate::init::SplitMix64;
use crate::schnet::layers::{Linear, ParamCursor, push_linear_values};
use mi_tensor::operations::shifted_softplus;
use mi_tensor::{Device, Tensor};

/// Three-linear atom-wise readout with shifted softplus activations.
#[derive(Clone)]
pub(crate) struct ReadoutNetwork {
    first: Linear,
    second: Linear,
    output: Linear,
}

impl ReadoutNetwork {
    /// Appends host-side initial values for the three layers (weight then
    /// bias each) to `values`.
    pub(crate) fn push_values(
        values: &mut Vec<Vec<f32>>,
        rng: &mut SplitMix64,
        hidden_channels: usize,
        num_targets: usize,
    ) {
        push_linear_values(values, rng, hidden_channels, hidden_channels, true);
        push_linear_values(values, rng, hidden_channels, hidden_channels, true);
        push_linear_values(values, rng, hidden_channels, num_targets, true);
    }

    /// Builds the readout from the next snapshot tensors.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::InvalidConfig`] for a snapshot layout
    /// mismatch and [`crate::ModelError::Tensor`] for device ingress or
    /// gradient-tracking failures.
    pub(crate) fn from_cursor(
        cursor: &mut ParamCursor<'_>,
        hidden_channels: usize,
        num_targets: usize,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let first = Linear::from_cursor(
            cursor,
            hidden_channels,
            hidden_channels,
            true,
            "readout.0",
            device,
            tracked,
        )?;
        let second = Linear::from_cursor(
            cursor,
            hidden_channels,
            hidden_channels,
            true,
            "readout.2",
            device,
            tracked,
        )?;
        let output = Linear::from_cursor(
            cursor,
            hidden_channels,
            num_targets,
            true,
            "readout.4",
            device,
            tracked,
        )?;
        Ok(Self {
            first,
            second,
            output,
        })
    }

    /// Maps atom features `[N, hidden_channels]` to per-atom predictions
    /// `[N, num_targets]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for shape or backend
    /// failures.
    pub(crate) fn forward(&self, features: &Tensor<2>) -> ModelResult<Tensor<2>> {
        let first = shifted_softplus(&self.first.forward(features)?);
        let second = shifted_softplus(&self.second.forward(&first)?);
        self.output.forward(&second)
    }

    /// Mutable references to the six parameters, in snapshot order.
    pub(crate) fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = self.first.parameters_mut();
        parameters.extend(self.second.parameters_mut());
        parameters.extend(self.output.parameters_mut());
        parameters
    }

    /// Shared references to the six parameters, in the same order as
    /// [`ReadoutNetwork::parameters_mut`].
    pub(crate) fn parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = self.first.parameters();
        parameters.extend(self.second.parameters());
        parameters.extend(self.output.parameters());
        parameters
    }
}
