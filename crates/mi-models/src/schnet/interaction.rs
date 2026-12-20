//! SchNet interaction blocks.
//!
//! One interaction block updates atom features `x [N, F]` in place with a
//! residual connection:
//!
//! ```text
//! v    = W_in x                             atom-wise input transform (no bias)
//! y    = cfconv(v, edges)                   continuous-filter convolution
//! out  = W_out y + b_out                    atom-wise output transform
//! x'   = x + out                            residual connection
//! ```
//!
//! `W_in` is `[F, F]` without bias, `W_out` is `[F, F]` with bias, and
//! the continuous-filter convolution carries its own filter-space input
//! and output projections plus the shifted-softplus filter network (see
//! [`crate::schnet::cfconv`]). Stacking `num_interactions` blocks yields
//! the deep part of SchNet; every block is identical in shape and has its
//! own parameters.
//!
//! # Parameter order
//!
//! Per block, in consumption order: `input_transform.weight`,
//! `cfconv.input.weight`, `cfconv.filter.0.weight`,
//! `cfconv.filter.0.bias`, `cfconv.filter.2.weight`,
//! `cfconv.output.weight`, `output_transform.weight`,
//! `output_transform.bias` — eight rank-two tensors.
//!
//! # Edge-less molecules
//!
//! When the batch has no neighbor pairs, the cfconv term is zero and the
//! residual update is `x + b_out`: the output-transform bias still acts
//! on each atom, exactly as the zero-message scatter does in a dense
//! implementation.

use crate::batch::SchNetEdges;
use crate::error::ModelResult;
use crate::init::SplitMix64;
use crate::schnet::cfconv::CfConv;
use crate::schnet::layers::{Linear, ParamCursor, push_linear_values};
use crate::schnet::rbf::GaussianRbf;
use mi_tensor::operations::add;
use mi_tensor::{Device, Tensor};

/// One residual interaction block: input transform → cfconv → output
/// transform → residual add.
#[derive(Clone)]
pub(crate) struct InteractionBlock {
    input_transform: Linear,
    cfconv: CfConv,
    output_transform: Linear,
}

impl InteractionBlock {
    /// Appends host-side initial values for one block in consumption
    /// order.
    pub(crate) fn push_values(
        values: &mut Vec<Vec<f32>>,
        rng: &mut SplitMix64,
        num_gaussians: usize,
        hidden_channels: usize,
        num_filters: usize,
    ) {
        push_linear_values(values, rng, hidden_channels, hidden_channels, false);
        CfConv::push_values(values, rng, num_gaussians, hidden_channels, num_filters);
        push_linear_values(values, rng, hidden_channels, hidden_channels, true);
    }

    /// Builds one block from the next snapshot tensors.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::InvalidConfig`] for a snapshot layout
    /// mismatch and [`crate::ModelError::Tensor`] for device ingress or
    /// gradient-tracking failures.
    pub(crate) fn from_cursor(
        cursor: &mut ParamCursor<'_>,
        num_gaussians: usize,
        hidden_channels: usize,
        num_filters: usize,
        index: usize,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let name = format!("interactions.{index}");
        let input_transform = Linear::from_cursor(
            cursor,
            hidden_channels,
            hidden_channels,
            false,
            &format!("{name}.input_transform"),
            device,
            tracked,
        )?;
        let cfconv = CfConv::from_cursor(
            cursor,
            num_gaussians,
            hidden_channels,
            num_filters,
            &format!("{name}.cfconv"),
            device,
            tracked,
        )?;
        let output_transform = Linear::from_cursor(
            cursor,
            hidden_channels,
            hidden_channels,
            true,
            &format!("{name}.output_transform"),
            device,
            tracked,
        )?;
        Ok(Self {
            input_transform,
            cfconv,
            output_transform,
        })
    }

    /// Applies the block to atom features `x [N, hidden_channels]`,
    /// returning `[N, hidden_channels]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for shape or backend
    /// failures.
    pub(crate) fn forward(
        &self,
        x: &Tensor<2>,
        edges: Option<&SchNetEdges>,
        rbf: &GaussianRbf,
    ) -> ModelResult<Tensor<2>> {
        let transformed = self.input_transform.forward(x)?;
        let convolved = self.cfconv.forward(&transformed, edges, rbf)?;
        let projected = self.output_transform.forward(&convolved)?;
        Ok(add(x, &projected)?)
    }

    /// Mutable references to the block's eight parameters, in snapshot
    /// order.
    pub(crate) fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = self.input_transform.parameters_mut();
        parameters.extend(self.cfconv.parameters_mut());
        parameters.extend(self.output_transform.parameters_mut());
        parameters
    }

    /// Shared references to the block's eight parameters, in the same
    /// order as [`InteractionBlock::parameters_mut`].
    pub(crate) fn parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = self.input_transform.parameters();
        parameters.extend(self.cfconv.parameters());
        parameters.extend(self.output_transform.parameters());
        parameters
    }
}
