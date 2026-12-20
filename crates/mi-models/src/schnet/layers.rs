//! Small parameterized layers shared by the SchNet components.
//!
//! Every trainable tensor in SchNet is rank two (`[in, out]` weights and
//! `[1, out]` biases), so the generic optimizer contract in `mi-training`
//! (device-resident rank-two parameter state) applies without
//! modification. Parameter order is fixed and deterministic: weight first,
//! then bias (when present), in construction order.
//!
//! # Initialization
//!
//! Weights are Glorot uniform, `U(−b, b)` with `b = √(6 / (fan_in +
//! fan_out))`; biases are uniform on `[−1/√fan_in, 1/√fan_in]` (the
//! PyTorch `nn.Linear` convention). Nonzero biases matter for SchNet:
//! shifted softplus vanishes at zero, so zero biases would make every
//! filter-network output and every readout hidden activation vanish at
//! initialization, starving the downstream weights of gradient on the
//! first step.

use crate::error::{ModelError, ModelResult};
use crate::init::SplitMix64;
use mi_tensor::operations::{add_bias, matmul};
use mi_tensor::{Device, Tensor, TensorShape};

/// A cursor over the host-side parameter snapshot a model is built from.
///
/// [`crate::SchNet::with_parameters`] and the deterministic constructor
/// consume the snapshot in the same fixed order; the cursor turns a
/// layout mismatch into a typed configuration error naming the offending
/// tensor.
pub(crate) struct ParamCursor<'a> {
    values: &'a [Vec<f32>],
    next: usize,
}

impl<'a> ParamCursor<'a> {
    /// Starts at the first parameter tensor.
    pub(crate) fn new(values: &'a [Vec<f32>]) -> Self {
        Self { values, next: 0 }
    }

    /// Consumes the next tensor, requiring `expected` values.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when the snapshot is short or
    /// the tensor holds the wrong number of values.
    pub(crate) fn take(&mut self, expected: usize, name: &str) -> ModelResult<&'a [f32]> {
        let index = self.next;
        let data = self
            .values
            .get(index)
            .ok_or_else(|| ModelError::InvalidConfig {
                reason: format!("parameter tensor {index} ({name}) is missing"),
            })?;
        if data.len() != expected {
            return Err(ModelError::InvalidConfig {
                reason: format!(
                    "parameter tensor {index} ({name}) holds {} values, expected {expected}",
                    data.len()
                ),
            });
        }
        self.next += 1;
        Ok(data)
    }

    /// Number of snapshot tensors not yet consumed.
    pub(crate) fn remaining(&self) -> usize {
        self.values.len() - self.next
    }
}

/// Appends host-side initial values for a linear layer to `values`.
///
/// Weight first (Glorot uniform), then a bias when `bias` is set — the
/// exact order [`Linear::from_cursor`] consumes. The bias is drawn
/// uniformly from `[−1/√fan_in, 1/√fan_in]`.
pub(crate) fn push_linear_values(
    values: &mut Vec<Vec<f32>>,
    rng: &mut SplitMix64,
    fan_in: usize,
    fan_out: usize,
    bias: bool,
) {
    values.push(rng.glorot_uniform(fan_in, fan_out));
    if bias {
        let bound = 1.0 / (fan_in as f32).sqrt();
        values.push((0..fan_out).map(|_| rng.uniform_signed(bound)).collect());
    }
}

/// A fully connected layer `y = x · W (+ b)` over rank-two tensors.
///
/// `W` is `[fan_in, fan_out]`; the optional `b` is `[1, fan_out]` and is
/// broadcast over the rows by [`add_bias`].
#[derive(Clone)]
pub(crate) struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<2>>,
}

impl Linear {
    /// Builds the layer from the next one (no bias) or two (weight then
    /// bias) snapshot tensors.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] for a snapshot layout
    /// mismatch and [`ModelError::Tensor`] for device ingress or
    /// gradient-tracking failures.
    pub(crate) fn from_cursor(
        cursor: &mut ParamCursor<'_>,
        fan_in: usize,
        fan_out: usize,
        bias: bool,
        name: &str,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let weight_data = cursor.take(fan_in * fan_out, &format!("{name}.weight"))?;
        let mut weight = Tensor::<2>::from_data(
            weight_data.to_vec(),
            TensorShape::new(vec![fan_in, fan_out])?,
            device,
        )?;
        let mut bias_tensor = if bias {
            let bias_data = cursor.take(fan_out, &format!("{name}.bias"))?;
            Some(Tensor::<2>::from_data(
                bias_data.to_vec(),
                TensorShape::new(vec![1, fan_out])?,
                device,
            )?)
        } else {
            None
        };
        if tracked {
            weight = weight.require_grad()?;
            bias_tensor = bias_tensor.map(|b| b.require_grad()).transpose()?;
        }
        Ok(Self {
            weight,
            bias: bias_tensor,
        })
    }

    /// Applies the layer to `x [rows, fan_in]`, producing `[rows, fan_out]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Tensor`] for shape or backend failures (for
    /// example a row width different from `fan_in`).
    pub(crate) fn forward(&self, x: &Tensor<2>) -> ModelResult<Tensor<2>> {
        let projected = matmul(x, &self.weight)?;
        match &self.bias {
            Some(bias) => Ok(add_bias(&projected, bias)?),
            None => Ok(projected),
        }
    }

    /// Mutable references to the layer's parameters, weight then bias.
    pub(crate) fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = vec![&mut self.weight];
        if let Some(bias) = &mut self.bias {
            parameters.push(bias);
        }
        parameters
    }

    /// Shared references to the layer's parameters, weight then bias.
    pub(crate) fn parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = vec![&self.weight];
        if let Some(bias) = &self.bias {
            parameters.push(bias);
        }
        parameters
    }
}
