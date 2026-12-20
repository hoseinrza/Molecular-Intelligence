//! Activation functions.
//!
//! Thin wrappers over Burn's public `activation` module; each call extends
//! Burn's computation graph so activations are differentiable on tensors
//! created on [`Cpu::training`](crate::Cpu::training).
use crate::Tensor;
use burn::tensor::activation;

/// Rectified Linear Unit.
pub fn relu<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    Tensor {
        inner: activation::relu(x.inner.clone()),
        shape: x.shape.clone(),
    }
}

/// Logistic sigmoid.
pub fn sigmoid<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    Tensor {
        inner: activation::sigmoid(x.inner.clone()),
        shape: x.shape.clone(),
    }
}

/// Hyperbolic tangent.
pub fn tanh<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    Tensor {
        inner: activation::tanh(x.inner.clone()),
        shape: x.shape.clone(),
    }
}

/// Exact Gaussian Error Linear Unit.
pub fn gelu<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    Tensor {
        inner: activation::gelu(x.inner.clone()),
        shape: x.shape.clone(),
    }
}

/// Softplus: `ln(1 + e^x)` with Burn's numerically stable linear branch
/// above the default threshold.
pub fn softplus<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    Tensor {
        inner: activation::softplus(x.inner.clone(), 1.0),
        shape: x.shape.clone(),
    }
}

/// Shifted softplus: `ln(0.5·e^x + 0.5) = softplus(x) − ln 2`.
///
/// The smooth activation of the SchNet interaction blocks and filter
/// networks. Evaluated as `softplus(x) − ln 2` so the stable branch of
/// [`softplus`] carries over.
pub fn shifted_softplus<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    let inner = activation::softplus(x.inner.clone(), 1.0) - std::f32::consts::LN_2;
    Tensor {
        inner,
        shape: x.shape.clone(),
    }
}
