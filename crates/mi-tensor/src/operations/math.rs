//! Elementwise transcendental and bounding operations.
//!
//! Thin wrappers over Burn's float tensor methods; each call extends the
//! autodiff computation graph. Scalar arguments are validated to be
//! finite where a non-finite value would silently poison every element.
use crate::{Tensor, TensorError, TensorResult};

/// Elementwise exponential `e^x`.
pub fn exp<const D: usize>(x: &Tensor<D>) -> TensorResult<Tensor<D>> {
    Ok(Tensor {
        inner: x.inner.clone().exp(),
        shape: x.shape.clone(),
    })
}

/// Elementwise natural logarithm `ln(x)`.
///
/// IEEE semantics apply: `ln(0) = −inf`, `ln(x < 0) = NaN` — results may
/// be non-finite even though ingress rejects non-finite inputs.
pub fn log<const D: usize>(x: &Tensor<D>) -> TensorResult<Tensor<D>> {
    Ok(Tensor {
        inner: x.inner.clone().log(),
        shape: x.shape.clone(),
    })
}

/// Elementwise `ln(1 + x)`, accurate for small `x`.
pub fn log1p<const D: usize>(x: &Tensor<D>) -> TensorResult<Tensor<D>> {
    Ok(Tensor {
        inner: x.inner.clone().log1p(),
        shape: x.shape.clone(),
    })
}

/// Elementwise cosine `cos(x)`.
pub fn cos<const D: usize>(x: &Tensor<D>) -> TensorResult<Tensor<D>> {
    Ok(Tensor {
        inner: x.inner.clone().cos(),
        shape: x.shape.clone(),
    })
}

/// Elementwise absolute value `|x|`.
pub fn abs<const D: usize>(x: &Tensor<D>) -> TensorResult<Tensor<D>> {
    Ok(Tensor {
        inner: x.inner.clone().abs(),
        shape: x.shape.clone(),
    })
}

/// Clamps every element from below: `max(x, min)`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `min` is not finite.
pub fn clamp_min<const D: usize>(x: &Tensor<D>, min: f32) -> TensorResult<Tensor<D>> {
    if !min.is_finite() {
        return Err(TensorError::InvalidShape(format!(
            "clamp_min bound must be finite, got {min}"
        )));
    }
    Ok(Tensor {
        inner: x.inner.clone().clamp_min(min),
        shape: x.shape.clone(),
    })
}

/// Clamps every element from above: `min(x, max)`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `max` is not finite.
pub fn clamp_max<const D: usize>(x: &Tensor<D>, max: f32) -> TensorResult<Tensor<D>> {
    if !max.is_finite() {
        return Err(TensorError::InvalidShape(format!(
            "clamp_max bound must be finite, got {max}"
        )));
    }
    Ok(Tensor {
        inner: x.inner.clone().clamp_max(max),
        shape: x.shape.clone(),
    })
}

/// Raises every element to a scalar power: `x^exponent`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `exponent` is not finite.
pub fn powf_scalar<const D: usize>(x: &Tensor<D>, exponent: f32) -> TensorResult<Tensor<D>> {
    if !exponent.is_finite() {
        return Err(TensorError::InvalidShape(format!(
            "power exponent must be finite, got {exponent}"
        )));
    }
    Ok(Tensor {
        inner: x.inner.clone().powf_scalar(exponent),
        shape: x.shape.clone(),
    })
}
