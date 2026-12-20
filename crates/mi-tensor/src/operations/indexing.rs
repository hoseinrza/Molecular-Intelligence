//! Indexing, scattering, and masking operations.
//!
//! These are the discrete-graph primitives message-passing models are built
//! from: embedding lookups ([`select`]), neighbor gathering ([`gather`],
//! or `select` on the node axis), scatter-add aggregation
//! ([`select_assign_add`], [`scatter_add`]), and mask-driven replacement
//! ([`mask_where`], [`mask_fill`]).
//!
//! Every operation runs through Burn's public tensor API on the tensors'
//! own device, so the autodiff graph is preserved for float operands and
//! no host round-trip happens. Index and mask tensors are validated for
//! shape here; index **values** are not range-checked (that would require
//! a host readback) — out-of-range indices are a backend error or panic,
//! so callers must keep them within `[0, len)`.
//!
//! # Duplicate indices
//!
//! [`select_assign_add`] and [`scatter_add`] use Burn's
//! `IndexingUpdateOp::Add`: duplicate destinations **accumulate** in the
//! forward pass, and the backward pass routes each source's gradient to
//! the destination(s) it contributed to. This is the exact contract
//! cfconv and per-molecule readout aggregation need.

use crate::{BoolTensor, IntTensor, Tensor, TensorError, TensorResult, TensorShape};
use burn::tensor::IndexingUpdateOp;

fn check_dim<const D: usize>(dim: usize, op: &str) -> TensorResult<()> {
    if dim >= D {
        Err(TensorError::InvalidShape(format!(
            "{op} dim {dim} is outside rank {D}"
        )))
    } else {
        Ok(())
    }
}

/// Selects rows (or slices) along `dim` by index: embedding lookup.
///
/// `x [..., V, ...]` with `indices [K]` yields `[..., K, ...]`: the
/// selected entries are stacked along `dim`. Indices may repeat; the
/// backward pass sums each selected row's gradient into the source row
/// (so a repeated lookup accumulates gradient in the table).
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `dim` is outside the rank.
pub fn select<const D: usize>(
    x: &Tensor<D>,
    dim: usize,
    indices: &IntTensor<1>,
) -> TensorResult<Tensor<D>> {
    check_dim::<D>(dim, "select")?;
    let mut dims = x.shape().dims().to_vec();
    dims[dim] = indices.shape().dims()[0];
    let inner = x.inner.clone().select(dim, indices.inner.clone());
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}

/// Scatter-adds `values` into `target` at `indices` along `dim`.
///
/// Semantically `out = target`, then `out[.., indices[k], ..] += values[.., k, ..]`.
/// `values` must match `target` on every axis except `dim`, where its
/// size equals the number of indices. Duplicate indices accumulate — this
/// is the continuous-filter convolution and molecule-readout aggregation
/// primitive (e.g. `[N, F]` target, `[E, F]` edge messages, `[E]`
/// destination indices).
///
/// The result has `target`'s shape; `target` itself is unchanged and the
/// operation is differentiable with respect to both `target` and
/// `values`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `dim` is outside the rank
/// and [`TensorError::ShapeMismatch`] when `values` does not match the
/// required shape.
pub fn select_assign_add<const D: usize>(
    target: &Tensor<D>,
    dim: usize,
    indices: &IntTensor<1>,
    values: &Tensor<D>,
) -> TensorResult<Tensor<D>> {
    check_dim::<D>(dim, "select_assign_add")?;
    let target_dims = target.shape().dims();
    let value_dims = values.shape().dims();
    let index_count = indices.shape().dims()[0];
    for axis in 0..D {
        let expected = if axis == dim {
            index_count
        } else {
            target_dims[axis]
        };
        if value_dims[axis] != expected {
            return Err(TensorError::ShapeMismatch {
                left: target_dims.to_vec(),
                right: value_dims.to_vec(),
            });
        }
    }
    let inner = target.inner.clone().select_assign(
        dim,
        indices.inner.clone(),
        values.inner.clone(),
        IndexingUpdateOp::Add,
    );
    Ok(Tensor {
        inner,
        shape: target.shape().clone(),
    })
}

/// Gathers elements along `dim` by index tensor: `out[i, j, k] = x[indices[i, j, k], j, k]`
/// for `dim = 0` (the index tensor has `x`'s shape except along `dim`,
/// where its size may differ).
///
/// This is the per-element counterpart of [`select`]: `select` takes a
/// rank-one index vector, `gather` takes a full-rank index tensor. For
/// neighbor feature gathering (`x[edge_src]`) a rank-one `select` on the
/// node axis is the idiomatic call.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `dim` is outside the rank
/// and [`TensorError::ShapeMismatch`] when the non-`dim` axes disagree.
pub fn gather<const D: usize>(
    x: &Tensor<D>,
    dim: usize,
    indices: &IntTensor<D>,
) -> TensorResult<Tensor<D>> {
    check_dim::<D>(dim, "gather")?;
    let x_dims = x.shape().dims();
    let index_dims = indices.shape().dims();
    for axis in 0..D {
        if axis != dim && x_dims[axis] != index_dims[axis] {
            return Err(TensorError::ShapeMismatch {
                left: x_dims.to_vec(),
                right: index_dims.to_vec(),
            });
        }
    }
    let mut dims = x_dims.to_vec();
    dims[dim] = index_dims[dim];
    let inner = x.inner.clone().gather(dim, indices.inner.clone());
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}

/// Scatter-adds `values` into `target` at a full-rank index tensor along `dim`.
///
/// `indices` and `values` share the same shape; every axis except `dim`
/// must match `target`. Duplicate indices accumulate. The full-rank
/// counterpart of [`select_assign_add`].
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `dim` is outside the rank
/// and [`TensorError::ShapeMismatch`] for mismatched shapes.
pub fn scatter_add<const D: usize>(
    target: &Tensor<D>,
    dim: usize,
    indices: &IntTensor<D>,
    values: &Tensor<D>,
) -> TensorResult<Tensor<D>> {
    check_dim::<D>(dim, "scatter_add")?;
    if indices.shape() != values.shape() {
        return Err(TensorError::ShapeMismatch {
            left: indices.shape().dims().to_vec(),
            right: values.shape().dims().to_vec(),
        });
    }
    let target_dims = target.shape().dims();
    let value_dims = values.shape().dims();
    for axis in 0..D {
        if axis != dim && target_dims[axis] != value_dims[axis] {
            return Err(TensorError::ShapeMismatch {
                left: target_dims.to_vec(),
                right: value_dims.to_vec(),
            });
        }
    }
    let inner = target.inner.clone().scatter(
        dim,
        indices.inner.clone(),
        values.inner.clone(),
        IndexingUpdateOp::Add,
    );
    Ok(Tensor {
        inner,
        shape: target.shape().clone(),
    })
}

/// Replaces elements of `x` with `value` where `mask` is `true`.
///
/// All three operands share one shape. The result is `x` outside the mask
/// and `value` inside it; gradients flow to `x` only where the mask is
/// `false` and to `value` only where it is `true`.
///
/// # Errors
///
/// Returns [`TensorError::ShapeMismatch`] when the shapes differ.
pub fn mask_where<const D: usize>(
    x: &Tensor<D>,
    mask: &BoolTensor<D>,
    value: &Tensor<D>,
) -> TensorResult<Tensor<D>> {
    if x.shape() != mask.shape() {
        return Err(TensorError::ShapeMismatch {
            left: x.shape().dims().to_vec(),
            right: mask.shape().dims().to_vec(),
        });
    }
    if x.shape() != value.shape() {
        return Err(TensorError::ShapeMismatch {
            left: x.shape().dims().to_vec(),
            right: value.shape().dims().to_vec(),
        });
    }
    let inner = x
        .inner
        .clone()
        .mask_where(mask.inner.clone(), value.inner.clone());
    Ok(Tensor {
        inner,
        shape: x.shape().clone(),
    })
}

/// Replaces elements of `x` with the scalar `value` where `mask` is `true`.
///
/// The masked positions are constants with respect to autodiff: they
/// carry no gradient, while unmasked positions pass theirs through.
///
/// # Errors
///
/// Returns [`TensorError::ShapeMismatch`] when `mask` and `x` shapes
/// differ.
pub fn mask_fill<const D: usize>(
    x: &Tensor<D>,
    mask: &BoolTensor<D>,
    value: f32,
) -> TensorResult<Tensor<D>> {
    if x.shape() != mask.shape() {
        return Err(TensorError::ShapeMismatch {
            left: x.shape().dims().to_vec(),
            right: mask.shape().dims().to_vec(),
        });
    }
    let inner = x.inner.clone().mask_fill(mask.inner.clone(), value);
    Ok(Tensor {
        inner,
        shape: x.shape().clone(),
    })
}
