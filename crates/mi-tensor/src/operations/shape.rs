//! Shape manipulation: rank changes and broadcasting views.
//!
//! Every operation validates the target shape against the runtime
//! dimensions before calling Burn, so the cached [`TensorShape`] invariant
//! (non-zero dimensions, exact element count) holds for every result.
//! Operations run through Burn and preserve the autodiff graph.
use crate::{Tensor, TensorError, TensorResult, TensorShape};

/// Inserts a singleton axis at `dim`: rank `D` → rank `D + 1`.
///
/// `dim == D` appends a trailing axis. The target rank `D2` must equal
/// `D + 1`; it is a const parameter so the result rank is known to the
/// type system.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `D2 != D + 1` or `dim > D`.
pub fn unsqueeze<const D: usize, const D2: usize>(
    x: &Tensor<D>,
    dim: usize,
) -> TensorResult<Tensor<D2>> {
    if D2 != D + 1 {
        return Err(TensorError::InvalidShape(format!(
            "unsqueeze of a rank-{D} tensor produces rank {}, not {D2}",
            D + 1
        )));
    }
    if dim > D {
        return Err(TensorError::InvalidShape(format!(
            "unsqueeze dim {dim} is outside the {} insertion points of rank {D}",
            D + 1
        )));
    }
    let mut dims = x.shape().dims().to_vec();
    dims.insert(dim, 1);
    let inner = x.inner.clone().unsqueeze_dim::<D2>(dim);
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}

/// Removes a singleton axis at `dim`: rank `D` → rank `D - 1`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `D2 != D - 1`, `dim >= D`,
/// or the axis is not of size 1.
pub fn squeeze<const D: usize, const D2: usize>(
    x: &Tensor<D>,
    dim: usize,
) -> TensorResult<Tensor<D2>> {
    if D == 0 || D2 != D - 1 {
        return Err(TensorError::InvalidShape(format!(
            "squeeze of a rank-{D} tensor produces rank {}, not {D2}",
            D.saturating_sub(1)
        )));
    }
    if dim >= D {
        return Err(TensorError::InvalidShape(format!(
            "squeeze dim {dim} is outside rank {D}"
        )));
    }
    if x.shape().dims()[dim] != 1 {
        return Err(TensorError::InvalidShape(format!(
            "squeeze dim {dim} has size {}, expected 1",
            x.shape().dims()[dim]
        )));
    }
    let mut dims = x.shape().dims().to_vec();
    dims.remove(dim);
    let inner = x.inner.clone().squeeze_dim::<D2>(dim);
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}

/// Reorders axes: output axis `i` is input axis `axes[i]`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `axes` is not a permutation
/// of `0..D`.
pub fn permute<const D: usize>(x: &Tensor<D>, axes: [usize; D]) -> TensorResult<Tensor<D>> {
    let mut seen = vec![false; D];
    for &axis in &axes {
        if axis >= D || seen[axis] {
            return Err(TensorError::InvalidShape(format!(
                "permute axes {axes:?} are not a permutation of 0..{D}"
            )));
        }
        seen[axis] = true;
    }
    let source = x.shape().dims();
    let mut dims = Vec::with_capacity(D);
    for &axis in &axes {
        dims.push(source[axis]);
    }
    let inner = x.inner.clone().permute(axes);
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}

/// Broadcasts `x` to an explicit shape of rank `D2 >= D`.
///
/// Axes align from the right. Each existing axis must either match the
/// requested size or be a singleton (`1`) that is stretched; new leading
/// axes of rank `D2 - D` are created at the requested sizes.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `D2 < D` or the target
/// contains a zero dimension, and [`TensorError::ShapeMismatch`] when an
/// axis can be neither matched nor stretched.
pub fn expand<const D: usize, const D2: usize>(
    x: &Tensor<D>,
    dims: [usize; D2],
) -> TensorResult<Tensor<D2>> {
    if D2 < D {
        return Err(TensorError::InvalidShape(format!(
            "expand cannot reduce rank from {D} to {D2}"
        )));
    }
    let target = TensorShape::new(dims.to_vec())?;
    let source = x.shape().dims();
    for offset in 0..D {
        let from = source[D - 1 - offset];
        let to = dims[D2 - 1 - offset];
        if from != to && from != 1 {
            return Err(TensorError::ShapeMismatch {
                left: source.to_vec(),
                right: dims.to_vec(),
            });
        }
    }
    let inner = x.inner.clone().expand::<D2, _>(dims);
    Ok(Tensor {
        inner,
        shape: target,
    })
}

/// Takes `length` contiguous entries along `dim` starting at `start`.
///
/// The result keeps the rank; only `dims[dim]` changes. `length` must be
/// at least 1 (`TensorShape` forbids empty dimensions).
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `dim` is outside the rank,
/// `length == 0`, or `start + length` exceeds the axis size.
pub fn narrow<const D: usize>(
    x: &Tensor<D>,
    dim: usize,
    start: usize,
    length: usize,
) -> TensorResult<Tensor<D>> {
    if dim >= D {
        return Err(TensorError::InvalidShape(format!(
            "narrow dim {dim} is outside rank {D}"
        )));
    }
    if length == 0 {
        return Err(TensorError::InvalidShape(
            "narrow length must be positive".into(),
        ));
    }
    let size = x.shape().dims()[dim];
    let end = start
        .checked_add(length)
        .ok_or_else(|| TensorError::InvalidShape("narrow range overflows usize".into()))?;
    if end > size {
        return Err(TensorError::InvalidShape(format!(
            "narrow range {start}..{end} exceeds axis size {size}"
        )));
    }
    let mut dims = x.shape().dims().to_vec();
    dims[dim] = length;
    let inner = x.inner.clone().narrow(dim, start, length);
    Ok(Tensor {
        inner,
        shape: TensorShape::new(dims)?,
    })
}
