//! Integer and boolean tensors: the discrete operands of indexing and
//! masking operations.
//!
//! The float [`Tensor`](crate::Tensor) carries gradients; these two
//! wrappers carry indices and masks. They are plain Burn tensors of kind
//! `Int` / `Bool`, validated at ingress exactly like the float wrapper
//! (rank, element count, shape metadata), with no autodiff association:
//! Burn never records a graph for integer or boolean values.
//!
//! Ingress uses the backend's default integer dtype (`i32` on Flex) and
//! native booleans. Index tensors are not range-checked here — the
//! indexing operations that consume them document the required range, and
//! out-of-range indices are a backend error or panic (see
//! [`crate::operations::select`]).

use crate::{TensorError, TensorResult, TensorShape};
use burn::tensor::{Bool, Device, Int, Tensor as BurnTensor, TensorData};

/// Integer tensor with compile-time rank and runtime dimensions.
///
/// Used as index operands for [`select`](crate::operations::select),
/// [`gather`](crate::operations::gather),
/// [`select_assign_add`](crate::operations::select_assign_add), and
/// [`scatter_add`](crate::operations::scatter_add).
pub struct IntTensor<const D: usize> {
    pub(crate) inner: BurnTensor<D, Int>,
    pub(crate) shape: TensorShape,
}

impl<const D: usize> Clone for IntTensor<D> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            shape: self.shape.clone(),
        }
    }
}

impl<const D: usize> std::fmt::Debug for IntTensor<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntTensor")
            .field("rank", &D)
            .field("shape", &self.shape.dims())
            .finish()
    }
}

impl<const D: usize> IntTensor<D> {
    /// Creates an integer tensor from row-major `i32` data on the device.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidShape`] when the shape rank is not
    /// `D` and [`TensorError::DataLength`] when the data length differs
    /// from the shape's element count.
    pub fn from_data(data: Vec<i32>, shape: TensorShape, device: &Device) -> TensorResult<Self> {
        if shape.rank() != D {
            return Err(TensorError::InvalidShape(format!(
                "rank {} does not match tensor rank {D}",
                shape.rank()
            )));
        }
        if data.len() != shape.numel() {
            return Err(TensorError::DataLength {
                expected: shape.numel(),
                actual: data.len(),
            });
        }
        let dims: [usize; D] = shape
            .dims()
            .try_into()
            .map_err(|_| TensorError::InvalidShape("rank mismatch".into()))?;
        let inner = BurnTensor::<D, Int>::from_data(TensorData::new(data, dims), device);
        Ok(Self { inner, shape })
    }

    /// Shape metadata.
    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Rank.
    pub const fn rank(&self) -> usize {
        D
    }

    /// Element count.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Copies the values to host memory in row-major order (evaluation
    /// utility; never used inside differentiable operations).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Readback`] when the device readback fails.
    pub fn to_vec(&self) -> TensorResult<Vec<i32>> {
        self.inner
            .to_data()
            .try_to_vec::<i32>()
            .map_err(|e| TensorError::Readback(e.to_string()))
    }
}

/// Boolean tensor with compile-time rank and runtime dimensions.
///
/// Used as the mask operand of [`mask_where`](crate::operations::mask_where)
/// and [`mask_fill`](crate::operations::mask_fill): `true` selects the
/// replacement, `false` keeps the original value.
pub struct BoolTensor<const D: usize> {
    pub(crate) inner: BurnTensor<D, Bool>,
    pub(crate) shape: TensorShape,
}

impl<const D: usize> Clone for BoolTensor<D> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            shape: self.shape.clone(),
        }
    }
}

impl<const D: usize> std::fmt::Debug for BoolTensor<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoolTensor")
            .field("rank", &D)
            .field("shape", &self.shape.dims())
            .finish()
    }
}

impl<const D: usize> BoolTensor<D> {
    /// Creates a boolean tensor from row-major data on the device.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidShape`] when the shape rank is not
    /// `D` and [`TensorError::DataLength`] when the data length differs
    /// from the shape's element count.
    pub fn from_data(data: Vec<bool>, shape: TensorShape, device: &Device) -> TensorResult<Self> {
        if shape.rank() != D {
            return Err(TensorError::InvalidShape(format!(
                "rank {} does not match tensor rank {D}",
                shape.rank()
            )));
        }
        if data.len() != shape.numel() {
            return Err(TensorError::DataLength {
                expected: shape.numel(),
                actual: data.len(),
            });
        }
        let dims: [usize; D] = shape
            .dims()
            .try_into()
            .map_err(|_| TensorError::InvalidShape("rank mismatch".into()))?;
        let inner = BurnTensor::<D, Bool>::from_data(TensorData::new(data, dims), device);
        Ok(Self { inner, shape })
    }

    /// Shape metadata.
    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Rank.
    pub const fn rank(&self) -> usize {
        D
    }

    /// Element count.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Copies the values to host memory in row-major order (evaluation
    /// utility; never used inside differentiable operations).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Readback`] when the device readback fails.
    pub fn to_vec(&self) -> TensorResult<Vec<bool>> {
        self.inner
            .to_data()
            .try_to_vec::<bool>()
            .map_err(|e| TensorError::Readback(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cpu;

    #[test]
    fn int_tensor_round_trips_and_validates() {
        let device = Cpu::inference();
        let tensor =
            IntTensor::<1>::from_data(vec![3, 1, 4], TensorShape::new(vec![3]).unwrap(), &device)
                .unwrap();
        assert_eq!(tensor.shape().dims(), &[3]);
        assert_eq!(tensor.to_vec().unwrap(), vec![3, 1, 4]);

        assert!(matches!(
            IntTensor::<1>::from_data(vec![1, 2], TensorShape::new(vec![3]).unwrap(), &device),
            Err(TensorError::DataLength {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            IntTensor::<2>::from_data(vec![1], TensorShape::new(vec![1]).unwrap(), &device),
            Err(TensorError::InvalidShape(_))
        ));
    }

    #[test]
    fn bool_tensor_round_trips_and_validates() {
        let device = Cpu::inference();
        let tensor = BoolTensor::<1>::from_data(
            vec![true, false, true],
            TensorShape::new(vec![3]).unwrap(),
            &device,
        )
        .unwrap();
        assert_eq!(tensor.to_vec().unwrap(), vec![true, false, true]);
        assert!(matches!(
            BoolTensor::<1>::from_data(vec![true], TensorShape::new(vec![2]).unwrap(), &device),
            Err(TensorError::DataLength {
                expected: 2,
                actual: 1
            })
        ));
    }
}
