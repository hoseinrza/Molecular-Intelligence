//! Atomic-number embedding.
//!
//! One learned hidden vector per atomic number: a lookup table
//! `[num_atom_embeddings, hidden_channels]` indexed by the atomic number
//! itself (row `0` is reserved and never addressed by a validated batch;
//! rows `1..=118` are the chemical elements). The lookup is
//! [`select`] on axis 0, so:
//!
//! - it is a differentiable gather — gradients flow back into the table;
//! - repeated atomic numbers in a batch accumulate their gradient into
//!   the same row (Burn's select backward sums over repeated indices);
//! - rows whose atomic number does not occur in the batch receive exactly
//!   zero gradient.

use crate::error::ModelResult;
use crate::init::SplitMix64;
use crate::schnet::layers::{ParamCursor, push_linear_values};
use mi_tensor::operations::select;
use mi_tensor::{Device, IntTensor, Tensor, TensorShape};

/// Atomic-number embedding table `[num_atom_embeddings, hidden_channels]`.
#[derive(Clone)]
pub(crate) struct AtomicEmbedding {
    table: Tensor<2>,
}

impl AtomicEmbedding {
    /// Appends host-side initial values: a Glorot-uniform table.
    pub(crate) fn push_values(
        values: &mut Vec<Vec<f32>>,
        rng: &mut SplitMix64,
        num_embeddings: usize,
        hidden_channels: usize,
    ) {
        push_linear_values(values, rng, num_embeddings, hidden_channels, false);
    }

    /// Builds the table from the next snapshot tensor.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] for a snapshot layout
    /// mismatch and [`ModelError::Tensor`] for device ingress or
    /// gradient-tracking failures.
    pub(crate) fn from_cursor(
        cursor: &mut ParamCursor<'_>,
        num_embeddings: usize,
        hidden_channels: usize,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let data = cursor.take(num_embeddings * hidden_channels, "embedding.weight")?;
        let mut table = Tensor::<2>::from_data(
            data.to_vec(),
            TensorShape::new(vec![num_embeddings, hidden_channels])?,
            device,
        )?;
        if tracked {
            table = table.require_grad()?;
        }
        Ok(Self { table })
    }

    /// Looks up one hidden vector per atom: `z [N]` → `[N, hidden_channels]`.
    ///
    /// Atomic numbers are validated by [`crate::SchNetBatch::from_host`]
    /// (range `1..=118`) and the configuration guarantees the table covers
    /// that range, so every index is in bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Tensor`] for backend failures.
    pub(crate) fn forward(&self, atomic_numbers: &IntTensor<1>) -> ModelResult<Tensor<2>> {
        Ok(select(&self.table, 0, atomic_numbers)?)
    }

    /// Mutable reference to the embedding table.
    pub(crate) fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        vec![&mut self.table]
    }

    /// Shared reference to the embedding table.
    pub(crate) fn parameters(&self) -> Vec<&Tensor<2>> {
        vec![&self.table]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mi_tensor::Cpu;
    use mi_tensor::operations::sum_all;

    fn table(data: &[f32], rows: usize, cols: usize, device: &Device) -> Tensor<2> {
        Tensor::<2>::from_data(
            data.to_vec(),
            TensorShape::new(vec![rows, cols]).unwrap(),
            device,
        )
        .unwrap()
    }

    fn atomic_numbers(z: &[u8], device: &Device) -> IntTensor<1> {
        IntTensor::<1>::from_data(
            z.iter().map(|&value| i32::from(value)).collect(),
            TensorShape::new(vec![z.len()]).unwrap(),
            device,
        )
        .unwrap()
    }

    #[test]
    fn lookup_selects_rows_by_atomic_number() {
        let device = Cpu::inference();
        let data = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let embedding = AtomicEmbedding {
            table: table(&data, 5, 2, &device),
        };
        let output = embedding
            .forward(&atomic_numbers(&[4, 1, 4], &device))
            .unwrap();
        assert_eq!(output.shape().dims(), &[3, 2]);
        assert_eq!(output.to_vec().unwrap(), vec![7.0, 8.0, 1.0, 2.0, 7.0, 8.0]);
    }

    #[test]
    fn gradient_accumulates_for_repeated_atomic_numbers_and_skips_unused_rows() {
        let device = Cpu::training();
        let data: Vec<f32> = (0..6 * 2).map(|i| i as f32 * 0.1).collect();
        let embedding = AtomicEmbedding {
            table: table(&data, 6, 2, &device).require_grad().unwrap(),
        };
        // Atomic number 1 appears twice, 4 once; rows 0, 2, 3, 5 are unused.
        let output = embedding
            .forward(&atomic_numbers(&[1, 1, 4], &device))
            .unwrap();
        let loss = sum_all(&output).unwrap();
        let gradients = loss.backward().unwrap();
        let grad = embedding
            .table
            .grad(&gradients)
            .expect("embedding received no gradient")
            .to_vec()
            .unwrap();
        // d Σh / d table[z] = (occurrences of z) · [1, 1].
        let expected = vec![
            0.0, 0.0, // row 0
            2.0, 2.0, // row 1 (twice)
            0.0, 0.0, // row 2
            0.0, 0.0, // row 3
            1.0, 1.0, // row 4 (once)
            0.0, 0.0, // row 5
        ];
        assert_eq!(grad, expected);
    }
}
