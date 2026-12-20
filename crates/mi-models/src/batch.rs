//! Packed molecular graph batches for message-passing models.
//!
//! Message-passing networks consume **variable-size** molecules in one
//! batch, so the batch is *packed* rather than padded: every atom of every
//! molecule occupies one slot, every directed neighbor pair one edge slot,
//! and two index tensors recover the structure:
//!
//! - `batch_index [N]` maps each atom to its molecule in `0..B`, so a
//!   scatter-add over the atom axis produces the `[B, target_width]`
//!   per-molecule predictions the shared loss expects;
//! - `edges.src [E]`, `edges.dst [E]`, `edges.distances [E]` list the
//!   directed neighbor pairs (global atom indices) and their distances
//!   in Ångström, computed on the host in `f64` and narrowed to `f32`.
//!
//! # Explicit absence
//!
//! [`TensorShape`] forbids zero-sized dimensions, so a batch whose
//! molecules have **no** neighbor pair under the cutoff carries
//! `edges == None` instead of an empty edge tensor — mirroring
//! [`mi_featurization`]'s edge-less convention. Models must skip the edge
//! path when [`SchNetBatch::edges`] is `None`; the atom path, readout,
//! and loss still work.
//!
//! # Construction
//!
//! [`SchNetBatch::from_host`] is the only constructor. It validates every
//! invariant (lengths, atomic-number range, edge endpoints, molecule
//! isolation — both endpoints of an edge must share a `batch_index` —
//! batch index range, mask values) and builds the device tensors on the
//! caller's device. Host arrays come from `mi_featurization::schnet`; this crate
//! deliberately does not depend on the featurization crate, so
//! [`SchNetHostBatch`] is the neutral hand-off type with the same fields.

use crate::error::{ModelError, ModelResult};
use mi_tensor::{Device, IntTensor, Tensor, TensorShape};

/// Highest atomic number a packed batch accepts (the schema's element
/// range `1..=118`; index `0` is reserved for padding in the node
/// feature schema and is rejected here).
pub const MAX_ATOMIC_NUMBER: u8 = 118;

/// Host-side packed graph arrays, before device transfer.
///
/// Field-for-field the same data `mi_featurization::schnet::PackedGraph`
/// produces; constructing it here keeps the model crate free of a
/// dependency on the featurization crate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SchNetHostBatch {
    /// Atomic numbers of every atom in the batch, `1..=118`, in molecule
    /// order and then atom order. Length `N`.
    pub atomic_numbers: Vec<u8>,
    /// Global source-atom index of every directed neighbor pair, in
    /// `0..N`. Length `E`.
    pub edge_src: Vec<usize>,
    /// Global destination-atom index of every directed neighbor pair, in
    /// `0..N`. Length `E`.
    pub edge_dst: Vec<usize>,
    /// Distances in Ångström for every directed neighbor pair. Length `E`.
    pub distances: Vec<f32>,
    /// Molecule index of every atom, in `0..num_molecules`. Length `N`.
    pub batch_index: Vec<usize>,
    /// Number of molecules `B` packed into the batch.
    pub num_molecules: usize,
}

impl SchNetHostBatch {
    /// Number of atoms `N` in the batch.
    pub fn num_atoms(&self) -> usize {
        self.atomic_numbers.len()
    }

    /// Number of directed neighbor pairs `E` in the batch.
    pub fn num_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// Device-resident directed neighbor pairs of one packed batch.
#[derive(Clone)]
pub struct SchNetEdges {
    src: IntTensor<1>,
    dst: IntTensor<1>,
    distances: Tensor<1>,
}

impl std::fmt::Debug for SchNetEdges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchNetEdges")
            .field("edge_count", &self.len())
            .finish()
    }
}

impl SchNetEdges {
    /// Source-atom indices, shape `[E]`.
    pub fn src(&self) -> &IntTensor<1> {
        &self.src
    }

    /// Destination-atom indices, shape `[E]`.
    pub fn dst(&self) -> &IntTensor<1> {
        &self.dst
    }

    /// Pairwise distances in Ångström, shape `[E]`.
    pub fn distances(&self) -> &Tensor<1> {
        &self.distances
    }

    /// Number of directed neighbor pairs `E` (always at least 1 when the
    /// edge block is present).
    pub fn len(&self) -> usize {
        self.src.numel()
    }

    /// Always `false`: an empty edge block is represented as `None`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A packed batch of molecules on one device: atoms, directed neighbor
/// pairs, molecule membership, and the shared targets.
#[derive(Clone)]
pub struct SchNetBatch {
    z: IntTensor<1>,
    batch_index: IntTensor<1>,
    edges: Option<SchNetEdges>,
    values: Tensor<2>,
    mask: Tensor<2>,
    mask_sum: f32,
    num_molecules: usize,
    target_width: usize,
}

impl std::fmt::Debug for SchNetBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchNetBatch")
            .field("molecules", &self.num_molecules)
            .field("atoms", &self.num_atoms())
            .field("edges", &self.num_edges())
            .field("target_width", &self.target_width)
            .finish()
    }
}

impl SchNetBatch {
    /// Validates the host arrays and builds the packed batch on `device`.
    ///
    /// `values` and `mask` are row-major `[B, target_width]` host arrays
    /// (the same values/mask convention as
    /// [`RegressionSample`](crate::RegressionSample): absent slots are
    /// `0.0` with mask `0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when:
    /// - `target_width` is zero or `num_molecules` is zero;
    /// - the batch has no atoms, or `batch_index` does not match the atom
    ///   count;
    /// - an atomic number is outside `1..=118`;
    /// - a `batch_index` entry is not below `num_molecules`;
    /// - the edge arrays disagree in length, or an edge endpoint is not
    ///   below the atom count;
    /// - an edge connects two atoms of different molecules (edges must stay
    ///   inside one molecule; message passing never crosses molecule
    ///   boundaries);
    /// - a distance is not finite;
    /// - `values`/`mask` do not hold `num_molecules * target_width`
    ///   elements, or a mask value is not `0.0` or `1.0`;
    /// - an index exceeds the `i32` range of the device index dtype.
    ///
    /// Returns [`ModelError::Tensor`] when tensor ingress fails (for
    /// example non-finite target values).
    pub fn from_host(
        host: &SchNetHostBatch,
        values: Vec<f32>,
        mask: Vec<f32>,
        target_width: usize,
        device: &Device,
    ) -> ModelResult<Self> {
        if target_width == 0 {
            return Err(invalid("target_width must be positive"));
        }
        let num_molecules = host.num_molecules;
        if num_molecules == 0 {
            return Err(invalid("a batch must hold at least one molecule"));
        }
        let num_atoms = host.atomic_numbers.len();
        if num_atoms == 0 {
            return Err(invalid("a batch must hold at least one atom"));
        }
        if host.batch_index.len() != num_atoms {
            return Err(invalid(format!(
                "batch_index holds {} entries for {num_atoms} atoms",
                host.batch_index.len()
            )));
        }
        for (atom, &atomic_number) in host.atomic_numbers.iter().enumerate() {
            if !(1..=MAX_ATOMIC_NUMBER).contains(&atomic_number) {
                return Err(invalid(format!(
                    "atom {atom} has atomic number {atomic_number}, expected 1..={MAX_ATOMIC_NUMBER}"
                )));
            }
        }
        for (atom, &molecule) in host.batch_index.iter().enumerate() {
            if molecule >= num_molecules {
                return Err(invalid(format!(
                    "atom {atom} belongs to molecule {molecule}, outside 0..{num_molecules}"
                )));
            }
        }

        let num_edges = host.edge_src.len();
        if host.edge_dst.len() != num_edges || host.distances.len() != num_edges {
            return Err(invalid(format!(
                "edge arrays disagree: {} sources, {} destinations, {} distances",
                num_edges,
                host.edge_dst.len(),
                host.distances.len()
            )));
        }
        for edge in 0..num_edges {
            for (role, endpoint) in [
                ("source", host.edge_src[edge]),
                ("destination", host.edge_dst[edge]),
            ] {
                if endpoint >= num_atoms {
                    return Err(invalid(format!(
                        "edge {edge} {role} {endpoint} is outside 0..{num_atoms}"
                    )));
                }
            }
        }
        // Molecule isolation: both endpoints of an edge must belong to the
        // same molecule, so message passing can never cross a molecule
        // boundary.
        for edge in 0..num_edges {
            let source = host.edge_src[edge];
            let destination = host.edge_dst[edge];
            if host.batch_index[source] != host.batch_index[destination] {
                return Err(invalid(format!(
                    "edge {edge} connects atom {source} (molecule {}) to atom {destination} (molecule {})",
                    host.batch_index[source], host.batch_index[destination]
                )));
            }
        }
        if let Some(index) = host.distances.iter().position(|d| !d.is_finite()) {
            return Err(invalid(format!("edge {index} has a non-finite distance")));
        }

        let expected_targets = num_molecules
            .checked_mul(target_width)
            .ok_or_else(|| invalid("target element count overflows usize"))?;
        if values.len() != expected_targets || mask.len() != expected_targets {
            return Err(invalid(format!(
                "targets need {expected_targets} elements ({num_molecules} molecules × {target_width} targets), got {} values and {} mask entries",
                values.len(),
                mask.len()
            )));
        }
        if let Some(index) = mask.iter().position(|&m| m != 0.0 && m != 1.0) {
            return Err(invalid(format!(
                "mask entry {index} is {}, expected 0.0 or 1.0",
                mask[index]
            )));
        }
        let mask_sum: f32 = mask.iter().sum();

        let z = IntTensor::<1>::from_data(
            host.atomic_numbers.iter().map(|&z| i32::from(z)).collect(),
            TensorShape::new(vec![num_atoms])?,
            device,
        )?;
        let batch_index = IntTensor::<1>::from_data(
            host.batch_index
                .iter()
                .map(|&m| index_as_i32(m, "batch_index"))
                .collect::<ModelResult<Vec<i32>>>()?,
            TensorShape::new(vec![num_atoms])?,
            device,
        )?;
        let edges = if num_edges == 0 {
            None
        } else {
            let src = IntTensor::<1>::from_data(
                host.edge_src
                    .iter()
                    .map(|&s| index_as_i32(s, "edge_src"))
                    .collect::<ModelResult<Vec<i32>>>()?,
                TensorShape::new(vec![num_edges])?,
                device,
            )?;
            let dst = IntTensor::<1>::from_data(
                host.edge_dst
                    .iter()
                    .map(|&d| index_as_i32(d, "edge_dst"))
                    .collect::<ModelResult<Vec<i32>>>()?,
                TensorShape::new(vec![num_edges])?,
                device,
            )?;
            let distances = Tensor::<1>::from_data(
                host.distances.clone(),
                TensorShape::new(vec![num_edges])?,
                device,
            )?;
            Some(SchNetEdges {
                src,
                dst,
                distances,
            })
        };

        let target_shape = TensorShape::new(vec![num_molecules, target_width])?;
        let values = Tensor::<2>::from_data(values, target_shape.clone(), device)?;
        let mask = Tensor::<2>::from_data(mask, target_shape, device)?;

        Ok(Self {
            z,
            batch_index,
            edges,
            values,
            mask,
            mask_sum,
            num_molecules,
            target_width,
        })
    }

    /// Atomic numbers, shape `[N]`.
    pub fn z(&self) -> &IntTensor<1> {
        &self.z
    }

    /// Molecule index of every atom, shape `[N]`.
    pub fn batch_index(&self) -> &IntTensor<1> {
        &self.batch_index
    }

    /// Directed neighbor pairs, or `None` when the batch has no pair
    /// within the cutoff.
    pub fn edges(&self) -> Option<&SchNetEdges> {
        self.edges.as_ref()
    }

    /// Target values, shape `[B, target_width]` (absent slots `0.0`).
    pub fn values(&self) -> &Tensor<2> {
        &self.values
    }

    /// Presence mask matching [`SchNetBatch::values`], shape
    /// `[B, target_width]`.
    pub fn mask(&self) -> &Tensor<2> {
        &self.mask
    }

    /// Host-side total presence weight (`Σm`) for the skip decision.
    pub fn mask_sum(&self) -> f32 {
        self.mask_sum
    }

    /// Number of molecules `B`.
    pub fn num_molecules(&self) -> usize {
        self.num_molecules
    }

    /// Number of atoms `N`.
    pub fn num_atoms(&self) -> usize {
        self.z.numel()
    }

    /// Number of directed neighbor pairs `E` (zero when `edges` is `None`).
    pub fn num_edges(&self) -> usize {
        self.edges.as_ref().map_or(0, SchNetEdges::len)
    }

    /// Target width `T`.
    pub fn target_width(&self) -> usize {
        self.target_width
    }
}

fn invalid(reason: impl Into<String>) -> ModelError {
    ModelError::InvalidConfig {
        reason: reason.into(),
    }
}

fn index_as_i32(index: usize, name: &str) -> ModelResult<i32> {
    i32::try_from(index).map_err(|_| invalid(format!("{name} entry {index} exceeds i32")))
}
