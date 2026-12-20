//! Cutoff neighbor graphs and packed batches for distance-based models.
//!
//! SchNet-style message passing needs, for every molecule, the directed
//! atom pairs within a cutoff radius and their distances. This module
//! computes that discrete preprocessing on the **host** in `f64`
//! (mirroring [`geometry`](crate::geometry)'s conventions) and packs
//! several molecules into one batch with global atom indices.
//!
//! # Semantics
//!
//! - **Directed pairs, no self-loops.** For every ordered pair `(i, j)`
//!   with `i != j` and `r_ij < cutoff`, one edge is emitted. Pairs are
//!   ordered deterministically: by source atom, then destination atom.
//! - **Strict cutoff.** The boundary `r == cutoff` is excluded; the
//!   smooth cutoff envelope of the model vanishes there anyway, so no
//!   signal is lost.
//! - **Every atom placed.** Positions are required for every atom; a
//!   partially placed molecule is rejected with
//!   [`FeaturizationError::MissingPosition`], never zero-filled.
//! - **Cutoff validation.** The cutoff must be finite and positive;
//!   otherwise [`FeaturizationError::InvalidCutoff`] is returned.
//! - **Distances narrow to `f32`** at packing time — well below the
//!   accuracy of any source geometry, matching `distance_matrix`.
//! - **Edge-less molecules are valid.** A monoatomic molecule (or one
//!   whose neighbors all lie beyond the cutoff) yields empty edge lists;
//!   the packed batch then has no edges for it. The tensor layer's
//!   zero-dimension ban is handled one layer up: the model batch stores
//!   `edges == None` when the whole batch has no edge.
//!
//! The output types are host-side only: [`PackedGraph`] has the same
//! fields as `mi_models::SchNetHostBatch`, which the model layer converts
//! to device tensors.

use crate::error::{FeaturizationError, FeaturizationResult};
use mi_chemistry::Molecule;

/// One molecule's directed cutoff neighbor graph, on the host.
///
/// `edge_src[k] -> edge_dst[k]` with distance `distances[k]` (Ångström,
/// `f64`) for every ordered pair `i != j` with `r_ij < cutoff`, ordered
/// by source then destination atom. Local atom indices are in
/// `0..atomic_numbers.len()`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CutoffGraph {
    /// Atomic numbers of the molecule's atoms, in atom order.
    pub atomic_numbers: Vec<u8>,
    /// Local source-atom index of every directed pair.
    pub edge_src: Vec<usize>,
    /// Local destination-atom index of every directed pair.
    pub edge_dst: Vec<usize>,
    /// Distance in Ångström of every directed pair.
    pub distances: Vec<f64>,
}

impl CutoffGraph {
    /// Number of atoms in the molecule.
    pub fn num_atoms(&self) -> usize {
        self.atomic_numbers.len()
    }

    /// Number of directed neighbor pairs.
    pub fn num_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// A packed batch of cutoff graphs, on the host, before device transfer.
///
/// Atoms of all molecules are concatenated in input order; edge indices
/// are shifted to **global** atom indices; `batch_index[k]` names the
/// molecule atom `k` belongs to. Field-for-field the same data as
/// `mi_models::SchNetHostBatch`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PackedGraph {
    /// Atomic numbers of every atom in the batch, in molecule then atom
    /// order.
    pub atomic_numbers: Vec<u8>,
    /// Global source-atom index of every directed pair.
    pub edge_src: Vec<usize>,
    /// Global destination-atom index of every directed pair.
    pub edge_dst: Vec<usize>,
    /// Distance in Ångström of every directed pair, narrowed to `f32`.
    pub distances: Vec<f32>,
    /// Molecule index of every atom, in `0..num_molecules`.
    pub batch_index: Vec<usize>,
    /// Number of molecules packed into the batch.
    pub num_molecules: usize,
}

impl PackedGraph {
    /// Number of atoms `N` in the batch.
    pub fn num_atoms(&self) -> usize {
        self.atomic_numbers.len()
    }

    /// Number of directed neighbor pairs `E` in the batch.
    pub fn num_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// Builds one molecule's directed cutoff neighbor graph.
///
/// Emits every ordered pair `(i, j)` with `i != j` and `r_ij < cutoff`,
/// in `(i, j)` lexicographic order. Distances are computed in `f64` from
/// the atoms' Cartesian positions (Ångström).
///
/// # Errors
///
/// Returns [`FeaturizationError::InvalidCutoff`] when `cutoff` is not
/// finite and positive, and [`FeaturizationError::MissingPosition`]
/// naming the first atom without a position.
pub fn cutoff_graph(molecule: &Molecule, cutoff: f64) -> FeaturizationResult<CutoffGraph> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(FeaturizationError::InvalidCutoff(cutoff));
    }
    let atoms = molecule.atoms();
    let mut positions = Vec::with_capacity(atoms.len());
    for (index, atom) in atoms.iter().enumerate() {
        let position = atom
            .position()
            .ok_or(FeaturizationError::MissingPosition { atom_index: index })?;
        positions.push(position.components());
    }
    let atomic_numbers: Vec<u8> = atoms.iter().map(|atom| atom.atomic_number()).collect();

    let mut edge_src = Vec::new();
    let mut edge_dst = Vec::new();
    let mut distances = Vec::new();
    for (source, &(x_i, y_i, z_i)) in positions.iter().enumerate() {
        for (destination, &(x_j, y_j, z_j)) in positions.iter().enumerate() {
            if source == destination {
                continue;
            }
            let (dx, dy, dz) = (x_i - x_j, y_i - y_j, z_i - z_j);
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            if distance < cutoff {
                edge_src.push(source);
                edge_dst.push(destination);
                distances.push(distance);
            }
        }
    }
    Ok(CutoffGraph {
        atomic_numbers,
        edge_src,
        edge_dst,
        distances,
    })
}

/// Packs per-molecule cutoff graphs into one batch.
///
/// Molecules keep their input order: atoms are concatenated, each edge's
/// endpoints are shifted by the molecule's atom offset, and every atom
/// records its molecule index. Distances narrow from `f64` to `f32`.
///
/// The empty slice produces an empty batch (`num_molecules == 0`); the
/// model layer rejects empty batches, so this function itself is
/// infallible.
pub fn pack_graphs(graphs: &[CutoffGraph]) -> PackedGraph {
    let total_atoms: usize = graphs.iter().map(CutoffGraph::num_atoms).sum();
    let total_edges: usize = graphs.iter().map(CutoffGraph::num_edges).sum();
    let mut packed = PackedGraph {
        atomic_numbers: Vec::with_capacity(total_atoms),
        edge_src: Vec::with_capacity(total_edges),
        edge_dst: Vec::with_capacity(total_edges),
        distances: Vec::with_capacity(total_edges),
        batch_index: Vec::with_capacity(total_atoms),
        num_molecules: graphs.len(),
    };
    let mut atom_offset = 0usize;
    for (molecule_index, graph) in graphs.iter().enumerate() {
        packed
            .atomic_numbers
            .extend_from_slice(&graph.atomic_numbers);
        packed
            .batch_index
            .extend(std::iter::repeat_n(molecule_index, graph.num_atoms()));
        for ((&source, &destination), &distance) in graph
            .edge_src
            .iter()
            .zip(&graph.edge_dst)
            .zip(&graph.distances)
        {
            packed.edge_src.push(atom_offset + source);
            packed.edge_dst.push(atom_offset + destination);
            packed.distances.push(distance as f32);
        }
        atom_offset += graph.num_atoms();
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FeaturizationError;
    use mi_chemistry::{Atom, ChemicalElement, Position};

    fn element(symbol: &str) -> ChemicalElement {
        ChemicalElement::from_symbol(symbol).unwrap()
    }

    fn placed(symbol: &str, x: f64, y: f64, z: f64) -> Atom {
        Atom::new(element(symbol)).with_position(Position::new(x, y, z).unwrap())
    }

    /// Water with O at the origin and H at ±0.7572 on the y axis.
    fn water() -> Molecule {
        let mut molecule = Molecule::new().with_name("water");
        molecule.add_atom(placed("O", 0.0, 0.0, 0.0));
        molecule.add_atom(placed("H", 0.0, 0.7572, 0.0));
        molecule.add_atom(placed("H", 0.0, -0.7572, 0.0));
        molecule
    }

    #[test]
    fn water_neighbors_are_directed_and_deterministic() {
        let graph = cutoff_graph(&water(), 2.0).unwrap();
        assert_eq!(graph.atomic_numbers, vec![8, 1, 1]);
        // Every ordered pair i != j within 2.0 Å qualifies (O–H 0.7572,
        // H–H 1.5144), ordered by (source, destination):
        // (0,1) (0,2) (1,0) (1,2) (2,0) (2,1).
        assert_eq!(graph.edge_src, vec![0, 0, 1, 1, 2, 2]);
        assert_eq!(graph.edge_dst, vec![1, 2, 0, 2, 0, 1]);
        let expected_distances = [0.7572f64, 0.7572, 0.7572, 1.5144, 0.7572, 1.5144];
        for (actual, expected) in graph.distances.iter().zip(expected_distances) {
            assert!(
                (actual - expected).abs() < 1e-12,
                "distance {actual} versus {expected}"
            );
        }
        assert_eq!(graph.num_atoms(), 3);
        assert_eq!(graph.num_edges(), 6);
    }

    #[test]
    fn cutoff_is_strict_and_excludes_self_pairs() {
        // Two atoms exactly `cutoff` apart are excluded; self pairs never
        // appear even though their distance is zero.
        let mut molecule = Molecule::new();
        molecule.add_atom(placed("C", 0.0, 0.0, 0.0));
        molecule.add_atom(placed("C", 1.0, 0.0, 0.0));
        assert!(cutoff_graph(&molecule, 1.0).unwrap().num_edges() == 0);
        let graph = cutoff_graph(&molecule, 1.0 + 1e-9).unwrap();
        assert_eq!(graph.edge_src, vec![0, 1]);
        assert_eq!(graph.edge_dst, vec![1, 0]);
        assert!(graph.distances.iter().all(|&r| (r - 1.0).abs() < 1e-12));
    }

    #[test]
    fn monoatomic_molecule_has_no_edges() {
        let mut molecule = Molecule::new();
        molecule.add_atom(placed("He", 1.0, 2.0, 3.0));
        let graph = cutoff_graph(&molecule, 5.0).unwrap();
        assert_eq!(graph.atomic_numbers, vec![2]);
        assert!(graph.edge_src.is_empty());
        assert!(graph.edge_dst.is_empty());
        assert!(graph.distances.is_empty());
    }

    #[test]
    fn invalid_cutoff_and_missing_positions_are_rejected() {
        let molecule = water();
        for cutoff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            // Compare bit patterns so the NaN case is covered too.
            assert!(matches!(
                cutoff_graph(&molecule, cutoff),
                Err(FeaturizationError::InvalidCutoff(reported))
                    if reported.to_bits() == cutoff.to_bits()
            ));
        }
        let mut missing = Molecule::new();
        missing.add_atom(placed("O", 0.0, 0.0, 0.0));
        missing.add_atom(Atom::new(element("H")));
        assert_eq!(
            cutoff_graph(&missing, 2.0),
            Err(FeaturizationError::MissingPosition { atom_index: 1 })
        );
    }

    #[test]
    fn pack_graphs_shifts_edge_indices_and_records_membership() {
        let water_graph = cutoff_graph(&water(), 1.0).unwrap();
        // Within 1.0 Å only the O–H pairs qualify: 4 directed edges.
        assert_eq!(water_graph.num_edges(), 4);
        let mut helium = Molecule::new();
        helium.add_atom(placed("He", 0.0, 0.0, 0.0));
        let helium_graph = cutoff_graph(&helium, 1.0).unwrap();

        let packed = pack_graphs(&[water_graph, helium_graph]);
        assert_eq!(packed.num_molecules, 2);
        assert_eq!(packed.num_atoms(), 4);
        assert_eq!(packed.atomic_numbers, vec![8, 1, 1, 2]);
        assert_eq!(packed.batch_index, vec![0, 0, 0, 1]);
        assert_eq!(packed.num_edges(), 4);
        // Water edges keep their local indices (offset 0), ordered by
        // (source, destination): (0,1) (0,2) (1,0) (2,0). No edge touches
        // the helium atom.
        assert_eq!(packed.edge_src, vec![0, 0, 1, 2]);
        assert_eq!(packed.edge_dst, vec![1, 2, 0, 0]);
        assert!(packed.edge_src.iter().all(|&s| s < 3));
        assert!(packed.distances.iter().all(|&r| (r - 0.7572).abs() < 1e-5));

        // A second molecule after the helium shifts indices by its offset.
        let mut methane = Molecule::new();
        methane.add_atom(placed("C", 0.0, 0.0, 0.0));
        methane.add_atom(placed("H", 1.0, 0.0, 0.0));
        let methane_graph = cutoff_graph(&methane, 1.5).unwrap();
        let packed = pack_graphs(&[
            cutoff_graph(&water(), 1.0).unwrap(),
            cutoff_graph(&helium, 1.0).unwrap(),
            methane_graph,
        ]);
        assert_eq!(packed.num_molecules, 3);
        assert_eq!(packed.atomic_numbers, vec![8, 1, 1, 2, 6, 1]);
        assert_eq!(packed.batch_index, vec![0, 0, 0, 1, 2, 2]);
        // Methane's edges (global atoms 4 and 5) follow the water edges.
        assert_eq!(packed.edge_src[4..], [4, 5]);
        assert_eq!(packed.edge_dst[4..], [5, 4]);
    }

    #[test]
    fn packing_an_empty_slice_is_an_empty_batch() {
        let packed = pack_graphs(&[]);
        assert_eq!(packed.num_molecules, 0);
        assert_eq!(packed.num_atoms(), 0);
        assert_eq!(packed.num_edges(), 0);
    }
}
