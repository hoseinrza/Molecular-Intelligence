//! Continuous-filter convolution (cfconv).
//!
//! The central SchNet operation maps atom features `x [N, F]` to new atom
//! features `x' [N, F]` through the learned distance filter:
//!
//! ```text
//! x'_i = Σ_j x_j ⊙ W(r_ij)
//! W(r_ij) = f_cut(r_ij) · FilterNet(φ(r_ij))
//! ```
//!
//! where the sum runs over the directed neighbor pairs `j → i` listed in
//! the batch's edge block (source `j`, destination `i`), `φ(r)` is the
//! Gaussian radial basis expansion ([`crate::schnet::rbf`]), `f_cut` the
//! cosine cutoff envelope, and `FilterNet` a two-layer shifted-softplus
//! network `R → F_filters → F_filters`:
//!
//! ```text
//! FilterNet(φ) = W₂ · shifted_softplus(W₁ φ + b₁)        (W₂ has no bias)
//! ```
//!
//! To support a filter width `num_filters` independent of the hidden
//! width `hidden_channels`, the convolution projects the atom features
//! into filter space before the elementwise product and back afterwards:
//!
//! ```text
//! p_j       = W_in x_j                       [N, F_filters]
//! w_e       = f_cut(r_e) · FilterNet(φ(r_e)) [E, F_filters]
//! m_e       = p_{src(e)} ⊙ w_e               [E, F_filters]
//! a_i       = Σ_{e: dst(e) = i} m_e          [N, F_filters]
//! x'_i      = W_out a_i                      [N, F]
//! ```
//!
//! `W_in` and `W_out` carry no bias. The destination accumulation is
//! [`select_assign_add`]: repeated destinations add up in the forward
//! pass, and the backward pass routes each edge's gradient to its
//! destination (so every source feature and filter parameter receives
//! the summed gradient of all edges it contributed to).
//!
//! # Edge-less batches
//!
//! [`TensorShape`] forbids empty dimensions, so a batch with no neighbor
//! pairs carries `edges == None`. The convolution then returns the zero
//! feature matrix `[N, F]`: no message is sent, and no host round-trip is
//! needed to decide. Message passing never crosses molecule boundaries
//! because [`crate::SchNetBatch::from_host`] rejects edges whose endpoints
//! belong to different molecules.
//!
//! # No host round-trips
//!
//! Every step is a tensor composition on the features' own device
//! (`select`, `broadcast_mul`, `mul`, `select_assign_add`, `matmul`), so
//! the forward pass stays inside Burn's autodiff graph.

use crate::batch::SchNetEdges;
use crate::error::ModelResult;
use crate::init::SplitMix64;
use crate::schnet::layers::{Linear, ParamCursor, push_linear_values};
use crate::schnet::rbf::{GaussianRbf, cosine_cutoff};
use mi_tensor::operations::{
    broadcast_mul, mul, select, select_assign_add, shifted_softplus, unsqueeze,
};
use mi_tensor::{Device, Tensor, TensorShape};

/// Two-layer filter network `R → F_filters → F_filters` mapping radial
/// features to per-edge filter vectors.
///
/// The hidden layer applies shifted softplus; the output projection has
/// no bias.
#[derive(Clone)]
pub(crate) struct FilterNetwork {
    first: Linear,
    second: Linear,
}

impl FilterNetwork {
    /// Appends host-side initial values (first layer weight+bias, second
    /// layer weight only) to `values`.
    pub(crate) fn push_values(
        values: &mut Vec<Vec<f32>>,
        rng: &mut SplitMix64,
        num_gaussians: usize,
        num_filters: usize,
    ) {
        push_linear_values(values, rng, num_gaussians, num_filters, true);
        push_linear_values(values, rng, num_filters, num_filters, false);
    }

    /// Builds the filter network from the next snapshot tensors.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::InvalidConfig`] for a snapshot layout
    /// mismatch and [`crate::ModelError::Tensor`] for device ingress or
    /// gradient-tracking failures.
    pub(crate) fn from_cursor(
        cursor: &mut ParamCursor<'_>,
        num_gaussians: usize,
        num_filters: usize,
        name: &str,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let first = Linear::from_cursor(
            cursor,
            num_gaussians,
            num_filters,
            true,
            &format!("{name}.0"),
            device,
            tracked,
        )?;
        let second = Linear::from_cursor(
            cursor,
            num_filters,
            num_filters,
            false,
            &format!("{name}.2"),
            device,
            tracked,
        )?;
        Ok(Self { first, second })
    }

    /// Maps radial features `[E, R]` to filter vectors `[E, F_filters]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for shape or backend
    /// failures.
    pub(crate) fn forward(&self, radial: &Tensor<2>) -> ModelResult<Tensor<2>> {
        let hidden = shifted_softplus(&self.first.forward(radial)?);
        self.second.forward(&hidden)
    }

    /// Mutable references to the parameters: first weight, first bias,
    /// second weight.
    fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = self.first.parameters_mut();
        parameters.extend(self.second.parameters_mut());
        parameters
    }

    /// Shared references to the parameters, in the same order as
    /// [`FilterNetwork::parameters_mut`].
    fn parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = self.first.parameters();
        parameters.extend(self.second.parameters());
        parameters
    }
}

/// The continuous-filter convolution layer.
///
/// Projects atom features into filter space (`input`), mixes them with
/// cutoff-weighted distance filters along the directed edges, accumulates
/// at destinations, and projects back to the hidden width (`output`).
#[derive(Clone)]
pub(crate) struct CfConv {
    input: Linear,
    filter: FilterNetwork,
    output: Linear,
    output_channels: usize,
}

impl CfConv {
    /// Appends host-side initial values in consumption order:
    /// `input.weight`, `filter.0.weight`, `filter.0.bias`,
    /// `filter.2.weight`, `output.weight`.
    pub(crate) fn push_values(
        values: &mut Vec<Vec<f32>>,
        rng: &mut SplitMix64,
        num_gaussians: usize,
        hidden_channels: usize,
        num_filters: usize,
    ) {
        push_linear_values(values, rng, hidden_channels, num_filters, false);
        FilterNetwork::push_values(values, rng, num_gaussians, num_filters);
        push_linear_values(values, rng, num_filters, hidden_channels, false);
    }

    /// Builds the convolution from the next snapshot tensors.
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
        name: &str,
        device: &Device,
        tracked: bool,
    ) -> ModelResult<Self> {
        let input = Linear::from_cursor(
            cursor,
            hidden_channels,
            num_filters,
            false,
            &format!("{name}.input"),
            device,
            tracked,
        )?;
        let filter = FilterNetwork::from_cursor(
            cursor,
            num_gaussians,
            num_filters,
            &format!("{name}.filter"),
            device,
            tracked,
        )?;
        let output = Linear::from_cursor(
            cursor,
            num_filters,
            hidden_channels,
            false,
            &format!("{name}.output"),
            device,
            tracked,
        )?;
        Ok(Self {
            input,
            filter,
            output,
            output_channels: hidden_channels,
        })
    }

    /// Applies the continuous-filter convolution to atom features
    /// `features [N, hidden_channels]`.
    ///
    /// Returns `[N, hidden_channels]`. When `edges` is `None`, no edge
    /// exists and the result is the zero matrix.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Tensor`] for shape or backend
    /// failures.
    pub(crate) fn forward(
        &self,
        features: &Tensor<2>,
        edges: Option<&SchNetEdges>,
        rbf: &GaussianRbf,
    ) -> ModelResult<Tensor<2>> {
        let num_atoms = features.shape().dims()[0];
        let Some(edges) = edges else {
            return Ok(Tensor::<2>::zeros(
                TensorShape::new(vec![num_atoms, self.output_channels])?,
                &features.device(),
            )?);
        };

        let distances = edges.distances(); // [E]
        let radial = rbf.expand(distances)?; // [E, R]
        let filters = self.filter.forward(&radial)?; // [E, F_filters]
        let envelope = cosine_cutoff(distances, rbf.cutoff())?; // [E]
        let envelope_column = unsqueeze::<1, 2>(&envelope, 1)?; // [E, 1]
        let weights = broadcast_mul(&filters, &envelope_column)?; // [E, F_filters]

        let projected = self.input.forward(features)?; // [N, F_filters]
        let filter_width = projected.shape().dims()[1];
        let neighbor_features = select(&projected, 0, edges.src())?; // [E, F_filters]
        let messages = mul(&neighbor_features, &weights)?; // [E, F_filters]

        let zeros = Tensor::<2>::zeros(
            TensorShape::new(vec![num_atoms, filter_width])?,
            &features.device(),
        )?;
        let aggregated = select_assign_add(&zeros, 0, edges.dst(), &messages)?; // [N, F_filters]
        self.output.forward(&aggregated)
    }

    /// Mutable references to the parameters: `input.weight`,
    /// `filter.0.weight`, `filter.0.bias`, `filter.2.weight`,
    /// `output.weight`.
    pub(crate) fn parameters_mut(&mut self) -> Vec<&mut Tensor<2>> {
        let mut parameters = self.input.parameters_mut();
        parameters.extend(self.filter.parameters_mut());
        parameters.extend(self.output.parameters_mut());
        parameters
    }

    /// Shared references to the parameters, in the same order as
    /// [`CfConv::parameters_mut`].
    pub(crate) fn parameters(&self) -> Vec<&Tensor<2>> {
        let mut parameters = self.input.parameters();
        parameters.extend(self.filter.parameters());
        parameters.extend(self.output.parameters());
        parameters
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{SchNetBatch, SchNetHostBatch};
    use mi_tensor::Cpu;
    use mi_tensor::operations::sum_all;

    const CUTOFF: f32 = 2.0;
    const NUM_GAUSSIANS: usize = 3;
    const HIDDEN: usize = 2;
    const FILTERS: usize = 2;

    fn edges_for(edges: &[(usize, usize, f32)], device: &Device) -> SchNetEdges {
        let host = SchNetHostBatch {
            atomic_numbers: vec![1; 3],
            edge_src: edges.iter().map(|&(source, _, _)| source).collect(),
            edge_dst: edges
                .iter()
                .map(|&(_, destination, _)| destination)
                .collect(),
            distances: edges.iter().map(|&(_, _, distance)| distance).collect(),
            batch_index: vec![0, 0, 0],
            num_molecules: 1,
        };
        let batch =
            SchNetBatch::from_host(&host, vec![0.0; HIDDEN], vec![1.0; HIDDEN], HIDDEN, device)
                .unwrap();
        batch.edges().unwrap().clone()
    }

    /// A cfconv whose `input`, `filter.2` and `output` weights are
    /// identities and whose `filter.0` weight is zero: the per-edge
    /// filter is then the constant `shifted_softplus([0.5, −0.5])`
    /// scaled by the cutoff envelope, which the tests evaluate in closed
    /// form on the host.
    fn identity_cfconv(device: &Device, tracked: bool) -> CfConv {
        let values = vec![
            vec![1.0, 0.0, 0.0, 1.0],           // input.weight [2, 2]
            vec![0.0; NUM_GAUSSIANS * FILTERS], // filter.0.weight [3, 2]
            vec![0.5, -0.5],                    // filter.0.bias [1, 2]
            vec![1.0, 0.0, 0.0, 1.0],           // filter.2.weight [2, 2]
            vec![1.0, 0.0, 0.0, 1.0],           // output.weight [2, 2]
        ];
        let mut cursor = ParamCursor::new(&values);
        CfConv::from_cursor(
            &mut cursor,
            NUM_GAUSSIANS,
            HIDDEN,
            FILTERS,
            "cfconv",
            device,
            tracked,
        )
        .unwrap()
    }

    fn shifted_softplus_host(x: f32) -> f32 {
        (1.0 + x.exp()).ln() - std::f32::consts::LN_2
    }

    fn cutoff_host(distance: f32) -> f32 {
        if distance < CUTOFF {
            0.5 * ((std::f32::consts::PI * distance / CUTOFF).cos() + 1.0)
        } else {
            0.0
        }
    }

    /// Host filter vector `w(d) = f_cut(d) · [s0, s1]` for the identity
    /// cfconv.
    fn filter_weight_host(distance: f32) -> [f32; HIDDEN] {
        let envelope = cutoff_host(distance);
        [
            shifted_softplus_host(0.5) * envelope,
            shifted_softplus_host(-0.5) * envelope,
        ]
    }

    fn features(device: &Device, tracked: bool) -> Tensor<2> {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor =
            Tensor::<2>::from_data(data, TensorShape::new(vec![3, HIDDEN]).unwrap(), device)
                .unwrap();
        if tracked {
            tensor.require_grad().unwrap()
        } else {
            tensor
        }
    }

    #[test]
    fn forward_matches_closed_form_and_accumulates_repeated_destinations() {
        let device = Cpu::inference();
        let conv = identity_cfconv(&device, false);
        let rbf = GaussianRbf::new(NUM_GAUSSIANS, CUTOFF, &device).unwrap();
        // Edges: 0→1 at 0.5 Å, 2→1 at 1.0 Å (destination 1 receives two
        // messages), 1→0 at 1.5 Å. Atom 2 is only ever a source.
        let edges = edges_for(&[(0, 1, 0.5), (2, 1, 1.0), (1, 0, 1.5)], &device);
        let x = features(&device, false);
        let output = conv.forward(&x, Some(&edges), &rbf).unwrap();
        assert_eq!(output.shape().dims(), &[3, HIDDEN]);

        let x_rows = [[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let w_05 = filter_weight_host(0.5);
        let w_10 = filter_weight_host(1.0);
        let w_15 = filter_weight_host(1.5);
        let expected = vec![
            // atom 0: message from 1 at 1.5 Å
            x_rows[1][0] * w_15[0],
            x_rows[1][1] * w_15[1],
            // atom 1: message from 0 at 0.5 Å + message from 2 at 1.0 Å
            x_rows[0][0] * w_05[0] + x_rows[2][0] * w_10[0],
            x_rows[0][1] * w_05[1] + x_rows[2][1] * w_10[1],
            // atom 2: never a destination
            0.0,
            0.0,
        ];
        let actual = output.to_vec().unwrap();
        for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= 1e-5 + 1e-5 * e.abs(),
                "element {index}: actual {a} versus expected {e}"
            );
        }
        // Repeated destination accumulated both messages (not overwritten).
        assert!(actual[2].abs() > 1e-3 && actual[3].abs() > 1e-3);
    }

    #[test]
    fn forward_respects_directed_src_dst_convention() {
        let device = Cpu::inference();
        let conv = identity_cfconv(&device, false);
        let rbf = GaussianRbf::new(NUM_GAUSSIANS, CUTOFF, &device).unwrap();
        let x = features(&device, false);
        let forward_edges = edges_for(&[(0, 1, 0.5)], &device);
        let output = conv.forward(&x, Some(&forward_edges), &rbf).unwrap();
        let values = output.to_vec().unwrap();
        // Destination 1 receives the message; source 0 and idle atom 2 do not.
        let w = filter_weight_host(0.5);
        assert!((values[2] - 1.0 * w[0]).abs() < 1e-5);
        assert!((values[3] - 2.0 * w[1]).abs() < 1e-5);
        assert_eq!(&values[..2], &[0.0, 0.0]);
        assert_eq!(&values[4..], &[0.0, 0.0]);

        // Reversing the direction moves the message to atom 0.
        let reversed_edges = edges_for(&[(1, 0, 0.5)], &device);
        let reversed = conv
            .forward(&x, Some(&reversed_edges), &rbf)
            .unwrap()
            .to_vec()
            .unwrap();
        assert!((reversed[0] - 3.0 * w[0]).abs() < 1e-5);
        assert!((reversed[1] - 4.0 * w[1]).abs() < 1e-5);
        assert_eq!(&reversed[2..], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn without_edges_the_convolution_returns_zeros() {
        let device = Cpu::inference();
        let conv = identity_cfconv(&device, false);
        let rbf = GaussianRbf::new(NUM_GAUSSIANS, CUTOFF, &device).unwrap();
        let x = features(&device, false);
        let output = conv.forward(&x, None, &rbf).unwrap();
        assert_eq!(output.shape().dims(), &[3, HIDDEN]);
        assert_eq!(output.to_vec().unwrap(), vec![0.0; 6]);
    }

    #[test]
    fn gradients_reach_sources_and_accumulate_at_repeated_destinations() {
        let device = Cpu::training();
        let conv = identity_cfconv(&device, true);
        let rbf = GaussianRbf::new(NUM_GAUSSIANS, CUTOFF, &device).unwrap();
        let edges = edges_for(&[(0, 1, 0.5), (2, 1, 1.0), (1, 0, 1.5)], &device);
        let x = features(&device, true);
        let output = conv.forward(&x, Some(&edges), &rbf).unwrap();
        let loss = sum_all(&output).unwrap();
        let gradients = loss.backward().unwrap();

        // d Σy / dx_j = Σ_{e: src(e) = j} w(d_e): source 0 feeds 0→1,
        // source 1 feeds 1→0, source 2 feeds 2→1. The repeated destination
        // (atom 1) does not mix the source gradients.
        let w_05 = filter_weight_host(0.5);
        let w_10 = filter_weight_host(1.0);
        let w_15 = filter_weight_host(1.5);
        let x_grad = x.grad(&gradients).unwrap().to_vec().unwrap();
        let expected = vec![w_05[0], w_05[1], w_15[0], w_15[1], w_10[0], w_10[1]];
        for (index, (actual, expected)) in x_grad.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-4 + 1e-4 * expected.abs(),
                "x gradient {index}: actual {actual} versus expected {expected}"
            );
        }

        // Filter bias gradient: dL/db_k = σ(b_k) · Σ_e x_src(e),k · f_cut(d_e).
        let sigma = |v: f32| 1.0 / (1.0 + (-v).exp());
        let x_rows = [[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let edge_sources = [0usize, 2, 1];
        let edge_distances = [0.5f32, 1.0, 1.5];
        let bias_expected: Vec<f32> = [0.5f32, -0.5]
            .iter()
            .enumerate()
            .map(|(channel, &bias)| {
                let sum: f32 = edge_sources
                    .iter()
                    .zip(edge_distances)
                    .map(|(&source, distance)| x_rows[source][channel] * cutoff_host(distance))
                    .sum();
                sigma(bias) * sum
            })
            .collect();
        let parameters = conv.parameters();
        assert_eq!(parameters.len(), 5);
        let mut grads = Vec::new();
        for (name, parameter) in [
            "input.weight",
            "filter.0.weight",
            "filter.0.bias",
            "filter.2.weight",
            "output.weight",
        ]
        .iter()
        .zip(parameters)
        {
            let grad = parameter
                .grad(&gradients)
                .unwrap_or_else(|| panic!("{name} received no gradient"))
                .to_vec()
                .unwrap();
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "{name} gradient not finite"
            );
            assert!(
                grad.iter().any(|g| g.abs() > 0.0),
                "{name} gradient is identically zero"
            );
            grads.push(grad);
        }
        let bias_grad = &grads[2];
        for (index, (actual, expected)) in bias_grad.iter().zip(&bias_expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-4 + 1e-4 * expected.abs(),
                "filter bias gradient {index}: actual {actual} versus expected {expected}"
            );
        }
    }
}
