//! Radial features of interatomic distances: Gaussian radial basis
//! expansion and the SchNet cosine cutoff envelope.
//!
//! # Conventions
//!
//! For `K = num_gaussians` centers over the cutoff radius `r_c`:
//!
//! ```text
//! μ_k = k · r_c / (K − 1)          k = 0, …, K − 1          (K ≥ 2)
//! μ_0 = r_c / 2                    when K = 1
//! σ   = r_c / (K − 1)              (K ≥ 2),   σ = r_c       (K = 1)
//! γ   = 1 / (2 σ²)
//! φ_k(d) = exp(−γ (d − μ_k)²)
//! ```
//!
//! That is: the centers are uniformly spaced over `[0, r_c]` (the first
//! center sits at zero distance, the last at the cutoff), the Gaussian
//! width equals the center spacing `σ = Δμ`, and the exponent carries the
//! conventional `1/(2σ²)` factor. The centers are fixed constants (not
//! trained), built once on the model's device at construction.
//!
//! The cutoff envelope is the SchNet cosine envelope:
//!
//! ```text
//! f_cut(r) = 0.5 · (cos(π r / r_c) + 1)   for r < r_c
//! f_cut(r) = 0                             for r ≥ r_c
//! ```
//!
//! It is evaluated as `0.5 · (cos(π · min(r, r_c) / r_c) + 1)`: clamping
//! the argument at `r_c` makes the cosine evaluate to `cos(π) = −1` for
//! every `r ≥ r_c`, so the envelope is exactly zero beyond the cutoff
//! (to f32 rounding) while remaining the smooth cosine inside. The
//! envelope is `C¹` at the boundary: its derivative
//! `−0.5 · (π / r_c) · sin(π r / r_c)` vanishes at `r = r_c`, and the
//! clamp passes zero gradient for `r > r_c`.
//!
//! Both functions are pure tensor compositions on the caller's device:
//! differentiable with respect to the distances and free of host
//! round-trips.

use crate::error::{ModelError, ModelResult};
use mi_tensor::operations::{
    add_scalar, broadcast_sub, clamp_max, cos, exp, mul, mul_scalar, unsqueeze,
};
use mi_tensor::{Device, Tensor, TensorError, TensorResult, TensorShape};

/// Centers and width of the Gaussian radial basis, computed in `f64` on
/// the host and narrowed to `f32`.
///
/// Returns `(centers, gamma)` following the module-level convention.
pub(crate) fn gaussian_parameters(num_gaussians: usize, cutoff: f32) -> (Vec<f32>, f32) {
    let r_c = f64::from(cutoff);
    let centers: Vec<f64> = if num_gaussians == 1 {
        vec![r_c / 2.0]
    } else {
        (0..num_gaussians)
            .map(|k| k as f64 * r_c / (num_gaussians - 1) as f64)
            .collect()
    };
    let sigma = if num_gaussians == 1 {
        r_c
    } else {
        r_c / (num_gaussians - 1) as f64
    };
    let gamma = 1.0 / (2.0 * sigma * sigma);
    (
        centers.into_iter().map(|c| c as f32).collect(),
        gamma as f32,
    )
}

/// Gaussian radial basis expansion of interatomic distances.
///
/// Holds the fixed centers `[1, K]` on the model's device and the width
/// constant `γ`. [`GaussianRbf::expand`] maps distances `[E]` to radial
/// features `[E, K]`.
#[derive(Clone)]
pub(crate) struct GaussianRbf {
    centers: Tensor<2>,
    gamma: f32,
    cutoff: f32,
}

impl GaussianRbf {
    /// Builds the expansion for `num_gaussians` centers over
    /// `[0, cutoff]` on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when `num_gaussians` is zero
    /// or `cutoff` is not finite and positive, and
    /// [`ModelError::Tensor`] for device ingress failures.
    pub(crate) fn new(num_gaussians: usize, cutoff: f32, device: &Device) -> ModelResult<Self> {
        if num_gaussians == 0 {
            return Err(ModelError::InvalidConfig {
                reason: "num_gaussians must be positive".into(),
            });
        }
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(ModelError::InvalidConfig {
                reason: format!("cutoff must be finite and positive, got {cutoff}"),
            });
        }
        let (centers, gamma) = gaussian_parameters(num_gaussians, cutoff);
        let centers =
            Tensor::<2>::from_data(centers, TensorShape::new(vec![1, num_gaussians])?, device)?;
        Ok(Self {
            centers,
            gamma,
            cutoff,
        })
    }

    /// Number of Gaussian basis functions `K` (test inspection helper).
    #[cfg(test)]
    pub(crate) fn num_gaussians(&self) -> usize {
        self.centers.shape().dims()[1]
    }

    /// Cutoff radius `r_c` in Ångström the centers span.
    pub(crate) fn cutoff(&self) -> f32 {
        self.cutoff
    }

    /// The centers `[1, K]`, read back to the host (test inspection
    /// helper).
    #[cfg(test)]
    pub(crate) fn centers_to_vec(&self) -> TensorResult<Vec<f32>> {
        self.centers.to_vec()
    }

    /// Expands distances `[E]` into Gaussian radial features `[E, K]`.
    ///
    /// `φ_k(d) = exp(−γ (d − μ_k)²)`, differentiable with respect to `d`.
    /// The result is finite for every finite distance: large `|d − μ_k|`
    /// simply underflows to zero.
    ///
    /// # Errors
    ///
    /// Returns shape errors from the underlying operations when the
    /// distance tensor is not rank one.
    pub(crate) fn expand(&self, distances: &Tensor<1>) -> TensorResult<Tensor<2>> {
        let column = unsqueeze::<1, 2>(distances, 1)?; // [E, 1]
        let difference = broadcast_sub(&column, &self.centers)?; // [E, K]
        let squared = mul(&difference, &difference)?; // [E, K]
        let exponent = mul_scalar(&squared, -self.gamma)?; // [E, K]
        exp(&exponent)
    }
}

/// The SchNet cosine cutoff envelope applied to distances `[E]`.
///
/// `f_cut(r) = 0.5 · (cos(π · min(r, r_c) / r_c) + 1)`: equals the
/// cosine envelope for `r < r_c` and vanishes (to f32 rounding) for
/// `r ≥ r_c`. Differentiable with respect to `r` inside the cutoff; the
/// gradient is zero beyond it.
///
/// # Errors
///
/// Returns [`TensorError::InvalidShape`] when `cutoff` is not finite and
/// positive.
pub(crate) fn cosine_cutoff(distances: &Tensor<1>, cutoff: f32) -> TensorResult<Tensor<1>> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(TensorError::InvalidShape(format!(
            "cutoff must be finite and positive, got {cutoff}"
        )));
    }
    let clamped = clamp_max(distances, cutoff)?;
    let angle = mul_scalar(&clamped, std::f32::consts::PI / cutoff)?;
    let cosine = cos(&angle)?;
    mul_scalar(&add_scalar(&cosine, 1.0)?, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ModelError;
    use mi_tensor::Cpu;
    use mi_tensor::operations::{add, broadcast_mul, sum_all};

    fn distances(data: &[f32], device: &Device) -> Tensor<1> {
        Tensor::<1>::from_data(
            data.to_vec(),
            TensorShape::new(vec![data.len()]).unwrap(),
            device,
        )
        .unwrap()
    }

    fn leaf_distances(data: &[f32]) -> Tensor<1> {
        distances(data, &Cpu::training()).require_grad().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance + tolerance * e.abs(),
                "element {i}: actual {a} versus expected {e}"
            );
        }
    }

    #[test]
    fn gaussian_parameters_follow_the_documented_convention() {
        let (centers, gamma) = gaussian_parameters(5, 5.0);
        assert_close(&centers, &[0.0, 1.25, 2.5, 3.75, 5.0], 1e-7);
        // sigma = 5 / 4 = 1.25, gamma = 1 / (2 * 1.25^2) = 0.32.
        assert!((gamma - 0.32).abs() < 1e-7, "gamma = {gamma}");

        // K = 1: midpoint center, width = cutoff.
        let (centers, gamma) = gaussian_parameters(1, 4.0);
        assert_close(&centers, &[2.0], 1e-7);
        assert!((gamma - 1.0 / 32.0).abs() < 1e-7, "gamma = {gamma}");
    }

    #[test]
    fn gaussian_rbf_matches_closed_form_at_reference_distances() {
        let device = Cpu::inference();
        let rbf = GaussianRbf::new(5, 5.0, &device).unwrap();
        assert_eq!(rbf.num_gaussians(), 5);
        assert_eq!(rbf.cutoff(), 5.0);
        assert_eq!(rbf.centers_to_vec().unwrap().len(), 5);

        // Distances: zero, intermediate, at a center, at the cutoff.
        let d = [0.0f32, 1.0, 2.5, 5.0];
        let features = rbf.expand(&distances(&d, &device)).unwrap();
        assert_eq!(features.shape().dims(), &[4, 5]);

        let (centers, gamma) = gaussian_parameters(5, 5.0);
        let mut expected = Vec::with_capacity(20);
        for &value in &d {
            for &center in &centers {
                let delta = value - center;
                expected.push((-gamma * delta * delta).exp());
            }
        }
        let actual = features.to_vec().unwrap();
        assert!(actual.iter().all(|v| v.is_finite()));
        assert_close(&actual, &expected, 1e-6);

        // Zero distance is exactly 1 at the first center (μ_0 = 0) and
        // decays for the others.
        assert!((actual[0] - 1.0).abs() < 1e-6);
        // Distance equal to the last center is exactly 1 there.
        assert!((actual[3 * 5 + 4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn single_gaussian_centers_at_midpoint_and_peaks_there() {
        let device = Cpu::inference();
        let rbf = GaussianRbf::new(1, 4.0, &device).unwrap();
        let features = rbf.expand(&distances(&[2.0], &device)).unwrap();
        assert_eq!(features.shape().dims(), &[1, 1]);
        assert!((features.to_vec().unwrap()[0] - 1.0).abs() < 1e-6);

        let off_center = rbf.expand(&distances(&[0.0], &device)).unwrap();
        // exp(-gamma * (0 - 2)^2) = exp(-(1/32) * 4) = exp(-0.125).
        let expected = (-0.125f32).exp();
        assert!((off_center.to_vec().unwrap()[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn gaussian_rbf_gradient_matches_analytic_derivative() {
        let device = Cpu::training();
        let rbf = GaussianRbf::new(4, 4.0, &device).unwrap();
        let (centers, gamma) = gaussian_parameters(4, 4.0);
        let d = [0.5f32, 2.0];
        let leaf = leaf_distances(&d);
        let features = rbf.expand(&leaf).unwrap();
        let loss = sum_all(&features).unwrap();
        let gradients = loss.backward().unwrap();
        let grad = leaf.grad(&gradients).unwrap().to_vec().unwrap();

        // d/dd Σ_k exp(-γ(d-μ_k)^2) = Σ_k -2γ(d-μ_k) exp(-γ(d-μ_k)^2).
        let expected: Vec<f32> = d
            .iter()
            .map(|&value| {
                centers
                    .iter()
                    .map(|&center| {
                        let delta = value - center;
                        -2.0 * gamma * delta * (-gamma * delta * delta).exp()
                    })
                    .sum()
            })
            .collect();
        assert!(grad.iter().all(|g| g.is_finite()));
        assert_close(&grad, &expected, 1e-4);
    }

    #[test]
    fn cosine_cutoff_matches_closed_form_and_vanishes_beyond_cutoff() {
        let device = Cpu::inference();
        let cutoff = 2.0f32;
        let r = [0.0f32, 0.5, 1.0, 1.9, 1.999, 2.0, 2.5, 10.0];
        let envelope = cosine_cutoff(&distances(&r, &device), cutoff).unwrap();
        assert_eq!(envelope.shape().dims(), &[8]);
        let values = envelope.to_vec().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));

        let expected: Vec<f32> = r
            .iter()
            .map(|&value| {
                if value < cutoff {
                    0.5 * ((std::f32::consts::PI * value / cutoff).cos() + 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        for (index, (actual, expected)) in values.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "r = {}: envelope {actual} versus {expected}",
                r[index]
            );
        }
        // Full strength at zero distance, half at r_c / 2.
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[2] - 0.5).abs() < 1e-6);
        // Smooth, monotone decrease towards the boundary.
        for pair in values[..5].windows(2) {
            assert!(pair[1] <= pair[0], "envelope must be non-increasing");
        }
        // No contribution at or beyond the cutoff.
        for &value in &values[5..] {
            assert!(value.abs() < 1e-6, "envelope beyond cutoff: {value}");
        }
    }

    #[test]
    fn cosine_cutoff_gradient_vanishes_smoothly_at_the_boundary() {
        let cutoff = 2.0f32;
        let r = [0.4f32, 1.2, 1.9, 2.5];
        let leaf = leaf_distances(&r);
        let envelope = cosine_cutoff(&leaf, cutoff).unwrap();
        let loss = sum_all(&envelope).unwrap();
        let gradients = loss.backward().unwrap();
        let grad = leaf.grad(&gradients).unwrap().to_vec().unwrap();
        assert!(grad.iter().all(|g| g.is_finite()));

        // d/dr [0.5(cos(π r / r_c) + 1)] = -0.5 (π / r_c) sin(π r / r_c)
        // inside the cutoff, and 0 beyond it (the clamp blocks gradient).
        let expected: Vec<f32> = r
            .iter()
            .map(|&value| {
                if value < cutoff {
                    -0.5 * (std::f32::consts::PI / cutoff)
                        * (std::f32::consts::PI * value / cutoff).sin()
                } else {
                    0.0
                }
            })
            .collect();
        assert_close(&grad, &expected, 1e-4);
        // Approaching the boundary the slope magnitude shrinks towards
        // zero, and beyond the cutoff the gradient is exactly zero.
        assert!(
            grad[2].abs() < grad[1].abs(),
            "slope must shrink near the boundary: {} vs {}",
            grad[2],
            grad[1]
        );
        assert!(grad[2].abs() < 0.15, "near-boundary slope {}", grad[2]);
        assert_eq!(grad[3], 0.0);
    }

    #[test]
    fn rbf_and_cutoff_reject_invalid_cutoffs() {
        let device = Cpu::inference();
        for cutoff in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                GaussianRbf::new(4, cutoff, &device),
                Err(ModelError::InvalidConfig { .. })
            ));
            assert!(matches!(
                cosine_cutoff(&distances(&[1.0], &device), cutoff),
                Err(TensorError::InvalidShape(_))
            ));
        }
        assert!(matches!(
            GaussianRbf::new(0, 2.0, &device),
            Err(ModelError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn rbf_is_finite_at_extreme_distances_and_composes_with_cutoff() {
        let device = Cpu::inference();
        let rbf = GaussianRbf::new(6, 5.0, &device).unwrap();
        let d = distances(&[0.0, 5.0, 100.0], &device);
        let features = rbf.expand(&d).unwrap();
        assert!(features.to_vec().unwrap().iter().all(|v| v.is_finite()));
        assert!((features.to_vec().unwrap()[2 * 6] - 0.0).abs() < 1e-6);

        // Weighted radial features: phi * cutoff is zero at r >= r_c.
        let envelope = cosine_cutoff(&d, 5.0).unwrap();
        let weighted = broadcast_mul(&features, &unsqueeze::<1, 2>(&envelope, 1).unwrap()).unwrap();
        let values = weighted.to_vec().unwrap();
        for value in &values[2 * 6..] {
            assert!(
                value.abs() < 1e-6,
                "weighted feature beyond cutoff: {value}"
            );
        }
        // And add still works on the weighted result (shape sanity).
        let summed = add(&weighted, &weighted).unwrap();
        assert_eq!(summed.shape().dims(), &[3, 6]);
    }
}
