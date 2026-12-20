//! Deterministic parameter initialization shared by the models.
//!
//! SplitMix64 is the project's pinned initialization generator: a given
//! seed always produces the same initial parameters, so runs and tests are
//! reproducible. [`SplitMix64::glorot_uniform`] is the Glorot-uniform
//! weight initializer both [`crate::Mlp`] and [`crate::SchNet`] use:
//! `U(−b, b)` with `b = √(6 / (fan_in + fan_out))`.

/// SplitMix64: the deterministic initialization generator, pinned by
/// tests so a given seed always produces the same initial parameters.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    /// Creates the generator from a seed.
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64-bit output of the generator.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `[−bound, bound]` with 24-bit resolution.
    pub(crate) fn uniform_signed(&mut self, bound: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (unit * 2.0 - 1.0) * bound
    }

    /// Glorot-uniform weights for a `[fan_in, fan_out]` matrix, drawn
    /// row-major: `U(−b, b)` with `b = √(6 / (fan_in + fan_out))`.
    pub(crate) fn glorot_uniform(&mut self, fan_in: usize, fan_out: usize) -> Vec<f32> {
        let bound = (6.0 / (fan_in + fan_out) as f64).sqrt() as f32;
        (0..fan_in * fan_out)
            .map(|_| self.uniform_signed(bound))
            .collect()
    }
}
