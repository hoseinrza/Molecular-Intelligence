//! Machine learning model definitions for Molecular Intelligence.
//!
//! This crate is the modeling layer: it turns the featurized numerical
//! representations of `mi-featurization` into trained predictions,
//! exercising `mi-tensor`'s autodiff. It provides two models:
//!
//! - **MLP baseline** ([`Mlp`]): a fully connected network with
//!   deterministic initialization, per-sample SGD, and the masked-MSE
//!   recipe that respects the project's values/mask target convention.
//! - **SchNet** ([`SchNet`]): a continuous-filter convolutional network
//!   over packed molecular graphs — atomic embedding, Gaussian radial
//!   basis with a cosine cutoff, residual continuous-filter interaction
//!   blocks, and an atom-wise readout summed per molecule.
//!
//! ```
//! use mi_models::{Mlp, MlpConfig};
//! use mi_tensor::{Cpu, Tensor, TensorShape};
//!
//! // A 2 → 3 → 1 regression model on the CPU training device.
//! let device = Cpu::training();
//! let mut model = Mlp::new(
//!     MlpConfig { input_dim: 2, hidden: vec![3], output_dim: 1 },
//!     &device,
//! )?;
//!
//! // One forward pass for a single input row.
//! let input = Tensor::<2>::from_data(
//!     vec![0.5, -0.25],
//!     TensorShape::new(vec![1, 2])?,
//!     &device,
//! )?;
//! let output = model.forward(&input)?;
//! assert_eq!(output.shape().dims(), &[1, 1]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Scope
//!
//! - **Rust-native**: the model trains on Burn's Flex CPU backend with no
//!   Python in the loop (the stack decision of the research roadmap).
//! - **Model, not trainer**: optimization (SGD/momentum, Adam) and
//!   learning-rate schedules live in `mi-training`, which drives models
//!   through the shared [`Trainable`] / [`ParameterUpdate`] contracts —
//!   the leaf-renewal update hook that respects Burn's consumed-graph
//!   backward contract.
//! - **Explicit batch types**: [`Mlp`] consumes descriptor batches
//!   (`Tensor<2>`), while message-passing models consume a packed
//!   [`SchNetBatch`] (atoms, directed neighbor pairs, molecule membership,
//!   targets).
//!
//! Scientific evaluation lives in `mi-evaluation` (MAE/RMSE/R²); this
//! crate reports only training losses.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod batch;
pub mod error;
mod init;
pub mod model;
pub mod sample;
pub mod schnet;
pub mod traits;

pub use batch::{MAX_ATOMIC_NUMBER, SchNetBatch, SchNetEdges, SchNetHostBatch};
pub use error::{ModelError, ModelResult};
pub use model::{Mlp, MlpConfig};
pub use sample::{RegressionSample, predict};
pub use schnet::{SchNet, SchNetConfig};
pub use traits::{ParameterUpdate, Trainable};
