# SchNet Phase 2 — Implementation Report

**Scope:** Phase 2 of the SchNet roadmap — the differentiable, configurable
SchNet core architecture in `mi-models`, built on the P0 infrastructure
(`mi-tensor` indexing/scatter/math primitives, `Trainable` /
`ParameterUpdate` contracts, packed graph batches and the cutoff neighbor
builder). No full QM9 training, no benchmark run, no checkpoint format, and
no PaiNN/DimeNet++/MACE work was started.

**Status:** complete. All new and existing workspace tests pass, clippy is
clean, and formatting is checked.

---

## 1. Summary of what was delivered

1. **Phase 2 core model** in `crates/mi-models/src/schnet/`:
   - `SchNetConfig` with validation and non-dataset-specific defaults.
   - `AtomicEmbedding`: `[num_atom_embeddings, hidden_channels]` lookup by
     atomic number (`select` on axis 0).
   - `GaussianRbf` + `cosine_cutoff`: Gaussian radial basis over
     `[0, cutoff]` and the SchNet cosine envelope.
   - `FilterNetwork` + `CfConv`: continuous-filter convolution
     `x'_i = Σ_j x_j ⊙ W(r_ij)` with cutoff, filter-space projections,
     and scatter-add at destinations.
   - `InteractionBlock`: atom-wise input transform → cfconv → output
     transform → residual add.
   - `ReadoutNetwork`: atom-wise shifted-softplus MLP `F → F → F → T`,
     followed by per-molecule scatter-add over `batch_index`.
   - `SchNet`: `new`, `new_with_seed`, `with_parameters`, `config`,
     `forward`, `parameter_values`, `update_with`, and the shared
     `Trainable<Batch = SchNetBatch>` / `ParameterUpdate` impls.
2. **Supporting changes**:
   - `Tensor::device()` in `mi-tensor` so zero accumulators are allocated on
     the features' own device without a device argument or host round-trip.
   - Cross-molecule edge rejection in `SchNetBatch::from_host` (edges whose
     endpoints have different `batch_index` are rejected), enforcing
     molecule isolation at batch construction.
   - Shared deterministic initialization extracted to
     `mi-models/src/init.rs` (`SplitMix64`, `glorot_uniform`); the MLP draw
     sequence is unchanged.
3. **Tests**: 14 new unit tests in the SchNet modules and 15 new
   integration tests in `crates/mi-models/tests/schnet_model.rs`, plus the
   cross-molecule edge case in `schnet_batch.rs`.
4. **Documentation**: this report and the P0 resolution update in
   `docs/research/schnet-phase-1-audit.md`.

### 1.1 P0 infrastructure referenced by Phase 2 (already in tree)

The three P0 blockers from the Phase 1 audit were implemented before the
model code and are consumed as-is:

- **P0-1 (tensor API)** — `IntTensor<D>` / `BoolTensor<D>`
  (`crates/mi-tensor/src/index.rs`); `select`, `select_assign_add`,
  `gather`, `scatter_add`, `mask_where`, `mask_fill`
  (`operations/indexing.rs`); `unsqueeze`, `squeeze`, `permute`, `expand`,
  `narrow` (`operations/shape.rs`); `exp`, `log`, `log1p`, `cos`, `abs`,
  `clamp_min`, `clamp_max`, `powf_scalar` (`operations/math.rs`);
  `sum_dim`, `mean_dim` (`operations/reduction.rs`); `softplus`,
  `shifted_softplus` (`operations/activation.rs`); `broadcast_add/sub/mul/div`
  (`operations/arithmetic.rs`). Tests: `crates/mi-tensor/tests/indexing.rs`
  (13 tests) and the existing gradient/numerical suites.
- **P0-2 (model/training abstraction)** — `Trainable` and `ParameterUpdate`
  in `crates/mi-models/src/traits.rs`; `Mlp` implements both without
  numerical changes; `Optimizer::step` drives `&mut dyn ParameterUpdate`;
  `train_batches` is generic over `Trainable<Batch = B::Input>` and
  `TrainingBatch` (`crates/mi-training/src/{optimizer.rs,train.rs}`).
  Tests: `crates/mi-models/tests/schnet_batch.rs`
  (`mlp_implements_the_shared_trainable_contract`),
  `crates/mi-training/tests/generic_training.rs` (5 tests).
- **P0-3 (packed graph batch)** — `SchNetHostBatch`, `SchNetEdges`,
  `SchNetBatch` in `crates/mi-models/src/batch.rs`;
  `CutoffGraph`, `PackedGraph`, `cutoff_graph`, `pack_graphs` in
  `crates/mi-featurization/src/schnet.rs`. `SchNetBatch::from_host`
  validates lengths, atomic numbers `1..=118`, edge endpoints, molecule
  isolation, finite distances, mask values, and target shapes.
  `edges == None` represents an edge-less batch (zero-sized dimensions are
  forbidden by `TensorShape`). Tests: `schnet_batch.rs` (6 tests),
  `mi-featurization` unit tests, `generic_training.rs`.

---

## 2. Files created / modified in Phase 2

### Created

| File | Contents |
|---|---|
| `crates/mi-models/src/init.rs` | Shared deterministic `SplitMix64` generator with `glorot_uniform`. |
| `crates/mi-models/src/schnet/mod.rs` | Module documentation, `SchNetConfig` (+ `Default`, `validate`), `SchNet` (+ constructors, `forward`, parameter accessors, `update_with`, `Trainable`/`ParameterUpdate` impls), deterministic initial-value layout. |
| `crates/mi-models/src/schnet/rbf.rs` | `gaussian_parameters`, `GaussianRbf`, `cosine_cutoff`, 8 unit tests. |
| `crates/mi-models/src/schnet/layers.rs` | `ParamCursor`, `push_linear_values`, `Linear` (rank-2 weight `[in,out]` + optional bias `[1,out]`). |
| `crates/mi-models/src/schnet/embedding.rs` | `AtomicEmbedding` (`select` lookup) and 2 unit tests. |
| `crates/mi-models/src/schnet/cfconv.rs` | `FilterNetwork`, `CfConv` and 4 unit tests. |
| `crates/mi-models/src/schnet/interaction.rs` | `InteractionBlock`. |
| `crates/mi-models/src/schnet/output.rs` | `ReadoutNetwork`. |
| `crates/mi-models/tests/schnet_model.rs` | 15 integration tests (config, snapshots, shapes, edge-less, gradients, finite difference, invariances, isolation, edge consistency, optimizer smoke test, `train_batches`). |
| `docs/research/schnet-phase-2-implementation.md` | This report. |

### Modified

| File | Change |
|---|---|
| `crates/mi-models/src/lib.rs` | Declares `mod init; pub mod schnet;` and re-exports `SchNet`, `SchNetConfig`; crate docs mention SchNet. |
| `crates/mi-models/src/model.rs` | Uses `crate::init::SplitMix64` instead of a private copy; MLP initialization sequence and numerics unchanged. |
| `crates/mi-models/src/batch.rs` | `from_host` rejects edges crossing molecule boundaries; docs updated. |
| `crates/mi-models/tests/schnet_batch.rs` | Added the `"edge crosses molecule boundaries"` rejection case. |
| `crates/mi-tensor/src/tensor.rs` | Added `Tensor::device()`. |
| `docs/research/schnet-phase-1-audit.md` | Marks P0-1, P0-2, P0-3 resolved with references; adds a Phase 2 status addendum. Benchmark results and labels untouched. |

No Cargo dependency was added, no existing test was deleted, and the MLP
forward/backward behavior is unchanged (`model::tests` and
`baseline_pipeline` pass unchanged).

---

## 3. Architecture and exact math conventions

### 3.1 Atomic embedding

Table `[num_atom_embeddings, F]` indexed directly by the atomic number
`z ∈ 1..=118` (row `0` reserved and never addressed by a validated batch).
`num_atom_embeddings ≥ 119` is enforced by `SchNetConfig::validate`, so
every validated atomic number is in bounds.

```text
h_i = E[z_i]            [N, F]
```

The lookup is `select(table, 0, z)`. Backward sums repeated atomic numbers
into the same row and leaves rows absent from the batch at exactly zero
gradient (verified analytically in `embedding.rs` tests and end-to-end in
`schnet_model.rs`).

### 3.2 Gaussian radial basis

For `K = num_gaussians`, `r_c = cutoff`:

```text
K ≥ 2:  μ_k = k · r_c / (K − 1),  k = 0..K−1        σ = r_c / (K − 1)
K = 1:  μ_0 = r_c / 2                                σ = r_c
γ = 1 / (2σ²)
φ_k(d) = exp(−γ (d − μ_k)²)
```

Centers are computed in `f64` on the host, narrowed to `f32`, and stored as
fixed (non-trainable) constants `[1, K]` on the model's device. The first
center is at `0`, the last at `r_c`. `GaussianRbf::expand` maps `[E]` to
`[E, K]` using tensor ops only (`unsqueeze → broadcast_sub → mul →
mul_scalar(−γ) → exp`).

### 3.3 Cosine cutoff envelope

```text
f_cut(r) = 0.5 · (cos(π · min(r, r_c) / r_c) + 1)
```

Clamping the argument at `r_c` makes the envelope `0.5·(cos π + 1) = 0`
for every `r ≥ r_c` (to f32 rounding) while keeping the smooth cosine
inside; the clamp passes zero gradient for `r > r_c`, and the derivative
`−0.5·(π/r_c)·sin(πr/r_c)` vanishes at `r = r_c` (C¹ at the boundary).
Tests check values at zero, half, near-boundary, boundary, and beyond, and
the analytic gradient inside/beyond the cutoff.

### 3.4 Continuous-filter convolution

Filter width `F_f = num_filters` is independent of the hidden width `F`.

```text
FilterNet(φ) = W₂ · shifted_softplus(W₁ φ + b₁)
               W₁: [R, F_f] with bias, W₂: [F_f, F_f] without bias

p_j      = W_in x_j                           W_in: [F, F_f], no bias
W(r_e)   = f_cut(r_e) · FilterNet(φ(r_e))     [E, F_f]
m_e      = p_{src(e)} ⊙ W(r_e)                [E, F_f]
a_i      = Σ_{e: dst(e) = i} m_e              [N, F_f]
y_i      = W_out a_i                          W_out: [F_f, F], no bias
```

- Direction convention: **source → destination**; the message from atom
  `src` is added into atom `dst`.
- `a_i` is computed with `select_assign_add` into a zero `[N, F_f]`
  accumulator; duplicate destinations accumulate in the forward pass and
  backward routes each edge's gradient to its destination and source.
- `edges == None`: the edge path is skipped and `y` is the zero matrix
  `[N, F]` on the features' device (no host round-trip, no dummy edge).
- No cross-molecule messages: `from_host` rejects cross-molecule edges, and
  `batch_index` never enters the edge path.
- No host round-trip anywhere in the differentiable path: every step is a
  `mi-tensor` composition on the tensors' device (`select`, `broadcast_mul`,
  `mul`, `select_assign_add`, `matmul`, `add_bias`).

### 3.5 Interaction blocks

```text
v   = W_in_blk x                     [N, F], W_in_blk: [F, F], no bias
y   = cfconv(v, edges, rbf)          [N, F]
out = W_out_blk y + b_out            W_out_blk: [F, F], bias [1, F]
x'  = x + out                        residual
```

`num_interactions` blocks are stacked; each has its own eight parameter
tensors. When `edges == None`, the residual update reduces to
`x + b_out` (the output-transform bias still acts), matching the
zero-message scatter of a dense implementation.

### 3.6 Readout and molecular aggregation

```text
h₁ = shifted_softplus(W₀ x + b₀)     W₀: [F, F], b₀: [1, F]
h₂ = shifted_softplus(W₁ h₁ + b₁)    W₁: [F, F], b₁: [1, F]
y_atom = W₂ h₂ + b₂                  W₂: [F, T], b₂: [1, T]
y[m, :] = Σ_{i: batch_index[i] = m} y_atom[i, :]      [B, T]
```

The output layer is linear. Per-molecule aggregation is `select_assign_add`
over `batch_index` into a zero `[B, T]` accumulator, so every molecule's
prediction is the sum of its atoms' contributions and molecules never mix.
`SchNet::forward` requires `batch.target_width() == config.num_targets` and
returns `ModelError::InvalidConfig` otherwise.

---

## 4. Configuration, validation, defaults

```rust
pub struct SchNetConfig {
    pub num_atom_embeddings: usize,
    pub hidden_channels: usize,
    pub num_interactions: usize,
    pub num_gaussians: usize,
    pub cutoff: f32,
    pub num_filters: usize,
    pub num_targets: usize,
}
```

| Field | Default | Validation |
|---|---:|---|
| `num_atom_embeddings` | 119 | `≥ 119` (row 0 reserved, rows 1–118 elements) |
| `hidden_channels` | 128 | `> 0` |
| `num_interactions` | 6 | `> 0` |
| `num_gaussians` | 50 | `> 0` |
| `cutoff` | 5.0 Å | finite and `> 0` |
| `num_filters` | 128 | `> 0` |
| `num_targets` | 3 | `> 0` |

No QM9-specific values are hard-coded in the model; the defaults are simply
a mid-size SchNet configuration and every field is caller-configurable.
`SchNetConfig::validate` returns `ModelError::InvalidConfig` with a
descriptive reason, and `SchNet::new` / `new_with_seed` / `with_parameters`
call it before any tensor work.

---

## 5. Tensor shapes

Let `N` = atoms in the packed batch, `E` = directed edges, `B` = molecules,
`F` = `hidden_channels`, `F_f` = `num_filters`, `R` = `num_gaussians`,
`T` = `num_targets`.

| Quantity | Shape |
|---|---|
| `batch.z()` | `[N]` (Int) |
| `batch.batch_index()` | `[N]` (Int) |
| `edges.src()`, `edges.dst()` | `[E]` (Int) |
| `edges.distances()` | `[E]` |
| `batch.values()`, `batch.mask()` | `[B, T_batch]` |
| embedding output | `[N, F]` |
| RBF expansion | `[E, R]` |
| cutoff envelope | `[E]` |
| filter network output | `[E, F_f]` |
| cfconv projected features | `[N, F_f]` |
| gathered neighbor features | `[E, F_f]` |
| messages | `[E, F_f]` |
| aggregated atom features | `[N, F_f]` |
| cfconv output / interaction output | `[N, F]` |
| atom predictions | `[N, T]` |
| molecular predictions | `[B, T]` |

---

## 6. Parameter layout and initialization

Every parameter is rank two (`[in, out]` weights, `[1, out]` biases), so
the existing rank-two optimizer state (`Sgd` velocities, `Adam` moments)
applies unchanged.

### 6.1 Order (shared by constructor snapshot, `parameter_values`, `update_with`)

| Index | Name | Shape |
|---:|---|---|
| 0 | `embedding.weight` | `[num_atom_embeddings, F]` |
| per block `b` (8 each) | `interactions.b.input_transform.weight` | `[F, F]` |
| | `interactions.b.cfconv.input.weight` | `[F, F_f]` |
| | `interactions.b.cfconv.filter.0.weight` | `[R, F_f]` |
| | `interactions.b.cfconv.filter.0.bias` | `[1, F_f]` |
| | `interactions.b.cfconv.filter.2.weight` | `[F_f, F_f]` |
| | `interactions.b.cfconv.output.weight` | `[F_f, F]` |
| | `interactions.b.output_transform.weight` | `[F, F]` |
| | `interactions.b.output_transform.bias` | `[1, F]` |
| last 6 | `readout.0.weight` | `[F, F]` |
| | `readout.0.bias` | `[1, F]` |
| | `readout.2.weight` | `[F, F]` |
| | `readout.2.bias` | `[1, F]` |
| | `readout.4.weight` | `[F, T]` |
| | `readout.4.bias` | `[1, T]` |

Total: `1 + 8 · num_interactions + 6` tensors (e.g. 31 for 3 blocks,
55 for the default 6 blocks).

### 6.2 Initialization

Deterministic per seed via SplitMix64:

- weights: Glorot uniform `U(−b, b)`, `b = √(6 / (fan_in + fan_out))`;
- biases: uniform on `[−1/√fan_in, 1/√fan_in]` (PyTorch `nn.Linear`
  convention).

Nonzero biases are intentional: shifted softplus vanishes at zero, so zero
biases would make every filter-network output and every readout hidden
activation vanish at initialization, leaving downstream weights (for
example `cfconv.filter.2.weight` and `readout.4.weight`) with zero
gradient on the first step. With uniform biases every parameter tensor
receives a nonzero gradient on the first backward pass (verified by the
all-parameters test).

The radial centers and the cutoff are fixed constants, not parameters.

### 6.3 `with_parameters` and leaf renewal

- `SchNet::with_parameters(config, values, device)` validates the config
  and the snapshot layout (tensor count, each tensor's element count,
  no extra tensors) and builds an untracked inference model.
- `SchNet::update_with` iterates parameters in the stable order, calls the
  updater only for parameters present in `gradients`, and renews each
  updated parameter as a fresh leaf (`detach().require_grad()`), matching
  the MLP contract. Parameters absent from the gradients (for example
  filter weights on an edge-less batch) keep their values and index slot.

---

## 7. Differentiability and gradient verification

All differentiable operations are Burn tensor ops on the caller's device;
no `to_vec`/`item` host round-trips occur inside `forward`, `update_with`,
or the loss path. Host reads exist only in tests and evaluation utilities
(`parameter_values`, prediction readback).

Tests and what they verify (all passing):

| Area | Test | Verified behavior |
|---|---|---|
| Embedding | `embedding::tests::gradient_accumulates_for_repeated_atomic_numbers_and_skips_unused_rows` | Exact gradient: row of atomic number appearing twice gets `2·[1,1]`, once gets `[1,1]`, unused rows exactly `0`. |
| Embedding (model) | `embedding_gradients_cover_only_present_atomic_numbers` | Water + methane: rows 1, 6, 8 nonzero; every other row exactly zero. |
| RBF | `rbf::tests::gaussian_rbf_gradient_matches_analytic_derivative` | Gradient matches `−2γ(d−μ_k)φ_k(d)` summed over centers. |
| Cutoff | `rbf::tests::cosine_cutoff_gradient_vanishes_smoothly_at_the_boundary` | Gradient matches `−0.5(π/r_c)sin(πr/r_c)` inside; exactly `0` beyond cutoff; magnitude shrinks toward the boundary. |
| cfconv forward | `cfconv::tests::forward_matches_closed_form_and_accumulates_repeated_destinations` | Closed-form `Σ_j x_j ⊙ W(r_ij)` with duplicate destination accumulation; atom that is never a destination gets zero. |
| cfconv direction | `cfconv::tests::forward_respects_directed_src_dst_convention` | Message goes to `dst`, not `src`; reversing the edge moves the message. |
| cfconv gradients | `cfconv::tests::gradients_reach_sources_and_accumulate_at_repeated_destinations` | Source-feature gradient equals `Σ_{e: src=j} w(d_e)`; filter-bias gradient matches the analytic formula; all five cfconv parameter tensors receive finite nonzero gradients. |
| Edge-less cfconv | `cfconv::tests::without_edges_the_convolution_returns_zeros` | `edges == None` returns exact zeros `[N, F]`. |
| Multi-block | `all_parameters_receive_finite_nonzero_gradients_across_blocks` | 3 interaction blocks (31 parameter tensors): every tensor receives a finite, nonzero gradient; shapes match the layout. |
| Finite difference | `finite_difference_matches_autodiff_for_the_largest_gradient_component` | Central difference (`h = 1e-2`, f32) of the masked-MSE loss matches the autodiff gradient of the largest component within `5%·|g| + 1e-3`. |
| Edge-less model | `edgeless_batches_still_produce_predictions_and_gradients` | He + Ne batch (`edges == None`): finite `[2, T]` prediction, finite loss/backward, embedding rows 2 and 10 get gradient, readout path gets gradient. |

---

## 8. Invariance and isolation results

| Property | Test | Result |
|---|---|---|
| Translation | `predictions_are_translation_invariant` | Predictions match within `1e-4` after shifting all atoms by `(1.5, −2.25, 0.75)` Å. |
| Rotation | `predictions_are_rotation_invariant` | Predictions match within `1e-4` after a 3D rotation (0.6 rad about z, then 0.35 rad about x); neighbor graph preserved. |
| Atom permutation | `predictions_are_permutation_invariant` | Global atom-order reversal with edge and `batch_index` remapping gives predictions within `1e-4`. |
| Edge ordering | `edge_ordering_is_invariant_and_edge_content_is_respected` | Reversing the edge list leaves predictions unchanged within `1e-5`. |
| Edge content | same test | Reversing edge direction, removing the edge, or changing its distance each changes the prediction by more than `1e-5`. |
| Molecule isolation | `molecules_in_a_packed_batch_are_isolated_and_batch_order_independent` | Water and methane predictions in the packed batch equal their single-molecule predictions within `1e-5`; swapping molecule order swaps output rows. |
| Cross-molecule edges | `schnet_batch::from_host_rejects_every_invariant_violation` | An edge connecting atoms of different molecules is rejected with `InvalidConfig`. |

Invariance holds because the model consumes only atomic numbers, edge
distances, and graph indices — never Cartesian coordinates or atom order.

---

## 9. Training smoke tests

| Test | Result |
|---|---|
| `one_optimizer_step_updates_parameters_and_keeps_them_finite` | Forward → masked MSE (`loss > 0`, finite) → backward → one `Sgd` step (`lr = 0.05`): all parameters finite, at least one changed, updated loss finite. |
| `schnet_implements_the_shared_trainable_contract` | Generic `Trainable<Batch = B>` forward, `parameter_values` consistency, and object-safe `&mut dyn ParameterUpdate::update_with` (identity update) followed by a valid forward pass. |
| `train_batches_integrates_with_a_tiny_schnet` | `mi_training::train_batches` with `SchNet` + `SchNetBatch` over 2 batches (one fully masked), 3 epochs, `Sgd`: history length 3, finite mean loss each epoch, `skipped_samples == 1` each epoch (host-side skip), finite parameters, at least one changed. |

No full QM9 training was performed; `train_batches` is the same generic
loop that the MLP baseline uses.

---

## 10. Verification commands and actual results

All commands were run with the GNU toolchain
(`cargo +stable-x86_64-pc-windows-gnu ...`), because the default MSVC
toolchain cannot link on this machine.

| Command | Result |
|---|---|
| `cargo +stable-x86_64-pc-windows-gnu test --workspace` | **All tests pass:** 407 unit/integration tests + 15 doc-tests = 422 passing, 0 failed, 0 ignored. Includes `mi-models` lib 19 tests, `schnet_batch` 6, `schnet_model` 15, `mi-training` lib 11, `generic_training` 5, `indexing` 13, and all pre-existing suites. |
| `cargo +stable-x86_64-pc-windows-gnu clippy --workspace --all-targets` | Clean: no warnings or errors (exit 0). |
| `cargo +stable-x86_64-pc-windows-gnu fmt --all -- --check` | Clean (exit 0). |

Phase 2 test counts: 14 new unit tests inside `crates/mi-models/src/schnet/`
(`rbf.rs` 8, `embedding.rs` 2, `cfconv.rs` 4) and 15 new integration tests
in `crates/mi-models/tests/schnet_model.rs`; `schnet_batch.rs` gained one
rejection case inside an existing test.

---

## 11. Limitations and deliberate non-goals

1. **No QM9 benchmark integration.** No `qm9-schnet` binary, no full or
   pilot dataset run, no benchmark report; the existing `qm9-baseline`
   results and labels are untouched.
2. **No checkpoint persistence.** Only the in-memory `parameter_values` /
   `with_parameters` snapshot exists (P1-3 from the audit remains open).
3. **Hyperparameters are defaults, not tuned.** The default config is a
   mid-size SchNet; no claim is made that it matches the paper's QM9
   protocol or achieves any particular accuracy.
4. **Edge-less batches do not train filter parameters.** When `edges ==
   None`, the cfconv branch is skipped, so its weights receive no gradient
   (or zero gradient) for that batch; the embedding, residual biases, and
   readout still train. This is the documented explicit-absence policy.
5. **Batch target width must equal `num_targets`.** `forward` rejects a
   mismatch with `InvalidConfig` rather than silently broadcasting.
6. **Fixed-shape, CPU-only, f32-only.** No GPU backend verification, no
   mixed precision, no gradient clipping or per-epoch shuffling (P1-6/P1-7
   remain open), no force/coordinate-gradient support.
7. **Nonzero bias initialization** is a deliberate deviation from the
   zero-bias convention used by the MLP baseline; it is needed for
   gradient flow at initialization through shifted softplus and is
   documented in `schnet/layers.rs` and this report.
8. **No performance claims.** Only tiny test fixtures were run; throughput
   and memory on QM9-sized batches are unmeasured (P2-2).
9. **MLP untouched.** The MLP keeps its own architecture, zero-bias
   initialization, ReLU activations, and numerical behavior; only its
   initialization generator was moved to `init.rs` with the same draw
   sequence.

---

## 12. Phase 3 readiness

**Ready:**

- Differentiable, configurable SchNet core with verified gradients,
  invariances, molecule isolation, edge-less handling, and parameter
  snapshots.
- Generic training loop (`train_batches`), optimizers (`Sgd`, `Adam`),
  schedules, and masked-MSE recipe already drive `SchNet` over
  `SchNetBatch`.
- Packed host batch construction (`cutoff_graph`, `pack_graphs`) and the
  neutral `SchNetHostBatch` hand-off.
- Evaluation metrics (`mae`, `rmse`, `r2`) and target scalers exist and are
  model-agnostic.

**Still required before a meaningful QM9 SchNet benchmark (Phase 3 work,
not started here):**

1. A `qm9-schnet` benchmark binary (or flag) reusing the QM9 loader, split
   seed, target scalers, masked MSE, metrics, report writer, and validation
   checkpoint selection; keep `qm9-baseline` untouched.
2. A pilot run on a small subset to measure edge counts, memory, and
   per-epoch time before any full QM9 run; choose cutoff, `F`, blocks,
   filters, batch size, and learning rate from that evidence.
3. A checkpoint format decision/implementation (P1-3) if trained artifacts
   must be persisted beyond in-memory best-parameter selection.
4. Optional training-stability items (gradient clipping, finite-loss guard,
   deterministic shuffling) if the pilot shows they are needed.
5. Reporting of hyperparameters and provenance alongside benchmark results.

No Phase 3 work was begun.
