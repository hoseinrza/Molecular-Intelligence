# SchNet Phase 2.5 — Independent Scientific Review

**Date:** 2026-12-20
**Scope:** Independent mathematical and scientific review of the SchNet
implementation in `crates/mi-models/src/schnet/` and its supporting batch,
featurization, tensor, training, and target-handling code. No source file,
test file, or dependency was modified; no QM9 training was run. This report
is the only deliverable produced.

**References used**

1. Schütt, Arbabzadah, Chmiela, Müller, Tkatchenko, "SchNet: A
   continuous-filter convolutional neural network for modeling quantum
   interactions", NeurIPS 2017, arXiv:1706.08566. Cited below as
   **Paper**; sections refer to the ar5iv HTML rendering of that paper.
2. SchNetPack reference implementation (accessed 2026-12-20):
   `src/schnetpack/representation/schnet.py` (`SchNetInteraction`,
   `SchNet`), `src/schnetpack/nn/radial.py` (`GaussianRBF`),
   `src/schnetpack/nn/cutoff.py` (`cosine_cutoff`),
   `src/schnetpack/nn/activations.py` (`shifted_softplus`),
   `src/schnetpack/nn/base.py` (`Dense`),
   `src/schnetpack/nn/blocks.py` (`build_mlp`). Cited as
   **SchNetPack**.
3. The implementation itself: all files under
   `crates/mi-models/src/schnet/`, `crates/mi-models/src/batch.rs`,
   `crates/mi-models/src/model.rs`, `crates/mi-models/src/init.rs`,
   `crates/mi-models/tests/schnet_model.rs`,
   `crates/mi-models/tests/schnet_batch.rs`,
   `crates/mi-featurization/src/schnet.rs`,
   `crates/mi-featurization/src/targets.rs`,
   `crates/mi-tensor/src/operations/*.rs`,
   `crates/mi-training/src/{train.rs,optimizer.rs}`,
   `crates/mi-data/src/property.rs`, `crates/mi-io/src/qm9.rs`,
   `crates/mi-benchmark/src/main.rs`, and
   `docs/research/schnet-phase-2-implementation.md`.

The current test suite state was confirmed read-only:
`cargo +stable-x86_64-pc-windows-gnu test -p mi-models --lib --test
schnet_model --test schnet_batch` passes 19 + 15 + 6 tests. Passing tests
are necessary but not sufficient for architectural fidelity; Section 4
explains why the existing tests do not catch the critical finding below.

---

## 1. Executive verdict

**The implementation is a differentiable, physically invariant
message-passing network that correctly implements several SchNet
components, but it is not mathematically faithful to the original SchNet
architecture, and it is not yet scientifically validated for QM9.**

The decisive problem is the interaction block. The Paper (Section 4.1,
"Interaction") states that the residual branch is computed through "an
atom-wise layer, an interatomic continuous-filter convolution (cfconv)
followed by two more atom-wise layers with a softplus non-linearity in
between." SchNetPack implements exactly that: after scatter-add, its
`f2out` is `Dense(n_filters, n_atom_basis, activation=shifted_softplus)`
followed by `Dense(n_atom_basis, n_atom_basis, activation=None)`.

The reviewed code instead runs `cfconv.output` (a linear `F_filters -> F`)
directly into `interaction.output_transform` (a linear `F -> F` with bias),
with **no shifted-softplus non-linearity anywhere between the convolution
aggregation and the residual addition**. Because both maps are affine,
they collapse into one linear transformation. The interaction block
therefore has no feature non-linearity outside the filter-generating
network; all non-linearity in the block is confined to the distance
filter. This is a structural deviation, not a hyperparameter choice.
Detailed analysis is in Section 4 and finding **F-01** in Section 10.

| Area | Verdict | Summary |
|---|---|---|
| Interaction block / activation placement | **FAIL** | Required shifted-softplus after cfconv aggregation and the second post-cfconv atom-wise layer are absent; adjacent linear layers collapse. |
| Atomic embedding | **PASS** (init **WARNING**) | Atomic-number indexing and repeated/unused-row gradients are correct; Glorot initialization of the embedding table is non-standard. |
| Gaussian RBF | **PASS** | Centers, spacing-width, and `gamma = 1/(2σ²)` match SchNetPack exactly; paper's exact published RBF hyperparameters are not the defaults (documented below). |
| Cosine cutoff | **PASS** | Mathematical definition, boundary value, zero beyond cutoff, and first-derivative behavior are correct; neighbor list uses strict `r < r_c`. |
| Continuous-filter convolution (direction, scatter, cutoff) | **PASS** | Source-to-destination convention, gather/multiply/scatter-add, duplicate accumulation, and cutoff multiplication are correct. |
| Filter-generating network | **WARNING** | One shifted softplus between two linear layers matches SchNetPack, but the second linear layer has no bias (SchNetPack `Dense` has `bias=True`). |
| Readout and molecular pooling | **PASS** (depth **WARNING**) | Shifted-softplus MLP with linear output and per-molecule sum pooling is a standard SchNet readout; two hidden layers versus SchNetPack's common one-hidden-layer configuration is a variant. |
| Initialization | **WARNING** | Weight init matches Xavier/Glorot; bias init is PyTorch-default nonzero instead of SchNetPack zero, and the stated justification ("zero biases would make shifted softplus vanish and starve gradients") is mathematically false. Nonzero biases themselves are harmless. |
| Translation / rotation / atom-permutation invariance | **PASS** | Invariant by construction (only atomic numbers, distances, graph indices are used); tests are limited but consistent with the construction. |
| Molecule isolation / edge direction | **PASS** (validation gaps **WARNING**) | Edges crossing molecules are rejected; direction is source-to-destination; host neighbor builder emits both directions. Public `from_host` does not reject self-loops, duplicate edges, negative distances, or empty molecules. |
| Gradients (tested paths) | **PASS** | Embedding, RBF, cutoff, scatter-add, residual, and readout gradients are exercised and agree with analytic/closed-form checks where those exist. |
| Full-model gradient validation / numerical stability | **WARNING / UNVERIFIED** | Filter-network distance dependence is not tested with nonzero filter weights; finite-difference check covers one largest component; no multi-step training stability, saturation, or gradient-clipping evidence. |
| QM9 scientific readiness | **FAIL / UNVERIFIED** | Blocked by the interaction-block defect; no SchNet benchmark integration, target standardization, checkpointing, pilot run, or gap-consistency evaluation exists. |

**Bottom line:** do not label this model "SchNet" or claim SchNet-level QM9
performance in its current state. The surrounding infrastructure (packed
batches, scatter-add autodiff, invariance, masking, optimizer contract) is
sound and reusable. After fixing the interaction block (and the smaller
parameterization/bias issues) and running a pilot benchmark with proper
target scaling, the architecture can be re-evaluated.

---

## 2. Comparison with the original SchNet architecture

### 2.1 What the Paper and SchNetPack specify

The Paper gives the following definitions (Section 3 and Section 4.1):

- **Atomic input:** `x_i^0 = a_{Z_i}`, atom-type embedding, randomly
  initialized and optimized.
- **Atom-wise layer:** `x_i^{l+1} = W^l x_i^l + b^l` (dense layer shared
  across atoms, with bias).
- **cfconv:** `(X^l * W^l)_i = Σ_j x_j^l ∘ W^l(r_i - r_j)`, feature-wise
  elementwise multiplication and sum over neighbors; filters are
  rotationally invariant because the filter network takes interatomic
  distances.
- **Filter-generating network:** distance expanded by Gaussian RBFs and
  fed into "two dense layers with softplus activations" (the Paper's
  prose is ambiguous about whether the output layer is activated; see
  Section 2.2).
- **Interaction block (Paper, Section 4.1, verbatim):** "The blocks use a
  residual connection inspired by ResNet: `x_i^{l+1} = x_i^l + v_i^l`.
  As shown in the interaction block in Fig. 2, the residual `v_i^l` is
  computed through an atom-wise layer, an interatomic continuous-filter
  convolution (cfconv) followed by two more atom-wise layers with a
  softplus non-linearity in between."
- **Activation (Paper, Section 4.2):** shifted softplus
  `ssp(x) = ln(0.5 e^x + 0.5)`, chosen "throughout the network";
  `ssp(0) = 0`.
- **Readout (Paper, Section 4.1):** "The final prediction is obtained
  after atom-wise updates of the feature representation and pooling of
  the resulting atom-wise energy." The Paper does not give an explicit
  readout layer count or activation.

SchNetPack's `SchNetInteraction` (`representation/schnet.py`) implements
the Paper's block as:

```text
in2f:  Dense(n_atom_basis -> n_filters, bias=False, activation=None)
cfconv: filter_network(rbf) * cutoff(r) -> gather x[idx_j] -> multiply
        -> scatter_add into idx_i
f2out: Dense(n_filters -> n_atom_basis, activation=shifted_softplus)
       then Dense(n_atom_basis -> n_atom_basis, activation=None)
residual: x + interaction(x, ...)
```

with `filter_network = Sequential(Dense(n_rbf -> n_filters,
activation=shifted_softplus), Dense(n_filters -> n_filters))` (both
`Dense` layers have `bias=True` by default; `Dense` initializes weights
with `xavier_uniform_` and biases with zeros).

### 2.2 Component-by-component comparison

| Component | Paper / SchNetPack reference | Current implementation | Verdict |
|---|---|---|---|
| Atomic embedding | Learned table indexed by `Z`; SchNetPack `nn.Embedding(100, F)` default `N(0,1)`; Paper says randomly initialized | Table `[119, F]`, `select` on axis 0; Glorot-uniform with `fan_in = 119` (`embedding.rs::push_values` lines 29-36, `init.rs::glorot_uniform` lines 36-41) | **PASS** structure; **WARNING** initialization scale/convention |
| Gaussian RBF | Paper: `e_k = exp(-γ‖d-μ_k‖²)`, centers 0–30 Å every 0.1 Å (301), `γ = 10 Å` as printed; SchNetPack: `linspace(0, cutoff, n_rbf)`, `width = spacing`, `coeff = -0.5/width²` | `μ_k = k·r_c/(K-1)`, `σ = r_c/(K-1)`, `γ = 1/(2σ²)`; `K=1` special case `μ=r_c/2, σ=r_c`; defaults `K=50`, `r_c=5 Å` (`rbf.rs::gaussian_parameters` lines 51-70) | **PASS** vs SchNetPack; exact Paper hyperparameters not reproduced (configurable) |
| Cutoff | Paper does not mention a cutoff; SchNetPack cosine cutoff `0.5(cos(πr/r_c)+1)` for `r<r_c`, `0` otherwise | `0.5(cos(π·min(r,r_c)/r_c)+1)` via `clamp_max` (`rbf.rs::cosine_cutoff` lines 162-172) | **PASS** |
| Filter network | SchNetPack: `Dense(R→F_f, ssp)` + `Dense(F_f→F_f)`, both with bias; Paper says two dense layers with softplus | `Linear(R→F_f, bias=true) → ssp → Linear(F_f→F_f, bias=false)` (`cfconv.rs::FilterNetwork::forward` lines 130-133; `push_values` lines 78-86) | **WARNING**: missing second-layer bias; ssp placement matches SchNetPack |
| cfconv | Feature-wise multiply with distance filter, sum over neighbors; SchNetPack gathers `x[idx_j]`, multiplies, scatters to `idx_i` | `projected = W_in x`; `weights = filter(rbf) * cutoff`; gather `src`; multiply; `select_assign_add` into `dst`; `W_out` (`cfconv.rs::CfConv::forward` lines 241-273) | **PASS** for direction, cutoff, scatter; **FAIL** for missing post-aggregation activation (see next row) |
| Interaction block | Atom-wise → cfconv → atom-wise → **softplus** → atom-wise → residual (Paper); SchNetPack `in2f` → cfconv → `Dense(F_f→F, ssp)` → `Dense(F→F)` → residual | `input_transform` (linear) → cfconv (includes linear in/out projections) → `output_transform` (linear) → residual; **no softplus after aggregation** (`interaction.rs::InteractionBlock::forward` lines 126-136) | **FAIL** |
| Residual | `x^{l+1} = x^l + v^l` | `add(x, &projected)` (`interaction.rs` line 135) | **PASS** (connection present; branch content defective) |
| Readout | Atom-wise MLP + pooling; Paper unspecified; SchNetPack `Atomwise` commonly one hidden layer (`build_mlp` with `n_layers=2`) | `F→F ssp → F→F ssp → F→T linear`, then sum over `batch_index` (`output.rs::ReadoutNetwork::forward` lines 116-120; `mod.rs::SchNet::forward` lines 347-353) | **PASS** structure; **WARNING** depth variant |
| Defaults | Paper: `F=64`, 3 interaction blocks, 301 RBFs over 0–30 Å; SchNetPack QM9 commonly `F=128`, 6 blocks, 50 RBFs, cutoff 5 Å | `F=128`, 6 blocks, 50 RBFs, cutoff 5 Å, `F_f=128`, `T=3` (`mod.rs::SchNetConfig::default` lines 183-198) | **PASS** as SchNetPack-style defaults; not literal Paper hyperparameters |

The Paper's RBF sentence ("`γ = 10 Å`") is dimensionally odd as printed;
SchNetPack uses the standard `γ = 1/(2σ²)` convention with `σ` equal to
center spacing. The implementation follows SchNetPack, which is the
appropriate practical reference for QM9. The Paper's exact 301-center,
0–30 Å setup is not what the defaults implement, but every RBF parameter
is configurable (`num_gaussians`, `cutoff`), so this is a configuration
difference rather than a mathematical defect.

---

## 3. Component-by-component mathematical review

### 3.1 Atomic embedding

**Implementation:** `crates/mi-models/src/schnet/embedding.rs`
(`AtomicEmbedding::forward` lines 73-75; `push_values` lines 29-36;
`from_cursor` lines 45-62).

- The table is `[num_atom_embeddings, hidden_channels]`; `forward` calls
  `select(&self.table, 0, atomic_numbers)` and returns `[N, F]`.
- `SchNetBatch::from_host` rejects atomic numbers outside `1..=118`
  (`batch.rs` lines 199-205), and `SchNetConfig::validate` requires
  `num_atom_embeddings >= 119` (`mod.rs` lines 211-218). Every validated
  index is therefore in bounds; row `0` is never addressed.
- The `select` backward accumulates gradients for repeated atomic numbers
  and leaves unused rows at zero. This is verified analytically in
  `embedding.rs` tests (lines 112-155) and end-to-end in
  `schnet_model.rs::embedding_gradients_cover_only_present_atomic_numbers`
  (lines 493-505). **PASS** for indexing and gradient semantics.

**Initialization observation:** `push_values` calls
`push_linear_values(values, rng, num_embeddings, hidden_channels, false)`,
i.e. Glorot-uniform with `fan_in = 119` (vocabulary size) and
`fan_out = F`; for the default configuration the bound is
`√(6/247) ≈ 0.156` (standard deviation ≈ 0.09). PyTorch/SchNetPack
`nn.Embedding` defaults to `N(0,1)` (standard deviation 1.0), and the
Paper only says "randomly initialized". Glorot on an embedding table is
not a mathematical error, but it is a significant scale/convention
deviation with no ablation or evidence that it is beneficial. See Section
5 and **F-05**.

### 3.2 Gaussian radial basis

**Implementation:** `crates/mi-models/src/schnet/rbf.rs`
(`gaussian_parameters` lines 51-70; `GaussianRbf::expand` lines 142-148).

For `K >= 2`:

```text
μ_k = k · r_c / (K - 1),   k = 0..K-1
σ   = r_c / (K - 1)
γ   = 1 / (2σ²)
φ_k(d) = exp(-γ (d - μ_k)²)
```

This matches SchNetPack's `GaussianRBF` exactly:
`offset = linspace(start, cutoff, n_rbf)`,
`width = |offset[1] - offset[0]|`, `coeff = -0.5 / width²`,
`exp(coeff · (input - offset)²)`. The implementation computes centers and
`γ` in `f64`, narrows to `f32`, and stores centers as fixed constants
`[1, K]` (not trainable), matching SchNetPack's default
`trainable=False`.

- `expand` uses `unsqueeze` → `broadcast_sub` → `mul` → `mul_scalar(-γ)`
  → `exp`, all tensor operations on the caller's device. It is
  differentiable with respect to the distance tensor and has no host
  round-trip. The analytic gradient test
  (`rbf.rs::gaussian_rbf_gradient_matches_analytic_derivative`, lines
  263-290) matches
  `d/dd Σ_k φ_k(d) = Σ_k -2γ(d-μ_k)φ_k(d)` within `1e-4`. **PASS**.
- `K = 1` is handled as `μ_0 = r_c/2`, `σ = r_c`, `γ = 1/(2r_c²)`. This
  is a reasonable extension; SchNetPack's `GaussianRBF` would fail for
  `K=1` because it indexes `offset[1]`. The implementation's `K=1` test
  (`single_gaussian_centers_at_midpoint_and_peaks_there`, lines 249-261)
  is self-consistent. **PASS** (extension, not a Paper feature).
- Extreme distances: for `d=100`, `exp` underflows to `0` in `f32`
  without NaN (`rbf.rs` lines 388-410). Gradients there are zero, which
  is correct for the underflowed tail.
- Distance input: distances are precomputed on the host in `f64` and
  narrowed to `f32` in `pack_graphs` (`mi-featurization/src/schnet.rs`
  line 188); this is a standard precision choice for geometry inputs, but
  means the model itself is not differentiable with respect to Cartesian
  coordinates (no in-graph distance computation). For QM9 property
  prediction this is acceptable; for force training it would not be.
  See Section 8.

### 3.3 Cosine cutoff

**Implementation:** `crates/mi-models/src/schnet/rbf.rs::cosine_cutoff`
(lines 162-172); applied in `cfconv.rs` lines 258-260; neighbor builder
in `mi-featurization/src/schnet.rs::cutoff_graph` (lines 113-150).

```text
f_cut(r) = 0.5 · (cos(π · min(r, r_c) / r_c) + 1)
```

- For `r < r_c` this is exactly the standard cosine envelope. For
  `r >= r_c`, `clamp_max` yields `r_c`; the cosine evaluates to `-1` in
  `f32` (rounding error in the angle is far below the threshold needed to
  change the rounded cosine), so the value is zero. The unit test checks
  `r = 2.0, 2.5, 10.0` at `r_c = 2.0` within `1e-6` (`rbf.rs` lines
  292-330). **PASS**.
- **Boundary behavior:** `f_cut(r_c) = 0`, and the analytic derivative
  `-0.5 (π/r_c) sin(πr/r_c)` is zero at `r = r_c`. The clamp passes zero
  gradient for `r > r_c`; the test confirms exact zero gradient at
  `r = 2.5` (`rbf.rs` lines 332-367). The envelope is `C¹` at the
  boundary; its second derivative jumps (inside:
  `-0.5(π/r_c)² cos(πr/r_c)`, at the boundary `+0.5(π/r_c)²`; outside
  zero). That is the standard cosine cutoff and not a defect. At exactly
  `r = r_c`, if the clamp passes a gradient at equality, the `f32`
  `sin(π)` factor is about `-8.7e-8`, so the numerical derivative is
  `O(1e-7)` rather than bitwise zero; negligible, and the neighbor list
  excludes `r >= r_c` anyway. **PASS with note**.
- **Interaction with neighbor construction:** `cutoff_graph` emits every
  ordered pair `(i, j)` with `i != j` and strict `r_ij < cutoff`
  (`mi-featurization/src/schnet.rs` lines 130-143; tests lines 238-250).
  The strict exclusion of the boundary is consistent with the envelope
  vanishing at `r_c`; no signal is lost. The model also handles an edge
  with `r >= r_c` by multiplying by zero, so a caller-provided edge list
  with over-cutoff edges is harmless in value (though wasteful).
  **WARNING:** there is no check that the cutoff used to build the host
  neighbor list equals `SchNetConfig::cutoff`. If the featurization
  cutoff is smaller than the model cutoff, interactions inside the
  model's cutoff are silently omitted; if larger, extra edges contribute
  zero. The model crate deliberately does not depend on featurization, so
  this must be enforced by the Phase 3 collate/benchmark code or a shared
  helper. No test covers mismatched cutoffs.

### 3.4 Continuous-filter convolution

**Implementation:** `crates/mi-models/src/schnet/cfconv.rs`
(`CfConv::forward` lines 241-273; `FilterNetwork::forward` lines 130-133).

Actual operation sequence:

1. `radial = rbf.expand(distances)` — `[E, R]` (lines 255-256).
2. `filters = filter.forward(radial)` — `hidden = shifted_softplus(W1
   radial + b1)`; `filters = W2 hidden` (no bias) — `[E, F_f]` (lines
   257, 130-133).
3. `envelope = cosine_cutoff(distances, cutoff)` — `[E]`; `weights =
   filters * envelope[:, None]` — `[E, F_f]` (lines 258-260).
4. `projected = input.forward(features)` — `W_in x`, `[N, F_f]` (line
   262).
5. `neighbor_features = select(projected, 0, edges.src())` — `[E, F_f]`
   (line 264).
6. `messages = neighbor_features * weights` — `[E, F_f]` (line 265).
7. `zeros = zeros([N, F_f])`; `aggregated = select_assign_add(zeros, 0,
   edges.dst(), messages)` — `[N, F_f]` (lines 267-271).
8. `output.forward(aggregated)` — `W_out a`, `[N, F]` (line 272).

**Verified correct against the reference:**

- **Filter input:** Gaussian RBF expansion of the distance, not the raw
  distance; cutoff multiplies the filter output. Matches SchNetPack
  (`Wij = filter_network(f_ij) * rcut_ij[:, None]`).
- **Shifted softplus placement in the filter network:** one activation
  between the two filter linear layers; matches SchNetPack's
  `Dense(n_rbf, n_filters, activation=ssp)` followed by `Dense(...)`
  with no activation. (The Paper's wording "two dense layers with
  softplus activations" could be read as activating both, but SchNetPack
  and common SchNet implementations use a single activation between the
  two linears; the implementation matches the canonical code. **PASS**
  with that clarification.)
- **Source/destination convention:** edges are `src -> dst`; the message
  from `src` (neighbor `j`) is added into `dst` (center `i`). This matches
  SchNetPack's `idx_j` (neighbor) gathered and scattered into `idx_i`
  (center). `cutoff_graph` emits both directions for every pair, so the
  interaction is bidirectional. The direction is unit-tested in
  `cfconv.rs::forward_respects_directed_src_dst_convention` (lines
  423-449) and in `schnet_model.rs::edge_ordering_is_invariant_and_edge_content_is_respected`
  (lines 689-747). **PASS**.
- **Scatter-add:** `select_assign_add` wraps Burn
  `select_assign(..., IndexingUpdateOp::Add)` (`indexing.rs` lines
  80-113); duplicate destinations accumulate in forward and route
  gradients correctly in backward. Verified by closed-form forward and
  gradient tests (`cfconv.rs` lines 385-421 and 462-540). **PASS**.
- **Edge-less handling:** `edges == None` returns exact zeros `[N, F]`
  (`cfconv.rs` lines 247-253); tested at lines 451-460. **PASS** as a
  zero-message convention.

**Deviations:**

- **Missing shifted-softplus after aggregation** — see Section 4 and
  **F-01**. This is the critical failure.
- **Missing second-layer bias in `FilterNetwork`** — `push_values` and
  `from_cursor` construct the second `Linear` with `bias = false`
  (`cfconv.rs` lines 85, 112-120), while SchNetPack's second `Dense` has
  `bias=True` by default. This removes a learned distance-dependent
  offset `f_cut(r) · b2` from every filter. It is a parameterization
  deviation, not a fundamental mathematical error; classify **WARNING**
  (**F-04**).
- **No bias on `cfconv.output`** — `CfConv::from_cursor` builds `output`
  with `bias = false` (`cfconv.rs` lines 214-222), whereas SchNetPack's
  first `f2out` `Dense(F_f -> F)` has `bias=True` (and is activated).
  In the current code the only post-aggregation bias is in
  `output_transform`; once the missing activation is added, bias
  placement must also be aligned (bias before the activation, per the
  Paper's atom-wise `W x + b` definition and SchNetPack). See Section 4.

### 3.5 Interaction blocks

**Implementation:** `crates/mi-models/src/schnet/interaction.rs`
(`InteractionBlock::forward` lines 126-136; parameter construction lines
75-117).

```text
transformed = input_transform(x)          Linear F→F, bias=false
convolved   = cfconv(transformed, ...)    [N, F]
projected   = output_transform(convolved) Linear F→F, bias=true
x'          = x + projected               residual
```

Compare with the Paper and SchNetPack (Section 2.1):

```text
Paper:      atom-wise → cfconv → atom-wise → softplus → atom-wise → residual
SchNetPack: in2f (F→F_f, no bias) → cfconv scatter →
            Dense(F_f→F, bias, ssp) → Dense(F→F, bias, no activation) →
            residual x + v
Current:    Linear F→F (no bias) → cfconv (with internal Linear F→F_f,
            filter/cutoff/scatter, Linear F_f→F no bias) →
            Linear F→F (bias) → residual
```

Consequences:

1. **No shifted softplus after cfconv aggregation.** The interaction
   branch contains no feature non-linearity except inside the
   filter-generating network. This contradicts the Paper's explicit
   "two more atom-wise layers with a softplus non-linearity in between"
   and SchNetPack's `f2out` activation.
2. **Effective collapse of linear layers.** `output_transform ∘
   cfconv.output` is a single affine map `F_f → F` (bias from
   `output_transform` only); `cfconv.input ∘ input_transform` is a single
   linear map `F → F_f` (both no bias). So each block's non-filter path
   is effectively `linear → filter-weighted scatter → linear → residual`,
   not SchNet's nonlinear atom-wise update. The extra matrices add
   parameters and change the effective initialization distribution
   (product of two random matrices) without adding expressivity.
3. **Edge-less behavior differs from SchNetPack.** With zero messages,
   the current block produces `x + b_out` (only the output-transform bias
   acts; `interaction.rs` doc lines 28-33). In SchNetPack, the zero
   message passes through `Dense(F_f→F, bias, ssp)` and
   `Dense(F→F, bias)`, producing a nonzero nonlinear atom-wise update even
   for an isolated atom. The Phase 2 report's claim that `x + b_out`
   "match[es] the zero-message scatter of a dense implementation"
   (`docs/research/schnet-phase-2-implementation.md` lines 193-205) is
   true only for the current (non-SchNet) architecture, not for the
   reference SchNet block.

**Verdict: FAIL (F-01, F-02).** This is not a minor activation choice; it
removes the feature nonlinearity that makes SchNet interaction blocks
expressive beyond distance-dependent linear mixing. The model is still a
valid differentiable message-passing network and may learn something on
QM9, but its capacity and inductive bias differ substantially from
SchNet, and no QM9 evidence exists to establish suitability.

### 3.6 Atom-wise readout

**Implementation:** `crates/mi-models/src/schnet/output.rs`
(`ReadoutNetwork::forward` lines 116-120; `push_values` lines 50-59) and
`crates/mi-models/src/schnet/mod.rs::SchNet::forward` (lines 347-353).

```text
h1 = ssp(W0 x + b0)        F→F
h2 = ssp(W1 h1 + b1)       F→F
y_atom = W2 h2 + b2        F→T
y_molecule[m] = Σ_{i: batch_index[i] = m} y_atom[i]
```

- **Layers/activations:** two hidden layers with shifted softplus and a
  linear output layer, applied atom-wise with shared weights. The Paper
  does not specify readout depth; SchNetPack's `Atomwise`/`build_mlp`
  commonly uses `n_layers=2` (one hidden layer, i.e. `F→F ssp → F→T`),
  so this implementation has one extra hidden layer relative to that
  common configuration. Both are standard "atom-wise MLP with shifted
  softplus and linear output"; classify as **WARNING** (hyperparameter
  variant, not a mathematical error). **F-06**.
- **Atomic contributions and molecular summation:** `select_assign_add`
  over `batch_index` into zeros `[B, T]` is a correct per-molecule sum.
  Molecules cannot mix because each atom has exactly one `batch_index`
  and edges crossing molecules are rejected. Duplicate accumulation and
  gradient routing are the same verified scatter primitive. **PASS**.
- **Multi-target behavior:** the shared trunk feeds a `[F, T]` linear
  head; targets are predicted independently, with no output activation
  (appropriate for unbounded regression). Target width is validated
  against `SchNetConfig::num_targets` in `SchNet::forward` (lines
  335-342). **PASS** for mechanics; implications for `gap = LUMO - HOMO`
  are discussed in Section 8.

---

## 4. Activation placement analysis

### 4.1 What the reference requires

Paper, Section 4.1 (verbatim):

> "As shown in the interaction block in Fig. 2, the residual `v_i^l` is
> computed through an atom-wise layer, an interatomic continuous-filter
> convolution (cfconv) followed by two more atom-wise layers with a
> softplus non-linearity in between."

Paper, Section 4.2: shifted softplus `ssp(x) = ln(0.5e^x + 0.5)` is used
"throughout the network".

SchNetPack, `SchNetInteraction`:

```python
self.in2f = Dense(n_atom_basis, n_filters, bias=False, activation=None)
self.f2out = nn.Sequential(
    Dense(n_filters, n_atom_basis, activation=activation),   # shifted_softplus
    Dense(n_atom_basis, n_atom_basis, activation=None),
)
...
x = self.in2f(x)
Wij = self.filter_network(f_ij) * rcut_ij[:, None]
x = scatter_add(x[idx_j] * Wij, idx_i, dim_size=x.shape[0])
x = self.f2out(x)   # linear + shifted_softplus, then linear
```

So after aggregation the required order is:

```text
a_i = Σ_j ...                  (aggregated [N, F_f])
u_i = shifted_softplus(W_a a_i + b_a)     (atom-wise layer + ssp)
v_i = W_b u_i + b_b                       (final atom-wise layer)
x_i' = x_i + v_i
```

The activation is between the two post-cfconv atom-wise layers, i.e.
after the first post-aggregation linear transformation and before the
final one. Equivalently, if the first post-aggregation map is called the
"output projection" of the cfconv, the required shifted softplus follows
that projection and precedes the final `F→F` transformation.

### 4.2 What the code actually does

`crates/mi-models/src/schnet/cfconv.rs::CfConv::forward`:

```text
aggregated = select_assign_add(zeros, 0, dst, messages)   # [N, F_f]
self.output.forward(&aggregated)                          # Linear F_f→F, bias=false
```

`crates/mi-models/src/schnet/interaction.rs::InteractionBlock::forward`:

```text
let convolved = self.cfconv.forward(&transformed, edges, rbf)?;
let projected = self.output_transform.forward(&convolved)?;  // Linear F→F, bias=true
Ok(add(x, &projected)?)
```

There is no `shifted_softplus` call between `cfconv.output` and
`output_transform`, nor anywhere else in the interaction branch. The
only shifted softplus calls in the model are:

- `FilterNetwork::forward` (`cfconv.rs` line 131) — inside the distance
  filter;
- `ReadoutNetwork::forward` (`output.rs` lines 117-118) — after all
  interaction blocks.

Therefore the interaction residual branch is, algebraically:

```text
v = (W_out_blk) · (W_cf_out) · Σ_e ( (W_cf_in W_in_blk x)[src] ⊙ W(r_e) ) + b_out_blk
  = W_eff · Σ_e ( (W_pre x)[src] ⊙ W(r_e) ) + b_eff
```

where `W_eff = W_out_blk W_cf_out` and `W_pre = W_cf_in W_in_blk` (no
nonlinearity between the factors). The two adjacent linear maps in each
pair are mathematically redundant: they collapse into one matrix. The
block is a distance-filtered linear mixing plus a residual, not a
nonlinear SchNet interaction block.

Even under the most generous reading that counts `cfconv.output` as the
"first atom-wise layer after cfconv" and `output_transform` as the
"second", the required shifted softplus between them is absent, so the
Paper/SchNetPack architecture is still not implemented. Moreover the
Paper's atom-wise layer includes a bias (`W x + b`), whereas
`cfconv.output` has `bias=false`; the activation input in SchNetPack is
`W a + b` with `bias=True`.

### 4.3 Why the tests pass anyway

- `cfconv.rs` tests use `identity_cfconv`, which sets
  `filter.0.weight = 0` (`cfconv.rs` line 333) so the filter is constant
  across edges; they test scatter-add and cutoff, not a full nonlinear
  interaction block.
- `schnet_model.rs` tests check finiteness, parameter-gradient presence,
  invariance, isolation, and self-consistency. None compares the model
  against a reference SchNet block or asserts that a shifted-softplus
  activation exists after aggregation. A purely linear post-cfconv path
  still receives finite nonzero gradients for all parameter tensors, so
  `all_parameters_receive_finite_nonzero_gradients_across_blocks` passes.
- The finite-difference test perturbs one parameter and compares against
  the same implementation's autodiff; it validates the autodiff plumbing,
  not architectural correctness.
- Invariance and isolation hold for any distance-based model, including
  this one; they do not distinguish SchNet from a linear-mixing variant.

**Conclusion for this section: FAIL.** The activation placement is
unambiguously incorrect relative to both the Paper and SchNetPack. This
is the single most important correction needed before calling the model
SchNet or benchmarking it as SchNet on QM9.

---

## 5. Initialization analysis

### 5.1 What is implemented

| Parameter | Implementation | Reference |
|---|---|---|
| Embedding table | Glorot uniform `U(-√(6/(119+F)), +√(6/(119+F)))` (`embedding.rs` lines 29-36; `init.rs` lines 36-41) | SchNetPack `nn.Embedding` default `N(0,1)`; Paper "randomly initialized" |
| Linear weights | Glorot uniform (`layers.rs::push_linear_values` lines 78-90) | SchNetPack `Dense` default `xavier_uniform_` (matches) |
| Linear biases | Uniform `[-1/√fan_in, +1/√fan_in]` (`layers.rs` lines 86-89) | SchNetPack `Dense` default `bias_init=zeros_` (differs) |
| Filter net layer 0 | Weight Glorot, bias uniform; `ssp` after (`cfconv.rs` lines 84, 130-133) | SchNetPack `Dense(R→F_f, bias=True, activation=ssp)` (matches, except bias init nonzero) |
| Filter net layer 1 | Weight Glorot, **no bias**, no activation (`cfconv.rs` lines 85, 112-120) | SchNetPack `Dense(F_f→F_f, bias=True, no activation)` (missing bias) |
| Readout layers | Three linears, all with Glorot weights and uniform biases (`output.rs` lines 50-59) | SchNetPack `Atomwise`/`build_mlp`: Xavier weights, zero biases |
| Determinism | SplitMix64 per seed (`init.rs` lines 11-41); tested seeds 42/43 (`schnet_model.rs` lines 277-310) | Not a Paper requirement; good reproducibility property |

### 5.2 Mathematical check of the "zero biases starve gradients" claim

The code documentation (`layers.rs` lines 13-17; `schnet/mod.rs` lines
122-128) and the Phase 2 report (Section 6.2, lines ~316-323) claim:

> "shifted softplus vanishes at zero, so zero biases would make every
> filter-network output and every readout hidden activation vanish at
> initialization, starving the downstream weights of gradient on the
> first step."

This is **mathematically incorrect** for the implemented network:

1. `ssp(x) = ln(1 + e^x) - ln 2` has `ssp(0) = ln 2 - ln 2 = 0`, but its
   derivative is the logistic sigmoid:
   `ssp'(x) = e^x / (1 + e^x) = σ(x)`, and `ssp'(0) = 0.5 ≠ 0`. A zero
   preactivation is therefore not a dead point; the local gradient is
   half of the maximum.
2. With zero biases and random nonzero weights, preactivations are not
   zero at initialization:
   - Readout first layer: input `x` is the atom embedding (nonzero
     random vector), so `W0 x` is generically nonzero; `h1 = ssp(W0 x)`
     is nonzero.
   - Filter network first layer: input `φ(r)` is the Gaussian RBF vector
     of an edge with `r < r_c`; at least one center is close to `r` and
     `φ_k > 0` (for default `K=50`, `r_c=5`, the nearest center gives
     `exp(-γ Δ²)` of order `O(0.1-1)`), so `W1 φ` is generically nonzero;
     `h = ssp(W1 φ)` is nonzero.
   - Filter network second layer: with zero bias it is `W2 h`, with
     random `W2` and nonzero `h`, generically nonzero.
3. Even in the degenerate case where a preactivation is exactly zero,
   the gradient to that layer's weight and bias is
   `δ ⊙ ssp'(0) = 0.5 δ` propagated through the layer input, which is
   nonzero whenever the layer input is nonzero. Only the gradient to the
   immediately following layer's weight `W_next` vanishes through the
   zero hidden vector `h = 0` (`∂L/∂W_next = δ h^T = 0`), and `W_next`'s
   bias still receives `δ`. So "every downstream weight" would not be
   starved even then.
4. Consequently, zero biases would **not** make activations vanish
   throughout the network or starve downstream gradients at
   initialization. Nonzero bias initialization is a standard PyTorch
   `nn.Linear` convention and is harmless in practice, but it is not
   required for the stated reason and it deviates from SchNetPack's
   zero-bias initialization. The documentation and Phase 2 report should
   be corrected regardless of whether the initialization is kept.

**Verdict for initialization: WARNING (F-05).** The nonzero biases are
plausible and harmless, and the deterministic generator is sound; the
justification is false, embedding initialization is non-standard, and
the filter-network second-layer bias is missing. No change was made.

---

## 6. Physical invariance review

| Property | Why it holds in the implementation | Test evidence | Verdict / gaps |
|---|---|---|---|
| Translation invariance | Model consumes only atomic numbers, edge distances, graph indices; coordinates are only used host-side in `cutoff_graph` (`mi-featurization/src/schnet.rs` lines 130-143) | `schnet_model.rs::predictions_are_translation_invariant` (lines 559-576): one shift `(1.5, -2.25, 0.75)`, tolerance `1e-4` | **PASS** by construction; test covers one vector/two molecules only |
| Rotation invariance | Distances are Euclidean norms in `f64`; invariant under `O(3)` | `predictions_are_rotation_invariant` (lines 578-608): one composite rotation (0.6 rad z, 0.35 rad x), checks edge count preserved, tolerance `1e-4` | **PASS** conditional on same neighbor graph; no near-cutoff rotation test where rounding could add/remove an edge; reflections also invariant (not tested) |
| Atom permutation invariance | Embedding lookup is per-atom; interaction gather/scatter is index-based; readout sums per atom; no atom-order-dependent parameters | `predictions_are_permutation_invariant` (lines 610-640): global reversal across water+methane, edges and `batch_index` remapped, tolerance `1e-4` | **PASS**; only one permutation; no random permutations or repeated-species stress test |
| Molecular batch isolation | `from_host` rejects edges whose endpoints have different `batch_index` (`batch.rs` lines 238-247); readout scatters by `batch_index` into separate molecule rows; no cross-molecule mixing | `molecules_in_a_packed_batch_are_isolated_and_batch_order_independent` (lines 642-686): packed water+methane equals singles within `1e-5`; swapped order swaps rows; `schnet_batch.rs` cross-molecule edge rejection (lines 251-263) | **PASS** for isolation; missing: batch with >2 molecules, mixed sizes, molecule with no edges inside an edge-containing batch, empty-molecule validation |
| Distance dependence | Filter weights are functions of `r` via RBF + cutoff; message magnitude depends on `r` | `edge_ordering_is_invariant_and_edge_content_is_respected` (lines 688-747): 0.9→1.1 Å changes prediction >`1e-5`; cfconv closed-form cutoff tests | **PASS** that distance matters; **WARNING**: cfconv unit tests zero `filter.0.weight`, so distance dependence through the RBF/filter network (not just cutoff) is not directly tested |
| Cutoff continuity | Cosine envelope is continuous and `C¹` at `r_c`; zero beyond; strict host cutoff `< r_c` | `rbf.rs` tests lines 292-367; `mi-featurization/schnet.rs` tests lines 238-250 | **PASS**; `C²` discontinuity is standard; exact-boundary `f32` derivative is `O(1e-7)`; host/model cutoff mismatch untested (Section 3.3) |
| Edge-direction consistency | `src -> dst` adds message from source into destination; host emits ordered pairs for both directions | `cfconv.rs::forward_respects_directed_src_dst_convention` (lines 423-449); model direction-change test (lines 713-747); `mi-featurization` water graph test (lines 218-236) | **PASS**; model also accepts asymmetric/one-direction edge lists without validation, so callers must supply the full directed neighbor graph |

**Batch-construction validation gaps (WARNING, F-08):** `from_host`
(`batch.rs` lines 175-328) validates lengths, atomic-number range, index
ranges, cross-molecule edges, finite distances, target lengths, and mask
values, but it does **not** validate:

- `edge_src[e] != edge_dst[e]` (self-loops are accepted; host builder
  excludes them, but the public batch API does not);
- uniqueness of `(src, dst)` pairs (duplicate edges are accepted and
  double-count messages; host builder emits each ordered pair once);
- non-negative distances (`distances = [-1.0]` is finite and accepted,
  producing a non-physical cutoff/RBF value);
- that every molecule `0..num_molecules-1` has at least one atom, or that
  `batch_index` values are contiguous/grouped (an empty molecule yields a
  zero prediction row; scatter-add still works, but the target/loss
  semantics are questionable);
- non-finite target values explicitly in `from_host` (they are rejected
  later by `Tensor::from_data` validation as `ModelError::Tensor`, not
  `InvalidConfig`; the doc mentions this, but there is no test).

These are not exercised by the QM9 host builder, which emits valid
directed unique nonnegative pairs, but they are holes in the public
invariant contract and in test coverage.

---

## 7. Gradient and numerical stability review

### 7.1 Autodiff path inspection

| Path | Implementation | Evidence | Verdict |
|---|---|---|---|
| Embedding lookup | `select` (`indexing.rs` lines 47-60) wraps Burn `select`; backward sums repeated indices | `embedding.rs` lines 126-155 exact expected gradient vector `[0,0, 2,2, 0,0, 0,0, 1,1, 0,0]`; `schnet_model.rs` lines 493-505 checks rows 1,6,8 nonzero and all others exactly zero | **PASS** |
| RBF expansion | `broadcast_sub`, `mul`, `mul_scalar`, `exp` on distances (`rbf.rs` lines 142-148) | Analytic derivative test `rbf.rs` lines 263-290 within `1e-4` | **PASS** |
| Cutoff | `clamp_max`, `mul_scalar`, `cos`, `add_scalar`, `mul_scalar` (`rbf.rs` lines 162-172) | Analytic gradient test lines 332-367; zero gradient beyond cutoff | **PASS** (boundary note above) |
| Filter network | `shifted_softplus` (`activation.rs` lines 55-62: Burn `softplus(x, 1.0) - LN_2`, threshold 20) → `Linear` | Nonzero filter-weight gradients only checked for finiteness/nonzero (`cfconv.rs` lines 505-531); no analytic check with nonzero `filter.0.weight`; closed-form tests use `filter.0.weight = 0` | **PASS** plumbing; **WARNING** coverage gap |
| Scatter-add | `select_assign_add` (`indexing.rs` lines 80-113) wraps Burn `select_assign(..., Add)`; zeros target created each forward | Closed-form forward with duplicate destination (`cfconv.rs` lines 385-421); source-feature gradient equals `Σ_{e:src=j} w(d_e)` and filter-bias gradient matches analytic formula (lines 462-540) | **PASS** |
| Residual | `add(x, &projected)` (`interaction.rs` line 135) | `all_parameters_receive_finite_nonzero_gradients_across_blocks` (lines 454-490) and optimizer step test (lines 778-820) | **PASS** for connection; branch missing activation (Section 4) |
| Readout | Two `shifted_softplus` + linear head; scatter-add over `batch_index` | All readout parameter gradients finite/nonzero on edged and edge-less batches (`schnet_model.rs` lines 393-451, 454-490) | **PASS** |
| Finite difference | Central difference `h = 1e-2` on the largest autodiff component, tolerance `5e-2|g| + 1e-3` (`schnet_model.rs` lines 507-557) | Passes, but single component and coarse f32 tolerance | **WARNING** weak validation of full-model gradients |

`shifted_softplus` uses Burn's numerically stable softplus with
`beta = 1.0` and the default threshold `20.0` (verified in the local Burn
0.22.1 source: `softplus_with_threshold` masks `beta*x > 20` to the
linear branch and uses `log1p` on the negative tail). For `x > 20`,
`ssp(x) = x - ln 2` differs from exact `softplus(x) - ln 2` by less than
`e^{-20} ≈ 2e-9`; for very negative `x`, `log1p(exp(x))` is accurate and
`ssp(x) → -ln 2` with gradient `σ(x) → 0`. No overflow/NaN at reasonable
inputs. **PASS** for the activation implementation.

### 7.2 Numerical-stability observations and risks

1. **Saturation / dead gradients:** `shifted_softplus` has range
   `(-ln 2, ∞)` and derivative `σ(x)`, which underflows to zero for
   large negative preactivations (e.g. `x < -16` gives derivative
   `< 1.1e-7` in `f32`). With Glorot weights and the current initial
   scale, preactivations are modest, so initial dead units are unlikely;
   after training with large features/biases, saturation is possible.
   There is no normalization layer and no diagnostic test. **WARNING**.
2. **No gradient clipping / finite-loss guard / early stopping**
   (`train.rs` lines 229-254 runs forward/backward/step without checks).
   SchNet sums per-atom outputs and accumulates filter-weighted messages;
   gradients can be larger than in the descriptor MLP. Training
   stability on QM9 is unverified. **WARNING / UNVERIFIED**.
3. **Unused parameters on edge-less batches:** When `edges == None`,
   `input_transform.weight`, `cfconv.input.weight`, filter weights, and
   `cfconv.output.weight` are absent from `Gradients`; `update_with`
   skips them (`mod.rs` lines 372-382). This is documented and works for
   value updates, but `Adam::step` increments its global `timestep` for
   every optimizer call (`optimizer.rs` line 201) even when a parameter
   is skipped; when that parameter reappears after skipped steps, its
   bias-corrected moments use the larger timestep even though its moments
   did not decay during the skipped steps. This is a minor optimization
   inconsistency, not a gradient error; QM9 molecules are almost all
   multi-atom, so impact is likely small. **WARNING**.
4. **No multi-step training convergence test:** The smoke tests only
   check that one SGD step changes parameters and keeps them finite, and
   that `train_batches` runs 3 epochs without NaN on a 2-batch fixture
   (`schnet_model.rs` lines 778-877). There is no check that loss
   decreases on a learnable toy problem, no long-run stability check, and
   no comparison against a reference implementation's gradients.
   **WARNING / UNVERIFIED**.
5. **Duplicate edges / self-loops / negative distances** accepted by
   `from_host` (Section 6) could produce double-counted messages or
   nonphysical filters if callers misuse the API; the QM9 host builder
   does not produce them. **WARNING**.
6. **f32-only, CPU Flex:** Burn's Flex CPU backend is eager and scalar in
   places; there is no GPU or mixed-precision verification. For QM9
   scale, performance and memory are unmeasured (Phase 2 report makes no
   performance claim). **UNVERIFIED** (performance, not correctness).
7. **Zero allocator copies:** `Tensor::<2>::zeros` is called inside every
   cfconv forward (per block) and readout (`cfconv.rs` lines 267-270;
   `mod.rs` lines 348-351) using `from_data`; this is a host-to-device
   transfer of zeros each forward, not a device-to-host round-trip. It
   does not break autodiff, but is unnecessary per-step overhead if
   performance matters. Minor **WARNING** (performance).

---

## 8. QM9 readiness assessment

### 8.1 Targets, units, masking

- **Layout and units:** `Targets::extract` produces `[homo, lumo, gap]`
  in electronvolts (`mi-featurization/src/targets.rs` lines 18-53);
  `mi-io/src/qm9.rs` defaults to Hartree source units and converts to eV
  at import (`qm9.rs` lines 57-63, 169, 223; `import.rs` lines 329-347,
  370). `Energy` uses CODATA 2018 Hartree→eV (`mi-data/src/property.rs`
  lines 34-59). **PASS** for units and storage.
- **Gap derivation:** `ElectronicProperties::homo_lumo_gap` returns the
  stored gap when present, otherwise `LUMO - HOMO` when both levels are
  present, otherwise `None` (`property.rs` lines 136-141); `Targets`
  mirrors this (`targets.rs` lines 49-52). QM9 provides all three fields
  for characterized molecules, so the mask is normally all ones; missing
  values are represented as `0.0` value + `0.0` mask and never invented.
  **PASS** for values/mask convention and missing-value semantics.
- **Batch and loss masking:** `SchNetBatch::from_host` validates mask
  entries are exactly `0.0` or `1.0`, stores `[B, T]` values/mask and a
  host `mask_sum` (`batch.rs` lines 252-268, 314-316). `train_batches`
  computes masked MSE
  `Σ (p - y)² m / Σ m`, skips all-masked batches on the host, and
  produces finite losses in tests (`train.rs` lines 229-254;
  `schnet_model.rs` lines 823-877). **PASS** for mechanics.
- **Target scaling:** The MLP baseline z-scores each target over the
  training subset and un-scales predictions before metrics
  (`mi-benchmark/src/main.rs` lines 293-308, 328-339, 635). No
  SchNet benchmark path exists yet, so nothing standardizes SchNet
  targets or inputs. Training SchNet on raw eV targets with the shared
  masked MSE would weight the three targets by their raw variances
  (HOMO/LUMO/gap differ in scale and offset) and would not be directly
  comparable to the baseline. Phase 3 must apply the same per-target
  training-only scalers (or document a different choice) and evaluate
  after unscaling. **WARNING / missing integration** (F-10).
- **Epoch mean-loss nuance:** `train_batches` accumulates
  `loss.item() * batch.samples()` and divides by `contributing`
  (`train.rs` lines 252-258), while the batch loss is normalized by
  present target entries. With mixed masks across batches, the epoch
  mean is sample-weighted, not presence-weighted as the module doc
  states (lines 11-20). For QM9's uniform masks this is harmless;
  for general missing-target datasets it is a reporting inconsistency.
  **WARNING** (minor).

### 8.2 Aggregation and physical scaling

The readout sums per-atom contributions per molecule (`mod.rs` lines
347-353). This is the standard SchNet/SchNetPack readout for QM9 and is
the right choice for extensive quantities such as total energy. HOMO,
LUMO, and gap are intensive orbital energies, not additive; sum pooling
makes the prediction scale with atom count. In practice SchNet models
use sum pooling for QM9 and rely on the small, chemically regular QM9
size range (up to 9 heavy atoms / 29 atoms) and target standardization;
this is an accepted inductive bias rather than a bug. It is still worth
recording as a modeling assumption: a size-aware/mean readout or
size-conditioned correction is not part of the Paper and is not
implemented. **PASS as standard practice; WARNING as an unexamined
assumption** (no ablation).

### 8.3 The `gap = LUMO - HOMO` relationship

The model predicts `[homo, lumo, gap]` independently through a shared
trunk and a linear `[F, 3]` head (`output.rs` lines 116-120). Nothing
enforces `gap_pred = lumo_pred - homo_pred`.

Modeling implications:

1. **Physical consistency:** Independent heads can produce predictions
   where `gap_pred ≠ lumo_pred - homo_pred`, or even `lumo_pred <
   homo_pred` while `gap_pred > 0`. Because QM9's stored gap is
   (essentially) the level difference, the three labels are linearly
   dependent; treating them as independent regression targets
   duplicates information and can produce internally inconsistent
   predictions.
2. **Standard multi-task practice:** Predicting all three independently
   (as SchNetPack's QM9 multi-target setup typically does) shares the
   representation across tasks and lets the gap loss contribute
   additional gradient signal; it often improves per-target accuracy
   compared with predicting only two levels. The inconsistency is
   usually small when predictions are accurate, but it is not zero.
3. **Alternative parameterizations:**
   - Predict `homo` and `lumo` only, then derive
     `gap = lumo - homo`. This guarantees exact consistency and reduces
     the output head, but it (a) requires deriving in raw eV after
     unscaling if target scalers are used, (b) cannot train a separate
     gap loss when only gap is present, and (c) may lose the beneficial
     multi-task regularization of a direct gap head.
   - Keep three heads but add a consistency penalty
     `λ · (gap_pred - (lumo_pred - homo_pred))²` (in raw eV or
     standardized space) or parameterize the gap head as
     `gap_pred = lumo_pred - homo_pred + Δ` with a penalty on `Δ`.
   - Keep independent heads but report a consistency diagnostic
     `mean |gap_pred - (lumo_pred - homo_pred)|` (in eV, after
     unscaling) alongside per-target MAE/RMSE/R² so users see the
     violation.
4. **Recommendation:** Do not impose the constraint automatically in the
   architecture without an experiment; it is a modeling decision. At
   minimum, Phase 3 should explicitly document the chosen parameterization
   and report the consistency diagnostic. Because `gap` is derived from
   `homo`/`lumo` in the data, the gap head is partly redundant
   supervision; whether it helps or hurts QM9 accuracy is an empirical
   question that has not been tested here. **WARNING / design decision
   required** (F-11).

### 8.4 Suitability verdict for QM9

- **Blocked by architecture:** With the interaction block missing its
  post-aggregation shifted softplus and effective atom-wise layer, the
  model is not SchNet. It may still train as a distance-aware
  message-passing regressor, but its capacity/inductive bias is reduced,
  and no accuracy claim relative to SchNet or the MLP baseline can be
  made.
- **No benchmark integration:** There is no `qm9-schnet` binary or flag,
  no collate of `Split` entries into `SchNetBatch`, no target
  standardization for SchNet, no validation checkpoint selection, no
  checkpoint serialization, and no pilot run. The only QM9 benchmark
  result in the repository is the descriptor MLP baseline
  (`benchmarks/qm9-baseline/result.md`: test MAE 0.2562 eV HOMO,
  0.3420 eV LUMO, 0.4153 eV gap, pooled 0.3378 eV; 60 epochs, batch
  size 1, 586 s training). Those numbers are context only; no SchNet
  accuracy has been measured.
- **Performance unverified:** Default `F=128`, 6 blocks, 128 filters,
  50 Gaussians, cutoff 5 Å on Flex CPU; no edge-count statistics, memory
  measurement, or per-epoch timing exists. `pack_graphs` produces
  directed edges for all pairs within 5 Å; QM9 molecules can have
  hundreds of directed edges each. A pilot subset run is required before
  any full QM9 training.
- **Verdict: FAIL as a claim of SchNet/QM9 readiness; UNVERIFIED as a
  general regressor until fixed and piloted.** After fixing F-01/F-02
  (and ideally F-04/F-05/F-06), integrating target scaling and a pilot
  benchmark, the model would be a reasonable candidate for QM9
  experiments.

---

## 9. Missing tests

The existing tests are strong for the P0 infrastructure and for
self-consistency, but the following are missing. Each item names the
behavior that is currently unverified.

### 9.1 Architecture-fidelity tests

1. **Reference-block comparison:** Build a tiny fixed-weight model and
   compare its forward output against a hand-computed or SchNetPack
   reference for one interaction block with nonzero filter weights
   (including the post-aggregation shifted softplus and two post-cfconv
   atom-wise layers). This would fail on the current code and is the
   single most valuable missing test.
2. **Activation presence test:** Construct weights for which a linear
   post-cfconv path and a shifted-softplus path differ measurably, and
   assert the nonlinear response (e.g., two messages summing to a
   negative preactivation should not equal the sum of separate linear
   responses). Currently nothing asserts the activation exists.
3. **Interaction-block closed-form test:** Exercise
   `InteractionBlock::forward` directly with hand-computable weights,
   including residual addition and the output-transform bias, rather than
   only testing `CfConv` in isolation.
4. **Filter-network closed form:** Test `FilterNetwork::forward` with
   nonzero first- and second-layer weights and biases against a host
   closed form, including the effect of a missing/present second-layer
   bias.

### 9.2 Component tests

5. **Filter distance dependence through cfconv:** Existing
   `identity_cfconv` sets `filter.0.weight = 0` (`cfconv.rs` line 333),
   so the filter is constant across edges. Add a cfconv test with
   nonzero `filter.0.weight` that checks `W(r)` depends on the RBF
   expansion and that gradients reach `filter.0.weight` and the distance
   tensor with the correct closed-form values.
6. **RBF edge cases:** `K = 2`; large `K`; `d = 0` gradient (center 0
   derivative zero, other centers nonzero); negative distance rejection
   or handling; very small/large cutoff; distances at centers; verify
   `K = 1` is documented as an extension not in SchNetPack.
7. **Cutoff boundary:** Gradient at exactly `r = r_c`; behavior for
   negative distances; very small cutoff; verify `clamp_max` gradient is
   exactly zero for `r > r_c` in a model context, and test the
   interaction between `cutoff_graph`'s strict `<` and the model's
   envelope at values just below/at/above cutoff.
8. **Embedding boundaries:** Atomic numbers 1 and 118; all 118 elements;
   row 0 never accessed; embedding gradient scale/sanity; initialization
   distribution check if the non-standard Glorot init is retained.
9. **Readout depth/multi-target:** `num_targets = 1` and `>3`;
   `hidden_channels != num_filters` combinations with multiple blocks;
   `num_gaussians = 1` with multiple blocks; readout sum with a molecule
   containing atoms of different elements (already partly covered) and
   with an isolated atom mixed into an edge-containing batch.

### 9.3 Batch-validation tests

10. Self-loop edge (`src == dst`): decide reject vs allow and test.
11. Duplicate `(src, dst)` edges: reject or document double counting and
    test.
12. Negative distance: reject and test.
13. Empty molecule / non-contiguous `batch_index` (e.g. `num_molecules =
    2`, all atoms in molecule 0): decide semantics and test.
14. Non-finite target values (`NaN`/`inf`) and mask values (`NaN`):
    verify typed error behavior.
15. Cutoff mismatch between `cutoff_graph` and `SchNetConfig::cutoff`:
    document or validate in integration.

### 9.4 Invariance and physical-property tests

16. Multiple random translations (including large translations where
    `f64` cancellation matters) and rotations; reflection invariance
    (follows from distances); near-cutoff rotation where edge inclusion
    may change due to rounding (document expected behavior).
17. Random atom permutations, multiple permutations, permutations within
    one molecule of a packed batch, and permutations with repeated
    species.
18. Packed batch with three or more molecules of different sizes, a
    molecule with no edges mixed with an edge-containing molecule, and
    swapped molecule order for more than two molecules.
19. Edge ordering with duplicate destinations and many edges; gradient
    invariance to edge order.
20. Full-model gradient with respect to distances (if distances are
    marked `require_grad`) and finite-difference checks for several
    parameter types (embedding, filter weights, interaction output
    transform, readout weights), not only the single largest component.
21. Multi-step training convergence test on a tiny learnable regression
    (loss decreases, no NaN over many steps), plus interleaved edge-less
    and edged batches to exercise optimizer state skipping.
22. QM9-specific target test: pack `Targets::extract` values/mask for a
    small set of real QM9 entries through `SchNetBatch`, verify values
    in eV, mask behavior, and (once implemented) target scaler
    un-scaling and gap-consistency diagnostic.

---

## 10. Prioritized issues

Severity here reflects scientific/architectural impact, not code style.
"FAIL" means incorrect or inconsistent with the intended architecture;
"WARNING" means plausible but requires clarification/additional tests;
"UNVERIFIED" means insufficient evidence; "PASS" means verified.

| ID | Status | Finding | Evidence (file / function / lines) | Required follow-up |
|---|---|---|---|---|
| **F-01** | **FAIL** | Missing shifted-softplus activation after cfconv aggregation; interaction block has no feature non-linearity outside the filter network | Paper Sec. 4.1; SchNetPack `SchNetInteraction.f2out`; `crates/mi-models/src/schnet/cfconv.rs::CfConv::forward` lines 271-272; `crates/mi-models/src/schnet/interaction.rs::InteractionBlock::forward` lines 132-135 | Restructure post-cfconv path to match SchNet: `Linear(F_f→F, bias)` → `shifted_softplus` → `Linear(F→F, bias)`; update parameter layout, docs, and reference tests. Do not claim SchNet until fixed. |
| **F-02** | **FAIL** (part of F-01) | Adjacent linear layers collapse: `input_transform`∘`cfconv.input` is one `F→F_f` linear; `cfconv.output`∘`output_transform` is one `F_f→F` affine; redundant parameters and changed effective init | `interaction.rs::push_values` lines 63-65; `cfconv.rs::CfConv::push_values` lines 176-178; `cfconv.rs::CfConv::forward` lines 262, 272; `interaction.rs` lines 132-135 | Align with SchNetPack: one pre-cfconv projection `F→F_f` (no bias) and the two-layer activated `f2out`; avoid redundant matrix products. |
| **F-03** | **FAIL** (consequence of F-01) | Edge-less batches differ from SchNetPack: current block gives `x + b_out`; SchNetPack applies `ssp` and a second linear even to zero messages; Phase 2 report's "matching dense zero-message scatter" claim is true only for the current architecture | `interaction.rs` doc lines 28-33; `cfconv.rs` lines 247-253; `docs/research/schnet-phase-2-implementation.md` lines 193-205; SchNetPack `SchNetInteraction.f2out` | Resolved automatically by F-01 fix; add edgeless reference test. |
| **F-04** | **WARNING** | Filter network's second linear has no bias, unlike SchNetPack `Dense(..., bias=True)`; `cfconv.output` also lacks the bias that SchNetPack's first `f2out` `Dense` has | `cfconv.rs::FilterNetwork::push_values` lines 78-86 (second `bias=false` line 85); `from_cursor` lines 112-120; `CfConv::from_cursor` lines 214-222 | Add the missing bias (or document intentional deviation and test equivalence); align bias placement with activation when F-01 is fixed. |
| **F-05** | **WARNING** | Initialization justification is mathematically false: `ssp(0)=0` but `ssp'(0)=0.5`; zero biases would not vanish activations or starve upstream weights because preactivations are generically nonzero. Nonzero uniform biases are standard PyTorch and harmless, but deviate from SchNetPack's zero-bias `Dense`; embedding uses Glorot with `fan_in=119` instead of `N(0,1)` | `crates/mi-models/src/schnet/layers.rs` lines 9-17, 78-90; `schnet/mod.rs` lines 122-128; `embedding.rs` lines 29-36; `init.rs` lines 36-41; Phase 2 report Sec. 6.2 and item 7; SchNetPack `nn/base.py` (`bias_init=zeros_`) and `nn.Embedding` | Correct the documentation/claim; decide whether to keep PyTorch-default nonzero biases or align with SchNetPack zero biases; document embedding init choice and test sensitivity if possible. No change made in this review. |
| **F-06** | **WARNING** | Readout depth differs from common SchNetPack `Atomwise` configuration: implementation has two hidden `F→F` layers (3 linears), SchNetPack `build_mlp(n_layers=2)` commonly has one hidden layer; Paper leaves readout unspecified | `output.rs::ReadoutNetwork::forward` lines 116-120; `push_values` lines 50-59; SchNetPack `nn/blocks.py::build_mlp` | Either align with the chosen reference configuration or document the deeper readout as an intentional variant and ablate/tune it. Not a mathematical error. |
| **F-07** | **WARNING** | Test suite does not verify architecture fidelity: `identity_cfconv` zeroes `filter.0.weight`, so RBF/filter-network distance dependence and filter gradients are untested; finite-difference check covers only one largest component with coarse f32 tolerance; no reference-output test; passing tests do not detect missing activation | `cfconv.rs` lines 330-349 (`identity_cfconv`, line 333); `cfconv.rs` tests lines 385-540; `schnet_model.rs::finite_difference_matches_autodiff_for_the_largest_gradient_component` lines 507-557 | Add reference-block test, nonzero-filter closed-form cfconv test, interaction-block closed-form test, and multi-parameter finite-difference checks. |
| **F-08** | **WARNING** | Public `SchNetBatch::from_host` accepts self-loops, duplicate `(src,dst)` edges, negative distances, and empty/non-contiguous molecules; no validation that host neighbor cutoff equals model cutoff | `batch.rs::from_host` lines 175-328 (checks at 199-250); `mi-featurization/src/schnet.rs::cutoff_graph` lines 113-150; `mod.rs::SchNetConfig.cutoff`; `schnet_batch.rs` validation cases lines 154-304 | Decide and enforce semantics (reject self-loops/duplicates/negative distances/empty molecules; add cutoff-consistency check in integration helper); add tests. |
| **F-09** | **WARNING** | Numerical/training stability not validated: no gradient clipping, finite-loss guard, multi-step convergence test, saturation diagnostics, or QM9-scale timing/memory; Adam timestep advances when parameters are skipped on edge-less batches | `train.rs` lines 229-254; `optimizer.rs` lines 194-230 (timestep line 201, update closure 211-229); `schnet_model.rs` lines 778-877 | Add toy convergence/stability tests; consider gradient clipping/finite-loss guard; align skipped-parameter Adam bias correction if edge-less batches are interleaved; run pilot timing. |
| **F-10** | **WARNING / UNVERIFIED** | No QM9 SchNet benchmark integration: no target standardization/unscaling for SchNet, no packed-batch collate from `Split`, no validation checkpoint selection, no checkpoint format, no pilot run; epoch mean-loss weights by sample count not presence count when masks differ | `mi-benchmark/src/main.rs` lines 293-308, 328-339, 635 (baseline only); `train.rs` lines 238-258; `targets.rs` lines 43-53, 79-98; Phase 2 report Sec. 12 | Implement Phase 3 benchmark path with training-only target scalers, masked loss, metrics in eV, checkpoint selection/serialization; fix epoch weighting or document; run pilot before full QM9. |
| **F-11** | **WARNING** | Independent `[homo, lumo, gap]` heads can violate `gap = lumo - homo`; QM9 gap is derived/stored from levels; sum pooling of intensive orbital energies is an unexamined standard assumption | `output.rs` lines 116-120; `mod.rs` lines 347-353; `mi-data/src/property.rs` lines 136-141; `targets.rs` lines 43-53 | Document the modeling choice; report consistency diagnostic; consider derived-gap or consistency-penalty variant only as a deliberate experiment. Do not impose automatically. |
| **F-12** | **UNVERIFIED** | No SchNet accuracy, performance, memory, or convergence evidence on QM9; default hyperparameters are SchNetPack-style, not Paper-literal, and untuned | No `qm9-schnet` code; Phase 2 report Sec. 12; `benchmarks/qm9-baseline/result.md` is MLP baseline only | Fix F-01/F-02 first; then run a small pilot, measure edges/time/memory, tune and evaluate against baseline and literature protocol. |

### Verified passes (for completeness)

| ID | Status | Verified item | Evidence |
|---|---|---|---|
| V-01 | **PASS** | Atomic-number indexing, table range validation, repeated-index gradient accumulation, unused-row zero gradient | `embedding.rs`; `batch.rs` lines 199-205; `schnet_model.rs` lines 493-505 |
| V-02 | **PASS** | Gaussian RBF centers, spacing width, `gamma = 1/(2σ²)`, distance differentiability, extreme-distance finiteness | `rbf.rs` lines 51-70, 142-148, 204-290, 388-410; matches SchNetPack `GaussianRBF` |
| V-03 | **PASS** | Cosine cutoff definition, boundary zero, zero gradient beyond cutoff, strict host cutoff, both-direction neighbor graph | `rbf.rs` lines 162-172, 292-367; `mi-featurization/src/schnet.rs` lines 113-150, 218-250 |
| V-04 | **PASS** | cfconv direction (source→destination), gather/multiply/scatter-add, duplicate destination accumulation, cutoff multiplication, edge-less zeros | `cfconv.rs` lines 241-273, 385-460; `indexing.rs` lines 80-113 |
| V-05 | **PASS** | Residual connection present; shifted-softplus readout with linear output and per-molecule sum pooling; target-width validation | `interaction.rs` line 135; `output.rs` lines 116-120; `mod.rs` lines 335-353 |
| V-06 | **PASS** | Translation/rotation/permutation invariance, molecule isolation, edge-direction sensitivity, edge-order invariance | `schnet_model.rs` lines 559-747; `schnet_batch.rs` lines 251-263 |
| V-07 | **PASS** | Shifted-softplus numerical implementation uses Burn's stable softplus (`beta=1`, threshold 20) | `mi-tensor/src/operations/activation.rs` lines 43-62; local Burn 0.22.1 `softplus_with_threshold` |
| V-08 | **PASS** | Targets in eV with Hartree conversion, stored-or-derived gap, values/mask convention, all-masked batch skip, masked MSE mechanics | `targets.rs`; `property.rs` lines 136-141; `qm9.rs` lines 57-63; `train.rs` lines 229-254 |

---

## Appendix — Review constraints and files inspected

- No source code, test, dependency, or benchmark result was modified.
- No full or pilot QM9 training was executed.
- Files read: `crates/mi-models/src/schnet/{mod.rs,rbf.rs,layers.rs,embedding.rs,cfconv.rs,interaction.rs,output.rs}`,
  `crates/mi-models/src/{batch.rs,model.rs,init.rs,traits.rs}`,
  `crates/mi-models/tests/{schnet_model.rs,schnet_batch.rs}`,
  `crates/mi-featurization/src/{schnet.rs,targets.rs,scaler.rs}`,
  `crates/mi-tensor/src/{tensor.rs,autograd.rs,backend.rs,index.rs}`,
  `crates/mi-tensor/src/operations/{indexing.rs,activation.rs,math.rs,arithmetic.rs,shape.rs,matrix.rs,reduction.rs}`,
  `crates/mi-training/src/{train.rs,optimizer.rs}`,
  `crates/mi-data/src/property.rs`, `crates/mi-io/src/{qm9.rs,import.rs}`,
  `crates/mi-benchmark/src/main.rs`, `benchmarks/qm9-baseline/result.md`,
  `docs/research/schnet-phase-2-implementation.md`.
- Reference sources: arXiv:1706.08566 (ar5iv HTML), SchNetPack master
  files listed in the References section.
