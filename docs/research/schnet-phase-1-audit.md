# Phase 1 Audit — Repository Readiness for SchNet

**Repository:** `Molecular Intelligence` (workspace commit `12fe02a`, branch state verified clean before this report)
**Audit scope:** Phase 1 of the SchNet implementation roadmap — repository, MLP pipeline, Burn backend, graph/data representations, SchNet requirements mapping, risks, proposed architecture, blockers.
**Audit rule compliance:** No source code, Cargo manifests, benchmarks, or existing tests were modified. The only repository change is this report under `docs/research/`.

**Verification basis:** All findings below were checked against source files in this repository. Burn findings were checked against the pinned dependency version **Burn 0.22.1** (declared in `Cargo.toml:27`, locked in `Cargo.lock:214-217`). The Burn 0.22.1 crate sources were read from the local Cargo cache (`burn-tensor-0.22.1`, `burn-flex-0.22.1`, `burn-autodiff-0.22.1`, `burn-core-0.22.1`, `burn-nn-0.22.1`). Where something could not be verified from source, it is marked **UNVERIFIED**.

---

## 1. Executive Summary

The repository has a clean, layered Rust workspace and a working, reproducible descriptor-based MLP baseline on QM9. The scientific/data foundation needed by SchNet is largely present:

- QM9 3D coordinates **are parsed and preserved** in `Molecule`/`Atom` (`Position` in Ångström).
- Atomic numbers are available per atom (`Atom::atomic_number() -> u8`, `NodeFeatures` column 0).
- Targets (`homo`, `lumo`, `gap` in eV) with an explicit values/mask convention, deterministic 80/10/10 split, metrics, optimizers, and LR schedules already exist.
- Burn 0.22.1 **Flex CPU backend** and **Burn autodiff** implement the low-level primitives SchNet needs, including `gather`, `select`, `select_assign`/`scatter` with `IndexingUpdateOp::Add`, `mask_where`, `mask_fill`, `exp`, `sum_dim`, broadcasting, and backward passes through all of them. This was verified in the Burn 0.22.1 source, not assumed from PyTorch equivalence.

However, **the repository is not ready for direct SchNet implementation**. Three P0 blockers must be resolved first:

1. **`mi-tensor` exposes only `f32` tensors and no integer/bool tensors, indexing, scatter/gather, masking, dimension-wise reductions, or general broadcasting.** `mi-models` depends only on `mi-tensor` and cannot reach the inner Burn tensor (`inner` is `pub(crate)`). SchNet cannot express atomic embedding lookup, neighbor aggregation, or masking through the current wrapper without host round-trips.
2. **There is no model abstraction.** `mi-training` is hard-coded to `&mut Mlp` (`Optimizer::step`, `train`, `predict`), and `RegressionSample` is fixed-width descriptor rows. SchNet cannot share the training loop, optimizers, or evaluation path without either duplicating them or generalizing the interfaces.
3. **There is no variable-size graph batching.** `GraphTensors` is single-molecule with host-side `Vec<[usize;2]>` edge indices; there is no packed/padded graph batch, no molecule-to-atom batch index, no per-molecule aggregation, and `TensorShape` rejects zero-sized dimensions (so empty edge tensors cannot be represented).

The proposed path is a minimal-diff Phase 2a (typed tensor ops + generic model/training interfaces + packed graph batch), followed by Phase 2b (SchNet modules and benchmark). The existing MLP baseline can remain behaviorally unchanged.

**Readiness decision:** **Not ready for Phase 2 SchNet implementation as-is.** Ready for a Phase 2 infrastructure step that resolves the P0 items; after those are implemented and tested, SchNet implementation can begin.

> **Phase 2 update (post-audit):** All three P0 blockers (P0-1, P0-2, P0-3)
> have since been resolved and verified, and the Phase 2 SchNet core has
> been implemented on top of them. See the P0 resolution status in Section
> 10 and `docs/research/schnet-phase-2-implementation.md`. The audit
> findings below are preserved as the Phase 1 record; benchmark results and
> labels are unchanged.

---

## 2. Verified Repository Architecture

### 2.1 Workspace members and dependency graph

Workspace manifest: `Cargo.toml:1-27`.

- `resolver = "3"`, `edition = "2024"`, `rust-version = "1.95"` (`Cargo.toml:2,20-24`).
- Single external dependency: `burn = { version = "=0.22.1", default-features = false, features = ["flex", "autodiff"] }` (`Cargo.toml:27`). Only `mi-tensor` depends on Burn (`crates/mi-tensor/Cargo.toml:9`).

Actual internal dependency edges (from each crate's `Cargo.toml`):

```text
mi-core            -> (no internal deps, no code yet)
mi-chemistry       -> (no internal deps)
mi-graph           -> mi-chemistry
mi-data            -> mi-chemistry, mi-graph
mi-io              -> mi-chemistry, mi-data
mi-tensor          -> burn 0.22.1
mi-featurization   -> mi-chemistry, mi-graph, mi-data, mi-tensor
mi-models          -> mi-tensor
                      [dev-dependencies: mi-chemistry, mi-training, mi-data,
                       mi-evaluation, mi-featurization]
mi-training        -> mi-models, mi-tensor
mi-evaluation      -> (no deps)
mi-inference       -> (no deps; empty stub)
mi-python          -> (no deps; empty stub)
mi-cli             -> (no deps; empty main)
mi-benchmark       -> mi-data, mi-evaluation, mi-featurization, mi-io,
                      mi-models, mi-tensor, mi-training
```

Important architectural fact: `mi-models` does **not** have a normal dependency on `mi-featurization` or `mi-graph`; it only sees `mi-tensor` at library level. This matters for SchNet because graph input types currently live in `mi-featurization` (`GraphTensors`) and `mi-graph`.

### 2.2 Crate-by-crate findings

| Crate | Key files / symbols | Role (verified) | SchNet reuse |
|---|---|---|---|
| `mi-core` | `crates/mi-core/src/lib.rs:1` | Documentation-only crate; no types or traits. | Nothing to reuse. |
| `mi-chemistry` | `element.rs` (`ChemicalElement::atomic_number` `:584`, `from_number` `:547` accepts 1..=118), `atom.rs` (`Atom` `:47-53`, `position()` `:158`, `with_position` `:117`), `position.rs` (`Position` f64 Å `:14-19`), `molecule.rs` (`Molecule::atoms` `:204`, `bonds` `:209`, `validate` `:238`), `validation.rs:26-68` | Molecular data model: elements, atoms with optional formal charge/isotope/Cartesian position, bonds, structural validation. Validation is structural only; it does not require positions. | **Reuse directly.** Coordinates and atomic numbers are already present. |
| `mi-graph` | `graph.rs` (`MolecularGraph` `:35-41`, `neighbors` `:132-139`, `directed_edges` `:188-196`), `node.rs` (`Node` `:19-23`), `features/node_features.rs` (`NodeFeatures::SCHEMA` `:7-17`, `:46`), `features/edge_features.rs` (`EdgeFeatures::SCHEMA` `:17-25`, `:48`), `adjacency.rs` (`Neighbor` `:11-14`, `Adjacency` `:43-45`) | Bond-topology graph: nodes are atoms (element + 6 features), edges are chemical bonds (7 features), adjacency is over chemical bonds only. `Node` does not carry coordinates. | **Partially reusable.** Atomic number/feature schema and directed-edge ordering are reusable; the graph is bond-based, not distance-cutoff-based, and has no coordinates or batching. |
| `mi-data` | `dataset.rs` (`MolecularDataset` `:101-104`), `entry.rs` (`MolecularEntry` `:17-20`, `graph()` recomputed on demand `:63-65`), `property.rs` (`Energy` eV `:29-32`, `HARTREE_TO_EV` `:37`, `ElectronicProperties` `:87-91`, effective gap `:136-141`), `split.rs` (`random_split` `:124-167`, `SplitFractions` `:26-41`) | Validated in-memory dataset, typed properties in eV, deterministic seeded random split. Entries own a `Molecule` (so positions are retained). | **Reuse directly.** Dataset, split, targets, and `MolecularEntry::molecule()` are all usable. |
| `mi-io` | `qm9.rs` (`Qm9Options` `:49-54`, `load_qm9_sdf` `:192-243`, `uncharacterized_indices` `:258-292`), `import.rs` (`build_entry` `:321-350`, `parse_energy` `:354-373`), `sdf/parser.rs` (`parse_record` `:115-200`, `parse_atom_line` `:256-275`, `parse_atom_fields` `:283-311`, `extract_tag` `:455-466`) | Streams QM9 SDF, excludes uncharacterized records, attaches `homo/lumo/gap` with Hartree→eV conversion, preserves molecule coordinates. | **Reuse directly.** QM9 loading is verified; no SchNet-specific change required for loading. |
| `mi-featurization` | `graph.rs` (`GraphTensors` `:41-47`, `featurize_graph` `:115-157`, `featurize_molecule` `:167-173`), `geometry.rs` (`distance_matrix` `:35-51`, `bond_distances` `:63-76`), `targets.rs` (`Targets` `:25-32`, `WIDTH=3` `:36`, `extract` `:43-53`, `to_tensors` `:79-98`), `descriptor.rs` (`DESCRIPTOR_WIDTH=29` `:46`, `descriptor_vector` `:54-160`), `scaler.rs` (`StandardScaler` `:18-21`, `ColumnScalers` `:70-72`) | Turns molecules into descriptors, single-molecule graph tensors, geometry tensors, targets; fits z-score scalers on host. | **Partially reusable.** `Targets`, scalers, and host-side distance computation pattern are reusable. `GraphTensors` is not batched and has no coordinates; descriptor path is MLP-specific. |
| `mi-tensor` | `tensor.rs` (`Tensor<D>` `:18-21`, `from_data` `:50-74`, `zeros` `:77-79`, `reshape` `:122-134`, `to_vec` `:104-109`), `backend.rs` (`Cpu::inference/training` `:13-23`), `shape.rs` (`TensorShape::new` rejects zero dims `:8-19`), `operations/*.rs`, `loss.rs`, `autograd.rs` | Burn Flex-backed `f32` tensor wrapper with compile-time rank, validated runtime shape, differentiable operations, and separated host evaluation utilities. | **Foundation only.** Wrapper is missing SchNet-critical typed/indexing/math operations; see Section 4. |
| `mi-models` | `model.rs` (`MlpConfig` `:24-32`, `Mlp` `:72-78`, `forward` `:164-177`, `update_with` `:195-209`, `parameter_values` `:217-225`), `sample.rs` (`RegressionSample` `:17-30`, `predict` `:41-47`) | MLP baseline, deterministic Glorot init, leaf-renewal update hook, snapshot/rebuild. No model trait. | **Reuse the leaf-renewal/snapshot pattern; add SchNet modules and a shared model interface.** |
| `mi-training` | `train.rs` (`Batch` `:31-43`, `build_batches` `:55-83`, `TrainConfig` `:100-110`, `train` `:118-172`), `optimizer.rs` (`Optimizer` trait `:22-40`, `Sgd` `:48-51`, `Adam` `:119-126`), `schedule.rs` (`LrSchedule` `:11-25`) | Batched masked-MSE loop, on-device SGD/Adam state, LR schedules. Hard-coded to `Mlp`. | **Reuse algorithm and optimizer math; generalize interfaces.** |
| `mi-evaluation` | `metrics.rs` (`mae` `:32`, `rmse` `:46`, `r2` `:66`) | Pure host metrics over paired `f32` observations in `f64`. | **Reuse directly.** |
| `mi-benchmark` | `main.rs` (`run` pipeline `:223-577`, load `:235`, split `:264`, descriptors `:283-292`, scalers `:302-308`, samples `:316-352`, training loop `:392-448`, checkpoint rebuild `:454`, test evaluation `:458-480`), `report.rs` | Executable `qm9-baseline` benchmark with provenance reports. | **Reuse pattern and reporting; add a separate SchNet binary/experiment.** |
| `mi-inference` | `crates/mi-inference/src/lib.rs:1` | Documentation-only stub. | Future checkpoint/inference work; not reusable now. |
| `mi-python` | `crates/mi-python/src/lib.rs:1` | Documentation-only stub. | Future. |
| `mi-cli` | `crates/mi-cli/src/main.rs:3` | Empty `main`. | Future. |

### 2.3 Current tensor and graph data structures

- `Tensor<D>` wraps `BurnTensor<D>` plus a validated `TensorShape` (`crates/mi-tensor/src/tensor.rs:18-21`). Only float tensors are represented; there is no `Int` or `Bool` wrapper.
- `TensorShape::new` rejects empty shapes and zero-sized dimensions (`crates/mi-tensor/src/shape.rs:10-14`). This is a direct design constraint for edge tensors: a molecule with zero edges cannot be represented as a `[0, W]` tensor. Existing code works around this with `Option<Tensor<2>>` (`GraphTensors::edge_features`, `crates/mi-featurization/src/graph.rs:41-47,143-148`).
- `Tensor::from_data` validates rank, element count, and rejects NaN/infinite values (`crates/mi-tensor/src/tensor.rs:50-74`, `validation.rs:5-11`). All tensors are `f32` (`dtype.rs:1-8`; wrapper always reports `Float32`, `tensor.rs:97-99`).
- `GraphTensors` stores `nodes: Tensor<2>` `[N, 6]`, `edge_index: Vec<[usize; 2]>` (host-side directed chemical edges), `edge_features: Option<Tensor<2>>` `[2E, 7]`, and schema versions (`crates/mi-featurization/src/graph.rs:41-47`). Coordinates are not part of `GraphTensors`.

---

## 3. Existing MLP Execution Flow

### 3.1 End-to-end path

```text
datasets/qm9.sdf + uncharacterized.txt
  -> mi_io::uncharacterized_indices / load_qm9_sdf
  -> Qm9Report { MolecularDataset, DatasetMetadata, skipped, counts }
  -> mi_data::random_split(seed) -> Split { train, validation, test }
  -> mi_featurization::descriptor_vector -> [29] host f64->f32
  -> StandardScaler/ColumnScalers fitted on training subset only
  -> mi_featurization::Targets -> [homo, lumo, gap] + mask
  -> mi_models::RegressionSample rows [1,29], values [1,3], mask [1,3]
  -> mi_training::build_batches -> cat -> Batch [B,29], [B,3], [B,3]
  -> mi_models::Mlp::forward -> [B,3]
  -> masked MSE in mi_training::train -> backward -> optimizer.step
  -> best validation-MAE parameters held in memory (parameter_values)
  -> Mlp::with_parameters on inference device -> predict
  -> mi_evaluation::mae / rmse / r2 -> BenchmarkReport JSON + Markdown
```

Evidence: `crates/mi-benchmark/src/main.rs:235-545`; `crates/mi-io/src/qm9.rs:192-243`; `crates/mi-data/src/split.rs:124-167`; `crates/mi-featurization/src/descriptor.rs:54-160`; `crates/mi-training/src/train.rs:118-172`; `crates/mi-models/src/model.rs:164-177`; `crates/mi-evaluation/src/metrics.rs:32-88`.

### 3.2 Answers to the ten required MLP questions

| # | Question | Verified finding | Evidence |
|---|---|---|---|
| 1 | How are molecular inputs represented? | As a `MolecularEntry` containing a `Molecule` (atoms, bonds, optional positions, properties). The MLP does **not** consume the graph; it consumes a fixed-size 29-slot descriptor vector. `GraphTensors` exists but is not consumed by any model. | `crates/mi-data/src/entry.rs:17-20`; `crates/mi-featurization/src/descriptor.rs:54-160`; `crates/mi-models/src/model.rs:164-177` |
| 2 | How are descriptors generated? | `descriptor_vector(molecule, device)` computes host `f64`: node-schema column sums (0–5), edge-schema column sums over chemical bonds (6–12), atom/bond counts (13–14), geometry flag + bond-distance mean/max (15–17), molecular weight/heavy/heteroatom/composition (18–26), radius of gyration + diameter (27–28); then converts to `f32` tensor `[29]`. | `crates/mi-featurization/src/descriptor.rs:46,54-160` |
| 3 | Are atomic numbers and 3D coordinates available? | **Yes.** `Atom::atomic_number() -> u8` and `Atom::position() -> Option<Position>` (Å, f64). SDF parsing always attaches a position per atom (`with_position`). Descriptors use atomic-number sums and geometry aggregates; `GraphTensors` includes atomic number as node column 0 but **not** coordinates. | `crates/mi-chemistry/src/atom.rs:128-160`; `crates/mi-chemistry/src/position.rs:14-55`; `crates/mi-io/src/sdf/parser.rs:178-184,256-275`; `crates/mi-featurization/src/graph.rs:115-133` |
| 4 | How are variable-sized molecules handled? | Per molecule on host: `Molecule`/`MolecularGraph`/`GraphTensors` have variable `N` and `E`; `edge_features` is `Option` because zero-sized tensor dimensions are forbidden. There is no graph batching or padding; only fixed-width descriptor rows are stacked into batches. | `crates/mi-graph/src/graph.rs:87-100`; `crates/mi-featurization/src/graph.rs:41-47,143-148`; `crates/mi-tensor/src/shape.rs:10-14`; `crates/mi-training/src/train.rs:55-83` |
| 5 | How are multi-target predictions implemented? | One MLP with `output_dim = 3` and a linear output layer produces a row `[1, 3]` (batched `[B, 3]`) for the fixed `[homo, lumo, gap]` layout. | `crates/mi-models/src/model.rs:24-32,164-177`; `crates/mi-featurization/src/targets.rs:25-36`; `crates/mi-benchmark/src/main.rs:363-367` |
| 6 | How are missing targets/masks handled? | `ElectronicProperties` stores `Option<Energy>`; `Targets` converts to `values` (0.0 for absent) and `mask` (1.0 present / 0.0 absent); the loss is masked MSE `Σ(p−y)²·m / Σm`; all-masked batches are skipped on the host using `mask_sum`. Target scalers are fitted on present training values only. | `crates/mi-data/src/property.rs:87-141`; `crates/mi-featurization/src/targets.rs:43-98`; `crates/mi-training/src/train.rs:134-157`; `crates/mi-benchmark/src/main.rs:293-308` |
| 7 | How does batching work? | `build_batches` chunks `RegressionSample`s and stacks rows with `cat` along dim 0, producing `Batch { input [B,29], values [B,3], mask [B,3], samples, mask_sum }`. Batches are built **once before the epoch loop** (`train.rs:125`), so order is fixed across epochs (no per-epoch shuffle). `Mlp::forward` operates on `[B, input_dim]` via rank-2 `matmul` and `add_bias` despite stale doc comments claiming batch size 1. | `crates/mi-training/src/train.rs:31-43,55-83,125-158`; `crates/mi-models/src/model.rs:164-177`; `crates/mi-tensor/src/operations/arithmetic.rs:62-79` |
| 8 | How are loss functions and metrics calculated? | Training loss is masked MSE composed from `mi-tensor` ops (`sub`, `mul`, `sum_all`, `div`), weighted by batch sample count for epoch reporting. Metrics are host `f64` `mae`/`rmse`/`r2` over paired `f32` observations; predictions are un-scaled to eV before reporting. `mi_tensor::loss::{mse,mae,huber_loss}` also exist but the training loop composes the masked loss directly. | `crates/mi-training/src/train.rs:143-158`; `crates/mi-evaluation/src/metrics.rs:32-88`; `crates/mi-tensor/src/loss.rs:24-59`; `crates/mi-benchmark/src/main.rs:456-507` |
| 9 | How are model configuration and hyperparameters managed? | CLI flags in `mi-benchmark` (`Args::parse`, defaults: epochs 30, lr 0.01, hidden `[64,32]`, seed 42, batch size 1, SGD momentum 0, constant schedule); `MlpConfig`; `TrainConfig`; `Optimizer` implementations; `LrSchedule`. No config files (`configs/` contains only `.gitkeep`). Split seed and init seed both come from `--seed` in the benchmark. | `crates/mi-benchmark/src/main.rs:73-203`; `crates/mi-models/src/model.rs:24-32`; `crates/mi-training/src/train.rs:100-110`; `crates/mi-training/src/schedule.rs:11-25` |
| 10 | How are checkpoints saved and restored? | **In memory only.** On improved validation MAE, the benchmark stores `model.parameter_values()` (`Vec<Vec<f32>>`) and later rebuilds with `Mlp::with_parameters` on `Cpu::inference()`. There is no file checkpoint, no model serialization, and `checkpoints/` is empty. `mi-inference` is a stub. | `crates/mi-benchmark/src/main.rs:387-391,422-429,453-455`; `crates/mi-models/src/model.rs:134-150,217-225`; `crates/mi-inference/src/lib.rs:1` |

### 3.3 Reuse vs architectural change for the MLP path

| Component | Classification for SchNet | Notes |
|---|---|---|
| `mi-io` QM9 loader / SDF parser | Reuse without modification | Coordinates already parsed; target conversion already eV. |
| `mi-data` dataset, entries, split, properties | Reuse without modification | `MolecularEntry::molecule()` retains positions; split is seeded and reproducible. |
| `mi-featurization::Targets` | Reuse without modification | Same `[homo, lumo, gap]` values/mask convention. |
| `mi-featurization::StandardScaler` | Reuse for targets (not for atom inputs) | SchNet consumes atomic numbers and distances directly; target standardization can follow the existing recipe. |
| `mi-evaluation` metrics | Reuse without modification | Same per-slot and pooled MAE/RMSE/R². |
| `mi-training` loss formula and schedules | Reuse the recipe; generalize code | Masked MSE and LR schedules are model-agnostic in principle, but `train`/`Optimizer` signatures are `Mlp`-specific. |
| `mi-models::Mlp` leaf-renewal pattern | Reuse pattern; generalize parameter update | `update_with` assumes `Vec<Tensor<2>>` weights/biases; SchNet parameters can be kept rank-2 (embedding matrix, linear weights, `[1,out]` biases) or the hook generalized. |
| `mi-tensor` | **Requires extension** | Missing typed index/bool tensors, indexing/scatter/mask ops, `exp`/`cos`/`clamp`, dimension reductions, general broadcasting, shape ops. |
| `mi-featurization` graph path | **Requires extension** | `GraphTensors` is not batched, has no coordinates, and its edges are chemical bonds; SchNet needs distance-cutoff neighbors and packed graph batches. |
| `mi-models` | **Requires new modules** | No model trait; SchNet architecture absent. |
| `mi-training` | **Requires generalization** | Hard-coded `&mut Mlp`, `&[RegressionSample]`, `Vec<Tensor<2>>` optimizer state assumptions. |
| `mi-benchmark` | Add separate SchNet experiment | Keep `qm9-baseline` untouched; add a new binary/flag for SchNet. |
| `mi-inference` | Future implementation | Needed for artifact-based inference; not required to start Phase 2. |

**Documentation drift found (minor, do not change behavior while fixing):**
- `crates/mi-models/src/model.rs:5-7,157` still says "batch size 1" / "no broadcasting", but `add_bias` and `train.rs` already support `[B, C]` batches.
- `docs/architecture/training.md` says optimizers compute updates on the host and lists "Batch size 1" as a limitation, while `optimizer.rs` keeps state on-device with no host round-trip and `train.rs` supports batches.
- `crates/mi-benchmark/src/report.rs:104-105` still labels the report `"descriptor_layout": "v1: 18 slots"` although the current descriptor is v2 with 29 slots.

---

## 4. Burn and Tensor Backend Audit

### 4.1 Pinned version and backend

- Dependency: `burn = "=0.22.1"`, `default-features = false`, `features = ["flex", "autodiff"]` (`Cargo.toml:27`).
- Lockfile confirms `burn 0.22.1`, `burn-tensor 0.22.1`, `burn-flex 0.22.1`, `burn-autodiff 0.22.1` (`Cargo.lock:214-217,328-331,430-432`).
- Device selection: `Cpu::inference() -> Device::flex()`, `Cpu::training() -> Device::flex().autodiff()` (`crates/mi-tensor/src/backend.rs:13-23`; Burn `burn-tensor-0.22.1/src/device.rs:363-365,504-510`).
- Burn Flex is a pure-Rust eager CPU backend. No CUDA/ROCm/WGPU/Metal features are enabled in the workspace manifest; GPU backend compatibility is therefore **not present** and is marked **UNVERIFIED** for the required SchNet ops.
- `mi-tensor` currently exposes only `f32` tensors (`crates/mi-tensor/src/tensor.rs:18-21,97-99`). `DType` lists `Float32/Float64/Int32/Int64` (`dtype.rs:1-8`) but only `Float32` is implemented; `docs/architecture/tensor-backend.md` explicitly states this.

### 4.2 What `mi-tensor` currently exposes

Public operations (verified by source):

- Arithmetic: `add`, `sub`, `mul`, `div` (equal-shape only), `add_scalar`, `mul_scalar`, `sqrt`, `add_bias` (`[B,C]+[1,C]` only) — `crates/mi-tensor/src/operations/arithmetic.rs:9-109`.
- Matrix/structural: `matmul` (rank-2 only), `transpose` (rank-2), `cat` (any rank, same non-cat dims), `dot` (host scalar) — `operations/matrix.rs:9-93`.
- Activations: `relu`, `sigmoid`, `tanh`, `gelu` — `operations/activation.rs:10-39`.
- Reductions: `sum_all`, `mean_all` (differentiable, full reduction to `Tensor<1>`); host scalar `sum`, `mean`, `min`, `max` — `operations/reduction.rs:11-62`.
- Losses: `mse`, `mae`, `huber_loss` — `loss.rs:24-59`.
- Autodiff: `require_grad`, `is_require_grad`, `is_tracked`, `detach`, `backward`, `grad` — `autograd.rs:17-72`.
- Tensor lifecycle: `from_data`, `zeros`, `reshape`, `shape`, `rank`, `numel`, `to_vec`, `item` — `tensor.rs:44-150`.

Not exposed: integer/bool tensors, `gather`, `select`, `select_assign`, `scatter`, `scatter_nd`, `gather_nd`, `mask_where`, `mask_fill`, `slice`, `slice_assign`, `unsqueeze`, `squeeze`, `permute`, `expand`, `sum_dim`, `mean_dim`, `exp`, `log`, `cos`, `clamp`, `abs`, `powf`, `softplus`, comparisons, and general broadcasting.

### 4.3 Verified Burn 0.22.1 capabilities

All APIs below were verified in the Burn 0.22.1 sources and their Flex/autodiff implementations:

| Burn API | Location (Burn 0.22.1 source) | Flex implementation | Autodiff support |
|---|---|---|---|
| `Tensor::select(dim, Tensor<1, Int>)` | `burn-tensor-0.22.1/src/tensor/api/base.rs:1687` | `burn-flex-0.22.1/src/ops/float.rs:399`, `gather_scatter.rs:650` | `burn-autodiff-0.22.1/src/ops/tensor.rs:1719` (backward uses `select_assign(..., Add)`) |
| `Tensor::select_assign(dim, indices, values, IndexingUpdateOp)` | `base.rs:1754` | `float.rs:413`, `gather_scatter.rs:948` (`Add` via `select_add` `:931`) | `tensor.rs:1782` (`Add` backward: identity for tensor, `select` for values) |
| `Tensor::gather(dim, Tensor<D, Int>)` | `base.rs:1902` | `float.rs:266`, `gather_scatter.rs:162` | `tensor.rs:1016` (backward scatters `Add`) |
| `Tensor::scatter(dim, indices, values, update)` | `base.rs:1970` | `float.rs:280`, `gather_scatter.rs:382/399` (`scatter_add`/`scatter_assign`) | `tensor.rs:1062` (backward for `Add` uses `gather`) |
| `Tensor::scatter_nd` / `gather_nd` | `base.rs:2020,2050` | `float.rs:366,389`, `gather_scatter.rs:1218,1350` | `tensor.rs:1373,1675` |
| `Tensor::mask_where` / `mask_fill` | `base.rs:1795,1820` | `float.rs:526,540`, `ops/mask.rs` | `tensor.rs:2356,2418` |
| `Tensor::slice` / `slice_assign` / `narrow` | `base.rs:1341,1426,2699` | `ops/slice.rs` | present in autodiff (`float_slice_assign` `tensor.rs:2279`) |
| `Tensor::unsqueeze` / `squeeze` / `permute` / `expand` | `base.rs:933,765,544,3139` | Flex ops | shape ops preserve graph |
| `Tensor::exp`, `log`, `log1p`, `cos`, `sin` | `api/float.rs:883,899,891,912,920` | Flex unary ops | differentiable |
| `activation::softplus` | `tensor/activation/base.rs:256` | Flex activation | differentiable |
| `Tensor::sum_dim` / `mean_dim` | `api/numeric.rs:418,364` | `burn-flex-0.22.1/src/ops/float.rs:816,820` | differentiable |
| `Tensor::clamp_min` / `clamp` / `abs` | `api/orderable.rs:1027,994`; `numeric.rs:631` | Flex | differentiable |
| Broadcasting in binary ops | `api/check.rs:1141-1166` (broadcast-compatible dims) | `burn-flex-0.22.1/src/ops/binary.rs:44` (`broadcast_binary`) | standard |
| `Tensor::from_data` for Int/Bool | `base.rs:2342`; `Tensor<D, Int>`/`Tensor<D, Bool>` type aliases in Burn | Flex int/bool storage | n/a |

**Duplicate-index semantics (verified in Burn source/docs):** For `select_assign`/`scatter` with `IndexingUpdateOp::Add`, duplicate indices accumulate; `Assign` is documented as undefined for duplicates in forward and backward (`burn-tensor-0.22.1/src/tensor/api/base.rs:1695-1712,1940-1952`). Flex `select_add`/`scatter_add` iterate sequentially and accumulate (`burn-flex-0.22.1/src/ops/gather_scatter.rs:931-945,1080-1168`). This makes `Add` the correct choice for both neighbor aggregation and molecule aggregation.

**Autodiff caveat:** Burn consumes the recorded graph on `backward` (no `retain_graph`); the repository's leaf-renewal cycle `detach().require_grad()` is the sanctioned pattern (`crates/mi-models/src/model.rs:9-16,195-209`; `crates/mi-tensor/src/autograd.rs:47-61`). Burn autodiff is first-order in this configuration (`docs/architecture/tensor-backend.md`).

### 4.4 Capability matrix for SchNet operations

Classification key:
- **Direct**: usable through existing `mi-tensor` API.
- **Alternative**: usable through an existing alternative path, or Burn supports it but `mi-tensor` needs a thin wrapper (no new numerical kernel).
- **Custom**: requires new `mi-tensor` wrapper/API code (backed by verified Burn ops) or new project-level implementation.
- **Not feasible**: not possible with current architecture/dependencies without changing them.

| Operation | Classification | Verified detail |
|---|---|---|
| Tensor addition and multiplication | **Direct** | `add`/`mul` exist for equal shapes (`arithmetic.rs:9-21`). Scalar ops exist (`add_scalar`, `mul_scalar`). |
| Broadcasting | **Alternative** | Burn binary ops broadcast (`check.rs:1141-1166`), but `mi-tensor::binary` rejects unequal shapes (`arithmetic.rs:98-103`). Only `add_bias` `[B,C]+[1,C]` is exposed (`:62-79`), sufficient for rank-2 linear bias but not rank-3/broadcast edge features. Requires new wrapper ops (`expand` + `add` or relaxed binary). |
| Matrix multiplication | **Direct** (rank-2 only) | `matmul` rank-2 (`matrix.rs:9-19`); sufficient for atom-wise linear layers `[N,F]×[F,H]` and filter MLP `[E,R]×[R,F]`. Batched rank-3 matmul is not exposed; can be avoided by flattening atoms/edges to rank-2. |
| Reduction operations | **Direct** for full reduction; **Custom** for dimension-wise | `sum_all`/`mean_all` exist (`reduction.rs:11-25`). `sum_dim`/`mean_dim` are not wrapped; Burn supports them (`numeric.rs:418,364`, Flex `float.rs:816,820`). Needed for distance/edge reduction if computed in-graph; precomputed distances avoid this. |
| Reshaping and dimension manipulation | **Direct** for reshape; **Custom** for others | `reshape` exists (`tensor.rs:122-134`). `unsqueeze`, `squeeze`, `permute`, `expand`, `slice` are not wrapped; Burn supports them. Needed for `[E] -> [E,1]` broadcasting and possibly padding. |
| Indexing and gathering | **Custom** (wrapper over Burn) | Not exposed by `mi-tensor`. Burn `select`/`gather`/`gather_nd` are implemented in Flex and autodiff (Section 4.3). Required for embedding lookup and edge feature gathering. |
| Scatter / scatter-add | **Custom** (wrapper over Burn) | Not exposed. Burn `select_assign(Add)`/`scatter(Add)`/`scatter_nd(Add)` are implemented in Flex and autodiff; required for cfconv aggregation and molecule aggregation. |
| Masked operations | **Custom** (wrapper over Burn) | Not exposed; requires Bool tensor wrapper + `mask_where`/`mask_fill`/comparisons. Burn implements them with autodiff. |
| Differentiable distance calculations | **Alternative** for fixed coordinates; **Custom** for in-graph coordinates | `sqrt`/`add`/`sub`/`mul` exist; `exp`/`sum_dim`/`gather` do not. Since atomic coordinates are fixed inputs (not learned) for property prediction, pairwise distances can be computed host-side in `f64` as discrete preprocessing; the model then consumes `r` as constant inputs and remains differentiable in its parameters. If forces/gradient w.r.t. coordinates are ever required, in-graph distance computation needs new wrapper ops and self-distance protection. |
| Autodiff through continuous-filter convolution | **Custom** at wrapper/API level; **feasible** on Burn | Burn autodiff supports gather/scatter/select_assign/mask_where (Section 4.3), so a thin wrapper exposes differentiable cfconv. No project-owned autograd engine is needed. |
| Batched variable-size molecular inputs | **Custom** (project batching/preprocessing) | Burn Flex is eager and supports varying tensor shapes per call; there is no static-shape requirement at the Burn level. The missing piece is the repository's host-side collate/packed batch representation and per-molecule aggregation; no `mi-tensor` batching abstraction exists. |

**Backend conclusion:** Burn 0.22.1 Flex + autodiff is technically sufficient for SchNet's numerical operations, including gradients through scatter-add and embedding lookup. The blocker is the `mi-tensor` public API and the model/training/batching architecture, not the Burn backend itself.

---

## 5. Graph Representation Audit

### 5.1 Required representation features

| Feature | Present? | Evidence / assessment |
|---|---|---|
| Atom features | **Yes** (topological) | `NodeFeatures` schema v1: `atomic_number` (categorical cardinality 119, 0 reserved for padding), `formal_charge`, `isotope_present`, `isotope_mass_number`, `degree`, `bond_count` (`crates/mi-graph/src/features/node_features.rs:7-17,46,97-110`). |
| Atomic numbers | **Yes** | `Atom::atomic_number() -> u8` (`crates/mi-chemistry/src/atom.rs:128-130`); `Node::atomic_number()` (`crates/mi-graph/src/node.rs:52-54`); `ChemicalElement` enforces 1..=118 (`element.rs:547-553`). `GraphTensors` stores atomic number as node column 0 (float) (`mi-featurization/src/graph.rs:115-133`). |
| Cartesian coordinates | **Yes, on `Molecule`/`Atom`; no in graph or graph tensors** | `Atom::position() -> Option<Position>` (`atom.rs:158`), `Position` f64 Å (`position.rs:14-19`). `Node` stores only element + `NodeFeatures` (`node.rs:19-23`); `GraphTensors` has no coordinates. Coordinates are reachable via `entry.molecule().atoms()[i].position()`. |
| Pairwise distances | **Yes, per molecule, host-side, full matrix** | `geometry::distance_matrix` returns `[N,N]` symmetric matrix with zero diagonal, requires every atom position, computes in f64 on host then `f32` tensor (`mi-featurization/src/geometry.rs:35-51,79-89`). Includes self-pairs (diagonal); not cutoff-filtered; not batched. `bond_distances` returns bond-only distances (`:63-76`). |
| Neighbor lists | **No (distance-based)** | Only chemical-bond adjacency exists: `Adjacency` lists `Neighbor { node, edge }` over chemical edges (`mi-graph/src/adjacency.rs:11-14,43-45`); `MolecularGraph::neighbors` returns bonded neighbors (`graph.rs:132-139`). No cutoff neighbor list. |
| Edge indices | **Yes for chemical bonds, host-side** | `GraphTensors::edge_index: Vec<[usize;2]>` directed chemical edges (2E rows, forward then reverse), not a tensor (`mi-featurization/src/graph.rs:41-47,75-78,136-142`; `mi-graph/src/graph.rs:188-196`). No distance-neighbor edge index tensor. |
| Molecular batch identifiers | **No** | No batch index/molecule-to-atom mapping anywhere in `mi-graph`, `mi-featurization`, or `mi-models`. |
| Variable atom counts | **Yes per molecule; no batching** | `MolecularGraph`/`GraphTensors` hold variable `N`/`E` per molecule; `TensorShape` rejects zero dims, so edge-less graphs use `Option` (`mi-featurization/src/graph.rs:143-148`). No batch collate. |
| Cutoff-based neighbor construction | **No** | No cutoff radius concept in `mi-graph` or `mi-featurization`; `distance_matrix` is uncut. |
| Batch isolation | **No** | No padding masks, block-diagonal adjacency, or packed segment indices. |

### 5.2 Are graph structures used by a model?

**No.** Verified by source search:

- `mi-models` depends only on `mi-tensor` (`crates/mi-models/Cargo.toml`), and no file in `mi-models` imports `mi_graph` or `mi_featurization`.
- `GraphTensors`, `featurize_molecule`, and `featurize_graph` are referenced only inside `mi-featurization` and its tests (`crates/mi-featurization/tests/end_to_end.rs`).
- The benchmark imports `descriptor_vector` and `Targets`, not graph featurization (`crates/mi-benchmark/src/main.rs:18-24`).
- `mi-data::MolecularEntry::graph()` is available but not used by models; it recomputes the graph on demand (`entry.rs:63-65`).

So graph structures are **prepared infrastructure only**, not currently consumed by any model.

### 5.3 Minimum changes for SchNet inputs

The minimum representation changes are:

1. **Keep `Molecule` coordinates as the source of truth**; no change to `mi-chemistry` or `mi-graph` schemas is required.
2. **Add a host-side cutoff neighbor builder** (new module in `mi-featurization`, e.g., `schnet.rs`/`neighbor.rs`) that, per molecule, emits directed edges `(src, dst)` for all ordered pairs `i != j` with `r_ij < r_c` (or all pairs if cutoff is applied as a zero mask; filtering on host is cheaper), plus distances `r_ij` in Å computed in `f64`, and a deterministic ordering (e.g., by molecule, then `src`, then `dst`).
3. **Add a packed graph batch type** (see Section 9) with:
   - atomic numbers per atom `[N_total]` (integer tensor or host-derived one-hot),
   - distances per directed edge `[E_total]`,
   - edge source/destination indices `[E_total]` (integer tensors),
   - atom-to-molecule batch index `[N_total]` (integer tensor),
   - per-molecule target values/mask `[B, 3]`,
   - explicit handling for `E_total == 0` (skip edge ops or a documented masked-dummy policy).
4. **Add `Int`/`Bool` tensor wrappers and indexing/scatter/mask operations to `mi-tensor`** (P0; Section 4).
5. **Do not reuse `GraphTensors` as the SchNet batch**; its `edge_index` is chemical bonds and host-side, and it lacks coordinates/batch ids. It can remain for future bond-aware models.

---

## 6. QM9 Data Pipeline Audit

| Check | Result | Evidence |
|---|---|---|
| 3D coordinates available in source file | **Yes (verified on actual `datasets/qm9.sdf`)** | First record `gdb9_1` has V2000 atom lines with x/y/z coordinates (e.g., C at `-0.0127 1.0858 0.0080`); file header says `3D`. The SDF parser reads fixed columns 0..10, 10..20, 20..30 for x/y/z and the element symbol from columns 31..34, with whitespace fallback (`crates/mi-io/src/sdf/parser.rs:283-311`). |
| Coordinates preserved during preprocessing | **Yes** | `parse_atom_line` always constructs a `Position` (rejecting non-finite coordinates) and `parse_record` adds every atom via `Atom::new(*element).with_position(*position)` (`parser.rs:178-184,256-275`). `build_entry` clones `record.molecule()` into `MolecularEntry` (`import.rs:321-327`). The QM9 loader never strips positions. `Molecule::validate` checks structural invariants only (`mi-chemistry/src/validation.rs:26-68`), but the SDF parser makes position absence impossible for parsed atoms; the recorded full QM9 benchmark reports `skipped: 0` (`benchmarks/qm9-baseline/result.md`), so every accepted record parsed with positions. |
| Atomic number representation | **Yes** | SDF element symbol → `ChemicalElement::from_symbol` → `atomic_number: u8` in 1..=118 (`mi-chemistry/src/element.rs:565-585`); `Atom::atomic_number()`; `NodeFeatures` column 0 stores it as a categorical index; `GraphTensors` node matrix stores it as `f32` column 0 (`mi-featurization/src/graph.rs:115-133`). No embedding exists yet. |
| Molecule-to-atom indexing | **Yes, identity mapping** | Node `i` ↔ atom `i`; edge `j` ↔ bond `j`; conversion preserves order and `MolecularGraph::validate` re-checks it (`mi-graph/src/graph.rs:226-281`). `GraphTensors` row order matches node/edge order (`mi-featurization/src/graph.rs:37-39,115-148`). No batch-level molecule index. |
| Target property names and units | **`homo`, `lumo`, `gap`; stored in eV** | QM9 data fields `homo`, `lumo`, `gap` are read from SDF (`import.rs:33-37,329-338`). Raw QM9 values are Hartree; `Qm9Options::new()` defaults to `EnergyUnit::Hartree` and `parse_energy` converts via `Energy::from_hartree` using CODATA 2018 `HARTREE_TO_EV = 27.211386245988` (`qm9.rs:60-66,168-178`; `import.rs:354-373`; `property.rs:37`). Storage is always eV. Gap is stored if present, else derived `LUMO − HOMO` (`property.rs:136-141`). |
| Missing or invalid target handling | **Explicit mask + typed errors** | Absent SDF data field → `Option::None`; unparseable or non-finite value → `IoError::InvalidPropertyValue`; in non-strict mode the record is skipped and reported; in strict mode the load aborts (`import.rs:329-373,255-281`). `Targets` maps `None` to value `0.0`/mask `0.0` (`targets.rs:79-98`). Training skips all-masked batches via host `mask_sum` and divides by `Σm` (`train.rs:134-157`). Note: if a target slot has zero present values in the training subset, `StandardScaler::fit(&[])` returns an error (`benchmark/main.rs:304-308`; `scaler.rs:29-34`); QM9 normally has all three fields, so this is an edge-case limitation. |
| Train/validation/test split | **Implemented, random 80/10/10** | `random_split(dataset, SplitFractions::DEFAULT, seed)` (`split.rs:124-167`); `DEFAULT = {0.8,0.1,0.1}` (`:37-41`). Fisher–Yates over entry indices; test subset absorbs rounding; subsets disjoint and cover dataset exactly (`:135-166`, tests). Benchmark uses seed 42 (`main.rs:264`). No scaffold split (documented as future work in `docs/architecture/qm9-pipeline.md`). |
| Random seed and reproducibility | **Deterministic** | Split uses in-crate SplitMix64 with pinned sequence (`split.rs:169-192`); model init uses in-crate SplitMix64 Glorot-uniform (`mi-models/src/model.rs:107-123,290-312`); benchmark passes the same `--seed` to split and init (`main.rs:264,383`). No ambient RNG. |
| Can loader produce variable-atom molecular batches? | **No** | Loader produces a `MolecularDataset` of variable-size `Molecule` entries; iteration is per entry. There is no collate/batch function for graphs; `build_batches` only stacks fixed-width `[1,29]` descriptor rows (`train.rs:55-83`). `GraphTensors` is per molecule and host-edge-indexed (`mi-featurization/src/graph.rs:41-47`). |
| Record counts / pipeline sanity (recorded run) | **Verified from existing benchmark result** | `benchmarks/qm9-baseline/result.md`: 133,885 SDF records, 3,054 excluded uncharacterized, 0 skipped, 0 title mismatches, 130,831 loaded entries; split 104,664 / 13,083 / 13,084 (80/10/10, seed 42). This is an existing recorded result, not re-run in this audit. |

**Coordinate caveat:** the loader does not add a dataset-level "all atoms have positions" validation flag; the guarantee comes from the SDF parser requiring positions on every atom line. Any future non-SDF ingestion path (e.g., a molecule built programmatically without positions) would need an explicit check before SchNet featurization; `geometry::distance_matrix` already errors with `MissingPosition` for such molecules (`geometry.rs:79-89`).

---

## 7. SchNet Requirements Mapping

Reference: Schütt et al., "SchNet: A continuous-filter convolutional neural network for modeling quantum interactions", NeurIPS 2017, arXiv:1706.08566. The mapping below is architectural; exact SchNet hyperparameters and filter parameterization are left to Phase 2 design (see Section 12).

Shape symbols: `B` = molecules in batch, `N` = atoms in batch (`N_total`), `E` = directed edges in batch (`E_total`), `F` = embedding/feature width, `R` = number of radial basis functions, `T` = number of target properties (3 here: HOMO/LUMO/gap).

| # | SchNet component | Existing reusable code | Required new modules / abstractions | Required tensor operations | Expected input → output shapes | Potential difficulties |
|---|---|---|---|---|---|---|
| 1 | Atomic embedding | `Atom::atomic_number()` / `NodeFeatures` column 0; `MolecularEntry::molecule()`; `ChemicalElement` range 1..=118 (`element.rs:547-585`) | `mi-models` embedding module; host collate for `z` indices; embedding parameter table `[119 or 120, F]` (index 0 reserved for padding per schema comment) | Int tensor creation; `select(0, z)` (or one-hot `matmul` as fallback); embedding backward accumulation for repeated Z (Burn `select` backward uses `select_assign(Add)`) | `z: [N]` Int → `x: [N, F]` | No Int tensor in `mi-tensor`; embedding table must be a trainable leaf; padding index policy (0) must be explicit. |
| 2 | Pairwise distance computation | `Atom::position()`; `geometry::distance_matrix`/`bond_distances` host f64 pattern (`geometry.rs:35-76`); `Position` Å | Host cutoff neighbor builder (new `mi-featurization` module) emitting directed `(src,dst)` pairs and distances; optional in-graph distance path later | Host: f64 sqrt on host (discrete, non-differentiable). In-graph (optional): `select`, `sub`, `mul`, `sum_dim`, `sqrt` with self-distance epsilon | Per batch: `positions [N,3]` → `src [E]`, `dst [E]`, `r [E]`; pairwise matrix per molecule `[N,N]` if used | Must exclude self-pairs (`i == j`) to avoid `sqrt(0)` gradient singularity; cutoff filtering is discrete and must not enter the autodiff graph as a host round-trip; `distance_matrix` includes diagonal zeros and is uncut. |
| 3 | Gaussian radial basis functions | No direct code; `sqrt`/`mul`/`add_scalar` exist in `mi-tensor`; Burn has `exp` (`api/float.rs:883`) | RBF module with fixed centers `μ_k` and width `γ` (constants or config); expose `exp`/`sub`/`mul_scalar` in `mi-tensor` | `r` broadcasting/subtract centers, square, multiply `-γ`, `exp`; optional cutoff multiply | `r: [E]` (or `[E,1]`) → `e: [E, R]` | `exp` not wrapped; broadcasting not general in `mi-tensor`; center/width choice and numerical underflow (exp of large negative) are design/numerical details; RBF has no trainable parameters in standard SchNet (fixed). |
| 4 | Continuous-filter convolution (cfconv) | None for graphs; `matmul`/`add_bias`/`relu` reusable for filter MLP (`arithmetic.rs:62-79`, `matrix.rs:9-19`) | Filter-generating MLP; cfconv module; neighbor feature gather; aggregation op wrapper | Filter MLP: `matmul`, `add_bias`, activation; gather neighbor features via `select(0, src)`; elementwise `mul`; aggregate to destination via `select_assign(0, dst, messages, Add)` or `scatter(Add)` | Neighbor features `x[src]: [E,F]`, RBF `[E,R]` → filter `[E,F]`; messages `[E,F]` → aggregated `[N,F]` | Wrapper lacks `select`/`select_assign`/`scatter`/`Add`; duplicate dst indices require `Add` (verified supported); edge-less molecules (`E=0`) violate `TensorShape` nonzero rule; filter MLP parameter shapes must be rank-2 for current `matmul`/`add_bias`. |
| 5 | Interaction blocks | MLP linear/activation pattern; leaf-renewal update pattern | Interaction block module (atom-wise linear layers, cfconv, residual, activation; typically 3 blocks) | `matmul`, `add_bias`, activation (ReLU existing; SchNet typically uses shifted softplus, not wrapped), `add` residual, `select_assign(Add)` inside cfconv | `x: [N,F]`, `r/src/dst: [E]` → `x': [N,F]` | No `softplus`/shifted-softplus wrapper (Burn `softplus` exists); activation choice affects numerical stability; parameter count grows with blocks; gradient flow through multiple cfconv blocks must be validated by gradient checks. |
| 6 | Residual connections | `add` (`arithmetic.rs:9-11`) | Inside interaction block | `add` same-shape `[N,F]` | `x + block(x): [N,F]` | None beyond shape consistency; all atoms share F width. |
| 7 | Smooth cutoff function | No direct code; `cos`/`clamp` exist in Burn (`api/float.rs:912`, `orderable.rs:1027`) but not in `mi-tensor` | Cutoff module/helper; expose `cos` and `clamp_min` (or compute cutoff host-side from fixed distances) | `r/r_c`, `cos`, `clamp`/mask; multiply RBF or filters by cutoff | `r: [E]` → `f_c: [E]` (or `[E,1]`) | `cos`/`clamp` not wrapped; cutoff must be exactly zero beyond `r_c` to avoid spurious long-range interactions; cosine cutoff is smooth at `r_c` (value and derivative approach 0) but the neighbor-list cutoff is a discrete host decision; need consistent `r < r_c` vs `r <= r_c` policy. |
| 8 | Atom-wise output network | `Mlp` layer pattern (`matmul` + `add_bias` + activation) | Output head module (atom-wise linear(s) to `T` outputs, e.g., `[N,F] -> [N,T]`) | `matmul`, `add_bias`, optional activation | `x: [N,F]` → `y_atom: [N,T]` | Output width `T=3` matches `Targets::WIDTH`; bias shape `[1,T]` works with `add_bias`; no extra ops beyond existing. |
| 9 | Molecular aggregation | `Targets` values/mask and `mi-evaluation` metrics; `sum_all` only for batch=1 | Per-molecule segment-sum helper in model/batch module | `select_assign(0, batch_idx, y_atom, Add)` into zeros `[B,T]` (or `scatter(Add)`); `zeros` creation | `y_atom: [N,T]`, `batch_idx: [N]` Int → `y_mol: [B,T]` | Requires Int tensor + `select_assign(Add)`; padded batches would need atom masks; packed batches avoid atom padding but require `batch_idx`; `sum_all` alone only works for one molecule per forward pass. |
| 10 | Multi-target molecular property prediction | `Targets` (`[homo,lumo,gap]`, eV, values+mask), `RegressionSample`/masked MSE recipe, target `StandardScaler`, `mi-evaluation` metrics, benchmark reporting | Shared training interface and SchNet batch type; SchNet forward returning `[B,T]` | Reuse masked MSE formula `Σ(p−y)²m/Σm`; `div`, `mul`, `sub`, `sum_all` already exist; `backward` + optimizer leaf renewal | `y_mol: [B,3]`, `values/mask: [B,3]` → scalar loss; predictions `[B,3]` | Training loop/optimizer are `Mlp`-specific; target standardization must be reused for comparability with baseline; no checkpoint file yet; benchmark needs a separate binary to avoid altering baseline. |

**Architectural implication:** a SchNet forward pass can be expressed with rank-2/rank-1 tensors and verified Burn operations. The only new *numerical* capability needed from Burn is already present in 0.22.1 Flex; the work is exposing it safely through `mi-tensor` and generalizing the model/training/batching layers.

---

## 8. Autodiff and Performance Risks

| Risk | Assessment and evidence | Mitigation / rule |
|---|---|---|
| Differentiability of distance calculations | If distances are computed host-side from fixed coordinates, they are constants and no gradient flows through `sqrt`; this is acceptable for property prediction because coordinates are inputs, not learned parameters. If distances are computed in-graph, `sqrt` at `r=0` has infinite derivative (self-pairs/padded edges), and `mi-tensor` lacks `exp`/`sum_dim`/`gather` for the full graph. | Exclude self-pairs (`i != j`) in neighbor construction; prefer host-side f64 distances for Phase 2; if in-graph distances are added later, use `sqrt(r² + ε)` or mask self-pairs and add gradient tests. Distinguish discrete preprocessing (neighbor lists, padding, coordinates) from differentiable model operations (embedding, filter MLP, cfconv, interaction, output). |
| Scatter/gather implementation | Burn 0.22.1 Flex implements `gather`, `select`, `select_assign(Add)`, `scatter(Add)`, `scatter_nd(Add)`; autodiff implements backward for each (Section 4.3). Duplicate indices with `Add` accumulate in Flex's sequential loop; `Assign` is undefined for duplicates. | Use only `Add` for aggregation/embedding backward; never `Assign` with duplicate indices; wrap these ops in `mi-tensor` and add gradient tests against hand-computed values. |
| Neighbor-list construction | Host-side construction is discrete and not differentiable; that is correct because neighbor membership is not a continuous function of parameters. Current `distance_matrix` includes self-pairs and all pairs and is per molecule. | Build deterministic cutoff neighbor lists host-side in `f64`; exclude self; define `r < r_c` policy; cache per-molecule neighbor lists across epochs (they do not change during training). Never call `to_vec` on differentiable tensors inside forward to build neighbor lists. |
| Padding vs packed molecular batches | Current `TensorShape` rejects zero dims; no padding masks exist. Packed batches avoid atom padding but need a `batch_idx` segment sum; padded batches need atom masks and produce wasted compute on padding. QM9 molecules are small (≤29 atoms per `geometry.rs:28`), so both are memory-feasible, but packed is simpler for variable atom counts. | Choose packed representation for Phase 2: concatenate atoms and directed edges, carry `batch_idx`; aggregate via `select_assign(Add)`. Handle `E_total == 0` explicitly (skip edge path or documented dummy edge with zero cutoff/mask). If padded batches are later needed for vectorization, add explicit masks and ensure padded atoms never contribute (mask embeddings/messages and aggregation). |
| Memory consumption | Per batch, filters/messages are `[E_total, F]`; intermediate autodiff graph retains activations. With `F` in the tens-to-128 range and `R` ~20–50, memory scales with `E_total × F` and number of interaction blocks. Exact QM9 edge counts and memory are **UNVERIFIED** (not measured in this audit). | Start with modest batch sizes and cutoff (e.g., 5 Å), measure `E_total`/memory on a pilot subset, then tune. Avoid materializing `[N,N,F]` tensors; use edge lists `[E,F]`. Keep distances/RBF precomputed where possible. |
| CPU performance | Burn Flex is eager pure-Rust CPU; existing docs record NumPy raw-array training ~3.9× faster per pure-training epoch (`docs/architecture/training.md`), and MLP Adam runs take tens of seconds per epoch on QM9. SchNet adds scatter/gather loops and more per-atom work; Flex `scatter_update`/`select_update` are scalar loops in Rust (`burn-flex-0.22.1/src/ops/gather_scatter.rs`), and no GPU is enabled. | Treat CPU performance as a major risk: benchmark a small subset first, cache featurized batches, use packed batches, keep `F`/layers modest initially, and measure per-epoch time before full 130k-molecule runs. Do not assume GPU acceleration. |
| GPU backend compatibility | Root manifest enables only `flex` and `autodiff` (`Cargo.toml:27`); no CUDA/ROCm/WGPU/Metal feature is enabled. Whether Burn's CubeCL GPU backends implement scatter/select/mask autodiff identically is **UNVERIFIED** here. | Out of scope for Phase 2; classify as future work requiring Cargo feature/backend changes and independent API verification. Do not claim GPU support from Burn's general feature list. |
| Numerical stability | `mi-tensor` is f32-only; ingress rejects NaN/inf (`validation.rs:5-11`), but intermediate ops can produce non-finite values (`arithmetic.rs:25-27`). `sqrt(0)` gradient risk; shifted softplus can overflow if implemented naively as `log(1+exp(x))` in f32; loss denominator `Σm` is guarded by host `mask_sum` skip (`train.rs:138-141`). | Exclude self-pairs; use stable softplus (Burn `activation::softplus` or `max(x,0)+log1p(exp(-|x|))`); clamp/check gradients; consider gradient clipping later; keep target standardization; validate finite loss each step in debug/tests. |
| Cutoff smoothness | Cosine cutoff is smooth in value and derivative at `r_c` (derivative → 0), but the discrete neighbor-list membership changes abruptly at `r_c` if neighbors are filtered; for property prediction this is acceptable (fixed input graph), but forces/gradients w.r.t. coordinates would be discontinuous. | Keep cutoff membership fixed during a forward/backward pass (precomputed per molecule); compute smooth cutoff from `r` for all retained edges; document that forces are not supported with discrete neighbor lists. |
| Gradient propagation through interaction blocks | Burn autodiff is first-order and consumes the graph on `backward`; repository uses leaf renewal per step (`model.rs:9-16,195-209`). Multiple cfconv blocks with scatter-add must propagate gradients to atom features, filter MLP, and embedding table. | Add gradient checks for a single cfconv and a multi-block SchNet on tiny fixtures; renew all parameters as leaves each step; do not retain graph; ensure all parameters are included in the update hook and stable indexing. |
| Host round-trips | Repository rule: differentiable operations never round-trip through host (`tensor.rs:6-7`; `docs/architecture/tensor-backend.md`). Existing `Tensor::to_vec`/`item` are evaluation-only. Host-side preprocessing (coordinates → distances/neighbors/batch tensors) is discrete input preparation and is acceptable; reading differentiable intermediates to `Vec` and back would sever gradients or add overhead. | Keep all model forward/loss/backward operations on tensors; build only input/batch tensors host-side before forward; never call `to_vec`/`item` inside forward; use `item` only for epoch reporting after backward, as the existing loop does. |
| Optimizer state/parameter ranks | `Optimizer::step` is generic over `Mlp` only; `Sgd`/`Adam` state vectors hold `Tensor<2>` (`optimizer.rs:48-51,119-126`). SchNet has an embedding table `[V,F]`, weight matrices `[in,out]`, and biases `[1,out]` — all rank-2 if biases are stored as rows, so the existing state representation can work after generalization. | Keep all SchNet trainable parameters rank-2 (embedding matrix, linear weights, `[1,out]` biases, RBF/filter weights) or generalize parameter abstraction to arbitrary ranks; preserve stable parameter ordering for optimizer state. |
| Graph rebuild cost | `MolecularEntry::graph()` recomputes the graph each call; descriptor/neighbor featurization is per molecule on host. For SchNet, neighbor construction per epoch would be wasteful. | Precompute and cache per-molecule neighbor lists/edge arrays once per dataset split; build packed batches from cached arrays. No cache exists today (`entry.rs:55-58`). |

---

## 9. Proposed Architecture (Minimal Diff)

### 9.1 Design principles

- Preserve the MLP baseline and all existing benchmark behavior.
- Keep `mi-chemistry`, `mi-graph`, `mi-data`, `mi-io`, `mi-evaluation` unchanged unless a small additive API is needed.
- Put the SchNet-specific numerical primitives in `mi-tensor` as thin, tested wrappers over verified Burn 0.22.1 APIs.
- Introduce the smallest shared model/training abstraction that lets `Mlp` and `SchNet` use the same optimizer, schedule, masked-MSE loop, and evaluation.
- Keep model-specific inputs explicit: MLP consumes descriptor rows; SchNet consumes packed molecular graph batches.
- Keep shared dataset, targets, splits, and metrics unchanged.

### 9.2 Proposed directory tree

```text
crates/
  mi-tensor/
    src/
      tensor.rs                 # existing float Tensor<D> (unchanged semantics)
      index.rs                  # NEW: IntTensor<D>, BoolTensor<D> (thin Burn wrappers)
      operations/
        mod.rs                  # add new modules
        arithmetic.rs           # existing; optionally relax binary broadcast or add helpers
        matrix.rs               # existing
        reduction.rs            # add sum_dim / mean_dim wrappers
        activation.rs           # add softplus (or shifted softplus helper)
        indexing.rs             # NEW: gather, select, select_assign(Add), scatter(Add),
                                #      mask_where, mask_fill, gather_nd/scatter_nd
        shape.rs                # NEW: unsqueeze, squeeze, permute, expand, slice
        math.rs                 # NEW: exp, log1p, cos, clamp_min, abs, powf_scalar
      autograd.rs               # existing
      loss.rs                   # existing
  mi-featurization/
    src/
      descriptor.rs             # existing MLP descriptor (unchanged)
      graph.rs                  # existing GraphTensors (unchanged; not used by SchNet)
      geometry.rs               # existing distance helpers (unchanged)
      targets.rs                # existing Targets (unchanged)
      scaler.rs                 # existing scalers (unchanged)
      schnet.rs                 # NEW: cutoff neighbor list + packed SchNet batch builder
                                #      (host-side discrete preprocessing)
  mi-models/
    src/
      error.rs                  # existing
      model.rs                  # existing Mlp (kept; implements shared trait)
      sample.rs                 # existing RegressionSample/predict (kept)
      traits.rs                 # NEW: Trainable/RegressionModel trait + parameter contract
      batch.rs                  # NEW: packed graph batch type for SchNet (and future GNNs)
      schnet/
        mod.rs                  # NEW: SchNetConfig, SchNet, forward, parameter wiring
        embedding.rs            # NEW: atomic embedding
        rbf.rs                  # NEW: Gaussian RBF + smooth cutoff
        cfconv.rs               # NEW: continuous-filter convolution
        interaction.rs          # NEW: interaction block + residual
        output.rs               # NEW: atom-wise output head + molecule aggregation
  mi-training/
    src/
      train.rs                  # generalize loop over Trainable + batch type; keep
                                # existing MLP entry point as a wrapper
      optimizer.rs              # generalize Optimizer::step over Trainable; keep Sgd/Adam
      schedule.rs               # existing (unchanged)
  mi-benchmark/
    src/
      main.rs                   # existing qm9-baseline (unchanged behavior)
      bin/qm9-schnet.rs         # NEW binary (or second [[bin]]) for SchNet experiment
  mi-inference/                 # future: checkpoint loading/prediction
```

This is intentionally small: no new crate is required. If `mi-models` needs `SchNetBatch` defined in `mi-featurization`, add `mi-featurization` to `mi-models` normal dependencies (acyclic: `mi-featurization` does not depend on `mi-models`); alternatively define the batch struct in `mi-models::batch` and have `mi-featurization::schnet` produce host arrays that `mi-models` converts. The latter keeps the existing dependency direction (`mi-models -> mi-tensor` only) and avoids coupling model input types to featurization. Recommended: define a host-side `SchNetGraphBatch` in `mi-models::batch` or a shared neutral module; keep `mi-featurization` responsible for computing host arrays/neighbor lists. The exact ownership is an open design decision (Section 12).

### 9.3 Minimal shared model/training abstraction

Current obstacles:

- `Optimizer::step(&mut self, model: &mut Mlp, gradients: &Gradients, lr, device)` (`optimizer.rs:29-35`).
- `train(model: &mut Mlp, samples: &[RegressionSample], ...)` (`train.rs:118-124`).
- `predict(model: &Mlp, input: &Tensor<1>)` (`sample.rs:41-47`).
- `Mlp::update_with` is inherent and assumes `Vec<Tensor<2>>` parameters (`model.rs:195-209`).

Minimal proposal:

1. Define a `Trainable` trait in `mi-models::traits` with:
   - `type Batch;`
   - `fn forward(&self, batch: &Self::Batch) -> ModelResult<Tensor<2>>;` (output `[B, T]` for both MLP and SchNet)
   - `fn update_with(&mut self, gradients: &Gradients, updater: impl FnMut(usize, &Tensor<2>, &Tensor<2>) -> TensorResult<Tensor<2>>) -> ModelResult<()>;`
   - `fn parameter_values(&self) -> ModelResult<Vec<Vec<f32>>>;`
   - `fn parameter_layout(&self) -> ...` (optional metadata for checkpoint naming)
2. Implement `Trainable` for `Mlp` by moving its existing methods behind the trait (behavior identical; existing inherent methods can remain as wrappers to avoid breaking tests/benchmark).
3. Generalize `Optimizer::step` to `fn step<M: Trainable>(&mut self, model: &mut M, ...)`; `Sgd`/`Adam` state vectors remain `Vec<Tensor<2>>` as long as all trainable parameters are rank-2 (embedding `[V,F]`, weights `[in,out]`, biases `[1,out]`).
4. Add `train_batches<M: Trainable>(model: &mut M, batches: &[M::Batch], optimizer, config, device, loss_fn)` or make the existing `train` generic with a batch builder; keep the existing `train(model: &mut Mlp, samples: &[RegressionSample], ...)` as a thin wrapper so the baseline benchmark and tests remain unchanged.
5. `predict` remains MLP-specific or becomes a generic method; SchNet inference can call `forward` on a batch and read back predictions for evaluation.
6. Keep the masked-MSE formula and target standardization unchanged; SchNet returns per-molecule predictions `[B,3]` so the same loss/metrics apply.

### 9.4 Packed SchNet batch (proposed shape contract)

```text
SchNetBatch {
  // host-built constants (discrete preprocessing)
  z:            IntTensor<1>     // [N_total], atomic numbers 1..=118
  edge_src:     IntTensor<1>     // [E_total], source atom index in [0, N_total)
  edge_dst:     IntTensor<1>     // [E_total], destination atom index
  distances:    Tensor<1>        // [E_total], Å, f32, precomputed host f64 -> f32
  batch_index:  IntTensor<1>     // [N_total], molecule index in [0, B)
  // shared training targets
  values:       Tensor<2>        // [B, 3]
  mask:         Tensor<2>        // [B, 3]
  mask_sum:     f32              // host-side Σm for skip decision
  num_molecules: usize           // B
  // optional: positions [N_total, 3] if in-graph distances are added later
}
```

Model forward shape flow:

```text
z [N] --select(0, embedding[V,F])--> x [N,F]
r [E] --RBF + cutoff--> e [E,R]
e [E,R] --filter MLP--> w [E,F]
x[edge_src] [E,F] * w [E,F] --select_assign(0, edge_dst, Add)--> m [N,F]
x + interaction(m) ... repeated blocks --> x [N,F]
x --output linear [F,3]--> y_atom [N,3]
y_atom --select_assign(0, batch_index, Add)--> y_mol [B,3]
```

All of these are rank-1/rank-2 operations verified as supported by Burn 0.22.1 Flex; the `mi-tensor` wrappers are the only missing piece.

### 9.5 Future extension to PaiNN and DimeNet++

- Keep `Trainable` + generic batch type; model-specific batch structs can add fields without changing the training loop.
- PaiNN needs vector features (equivariant) and per-edge direction unit vectors; DimeNet++ needs angular/triplet terms and spherical basis functions. The proposed host neighbor builder can be extended to emit edge vectors (`[E,3]`) and triplet indices; `mi-tensor` will eventually need `einsum`/more shape ops (Burn supports `einsum` via `burn::tensor::einsum`; wrapper not exposed — **UNVERIFIED** at wrapper level, not required for SchNet).
- Do not pre-build angular/triplet machinery in Phase 2; keep the packed edge-list contract general enough to extend later.

---

## 10. Prioritized Blockers and Readiness

### P0 — Must be resolved before SchNet implementation

| ID | Blocker | Impact | Smallest reasonable solution |
|---|---|---|---|
| P0-1 | `mi-tensor` has no Int/Bool tensors and no indexing/scatter/mask/dimension-reduction/broadcast/`exp`/`cos`/`clamp` wrappers. | SchNet cannot implement atomic embedding lookup, neighbor gathering, cfconv scatter-add, cutoff/RBF math, masking, or per-molecule aggregation through the current API; `mi-models` cannot access Burn's inner tensor (`inner` is `pub(crate)`). | Add `IntTensor<D>`/`BoolTensor<D>` thin wrappers and operations wrapping verified Burn 0.22.1 APIs: `select`, `gather`, `select_assign`/`scatter` (`IndexingUpdateOp::Add`), `mask_where`/`mask_fill`, `sum_dim`/`mean_dim`, `exp`, `cos`, `clamp_min`, `unsqueeze`/`expand`, and relaxed broadcasting or explicit broadcast helpers. Add gradient tests for `select`, `select_assign(Add)` with duplicate indices, and `mask_where`. |
| P0-2 | No model abstraction; `mi-training` is hard-coded to `&mut Mlp`, `&[RegressionSample]`, and `Vec<Tensor<2>>` parameters. | SchNet cannot use the shared training loop, SGD/Adam, schedules, or evaluation without duplicating them; optimizer state and parameter indexing are Mlp-specific. | Introduce minimal `Trainable` trait in `mi-models::traits` (`Batch`, `forward -> [B,T]`, `update_with`, `parameter_values`), implement for `Mlp` (behavior unchanged), make `Optimizer::step` and `train` generic, keep existing `train`/`Mlp` APIs as wrappers. Keep all SchNet parameters rank-2 or generalize parameter rank. |
| P0-3 | No variable-size graph batching or packed molecular batch representation. | `GraphTensors` is single-molecule with host `Vec<[usize;2]>`; no `batch_index`, no per-molecule segment sum, no collate; `TensorShape` rejects zero-sized edge dimensions. SchNet cannot train on batches or produce `[B,3]` outputs for the shared masked-MSE loop. | Add a packed graph batch type (`z [N]`, `edge_src/dst [E]`, `distances [E]`, `batch_index [N]`, targets `[B,3]`, mask `[B,3]`, `mask_sum`) and host collate in `mi-featurization` or `mi-models`; aggregate with `select_assign(Add)`; define explicit `E_total == 0` handling (skip edge path or masked dummy). |

#### P0 resolution status (Phase 2)

| ID | Status | Resolution in tree | Verification |
|---|---|---|---|
| P0-1 | **Resolved** | `IntTensor<D>`/`BoolTensor<D>` in `crates/mi-tensor/src/index.rs`; indexing/scatter/mask ops in `crates/mi-tensor/src/operations/indexing.rs` (`select`, `select_assign_add`, `gather`, `scatter_add`, `mask_where`, `mask_fill`); shape ops in `operations/shape.rs` (`unsqueeze`, `squeeze`, `permute`, `expand`, `narrow`); math in `operations/math.rs` (`exp`, `log`, `log1p`, `cos`, `abs`, `clamp_min`, `clamp_max`, `powf_scalar`); `sum_dim`/`mean_dim` in `operations/reduction.rs`; `softplus`/`shifted_softplus` in `operations/activation.rs`; `broadcast_add/sub/mul/div` in `operations/arithmetic.rs`; `Tensor::device()` in `tensor.rs`. | `crates/mi-tensor/tests/indexing.rs` (13 tests: select/select_assign_add duplicate accumulation and gradient routing, gather, scatter_add, mask_where/mask_fill, shape ops, duplicate destinations); existing `gradients.rs`/`numerical.rs` suites pass; used by all Phase 2 SchNet tests. |
| P0-2 | **Resolved** | `Trainable` + `ParameterUpdate` in `crates/mi-models/src/traits.rs`; `Mlp` implements both with unchanged numerics (`crates/mi-models/src/model.rs`); `Optimizer::step` takes `&mut dyn ParameterUpdate` (`crates/mi-training/src/optimizer.rs`); `train_batches` is generic over `Trainable<Batch = B::Input>` and `TrainingBatch` (`crates/mi-training/src/train.rs`), with `train` kept as the MLP wrapper; all SchNet parameters are rank-2 with a fixed documented order (`crates/mi-models/src/schnet/mod.rs`). | `crates/mi-models/tests/schnet_batch.rs` (`mlp_implements_the_shared_trainable_contract`), `crates/mi-training/tests/generic_training.rs` (5 tests), existing `baseline_pipeline` tests unchanged and passing, and `crates/mi-models/tests/schnet_model.rs` (`schnet_implements_the_shared_trainable_contract`, `train_batches_integrates_with_a_tiny_schnet`). |
| P0-3 | **Resolved** | `SchNetHostBatch`, `SchNetEdges`, `SchNetBatch` in `crates/mi-models/src/batch.rs` with full validation (lengths, atomic numbers `1..=118`, edge endpoints, molecule isolation, finite distances, mask, targets) and explicit `edges == None` for `E == 0`; `CutoffGraph`, `PackedGraph`, `cutoff_graph`, `pack_graphs` in `crates/mi-featurization/src/schnet.rs` (directed `i != j`, `r < r_c`, deterministic order, f64→f32 distances); per-molecule aggregation via `select_assign_add` over `batch_index` in `crates/mi-models/src/schnet/mod.rs`. | `crates/mi-models/tests/schnet_batch.rs` (6 tests: packed graph layout, edge-less `None`, every invariant violation including cross-molecule edges, packed forward/backward probe), `crates/mi-models/tests/schnet_model.rs` (edge-less batches, molecule isolation), `mi-featurization` unit tests, and `crates/mi-training/tests/generic_training.rs`. |

### P1 — Should be resolved during implementation

| ID | Item | Impact | Smallest reasonable solution |
|---|---|---|---|
| P1-1 | No host cutoff neighbor-list builder; existing geometry is full `[N,N]` matrix including self and bond-only distances. | SchNet needs directed neighbor pairs and distances within `r_c`, excluding self; using `distance_matrix` directly introduces self-pairs/`sqrt(0)` and O(N²) edge waste. | Add `mi-featurization::schnet` host builder: per molecule `i != j`, `r_ij < r_c`, deterministic order, f64 distances, cached per dataset split. |
| P1-2 | Missing SchNet-specific activation and math wrappers (`softplus`/shifted softplus, `exp`, `cos`, `clamp_min`, `powf_scalar`, `abs`, `sum_dim`). | Needed for standard SchNet RBF/cutoff/interaction blocks; using ReLU-only or host-computed RBF is a deviation. | Expose the verified Burn ops in `mi-tensor::operations`; add `softplus` wrapper (Burn `activation::softplus`) or compose stable shifted softplus. |
| P1-3 | No checkpoint persistence; only in-memory `parameter_values()` snapshot. | SchNet training can mirror MLP in-memory selection, but reproducible artifacts/inference cannot be loaded from disk; `mi-inference` is empty. | Add a simple versioned parameter save/load format (e.g., JSON/binary of `Vec<Vec<f32>>` plus config/schema metadata) or Burn record; keep benchmark in-memory selection as fallback. |
| P1-4 | Parameter update hook assumes all parameters are `Tensor<2>` and indexed weight-then-bias per layer. | SchNet has an embedding table, multiple MLP blocks, and output heads; stable indexing is required for optimizer state. | Represent every trainable SchNet parameter as rank-2 (`[V,F]`, `[in,out]`, `[1,out]`) and define deterministic parameter order; or generalize `update_with` to arbitrary ranks. |
| P1-5 | Empty-edge / zero-dimension tensor policy is unresolved. | `TensorShape` forbids zero dims; a molecule with no neighbors/edges (e.g., monoatomic) cannot produce `[0,F]` tensors; QM9 may not contain such molecules, but the loader accepts them and tests include monoatomic fixtures. | Decide policy: skip edge path when `E_total == 0` (atom embeddings + output still work) or add one dummy edge with zero cutoff/mask; document and test both. |
| P1-6 | No per-epoch batch shuffling; `build_batches` runs once before epochs. | Training order is fixed; SchNet training quality/reproducibility may be affected. | Add optional deterministic seeded shuffling per epoch in the generic training loop (preserve baseline behavior by default). |
| P1-7 | No gradient clipping / early stopping; f32-only; no NaN guard on intermediate losses. | SchNet may be more sensitive to gradient scale than MLP; training stability risk. | Add optional gradient clipping in optimizer/generic loop; check finite loss per step; keep target standardization. |
| P1-8 | `mi-models` has no normal dependency on graph/featurization types. | Where to define `SchNetBatch` affects crate boundaries; adding `mi-featurization` to `mi-models` deps is a manifest change (allowed in Phase 2, not Phase 1). | Define the batch struct in `mi-models` (host arrays from featurization converted in benchmark/model) or add `mi-featurization` as a normal dependency (acyclic) after design review. |

### P2 — Future optimization / not required for first SchNet

| ID | Item | Impact | Smallest reasonable solution |
|---|---|---|---|
| P2-1 | GPU backend support absent (only Flex CPU enabled). | CPU-only training; large SchNet runs may be slow. | Enable a Burn GPU backend (CubeCL/wgpu/cuda) in a separate change, verify scatter/gather/mask autodiff on it, add device selection. |
| P2-2 | CPU performance: eager Flex dispatch, scalar scatter loops, repeated host featurization. | Full QM9 SchNet training may be slow; memory/throughput unknown. | Cache featurized batches/neighbor lists; profile; tune batch size, cutoff, `F`, layers; consider padded/vectorized batches only if measurements justify. |
| P2-3 | No scaffold split; random split only. | Generalization estimates may be optimistic (documented caveat). | Add scaffold split later (likely via Python boundary or Rust implementation). |
| P2-4 | `ElectronicProperties` supports only HOMO/LUMO/gap of QM9's 19 fields. | SchNet multi-target is limited to 3 properties; other QM9 targets need data-model extension. | Add typed properties/target layout extension; keep `Targets::WIDTH` versioned. |
| P2-5 | No force/coordinate-gradient support; Burn autodiff first-order only in this setup. | Cannot train energy+forces or compute forces via autograd without changes. | Future work: differentiable coordinates, second-order/force head, Burn backend capability review. |
| P2-6 | No inference CLI/library and no Python boundary. | Trained SchNet artifacts cannot be served through `mi-cli`/`mi-python`. | Implement `mi-inference` checkpoint loading/prediction and later `mi-python`. |
| P2-7 | Documentation drift (model batch-1 comments, training.md host-optimizer/batch-1 claims, report JSON descriptor layout v1). | Misleading for future contributors; no runtime impact. | Update docs/report labels when touching related files; do not change behavior in Phase 1. |
| P2-8 | Minor featurization inconsistency: `Targets::to_tensors` returns rank-1 `[3]`, while `RegressionSample` uses rank-2 `[1,3]` built manually in benchmark; `descriptor_vector` silently treats `MissingPosition` as no-geometry (`_ => {}` at `descriptor.rs:87-89`) whereas `distance_matrix` errors. | Integration friction/edge-case behavior. | Normalize target tensor rank helper; make geometry-absence policy explicit for any new SchNet featurizer (SchNet must reject molecules without positions). |

### Components ready for direct reuse

- `mi-io`: `load_qm9_sdf`, `Qm9Options`, `uncharacterized_indices`, SDF parser, metadata/provenance.
- `mi-data`: `MolecularDataset`, `MolecularEntry`, `ElectronicProperties`, `Energy`, `random_split`, `SplitFractions`, `Split`.
- `mi-chemistry`: `Molecule`, `Atom` (`atomic_number`, `position`, `formal_charge`), `ChemicalElement`, `Position`.
- `mi-featurization`: `Targets` (values/mask, eV), `StandardScaler`/`ColumnScalers` (target scaling), host f64 distance computation pattern (`geometry.rs`).
- `mi-evaluation`: `mae`, `rmse`, `r2`.
- `mi-tensor`: `Cpu::training()`/`Cpu::inference()`, `Tensor::require_grad`/`backward`/`grad`/`detach`, leaf-renewal pattern, masked-MSE building blocks, existing losses.
- `mi-training`: SGD/Adam update formulas and LR schedules (after interface generalization).
- `mi-benchmark`: pipeline structure, target un-scaling, validation-MAE checkpoint selection, JSON/Markdown report pattern.

---

## 11. Phase 2 Implementation Prerequisites

Before writing SchNet model code, Phase 2 should complete and verify the following checklist:

1. **Tensor API extension (P0-1)**
   - Add `IntTensor<D>` and `BoolTensor<D>` (or equivalent typed wrappers) with `from_data`, shape metadata, and device handling.
   - Expose `select`, `gather`, `select_assign(..., IndexingUpdateOp::Add)`, `scatter(..., Add)`, `mask_where`, `mask_fill`, `sum_dim`, `mean_dim`, `exp`, `cos`, `clamp_min`, `unsqueeze`/`expand`/`permute`/`slice`.
   - Add unit/gradient tests: embedding-style `select(0, indices)` with repeated indices accumulates gradients; `select_assign(Add)` with duplicate destination indices accumulates forward values and yields correct gradients; `mask_where` masks gradients; `sum_dim` gradient matches hand-computed; `exp`/`cos` gradients finite.
   - Verify all new ops work on `Cpu::training()` and `Cpu::inference()` with Burn 0.22.1 Flex (no host round-trip in differentiable paths).
2. **Model/training abstraction (P0-2)**
   - Add `Trainable` (or similarly minimal) trait in `mi-models`; implement for `Mlp` without changing MLP numerical behavior or public constructors.
   - Generalize `Optimizer::step` and training loop over the trait and batch type; keep existing `train`/`Mlp` signatures as wrappers so existing tests and benchmark still pass unchanged.
   - Decide and document parameter representation/order for SchNet (prefer all rank-2 parameters to reuse `Sgd`/`Adam` state).
3. **Graph batch representation (P0-3)**
   - Define `SchNetBatch` (or `GraphBatch`) with packed atoms/edges/batch indices/targets/mask/mask_sum; document ownership (`mi-models` vs `mi-featurization`).
   - Add host collate from `Split` entries: atomic numbers, coordinates, targets; validate all atoms have positions before SchNet featurization; handle `E_total == 0`.
   - Define deterministic neighbor ordering and cutoff policy (`r < r_c`; directed pairs `i != j`).
4. **Neighbor list and distance preprocessing (P1-1)**
   - Implement cutoff neighbor builder in `f64` on host, cached per molecule; emit `src/dst/r` arrays; add tests for water/methane/monoatomic/edge-less and cutoff boundary cases.
   - Confirm no tensor-to-host conversion inside differentiable forward; only batch input construction is host-side.
5. **SchNet numerical validation plan**
   - Gradient check a single cfconv and one interaction block against finite differences on tiny fixtures.
   - Shape tests: `N=3`, `E` directed edges, `B=2`, `F=8`, `R=5`, `T=3`; variable atom counts across batches; repeated atomic numbers; zero-target mask behavior.
6. **Training/evaluation integration**
   - New `qm9-schnet` benchmark binary (or flag) reusing QM9 loader, split seed, target scalers, masked MSE, metrics, report writer; keep `qm9-baseline` untouched.
   - Pilot run on a small subset to measure edge counts, memory, and per-epoch time before full QM9; record results separately.
7. **Checkpointing decision (P1-3)**
   - At minimum keep in-memory best-parameter selection as the baseline does; preferably add a versioned parameter save/load format before full runs.

**Exit criteria for P0 resolution:** new tensor ops pass gradient tests; `Mlp` baseline tests and `qm9-baseline` behavior are unchanged; a trivial two-molecule packed batch forward/backward through `select` + `select_assign(Add)` + masked MSE produces finite gradients; `Trainable`-based generic training loop reproduces existing MLP unit tests.

**Status (Phase 2):** all exit criteria above are met — see the P0
resolution status table in Section 10 and
`docs/research/schnet-phase-2-implementation.md` for the executed commands
and results. Items 4–7 of this checklist (neighbor-list preprocessing,
SchNet numerical validation, benchmark integration, checkpointing) are
tracked in that report; the model-side numerical validation and neighbor
builder are implemented, while benchmark integration and checkpointing
remain Phase 3 work.

---

## 12. Open Questions and Unresolved Uncertainties

1. **Exact SchNet hyperparameters** (cutoff radius, number of RBF centers `R`, embedding width `F`, number of interaction blocks, activation, filter network width/depth, learning rate/batch size): not specified in the repository; must be chosen in Phase 2 and recorded in benchmark provenance. **UNVERIFIED** which values match the original paper's QM9 protocol best for this codebase.
2. **Exact filter parameterization**: original SchNet describes a filter-generating network producing per-edge filters; whether to implement the paper's exact filter shape (e.g., `[E,F]` or `[E,F×F]`) or a SchNetPack-style variant is a Phase 2 design choice. Shapes in Section 7 assume the common `[E,F]` filter vector multiplied elementwise with neighbor features; verify against the chosen reference before implementation.
3. **Packed vs padded batching**: recommended packed representation, but no memory/throughput measurement exists for QM9 SchNet on this CPU/Flex stack. QM9 max atom count is stated as below 30 in `geometry.rs:28`, but exact per-molecule edge counts under a chosen cutoff are **UNVERIFIED** (not computed in this audit).
4. **Cutoff neighbor policy**: whether to include all ordered pairs and apply the smooth cutoff as zero beyond `r_c`, or pre-filter on host with `r < r_c`; recommended pre-filter for efficiency, but exact boundary (`<` vs `<=`) and any minimum-distance/self-pair handling must be fixed in Phase 2.
5. **Distance computation location**: recommended host-side precomputed `r` (constant input, non-differentiable) for Phase 2; whether future force/coordinate-gradient work requires in-graph distance computation is **UNVERIFIED** and depends on Burn autodiff/coordinate differentiability.
6. **Atomic number embedding size**: schema reserves index `0` for padding/unknown (`node_features.rs:25`), while `ChemicalElement::from_number` rejects `0` and allows `1..=118`; whether the embedding table should have 119 rows (index 0..=118) or 120 rows (with padding) is a design decision; QM9 uses CHNOF only, but the table must handle the schema range.
7. **Target standardization**: existing MLP benchmark z-scores targets over the training subset; whether SchNet should use the same target standardization for comparability or train on raw eV values (SchNet literature often normalizes targets) is a design decision; reuse of `StandardScaler` is straightforward either way.
8. **Checkpoint format**: no serialization dependency/format exists; whether to add serde/JSON, a custom binary format, or Burn's record/store is undecided. Burn `persistence` feature is not enabled in `Cargo.toml:27`.
9. **GPU plan**: no GPU feature is enabled; whether Phase 2 must support GPU or stay CPU-only is **UNVERIFIED** / out of scope. Do not assume Burn's scatter/gather autodiff works identically on a GPU backend without verifying that backend.
10. **Additional QM9 targets**: `ElectronicProperties` currently models only `homo/lumo/gap`; extending to other QM9 fields requires a data-model/schema decision and is out of scope for the first SchNet phase.
11. **Full-dataset coordinate audit**: coordinates are guaranteed by the SDF parser and the recorded benchmark reports zero skipped records, but this audit did not independently scan all 133,885 records for coordinate presence/anomalies; the recorded `skipped: 0` result is the evidence used. **UNVERIFIED** beyond that.
12. **Burn Flex performance characteristics for SchNet**: exact throughput/memory of `select_assign(Add)`, `select`, and `exp`/`sum_dim` on QM9-sized batches on this machine is **UNVERIFIED**; requires a Phase 2 pilot benchmark.

---

## Appendix A — Key Evidence Index

| Topic | Primary source files |
|---|---|
| Workspace manifest / Burn pin | `Cargo.toml:1-27`; `Cargo.lock:214-217,328-331,430-432` |
| Tensor wrapper / shape / ops | `crates/mi-tensor/src/{lib.rs,backend.rs,tensor.rs,shape.rs,autograd.rs,loss.rs}`; `crates/mi-tensor/src/operations/*.rs` |
| MLP / samples / training | `crates/mi-models/src/{model.rs,sample.rs,lib.rs}`; `crates/mi-training/src/{train.rs,optimizer.rs,schedule.rs}` |
| Featurization / graph tensors / geometry / targets | `crates/mi-featurization/src/{graph.rs,geometry.rs,targets.rs,descriptor.rs,scaler.rs}` |
| Chemistry / graph data model | `crates/mi-chemistry/src/{atom.rs,position.rs,molecule.rs,element.rs,validation.rs}`; `crates/mi-graph/src/{graph.rs,node.rs,edge.rs,adjacency.rs,features/*.rs}` |
| QM9 loader / SDF parser | `crates/mi-io/src/{qm9.rs,import.rs,sdf/parser.rs}`; `datasets/qm9.sdf` (header/first record); `benchmarks/qm9-baseline/result.md` |
| Dataset / split / properties | `crates/mi-data/src/{dataset.rs,entry.rs,property.rs,split.rs}` |
| Benchmark / reports | `crates/mi-benchmark/src/{main.rs,report.rs}` |
| Evaluation | `crates/mi-evaluation/src/metrics.rs` |
| Burn 0.22.1 verification | Local Cargo cache: `burn-tensor-0.22.1/src/tensor/api/{base.rs,float.rs,numeric.rs,orderable.rs,check.rs}`, `burn-tensor-0.22.1/src/tensor/activation/base.rs`, `burn-tensor-0.22.1/src/device.rs`; `burn-flex-0.22.1/src/ops/{gather_scatter.rs,float.rs,binary.rs,mask.rs}`; `burn-autodiff-0.22.1/src/ops/tensor.rs` |

## Appendix B — Scope Reminder

This report is an audit only. No SchNet implementation, source modification, dependency change, benchmark change, or checkpoint was produced. Phase 2 must not begin until the P0 items in Section 10 are addressed and verified.

**Addendum (Phase 2):** the P0 items in Section 10 have since been
resolved and verified, and the Phase 2 SchNet core was implemented in
`crates/mi-models/src/schnet/`. This addendum does not alter the audit's
original scope statement or any benchmark result/label; the Phase 2
implementation record is `docs/research/schnet-phase-2-implementation.md`.
