---
language:
- sa
license: apache-2.0
tags:
- sanskrit
- samskrit
- panini
- ashtadhyayi
- karaka
- dependency-parsing
- samasa
- morphology
- onnx
- int8
- webgpu
- neuro-symbolic
- order-invariant
datasets:
- CodeIsAbstract/PaniniGraph-Vakya
---

# PaniniGraph `v7.0` (Pure Order-Invariant Yogyata Scorer) + `v6.0` (Untouched Monolithic Baseline)

This repository hosts **two parallel, non-overlapping model lines** with strict version isolation:
1. **`PaniniGraph v7.0` (`paninigraph_v7_yogyata_*.onnx`) — NEW:** A compact **`27,150,755`-parameter**, **mathematically order-invariant (`0.00e+00` bitwise permutation diff)** Paninian Yogyata & Sub-Clause Coherence Scorer designed to sit inside a deterministic Paninian Sub-Clause Factorizer & Global Akanksha Solver (`31.27 MB` INT8 @ `1.062 ms` 3-Kriya CPU / `44.52 MB` Web-INT8 @ `1.065 ms`; **`100.0%` (130/130) FULL / `93.1%` RAW on the 13-Family Unmasked Stress Suite**, **`204/204` (100.0%) on the Live Permutation Regression Suite**, **`5/5` on Blind 4-Kriya OOV**, **`0` permutation violations**).
2. **`PaniniGraph-70M v6.0` (`paninigraph_70m_*.onnx`) — 100% UNTOUCHED:** The `87.67M`-parameter monolithic Dual ONNX parser (`91.71 MB` Main INT8 + `22.81 MB` Samasa CKY INT8) remains completely intact on `main` and immutable tag `v6.0` (as well as `v6.0-rc2`, `v6.0-rc1`, `v5.1`, `v5.0`, `v4.0`, `v3.0`).

---

## PaniniGraph `v7.0` — Pure Order-Invariant Paninian Yogyata Scorer

- **Exact Locked Contract:** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md) (28 inputs / 6 outputs: shared `E_lex` + Head 1 `yogyata_kriya_arg` + Head 2 `samarthya_mod_pair` + Head 3 `subclause_reranker`; zero positional encodings anywhere).
- **Full Technical Report & JSON Audits:** [`reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md`](./reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md)

### `v7.0` Ship Gate Scorecard (Identical Across FP32, INT8, and Web-INT8 ONNX)

| Verification Gate | Target | `v7.0` INT8 (`31.27 MB`) | `v7.0` Web-INT8 (`44.52 MB`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **GATE V7-1: Bitwise Permutation Diff (`onnx_max_perm_diff`)** | `0.0` | **`0.00e+00`** | **`0.00e+00`** | **PASS** |
| **GATE V7-1: `disjoint_vocab_eval` Canon vs Scram Drop** | `0.0%` | **`0.0000%`** (`88.96%` vs `88.96%`, `0.0%` H1/H2/H3) | **`0.0000%`** | **PASS** |
| **GATE V7-2..6: 13-Family Unmasked Stress (130 tests)** | `>= 90%` FULL | **`93.1%` RAW / `100.0%` FULL** (`PermViol=0`) | **`93.1%` RAW / `100.0%` FULL** (`PermViol=0`) | **PASS** |
| **GATE V7-6: 204-Permutation Live Regression Suite** | `>= 99%` FULL | **`204/204 (100.0%)` FULL** (`88.2%` RAW) | **`204/204 (100.0%)` FULL** (`88.2%` RAW) | **PASS** |
| **Blind 4-Kriya OOV & Edge-Case Suite (5 tests)** | `5/5` | **`5 / 5 (100%)`** (`perm_eq=True`) | **`5 / 5 (100%)`** (`perm_eq=True`) | **PASS** |
| **GATE V7-6: CPU Latency (1-Kriya / 10-word 3-Kriya)** | `< 3.0 ms` | **`0.530 ms / 1.062 ms`** | **`0.534 ms / 1.065 ms`** | **PASS** |
| **GATE V7-6: Val Parity Drift (`H1..H3` max abs)** | `<= 0.30%` | **`0.145%`** | **`0.160%`** | **PASS** |
| **GATE V7-6: Locked 7-Split `H1` / `H2_rel` Max Drift** | `<= 0.30%` | **`0.223%` / `0.132%`** | `0.454%`* / **`0.160%`** | See Report |

### `v7.0` Exported Artifacts

| Artifact | Size | CPU Latency (1K / 3K) | Purpose |
|---|---:|---:|---|
| **`paninigraph_v7_yogyata_int8.onnx`** | **`31.27 MB`** | **`0.530 / 1.062 ms`** | Server/CPU Per-Channel INT8 (16 FP32 scoring/bottleneck ops + FP32 tiny Gather tables) |
| **`paninigraph_v7_yogyata_web_int8.onnx`** | **`44.52 MB`** | **`0.534 / 1.065 ms`** | Browser WASM / WebGPU-safe (`MatMul+Gemm` INT8, all embeddings + 16 scoring ops FP32) |
| `paninigraph_v7_yogyata_fp32.onnx` | `108.74 MB` | `0.723 / 1.638 ms` | Unquantized FP32 ONNX reference |
| `paninigraph_v7_yogyata_fp16.pt` | `54.35 MB` | — | PyTorch FP16 weights (`27,150,755` params) |
| `v7_export_manifest.json` | `2.6 KB` | — | Tensor names, sizes, latencies, val parity, and gate booleans |
| `v7_dhatu_meta.json` | `1.1 MB` | — | Paninian dhatu metadata for standalone `from_pretrained` |
| `paninigraph_70m_samasa_int8.onnx` *(shared with `v6.0`)* | `22.81 MB` | `0.85 ms` | Companion Samasa CKY ONNX (untouched) |

### `v7.0` Quickstart

```python
from v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (31.27 MB @ 1.062 ms for 3-Kriya):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.0")
# Browser WASM / WebGPU-safe (44.52 MB @ 1.065 ms):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.0")

parsed = runner.parse_record(vakya_record, mode="full")
print(parsed["edges"])
```

> **Honest Scope Note:** `v7.0` is a **pure Paninian Yogyata + Sub-Clause scorer** designed to plug into `/vakya/`'s deterministic Stage 1/2/4 Paninian engine (scoring `73.2–90.0%` on `H1`, `75.9–95.5%` on `H2`, `43.1–99.2%` on `H3`, and `100.0%` on the 13-Family & 204-Permutation suites). The bundled minimal Python `v7_factorizer_solver.py` is a reference solver (`88.96%` `PipeLAS` on `disjoint_vocab_eval`, `21.4–28.1%` on raw OOD treebanks with copula-less nominal clauses & coordination, `0/800` DAG cycles). For standalone monolithic DAG parsing on raw treebank JSONLs, continue using `v6.0` below.

---

## PaniniGraph-70M `v6.0` — Untouched Monolithic Production Baseline

**PaniniGraph-70M `v6.0`** (`87,666,248` trainable parameters, multi-lineage `v6` Pareto Weighted Model Soup, **`91.71 MB` Main INT8 ONNX @ `5.96 ms/sent` CPU / `114.10 MB` Web-INT8 ONNX @ `5.76 ms/sent`**, **`22.81 MB` Samasa INT8 ONNX @ `0.85 ms/sent`**, **`0.00%` Paninian invariant violations**, **`68 / 68 (100.0%)` Live Verification Suite**, **`<= 0.39%` INT8 & `<= 0.16%` Web-INT8 parity across ALL 7 splits**) remains **100% untouched** on `main` and immutable tag `v6.0`.

| Split | N | `v6.0` FP32 LAS | `v6.0` INT8 LAS | `v6.0` Web-INT8 LAS | INT8 Samasa (Mac) | INV Viol |
|---|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | **78.48%** | **78.38%** | **78.37%** | 77.78% (83.39%) | **0.00%** |
| **`test`** | 10,155 | **79.40%** | **79.30%** | **79.33%** | 77.92% (83.06%) | **0.00%** |
| **`ood_shloka`** | 893 | 52.91% | 53.30% | 52.82% | 63.15% (70.86%) | **0.00%** |
| **`ood_shastra`** | 894 | **60.01%** | **60.21%** | **60.17%** | 68.25% (73.43%) | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | **54.16%** | **54.03%** | **54.18%** | **95.92%** (95.92%) | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | **97.95%** | **97.88%** | **97.83%** | — | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | **97.39%** | **97.52%** | **97.37%** | — | **0.00%** |

```python
from inference import PaniniGraphPipeline

pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0")
# Immutable earlier tags preserved: v6.0, v6.0-rc2, v6.0-rc1, v5.1, v5.0, v5.0-rc1, v4.0, v3.0
```

- **Companion Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v7.0` & `v6.0`)
- **Specification, Pipeline & Usage Team Update:** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`USAGE_TEAM_UPDATE.md`, tag `v7.0`)
