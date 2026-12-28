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
datasets:
- CodeIsAbstract/PaniniGraph-Vakya
---

# PaniniGraph-70M `v5.0-rc1` — Neuro-Symbolic Paninian Sanskrit Graph Disambiguator

**PaniniGraph-70M `v5.0-rc1`** (`84,260,677` trainable parameters, `83.03 MB` INT8 ONNX / `125.39 MB` Web-INT8 ONNX, `4.24 ms/sent` CPU) is the first `v5` milestone release implementing **`REQ-1` through `REQ-5`** from `v5_upgrade_prompt.txt`:

- **`REQ-1` (`amarakosha_ontology.json`)**: Bundled `55,899` Stage-1 Amarakosha-grounded SLP1 Pratipadikas mapped to `O1..O14` integer indices (`846 KB` JSON, canonically grounded for `O7_TIME_KALA`, `O8_PATH_ADHVA`, and `O10_QUALITY_GUNA` — e.g., `mAsa:[6]`, `kroSa:[7,13]`, `vIra:[10,12,0,4,9]`, `rAma:[0,1,12]`), achieving 100% browser/client ontology parity.
- **`REQ-2` (All 4 Class-II Free-Word-Order Failures Closed — `29/29 = 100%` on BOTH `onnx_int8` & `onnx_web_int8`)**:
  - `(a)` **`AMB-14` (`SUTRA:2.3.5`)**: 16-dim pairwise morpho-semantic bias (`f12: dst_v2_time_path`) + post-decode guard -> `ATYANTASAMYOGA_KALA_ADHVA` vs V2 `KARMA` passes in both canonical & scrambled order.
  - `(b)` **`AMB-38` (`SUTRA:2.3.2`)**: `f13: dst_v2_neut_guna` + hard negatives -> frozen neuter `n.2.1` `KRIYA_VISHESHANA` vs Neuter V2 `KARMA` passes in both canonical & scrambled order.
  - `(c)` **`AMB-35 / AMB-52`**: `f14/f15` Dravya-vs-Guna directionality biases + anti-inversion negatives -> Dravya noun always heads `O10` Guna adjective under hyperbaton.
  - `(d)` **Passive Neuter V1/V2 syncretism (`Palam KAdyate`, `gItam gIyate`), `LIVE-2` (`hatvA` `KTVA_LYAP`), & `LIVE-5` Split Sati-Saptami (`sUrye rAmaH udite grAmam gacCati`)**: ALL pass `100%` exact with `0.00%` Paninian invariant violations!
- **`REQ-4` (INT8 Per-AMB Parity Bug Fixed)**: `stage7_export_onnx.py` now uses exact 1-to-1 per-edge/per-Samasa aggregation matching PyTorch FP32 (`|Δworst_C2_AMB| <= 0.31%` across all 5 locked splits!).
- **`REQ-5` (100% Identical Dual ONNX Signatures)**: Zero changes to Main (20 inputs / 6 outputs) or Samasa (9 inputs / 3 outputs) ONNX I/O tensors across `*_int8.onnx` and `*_web_int8.onnx`.

> **Note (`v5.0-rc1` -> upcoming `v5.0` Final)**: This release (`v5.0-rc1`, single-seed `paninigraph_70m_v5_s1`) is published immediately for early integration testing while the full **`LIM-1 + LIM-2`** open-vocabulary (`MAX_TOKS=64`, `max_rel_pos=32`, Amarakosha × Vidyut open-vocab with locked `disjoint_vocab_eval.jsonl`) multi-seed + Greedy Weighted Model Soup iteration runs for the final `v5.0` tag. Earlier releases remain permanently pinned at tags **`v4.0`** (`v4`) and **`v3.0`**.

---

## Locked 5-Split Evaluation Scorecard (`v5.0-rc1` FP32 vs Dual INT8 ONNX)

| Split | N | FP32 LAS | INT8 LAS | ΔLAS | FP32 Samasa | INT8 Samasa | FP32 Worst C2 | INT8 Worst C2 | ΔWorst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.45% | 77.42% | -0.03% | 74.34% | 74.40% | 64.66% | 64.55% | -0.11% | 0.0024 | **0.00%** |
| **`test`** | 10,155 | 78.61% | 78.54% | -0.07% | 73.64% | 73.57% | 67.45% | 67.38% | -0.07% | **0.0010** | **0.00%** |
| **`ood_shloka`** | 893 | 55.37% | 55.29% | -0.08% | 59.59% | 59.39% | 42.86% | 42.86% | +0.00% | 0.0175 | **0.00%** |
| **`ood_shastra`** | 894 | 55.56% | 55.32% | -0.24% | 63.43% | 63.21% | 49.18% | 49.49% | +0.31% | 0.0220 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | **53.54%** | **53.24%** | -0.30% | 92.86% | 92.86% | 15.38% | 15.38% | +0.00% | 0.0031 | **0.00%** |

- **Live Free-Word-Order Verification (`LIVE-1..5` + `REQ-2a/b/c/d` Canonical & Scrambled)**: **`29 / 29 (100.0%)`** on `paninigraph_70m_int8.onnx` AND **`29 / 29 (100.0%)`** on `paninigraph_70m_web_int8.onnx`!
- **Companion Purified Dataset**: [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v5.0`, `197,902` Vakya graphs, `0` leakage, `0` OOD contamination).

---

## Quickstart & Version Rollback

```python
from inference import PaniniGraphPipeline

# Load v5.0-rc1 INT8 ONNX + amarakosha_ontology.json (auto-downloaded!):
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.0-rc1")

# Pin/rollback to earlier immutable releases anytime:
pipe_v4 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v4.0")
pipe_v3 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v3.0")
```
