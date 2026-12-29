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

# PaniniGraph-70M `v6.0-rc2` — Real-Sanskrit DCS Pillar-3, Delta-2 Scrambled Multi-Kriya & Per-Channel Dual INT8 ONNX

**PaniniGraph-70M `v6.0-rc2`** (`87,666,248` trainable parameters, 4-member `v6` Pareto Weighted Model Soup, **`87.21 MB` Main INT8 ONNX / `109.60 MB` Web-INT8 ONNX**, **`22.81 MB` Samasa INT8 ONNX**, **`5.79 ms/sent` CPU**, **`0.00%` Paninian invariant violations across all 7 splits**) scales real classical Sanskrit dependency supervision (`+95,982` non-OOD DCS trees), adds Delta-2 open-vocab scrambled multi-Kriya/passive/Sati+Hetu training, fixes `tvarita` & manner adverb ontology purity (`262/262` PASS), and enables per-channel INT8/Web-INT8 quantization while preserving **100% backward-compatible Dual ONNX signatures** (Main: 20 inputs / 6 outputs; Samasa: 9 inputs / 3 outputs).

> **Release Note:** `v6.0-rc2` is the scheduled 4:00 PM IST release candidate. Background polishing for **`v6.0` Final (~5:00 PM IST)** is actively underway (dedicated 2-seed Samasa CKY head polish on 4x-lower-UNK features, `ood_shloka` recovery + `68/68` live suite pass, and `< 0.50%` Main INT8 parity on all 7 splits). All earlier tags (`v3.0`, `v4.0`, `v5.0-rc1`, `v5.0`, `v5.1`, `v6.0-rc1`) remain untouched.

---

## Locked 7-Split Evaluation Scorecard (`v6.0-rc2` FP32, Dual INT8 & Web-INT8 vs `v5.1 / v6.0-rc1`)

| Split | N | `v5.1` INT8 LAS | **`v6.0-rc2` FP32 LAS** | **`v6.0-rc2` INT8 LAS** | **`v6.0-rc2` Web-INT8 LAS** | ΔINT8 / ΔWeb | `v6.0-rc2` INT8 Samasa (Mac) | INT8 Worst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.23% | **78.25%** | **78.22%** (**+0.99%**) | **78.19%** | -0.03% / -0.06% | 77.84% (83.35%) | 62.60% | 0.0102 | **0.00%** |
| **`test`** | 10,155 | 78.84% | **79.31%** | **79.22%** (**+0.38%**) | **79.19%** | -0.09% / -0.12% | 77.96% (83.14%) | 68.11% | **0.0076** | **0.00%** |
| **`ood_shloka`** | 893 | 55.57% | 52.91% | 52.37% | 52.60% | -0.54% / **-0.31%** | 63.15% (71.07%) | 46.63% | 0.0124 | **0.00%** |
| **`ood_shastra`** | 894 | 56.73% | **59.55%** | **59.49%** (**+2.76%**) | **59.93%** (**+3.46%**) | -0.06% / +0.38% | 68.75% (73.65%) | **52.94%** | 0.0220 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 50.87% | **54.27%** | **53.86%** (**+2.99%**) | **53.99%** (**+3.24%**) | -0.41% / -0.28% | **94.90%** (94.90%) | **19.23%** | 0.0071 | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | 96.74% | **98.02%** | **98.00%** (**+1.26%**) | **97.99%** | -0.02% / -0.03% | — | **95.85%** | **0.0023** | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | 96.19% | **97.44%** | **97.49%** (**+1.30%**) | **97.47%** | +0.05% / +0.03% | — | **94.86%** | **0.0035** | **0.00%** |

- **Primary-Sense Ontology Purity (`tools/audit_ontology_purity.py`, Gate G2):** **`262 / 262 (100.0% PASS)`**, `28,053` stems, `avg_tags=1.189`, `max_tags=2` (`tvarita` & manner adverbs strictly `[O10_QUALITY_GUNA]`).
- **Live Verification Suite (`verify_v5_1_live.py`):** `63 / 68` identical on BOTH `onnx_int8` and `onnx_web_int8` (`V6_DELTA2_PASSIVE_V3_SCRAMBLED` PASS; remaining 4 checks targeted for 5:00 PM `v6.0` Final).

---

## Exported Runtime Artifacts & Latency

| Artifact | Size | CPU Latency (`T=10, K=4`) | Purpose |
|---|---:|---:|---|
| **`paninigraph_70m_int8.onnx`** | **87.21 MB** | **5.79 ms/sent** | Main Vakya graph (`MatMul+Gemm+Gather(per_channel)` INT8) |
| **`paninigraph_70m_samasa_int8.onnx`** | **22.81 MB** | **0.85 ms/sent** | Companion Samasa CKY graph (per-channel INT8) |
| **`paninigraph_70m_web_int8.onnx`** | **109.60 MB** | **5.81 ms/sent** | Browser / WebGPU-safe Main ONNX (`MatMul+Gemm(per_channel)`) |
| **`paninigraph_70m_samasa_web_int8.onnx`** | **41.31 MB** | **1.02 ms/sent** | Browser / WebGPU-safe Samasa ONNX |
| `paninigraph_70m_fp32.onnx` / `_samasa_fp32.onnx` | `286.91 MB` / `89.48 MB` | `9.14 ms` / `0.83 ms` | Unquantized FP32 ONNX (`max_abs_diff = 1e-5`) |
| `paninigraph_70m_fp16.pt` / `_fp32.pt` | `175.42 MB` / `350.77 MB` | `5.60 ms` GPU BF16 | PyTorch weights |
| **`amarakosha_ontology.json`** | **0.42 MB** | — | `28,053` Primary-Sense Amarakosha SLP1 -> `O1..O14` (`262/262` PASS) |
| `dhatu_vocab.json` / `prat_vocab.json` | `0.05 MB` / `0.86 MB` | — | `2,500` Dhatus + `32,000` frequency-ranked Pratipadikas |

---

## Quickstart & Version Traceability

```python
from inference import PaniniGraphPipeline

pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0-rc2")
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v6.0-rc2")
# Immutable earlier tags preserved: v6.0-rc1, v5.1, v5.0, v5.0-rc1, v4.0, v3.0
```

- **Companion Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v6.0-rc2`)
- **Specification, Pipeline & Usage Team Update:** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`USAGE_TEAM_UPDATE.md`, tag `v6.0-rc2`)
