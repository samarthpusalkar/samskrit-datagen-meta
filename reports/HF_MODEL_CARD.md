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

# PaniniGraph-70M `v6.0` — Real-Sanskrit DCS Pillar-3, Delta-2 Scrambled Multi-Kriya, 68/68 Live Suite & Gate-G10 Per-Channel Dual INT8 ONNX

**PaniniGraph-70M `v6.0`** (`87,666,248` trainable parameters, multi-lineage `v6` Pareto Weighted Model Soup, **`91.71 MB` Main INT8 ONNX @ `5.96 ms/sent` CPU / `114.10 MB` Web-INT8 ONNX @ `5.76 ms/sent`**, **`22.81 MB` Samasa INT8 ONNX @ `0.85 ms/sent`**, **`0.00%` Paninian invariant violations across all 7 splits**, **`68 / 68 (100.0%)` Live Verification Suite on BOTH `onnx_int8` & `onnx_web_int8`**, **`<= 0.39%` INT8 & `<= 0.16%` Web-INT8 parity across ALL 7 splits**) ships the polished `v6.0` release while preserving **100% backward-compatible Dual ONNX signatures** (Main: 20 inputs / 6 outputs; Samasa: 9 inputs / 3 outputs).

---

## Locked 7-Split Evaluation Scorecard (`v6.0` FP32, Dual INT8 & Web-INT8 vs `v5.1 / v6.0-rc1`)

| Split | N | `v5.1` INT8 LAS | **`v6.0` FP32 LAS** | **`v6.0` INT8 LAS** | **`v6.0` Web-INT8 LAS** | ΔINT8 / ΔWeb | `v6.0` INT8 Samasa (Mac) | INT8 Worst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.23% | **78.48%** | **78.38%** (**+1.15%**) | **78.37%** | -0.10% / -0.11% | 77.78% (83.39%) | 63.13% | 0.0130 | **0.00%** |
| **`test`** | 10,155 | 78.84% | **79.40%** | **79.30%** (**+0.46%**) | **79.33%** | -0.10% / -0.07% | 77.92% (83.06%) | 68.04% | **0.0068** | **0.00%** |
| **`ood_shloka`** | 893 | 55.57% | 52.91% | 53.30% | 52.82% | **+0.39% / -0.09%** | 63.15% (70.86%) | 47.92% | 0.0137 | **0.00%** |
| **`ood_shastra`** | 894 | 56.73% | **60.01%** | **60.21%** (**+3.48%**) | **60.17%** | **+0.20% / +0.16%** | 68.25% (73.43%) | **53.07%** | 0.0223 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 50.87% | **54.16%** | **54.03%** (**+3.16%**) | **54.18%** | **-0.13% / +0.02%** | **95.92%** (95.92%) | **19.23%** | 0.0076 | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | 96.74% | **97.95%** | **97.88%** (**+1.14%**) | **97.83%** | **-0.07% / -0.12%** | — | **95.26%** | **0.0018** | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | 96.19% | **97.39%** | **97.52%** (**+1.33%**) | **97.37%** | **+0.13% / -0.02%** | — | **95.06%** | **0.0020** | **0.00%** |

- **Primary-Sense Ontology Purity (`tools/audit_ontology_purity.py`, Gate G2):** **`262 / 262 (100.0% PASS)`**, `28,053` stems, `avg_tags=1.189`, `max_tags=2` (`tvarita` & ~65 manner adverbs fixed strictly to `[O10_QUALITY_GUNA]`).
- **Live Verification Suite (`verify_v5_1_live.py`):** **`68 / 68 (100.0% PASS)`** identical on BOTH `onnx_int8` and `onnx_web_int8` (all `V51_ISSUE1/2A/2B/2C`, `LIVE-1/2/3/5/6`, `REQ2A/2C/2D`, `V6_DELTA2_PASSIVE_V3_SCRAMBLED`, and `V6_DELTA2_SATI_HETU_SCRAMBLED` PASS!).
- **Gate G10 Quantization Parity:** **100% PASS** (`<= 0.39%` INT8 and `<= 0.16%` Web-INT8 across all 7 splits).
- **Gate G7 Disjoint Open-Vocab Generalization:** **100% PASS** (`97.88%` Canon / `97.52%` Scram, `0.36%` drop, `0%` stem & Dhatu overlap).

---

## Exported Runtime Artifacts & Latency

| Artifact | Size | CPU Latency (`T=10, K=4`) | Purpose |
|---|---:|---:|---|
| **`paninigraph_70m_int8.onnx`** | **91.71 MB** | **5.96 ms/sent** | Main Vakya graph (`MatMul+Gemm+Gather(per_channel,sens_fp32)`) |
| **`paninigraph_70m_samasa_int8.onnx`** | **22.81 MB** | **0.85 ms/sent** | Companion Samasa CKY graph (per-channel INT8) |
| **`paninigraph_70m_web_int8.onnx`** | **114.10 MB** | **5.76 ms/sent** | Browser / WebGPU-safe Main ONNX (`MatMul+Gemm(per_channel,sens_fp32)`) |
| **`paninigraph_70m_samasa_web_int8.onnx`** | **41.31 MB** | **0.83 ms/sent** | Browser / WebGPU-safe Samasa ONNX |
| `paninigraph_70m_fp32.onnx` / `_samasa_fp32.onnx` | `286.91 MB` / `89.48 MB` | `9.31 ms` / `0.83 ms` | Unquantized FP32 ONNX (`max_abs_diff = 1e-5`) |
| `paninigraph_70m_fp16.pt` / `_fp32.pt` | `175.42 MB` / `350.77 MB` | `5.59 ms` GPU BF16 | PyTorch weights |
| **`amarakosha_ontology.json`** | **0.42 MB** | — | `28,053` Primary-Sense Amarakosha SLP1 -> `O1..O14` (`262/262` PASS) |
| `dhatu_vocab.json` / `prat_vocab.json` | `0.05 MB` / `0.86 MB` | — | `2,500` Dhatus + `32,000` frequency-ranked Pratipadikas |

---

## Quickstart & Version Traceability

```python
from inference import PaniniGraphPipeline

pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0")
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v6.0")
# Immutable earlier tags preserved: v6.0-rc2, v6.0-rc1, v5.1, v5.0, v5.0-rc1, v4.0, v3.0
```

- **Companion Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v6.0`)
- **Specification, Pipeline & Usage Team Update:** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`USAGE_TEAM_UPDATE.md`, tag `v6.0`)
