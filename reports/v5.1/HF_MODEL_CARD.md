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

# PaniniGraph-70M `v5.1` (`v6.0-rc1`) — Primary-Sense Ontology, 2nd-Order MFVI & Nested Samasa CKY Neuro-Symbolic Paninian Sanskrit Graph Disambiguator

**PaniniGraph-70M `v5.1` / `v6.0-rc1`** (`87,666,248` trainable parameters, 4-member `v6` Pareto Weighted Model Soup, **`86.73 MB` Main INT8 ONNX / `109.12 MB` Web-INT8 ONNX**, **`22.69 MB` Samasa INT8 ONNX**, **`5.78 ms/sent` CPU**, **`0.00%` Paninian invariant violations across all 7 splits**) ships the full `v5.1` Primary-Sense ontology + decoder upgrades AND the new `v6` neuro-symbolic architecture foundation while preserving **100% backward-compatible Dual ONNX signatures** (Main: 20 inputs / 6 outputs; Samasa: 9 inputs / 3 outputs).

### Headline Upgrades in `v5.1` (`v6.0-rc1`)
1. **Primary-Sense `amarakosha_ontology.json` Purity (Gate G2 = 100.0% PASS)**:
   - Rebuilt `amarakosha_ontology.json` (`28,044` primary-sense stems, **`avg_tags = 1.189`**, **`max_tags = 2`**, `419 KB` JSON) verified **`262 / 262 (100.0% PASS)`** by `tools/audit_ontology_purity.py` across all `O1..O14` classes (`OzaDa -> [O3, O9]`, `Arogya -> [O13]`, `go -> [O2]`, `manda -> [O10]`, `rAjan -> [O1]`).
   - Caller-supplied specific `ontology_classes` are strictly preserved in `inference.py`.
2. **Frequency-Ranked 32,000-Stem `prat_vocab.json` + Vidyut Lemmatization**:
   - Replaced the legacy alphabetically-truncated 25k stem table with a frequency-ranked `32,000`-stem factored embedding (`Embedding(32000, 192) -> Linear(192, 512)`) + Vidyut Kosha lemmatization & compound uttarapada fallback, slashing OOD `<UNK>` rate from `74.7% -> 2.6%–7.6%`.
3. **Deep Multi-Task DCS + Compound-Component MLM Pretraining (`v6.2`) & `v6` Architecture**:
   - 46-epoch self-supervised pretraining over `600,045` non-OOD classical & Vedic DCS sentences (`0/27` OOD works) + `250k+` real `Case=Cpd` compounds + Mid-Backbone Layer-3 Word-Order Linearity Gate.
   - **3-step Differentiable 2nd-Order Mean-Field Variational Inference (MFVI)** (Sibling + Grandparent message passing, 100% ONNX/WebGPU-safe), **32-d order-gated pairwise Paninian features**, **320-d Biaffine Relation Scorer**, and **11-way Nested Samasa Span Pooling + 4-head Sentence-Wide Cross-Attention**.
4. **Massive Samasa & Real-Sanskrit Gains Over `v5.0` (Dual INT8 ONNX)**:
   - Locked `test` Samasa Full F1: **`74.28% -> 78.23%` (`+3.95%`**, Macro **`83.36%`**)
   - Locked `ood_shloka` Samasa Full F1: **`60.30% -> 65.28%` (`+4.98%`**, Macro **`72.28%`**)
   - Locked `ood_shastra` Samasa Full F1: **`63.71% -> 69.47%` (`+5.76%`**, Macro **`74.37%`**) — **OOD Samasa Avg `+5.38%` (`62.00% -> 67.38%`)**!
   - Locked `test` INT8 LAS: **`78.84%`** (`+0.08%` over `v5.0` `78.76%`, `worst C2 = 70.00%`); `ood_shastra` INT8 LAS: **`56.73%`** (**`+1.35%`** over `v5.0` `55.38%`).
   - Web-INT8 bundle shrunk by **`-16.27 MB`** (Main `125.39 -> 109.12 MB`) and **`-21.77 MB`** (Samasa `62.96 -> 41.19 MB`)!
5. **Universal Zero-Param Paninian Legality Guards (`0.00%` INV Violations)**:
   - Includes `SUTRA:2.3.5` (`ATYANTASAMYOGA_KALA_ADHVA`) Dvikarmaka + O7/O8 guard, `SUTRA:2.3.46` Active V1 Nominative + TUMUN sole-KARTA guard, plus all proven `v4`/`v5` guards.

---

## Locked 7-Split Evaluation Scorecard (`v5.1 / v6.0-rc1` FP32, Dual INT8 & Web-INT8 vs `v5.0`)

| Split | N | `v5.0` INT8 LAS | **`v5.1` FP32 LAS** | **`v5.1` INT8 LAS** | **`v5.1` Web-INT8 LAS** | ΔINT8 LAS | `v5.0` INT8 Samasa | **`v5.1` INT8 Samasa** | `v5.1` INT8 Worst C2 | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.62% | **77.36%** | **77.23%** | **77.21%** | -0.13% | 73.89% | **78.01%** (`83.31%` mac) | **66.03%** | **0.00%** |
| **`test`** | 10,155 | 78.76% | **78.93%** | **78.84%** | **78.78%** | -0.09% | 74.28% | **78.23%** (`83.36%` mac) | **70.00%** | **0.00%** |
| **`ood_shloka`** | 893 | 55.96% | **56.31%** | **55.57%** | **55.54%** | -0.74% | 60.30% | **65.28%** (`72.28%` mac) | **52.38%** | **0.00%** |
| **`ood_shastra`** | 894 | 55.38% | **56.59%** | **56.73%** | **56.47%** | **+0.14%** | 63.71% | **69.47%** (`74.37%` mac) | **46.97%** | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 53.53% | **51.19%** | **50.87%** | **50.75%** | -0.32% | 94.90% | **93.88%** (`93.88%` mac) | 11.54% | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | 97.50%* | **96.71%** | **96.74%** | **96.62%** | **+0.03%** | — | — | **90.67%** | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | — | **96.32%** | **96.19%** | **96.22%** | -0.13% | — | — | **87.94%** | **0.00%** |

*(\*`v5.1` expanded `disjoint_vocab_eval` from 1,200 -> 1,500 sentences with harder `AMB-38` manner-vs-color contrastive pairs, `DVIK`, `TUMUN`, `SATICOP`, `KARMLOT` and added a full 1,500-sentence scrambled mirror; `0%` stem & Dhatu overlap verified.)*

- **`error_tracer.py` on Locked `test.jsonl`**: `acc = 79.17%` (`+0.89%` over `v5.0`'s `78.28%`, `7,805` errors traced).
- **Live Verification Suite (`verify_v5_1_live.py`)**: **`62 / 62 (100.00%)`** identical on BOTH `onnx_int8` and `onnx_web_int8` (all `V51_ISSUE1` ontology & caller-lock, `V51_ISSUE2A` Dvikarmaka `1.4.51` `GAUNA`/`PRADHANA`, `V51_ISSUE2B` Tumun, `V51_ISSUE2C` Manner vs Color minimal pairs, `OzaDa/Arogya`, `AMB-14`, `AMB-35` Hyperbaton V1/V2, `Passive Neuter`, `LIVE-1/2/3/5`, and `LIVE-6` Double Sati-Saptami + Karmani Lot `DROPPED_KARMA` PASS!).

---

## Exported Runtime Artifacts & Latency

| Artifact | Size | CPU Latency (`T=10, K=4`) | Purpose |
|---|---:|---:|---|
| **`paninigraph_70m_int8.onnx`** | **86.73 MB** | **5.78 ms/sent** | Main Vakya graph (MatMul+Gemm+Gather INT8) |
| **`paninigraph_70m_samasa_int8.onnx`** | **22.69 MB** | **0.81 ms/sent** | Companion Samasa CKY graph (INT8) |
| **`paninigraph_70m_web_int8.onnx`** | **109.12 MB** | **5.31 ms/sent** | Browser / WebGPU-safe Main ONNX (MatMul+Gemm INT8) |
| **`paninigraph_70m_samasa_web_int8.onnx`** | **41.19 MB** | **0.82 ms/sent** | Browser / WebGPU-safe Samasa ONNX |
| `paninigraph_70m_fp32.onnx` / `_samasa_fp32.onnx` | `286.91 MB` / `89.48 MB` | `8.92 ms` / `0.80 ms` | Unquantized FP32 ONNX reference |
| `paninigraph_70m_fp16.pt` / `_fp32.pt` | `175.42 MB` / `350.77 MB` | `5.68 ms` GPU BF16 | PyTorch weights |
| **`amarakosha_ontology.json`** | **0.42 MB** | — | `28,044` Primary-Sense Amarakosha SLP1 -> `O1..O14` (`262/262` PASS) |
| `dhatu_vocab.json` / `prat_vocab.json` | `0.05 MB` / `0.86 MB` | — | `2,500` Dhatus + `32,000` frequency-ranked Pratipadikas |

---

## Quickstart & Version Traceability

```python
from inference import PaniniGraphPipeline

# Load PaniniGraph-70M v5.1 / v6.0-rc1 Dual INT8 ONNX + Primary-Sense amarakosha_ontology.json:
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.1")

# Browser / WebGPU-safe INT8 ONNX:
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v5.1")

# Immutable earlier tags remain preserved: v5.0, v5.0-rc1, v4.0, v3.0
```

- **Companion Dataset**: [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v5.1` / `v6.0-rc1`)
- **Specification & Pipeline Repo**: [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`v5.1` / `v6.0-rc1`)
