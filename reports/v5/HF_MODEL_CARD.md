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

# PaniniGraph-70M `v5.0` — Open-Vocabulary Free-Word-Order Neuro-Symbolic Paninian Sanskrit Graph Disambiguator

**PaniniGraph-70M `v5.0`** (`84,261,653` trainable parameters, 4-member pure-`v5` Pareto Model Soup, **`83.03 MB` INT8 ONNX / `125.39 MB` Web-INT8 ONNX**, **`4.26 ms/sent` CPU**, **`0.00%` Paninian invariant violations**) is a major open-vocabulary, long-context, and semantic-disambiguation upgrade over `v4.0`, implementing **100% of `REQ-1..REQ-5`, `LIM-1`, `LIM-2`, and post-RC1 `GAP-V5-A/B` decoder upgrades**:

### Headline Upgrades in `v5.0`
1. **`LIM-1` Open-Vocabulary Generalization (Zero Template Memorization)**:
   - Eliminated tiny (`<50`-word) synthetic vocab lists; trained on **`17,075` unique Amarakosha stems × `987` Vidyut-0.4.0-verified Dhatus** using real root-specific `selectional_frame`s (`2,141 / 2,229` = **`96.1%` Dhatupatha coverage**, **`47,275` observed Pratipadikas**, **`0/27` NFKD-OOD contamination**, **`0` exact & `M↔m` cross-split leakage**).
   - Verified on the locked **`disjoint_vocab_eval` (`1,200` sentences, `1,757` completely unseen stems × `154` unseen Dhatus, `0%` stem/Dhatu overlap)**: **`97.50%` INT8 LAS** (`+39.23%` over `v4.0`'s `58.27%`, `worst C2 = 96.15%`, `ECE = 0.0029`, `0.00%` INV viol)!
2. **`LIM-2` Structural & Canonicalization Lifts**:
   - Raised **`MAX_TOKS = 36 -> 64`** and **`max_rel_pos = 24 -> 32`** (`65` relative distance buckets `[-32..+32]`) for long classical Shastra & Kavya sentences within the `55M–85M` parameter budget (`84.26M`).
   - Unified SLP1 input canonicalization (`M$ -> m`, `AN -> A`) in both training/eval featurization and `inference.py`.
3. **`REQ-1` Stage-1 Amarakosha Ontology Lookup (`amarakosha_ontology.json`)**:
   - Bundled **`55,899` Stage-1 Amarakosha-grounded SLP1 Pratipadikas** mapped to `O1..O14` integer indices (`846 KB` JSON, `~180 KB` gzipped, canonically grounded for `O7_TIME_KALA`, `O8_PATH_ADHVA`, and `O10_QUALITY_GUNA` — e.g., `mAsa:[6]`, `kroSa:[7,13]`, `vIra:[10,12,0,4,9]`, `rAma:[0,1,12]`).
4. **`REQ-2` + Post-RC1 `GAP-V5-A/B` Semantic & Decoder Fixes**:
   - **16-dim Pairwise Morpho-Semantic Attention Bias** (`f12: dst_v2_time_path`, `f13: dst_v2_neut_guna`, `f14/f15: Dravya-vs-Guna directionality`) + zero-param Paninian guards for `AMB-14` (`SUTRA:2.3.5`), `AMB-38` (`SUTRA:2.3.2`), `AMB-35/52`, Passive Neuter V1/V2 syncretism, `KTVA_LYAP` (`-tvA/-wvA/-DvA`), `TINANTA` vs `V7-SHATRI`, Split/Double Sati-Saptami (`2.3.37`, `GAP-V5-A`), and Karmani `DROPPED_KARMA` (`2.3.1`, `GAP-V5-B`).
   - **`29 / 29 (100.0%)`** on `LIVE-1..5` + `REQ-2a/b/c/d` (canonical & scrambled) on BOTH `onnx_int8` AND `onnx_web_int8`, plus `GAP-V5-A` verified (`sidDe -> rAtriBojane: KARTA`).
5. **`REQ-4` Fixed INT8 Per-AMB Parity Gate & `REQ-5` Identical Dual ONNX Signatures**:
   - Exact 1-to-1 per-edge/per-Samasa aggregation between FP32 and Dual INT8 ONNX (`|ΔLAS| <= 0.42%`, `|Δworst_C2_AMB| <= 0.31%` on `val`/`test`/`ood_shastra`/`stress`/`disjoint`).
   - **100% unchanged Dual ONNX signatures** (Main: 20 inputs / 6 outputs; Samasa: 9 inputs / 3 outputs) across `*_int8.onnx` and `*_web_int8.onnx`.

---

## Locked 6-Split Evaluation Scorecard (`v5.0` FP32 & Dual INT8 ONNX vs `v4.0` & `v3.0`)

| Split | N | `v3.0` FP32 LAS | `v4.0` FP32 LAS | **`v5.0` FP32 LAS** | **`v5.0` INT8 LAS** | ΔINT8 LAS | `v5.0` INT8 Samasa | `v5.0` INT8 Worst C2 | `v5.0` INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 76.73% | 77.65% | **77.65%** | **77.62%** | -0.03% | 73.89% (`80.55%` macro) | **65.33%** | 0.0028 | **0.00%** |
| **`test`** | 10,155 | 78.06% | 78.95% | **78.72%** | **78.76%** | **+0.04%** | 74.28% (`80.21%` macro) | **68.08%** | **0.0012** | **0.00%** |
| **`ood_shloka`** | 893 | 55.43% | 56.49% | **55.84%** | **55.96%** | **+0.12%** | 60.30% (`67.72%` macro) | **47.62%** | 0.0181 | **0.00%** |
| **`ood_shastra`** | 894 | 55.83% | 56.27% | **55.80%** | **55.38%** | -0.42% | 63.71% (`69.04%` macro) | **48.85%** | 0.0195 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 48.36% | 52.52% | **53.65%** | **53.53%** | -0.12% | **94.90%** | 15.38% | **0.0023** | **0.00%** |
| **`disjoint_vocab_eval`** *(NEW `LIM-1`)* | 1,200 | — | 58.27% | **97.45%** | **97.50%** | **+0.05%** | — | **96.15%** | **0.0029** | **0.00%** |

- **Class-III Calibration**: `100.0%` Top-2 recall across all splits; `test ECE = 0.0012` (nearly 2× tighter than `v4.0`'s `0.0023`).
- **`error_tracer.py` on Locked `test.jsonl`**: `acc=78.28%` across all tokens/edges/Samasas (`8,141` errors traced to Paninian slices).

---

## Exported Runtime Artifacts & Latency

| Artifact | Size | CPU Latency (T=10, K=4) | Purpose |
|---|---:|---:|---|
| **`paninigraph_70m_int8.onnx`** | **83.03 MB** | **4.26 ms/sent** | Main Vakya graph (MatMul+Gemm+Gather INT8) |
| **`paninigraph_70m_samasa_int8.onnx`** | **24.49 MB** | **0.58 ms/sent** | Companion Samasa CKY graph (INT8) |
| **`paninigraph_70m_web_int8.onnx`** | **125.39 MB** | **4.21 ms/sent** | Browser / WebGPU-safe Main ONNX (MatMul+Gemm INT8) |
| **`paninigraph_70m_samasa_web_int8.onnx`** | **62.96 MB** | **0.56 ms/sent** | Browser / WebGPU-safe Samasa ONNX |
| `paninigraph_70m_fp32.onnx` / `_samasa_fp32.onnx` | `292.08 MB` / `96.81 MB` | `7.50 ms` / `0.60 ms` | Unquantized FP32 ONNX reference |
| `paninigraph_70m_fp16.pt` / `_fp32.pt` | `168.59 MB` / `337.13 MB` | `3.44 ms` GPU BF16 | PyTorch weights |
| **`amarakosha_ontology.json`** | **0.87 MB** | — | `55,899` Stage-1 Amarakosha SLP1 -> `O1..O14` lookup (`REQ-1`) |
| `dhatu_vocab.json` / `prat_vocab.json` | `0.05 MB` / `0.67 MB` | — | Canonical Dhatu & Pratipadika vocabularies |

---

## Quickstart & Version Traceability

```python
from inference import PaniniGraphPipeline

# Load latest PaniniGraph-70M v5.0 Dual INT8 ONNX + amarakosha_ontology.json:
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.0")

# Browser / WebGPU-safe INT8 ONNX:
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v5.0")

# Immutable rollback to earlier releases:
pipe_v5rc1 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.0-rc1")
pipe_v4    = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v4.0")
pipe_v3    = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v3.0")
```

- **Companion Dataset**: [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`199,134` Vakya graphs across 7 locked splits including `disjoint_vocab_eval`, full purity & provenance audit)
- **Specification & Pipeline Repo**: [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`v5.0`)
