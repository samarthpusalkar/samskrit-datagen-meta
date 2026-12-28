# PaniniGraph-70M Technical & Scientific Report (`v3.0 -> v4.0 -> v5.0`)

## 1. Executive Summary
`PaniniGraph-70M v5.0` is an **`84,261,653`-parameter** neuro-symbolic Candidate-Graph Transformer paired with a zero-parameter deterministic Ashtadhyayi Constraint Decoder (`INV-01..INV-24`), exported as a drop-in **Dual ONNX bundle** (`83.03 MB` INT8 / `125.39 MB` Web-INT8 Main + `24.49 MB` INT8 / `62.96 MB` Web-INT8 Samasa, `4.26 ms/sent` CPU) alongside **`amarakosha_ontology.json` (`55,899` entries)**.

### Version Evolution (`v3.0 -> v4.0 -> v5.0-rc1 -> v5.0`)

| Dimension | `v3.0` | `v4.0` | `v5.0-rc1` | **`v5.0` Final** |
|---|---:|---:|---:|---:|
| Trainable Parameters | 84,259,925 | 84,260,465 | 84,260,677 | **84,261,653** |
| Max Seq Len / Rel Pos | 36 / ±24 | 36 / ±24 | 64 / ±24 | **64 / ±32** (`LIM-2`) |
| Pairwise Morph-Sem Bias | None | 12-dim | 16-dim | **16-dim** (`REQ-2`) |
| SLP1 `M$->m`, `AN->A` Canon | No | No | Partial | **Unified Train+Infer** (`LIM-2`) |
| Observed Dhatupatha | 1,178 / 2,229 | 2,098 / 2,229 | 2,100 / 2,229 | **2,141 / 2,229 (`96.1%`)** |
| Observed Pratipadikas | ~30,500 | ~32,800 | 32,900 | **47,275** (`LIM-1`) |
| `amarakosha_ontology.json` | — | — | 55,899 (`846 KB`) | **55,899 (`846 KB`)** (`REQ-1`) |
| `test` LAS (FP32 / INT8) | 78.06% / — | 78.95% / 78.92% | 78.61% / 78.54% | **78.72% / 78.76%** (`ECE 0.0012`) |
| `val` LAS (FP32 / INT8) | 76.73% / — | 77.65% / 77.62% | 77.45% / 77.42% | **77.65% / 77.62%** (`worst C2 65.33%`) |
| `scrambled_multikriya_stress` LAS | 48.36% | 52.52% / 52.36% | 53.54% / 53.24% | **53.65% / 53.53%** (**+5.29% vs v3**) |
| `disjoint_vocab_eval` LAS *(Unseen)* | — | 58.27% | 87.55% | **97.45% / 97.50%** (**+39.23% vs v4**) |
| Live Free-Order (`LIVE-1..5`+`REQ-2`) | — | 19/29 | 29/29 | **29/29 (100% INT8 & Web-INT8) + `GAP-V5-A/B`** |
| Paninian `INV-01..INV-24` Violations | 0.00% | 0.00% | 0.00% | **0.00% across all 6 splits (FP32 & INT8)** |

## 2. Anti-Template-Memorization (`LIM-1`) & Purity Engineering
- **Open-Vocabulary Generation (`stage5_build_v5_open_vocab.py`)**: Replaced small hand-coded lists with `OpenVocabVidyutBank` spanning **`17,075` Amarakosha stems × `987` Vidyut-0.4.0-verified Dhatus** grounded in root-specific `selectional_frame` constraints, deterministically split `85%` train vs `15%` locked `disjoint_vocab_eval` (`1,757` unseen stems × `154` unseen Dhatus, **`0` stem overlap & `0` Dhatu overlap**).
- **Independent Read-Only Purity Audit**: Verified `0` exact & `0` `M↔m` anusvara-normalized cross-split leakage across all 7 splits, `0/27` NFKD diacritic-stripped OOD-work contamination (after removing 4 `P3-DHAT4` rows), `0` invalid ontology strings across `2.68M+` subanta candidates, and `0` Paninian invariant violations (`validate_record_invariants`).
- **Zero Teacher Self-Distillation**: Strict exclusion of noisy `v3`/`v4` silver parses on OOD Kavya/Shastra registers.

## 3. Architecture (`LIM-2`), Pairwise Semantic Features (`REQ-2`), & Zero-Param Decoder
- **Pairwise 16-dim Morpho-Semantic Biases**: Extends `v4`'s 12-dim agreement/role tensor with `f12: dst_v2_time_path` (`AMB-14`), `f13: dst_v2_neut_guna` (`AMB-38`), and `f14/f15: Dravya-vs-Guna` directionality (`AMB-35/52`), adding only `+212` params with zero ONNX I/O changes (`REQ-5`).
- **Long-Context Scaling (`LIM-2`)**: Expanded `MAX_TOKS = 64` and `max_rel_pos = 32` (`65` buckets) with smooth center-copy + edge-clamp warm-start across all 4 relative-distance tables (`rel_pos_bias`, `token_rel_pos_bias`, `arc_dist_bias`, `rel_dist_bias` — `218/218` tensors loaded cleanly).
- **Zero-Param Paninian Guards (`PaninianConstraintDecoder`)**:
  1. Passive Neuter V1/V2 syncretism promotion (`KARMANI` + 0 V1 -> promote Neuter V2 -> V1).
  2. `KTVA_LYAP` (`-tvA/-wvA/-DvA`) disambiguation & relation lock.
  3. `TINANTA` vs `V7-SHATRI` zero-verb promotion guard (`paWati`/`gacCati`/`gAyati`).
  4. Non-Kriya oblique Subanta (`V3/V4/V5/V7`) masking from heading V1 nouns when a finite `TINANTA` exists.
  5. Parallel `SUTRA:2.3.5` (`ATYANTASAMYOGA_KALA_ADHVA`) & `SUTRA:2.3.2` (`KRIYA_VISHESHANA`) non-Dvikarmaka V2 disambiguation guards + `2.3.5` ontology legality check.
  6. `GAP-V5-A`: Orphan/double-participle Sati-Saptami (`2.3.37`) low-confidence V7 subject re-attachment (`sidDe -> rAtriBojane: KARTA`).
  7. `GAP-V5-B`: Deterministic Karmani `DROPPED_KARMA` (`SUTRA:2.3.1`, `tat/te/tAni`) Adhyahara in `inference.py`.

## 4. Multi-Seed Training & Pareto Model Soup
Trained 4 diverse `v5` seeds (`v5_s1`, `v5ov_s1`, `v5ov_s2`, `v5ov_s3`) on RTX 5080 BF16 and selected the pure-`v5` 4-member Pareto Model Soup (`w = [0.25 v5_s1, 0.35 v5ov_s2, 0.35 v5ov_s3, 0.05 v5ov_s1]`, `0.0` `v4` weights) strictly on `val` + `disjoint_vocab_eval` (zero peeking at `test` or `ood_*`).

## 5. Dual-INT8 ONNX Export & Fixed Per-AMB Parity Gate (`REQ-4`)
Fixed `stage7_export_onnx.py` to match `stage6_train_paninigraph.evaluate_split()` 1-to-1 per-edge/per-Samasa aggregation. All 6 locked splits passed `0.00%` INV violations and `ΔLAS >= -0.42%` (`test ΔLAS = +0.04%`, `disjoint_vocab_eval ΔLAS = +0.05%`, `ood_shloka ΔLAS = +0.12%`).

## 6. Roadmap for `v5.1+`
1. Open-vocab copular double-participle Sati-Saptami (`[N:V7] + [Kta:V7] + [sati:V7]`) and Karmani Lot/Vidhilin `DROPPED_KARMA` training pairs (`GAP-V5-A/B`).
2. Learner case-agreement typo robustness (`GAP-V5-C` / `panini_deviation` diagnostic).
3. Finer Kridanta/Taddhita/Sanadi suffix representations & multi-sentence discourse context window for cross-sentence pronouns (`LIM-2`).
