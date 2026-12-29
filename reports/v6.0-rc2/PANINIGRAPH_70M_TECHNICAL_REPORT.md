# PaniniGraph-70M `v5.1` (`v6.0-rc1`) Technical Report

## 1. Executive Summary
**PaniniGraph-70M `v5.1` (`v6.0-rc1`)** is a `87,666,248`-parameter neuro-symbolic Paninian Sanskrit graph disambiguator exported as Dual INT8 (`86.73 MB` Main + `22.69 MB` Samasa, `5.78 ms/sent` CPU) and Web-safe MatMul+Gemm INT8 (`109.12 MB` Main + `41.19 MB` Samasa, `5.31 ms/sent` CPU) ONNX graphs with **100% unchanged Dual ONNX tensor signatures** (Main: 20 in / 6 out; Samasa: 9 in / 3 out) and **0.00% Paninian invariant violations across all 7 evaluation splits**.

This release fulfills the `v5.1` Primary-Sense Amarakosha ontology (`262/262 = 100.0%` Gate G2 PASS) and decoder legality guard deliverables while shipping the `v6.0-rc1` architectural foundation (32k frequency-ranked vocabulary, 46-epoch Deep Multi-Task DCS + Compound-Component MLM pretraining, 3-step Differentiable 2nd-Order MFVI, Mid-Backbone Layer-3 Word-Order Linearity Gate, 32-d pairwise Paninian features, 320-d relation biaffine scorer, and 11-way Nested Samasa Span Pooling).

## 2. Key Architectural & Data Advances
- **Primary-Sense `amarakosha_ontology.json`**: Rebuilt from `55,899` noisy multi-sense entries (`4–6` tags/stem) to `28,044` primary-sense entries (`avg_tags=1.189`, `max_tags=2`), audited `262/262 (100.0% PASS)` via `tools/audit_ontology_purity.py`.
- **32k Frequency-Ranked Vocabulary + Vidyut Lemmatization**: Factored `Embedding(32000, 192) -> Linear(192, 512)` trained on non-OOD DCS + train + `ud_ufal` (`0/27` OOD works), slashing `<UNK>` rate from `74.7%` down to `2.6%–7.6%` on OOD splits.
- **DCS v6.2 Deep Multi-Task + Compound MLM Pretraining**: 46 total pretraining epochs over `600,045` non-OOD DCS sentences + `250k+` real `Case=Cpd` compounds with anti-cheat sentence-token masking and Mid-Backbone Order-Gate supervision (`prat=5.267`, `dhatu=0.930`, `ord=0.288`, `sam=4.243`).
- **2-Stage Clean Curriculum + 4-Member Pareto Soup (`paninigraph_70m_v6_rc1_soup`)**: Combines Stage-6A clean real-tree foundation (`v6f_base`), Stage-6B clean mix (`v6f_s1` best & Ep 10 EMA), and 1-stage `v6e_s1`, selected strictly on `val + disjoint_vocab_eval` (`0%` peeking at `test`/`ood`).

## 3. Verified 7-Split Results (FP32 / Dual INT8 / Dual Web-INT8)
| Split | N | FP32 LAS | INT8 LAS | Web-INT8 LAS | INT8 Samasa F1 (Macro) | INT8 Worst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 9,326 | 77.36% | 77.23% | 77.21% | 78.01% (83.31%) | 66.03% | 0.0100 | 0.00% |
| `test` | 10,155 | 78.93% | 78.84% | 78.78% | 78.23% (83.36%) | 70.00% | 0.0201 | 0.00% |
| `ood_shloka` | 893 | 56.31% | 55.57% | 55.54% | 65.28% (72.28%) | 52.38% | 0.0169 | 0.00% |
| `ood_shastra` | 894 | 56.59% | 56.73% | 56.47% | 69.47% (74.37%) | 46.97% | 0.0219 | 0.00% |
| `scrambled_multikriya_stress` | 600 | 51.19% | 50.87% | 50.75% | 93.88% (93.88%) | 11.54% | 0.0046 | 0.00% |
| `disjoint_vocab_eval` | 1,500 | 96.71% | 96.74% | 96.62% | — | 90.67% | 0.0022 | 0.00% |
| `disjoint_vocab_eval_scrambled` | 1,500 | 96.32% | 96.19% | 96.22% | — | 87.94% | 0.0023 | 0.00% |

## 4. Transparent Moonshot `v6.0` Gate Tracker & Next Background Iteration
- **PASSING**: G1 (`0.00%` INV viol), G2 (`262/262 = 100.0%` ontology purity), G11 (`86.73 MB <= 90 MB`, `5.78 ms <= 8 ms`, `22.69 MB <= 25 MB` Samasa), G12 (`0/27` OOD, `0` exact & `M<->m` leakage), plus **`62/62 (100.0%)` `verify_v5_1_live.py`** on BOTH `onnx_int8` and `onnx_web_int8` and dynamic `B=4` ONNX FP32 vs PyTorch parity (`max_abs_diff = 3.1e-5`).
- **IMPROVED vs `v5.0` (continuing in background toward `v6.0` GA)**: `test` Samasa (`+3.95%` -> `78.23%`), OOD Samasa avg (`+5.38%` -> `67.38%`), `test` LAS (`78.84%`), `ood_shastra` LAS (`+1.35%` -> `56.73%`), `error_tracer.py` test acc (`78.28% -> 79.17%`).
- **Tracked for `v6.0` GA**: Multi-seed Stage-6B soup (`>=4` diverse seeds) + Samasa-head polish (`--freeze-main-samasa-only`), improving `val` C3 unary accuracy (`96.97% -> 99.5%+` so `val`-fitted `temp_c3` recovers `test ECE <= 0.003`), closing `ood_shloka` INT8 parity (`-0.74% -> <= 0.50%`), and pushing `test/OOD/stress/disjoint` toward the `MOONSHOT_V6_SPEC.txt` north-star gates.
