# PaniniGraph v7.6 Technical Report — Exhaustive Ashtadhyayi Sutra Coverage, Open-Vocabulary Generalization & Zero-Patch Architecture

- **Release Tag:** `v7.6` (Date: `2026-12-31`)
- **Primary Issues Resolved:** `ISSUE-0006` (`FIXED_AI_PENDING_WEB_PORT`) + `ISSUE-0005 #5` (`mAm ekam` Gita 18.66a -> **`6/6` raw + pure-semantic exact**)
- **Contract:** **100% unchanged** (`27,150,755` params, exact **28-in / 6-out** ONNX signature, 12-class `MOD_REL_LABELS`, exact **37-op** WASM/WebGPU-safe op set, **`0` `DequantizeLinear`**, bitwise **`0.00e+00`** permutation invariance).
- **Headline Breakthrough:** Replacing all 30 legacy low-entropy micro-list memorization loops in `pipeline/stage5_build_v7_tuples.py` with open-vocabulary Vidyut + Amarakosha + Kosha samplers (passing `tools/audit_v7_sutra_training_coverage.py --strict` with `exit 0`: **`33/33`** H1 roles, **`11/11`** H2 rels, **`29/29`** canonical Ashtadhyayi sutra blocks, `0` micro-list violations, `0` contradictory supervision blocks) pushed locked Val Composite to a new all-time high (**`81.196`**, `+0.653` over `v7.5.1`), achieved **`100.0% / 100.0%`** 13-Family RAW & **`204/204 (100.0%)`** 204-Perm RAW identically across FP32, INT8, and Web-INT8 (**`0.0 pp`** divergence), scored **`14/14` (`99.03%` overall)** on the held-out Ashtadhyayi Sutra Coverage Audit, and delivered **`16/16` (`100.0%`) Exact Match PASS** (`LAS = 1.0000`, `vidyut_exact = True`) across ALL gold `.ssl` fixtures (`ISSUE-0001..0006`, including 100% pure-semantic forward-recompiled `ISSUE-0006_gold.ssl` & enclitic `te`) + Valmiki Ramayana 1.1.3 (`vidyut_exact = True`).

---

## 1. Architectural & Training Generalization Upgrades (`ISSUE-0006`)

1. **Strict AST Sutra Coverage Gate (`tools/audit_v7_sutra_training_coverage.py --strict` -> `PASS`, exit `0`):**
   - **Open-Vocabulary Sampling Pools (`pipeline/stage5_build_v7_tuples.py`):** Replaced all 30 legacy low-entropy micro-list loops (`100x–1,800x` duplication) with open-vocabulary pools dynamically drawn from `amarakosha_ontology.json` (`28,305` stems) and `v7_kosha_fixed_linga.json` (`76,507` stems), strictly excluding `paninian_sutra_bank_v76.py`'s `POOLS["eval"]` stems (`<= 8.0x` max duplicate amplification ratio everywhere).
   - **Zero-Variance & Contradictory Supervision Cleanup:** Eliminated the `1,200x` single-pair `(aDikAraH, te V6)` loop (which suppressed `1.4.33` `V4` enclitic `te`), the `1,200x` Ramayana 1.1.3 literal loop, the `1,800x` Gita 6.5 literal loop, and the `V75_VIDHEYA_KARMA_SCENES` contradictory symmetric `eka` supervision (replaced with clean pronoun exclusivity `(pronoun, eka_m)=1.0` vs `(vidheya_n, eka_n)=0.0`).
   - **Exhaustive `33/33` H1 Roles, `11/11` H2 Rels, & `29/29` Canonical Sutra Blocks:** Added Section 17B open-vocabulary generators covering all 14 previously zero-bank `H1_VALID_ROLES`, both zero-bank `MOD_REL_LABELS` (`VIDHEYA_VISHESHANA`, `SAMANADHIKARANA_SHARED_ENTITY`), and all 29 Ashtadhyayi blocks in `registries/ashtadhyayi_sutra_coverage.yaml`, plus `5,600` balanced sutra training graphs (`400/block` across all 14 blocks in `v7_6_sutra_train_manifest.json`).

2. **Six Structural Generalization Fixes (Zero Sentence-Specific Whitelists):**
   - **Gap 1 — Stage-1 Multi-Gender Shadow Lattice + Pronoun Exclusivity (`pipeline/v7_factorizer_solver.py`):** Removed the intra-Neuter `V1-vs-V2` bonus inflation over `M.2.1` and emitted shadow `M.2.1` + `N.2.1` candidates for `-am` Trilinga/Sarvanama modifiers when both non-neuter and neuter `V2.SG` heads coexist, allowing Head 2 to directly score `(mAm/tam, ekam_m)` vs `(SaraRam/mitram, ekam_n)`.
   - **Gap 2 — Exhaustive Upasarga-Conditioned Valency (`pipeline/panini_engine.py`, `pipeline/v7_factorizer_solver.py`):** Added `1.4.38` (*krudhadruhor upasrstayoh karma*) alongside `1.4.43` (`div`), `1.4.46–48`, and `1.4.52–53` in `compute_effective_karmakatva`, plus `is_dvik_karmani` mutual exclusivity between `KARMA` and `PRADHANA_KARMA`/`GAUNA_KARMA`.
   - **Gap 3 — Universal Kosha-Driven `2.2.24` vs `2.4.26` Bahuvrihi Theorem & Copula `ca` Coordination (`pipeline/export_kosha_fixed_linga.py`, `pipeline/v7_node_featurizer.py`, `pipeline/v7_factorizer_solver.py`):** Replaced static Bahuvrihi tail whitelists with `v7_kosha_fixed_linga.json` (`76,507` fixed-gender Kosha stems) applying the contrapositive of `2.4.26` (*paravalliNgaM dvandvatatpuruzayoH*) universally, and prevented interrogative/personal pronoun subjects (`kaH`, `saH`, `tvam`, `aham`) from coordinating as co-subjects with descriptive `V1` epithets under `[asti]` + `ca`.
   - **Gap 4 — Nominalized `krt_lyut` (`2.3.65/2.3.66`) Outer-Clause Argument + Enclitic `8.1.20–23` `V4 vs V6` (`tools/vakyagraph_dsl.py`, `tools/vakya_ai_bridge.py`, `pipeline/v7_factorizer_solver.py`):** Enabled `krt_lyut` `kriya.sub` nodes to serve as `@abhihita KARTA` of outer finite verbs (`svadate`/`rocate`) while governing inner `V6 KARMA` (`2.3.66`) and `V3 KARTA` (`2.3.18`), with enclitic `te`/`me` resolving cleanly to `1.4.33` `V4 SAMPRADANA`.
   - **Gap 5 — Saptami & Trtiya Semantic Subtypes (`2.3.36` *nimitta*, `2.3.41` *nirdharana*, `2.3.6` *apavarga*, `2.3.19` *sahayukta* + `3.4.72` active `kta`, `2.3.20` *angavikara*, `2.3.21` *itthambhuta*, `2.3.23` *hetau*):** Full training, solver, DSL, and recompiler support (including `2.3.41` Nirdharana Saptami vs Shashthi and `1.3.78` Parasmaipada default ordering in `tools/vakya_ai_bridge.py`).
   - **Gap 6 — Multi-Clause Mahavakya & Contrastive `na + V1` Verb Ellipsis (*Anushanga*) + OOV `-am` Dual-Gender Contract (`tools/vakya_ai_bridge.py`, `pipeline/v7_factorizer_solver.py`):** Synthesizes `virtual: anushanga` (`ext:samuccaya`) for `X V_fin, na Y [V_fin]` contrastive negation (`DarmaH eva varDate na aDarmaH`), preserves `Lot`/`VidhiLin` multi-clause coordination, and guarantees dual `M.2.1` + `N.1.1/N.2.1` candidates for unseen OOV `-am` tokens.

---

## 2. Multi-Seed Training, Soup (`n_47_35_18`), & Hybrid ONNX Quantization

- **Training Recipe (`pipeline/stage6_train_v7.py`):** Warm-started 3 diverse seeds (`42`, `137`, `2026`) from `paninigraph_v7_5_1_release/checkpoint_best.pt` on the strict-audited banks (`H1=1,570,456`, `H2=558,433`, `H3=16,400`, untouched locked corpus `2.23M/853k/123k` & locked val splits) for `4` epochs (`900` steps/epoch) with annealed `<UNK>` stem word-dropout (`0.22 -> 0.12`) and frozen `v7.5.1` teacher distillation (`w_h1=0.06`).
- **Winning Soup (`pipeline/soup_v7_6_release.py`):** Uniform 3-checkpoint soup **`n_47_35_18`** (`0.47 s3_ema + 0.35 s2_ep3_ema + 0.18 s3_best`) achieves a new all-time record Val Composite **`81.196`** (`H1=81.48%`, `H1_AUC=91.36%`, `H1_role=87.52%`, `H2_att=87.40%`, `H2_rel=87.01%`, `H3_top1=71.18%`).
- **Hybrid ONNX Quantization (`pipeline/stage7_export_v7_onnx.py`):**
  - **`paninigraph_v7_yogyata_int8.onnx` (`34.70 MB <= 35 MB`):** FP16 Gather (`e_prat`, `e_dhatu`) + group-16 W8A32 on H3 layers + group-32 W8A32 on encoder/H1/H2; **`37` unique ops, `0` `DequantizeLinear`**, **`0.710 ms / 1.626 ms`** CPU (1K/3K), **`0.00e+00`** perm diff, **`0.293% <= 0.30%`** max drift across ALL 35/35 locked 7-split metrics!
  - **`paninigraph_v7_yogyata_web_int8.onnx` (`44.97 MB <= 45 MB`):** FP16 Gather + FP16 `arg_blocks.0` / `kriya_blocks.1` / all 4 H3 layers + group-16 W8A32 on `kriya_blocks.0` / `h1_in_proj`; **`37` unique ops, `0` `DequantizeLinear`**, **`0.688 ms / 1.608 ms`** CPU (1K/3K), **`0.00e+00`** perm diff, **`0.134% < 0.15%`** max drift across ALL 35/35 locked 7-split metrics (`7/7` H3 `0.00%` drift)!

---

## 3. Comprehensive Ship-Gate Scorecard (`v7.5.1` vs `v7.6`)

| Metric / Ship Gate | `v7.5.1` | **`v7.6` INT8 (`34.70 MB`)** | **`v7.6` Web-INT8 (`44.97 MB`)** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **AST Sutra Coverage Gate (`--strict`)** | FAIL (`14` starved, `17` missing, `30` loops) | **`PASS` (`33/33` H1, `11/11` H2, `29/29` blocks, `0` viol)** | **`PASS`** | **PASS** |
| **14-Block Ashtadhyayi Sutra Audit (`>=95%`)** | — | **`14/14 PASS` (`99.03%`, min `96.43%`, 9/14 at `100%`)** | **`14/14 PASS` (`99.03%`, identical)** | **PASS** |
| **Val Composite (`best_val_metrics.json`)** | `80.543` | **`81.196` (`+0.653` all-time record)** | **`81.196`** | **PASS** |
| **13-Family RAW (canon / scram, 130 tests)** | `97.9% / 97.6%` | **`100.0% / 100.0%` (`130/130`, `PV=0`)** | **`100.0% / 100.0%` (`0.0 pp` diff)** | **PASS** |
| **204-Perm RAW / FULL / AI-Degraded** | `192/204` / `204/204` / `0` | **`204/204 (100.0%)` RAW / `204/204` FULL / `0`** | **`204/204 (100.0%)` RAW / `204/204` FULL / `0`** | **PASS** |
| **Unseen Ashtadhyayi + 5-Kriya (52 tests)** | `52/52` (`49/52` RAW) | **`52/52 (100.0%)` FULL (`49/52` RAW)** | **`52/52 (100.0%)` FULL (`49/52` RAW)** | **PASS** |
| **Blind OOV + Adversarial (42 tests)** | `42/42` (`0/300` cycles) | **`42/42 (100.0%)` (`0/300` DAG cycles)** | **`42/42 (100.0%)` (`0/300` DAG cycles)** | **PASS** |
| **`Gate V7.5-OOV` (`30%` `<UNK>` ONNX drop)** | `0.579%` / `0.560%` | **`1.159% < 1.50%`** (`H1:-0.22%, H2:0.16%, H3:1.16%`) | **`1.304% < 1.50%`** (`H1:-0.22%, H2:0.20%, H3:1.30%`) | **PASS** |
| **`disjoint_vocab_eval` PipeLAS (Canon vs Scram)** | `90.18%` (`0.00%`) | **`90.35%` vs `90.35%` (`0.0000%` drop)** | **`90.35%` vs `90.35%` (`0.0000%` drop)** | **PASS** |
| **Locked 7-Split Parity (35/35 metrics)** | `0.293%` / `0.066%` | **`0.293% <= 0.30%`** (35/35) | **`0.134% < 0.15%`** (35/35, 7/7 H3 `0.00%`) | **PASS** |
| **Gold `.ssl` Regression (`ISSUE-0001..0006`)** | `9/10` (`#5` open) | **`16/16 EXACT PASS` (`LAS=1.0000`, `rc_exact=True`)** | **`16/16 EXACT PASS` (`LAS=1.0000`, `rc_exact=True`)** | **PASS** |
| **Ramayana 1.1.3 Single-Vakya Mahavakya** | `1v, 20n, 20e` | **`1v, 20n, 20e, 4 ext:samuccaya, vidyut_exact=True`** | **`1v, 20n, 20e, 4 ext:samuccaya, vidyut_exact=True`** | **PASS** |
| **Ontology Purity / DSL Unit Tests** | `403/403` / `13/13` | **`403/403 (100%)` / `14/14 OK`** | **`403/403 (100%)` / `14/14 OK`** | **PASS** |
| **CPU Latency (1K / 3K) & Perm Diff** | `0.710 / 1.651 ms` | **`0.710 / 1.626 ms` / `0.00e+00`** | **`0.688 / 1.608 ms` / `0.00e+00`** | **PASS** |

---

## 4. Per-Block Held-Out Ashtadhyayi Sutra Coverage Audit (`v7_6_sutra_coverage_audit.json`)

Every block has `400` open-vocabulary training graphs (`5,600` total) and `24` lexically-disjoint held-out evaluation graphs (`336` total, `0` stem overlap with `POOLS["eval"]`). Both `onnx_int8` and `onnx_web_int8` achieve **identical** scores across all 14 blocks (`99.03%` overall):

| Block ID | Sutra Scope | Train Graphs | Eval Graphs | Matched / Gold Edges | Held-Out LAS (`INT8` = `Web-INT8`) | Status |
|---|---|---:|---:|---:|---:|:---:|
| `B01_EKASHESHA_DUAL` | `1.2.64–1.2.73` Ekashesha & dual chains | 400 | 24 | `72 / 72` | **`100.00%`** | PASS |
| `B02_PADA_ATMANEPADA_ARSHA` | `1.3.12–1.3.78` & `3.1.85` Pada / Arsha | 400 | 24 | `48 / 48` | **`100.00%`** | PASS |
| `B03_APADANA_ALL8` | `1.4.24–1.4.31` All 8 Apadana + `V5/V6` | 400 | 24 | `47 / 48` | **`97.92%`** | PASS |
| `B04_SAMPRADANA_AND_1_4_38` | `1.4.32–1.4.41` Sampradana + `1.4.38` flip | 400 | 24 | `53 / 53` | **`100.00%`** | PASS |
| `B05_KARANA_DIV_PARIKRAYANA` | `1.4.42–1.4.44` Karana, `div` dual, parikrayana | 400 | 24 | `56 / 56` | **`100.00%`** | PASS |
| `B06_ADHIKARANA_AND_1_4_46_48` | `1.4.45–1.4.48` Adhikarana + `1.4.46–48` flip | 400 | 24 | `48 / 48` | **`100.00%`** | PASS |
| `B07_KARMA_DVIKARMAKA_NIC` | `1.4.49–1.4.55` 16 Dvikarmaka (K/P) & `Ric` | 400 | 24 | `66 / 68` | **`97.06%`** | PASS |
| `B08_SAMASA_AND_2_2_24_BAHU` | `2.1.4–2.4.26` Samasas & Kosha `2.2.24` Bahuvrihi | 400 | 24 | `81 / 84` | **`96.43%`** | PASS |
| `B09_UPAPADA_APAVARGA_TRTIYA` | `2.3.2–2.3.35` Upapada, Apavarga, Angavikara, Hetu | 400 | 24 | `62 / 64` | **`96.88%`** | PASS |
| `B10_SAPTAMI_NIMITTA_SATI_SAMB` | `2.3.36–2.3.47` Nimitta, Sati, Anadara, Nirdharana, Samb. | 400 | 24 | `72 / 73` | **`98.63%`** | PASS |
| `B11_SHASHTHI_2_3_65_66_LYUT` | `2.3.50–2.3.73` Shesha, `2.3.65/66` Lyut (`V6+V3`), `2.3.71` | 400 | 24 | `78 / 78` | **`100.00%`** | PASS |
| `B12_KRIDANTA_KRTYA_LUN_SHAH` | `3.1.26–3.4.72` & `7.1.36–7.2.3` Krtyas, `kta`, `Lun`, `-SaH` | 400 | 24 | `68 / 68` | **`100.00%`** | PASS |
| `B13_CONSONANT_SARVANAMA_ENCLITIC` | `6.4.8–7.1.75` & `8.1.20–23` Enclitics & pronoun excl. | 400 | 24 | `66 / 66` | **`100.00%`** | PASS |
| `B14_MAHAVAKYA_ELLIPSIS` | Multi-clause Mahavakya, Lot/VidhiLin & `na` Anushanga | 400 | 24 | `102 / 102` | **`100.00%`** | PASS |
| **TOTAL (14 / 14 PASS)** | **Exhaustive Ashtadhyayi Sutra Matrix** | **5,600** | **336** | **`919 / 928`** | **`99.03%`** | **PASS** |
