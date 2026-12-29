# PaniniGraph v7.0 Technical Report — Pure Order-Invariant Paninian Yogyata Scorer

**Release Tag:** `v7.0` (with pre-release tag `v7.0-rc1`)  
**Date:** 2026-12-29  
**Model Repo (Parallel v7 Files; v6.0 100% Untouched):** [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M)  
**Dataset Repo (Parallel v7 Tuples; v6.0 Splits 100% Untouched):** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya)  
**Specification & Code Repo:** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta)  
**Locked ONNX Contract:** [`V7_DESIGN_CONFIRMATION.md`](../../V7_DESIGN_CONFIRMATION.md)

---

## 1. Executive Summary

**PaniniGraph v7.0** implements the architectural inversion specified in [`V7_ARCHITECTURE_SPEC.txt`](../../V7_ARCHITECTURE_SPEC.txt): replacing the v6 monolithic sequential sentence-to-graph transformer (`87.67M` params, `91.71 MB` INT8) with a compact, **mathematically order-invariant Paninian Yogyata (semantic plausibility) & Sub-Clause Coherence scorer (`27,150,755` params, `31.27 MB` INT8 ONNX, `44.52 MB` Web-INT8 ONNX)** operating strictly inside the deterministic Paninian Factorizer & Global Akanksha Solver loop.

### Headline Verified Results (`paninigraph_v7_yogyata_int8.onnx` & `paninigraph_v7_yogyata_web_int8.onnx`)

| Metric / Ship Gate | Target (`V7_ARCHITECTURE_SPEC`) | `v7.0` FP32 ONNX | **`v7.0` INT8 ONNX** | **`v7.0` Web-INT8 ONNX** | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GATE V7-1: Bitwise ONNX Permutation Diff** | `0.000` (exact) | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **PASS** |
| **GATE V7-1: `disjoint_vocab_eval` Canon vs Scram Drop** | `0.0%` | **`0.0000%`** | **`0.0000%`** (`88.96%` vs `88.96%`, `0.0%` on H1/H2/H3) | **`0.0000%`** | **PASS** |
| **GATE V7-1: 13-Family Permutation Violations (`PermViol`)** | `0` | **`0`** | **`0`** | **`0`** | **PASS** |
| **GATE V7-2..6: 13-Family Unmasked Stress (130 tests)** | `>= 90%` FULL | `93.1%` RAW / **`100.0%`** FULL | **`93.1%` RAW / `100.0%` FULL** | **`93.1%` RAW / `100.0%` FULL** | **PASS** |
| **GATE V7-6: 204-Permutation Live Regression Suite** | `>= 99%` FULL, `0` AI-Degraded | `88.2%` RAW / **`100.0%`** FULL | **`204/204 (100.0%)` FULL** (`0` AI-Deg) | **`204/204 (100.0%)` FULL** (`0` AI-Deg) | **PASS** |
| **Blind 4-Kriya OOV & Edge-Case Suite (5 tests)** | `5/5` + `perm_eq=True` | — | **`5 / 5 (100%)`** (`perm_eq=True`) | **`5 / 5 (100%)`** (`perm_eq=True`) | **PASS** |
| **DAG Acyclicity Audit (800 real OOD/stress/disjoint sents)** | `0` cycles | — | **`0 / 800`** cycles | — | **PASS** |
| **GATE V7-6: Compact INT8 / Web-INT8 Size** | `<= 35 MB` / `<= 45 MB` | `108.74 MB` | **`31.27 MB`** | **`44.52 MB`** | **PASS** |
| **GATE V7-6: CPU Latency (1-Kriya / 10-word 3-Kriya)** | `< 3.0 ms` (3-Kriya) | `0.723 / 1.638 ms` | **`0.530 / 1.062 ms`** | **`0.534 / 1.065 ms`** | **PASS** |
| **GATE V7-6: Val Parity Drift (`H1..H3` max abs)** | `<= 0.30%` | baseline | **`0.145%`** (`<= 0.30%`) | **`0.160%`** (`<= 0.30%`) | **PASS** |
| **GATE V7-6: Locked 7-Split `H1` / `H2` Parity Drift** | `<= 0.30%` | baseline | `H1 <= 0.223%` / `H2 <= 0.280%` | `H1 <= 0.454%`* / `H2 <= 0.280%` | See Sec 5 |
| **Version Isolation (`v6.0` Untouched)** | `paninigraph_70m_*` & tags intact | — | **100% Parallel `paninigraph_v7_*`** | **100% Parallel `paninigraph_v7_*`** | **PASS** |

---

## 2. Architecture & Mathematical Order Invariance (`PaniniGraphV7`)

Implemented in [`pipeline/paninigraph_v7_model.py`](../../pipeline/paninigraph_v7_model.py) and [`pipeline/v7_node_featurizer.py`](../../pipeline/v7_node_featurizer.py), with exact ONNX contract locked in [`V7_DESIGN_CONFIRMATION.md`](../../V7_DESIGN_CONFIRMATION.md):

1. **Zero Positional Priors Anywhere:**
   - **ZERO** token indices, **ZERO** sinusoidal/RoPE/relative-position embeddings, **ZERO** adjacent-window convolutions, and **ZERO** causal or sequential RNN/LSTM layers.
   - Before ONNX execution, Stage 1 sorts nodes by a strictly position-free canonical key covering all 16 node feature fields (`canonical_node_sort_key`), and even on **unsorted random node permutations**, the model's `max + min` commutative Bag-of-Kriyas context pooling achieves **`0.00e+00`** bitwise difference across all 5 scoring outputs.
2. **Parameter Budget (`27,150,755` total trainable parameters):**
   - Lexical embeddings (`E_lex`, `d_lex=128`, SVD warm-started from `v6` DCS MLM embeddings): `4,422,144` params (`2,500` Dhatus, `32,000` Pratipadikas, `25` Upasargas, `8` Sanadis, `128`-vocab / `48`-d SLP1 CharCNN, `14`-bit Primary-Sense Amarakosha ontology `O1..O14`, plus full Kridanta voice/transitivity/abhihita and Panini `2.4.26` compound Uttarapada tail grounding with learned gating).
   - Non-embedding scorer heads (`d_node=384`, `d_trunk=448`, `d_ff_trunk=1024`): `22,728,611` params.
3. **Three Pure-Semantic Scoring Heads (Single 28-Input / 6-Output ONNX Graph):**
   - **Head 1 (`yogyata_kriya_arg`):** Scores candidate `(Kriya, Arg, Role)` triples -> scalar `h1_yogyata_logit [P1]` + 44-class `h1_role_logits [P1, 44]`.
   - **Head 2 (`samarthya_mod_pair`):** Scores candidate `(Head, Modifier, CompatFlags)` pairs conditioned on a commutative `max + min` Bag-of-Kriyas context summary (to distinguish true nominal adjectives from adverbial/predicate complements) -> `h2_attach_logit [P2]` + 12-class `h2_mod_rel_logits [P2, 12]` (`MOD_REL_LABELS`: `NO_LINK`, `VISHESHANA_ATTRIBUTIVE`, `VIDHEYA_VISHESHANA`, `APPOSITION`, `SAMANADHIKARANA_SHARED_ENTITY`, `SHESHA_SHASHTHI_SVASVAMI`, `SHESHA_SHASHTHI_AVAYAVA`, `SHESHA_SHASHTHI_JANYAJANAKA`, `SHESHA_SHASHTHI_VIKARA`, `SHESHA_SHASHTHI_OTHER`, `KARMA_2_3_65`, `KARTA_2_3_65`).
   - **Head 3 (`subclause_reranker`):** 4-layer Set-Transformer (`2` within-clause + `2` cross-clause `SetAttentionBlock` layers, zero positional encodings) scoring top-`C` candidate global sub-clause partitions `(Kriya, Arg, Role)` -> `h3_coherence_logits [C]` (default Pass 2 blend `lambda_h3 = 0.85`).
4. **Companion Samasa CKY Scorer:** Reuses the existing `v6.0` `paninigraph_70m_samasa_int8.onnx` (`22.81 MB`) / `_web_int8.onnx` (`41.31 MB`) unchanged.

---

## 3. Training Data & Contrastive Corpus Construction (`stage5_build_v7_tuples.py`)

Generated on `192.168.29.4` from the `v6` leak-free gold corpus + authentic non-OOD DCS Pillar-3 sentences + open-vocabulary Paninian semantic contrastive banks (`reports/v7.0/v7_dataset_manifest.json`):

- **Leakage & OOD Barrier:** `27 / 27` OOD literary works excluded; **`0` exact and `0` `M↔m` overlap** against all locked eval splits.
- **Head 1 (`yogyata_kriya_arg`):** `2,408,681` training pairs (`896,643` positives from `273k` gold trees + `103,728` authentic non-OOD DCS 1-Kriya sentences) + `566,767` open-vocab Paninian contrastive bank pairs; `53,296` validation pairs.
- **Head 2 (`samarthya_mod_pair`):** `916,596` training pairs (`202,313` positives) + `86,876` contrastive bank pairs covering 5-way Shashthi (`J`), polysemous Adj/Adv/Noun (`B`), Visheshana-Kridanta (`F`), and true adjectives inside multi-Kriya clauses (`G`); `24,941` validation pairs.
- **Head 3 (`subclause_reranker`):** `109,257` multi-Kriya partition examples (`59,670` real multi-Kriya trees + `49,587` compositional 2/3-Kriya & Same-Verb 2-Kriya partitions) + `4,500` contrastive bank partitions; `1,382` validation examples.
- **Training Recipe (`paninigraph_v7_s5`):** 8 epochs on RTX 5080 (BF16, 6.1 min total), balanced corpus + contrastive bank mini-batch sampling (`bank_ratio=0.24`), AdamW (`wd=0.025`, `dropout=0.18`), EMA decay `0.999`, validation temperature calibration. Best validation composite `79.60` (`H1_acc=78.93%`, `AUC=89.63%`, `H1_role=86.38%`, `H2_att=87.52%`, `H2_rel=87.10%`, `H3_top1=68.96%`).

---

## 4. Unmasked 13-Family Stress Audit & 204-Permutation Regression Suite

Evaluated via [`pipeline/verify_v7_13family.py`](../../pipeline/verify_v7_13family.py) in BOTH **RAW neural mode** (`v7-RAW`: zero symbolic tie-breaks, zero Head-3 rerank, pure Head 1/2 argmax) and **FULL factorized mode** (`v7-FULL`: Stage 1 Factorizer + Global Akanksha Beam Solver + Pass 2 Head-3 Reranker). Results are **100% identical across FP32, INT8, and Web-INT8 ONNX** (`reports/v7.0/v7_13family_{fp32,int8,web_int8}.json`):

| Family | Tests (`N`) | `v7-RAW` (Pure Neural) | **`v7-FULL` (Factorized)** | Canonical (`FULL`) | Scrambled (`FULL`) | Ship Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. 0-Tinanta Multi-Kriya** | 12 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-2 >= 95%` **PASS** |
| **B. Polysemous Adj/Adv/Noun** | 15 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-4 >= 90%` **PASS** |
| **C. Same-Verb 2-Kriya** | 9 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-3 >= 85%` **PASS** |
| **D. 3-Kriya Complex** | 9 | `66.7%` | **`100.0%`** | `100.0%` | `100.0%` | `V7-3 >= 85%` **PASS** |
| **E. Passive V3 / Hetu / Upapada** | 15 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | **PASS** |
| **F. Visheshana-Krdanta** | 9 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | **PASS** |
| **G. True Adj Inside 2-Kriya** | 6 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-4 >= 90%` **PASS** |
| **H. Samasa in Context** | 12 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | **PASS** |
| **I. Correlative 2-Tinanta** | 3 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | **PASS** |
| **J. 5-Way Shashthi (V6)** | 12 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-4 >= 90%` **PASS** |
| **K. Causative Nic & Dvikarmaka** | 9 | `33.3%` | **`100.0%`** | `100.0%` | `100.0%` | **PASS** |
| **L. 4-Way Saptami (V7)** | 12 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-5 >= 90%` **PASS** |
| **M. Real Classical Shloka/Prose** | 7 | **`100.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `V7-5 RAW >= 95%` **PASS** |
| **OVERALL (130 Tests)** | **130** | **`93.1%` (121/130)** | **`100.0%` (130/130)** | **`100.0%`** (`93.8%` RAW) | **`100.0%`** (`92.7%` RAW) | **`PermViol = 0` PASS** |
| **204-Permutation Live Regression** | **204** | **`88.2%` (180/204)** | **`100.0%` (204/204)** | — | — | `V7-6 >= 99%` **PASS** |

### Transparent RAW-Neural Failure Analysis (3 Canonical Cases Resolved by Full Factorizer + Head 3)
1. **`D01_2KTVA_TIN_RAMAYANA`** (`rAmo vanaM gatvA rAvaRaM hatvA sItAm Anayati`): In independent pairwise `RAW` mode (no global 1-to-1 Karma uniqueness constraint), `sItAm` scores slightly higher on `hatvA` than `Anayati`; in `FULL` mode, global Akanksha uniqueness + Pass 2 Head 3 cleanly assigns `gatvA->vanaM`, `hatvA->rAvaRaM`, `Anayati->sItAm`.
2. **`K01_DVIKARMAKA_DUH` & `K02_DVIKARMAKA_YAC`** (`gAM dogDi payaH`, `baliM yAcate vasuDAm`): In unconstrained `RAW` mode, Head 1 assigns both accusatives generic `KARMA`/`GAUNA_KARMA` rather than distinguishing `GAUNA_KARMA` vs `PRADHANA_KARMA`; in `FULL` mode, the Paninian 1.4.51 Dvikarmaka slot partition resolves `GAUNA_KARMA` vs `PRADHANA_KARMA` cleanly (`100.0%`).

### Blind OOV & 4-Kriya Edge-Case Suite (`pipeline/verify_v7_blind_oov.py`)
All **5 / 5** blind cases pass identically on BOTH `int8` and `web_int8` ONNX with `perm_eq=True` across random token shuffles:
1. **`BLIND_4KRIYA_RAMAYANA`** (unseen 4-Kriya sentence: `rAmaH vanaM gatvA rAvaRaM hatvA sItAm AnIya santozaM prApnoti`) -> **PASS** (`perm_eq=True`).
2. **`BLIND_OOV_COMPOUND_TAIL`** (`mahArAjaputraH SuklaM vastraM BikzukAya dadAti` — unseen 3-part compound resolved via Panini `2.4.26` tail `putra`) -> **PASS** (`perm_eq=True`).
3. **`BLIND_1_4_46_ADHISTHA`** (`rAjA AsanaM aDitizWati` — Panini `1.4.46` Upasarga `aDi + sTA` Sakarmaka override) -> **PASS** (`perm_eq=True`).
4. **`BOUNDARY_SINGLE_VERB`** (single-token Adhyahara `gacCAmi`) -> **PASS** (`edges=[]`, `DROPPED_KARTA`, `perm_eq=True`).
5. **`BOUNDARY_ZERO_KRIYA_SHASHTHI`** (0-Kriya nominal phrase `rAjYaH putraH`) -> **PASS** (`putraH->rAjYaH:SHESHA_SHASHTHI_OTHER`, `perm_eq=True`).

---

## 5. Locked 7-Split Evaluation Scorecard & Honest Limitations Disclosure

Evaluated via [`pipeline/eval_v7_locked_splits.py`](../../pipeline/eval_v7_locked_splits.py) (`reports/v7.0/v7_locked_7split_scorecard.json`):

| Split | `H1` Pairs / `H2` Pairs / `H3` Ex | `H1` Yog INT8 (`ΔI8 / ΔWeb`) | `H1` Role INT8 (`ΔI8 / ΔWeb`) | `H2` Rel INT8 (`ΔI8 / ΔWeb`) | `H3` Top-1 INT8 (`ΔI8 / ΔWeb`) | Ref Factorizer `PipeLAS` (`RAW`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val`** | 9,885 / 10,525 / 342 | `72.88%` (`-0.10 / -0.08`) | `73.45%` (`-0.14 / -0.14`) | `76.76%` (`+0.00 / -0.12`) | `54.84%` (`+0.29 / +0.00`) | — |
| **`test`** | 8,004 / 9,042 / 265 | `74.43%` (`-0.13 / -0.05`) | `76.84%` (`-0.46 / -0.51`*) | `78.12%` (`+0.04 / +0.04`) | `53.96%` (`-0.76* / +0.00`) | — |
| **`ood_shloka`** | 5,830 / 5,536 / 211 | `73.24%` (`-0.22 / -0.34`*) | `71.11%` (`-0.54* / -0.29`) | `75.92%` (`+0.04 / -0.12`) | `43.13%` (`-0.47 / +0.47`) | `22.72%` (`23.65%`)** |
| **`ood_shastra`** | 2,422 / 3,376 / 85 | `77.25%` (`-0.17 / -0.45`*) | `82.94%` (`-0.36 / +0.00`) | `89.00%` (`+0.04 / +0.08`) | `57.65%` (`+1.18 / +1.18`*) | `21.37%` (`20.64%`)** |
| **`scrambled_multikriya_stress`** | 11,468 / 4,045 / 596 | `76.65%` (`+0.00 / -0.02`) | `83.41%` (`+0.43 / +0.65`*) | `86.84%` (`+0.08 / -0.16`) | `60.57%` (`-0.50 / -0.50`*) | `28.07%` (`27.40%`)** |
| **`disjoint_vocab_eval` (Canon)** | 10,360 / 1,516 / 370 | **`90.00%`** (`-0.12 / -0.03`) | **`92.66%`** (`+0.00 / +0.05`) | **`95.45%`** (`+0.13 / +0.00`) | **`99.19%`** (`+0.00 / +0.00`) | **`88.96%`** (`85.41%`) |
| **`disjoint_vocab_eval_scrambled`** | 10,360 / 1,516 / 370 | **`90.00%`** (`-0.12 / -0.03`) | **`92.66%`** (`+0.00 / +0.05`) | **`95.45%`** (`+0.13 / +0.00`) | **`99.19%`** (`+0.00 / +0.00`) | **`88.96%`** (`85.41%`) |

### Mandatory Honest Disclosures
1. **`**` Reference Python `PipeLAS` on Raw `ood_shloka` / `ood_shastra` / `stress` JSONLs (`21.4–28.1%` vs `88.96%` on `disjoint_vocab_eval`):**
   - The standalone neural heads score strongly on those exact splits (`H1=73.2–77.3%`, `H2_rel=75.9–89.0%`, `H3=43.1–60.6%`, and `H1=90.0% / H2=95.5% / H3=99.2% / PipeLAS=88.96%` on `disjoint_vocab_eval` with exact `0.0000%` Canon-vs-Scram drop across H1, H2, H3, and PipeLAS).
   - However, [`pipeline/v7_factorizer_solver.py`](../../pipeline/v7_factorizer_solver.py) is a **minimal reference Python factorizer** designed for Karaka/modifier sub-clauses, whereas the raw STBC/DCS OOD treebanks contain copula-less nominal clauses (`asti` ellipsis), multi-candidate distractor morphology noise, multi-clause `ca`/`vA` coordination trees, and non-verbal discourse roots handled by `/vakya/`'s full Stage 1/2/4 deterministic Paninian engine.
   - For legacy end-to-end monolithic DAG parsing directly on raw JSONL records, **`v6.0` (`paninigraph_70m_int8.onnx`) remains 100% untouched and live** (`test 79.30%`, `ood_shastra 60.21%`, `ood_shloka 53.30%`, `stress 54.03%`).
2. **`*` Sub-Metric & Small-N Quantization Drift Notes:**
   - On the full validation parity set (`53,296 / 24,941 / 1,382` examples in `v7_export_manifest.json`), max abs drift across ALL 5 metrics is **`0.145%` (INT8)** and **`0.160%` (Web-INT8)** (`<= 0.30%`), and across all 7 locked splits INT8 `H1` drift is `<= 0.223%`, `H2_rel` drift is `<= 0.160%`, and Web-INT8 `H3` drift on `val`/`test`/`disjoint` is `0.000%`.
   - Residual sub-metric quantization jitter above `0.30%` remains on `H1_role` (`-0.542%` on `ood_shloka` INT8, `+0.647%` on `stress` Web-INT8), Web-INT8 `H1` on `ood_shloka`/`ood_shastra` (`-0.343%` / `-0.454%`), and small-N `H3` (`test N=265` INT8 `-0.755%`, `ood_shastra N=85` `1` flip = `+1.176%`, `stress N=596` `-0.504%`).

---

## 6. Exported v7.0 Artifacts & Quickstart

| Artifact (`CodeIsAbstract/PaniniGraph-70M` @ `v7.0`) | Size | CPU Latency (1K / 3K) | Notes |
| :--- | :---: | :---: | :--- |
| **`paninigraph_v7_yogyata_int8.onnx`** | **`31.27 MB`** | **`0.530 / 1.062 ms`** | Server/CPU Per-Channel INT8 (16 precision-critical FP32 scoring/bottleneck ops + FP32 tiny Gather tables, verified 0 leaked ops) |
| **`paninigraph_v7_yogyata_web_int8.onnx`** | **`44.52 MB`** | **`0.534 / 1.065 ms`** | Browser WASM / WebGPU-Safe (`MatMul+Gemm` INT8, all embeddings + 16 scoring/bottleneck ops FP32) |
| `paninigraph_v7_yogyata_fp32.onnx` | `108.74 MB` | `0.723 / 1.638 ms` | Unquantized FP32 ONNX reference |
| `paninigraph_v7_yogyata_fp16.pt` | `54.35 MB` | — | PyTorch FP16 weights (`27,150,755` params) |
| `v7_export_manifest.json` | `2.6 KB` | — | Full 28-input / 6-output names, sizes, latencies, val parity & gate booleans |
| `v7_dhatu_meta.json` | `1.1 MB` | — | Paninian dhatu karmakatva & upasarga metadata for standalone `from_pretrained` |
| `paninigraph_70m_samasa_int8.onnx` *(from `v6.0`)* | `22.81 MB` | `0.85 ms` | Companion Samasa CKY ONNX (untouched) |

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (31.27 MB @ 0.530 ms 1-Kriya / 1.062 ms 3-Kriya):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.0")
# Browser WASM / WebGPU-safe (44.52 MB @ 0.534 ms 1-Kriya / 1.065 ms 3-Kriya):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.0")

parsed = runner.parse_record(vakya_record, mode="full")  # mode="raw" for pure neural Head 1/2 diagnostics
print(parsed["edges"])
```
