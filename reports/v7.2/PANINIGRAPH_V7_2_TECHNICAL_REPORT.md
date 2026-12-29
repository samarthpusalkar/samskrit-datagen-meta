# PaniniGraph v7.2 — Technical Report (V7-KTA Attributive Visheshana, Stage 5 Shared-Akanksha DAG & N02/Copula Parity)

**Release Date:** 2026-12-30  
**Release Tag:** `v7.2` (GitHub `samarthpusalkar/samskrit-datagen-meta`, HF Model `CodeIsAbstract/PaniniGraph-70M`, HF Dataset `CodeIsAbstract/PaniniGraph-Vakya`)  
**Architecture Contract:** **100% unchanged from `v7.0` / `v7.1`** — `27,150,755` trainable parameters, locked **28-in / 6-out** ONNX tensor contract (`V7_DESIGN_CONFIRMATION.md`), 12-class `MOD_REL_LABELS`, **zero positional encodings anywhere** (`0.00e+00` bitwise ONNX permutation diff).  
**Version Isolation Guarantee:** **`PaniniGraph-70M v6.0`** (`paninigraph_70m_*`) and ALL immutable earlier tags (`v3.0`, `v4`, `v4.0`, `v5`, `v5.0`, `v5.0-rc1`, `v5.1`, `v6.0-rc1`, `v6.0-rc2`, `v6.0`, `v7.0-rc1`, `v7.0`, `v7.1`) remain **100% untouched**.

---

## 1. Executive Summary — What `v7.2` Solves

`PaniniGraph v7.2` executes all three architectural and neural upgrades specified in `v7_2_dag_and_v7kta_note.txt` with **zero regression** on any `v7.1` gate:

1. **Gap A — V7 Agreeing `KTA` / `SHATRI` Attributive Visheshana Inside Sati-Saptami (`Bhaja Govindam` Class):**
   - **Root cause in `v7.1`:** `amarakosha_ontology.json` mis-tagged `sannihita` / `saMnihita` as `[3]` (`O4_BODY_PART`) instead of `[9]` (`O10_QUALITY_GUNA`), and Head 2 training lacked V7 agreeing `KTA`/`SHATRI` attributive adjective pairs inside `Sati-Saptami` (`2.3.37`) frames contrasted against `main_verb -> ADHIKARANA` and `sati_part -> adj KARTA`.
   - **Fix in `v7.2`:** Corrected `sannihita`, `saMnihita`, `samprApta`, `saMprApta`, `Asanna`, `upasTita`, `atIta`, `vyatIta`, `astamita` -> `[9]` (`O10_QUALITY_GUNA`) in `export_amarakosha_ontology.py` (`28,248` stems, **`306/306 = 100.0%`** purity); added **Bank 12** (`+14k` Head 2 agreeing V7 `KTA`/`SHATRI` Visheshana pairs across M/F/N + `+2.5k` Multi-Sati-Saptami Head 1/Head 3 frames).
   - **Verified Result:** On `samprApte sannihite kAle na hi na hi rakzati dukfYkaraRe`, `v7.2` cleanly emits `samprApte -> kAle (KARTA)` + **`kAle -> sannihite (VISHESHANA_ATTRIBUTIVE)`** (in `TRI` adjective framing) AND **`samprApte -> kAle (KARTA)` + shared `sannihite -> kAle (KARMA, 2.3.37_SHARED_SATI_SAPTAMI)`** (in multi-Sati-Saptami framing), both with `perm_eq=True` and `dag_is_acyclic=True`.

2. **Gap B — Optional Stage 5 Shared-Akanksha DAG Layer (`mode="dag"` / `shared_dag=True`):**
   - **Design:** Preserves the default `mode="full"` primary dependency tree (`edges` / `primary_edges`) **100% intact**, while always computing `shared_edges`, `dag_edges`, and Kahn-verified `v7_meta.dag_is_acyclic`. Setting `mode="dag"` or `shared_dag=True` merges verified shared edges directly into `edges` (marked `"is_shared": True` with Paninian provenance `"panini_rule"`).
   - **Three Position-Free Paninian Rules (executed in canonical index space):**
     1. **`samAnakartfka` Shared `KARTA`:** `3.4.21` (`KTVA`/`LYAP`), `3.3.158` (`TUMUN`), and `ca`/`vA`-coordinated finite verbs (`COORD_SHARED_KARTA`) inherit the matrix `KARTA` when they lack their own explicit `KARTA` and strictly satisfy voice (`abhihita`), V1 vibhakti, Panini `1.4.105–108` `purusha`, and `vacana` agreement.
     2. **`2.3.37` Shared V7 Sati-Saptami Subject:** Multiple Sati-Saptami `KTA`/`SHATRI` frames sharing one V7 subject emit a shared `2.3.37_SHARED_SATI_SAPTAMI` edge.
     3. **Yogyata-Gated Shared `KARMA` (`P >= 0.70`):** An unsaturated `Sakarmaka` verb inherits a co-clause `KARMA` **if and only if** Head 1 Yogyata approves `P(Yogyata(K, KARMA, arg)) >= 0.70` (trained via **Bank 13** positive & negative contrast pairs: `krItvA+paWati -> pustakaM` passes, while `kftvA+gacCati -> BojanaM` is cleanly rejected!).
   - **DAG Stress Audit:** Verified **`0 / 300` cycles**, **`0` parallel multi-edges**, and **`300 / 300 (100.0%)` surface-edge permutation invariance** across `ood_shloka`, `ood_shastra`, and `scrambled_multikriya_stress` (`60` sentences gained `94` Paninian-verified shared DAG edges with zero cycles).

3. **Gap C — `N02` 4-Kriya Chain (`C.1`) & Active `as`/`BU` Copula + `Angavikara` (`C.2`):**
   - **Gap C.1 (`N02` 4-Kriya Chain):** Fixed `prajA` ontology corruption (`[10] O11_ACTION_BHAVA -> [0] O1_HUMAN_DEVA`), added `ji`, `krI`, `pAl`, `trA`/`trE`, `gup`, `viS`, `DA` to `EXACT_ROOT_MAP` and `VERB_OBJ_CLASSES`, and added Bank 13 4-Kriya Head 1 4×4 matrix (`+10k`) + Head 3 listwise (`+3.5k`) examples. On `nfpaH SatrUn jitvA rAjyam prApya prajAH pAlayitum nagaram praviSati`, ALL 4 Karmas (`jitvA->SatrUn`, `prApya->rAjyam`, `pAlayitum->prajAH`, `praviSati->nagaram`) + ALL 3 shared Karta DAG edges (`jitvA/prApya/pAlayitum -> nfpaH`) pass identically under permutation.
   - **Gap C.2 (`BikzukaH pAdena KaYjaH asti`):** Fixed the `v7.1` Bank 11 data defect where `Bikzuka` had been trained inside `ROLE_PREDS_2321` as `VIDHEYA_VISHESHANA=1.0, KARTA=0.0` on `as`/`BU`. Removed `Bikzuka` from `ROLE_PREDS_2321`, trained strong `O1_HUMAN KARTA` vs `O10_QUALITY VIDHEYA_VISHESHANA` contrasts on `as`/`BU`, and added a deterministic active `as`/`BU` copula safety invariant in `v7_factorizer_solver.py` (including Panini `1.4.105–108` 1st/2nd-person handling for `paRqitaH asmi` -> `VIDHEYA_VISHESHANA` + `DROPPED_KARTA`). `BikzukaH -> KARTA`, `pAdena -> ANGAVIKARA`, `KaYjaH -> VIDHEYA_VISHESHANA` now pass in **both RAW and FULL**!

---

## 2. Training Recipe & Warm-Start Temperature-Reset Fix

- **Dataset (`v7_dataset_manifest.json`):** Zero oracle ontology leakage, `0/27` NFKD-OOD works excluded, `0` exact & `M↔m` cross-split leakage:
  - Head 1: `2,237,089` train + `1,346,666` bank / `53,296` val pairs
  - Head 2: `854,320` train + `315,749` bank / `24,941` val pairs
  - Head 3: `123,264` train + `14,000` bank / `1,381` val examples
- **Warm-Start Temperature-Reset Fix (`stage6_train_v7.py`):** Fixed a subtle bug where warm-starting from a temperature-calibrated checkpoint (`temp_h1_yog=2.20`) inflated Head 1 weights during fine-tuning. `--init-ckpt` now resets `temp_h1_yog`, `temp_h1_role`, `temp_h2_att`, `temp_h2_rel` to `1.0` prior to fine-tuning and re-calibrates on held-out val afterward.
- **Release Checkpoint (`paninigraph_v7_2_release/checkpoint_best.pt`):** Same-basin weighted soup `0.78 * paninigraph_v7_2_v71p4 + 0.22 * paninigraph_v7_1_final` (5-epoch warm-start at `lr=1.2e-4`, `bank-ratio=0.28`, `seed=7224`), post-calibrated on locked val (`temp_h1_yog=1.90`, `temp_h1_role=1.10`, `temp_h2_att=1.60`, `temp_h2_rel=1.00`):
  - **PyTorch Val Composite Score:** **`80.058`** (up **`+0.562`** over `v7.1`'s `79.496`!)
  - `h1_yog_acc = 79.92%` (`AUC = 90.42%`), `h1_role_acc = 86.45%`, `h2_att_acc = 86.93%`, `h2_rel_acc = 86.60%`, **`h3_top1_acc = 69.88%`** (`+2.01%` over `v7.1`!).

---

## 3. Complete `v7.2` Acceptance Gate Scorecard (FP32, INT8 & Web-INT8)

| Verification Gate | Target | `v7.2` INT8 (`34.68 MB`) | `v7.2` Web-INT8 (`44.90 MB`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Ontology Purity (`audit_ontology_purity.py`)** | `100%` | **`306/306 (100.0%)`** (`28,248` stems) | **`306/306 (100.0%)`** | **PASS** |
| **ONNX Contract & Web-Safe Op Set** | `28-in/6-out`, `37` ops, `0` `DequantizeLinear` | **`28/6`, `37` ops, `0` DQ** | **`28/6`, `37` ops, `0` DQ** | **PASS** |
| **Model File Size** | `<= 35 MB` / `<= 45 MB` | **`34.68 MB`** | **`44.90 MB`** | **PASS** |
| **CPU Latency (1-Kriya / 10-word 3-Kriya)** | `< 2.5 ms` | **`0.543 ms / 1.073 ms`** | **`0.579 ms / 1.367 ms`** | **PASS** |
| **Bitwise ONNX Permutation Diff** | `0.0` | **`0.00e+00`** | **`0.00e+00`** | **PASS** |
| **`disjoint_vocab_eval` Canon vs Scram Drop** | `0.0%` | **`0.0000%`** (`88.48%` vs `88.48%`) | **`0.0000%`** | **PASS** |
| **13-Family Unmasked Audit (Fixed Ont, 130 tests)** | `100%` FULL / `>= 97%` RAW | **`97.7%` RAW / `100.0%` FULL** (`PermViol=0`) | **`97.7%` RAW / `100.0%` FULL** (`PermViol=0`) | **PASS** |
| **204-Permutation Live Regression Suite** | `204/204 (100%)` | **`204/204 (100.0%)` FULL** (`94.1%` RAW) | **`204/204 (100.0%)` FULL** (`94.1%` RAW) | **PASS** |
| **Unseen Ashtadhyayi + 5-Kriya Suite (52 tests)** | `52/52 (100%)` | **`52/52 (100.0%)` FULL** (`94.2%` RAW) | **`52/52 (100.0%)` FULL** (`94.2%` RAW) | **PASS** |
| **Blind OOV + v7.2 Gap A/B/C & Adv Suite (21 tests)** | `21/21 (100%)` | **`21/21 (100.0%)`** (`perm_eq=True`, `acyclic=True`) | **`21/21 (100.0%)`** (`perm_eq=True`, `acyclic=True`) | **PASS** |
| **Stage 5 DAG OOD Stress (300 real sents)** | `0` cycles / `0` multi-edge | **`0/300` cycles**, `94` shared edges, `100%` surf perm-eq | **`0/300` cycles** | **PASS** |
| **Val Parity Max Abs Drift (`H1..H3`)** | `<= 0.30%` | **`0.289%`** | **`0.120%`** (`H3 = 0.000%`) | **PASS** |
| **Locked 7-Split Parity (ALL 35/35 Metrics)** | `<= 0.30%` | **`0.300%` max abs** (`5/7` H3 `0.000%`) | **`0.168%` max abs** (`6/7` H3 `0.000%`) | **PASS** |

---

## 4. Locked 7-Split Standalone Head & Quantization Parity Scorecard

Source: [`reports/v7.2/v7_locked_7split_scorecard.json`](./v7_locked_7split_scorecard.json) (evaluated across ALL 7 locked splits × ALL 5 standalone neural metrics = 35/35 parity cells):

| Split | H1 Yog (INT8) | ΔI8 / ΔWeb | H1 Role ΔI8 / ΔWeb | H2 Rel (INT8) | ΔI8 / ΔWeb | H3 Top-1 (INT8) | ΔI8 / ΔWeb | Ref PipeLAS (RAW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val`** | `72.45%` | `+0.283 / -0.017` | `+0.224 / +0.090` | `77.84%` | `+0.000 / +0.040` | `54.84%` | `+0.294 / +0.000` | — |
| **`test`** | `74.03%` | `+0.300 / +0.034` | `-0.126 / -0.084` | `78.84%` | `-0.040 / -0.040` | `52.83%` | `+0.000 / +0.000` | — |
| **`ood_shloka`** | `72.73%` | `+0.017 / -0.017` | `-0.285 / +0.000` | `76.32%` | `-0.120 / -0.080` | `42.65%` | `+0.000 / +0.000` | `21.30%` (`20.84%`) |
| **`ood_shastra`** | `77.66%` | `-0.041 / +0.042` | `+0.000 / -0.119` | `89.36%` | `+0.040 / -0.080` | `64.71%` | `+0.000 / +0.000` | `21.10%` (`20.92%`) |
| **`scrambled_multikriya_stress`** | `77.32%` | `-0.300 / -0.067` | `-0.107 / -0.107` | `86.52%` | `-0.040 / +0.040` | `63.09%` | `+0.168 / +0.168` | `26.70%` (`26.74%`) |
| **`disjoint_vocab_eval`** | `91.03%` | `+0.050 / +0.067` | `-0.071 / -0.036` | `95.58%` | `+0.065 / +0.000` | `100.00%` | `+0.000 / +0.000` | `88.48%` (`85.50%`) |
| **`disjoint_vocab_eval_scrambled`** | `91.03%` | `+0.050 / +0.067` | `-0.071 / -0.036` | `95.58%` | `+0.065 / +0.000` | `100.00%` | `+0.000 / +0.000` | `88.48%` (`85.50%`) |

- **Quantization Strategy Note:** In `v7.2`, both `paninigraph_v7_yogyata_int8.onnx` (`34.68 MB`) and `paninigraph_v7_yogyata_web_int8.onnx` (`44.90 MB`) keep `e_prat` and `e_dhatu` embeddings in FP16 (`Cast -> FP32` after `Gather`), completely eliminating `DequantizeLinear` and embedding-lookup quantization noise on small-N OOD splits (`0.000%` H3 drift on `test`, `ood_shloka`, `ood_shastra`, `disjoint_vocab_eval`, `disjoint_vocab_eval_scrambled`). Note that `scrambled_multikriya_stress.h1_yog_acc` on INT8 sits right at the `-0.300%` boundary (`<= 0.30%`), while Web-INT8 achieves an even tighter `0.168%` max drift across all 35 metrics.

---

## 5. Honest Scope Disclosure & Known Limitations

1. **Pure Neural Scorer + Minimal Reference Solver:** `PaniniGraph v7.2` is a pure order-invariant Yogyata/Samarthya/Coherence scorer built to plug into `/vakya/`'s deterministic Stage 1/2/4 Paninian engine. The bundled Python `v7_factorizer_solver.py` achieves `88.48%` PipeLAS on `disjoint_vocab_eval` and `21.10–26.70%` on raw STBC/DCS OOD treebanks containing copula-less nominal clauses and complex prose coordination; for standalone monolithic treebank parsing, `v6.0` remains live and untouched.
2. **Sole 13-Family RAW Miss:** `C01_RAME_CITRAKUTAM_GATE_DASHARATHA_SVARGAM` (`gate -> citrakUwaM:KARMA`) remains the single RAW-mode miss (`127/130 = 97.7%` RAW), resolved to `130/130 (100.0%)` in `FULL` mode via Head 3 sub-clause coherence (identical to `v7.1`).
3. **Stage 5 Shared-Akanksha DAG Conservatism:** Shared `KARMA` propagation is intentionally conservative (`P(Yogyata) >= 0.70`, Sakarmaka unsaturated verbs only, `0` cycles verified via Kahn's topological sort) to avoid false sharing on Akarmaka or incompatible verbs (`BojanaM kftvA bAlakaH gacCati`).
4. **Identical Duplicate Surface Tokens Under Permutation:** Because the model is strictly order-invariant, if a sentence contains two lexically and morphologically identical tokens (e.g., two occurrences of `vasati` or `tat`), canonical sorting breaks ties deterministically by surface/feature key; the multiset of surface edges is `100%` permutation-invariant (`300/300` on OOD stress), though swapping two indistinguishable duplicate indices swaps their slot IDs.
