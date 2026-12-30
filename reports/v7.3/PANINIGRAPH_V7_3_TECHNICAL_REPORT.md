# PaniniGraph `v7.3` Technical Report — `ISSUE-0001` (Valmiki Ramayana 1.1.1), Star-on-Visheshya, `2.3.41` `vara` Nirdharana & Taddhita/Compound Grounding

**Release Tag:** `v7.3` (`CodeIsAbstract/PaniniGraph-70M`, `CodeIsAbstract/PaniniGraph-Vakya`, `samarthpusalkar/samskrit-datagen-meta`)  
**Release Date:** 2026-12-30  
**Architecture:** Pure Order-Invariant Paninian Yogyata & Sub-Clause Coherence Scorer (`27,150,755` params, **exact 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0` / `v7.1` / `v7.2`**)  
**Version Isolation:** All earlier immutable tags (`v3.0..v7.2`) and `v6.0` `paninigraph_70m_*` weights remain **100% untouched**.

---

## 1. Executive Summary (`ISSUE-0001` Root-Cause Resolution)

`PaniniGraph v7.3` resolves all AI-side L1/L2/L3 root causes (plus optional L0 `8.3.36` Auto-Samasa Collapse) documented in [`issues/ISSUE-0001_valmiki_1_1_samasa_collapse_and_visheshana_chaining.md`](../../issues/ISSUE-0001_valmiki_1_1_samasa_collapse_and_visheshana_chaining.md) on canonical unspaced Valmiki Ramayana 1.1.1 (*Adi-Kavya*):

> `tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`

### Before (`v7.2`) vs. After (`v7.3`)

| Diagnostic / Acceptance Criterion | `v7.2` INT8 | **`v7.3` INT8 (`32.59 MB`)** | **`v7.3` Web-INT8 (`44.86 MB`)** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **`tools/ssl_diff.py` Exact Match (`gold.ssl` vs `pred.ssl`)** | `FAIL` (`6/7`, `LAS=0.8571`) | **`PASS` (`7/7`, `LAS=1.0000`, exit `0`)** | **`PASS` (`7/7`, `LAS=1.0000`, exit `0`)** | **PASS** |
| **`ADJ_ON_ADJ_VISHESHANA_CHAINING` Faults** | `1` (`tapaH.. -> varam`) | **`0`** (flat star `nAradam -> varam`) | **`0`** (flat star `nAradam -> varam`) | **PASS** |
| **`varam -> vAgvidAm` (`2.3.41`)** | `SHESHA_SHASHTHI_OTHER` | **`NIRDHARANA_SHASHTHI`** (`sub: nirdharana`, `sutra: "2.3.41"`, `p=0.8669`, `s=+3.0461`) | **`NIRDHARANA_SHASHTHI`** (`sub: nirdharana`, `sutra: "2.3.41"`, `p=0.8653`, `s=+3.0216`) | **PASS** |
| **RAW H1 `KARMA`: `nAradam` vs `tapaHsvADyAyaniratam`** | `0.709 < 0.754` *(inverted!)* | **`0.7679 (+1.1963) > 0.6304 (+0.5340)`** | **`0.7623 (+1.1656) > 0.6352 (+0.5544)`** | **PASS** |
| **H2 `vAlmIkiH -> tapasvI` (Attributive)** | `score=-2.978 (p=0.144)` | **`score=+8.2662 (p=0.9961)`** | **`score=+8.2801 (p=0.9961)`** | **PASS** |
| **H2 `nAradam -> tapaHsvADyAyaniratam`** | `score=-0.796 (p=0.382)` | **`score=+3.7866 (p=0.9128)`** | **`score=+3.6420 (p=0.9041)`** | **PASS** |
| **H2 `nAradam -> varam` (Star)** | chained on `tapaH..` | **`score=+3.5628 (p=0.8989)`** | **`score=+3.4560 (p=0.8923)`** | **PASS** |
| **H2 `nAradam -> munipuNgavam`** | `score=+0.644 (p=0.600)` | **`score=+2.1914 (p=0.7894)`** | **`score=+2.1429 (p=0.7851)`** | **PASS** |
| **Random Word-Order Permutations** | `10/10` | **`20/20 (100.0%, 0% drop)`** | **`20/20 (100.0%, 0% drop)`** | **PASS** |

---

## 2. What Changed in `v7.3` (L0 / L1 / L2 / L3)

1. **`L1_MORPH_ONTOLOGY` — Featurizer & Audited Ontology (`332 / 332 = 100.0%`, `28,259` stems):**
   - Added `"vara"`, `"pravara"`, `"sattama"`, `"agrya"`, `"muKya"`, `"jyezWa"`, `"kanizWa"` to `SUPERLATIVE_ADJ_STEMS` in `pipeline/v7_node_featurizer.py` so `h2_compat_flags` fires **`2.3.41` `NIRDHARANA_SHASHTHI`** cleanly.
   - Added general possessive Taddhita adjective detection (`-vin`/`-min`/`-mat`/`-vat`/`-in`, Panini `5.2.94/102`) in `h2_compat_flags[3]` and audited `amarakosha_ontology.json` (`nirata/rata/yukta/yuta/sTa/parAyaRa/tatpara/Asakta/anvita/upeta/sampanna -> [9]`, `tapasvin/munipuNgava -> [0, 9]`, `nArada/vAgvid/vasizWa/dvija -> [0]`, `mAlA -> [4, 2]`).
   - Added `tools/audit_ontology_purity.py` checks bringing canonical stems from `306` -> **`332 / 332 (100.0% PASS)`** (`avg_tags = 1.189`, `max_tags = 2`).
2. **`L2_VYAKARANA_SOLVER` — Star-on-Visheshya Invariant (`pipeline/v7_factorizer_solver.py`):**
   - Enforced Star-on-Visheshya in Stage 4: same-vibhakti `VISHESHANA_ATTRIBUTIVE` modifiers never chain onto another same-vibhakti `VISHESHANA_ATTRIBUTIVE` (`adj -> adj`), re-parenting cleanly onto the substantive `Visheshya` head while preserving cross-vibhakti modifiers (`varam V2 -> vAgvidAm V6`).
3. **`L3_NEURAL_SEMANTICS` — Bank 14 Multi-Epithet Shloka & `2.3.41` Nirdharana Training + Modular Soup (`s4_70_h1_50_00_50`):**
   - Expanded `pipeline/stage5_build_v7_tuples.py` with Bank 14 (`1.41M` H1 bank pairs, `385k` H2 bank pairs, `14k` H3 bank examples; strictly `0` leakage against all `27` excluded OOD works & locked v6 splits) teaching proper-noun vs. multi-epithet compound/`-vin`/superlative H1/H2 discrimination and `2.3.41` Nirdharana Shashthi.
   - Selected modular weight soup `s4_70_h1_50_00_50` (`pipeline/soup_v7_3_release.py`) raising Val Composite Score to **`80.071`** while preserving `P(Yogyata(krItvA, pustakaM, KARMA)) = 0.8997` (`> 0.85`).
4. **ONNX Export & W8A32 Hybrid Quantization (`pipeline/stage7_export_v7_onnx.py`):**
   - Upgraded compact server/CPU `int8` export to use per-channel weight-only `W8A32` (`Cast(INT8->FP32) * scale -> MatMul/Gemm`) on sensitive encoder/H1/H3 layers — cutting `paninigraph_v7_yogyata_int8.onnx` from `34.68 MB` (`v7.2`) down to **`32.59 MB`** (`<= 35 MB`) while hitting **`0.040%` Val drift** and **`<= 0.294%` across ALL 35/35 locked 7-split metrics**, with **exact 37 unique ops and zero `DequantizeLinear`**!
   - Tuned `paninigraph_v7_yogyata_web_int8.onnx` to **`44.86 MB`** (`<= 45 MB`), **`0.552 / 1.329 ms`**, **exact 37 unique ops (zero `DequantizeLinear`)**, **`0.145%` Val drift**, and **`<= 0.285%` across ALL 35/35 locked 7-split metrics** (`6/7` H3 `0.00%`).
5. **`L0` & `.ssl` Tooling (`tools/vakya_ai_bridge.py`, `tools/vakyagraph_dsl.py`):**
   - Preserved 100% of upstream `.ssl` Pure Semantic Interlingua, Shastric virtual modes (`nitya_adhyahara`/`arthapatti`/`anushanga`/`avivakshita`/`sandigdha`), and first-class `sub:` edge sub-types (`sub: nirdharana`, `sub: bhedaka`, `sub: gauna`).
   - Added `V7_LABEL_TO_DSL_SUB` mapping for v7 Head-2 `NIRDHARANA` -> `sub: nirdharana` (`sutra: "2.3.41"`), L0 `8.2.66` Visarga-to-`r` Sandhi Split, and toggleable L0 `8.3.36` Auto-Samasa Collapse (`--no-auto-samasa-collapse`).

---

## 3. Locked 7-Split Quantization Parity Scorecard (35/35 Metrics `<= 0.30%`)

| Split | H1 Yog (FP32 / I8 / W8) | H1 Role (ΔI8 / ΔW8) | H2 Rel (FP32 / ΔI8 / ΔW8) | H3 Top-1 (FP32 / ΔI8 / ΔW8) | PipeLAS (INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val`** | `72.65% / +0.03 / -0.22` | `+0.00 / +0.04` | `78.24% / +0.00 / -0.04` | `55.72% / +0.29 / +0.00` | — |
| **`test`** | `74.12% / +0.05 / +0.00` | `-0.08 / -0.25` | `78.40% / -0.08 / +0.08` | `55.09% / +0.00 / +0.00` | — |
| **`ood_shloka`** | `72.86% / +0.02 / +0.05` | `-0.11 / -0.28` | `75.80% / +0.04 / -0.16` | `42.18% / +0.00 / +0.00` | `21.39%` (`RAW 20.95%`) |
| **`ood_shastra`** | `77.91% / -0.08 / -0.21` | `+0.00 / +0.12` | `89.36% / -0.12 / -0.04` | `61.18% / +0.00 / +0.00` | `20.73%` (`RAW 20.48%`) |
| **`scrambled_multikriya_stress`** | `77.98% / -0.10 / -0.20` | `+0.00 / +0.16` | `86.48% / +0.12 / +0.00` | `63.76% / +0.00 / +0.17` | `24.95%` (`RAW 25.97%`) |
| **`disjoint_vocab_eval` (Canon)** | `90.78% / +0.03 / -0.08` | `+0.00 / +0.07` | `95.71% / +0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`87.58%`** (`RAW 84.06%`) |
| **`disjoint_vocab_eval_scrambled`** | `90.78% / +0.03 / -0.08` | `+0.00 / +0.07` | `95.71% / +0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`87.58%`** (`RAW 84.06%`) |
| **Max Abs Drift (35/35 Gate `<= 0.30%`)** | **INT8: `0.294%`** | **Web-INT8: `0.285%`** | **Canon vs Scram Drop: `0.0000%`** | **Bitwise Perm Diff: `0.00e+00`** | **PASS** |

---

## 4. Zero-Regression Verification Summary

- **`tools/audit_ontology_purity.py`:** **`332 / 332 (100.0% PASS)`** (`28,259` stems, `avg_tags=1.189`, `max_tags=2`).
- **`pipeline/verify_v7_13family.py` (FP32, INT8, Web-INT8 — strictly fixed real ontology):** **`130 / 130 (100.0%) FULL`**, **`97.7%` RAW** (`12/13` families `100%` RAW, `PermViol = 0`), **`204 / 204 (100.0%)`** Live Regression (`94.1%` RAW, `0` AI-Degraded), **`52 / 52 (100.0%)`** Unseen Ashtadhyayi + 5-Kriya Scaling (`94.2%` RAW).
- **`pipeline/verify_v7_blind_oov.py` (INT8 & Web-INT8):** **`25 / 25 (100.0%) PASS`** including `V73_ISSUE_0001_VALMIKI_1_1_1` (`20/20` perms), `V73_OOV_MULTI_EPITHET_STAR`, `V73_KRI_SHARED_KARMA_GT085` (`0.8997 / 0.8978`), all `v7.2` Gap A/B/C & adversarial tests, and **`0 / 300` OOD DAG cycles**.
- **`tools/test_vakyagraph_dsl.py` (with Vidyut):** **`8 / 8 (100.0%) PASS`**.

---

## 5. Required JS Mirror Items for `/vakya/` Web Team (`FIXED_AI_PENDING_WEB_PORT`)

To close `ISSUE-0001` end-to-end in `SamskritLearning` (`vakya/paninigraph_v7_client.js`), mirror these 3 compact updates (exact 28-in / 6-out ONNX contract is **unchanged**):
1. Pull `v7.3` weights (`paninigraph_v7_yogyata_web_int8.onnx`, `44.86 MB`) + `amarakosha_ontology.json` (`28,259` stems) from `CodeIsAbstract/PaniniGraph-70M` tag **`v7.3`**.
2. Mirror `v7_node_featurizer.py` L1 additions: add `"vara"`, `"pravara"`, `"sattama"`, `"agrya"`, `"muKya"`, `"jyezWa"`, `"kanizWa"` to `SUPERLATIVE_ADJ_STEMS` and possessive `-vin`/`-min`/`-mat`/`-vat`/`-in` suffix detection in `h2_compat_flags[3]`.
3. Mirror `v7_factorizer_solver.py` Stage 4 **Star-on-Visheshya** flattening (no same-vibhakti `VISHESHANA_ATTRIBUTIVE` chaining onto another same-vibhakti `VISHESHANA_ATTRIBUTIVE`; re-parent directly onto the substantive `Visheshya` head).
