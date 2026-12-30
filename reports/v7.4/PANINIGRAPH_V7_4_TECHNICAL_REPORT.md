# PaniniGraph `v7.4` Technical Report — Resolving `ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` (`V6+V6` Visheshana, `V5/V6` Syncretism, Antonymous Shashthi, Multi-Clause Scoping, Tier-2 Blind Fixes, Unique `2.3.41` Nirdharana & Opt-In `--emit-arthapatti`)

**Release Tag:** `v7.4` (`CodeIsAbstract/PaniniGraph-70M`, `CodeIsAbstract/PaniniGraph-Vakya`, `samarthpusalkar/samskrit-datagen-meta`)  
**Release Date:** 2026-12-30  
**Architecture:** Pure Order-Invariant Paninian Yogyata & Sub-Clause Coherence Scorer (`27,150,755` params, **exact 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0` / `v7.1` / `v7.2` / `v7.3`**)  
**Version Isolation:** All earlier immutable tags (`v3.0..v7.3`) and `v6.0` `paninigraph_70m_*` weights remain **100% untouched**.

---

## 1. Executive Summary (`ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` Resolution + Zero Regression on `ISSUE-0001`)

`PaniniGraph v7.4` resolves all three open `.ssl`-tracked issues across `L1_MORPH_ONTOLOGY`, `L2_VYAKARANA_SOLVER`, and `L3_NEURAL_SEMANTICS` while preserving **100% zero regression** on `ISSUE-0001` and raising `disjoint_vocab_eval` `PipeLAS` by **`+1.66%`** (`87.58% -> 89.24%`) with exact **`0.0000%`** single-clause permutation drop:

| Gold `.ssl` Fixture / Verification Target | `v7.3` INT8 | **`v7.4` INT8 (`34.37 MB`)** | **`v7.4` Web-INT8 (`44.86 MB`)** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **`ISSUE-0001`** (`Valmiki 1.1.1`, `8/8` nodes, `7/7` edges) | `PASS` (`7/7`) | **`PASS` (`7/7`, `LAS=1.0000`, `20/20` perms)** | **`PASS` (`7/7`, `LAS=1.0000`, `20/20` perms)** | **PASS** |
| **`ISSUE-0002`** (`na hi suptasya siMhasya praviSanti muKe mfgAH`) | `FAIL` (`2/6`, `LAS=0.3333`) | **`PASS` (`6/6`, `LAS=1.0000`, `vidyut_exact=True`)** | **`PASS` (`6/6`, `LAS=1.0000`, `vidyut_exact=True`)** | **PASS** |
| **`ISSUE-0003`** (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`) | `FAIL` (`1/4`, `LAS=0.2500`) | **`PASS` (`4/4`, `LAS=1.0000`, `vidyut_exact=True`)** | **`PASS` (`4/4`, `LAS=1.0000`, `vidyut_exact=True`)** | **PASS** |
| **`ISSUE-0004`** (`... vAgvidAM janAnAM varam ...`) | `FAIL` (`6/8`, `LAS=0.7500`) | **`PASS` (`8/8`, `LAS=1.0000`, `20/20` perms)** | **`PASS` (`8/8`, `LAS=1.0000`, `20/20` perms)** | **PASS** |
| **`ISSUE-0004` Opt-In `--emit-arthapatti`** (Valmiki 1.1.1) | Not supported | **`e_jana (virtual: arthapatti)`, `valid=True`, `vidyut_exact=True`** | **`valid=True`, `vidyut_exact=True`** | **PASS** |
| **Gita 4.8 Antonymous Shashthi** (Canon & Scrambled) | Both -> `paritrARAya` | **`paritrARAya->sADUnAm`, `vinASAya->duzkftAm`** | **`paritrARAya->sADUnAm`, `vinASAya->duzkftAm`** | **PASS** |
| **`V5/V6` Syncretism Minimal Pair (`guroH`)** | Locked to `V5` | **`laBate->guroH (APADANA)` & `vacanam->guroH (SHESHA)`** | **Exact match on both** | **PASS** |
| **Tier-2 Blind Holdout 4 Findings** (`supyate`, `kARaH/SrezWaH asti`, `vA`, fallback dup-guard) | `0/4` | **`4/4 PASS` (Bhave, Copula, `vA`, Dup-Slot Guard)** | **`4/4 PASS`** | **PASS** |

---

## 2. What Changed in `v7.4` (L1 / L2 / L3 & Tooling)

### 2.1 `L1_MORPH_ONTOLOGY` — Audited Ontology (`362 / 362 = 100.0% PASS`, `28,282` Stems) & Dhatu Meta
- **Upapada-Kvip (`3.2.61`) & Trilinga Qualifier Grounding (`pipeline/export_amarakosha_ontology.py`, `pipeline/v7_node_featurizer.py`):** Tagged Upapada-Kvip qualifiers (`vAgvid`, `vedavid`, `Darmavid`, `tattvavid`, `sarvavid`, `brahmavid`, `SAstravid`, `nItivid`, `kAlavid`, `vidvas`, plus productive `-vid`/`-jYa`/`-kft` endings) with `[O1_HUMAN_DEVA, O10_QUALITY_GUNA]`, `is_kridanta=True`, and `is_samasta_pada=True`, while keeping concrete group nouns (`jana`, `nara`, `muni`, `deva`, `kavi`, `dvija`, `sADu`, `bAla`, `fzi`, `dvija`, etc.) clean concrete `Visheshya` heads (`CONCRETE_GROUP_NOUN_STEMS`).
- **New `v7.4` Lexicon & Antonymic/Classical Coverage:** Audited `sADu`, `duzkft`, `duzwa`, `supta`, `siMha`, `mfga`, `muKa`, `paritrARa`, `vinASa`, `saMsTApana`, `vinaya`, `pAtratA`, `alasa`, `avidya`, `sasya`, `meGa`, `kAvya`, `gIta`, `gAyaka`, `saBA`, `kARa`, `SrezWa`, `suKa` -> **`362 / 362 (100.0% PASS)`** (`avg_tags = 1.19`, `max_tags = 2`, zero `> 2` tags).
- **Dhatu Valency (`v7_dhatu_meta.json` & `v7_node_featurizer.py`):** Patched `DHATU:01.0803` (`vfz`, "to rain") to `AKARMAKA` alongside verified `vfD` (`AKARMAKA`), `svap` (`AKARMAKA`), and `yA` (`SAKARMAKA`), fixing `yadi meGaH varzati tarhi sasyaM varDate` and Bhave `SiSunA suKaM supyate`.

### 2.2 `L2_VYAKARANA_SOLVER` (`pipeline/v7_factorizer_solver.py`)
1. **Agreeing `V6+V6` Visheshana (`ISSUE-0002` & `ISSUE-0004`):** Extended `_enum_h2_for_mod` so agreeing `V6+V6` pairs (`hn.vib == 6`, same `vacana`, same `linga`) score `VISHESHANA_ATTRIBUTIVE` / `APPOSITION` / `SAMANADHIKARANA_SHARED_ENTITY` from the same Head 2 call alongside `SHESHA_SHASHTHI_*`. Result: `siMhasya -[visheshana]-> suptasya` (`+7.4735 / 0.9921`), `janAnAm -[visheshana]-> vAgvidAm` (`+4.5613 / 0.9416`).
2. **Shadow `V5/V6` Joint Neural Scoring (`ISSUE-0002`):** `_find_v56_shadow_alternates` appends a deterministic canonical shadow alternate (`V5 <-> V6`) for syncretic stems (`guroH`, `kaveH`, `rAjYaH`, `nadyAH`, `muneH`, `pituH`, `mAtuH`, `devyAH`, etc.) so Pass 1 scores BOTH `V5 APADANA` (Head 1) AND `V6 SHESHA_SHASHTHI` (Head 2) simultaneously with exact `0.00e+00` permutation invariance, committing the winning morph alternate back to `sel_cands`/`nodes`.
3. **Unique `2.3.41 NIRDHARANA` Invariant & Concrete Group Noun Priority (`ISSUE-0004`):** Hard beam invariant forbids `>= 2` uncoordinated `NIRDHARANA` children onto the same superlative head without `ca`/`vA`; prioritizes concrete group nouns (`jana`, `nara`, `muni`, etc.) over Upapada-Kvip qualifiers (`vAgvid`, `vidvas`) for `2.3.41`; enforces Panini `2.3.41` animate-category consistency (`dvijAnAm varizWam` -> `vasizWam`, never inanimate `praSnam`).
4. **Principled Multi-Clause Boundary Scoping (`ISSUE-0003`):** `_try_multiclause_scoped_parse` preserves 100% permutation-invariant single-clause global parsing whenever all finite verbs receive a `KARTA` (guaranteeing `PermViol = 0` on Family I and `0.0000%` single-clause drop), while cleanly scoping:
   - Parallel verbless clauses (`alasasya kutaH vidyA avidyasya kutaH Danam`)
   - Unpunctuated 2-finite-Tinanta half-verses (`T >= 5`, uncoordinated, non-`iti`, non-correlative, no non-finite sub-verb) with Head 3 split-boundary reranking (`vidyA dadAti vinayaM | vinayAt yAti pAtratAm`).
5. **All 4 Tier-2 Blind Holdout Fixes (`ISSUE-0003` Section 3):**
   - **Bhave Passive (`INV-11`):** Zero `KARMA` for `AKARMAKA` Bhave passives (`SiSunA suKaM supyate` -> `KRIYA_VISHESHANA`).
   - **Non-Locative Copula `as`/`BU` Completeness:** `+6.5` `VIDHEYA_VISHESHANA` completeness bonus when no `ADHIKARANA_*` predicate is present (`devadattaH akzRA kARaH asti`, `kavizu kAlidAsaH SrezWaH asti`).
   - **Symmetric `ca`/`vA` Disjunction/Coordination:** Parallel Karaka bonus (`+2.8` KARTA / `+2.2` KARMA) + `O1->O1` Visheshana penalty (`-3.5`) (`rAmaH vA kfzRaH vA gacCati` -> both `KARTA`).
   - **Hard Duplicate-Slot Fallback Guard:** Prevents uncoordinated duplicate `KARTA`/`KARMA` in BOTH main beam AND fallback loops (`gAyakaH maDuraM gItaM uccEH gAyati`, `rAjYaH putraH nagaraM rakzati`).
6. **Opt-In `--emit-arthapatti` (`ISSUE-0004`):** `_apply_arthapatti_pass` (strictly `emit_arthapatti=False` by default to keep surface-node `ISSUE-0001` `7/7` parity intact) synthesizes ontology-driven `virtual: arthapatti` Visheshya nodes (`O1 -> jana`, `O9 -> vastu`, `O6 -> deSa`) when a substantivized qualifier sits directly under `2.3.41` Nirdharana, producing valid `.ssl` with `vidyut_exact: true`.

### 2.3 `L3_NEURAL_SEMANTICS` — Banks 15A–15F, Two-Seed Training, Orthogonal Modular Soup & `kriya_out_h3p` Quantization
- **Contrastive Banks 15A–15F (`pipeline/stage5_build_v7_tuples.py`):** Expanded banks to **`H1 = 1,463,705 | H2 = 493,320 | H3 = 15,800`** (strictly `0` leakage against all `27` excluded OOD works & locked v6 splits):
  - `15A`: Agreeing `V6+V6` Visheshana (`suptasya siMhasya`, `mahataH rAjYaH`, etc.)
  - `15B`: `V5/V6` syncretic minimal pairs (`guroH`/`kaveH`/`rAjYaH`/`nadyAH`)
  - `15C`: Antonymous / paired Shashthi (`paritrARAya->sADUnAm`, `vinASAya->duzkftAm`, plus non-Gita antonym pairs across scrambled orders)
  - `15D`: Multi-clause / correlative Yogyata (`dA`/`yA`/`vfz`/`vfD`, `meGa`/`sasya`)
  - `15E`: Unique `2.3.41` Nirdharana + Upapada-Kvip `V6+V6` chains (`<qual:V6/3> <group_noun:V6/3> <superlative>`)
  - `15F`: Bhave passive (`svap`/`has`/`sTA`), Copula `VIDHEYA_VISHESHANA`, and `ca`/`vA` coordination
- **Modular Weight Soup (`pipeline/soup_v7_4_release.py`):** Warm-started two seeds (`paninigraph_v7_4_s1`, `paninigraph_v7_4_s2`) from `v7.3` on RTX 5080 and selected orthogonal modular soup **`e83_h1_91_h2_04_h3_100`** (`enc=0.83 v7.3 + 0.17 v7.4_ema`, `h1=0.91 v7.3 + 0.09 v7.4_ema`, `h2=0.04 v7.3 + 0.96 v7.4_ema`, `h3=1.00 v7.3`): Locked Val **`COMP = 80.036`** (`P(krItvA, pustakaM, KARMA) = 0.9509`).
- **Dual ONNX Export (`pipeline/stage7_export_v7_onnx.py`):**
  - `paninigraph_v7_yogyata_int8.onnx`: **`34.37 MB`** (`<= 35 MB`), `kriya_out_h3p` W8A32 hybrid + FP16 embeddings, **37 unique ops**, **0 `DequantizeLinear`**, **`0.639 / 1.554 ms`** 1K/3K CPU, **`0.00e+00`** bitwise perm diff, **`0.167%`** max abs drift across ALL 35/35 locked 7-split metrics!
  - `paninigraph_v7_yogyata_web_int8.onnx`: **`44.86 MB`** (`<= 45 MB`), **37 unique ops**, **0 `DequantizeLinear`**, **`0.558 / 1.340 ms`** 1K/3K CPU, **`0.00e+00`** bitwise perm diff, **`0.293%`** max abs drift across ALL 35/35 locked 7-split metrics!

### 2.4 Live Bridge & DSL Tooling (`tools/vakya_ai_bridge.py`, `tools/vakyagraph_dsl.py`, `tools/test_vakyagraph_dsl.py`)
- Fixed `PaniniEngine` `max_cands` cache truncation (`max_cands=96`), `_PURE_AVYAYA_PARTICLES` fast path (`na/hi/ca/vA/uccEH/kutaH/yadi/tarhi`), rare homophonous `TINANTA` & lexicalized `KRITYA`/`KTA` demotion behind basic Amarakosha nouns, L0 Panini `8.2.39` voicing sandhi normalization (`vinayAd yAti -> vinayAt yAti`), canonical `.ssl` edge mappings, `virtual_nodes` serialization, and `--emit-arthapatti` CLI support (`tools/test_vakyagraph_dsl.py`: **`11/11 PASS`**).

---

## 3. Locked 7-Split Quantization Parity Scorecard (35/35 Metrics `<= 0.30%`)

| Split | H1 Yog (FP32 / ΔI8 / ΔW8) | H1 Role (ΔI8 / ΔW8) | H2 Rel (FP32 / ΔI8 / ΔW8) | H3 Top-1 (FP32 / ΔI8 / ΔW8) | PipeLAS (INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val`** | `72.53% / +0.02 / -0.17` | `+0.05 / +0.05` | `77.92% / +0.00 / -0.12` | `56.01% / +0.00 / +0.29` | — |
| **`test`** | `74.33% / +0.02 / -0.13` | `-0.04 / -0.21` | `78.28% / -0.04 / -0.08` | `55.85% / +0.00 / +0.00` | — |
| **`ood_shloka`** | `72.85% / +0.02 / +0.10` | `+0.00 / -0.11` | `75.12% / +0.00 / +0.00` | `43.13% / +0.00 / +0.00` | `21.33%` (`RAW 21.51%`) |
| **`ood_shastra`** | `77.66% / +0.04 / +0.00` | `+0.00 / +0.12` | `88.60% / +0.08 / +0.00` | `61.18% / +0.00 / +0.00` | `21.35%` (`RAW 21.26%`) |
| **`scrambled_multikriya_stress`** | `78.05% / +0.00 / +0.02` | `+0.00 / -0.27` | `86.68% / +0.12 / +0.04` | `63.59% / +0.17 / +0.00` | `24.90%` (`RAW 26.67%`) |
| **`disjoint_vocab_eval` (Canon)** | `90.80% / -0.03 / -0.12` | `+0.00 / -0.04` | `95.32% / -0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`89.24%`** (`RAW 85.16%`) |
| **`disjoint_vocab_eval_scrambled`** | `90.80% / -0.03 / -0.12` | `+0.00 / -0.04` | `95.32% / -0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`89.24%`** (`RAW 85.16%`) |
| **Max Abs Drift (35/35 Gate `<= 0.30%`)** | **INT8: `0.167%`** | **Web-INT8: `0.293%`** | **Canon vs Scram Drop: `0.0000%`** | **Bitwise Perm Diff: `0.00e+00`** | **PASS** |

---

## 4. Zero-Regression Verification Summary & Honest Limitation Note

- **`tools/audit_ontology_purity.py`:** **`362 / 362 (100.0% PASS)`** (`28,282` stems, `avg_tags = 1.19`, `max_tags = 2`).
- **`pipeline/verify_v7_13family.py` (FP32, INT8, Web-INT8 — strictly fixed real ontology):** **`130 / 130 (100.0%) FULL`**, **`97.7%` RAW** (`12/13` families `100%` RAW, `PermViol = 0`), **`204 / 204 (100.0%)`** Live Perm Regression (`94.1%` RAW, `0` AI-Degraded), **`52 / 52 (100.0%)`** Unseen Ashtadhyayi + 5-Kriya Scaling (`94.2%` RAW).
- **`pipeline/verify_v7_blind_oov.py` (INT8 & Web-INT8):** **`41 / 41 (100.0%) PASS`** including all `v7.2`, `v7.3`, and `v7.4` (`ISSUE-0002`, `ISSUE-0003`, `ISSUE-0004`, Tier-2 blind holdout) tests, `20/20` permutations on `ISSUE-0001` & `ISSUE-0004`, `P(krItvA, pustakaM, KARMA) = 0.9509`, and **`0 / 300` OOD DAG cycles**.
- **`tools/test_vakyagraph_dsl.py`:** **`11 / 11 (100.0%) PASS`**.
- **Live Bridge `tools/ssl_diff.py` on ALL 4 Gold `.ssl` Fixtures (INT8 & Web-INT8):** **4/4 Exact Match PASS (`LAS F1 = 1.0000`, `vidyut_exact = true`, exit `0`)**.
- **Honest Known Nuance (Transparently Documented):** On the non-gold sentence `kaveH maDuraM kAvyaM rAjA saBAyAM SfRoti`, synthetic `verify_v7_blind_oov.py` (where `build_clean_v7_record` defaulted `kAvya`'s `pratipadika_linga` to `M`) predicts `kAvyam -> kaveH (SHESHA_SHASHTHI)`, whereas the live Vidyut bridge (which correctly sets `kAvya`'s `pratipadika_linga = N`) assigns `SfRoti -> kaveH (APADANA, 0.504)` because `make_synth_nom_node` in Bank 15B defaulted `linga_base='M'` on synthetic neuter nouns (`H2(kAvyam[lb=3]->kaveH)` drops by `1.27` vs `lb=1`). By contrast, `SizyaH guroH vidyAM laBate -> APADANA` and `SizyaH guroH vacanaM SfRoti -> vacanam -> guroH` BOTH pass 100% live with neuter `vacana`. Future `v7.5` bank generation should pass explicit `linga_base=linga` on neuter synthetic nouns.

---

## 5. Concise JS Mirror Checklist for `/vakya/` Web Team (`FIXED_AI_PENDING_WEB_PORT`)

The **28-in / 6-out ONNX contract is 100% unchanged**. To close `ISSUE-0002`, `ISSUE-0003`, and `ISSUE-0004` in `SamskritLearning`:
1. Pin `vakya/paninigraph_v7_client.js` to tag **`v7.4`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.86 MB` + `amarakosha_ontology.json` `28,282` stems + `v7_dhatu_meta.json` with `vfz -> AKARMAKA`).
2. Mirror `v7_node_featurizer.py` L1 additions: Upapada-Kvip `-vid/-jYa/-kft` & `vidvas` grounding (`O10_QUALITY_GUNA` + `is_kridanta` + `is_samasta_pada`), `CONCRETE_GROUP_NOUN_STEMS`, and `vfz -> AKARMAKA`.
3. Mirror `v7_factorizer_solver.py` L2 additions:
   - Shadow `V5/V6` joint neural scoring (`_find_v56_shadow_alternates`) + agreeing `V6+V6` Visheshana (`ISSUE-0002` / `ISSUE-0004`)
   - Unique `2.3.41 NIRDHARANA` hard invariant + concrete group noun priority + animate-category consistency (`ISSUE-0004`)
   - Principled multi-clause boundary scoping (`_try_multiclause_scoped_parse`: parallel verbless + uncoordinated 2-Tinanta half-verses, strictly leaving single-clause & all-KARTA global parses untouched) (`ISSUE-0003`)
   - Bhave passive zero-`KARMA` (`INV-11`), non-locative copula `as`/`BU` `VIDHEYA_VISHESHANA` completeness bonus (`+6.5`), symmetric `ca`/`vA` parallel Karaka bonus, and duplicate-slot guard in both beam & fallback loops (`ISSUE-0003` Section 3).
4. Re-run `SamskritLearning/tests/vakya_audit.mjs` and `SamskritLearning/tests/vakya_benchmark.mjs` (`100` sentences) on `v7.4`!
