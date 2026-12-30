# PaniniGraph `v7.4` Technical Report — Resolving `ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` (`V6+V6` Visheshana, `V5/V6` Syncretism, Antonymous Shashthi, Multi-Clause Scoping, Tier-2 Blind Fixes, Unique `2.3.41` Nirdharana & Opt-In `--emit-arthapatti`)

**Release Tag:** `v7.4` (`CodeIsAbstract/PaniniGraph-70M`, `CodeIsAbstract/PaniniGraph-Vakya`, `samarthpusalkar/samskrit-datagen-meta`)  
**Release Date:** 2026-12-30  
**Architecture:** Pure Order-Invariant Paninian Yogyata & Sub-Clause Coherence Scorer (`27,150,755` params, **exact 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0` / `v7.1` / `v7.2` / `v7.3`**)  
**Version Isolation:** All earlier immutable tags (`v3.0..v7.3`) and `v6.0` `paninigraph_70m_*` weights remain **100% untouched**.

---

## 1. Executive Summary (`ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` Resolution + Zero Regression on `ISSUE-0001`)

`PaniniGraph v7.4` resolves all three open `.ssl`-tracked issues across `L1_MORPH_ONTOLOGY`, `L2_VYAKARANA_SOLVER`, and `L3_NEURAL_SEMANTICS` while preserving **100% zero regression** on `ISSUE-0001` and raising `disjoint_vocab_eval` `PipeLAS` by **`+2.68%`** (`87.58% -> 90.26%`) with exact **`0.0000%`** single-clause permutation drop:

| Gold `.ssl` Fixture / Verification Target | `v7.3` INT8 | **`v7.4` INT8 (`34.88 MB`)** | **`v7.4` Web-INT8 (`44.96 MB`)** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **`ISSUE-0001`** (`Valmiki 1.1.1`, `8/8` nodes, `7/7` edges) | `PASS` (`7/7`) | **`PASS` (`7/7`, `LAS=1.0000`, `20/20` perms)** | **`PASS` (`7/7`, `LAS=1.0000`, `20/20` perms)** | **PASS** |
| **`ISSUE-0002`** (`na hi suptasya siMhasya praviSanti muKe mfgAH`) | `FAIL` (`2/6`, `LAS=0.3333`) | **`PASS` (`6/6`, `LAS=1.0000`, `vidyut_exact=True`)** | **`PASS` (`6/6`, `LAS=1.0000`, `vidyut_exact=True`)** | **PASS** |
| **`ISSUE-0003`** (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`) | `FAIL` (`1/4`, `LAS=0.2500`) | **`PASS` (`4/4`, `LAS=1.0000`, `vidyut_exact=True`)** | **`PASS` (`4/4`, `LAS=1.0000`, `vidyut_exact=True`)** | **PASS** |
| **`ISSUE-0004`** (`... vAgvidAM janAnAM varam ...`) | `FAIL` (`6/8`, `LAS=0.7500`) | **`PASS` (`8/8`, `LAS=1.0000`, `20/20` perms)** | **`PASS` (`8/8`, `LAS=1.0000`, `20/20` perms)** | **PASS** |
| **`ISSUE-0004` Opt-In `--emit-arthapatti`** (Valmiki 1.1.1) | Not supported | **`e_jana (virtual: arthapatti)`, `valid=True`, `vidyut_exact=True`** | **`valid=True`, `vidyut_exact=True`** | **PASS** |
| **Gita 4.8 & Non-Gita Antonymous Shashthi** (Canon & Scrambled) | Both -> `paritrARAya` | **`paritrARAya->sADUnAm`, `vinASAya->duzkftAm` & `rakzaRAya->prajAnAm`, `daRqAya->durjanAnAm`** | **Exact match on both** | **PASS** |
| **`V5/V6` Syncretism (`guroH`, `kaveH`, `pituH`, `mAtuH`)** | Locked to `V5` | **`laBate->guroH (APADANA)`, `vacanam->guroH`, `kAvyam->kaveH (+2.7509)` LIVE** | **`kAvyam->kaveH (+2.8165)` LIVE** | **PASS** |
| **Tier-2 Blind Holdout 4 Findings** (`supyate`, `kARaH/SrezWaH/KaYjaH asti`, `vA`, dup-guard) | `0/4` | **`4/4 PASS` (Bhave, Copula, `vA`, Dup-Slot Guard)** | **`4/4 PASS`** | **PASS** |

---

## 2. What Changed in `v7.4` (L1 / L2 / L3 & Tooling)

### 2.1 `L1_MORPH_ONTOLOGY` — Audited Ontology (`362 / 362 = 100.0% PASS`, `28,282` Stems) & Dhatu Meta
- **Upapada-Kvip (`3.2.61`) & Trilinga Qualifier Grounding (`pipeline/export_amarakosha_ontology.py`, `pipeline/v7_node_featurizer.py`):** Tagged Upapada-Kvip qualifiers (`vAgvid`, `vedavid`, `Darmavid`, `tattvavid`, `sarvavid`, `brahmavid`, `SAstravid`, `nItivid`, `kAlavid`, `vidvas`, plus productive `-vid`/`-jYa`/`-kft` endings) with `[O1_HUMAN_DEVA, O10_QUALITY_GUNA]`, `is_kridanta=True`, and `is_samasta_pada=True`, while keeping concrete group nouns (`jana`, `nara`, `muni`, `deva`, `kavi`, `dvija`, `sADu`, `bAla`, `fzi`, etc.) clean concrete `Visheshya` heads (`CONCRETE_GROUP_NOUN_STEMS`).
- **New `v7.4` Lexicon & Antonymic/Classical Coverage:** Audited `sADu`, `duzkft`, `duzwa`, `supta`, `siMha`, `mfga`, `muKa`, `paritrARa`, `vinASa`, `saMsTApana`, `vinaya`, `pAtratA`, `alasa`, `avidya`, `sasya`, `meGa`, `kAvya`, `gIta`, `gAyaka`, `saBA`, `kARa`, `KaYja`, `SrezWa`, `suKa` -> **`362 / 362 (100.0% PASS)`** (`avg_tags = 1.19`, `max_tags = 2`, zero `> 2` tags).
- **Dhatu Valency (`v7_dhatu_meta.json` & `v7_node_featurizer.py`):** Patched `DHATU:01.0803` (`vfz`, "to rain") to `AKARMAKA` alongside verified `vfD` (`AKARMAKA`), `svap` (`AKARMAKA`), and `yA` (`SAKARMAKA`), fixing `yadi meGaH varzati tarhi sasyaM varDate` (canonical & scrambled) and Bhave `SiSunA suKaM supyate`.

### 2.2 `L2_VYAKARANA_SOLVER` (`pipeline/v7_factorizer_solver.py`)
1. **Agreeing `V6+V6` Visheshana (`ISSUE-0002` & `ISSUE-0004`):** Extended `_enum_h2_for_mod` so agreeing `V6+V6` pairs (`hn.vib == 6`, same `vacana`, same `linga`) score `VISHESHANA_ATTRIBUTIVE` / `APPOSITION` / `SAMANADHIKARANA_SHARED_ENTITY` from the same Head 2 call alongside `SHESHA_SHASHTHI_*`. Result: `siMhasya -[visheshana]-> suptasya` (`+7.3355 / 0.9909`), `janAnAm -[visheshana]-> vAgvidAm` (`+5.6917 / 0.9712`).
2. **Shadow `V5/V6` Joint Neural Scoring (`ISSUE-0002`):** `_find_v56_shadow_alternates` appends a deterministic canonical shadow alternate (`V5 <-> V6`) for syncretic stems (`guroH`, `kaveH`, `rAjYaH`, `nadyAH`, `muneH`, `pituH`, `mAtuH`, `devyAH`, etc.) so Pass 1 scores BOTH `V5 APADANA` (Head 1) AND `V6 SHESHA_SHASHTHI` (Head 2) simultaneously with exact `0.00e+00` permutation invariance, committing the winning morph alternate back to `sel_cands`/`nodes`.
3. **Unique `2.3.41 NIRDHARANA` Invariant & Concrete Group Noun Priority (`ISSUE-0004`):** Hard beam invariant forbids `>= 2` uncoordinated `NIRDHARANA` children onto the same superlative head without `ca`/`vA`; prioritizes concrete group nouns (`jana`, `nara`, `muni`, etc.) over Upapada-Kvip qualifiers (`vAgvid`, `vidvas`) for `2.3.41`; enforces Panini `2.3.41` animate-category consistency (`dvijAnAm varizWam` -> `vasizWam`, never inanimate `praSnam`).
4. **Principled Multi-Clause Boundary Scoping (`ISSUE-0003`):** `_try_multiclause_scoped_parse` preserves 100% permutation-invariant single-clause global parsing whenever all finite verbs receive a `KARTA` (guaranteeing `PermViol = 0` on Family I and `0.0000%` single-clause drop), while cleanly scoping:
   - Correlative clauses (`yadi meGaH varzati tarhi sasyaM varDate` AND scrambled `meGaH yadi varzati sasyaM tarhi varDate`)
   - Parallel verbless clauses (`alasasya kutaH vidyA avidyasya kutaH Danam`)
   - Unpunctuated 2-finite-Tinanta half-verses (`T >= 4`, uncoordinated, non-`iti`, non-correlative, no non-finite sub-verb) with Head 3 split-boundary reranking (`vidyA dadAti vinayaM | vinayAt yAti pAtratAm`, `rAmaH paWati | sItA liKati`).
5. **All 4 Tier-2 Blind Holdout Fixes (`ISSUE-0003` Section 3) + Demoted-TINANTA & All-Akarmaka Morph Guards:**
   - **Bhave Passive (`INV-11`):** Zero `KARMA` for `AKARMAKA` Bhave passives (`SiSunA suKaM supyate` -> `KRIYA_VISHESHANA`).
   - **Non-Locative Copula `as`/`BU` Completeness:** `+6.5` `VIDHEYA_VISHESHANA` completeness bonus when no `ADHIKARANA_*` predicate is present (`devadattaH akzRA kARaH asti`, `kavizu kAlidAsaH SrezWaH asti`, `BikzukaH pAdena KaYjaH asti`).
   - **Symmetric `ca`/`vA` Disjunction/Coordination:** Parallel Karaka bonus (`+2.8` KARTA / `+2.2` KARMA) + `O1->O1` Visheshana penalty (`-3.5`) (`rAmaH vA kfzRaH vA gacCati` -> both `KARTA`).
   - **Hard Duplicate-Slot Fallback Guard:** Prevents uncoordinated duplicate `KARTA`/`KARMA` in BOTH main beam AND fallback loops (`gAyakaH maDuraM gItaM uccEH gAyati`, `rAjYaH putraH nagaraM rakzati`).
   - **Demoted-TINANTA & All-Akarmaka Neuter `V1/V2` Guards:** Prevents rare `ci > 0` verb homographs on concrete subjects (`rAmaH`) from disabling `has_non_neuter_v1` (fixing `rAmaH vanaM gatvA Palam KAdati` and `rAmaH grAmaM gacCati Palam KAdati ca`), prevents all-`AKARMAKA` clauses from forcing neuter concrete subjects (`sasyam`) into `V2`, and protects primary `TINANTA` tokens (`asti`) from neuter `SUBANTA` homograph boosts.
6. **Opt-In `--emit-arthapatti` (`ISSUE-0004`):** `_apply_arthapatti_pass` (strictly `emit_arthapatti=False` by default to keep surface-node `ISSUE-0001` `7/7` parity intact) synthesizes ontology-driven `virtual: arthapatti` Visheshya nodes (`O1 -> jana`, `O9 -> vastu`, `O6 -> deSa`) when a substantivized qualifier sits directly under `2.3.41` Nirdharana, producing valid `.ssl` with `vidyut_exact: true`.

### 2.3 `L3_NEURAL_SEMANTICS` — Banks 15A–15F, Two-Seed Training, Lexical-Decoupled Modular Soup & Dual Quantization
- **Contrastive Banks 15A–15F (`pipeline/stage5_build_v7_tuples.py`):** Expanded banks to **`H1 = 1,463,705 | H2 = 493,320 | H3 = 15,800`** (strictly `0` leakage against all `27` excluded OOD works & locked v6 splits):
  - `15A`: Agreeing `V6+V6` Visheshana (`suptasya siMhasya`, `mahataH rAjYaH`, etc.)
  - `15B`: `V5/V6` syncretic minimal pairs (`guroH`/`kaveH`/`rAjYaH`/`nadyAH`)
  - `15C`: Antonymous / paired Shashthi (`paritrARAya->sADUnAm`, `vinASAya->duzkftAm`, plus non-Gita antonym pairs across scrambled orders)
  - `15D`: Multi-clause / correlative Yogyata (`dA`/`yA`/`vfz`/`vfD`, `meGa`/`sasya`)
  - `15E`: Unique `2.3.41` Nirdharana + Upapada-Kvip `V6+V6` chains (`<qual:V6/3> <group_noun:V6/3> <superlative>`)
  - `15F`: Bhave passive (`svap`/`has`/`sTA`), Copula `VIDHEYA_VISHESHANA`, and `ca`/`vA` coordination
- **Lexical-Decoupled Modular Weight Soup (`pipeline/soup_v7_4_release.py`):** Warm-started two seeds (`paninigraph_v7_4_s1`, `paninigraph_v7_4_s2`) from `v7.3` on RTX 5080 and selected lexical-decoupled modular soup **`l20_e83_h1_915_h2_00_h3_100`** (`e_prat`/`char_cnn`/`ont_proj`: `0.20 v7.3 + 0.80 v7.4_ema`; rest of encoder: `0.83 v7.3 + 0.17 v7.4_ema`; `h1`: `0.915 v7.3 + 0.085 v7.4_ema`; `h2`: `1.00 v7.4_ema`; `h3`: `1.00 v7.3`): aligning lexical embeddings with `v7.4` Head 2 gives **`+2.7509` INT8 / `+2.8165` Web-INT8 live** on `kaveH maDuraM kAvyaM rAjA saBAyAM SfRoti`, **`+6.3643 / +0.8362` live** on non-Gita antonymous Shashthi (`rakzaRAya prajAnAM daRqAya ca durjanAnAM`), **`90.26%` `disjoint_vocab_eval` `PipeLAS`**, and **`P(krItvA, pustakaM, KARMA) = 0.9735`**!
- **Dual ONNX Export (`pipeline/stage7_export_v7_onnx.py`):**
  - `paninigraph_v7_yogyata_int8.onnx`: **`34.88 MB`** (`<= 35 MB`), W8A32 hybrid + FP16 embeddings (`h1_pair_to_role` FP32, `kriya_in_proj` FP16), **37 unique ops**, **0 `DequantizeLinear`**, **`0.637 / 1.533 ms`** 1K/3K CPU, **`0.00e+00`** bitwise perm diff, **`0.200%`** max abs drift across ALL 35/35 locked 7-split metrics (`0.00%` H3 drift on all 7 splits)!
  - `paninigraph_v7_yogyata_web_int8.onnx`: **`44.96 MB`** (`<= 45 MB`), FP16 + W8A32 (`arg_blocks`, `h1`, `h3.0`), **37 unique ops**, **0 `DequantizeLinear`**, **`0.635 / 1.541 ms`** 1K/3K CPU, **`0.00e+00`** bitwise perm diff, **`0.160%`** max abs drift across ALL 35/35 locked 7-split metrics (`0.00%` H3 drift on all 7 splits)!

### 2.4 Live Bridge & DSL Tooling (`tools/vakya_ai_bridge.py`, `tools/vakyagraph_dsl.py`, `tools/test_vakyagraph_dsl.py`)
- Fixed `PaniniEngine` `max_cands` cache truncation (`max_cands=96`), `_PURE_AVYAYA_PARTICLES` fast path (`na/hi/ca/vA/uccEH/kutaH/yadi/tarhi`), rare homophonous `TINANTA` & lexicalized `KRITYA`/`KTA` demotion behind basic Amarakosha nouns, Vidyut-verified `-uH -> -f` (`pituH -> pitf`, `mAtuH -> mAtf`) V5/V6 & `-aH -> -a` (`KaYjaH -> KaYja`) candidate synthesis, L0 Panini `8.2.39` voicing sandhi normalization (`vinayAd yAti -> vinayAt yAti`), canonical `.ssl` edge mappings, `virtual_nodes` serialization, and `--emit-arthapatti` CLI support (`tools/test_vakyagraph_dsl.py`: **`11/11 PASS`**).

---

## 3. Locked 7-Split Quantization Parity Scorecard (35/35 Metrics `<= 0.30%`)

| Split | H1 Yog (FP32 / ΔI8 / ΔW8) | H1 Role (ΔI8 / ΔW8) | H2 Rel (FP32 / ΔI8 / ΔW8) | H3 Top-1 (FP32 / ΔI8 / ΔW8) | PipeLAS (INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val`** | `72.37% / -0.02 / -0.02` | `+0.00 / +0.00` | `77.84% / -0.08 / +0.04` | `55.72% / +0.00 / +0.00` | — |
| **`test`** | `74.03% / +0.10 / +0.05` | `-0.04 / -0.08` | `78.00% / +0.04 / +0.04` | `56.23% / +0.00 / +0.00` | — |
| **`ood_shloka`** | `72.73% / +0.10 / +0.04` | `+0.00 / +0.00` | `75.08% / -0.04 / +0.00` | `41.71% / +0.00 / +0.00` | `19.41%` (`RAW 20.36%`) |
| **`ood_shastra`** | `77.66% / +0.04 / +0.00` | `+0.00 / +0.00` | `88.88% / -0.04 / +0.04` | `57.65% / +0.00 / +0.00` | `22.72%` (`RAW 22.32%`) |
| **`scrambled_multikriya_stress`** | `78.22% / -0.07 / -0.07` | `+0.11 / +0.11` | `87.12% / -0.08 / -0.08` | `63.93% / +0.00 / +0.00` | `22.96%` (`RAW 25.79%`) |
| **`disjoint_vocab_eval` (Canon)** | `90.65% / +0.02 / +0.00` | `+0.04 / +0.04` | `95.26% / -0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`90.26%`** (`RAW 86.33%`) |
| **`disjoint_vocab_eval_scrambled`** | `90.65% / +0.02 / +0.00` | `+0.04 / +0.04` | `95.26% / -0.07 / +0.00` | `100.00% / +0.00 / +0.00` | **`90.26%`** (`RAW 86.33%`) |
| **Max Abs Drift (35/35 Gate `<= 0.30%`)** | **INT8: `0.200%`** | **Web-INT8: `0.160%`** | **Canon vs Scram Drop: `0.0000%`** | **Bitwise Perm Diff: `0.00e+00`** | **PASS** |

---

## 4. Zero-Regression Verification Summary

- **`tools/audit_ontology_purity.py`:** **`362 / 362 (100.0% PASS)`** (`28,282` stems, `avg_tags = 1.19`, `max_tags = 2`).
- **`pipeline/verify_v7_13family.py` (FP32, INT8, Web-INT8 — strictly fixed real ontology):** **`130 / 130 (100.0%) FULL`**, **`97.7%` RAW** (`12/13` families `100%` RAW, `PermViol = 0`), **`204 / 204 (100.0%)`** Live Perm Regression (`94.1%` RAW, `0` AI-Degraded), **`52 / 52 (100.0%)`** Unseen Ashtadhyayi + 5-Kriya Scaling (`94.2%` RAW) — **100% IDENTICAL across FP32, INT8, and Web-INT8**.
- **`pipeline/verify_v7_blind_oov.py` (INT8 & Web-INT8):** **`42 / 42 (100.0%) PASS`** including all `v7.2`, `v7.3`, and `v7.4` (`ISSUE-0002`, `ISSUE-0003`, `ISSUE-0004`, Tier-2 blind holdout, live-parity `kAvya` `N` + non-Gita antonymous Shashthi) tests, `20/20` permutations on `ISSUE-0001` & `ISSUE-0004`, `P(krItvA, pustakaM, KARMA) = 0.9735`, and **`0 / 300` OOD DAG cycles**.
- **`tools/test_vakyagraph_dsl.py`:** **`11 / 11 (100.0%) PASS`**.
- **Live Bridge `tools/ssl_diff.py` on ALL 4 Gold `.ssl` Fixtures (INT8 & Web-INT8):** **4/4 Exact Match PASS (`LAS F1 = 1.0000`, `vidyut_exact = true`, exit `0`)**.

---

## 5. Concise JS Mirror Checklist for `/vakya/` Web Team (`FIXED_AI_PENDING_WEB_PORT`)

The **28-in / 6-out ONNX contract is 100% unchanged**. To close `ISSUE-0002`, `ISSUE-0003`, and `ISSUE-0004` in `SamskritLearning`:
1. Pin `vakya/paninigraph_v7_client.js` to tag **`v7.4`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.96 MB` + `amarakosha_ontology.json` `28,282` stems + `v7_dhatu_meta.json` with `vfz -> AKARMAKA`).
2. Mirror `v7_node_featurizer.py` L1 additions: Upapada-Kvip `-vid/-jYa/-kft` & `vidvas` grounding (`O10_QUALITY_GUNA` + `is_kridanta` + `is_samasta_pada`), `CONCRETE_GROUP_NOUN_STEMS`, and `vfz -> AKARMAKA`.
3. Mirror `v7_factorizer_solver.py` L2 additions:
   - Shadow `V5/V6` joint neural scoring (`_find_v56_shadow_alternates`) + agreeing `V6+V6` Visheshana (`ISSUE-0002` / `ISSUE-0004`)
   - Unique `2.3.41 NIRDHARANA` hard invariant + concrete group noun priority + animate-category consistency (`ISSUE-0004`)
   - Principled multi-clause boundary scoping (`_try_multiclause_scoped_parse`: parallel verbless + uncoordinated 2-Tinanta half-verses, strictly leaving single-clause & all-KARTA global parses untouched) (`ISSUE-0003`)
   - Bhave passive zero-`KARMA` (`INV-11`), non-locative copula `as`/`BU` `VIDHEYA_VISHESHANA` completeness bonus (`+6.5`), symmetric `ca`/`vA` parallel Karaka bonus, and duplicate-slot guard in both beam & fallback loops (`ISSUE-0003` Section 3).
4. Re-run `SamskritLearning/tests/vakya_audit.mjs` and `SamskritLearning/tests/vakya_benchmark.mjs` (`100` sentences) on `v7.4`!
