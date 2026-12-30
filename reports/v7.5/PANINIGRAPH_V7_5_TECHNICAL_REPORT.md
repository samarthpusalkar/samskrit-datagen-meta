# PaniniGraph `v7.5` Technical Report — Standalone Contract Maximization (`ISSUE-0005`: Structural `2.2.24` Bahuvrihi, `<UNK>` Word-Dropout & `Gate V7.5-OOV`, Cross-POS Shadow Lattice, Single-Vakya Mahavakya, `2x2` Adjective Pairing & Ashtadhyayi Valency)

**Release Date:** 2026-12-31  
**Model Line:** `PaniniGraph v7.5` (`paninigraph_v7_yogyata_*.onnx`, `27,150,755` params, **exact locked 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0..v7.4`**)  
**Primary Issue:** [`ISSUE-0005`](../../issues/ISSUE-0005_v75_standalone_contract_samasa_oov_homographs_and_valency.md)  
**Immutable Earlier Releases Preserved Untouched:** `v7.4`, `v7.3`, `v7.2`, `v7.1`, `v7.0`, `v6.0` (`paninigraph_70m_*`), `v5.1`, `v5.0`, `v4.0`, `v3.0`.

---

## 1. Executive Summary & Release Scorecard

`PaniniGraph v7.5` maximizes standalone performance within the **locked `28-in / 6-out` order-invariant ONNX contract** (no recursive sandhi/samasa redesign) across all 5 workstreams of `ISSUE-0005` plus Workstream 3D single-vakya Mahavakya scoping (`Valmiki Ramayana 1.1.3`), while upholding strict **Ashtadhyayi Paninian integrity** (never overfitting Paninian defects in raw fixtures).

| Verification Gate | Target | `v7.5` INT8 (`34.92 MB`) | `v7.5` Web-INT8 (`42.21 MB`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Locked ONNX Contract (`28-in / 6-out`, 0 `DequantizeLinear`)** | `37` ops, `<=35 / <=45 MB` | **`34.92 MB` (`37` ops, 0 Deq)** | **`42.21 MB` (`37` ops, 0 Deq)** | **PASS** |
| **Val Composite Score (`H1/H2/H3` Soup `v75_s1_s2_best_50_50`)** | `> v7.4 (79.806)` | **`80.610` (`+0.804`)** | **`80.610` (`+0.804`)** | **PASS** |
| **Gate `V7.5-OOV` (`30%` `<UNK>` stem masking on H1/H2/H3)** | `max_drop < 1.50%` | **`1.159%` max drop** (`H1:-0.48%, H2:0.52%, H3:1.16%`) | **`1.159%` max drop** | **PASS** |
| **Ontology Purity (`tools/audit_ontology_purity.py`)** | `100%` | **`403/403 (100.0%)`** (`28,305` stems, `avg=1.19`) | **`403/403 (100.0%)`** | **PASS** |
| **Gold `.ssl` Regression (`ISSUE-0001..0004`, `tools/ssl_diff.py`)** | `4/4` Exact | **`4/4 PASS` (`LAS=1.0000`)** | **`4/4 PASS` (`LAS=1.0000`)** | **PASS** |
| **`ISSUE-0005` Gold `.ssl` (Paninian-Corrected / Raw)** | `6/6` Corrected | **`6/6 PASS` Corrected** (`3/6` Exact + `2/6` `LAS=1.00` + `1/6` `1.4.49` on Raw) | **`6/6 PASS` Corrected** | **PASS** |
| **Valmiki Ramayana 1.1.3 Single-Vakya Mahavakya** | `1` vakya, `4` `ext:samuccaya` | **`1` vakya (`20` nodes, `20` edges, `vidyut_exact=True`)** | **`1` vakya (`20` nodes, `20` edges, `vidyut_exact=True`)** | **PASS** |
| **GATE V7-1: Bitwise Permutation Diff (`onnx_max_perm_diff`)** | `0.0` | **`0.00e+00`** | **`0.00e+00`** | **PASS** |
| **GATE V7-1: `disjoint_vocab_eval` Canon vs Scram Drop** | `>= 90%`, `0.0%` drop | **`90.21%` vs `90.21%` (`0.0000%` drop)** | **`90.21%` vs `90.21%` (`0.0000%` drop)** | **PASS** |
| **13-Family Unmasked Audit (Fixed Ont, 130 tests)** | `100%` FULL | **`130/130 (100.0%)` FULL** (`PermViol=0`) | **`130/130 (100.0%)` FULL** (`PermViol=0`) | **PASS** |
| **204-Permutation Live Regression Suite** | `204/204 (100%)` | **`204/204 (100.0%)` FULL** | **`204/204 (100.0%)` FULL** | **PASS** |
| **Unseen Ashtadhyayi + 5-Kriya Scaling Suite** | `52/52 (100%)` | **`52/52 (100.0%)` FULL** | **`52/52 (100.0%)` FULL** | **PASS** |
| **Blind OOV + `v7.2`/`v7.3`/`v7.4` Adversarial Suite** | `42/42 (100%)` | **`42/42 (100.0%)`** (`0/300` DAG cycles) | **`42/42 (100.0%)`** (`0/300` DAG cycles) | **PASS** |
| **CPU Latency (1-Kriya / 10-word 3-Kriya)** | `< 2.5 ms` | **`0.711 ms / 1.638 ms`** | **`0.701 ms / 1.630 ms`** | **PASS** |
| **Val Parity Drift (`H1..H3` max abs)** | `<= 0.30%` | **`0.080%`** | **`0.080%`** | **PASS** |
| **Locked 7-Split Parity (ALL `35/35` Metrics)** | `<= 0.30%` | **`0.248%` max abs (35/35)** | **`0.207%` max abs (35/35)** | **PASS** |
| **DSL & Repo Schema Unit Tests** | `100%` | **`12/12` `test_vakyagraph_dsl.py` + `validate_schemas.py` PASS** | — | **PASS** |

---

## 2. Workstreams Implemented (`WS-1..WS-5` + `WS-3D`)

### WS-1: Common Samasa Grounding & Structural `2.2.24` vs `2.4.26` Bahuvrihi (`L1 + L2 + L3`)
- **WS-1A (`pipeline/v7_node_featurizer.py`, `pipeline/v7_factorizer_solver.py`):** Replaced the static 25-stem `BAHUVRIHI_STEMS` bottleneck with structural **Panini `2.2.24` vs `2.4.26`** Bahuvrihi detection: when a compound's Uttarapada has fixed lexical gender (`tail_fixed_linga`, e.g., `netra` `N`, `O4_BODY_PART`) and its inflected `linga_used` diverges from `tail_fixed_linga` (or agrees with an animate `O1/O2` head noun in `(vb, vac)` such as `yoDam m.2.1`), the compound deterministically activates `mod_is_samasa_bahuvrihi = 1.0` and `O10_QUALITY_GUNA = 1.0` (`viSAlanetram -> yoDam`).
- **WS-1B (`resolve_compound_tail_full`):** Prioritizes grounded `p_vocab + ont_map` Uttarapadas first (preserving `mahArAjaputra -> putra`), then falls back to qualifier/Kta Uttarapadas (`-aBiyukta`, `-nirata`, `-rata`, `-yukta`, `-anvita`, `-sampanna`, `-upeta`, `-parAyaRa`, `-tatpara`, `-priya`, etc.) inheriting `O10_QUALITY_GUNA` across all cases including `V6+V6` (`tezAm -> nityABiyuktAnAm`). Fixed `tools/vakya_ai_bridge.py` `-AnAm/-ARAm` suffix fallback to produce `m/n.6.3`.
- **WS-1C (`2.1.36` `-arTAya` & `5.4.43` `-SaH`):** Grammaticalized `-arTAya` compounds lock to `TADARTHYA_PRAYOJANA` on the Kriya (exempt from duplicate-`V4` penalties and protected from `V4+V4` Visheshana hijacking); productive `-SaH` Taddhita adverbs (`ekaSaH`, `kramaSaH`, `sarvaSaH`, etc.) featurize as `AVYAYA` (`KRIYA_VISHESHANA`).

### WS-2: First-Class `<UNK>` / OOV Word-Dropout & Ontology Purity (`L3 Training + L1`)
- **WS-2A (`pipeline/stage6_train_v7.py`):** Added stochastic `node_prat_id -> 1 (<UNK>)` word-dropout during training on SUBANTA nominals (`p_simple = 0.22`, `p_comp_stem = 0.35`, `p_comp_both = 0.10`), forcing `E_lex` to rely on compositional `CharCNN + node_compound_tail_id + node_ont_mh + node_vritti_flags + morph`.
- **WS-2B (`Gate V7.5-OOV`):** Evaluated on held-out `val` under `30%` `<UNK>` masking (`seed=75`):
  - `H1 Yogyata Acc`: `81.473% -> 81.955%` (`drop = -0.482%`)
  - `H1 Role Acc`: `87.389% -> 87.212%` (`drop = +0.177%`)
  - `H2 Att Acc`: `87.122% -> 86.616%` (`drop = +0.506%`)
  - `H2 Rel Acc`: `86.720% -> 86.198%` (`drop = +0.522%`)
  - `H3 Top-1 Acc`: `69.225% -> 68.067%` (`drop = +1.159%`)
  - **`max_drop = 1.159% < 1.50%` -> `PASS`!**
- **WS-2C (`pipeline/export_amarakosha_ontology.py`, `tools/audit_ontology_purity.py`, `pipeline/stage5_build_v7_tuples.py`):** Exported `28,305` stems (`avg_tags=1.19`, `max_tags=2`), audited **403/403 (100.0% PASS)** including `yogakzema -> [O13_ABSTRACT_VALUE_GOAL]` (`linga: n` per `Panini 2.4.17`), Rudha `hita`/`ahita`/`pavitra`, `maDura`, `utpala`, `SaraRa`, `praSna`, `cAritra`, `samarTa`, `ekapriyadarSana`. Rebuilt Stage 5 v7.5 banks (`16A..16D`) with true Kosha `linga_base` (`H1_train=2,234,747 / bank=1,547,183`; `H2_train=852,833 / bank=555,133`; `H3_train=123,100 / bank=17,500`).

### WS-3 & WS-3D: Cross-POS Shadow Lattice, Hard `1.4.101–108`, Enclitics & Single-Vakya Mahavakya
- **WS-3A (`1.4.101–108`):** Hard `_abhi_v1_agreement_ok` on finite `TINANTA` and `V1` `KTA/KTAVATU/KRITYA` predicates (enforcing purusha + vacana agreement, plus blocking 3rd-person neuter `N.1.1` under 1st/2nd-person active verbs so `SaraRam` under `Lot 2SG vraja` cleanly resolves to `N.2.1`).
- **WS-3B (`2.3.37` Cross-POS `-ti` Sati-Saptami & `SHATRI/SHANAC`):** Synthesizes `SHATRI M/N.7.1` on `-ti` forms in `tools/vakya_ai_bridge.py` + resolves `gurO -> guru M.7.1`, selects `sati_shatr` when another unambiguous finite verb + `V7.SG` nominal coexist (`gurO AgacCati SizyAH uttizWanti`), and extends Stage 5 Rule 4 (`SAMANADHIKARANA_SHARED_ENTITY`) to all non-V7 `SHATRI/SHANAC`.
- **WS-3C (`8.1.20` Enclitics & `L1` Hygiene):** Enclitic `mA` (`asmad V2.1` vs prohibitive `mA`), `te` (`yuzmad V4/V6` vs `tad M.1.3`), `kaH -> kim M.1.1`, Lot 2SG verb preference (`vraja`), V8 Sambodhana guard, halanta root-kvip guard, zero-width char stripping, `8.3.34` `-Sca`/`-ScE` split & `6.1.114` `ko/so/yo -> kaH/saH/yaH`.
- **WS-3D (Single-Vakya Mahavakya DP Scoping & `AMB-30` Rudha Adjectives):** Generalized `Case B` DP scoping to `K >= 2` parallel verbless interrogative sub-clauses inside **ONE single `.ssl` vakya** (`virtual: nitya_adhyahara` `[asti]` `kriya.sub { clause: sub }` linked via `ext:samuccaya` to `kriya.primary`, never split into separate vakyas!). Verified live on Valmiki Ramayana 1.1.3 (`1` vakya, `20` nodes, `20` edges, `1` `kriya.primary`, `4` `kriya.sub`, `4` `ext:samuccaya`, `validate_vkg=OK`, `vidyut_exact=True`). Treated Rudha `hita`/`ahita`/`pavitra` as `O10` entities (`VIDHEYA_VISHESHANA`) and disambiguated `yukta` (`07.0007`) with overt `V3`.

### WS-4 & WS-5: `2x2` Adjective Pairing & Ashtadhyayi Valency Completeness
- **WS-4A/B:** `(vib, vac)`-scoped Trilinga gender selection (`nIlam`/`maDuram` -> `N.2.1` matching `utpalam`/`Palam`), balanced `2x2` modifier pairing penalty, concrete head priority over `KRITYA`/`SHATRI`/ordinals, `O6_PLACE_SPACE` apposition, and removal of active `dfS` (`paSyati`) from copula `VIDHEYA_VISHESHANA` (fixing `bAlakaH -[visheshana]-> sundaraH` while preserving passive `dfSyate`).
- **WS-5A (`1.4.51` Dvikarmaka Karmani):** `_violates_hard_invariant` permits 1 `V1` Abhihita Karma + 1 `V2` Anukta Karma simultaneously with `+3.0` Akanksha completeness bonus (`SizyeRa guruH praSnaM pfcCyate`), fixed-masculine `-am` guard (`linga_base == 1`), and **`tools/vakyagraph_dsl.py` `tin_karmani` `@abhihita` guard** ensuring ONLY the `V1` Karma receives `@abhihita` (never `V2` Anukta Karma or `VIDHEYA_KARMA`).
- **WS-5B/C:** `VIDHEYA_KARMA` under **Panini `1.4.49`** (`vraja -> mAm [karma], SaraRam [karma { sub: vidheya }]` without Dvikarmaka hacks), `2.3.66` `LYUT_GHAN_KTIN` `V3+V6` governance, contrastive `na` antonym guard, and `3.4.70–72` dual-voice Kta passive flip with overt `V3` agent.

---

## 3. Training, Soup & Group-32 W8A32 ONNX Quantization

1. **Two-Seed Training + Soup (`pipeline/soup_v7_5_release.py`):**
   - `paninigraph_v7_5_s1` (6 epochs, `lr=1.3e-4`, `seed=7501`): best Val `COMP = 80.408`
   - `paninigraph_v7_5_s2` (7 epochs, `lr=1.0e-4`, `seed=7502`): best Val `COMP = 80.290`
   - **Winning Soup `v75_s1_s2_best_50_50`:** `0.50 * s1_best + 0.50 * s2_best` -> **`COMP = 80.610`** (`H1=81.473%`, `H1_role=87.389%`, `H2_att=87.122%`, `H2_rel=86.720%`, `H3=69.225%`; **`+0.804`** over `v7.4`'s `79.806`).
2. **LOO-Guided Hybrid FP16 + Group-32 W8A32 Quantization (`pipeline/stage7_export_v7_onnx.py`):**
   - Uses ONLY standard opset-9+ `Cast`/`Mul`/`Reshape` (zero `DequantizeLinear`, exact **37 unique ops**, 100% WASM/WebGPU-safe).
   - **Compact INT8 (`34.92 MB <= 35.0 MB`):** FP16 on LOO-sensitive `kriya_in_proj`, `arg_in_proj`, `arg_blocks.1`, `h3_clause/cross.0/{qkv,out_proj,w_down}`, heads, & `e_dhatu`; group-32 W8A32 (FP16 scales) on remaining `kriya/arg/h3` layers; per-channel W8A32 on `h1/h2/e_prat`. Achieves **`0.080%`** Val max drift and **`0.248%`** max drift across ALL `35/35` locked 7-split metrics!
   - **Web-INT8 (`42.21 MB <= 45.0 MB`):** FP16 on all `arg_blocks`, `kriya_blocks.1`, `h3_clause_layers`, `h3_cross_layers`, heads, & `e_dhatu`; per-channel W8A32 on `kriya_blocks.0`, `h1`, `h2`, & `e_prat`. Achieves **`0.080%`** Val max drift and **`0.207%`** max drift across ALL `35/35` locked 7-split metrics!

---

## 4. Locked 7-Split Scorecard (`FP32` vs `INT8` vs `Web-INT8`)

| Split | H1 Yog (INT8) | ΔI8 / ΔWeb | H1 Role ΔI8 / ΔW | H2 Rel (INT8) | ΔI8 | H3 Top-1 (INT8) | ΔI8 / ΔW | PipeLAS (INT8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | `72.88%` | `+0.00 / +0.00` | `+0.04 / +0.04` | `78.20%` | `+0.08` | `54.25%` | `+0.00 / +0.00` | — |
| **`test`** | `74.03%` | `+0.02 / +0.00` | `+0.04 / +0.08` | `79.20%` | `-0.08` | `56.06%` | `+0.00 / +0.00` | — |
| **`ood_shloka`** | `72.62%` | `-0.09 / -0.09` | `+0.00 / +0.00` | `75.36%` | `+0.00` | `44.08%` | `+0.00 / +0.00` | `18.21%` (`RAW 20.08%`) |
| **`ood_shastra`** | `77.91%` | `+0.25 / +0.21` | `-0.12 / -0.12` | `89.52%` | `+0.04` | `61.18%` | `+0.00 / +0.00` | `21.04%` (`RAW 21.49%`) |
| **`scrambled_multikriya_stress`** | `78.13%` | `-0.02 / -0.07` | `-0.11 / -0.11` | `86.84%` | `+0.00` | `63.93%` | `+0.17 / +0.17` | `21.47%` (`RAW 24.22%`) |
| **`disjoint_vocab_eval`** | `91.28%` | `+0.00 / +0.00` | `+0.00 / +0.00` | `94.72%` | `+0.00` | `100.00%` | `+0.00 / +0.00` | **`90.21%`** (`RAW 86.54%`) |
| **`disjoint_vocab_eval_scrambled`** | `91.28%` | `+0.00 / +0.00` | `+0.00 / +0.00` | `94.72%` | `+0.00` | `100.00%` | `+0.00 / +0.00` | **`90.21%`** (`drop = 0.0000%`) |

---

## 5. Strict Paninian Integrity Audit on `issues/fixtures/ISSUE-0005_gold.ssl`

Raw `issues/fixtures/ISSUE-0005_gold.ssl` was left **100% unmodified**, and `v7.5` was explicitly engineered **NOT** to fit 4 Ashtadhyayi defects/ambiguities present in that raw fixture (documented in full with verbatim `ssl_diff.py` tables in [`ISSUE-0005` Section 7](../../issues/ISSUE-0005_v75_standalone_contract_samasa_oov_homographs_and_valency.md)):
1. **Vakya #1 (`yogakzemam`):** Raw gold marks `linga: m`; **Panini `2.4.17`** (*sa napuMsakam*) mandates neuter **`linga: n`** for Samahara Dvandva `yogakzemam`.
2. **Vakya #3 (`uttizWanti`):** Raw gold marks `prefix: ut`; **Panini `1.4.59`** (*upasargAH kriyAyoge*) mandates canonical Pradi upasarga **`ud`** (`ut` is surface sandhi via `8.4.55`).
3. **Vakya #3 (`sati_shatr` `AgacCati`):** Raw gold omits `@abhihita` on `k1 -[karta]-> e1`; **Panini `3.4.67`** (*kartari kft*) mandates **`@abhihita`** on the Karta expressed by `Satf`.
4. **Vakya #5 (`sarvaDarmAn parityajya mAm ekaM SaraRaM vraja`):** `vraj` (`01.0286`) is Sakarmaka under **Panini `1.4.49`** (*kartur IpsitatamaM karma*, NOT `1.4.51` Dvikarmaka), cleanly governing `mAm` (`karma`) + `SaraRam` (`karma { sub: vidheya }`); `ekam` is Trilinga gender-syncretic (`4.1.2`) between `m.2.1` (*mAm ekam*) and `n.2.1` (*ekam SaraRam*), and `v7.5` emits the Paninian-valid `e4:SaraRam -[visheshana]-> e3:ekam` without any hard-coded `ekam` gender hack.

Against the **Paninian-corrected gold**, `PaniniGraph v7.5` achieves **`6/6 Exact Match: PASS` (`LAS F1 = 1.0000`)** identically on BOTH `onnx_int8` and `onnx_web_int8`.
