# Spec 03: Exhaustive Multi-Dimensional Coverage Cube (Per-Dhatu, Per-Pratipadika, Per-Vakya)

**Purpose:** Eliminate the #1 silent killer of ML datasets — *"we didn't realize the training set lacked this specific variation of a root/stem/construction."*

Every Dhatu, Pratipadika, and Vakya is mapped into a **formal N-Dimensional Coverage Cube** where:
1. Impossible Paninian combinations are explicitly masked as **`ILLEGAL_PANINI`** (never counted as missing),
2. Valid combinations are tracked with exact training support counts (`real_count`, `augmented_count`, `silver_count`, `total_count`), and
3. Any valid cell below its tier quota triggers an automatic entry in `backfill_manifest.json`.

---

## 1. Stratified Vocabulary Tiers (Scaling Across 2,229 Dhatus & 54,643 Pratipadikas)

Full dense cross-products over all 54k stems would be astronomically huge and wasteful. We use **3 formal coverage tiers** defined in `registries/coverage_quotas.yaml`:

| Tier | Scope | Required Coverage Guarantee |
| :--- | :--- | :--- |
| **`TIER_A_CORE`** | Top **500** high-frequency + pedagogically essential Dhatus; Top **2,000** core Pratipadikas (`shabda_kosh.json` core) | **100% 1-way marginal coverage** across all valid dimension values + **>= 90% 2-way pairwise coverage** across critical interacting dimension pairs (`Pairwise Critical Matrix` below). |
| **`TIER_B_STANDARD`** | Remaining **1,729** Dhatus (all `2,229` Dhatupatha entries covered!); Remaining **2,004** curated Pratipadikas (`4,004` total) | **>= 95% 1-way marginal coverage** across all valid dimension values + **>= 75% key 2-way interactions** (e.g., `voice x karmakatva`, `vibhakti x karaka`). |
| **`TIER_C_LONGTAIL`** | Remaining **~50,639** dictionary stems in `kosha_full.json` | **100% Ontology-Class (`O1..O14`) + Declension-Pattern coverage** (each stem has at least 1 valid lexical/ontology profile; rare stems inherit generalization through shared `(ontology_class, declension_stem_type)` embeddings). |

---

## 2. Per-Dhatu 12-Dimensional Variation Cube (`D1` .. `D12`)

Every occurrence of a Dhatu `DHATU:GG.NNNN` in `train.jsonl` increments its 12D profile (`schemas/dhatu_dimension_profile.schema.json`):

| Dim ID | Dimension Name | Canonical Values (Full list in `registries/dimension_axes.yaml`) | Why Missing It Causes Bugs |
| :--- | :--- | :--- | :--- |
| **`D1`** | `upasarga_chain` | `NONE`, `SINGLE_UPASARGA` (per valid upasarga), `DOUBLE_UPASARGA` (`sam+pra`, `sam+ni`, `vi+a`, etc.) | Upasargas flip transitivity, P/A, and meaning (`upavasati`, `samprapte`). |
| **`D2`** | `sanadi_atidesha` | `NONE_AUPADESHIKA`, `NIC`, `SAN`, `YAN`, `YANLUK`, `NAMADHATU` | Causative `Nic` adds a 2nd-case Prayojya-Karta (`1.4.52`); `San` collapses 2 kriyas. |
| **`D3`** | `voice_abhihita` | `KARTARI`, `KARMANI`, `BHAVE` | Akarmaka roots only allow `KARTARI`/`BHAVE`; Sakarmaka must appear in both `KARTARI` & `KARMANI`. |
| **`D4`** | `lakara_tense_mood` | `LAT`, `LAN`, `LRT`, `LOT`, `VIDHILIN`, `LIT`, `LUN`, `LUT`, `ASHIRLIN`, `LRN`, `NON_FINITE_KRIDANTA` | Prevents model overfitting only to `Lat` present tense. |
| **`D5`** | `padi_kartrabhipraya` | `PARASMAIPADA`, `ATMANEPADA_SELF`, `ATMANEPADA_PASSIVE_1_3_13`, `ATMANEPADA_INHERENT` | Guards against `kriyate` P/A confusion and `1.3.72` Ubhayapadi shifts. |
| **`D6`** | `purusha_vacana` | `1_SG`, `1_DU`, `1_PL`, `2_SG`, `2_DU`, `2_PL`, `3_SG`, `3_DU`, `3_PL`, `NA_KRIDANTA` | Prevents 3rd-singular-only bias (crucial for dropped `aham`/`tvam` Karta!). |
| **`D7`** | `kridanta_class` | `NONE_TINANTA`, `KTA`, `KTAVATU`, `SHATRI`, `SHANAC`, `KTVA_LYAP`, `TUMUN`, `KRITYA_TAVYAT_ANIYAR_YAT`, `TRIN_NVUL`, `LYUT_GHAN_KTIN`, `OTHER_KRIT` | Ensures every Dhatu is seen both as finite Tinanta AND across active Kridanta roles. |
| **`D8`** | `kridanta_abhihita` | `NA_TINANTA`, `KARTA`, `KARMA`, `BHAVA`, `KARANA`, `APADANA`, `ADHIKARANA`, `AVYAYA` | Resolves `Kta`/`Lyut`/`Ghan` latent-slot polysemy (`AMB-29`). |
| **`D9`** | `karmakatva_valency_frame` | `AKARMAKA`, `SAKARMAKA_OVERT_KARMA`, `SAKARMAKA_DROPPED_KARMA`, `DVIKARMAKA_BOTH`, `UPASARGA_PROMOTED_KARMA` | Crucial for `Karmani` vs `Bhave` (`AMB-25`) and `Dvikarmaka` (`AMB-15`). |
| **`D10`** | `multi_kriya_role` | `SOLE_KRIYA`, `MAIN_WITH_SUB_KRIYA`, `SUB_PURVAKALA_KTVA`, `SUB_TUMUN`, `SUB_SATI_SAPTAMI`, `ATTRIBUTIVE_VISHESHANA_KRIYA`, `SHARED_ENTITY_CO_KRIYA` | Prevents single-verb bias; directly tests DAG shared-entity attachments (`AMB-27, 28`). |
| **`D11`** | `homonym_sense_id` | `SENSE_1`, `SENSE_2`, ... (from Dhatupatha + Upasarga sense table) | Prevents majority-sense collapse on homonymous roots (`vid`, `as`, `da`, `bhuj`). |
| **`D12`** | `register_and_order` | `PROSE_CANONICAL`, `PROSE_SCRAMBLED`, `SHLOKA_HYPERBATON`, `SHASTRA_NOMINAL`, `ARSHA_EPIC` | Guarantees robustness on poetry (`Anvaya`) and Shastra prose (`AMB-52, 55`). |

### Critical 2-Way Dhatu Pairwise Interactions (Audited for Tier A & B)
1. `D1 (upasarga_chain) x D9 (karmakatva_valency_frame)` — catches Upasarga transitivity flips!
2. `D3 (voice_abhihita) x D9 (karmakatva_valency_frame)` — catches `Karmani` vs `Bhave` with overt vs dropped Karma!
3. `D7 (kridanta_class) x D8 (kridanta_abhihita)` — catches `Kta`/`Lyut`/`Ghan` role polysemy!
4. `D7 (kridanta_class) x D10 (multi_kriya_role)` — catches `Kridanta` as main predicate vs attributive visheshana vs Sati-Saptami!
5. `D2 (sanadi_atidesha) x D9 (karmakatva_valency_frame)` — catches `Nic` double-2nd-case causative frames!
6. `D3 (voice_abhihita) x D10 (multi_kriya_role)` — catches `Ktva` shared-Karta under passive main verb (`ramena ... hatva sita aniyate`)!

---

## 3. Per-Pratipadika 11-Dimensional Variation Cube (`P1` .. `P11`)

Every occurrence of a Pratipadika `PRAT:<slp1>:<idx>` in `train.jsonl` increments its 11D profile (`schemas/pratipadika_dimension_profile.schema.json`):

| Dim ID | Dimension Name | Canonical Values | Why Missing It Causes Bugs |
| :--- | :--- | :--- | :--- |
| **`P1`** | `derivation_vritti` | `RUDHA_SIMPLE`, `KRIDANTA_LIVE`, `KRIDANTA_LEXICALIZED`, `TADDHITANTA`, `SAMASTA_PADA`, `AVYAYA`, `SARVANAMA` | Tracks live-verb vs frozen-noun Kridanta (`AMB-30`) and Vritti types. |
| **`P2`** | `linga_base_vs_used` | `M_AS_M`, `F_AS_F`, `N_AS_N`, `TRI_AS_M`, `TRI_AS_F`, `TRI_AS_N`, `NITYA_LINGA_MISMATCH`, `AVYAYA` | Prevents bogus `Masc -> Neut` errors and trains `Nitya-linga` exceptions (`AMB-37`). |
| **`P3`** | `vibhakti` | `V1`, `V2`, `V3`, `V4`, `V5`, `V6`, `V7`, `V8_SAMBODHANA`, `V0_AVYAYA` | Ensures full case paradigm exposure, not just 1st & 2nd case. |
| **`P4`** | `vacana` | `SG`, `DU`, `PL`, `NA_AVYAYA` | Dual (`Dvivacana`) is severely starved in naive corpora and has heavy `3/4/5` syncretism! |
| **`P5`** | `karaka_or_bhinnartha_role` | All 12 `karaka_vidha` values + all 24 `karaka_bhinnartha` values + `HEAD_VISHEHYA` | Directly measures case-to-role balance (`3rd Karta` vs `3rd Karana`, `6th Karma` vs `6th Shesha`, etc.). |
| **`P6`** | `abhihita_status` | `ABHIHITA_TIN`, `ABHIHITA_KRIT`, `ABHIHITA_TADDHITA`, `ABHIHITA_SAMASA`, `ANABHIHITA`, `NON_KARAKA` | Tracks all 4 Paninian expressors (`2.3.1`). |
| **`P7`** | `visheshana_function` | `NONE_ENTITY`, `ATTRIBUTIVE_VISHESHANA`, `VIDHEYA_PREDICATE`, `VIDHEYA_KARMA`, `KRIYA_VISHESHANA`, `SHARED_BRIDGE_NODE` | Directly covers `AMB-35, 36, 38`. |
| **`P8`** | `samasa_participation` | `NOT_IN_SAMASA`, `PURVAPADA_TP`, `UTTARAPADA_TP`, `KARMADHARAYA`, `BAHUVRIHI`, `DVANDVA`, `AVYAYIBHAVA`, `UPAPADA`, `NESTED_3PLUS` | Ensures stems appear both standalone (`Vigraha`) and inside compounds (`Samasta-pada`). |
| **`P9`** | `taddhita_derivation` | `NONE`, `APATYA_PATRONYMIC`, `MATVARTHIYA`, `BHAVA_TVA_TAL`, `SHAISIKA`, `ABHIHITA_TADDHITA` | Covers `AMB-46, 47`. |
| **`P10`** | `ontology_and_sense_id` | `O1..O14` x `SENSE_k` (`Anekartha` sense index) | Guarantees `go`, `hari`, `artha` are not starved of secondary senses (`AMB-07`). |
| **`P11`** | `syncretism_collision_class` | `UNAMBIGUOUS_FORM`, `CASE_SYNCRETIC`, `NUMBER_SYNCRETIC`, `CATEGORY_TINANTA_COLLISION`, `STEM_HOMONYM_COLLISION` | Guarantees the model practices disambiguating colliding forms (`nagare`, `phalam`, `apadam`, `bhavati`). |

### Critical 2-Way Pratipadika Pairwise Interactions (Audited for Tier A & B)
1. `P3 (vibhakti) x P5 (karaka_or_bhinnartha_role)` — directly tracks `AMB-13..24` case-overloading balance!
2. `P3 (vibhakti) x P4 (vacana)` — ensures Dual (`ramabhyam`, `nagare`) and Plural (`apadam`) are never starved!
3. `P2 (linga_base_vs_used) x P7 (visheshana_function)` — tracks `Trilinga` adjectives and `Nitya-linga` mismatches!
4. `P10 (ontology_and_sense_id) x P5 (karaka_or_bhinnartha_role)` — ensures animate vs inanimate nouns appear in contrasting `Karta` vs `Karana` / `Adhikarana` roles!
5. `P1 (derivation_vritti) x P8 (samasa_participation)` — ensures compounds with Kridanta/Taddhita heads (`putralabha`, `kumbhakara`) are well represented!

---

## 4. Per-Vakya 10-Dimensional Structural Cube (`V1` .. `V10`)

Tracked globally across `train`, `val`, `test`, `ood_shloka`, and `ood_shastra`:
- `V1_kriya_count`: `0_NOMINAL_ONLY`, `1_SINGLE_KRIYA`, `2_DUAL_KRIYA`, `3_PLUS_MULTI_KRIYA`.
- `V2_graph_topology`: `TREE_PROJECTIVE`, `TREE_NON_PROJECTIVE`, `DAG_SHARED_ENTITY`, `MULTI_CLAUSE_DISCONNECTED`.
- `V3_voice_mix`: `ALL_KARTARI`, `ALL_KARMANI`, `ALL_BHAVE`, `MIXED_VOICE_MULTI_KRIYA`.
- `V4_ambiguity_codes`: Multi-hot vector over `AMB-01..AMB-56`.
- `V5_word_order_mode`: `SOV_CANONICAL`, `FREE_PROSE`, `SHLOKA_SCRAMBLED`.
- `V6_ellipsis_adhyahara`: `NONE`, `DROPPED_COPULA`, `DROPPED_KARTA`, `DROPPED_KARMA`, `MULTI_ELLIPSIS`.
- `V7_scope_and_particles`: `NONE`, `NEGATION_NA_MA`, `FOCUS_EVA_API`, `COORD_CA_VA`, `QUOTE_ITI`.
- `V8_context_window`: `ISOLATED_1_SENT`, `LOCAL_3_SENT`, `DISCOURSE_5_PLUS_SENT`.
- `V9_genre_register`: `ITIHASA_PURANA`, `KAVYA_VERSE`, `PROSE_KATHA`, `SHASTRA_BHASHYA`, `PEDAGOGICAL_SUTRA`, `ARSHA_EPIC`.
- `V10_provenance_pillar`: `P1_GOLD`, `P2_AUGMENTED`, `P3_SILVER`, `P4_ADVERSARIAL`, `P4_CALIBRATION`.

---

## 5. Paninian Validity Masking Rule (Zero False Deficits)

Before computing coverage percentage for any Dhatu or Pratipadika, the auditor applies deterministic **Paninian Legality Rules**:
- If `dhatu.karmakatva == AKARMAKA` (and no transitivity-promoting `Upasarga`/`Nic`), mark `D3 = KARMANI` as `ILLEGAL_PANINI`.
- If `D3 in {KARMANI, BHAVE}`, mark `D5 = PARASMAIPADA` as `ILLEGAL_PANINI` (`SUTRA:1.3.13`).
- If `dhatu.padi == P` (strict Parasmaipadi, no `Upasarga` override, `D3 == KARTARI`), mark `D5 = ATMANEPADA_INHERENT` as `ILLEGAL_PANINI`.
- If `pratipadika.is_avyaya == true`, mark `P3 in {V1..V8}` and `P4 in {SG,DU,PL}` as `ILLEGAL_PANINI`.
- If `pratipadika.base_linga in {M, F, N}` (fixed gender, non-visheshana), mark non-native genders in `P2` as `ILLEGAL_PANINI`.

**Coverage Formula:**
```text
Valid_Coverage(entity, axis) = |{ v in Valid(entity, axis) : train_count(entity, axis, v) >= quota(tier, axis) }|
                               -----------------------------------------------------------------------------
                                                           |Valid(entity, axis)|
```
Every uncovered valid cell `(entity, axis, v)` or `(entity, axis1=v1, axis2=v2)` is emitted directly into `backfill_manifest.json` with its exact deficit count!
