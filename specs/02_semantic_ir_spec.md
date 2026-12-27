# Spec 02: Formal Bidirectional Vakya Semantic Graph IR

This specification defines the canonical Intermediate Representation (IR) shared between:
- **Decoding (`Vakya -> IR`)**,
- **Encoding (`IR + Vivaksha Dials -> Vakya`)**,
- **The Training Dataset (`schemas/vakya_sample.schema.json`)**, and
- **The UI / Verification Workbench** (aligned 1-to-1 with `Subanta [Avyaya | Taddhitanta | Kridanta | Samasta-pada] | Tinanta` and `Karakartha / Karaka-bhinnartha / Visheshana`).

---

## 1. Two-Layer Record Design (Input Lattice + Gold Semantic Graph)

Every dataset sample is a JSON object with **five top-level blocks**:
1. `meta`: Unique `sample_id`, `source_group_id` (split-leakage key), `provenance_pillar` (`P1_GOLD`, `P2_AUGMENTED`, `P3_SILVER`, `P4_ADVERSARIAL`, `P4_CALIBRATION`), `register`, `word_order_mode`, `context_window_ids`, `panini_deviation`.
2. `tokens`: Ordered sequence of segmented SLP1 padas (`tok_0 .. tok_{n-1}`), each carrying:
   - `surface_slp1`, `quote_span_id` (if frozen citation), `compound_split_slp1` (if `Samasta-pada` components are provided),
   - `candidates`: Complete Vidyut/Panini **legal morphological candidate lattice** (`cand_0 .. cand_{k-1}`).
3. `gold_graph`: The resolved Semantic DAG:
   - `nodes`: Selected readings (plus explicit `ADHYAHARA` virtual nodes for dropped copula/pronouns when needed),
   - `kriya_frames`: One structured 3-bucket frame per active Kriya node (`Tinanta` or live `Kridanta`),
   - `edges`: Full directed labeled edge list (DAG — shared entities like `shriramam` can have incoming edges from multiple Kriyas!),
   - `samasa_trees`: Recursive binary parse trees for every `Samasta-pada` node,
   - `vivaksha_dials`: Explicit encoding parameters so the Paninian Encoder can deterministically reproduce `surface_slp1` from `gold_graph`.
4. `soft_targets` (mandatory for `CLASS_III_IRREDUCIBLE` records, optional otherwise): Calibrated probability distribution over multiple valid parses (`parse_hypotheses[]` summing to `1.0`).
5. `audit_tags`: Precomputed dimensional tags (`dhatu_slices[]`, `pratipadika_slices[]`, `vakya_dims`, `ambiguity_codes[]`, `sutra_ids[]`) consumed directly by `tools/coverage_auditor.py` and `tools/error_tracer.py`.

---

## 2. Recursive Pada Model (Aligned with Linguistic Structure)

Every candidate reading `m_{i,k}` belongs to one of two top-level `pada_kind` types:

### 2.1 `TINANTA`
- `upasargas_slp1`: Ordered list of 0..3 SLP1 prefixes (e.g. `["sam", "pra"]`).
- `dhatu_id`: Canonical `DHATU:GG.NNNN` (`dhatu_kosh.json`).
- `derivation_origin`: `AUPADESHIKA` | `ATIDESHIKA`.
- `sanadi_chain`: Ordered list of `[]` or `["nic", "san", "yan", "yanluk", "kyac", "kyan", "kamac"]`.
- `yak_flag`: Boolean (presence of `3.1.67` `yak`).
- `padi`: `P` (Parasmaipada) | `A` (Atmanepada).
- `karmakatva`: `AKARMAKA` | `SAKARMAKA` | `DVIKARMAKA` (computed *after* `upasargas_slp1` + `sanadi_chain`!).
- `lakara`: `LAT | LIT | LUT | LRT | LOT | LAN | VIDHILIN | ASHIRLIN | LUN | LRN`.
- `purusha`: `1` (Prathama) | `2` (Madhyama) | `3` (Uttama).
- `vacana`: `1` (Eka) | `2` (Dvi) | `3` (Bahu).
- `abhihita_slot`: `KARTA | KARMA | BHAVA` (strictly 1-hot!).
- `sense_id`: Disambiguated `(upasarga* + dhatu)` lexical sense ID.

### 2.2 `SUBANTA`
Carries composable boolean derivation flags (`vritti_flags`):
- `is_avyaya`: Boolean (indeclinable / `Ktva` / `Lyap` / `Tumun` / `Nipata` / `Upapada`).
- `is_kridanta`: Boolean — if true, carries nested `kridanta_spec`:
  - `upasargas_slp1`, `dhatu_id`, `sanadi_chain`, `kridanta_pratyaya_slp1`, `kridanta_abhihita_slot` (`KARTA | KARMA | KARANA | SAMPRADANA | APADANA | ADHIKARANA | BHAVA | AVYAYA`), `is_live_kriya` (true = opens a `kriya_frame`; false = `RUDHA/YOGARUDHA` lexicalized noun).
- `is_taddhitanta`: Boolean — if true, carries nested `taddhita_spec`:
  - `base_pratipadika_id`, `taddhita_pratyaya_slp1`, `taddhita_artha_code`, `abhihita_by_taddhita` (optional karaka absorbed per `2.3.1`).
- `is_samasta_pada`: Boolean — if true, carries `samasa_tree_ref` pointing to a recursive binary tree whose leaves are `SUBANTA` or `KRIDANTA` stems!
- Core Subanta inflection fields:
  - `pratipadika_id`: Canonical `PRAT:<slp1>:<homonym_idx>`.
  - `pratipadika_linga`: Base dictionary linga (`M | F | N | TRI | AVY | NITYA_M | NITYA_F | NITYA_N`).
  - `pada_linga`: Realized linga in sentence (`M | F | N | AVY`).
  - `pada_vibhakti`: `1..7 | 8 (Sambodhana) | 0 (Avyaya)`.
  - `pada_vacana`: `1 | 2 | 3 | 0 (Avyaya)`.
  - `ontology_classes`: List of Amarakosha classes (`O1..O14`).
  - `sense_id`: Lexical sense index.

---

## 3. Three-Bucket Kriya Frame (Direct Correspondence to Paninian Analysis)

Every active Kriya node (`Tinanta` OR `Subanta` with `kridanta_spec.is_live_kriya == true`) owns a `kriya_frame` partitioned into **3 strictly separated buckets**:

1. **`karakartha[]` (Direct Karaka Arguments):**
   - `karaka_vidha`: `KARTA | PRAYOJAKA_KARTA | PRAYOJYA_KARTA | KARMA | PRADHANA_KARMA | GAUNA_KARMA | KARANA | SAMPRADANA | APADANA | ADHIKARANA_AUPASHLESHIKA | ADHIKARANA_VAISHAYIKA | ADHIKARANA_ABHIVYAPAKA`.
   - `abhihita_status`: `ABHIHITA_BY_TIN | ABHIHITA_BY_KRIT | ABHIHITA_BY_TADDHITA | ABHIHITA_BY_SAMASA | ANABHIHITA`.
   - `karakatva_nirnaya_hetu`: Exact Paninian justification object `{ sutra_id, rule_summary }` (e.g., `SUTRA:2.3.18` "Anabhihita Karta by Tin -> Tritiya", `SUTRA:2.3.65` "Karma of Kridanta -> Shashthi", `SUTRA:1.4.46` "Adhi+Stha promotes Adhikarana to Karma").
   - `target_node_id`: Node ID of the argument (or `ADHYAHARA` virtual node).

2. **`karaka_bhinnartha[]` (Non-Karaka Dependencies):**
   - `relation_type`: `SHESHA_SHASHTHI_SVASVAMI | SHESHA_SHASHTHI_AVAYAVA | SHESHA_SHASHTHI_JANYAJANAKA | SHESHA_SHASHTHI_VIKARA | SHESHA_SHASHTHI_OTHER | UPAPADA_VIBHAKTI | HETU | TADARTHYA_PRAYOJANA | KRIYA_VISHESHANA | ATYANTASAMYOGA_KALA_ADHVA | APAVARGA | SAHAYUKTA | ANGAVIKARA | ITTHAMBHUTA_LAKSHANA | NIRDHARANA | ANADARA | SATI_SAPTAMI_FRAME | NIMITTA | KRIYA_SUBORDINATION_PURVAKALA | KRIYA_SUBORDINATION_HETU_TUMUN | KRIYA_SUBORDINATION_SAMAKALA | NEGATION_PRASAJYA | NEGATION_PARYUDASA | PARTICLE_FOCUS | COORDINATION_CA_VA | QUOTATION_ITI`.
   - `hetu_sutra_id`: Canonical `SUTRA:*`.
   - `source_node_id` / `target_node_id`.

3. **`visheshana[]` (Modifiers & Samanadhikarana Links):**
   - `modifier_role`: `VISHESHANA_ATTRIBUTIVE | VIDHEYA_VISHESHANA | VIDHEYA_KARMA | APPOSITION | SAMANADHIKARANA_SHARED_ENTITY`.
   - `head_node_id` (`Visheshya`), `modifier_node_id` (`Visheshana`), `agreement_exception` (`NONE | NITYA_LINGA | KRIYA_VISHESHANA`).

---

## 4. Explicit `Vivaksha` & `Vritti` Encoding Dials (For `IR -> Vakya`)

To make **Encoding** deterministic (solving Class III `Encode` ambiguities `AMB-08, 12, 26, 33, 34, 45, 49, 56`), `gold_graph.vivaksha_dials` stores:
- `primary_kriya_node_id`: Which action manifests as the main `Tinanta` (or primary predicate).
- `voice_selection_map`: Per-Kriya `abhihita_slot` (`KARTA | KARMA | BHAVA`).
- `case_option_overrides`: Explicit selection for optional sutras (e.g., `SUTRA:2.3.71` -> `TRITIYA` vs `SHASHTHI`; `APADANA_5` vs `SHESHA_6`).
- `vritti_compression_decisions`: Per-subgraph `ANALYTIC_VIGRAHA | SAMASA | TADDHITA | SANADI`.
- `pragmatic_flags`: `{ kartrabhipraya_for_self: bool, tense_distance: PROXIMATE|ANADYATANA|PAROKSHA, mood_intent: COMMAND|REQUEST|WISH|QUESTION }`.

**Round-Trip Verification Invariant (`INV-24`):**
Running the deterministic Paninian Encoder on `(gold_graph, vivaksha_dials)` MUST regenerate the exact sequence of gold `surface_slp1` forms (modulo documented `ARSHA_EPIC` exceptions).
