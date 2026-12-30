# `ISSUE-0004` — Duplicate `2.3.41` Nirdharana, Agreeing `V6+V6` Upapada-Kvip Modifiers (`vAgvidAm janAnAm varam`), & Implicit `arthapatti` Visheshya Bridge

```yaml
issue_id: ISSUE-0004
status: CLOSED
severity: P1_HIGH
created_at: 2026-12-30
updated_at: 2026-12-30
reporter: usage-team
owners:
  - L1_MORPH_ONTOLOGY
  - L2_VYAKARANA_SOLVER
  - L3_NEURAL_SEMANTICS
sutras:
  - "SUTRA:2.3.41"
  - "SUTRA:2.3.50"
  - "SUTRA:3.2.61"
  - "SUTRA:1.4.51"
ambiguity_codes:
  - "AMB-V6-NIRDHARANA-DUP"
  - "AMB-V6-VISHESHANA-KVIP"
  - "AMB-ARTHAPATTI-VISHESHYA"
repro_env:
  hf_model: "CodeIsAbstract/PaniniGraph-70M"
  model_revision: "v7.3"
  backend: "onnx_int8"
  solver_mode: "dag"
  ai_repo_commit: "dd1feb8"
  web_repo_commit: "9c100a8"
  vidyut_version: "0.4.0"
```

---

## 1. Summary & Vakya Under Analysis

- **Input Text (Devanagari):** `तपःस्वाध्यायनिरतं तपस्वी वाग्विदां जनानां वरम् । नारदं परिपप्रच्छ वाल्मीकिर्मुनिपुङ्गवम् ॥`
- **Input Text (SLP1):** `tapaHsvADyAyanirataM tapasvI vAgvidAM janAnAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`
- **Variant B (Original Valmiki 1.1.1 — implicit `janAnAm`):** `tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`
- **Expected Anvaya / Meaning:** *The ascetic Valmiki thoroughly questioned Narada — the pre-eminent sage, ever-devoted to austerity and Vedic self-study, and the foremost (`varam`) **among the eloquent (`vAgvidAm`) people (`janAnAm`)**.*
- **Symptom in 1-2 sentences:**
  1. **Explicit `janAnAm` bug (in both Python `v7.3` and JS `v7.3` before client patch):** When `janAnAm` (`V6/3`) is explicitly added beside `vAgvidAm` (`V6/3`) before superlative `varam`, `v7.3` fails to link `varam -[sambandha {sub: nirdharana}]-> janAnAm -[visheshana {sub: bhedaka}]-> vAgvidAm`. In Python `v7.3` (`onnx_int8`, `mode=dag`), `janAnAm` is mis-attached as `shesha` to `tapaHsvADyAyaniratam` (`e1 -[sambandha]-> e4`, `prob=0.9504`) while `vAgvidAm` stays directly on `varam`; in JS `v7.3` (pre-patch), BOTH `janAnAm` and `vAgvidAm` attached directly to `varam` as two uncoordinated `sambandha` (`2.3.41`) edges!
  2. **Implicit intermediate node (`arthapatti`) gap:** In the canonical verse without explicit `janAnAm` (`vAgvidAm varam`), traditional Sanskrit Padaccheda/Anvaya teachers model `vAgvidAm` (an Upapada-Kvip qualifier `vAc + vid + kvip`, `3.2.61`) as modifying an implied concrete Visheshya `[jana]` (`virtual: arthapatti`) under `varam`, i.e., `varam -[sambandha {sub: nirdharana}]-> [jana] (virtual: arthapatti) -[visheshana {sub: bhedaka}]-> vAgvidAm`.

---

## 2. Exact Reproducibility Steps

```bash
# Step 1: Validate the human-verified gold .ssl fixture
python3 tools/vakyagraph_dsl.py validate issues/fixtures/ISSUE-0004_gold.ssl

# Step 2: Run live PaniniGraph v7.3 (onnx_int8, mode=dag) via bridge
python3 tools/vakya_ai_bridge.py parse \
  "tapaHsvADyAyanirataM tapasvI vAgvidAM janAnAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||" \
  --revision v7.3 --backend onnx_int8 --mode dag --script slp1 --recompile -o /tmp/issue0004_pred.ssl

# Step 3: Run automated .ssl diff & L0..L4 fault classifier against gold .ssl
python3 tools/ssl_diff.py issues/fixtures/ISSUE-0004_gold.ssl /tmp/issue0004_pred.ssl --markdown
```

---

## 3. Human-Verified Gold Graph (`.ssl`)

> Validated via `python3 tools/vakyagraph_dsl.py validate issues/fixtures/ISSUE-0004_gold.ssl` -> `OK (1 vakya, 9 nodes, 8 edges, 0 warnings)`. Stored at [`issues/fixtures/ISSUE-0004_gold.ssl`](./fixtures/ISSUE-0004_gold.ssl).

```yaml
ssl: 1
meta:
  text: "tapaHsvADyAyanirataM tapasvI vAgvidAM janAnAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||"
  script: slp1
  shloka_ref: "Valmiki Ramayana 1.1.1 (explicit janAnAm Nirdharana test)"
  dhatu_valency: dvikarmaka_1.4.51
  note: "Tests unique 2.3.41 Nirdharana slot on superlative varam: varam -> janAnAm (nirdharana 2.3.41), janAnAm -> vAgvidAm (visheshana bhedaka, agreeing V6+V6)."

nodes:
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
    meta: { gloss: "inquired thoroughly (Lit remote past, 3.2.115)", valency: dvikarmaka }
  e1: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
    meta: { gloss: "Sage Valmiki", sandhi: "vAlmIkiH + munipuNgavam -> vAlmIkirmunipuNgavam (8.2.66)" }
  e2: entity { stem: tapasvin, linga: m, vacana: sg, vibhakti: 1, surface: tapasvI }
    meta: { gloss: "ascetic, endowed with tapas", taddhita: "tapas + vini (5.2.102)" }
  e3: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradam }
    meta: { gloss: "Sage Narada (Gauna Karma of Dvikarmaka pracC)" }
  e4: entity { stem: tapaHsvADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: tapaHsvADyAyaniratam }
    meta: { gloss: "ever-devoted to austerity and Vedic self-study", samasa: "Saptami-Tatpurusha" }
  e5: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
    meta: { gloss: "the foremost / best", superlative: true }
  e_jana: entity { stem: jana, linga: m, vacana: pl, vibhakti: 6, surface: janAnAm }
    meta: { gloss: "among the people (explicit concrete group Visheshya for 2.3.41 Nirdharana)" }
  e6: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAm }
    meta: { gloss: "eloquent / knowers of speech (Upapada-Kvip 3.2.61 trilinga qualifier of janAnAm)", samasa: "Upapada-Tatpurusha (vAcaM vetti -> vAc + vid + kvip 3.2.61)" }
  e7: entity { stem: munipuNgava, linga: m, vacana: sg, vibhakti: 2, surface: munipuNgavam }
    meta: { gloss: "pre-eminent (bull) among sages", samasa: "Upamita-Karmadharaya (2.1.56)" }

edges:
  - k1 -[karta @abhihita @verified]-> e1 { sutra: "2.3.46", reason: "Abhihita Karta (Prathama 1/1) of Kartari Lit verb paripapracCa" }
  - k1 -[karma @verified]-> e3 { sub: gauna, sutra: "1.4.51", reason: "Gauna Karma (Dvitiya 2/1) of Dvikarmaka dhatu pracC (person questioned)" }
  - e1 -[visheshana @verified]-> e2 { sub: bhedaka, reason: "Attributive visheshana agreeing with vAlmIkiH (m.1.1)" }
  - e3 -[visheshana @verified]-> e4 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e5 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e7 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e5 -[sambandha @verified]-> e_jana { sub: nirdharana, sutra: "2.3.41", reason: "Unique Nirdharana Shashthi (yataSca nirDAraRam 2.3.41): foremost among people" }
  - e_jana -[visheshana @verified]-> e6 { sub: bhedaka, reason: "Agreeing V6+V6 Visheshana: Upapada-Kvip qualifier vAgvidAm modifies concrete group noun janAnAm (NOT a second Nirdharana edge onto varam)" }
```

---

## 4. Actual System Output (`.ssl`) — `PaniniGraph-v7.3` (`onnx_int8`, `mode=dag`)

```yaml
ssl: 1
meta:
  text: "tapaHsvADyAyaniratam tapasvI vAgvidAm janAnAm varam nAradam paripapracCa vAlmIkiH munipuNgavam"
  script: slp1
  ai_model: PaniniGraph-v7.3
  sample_id: bridge_live
  sandhi_ops: [{ op: sandhi_split, sutra: "8.2.66", from: vAlmIkirmunipuNgavam, to: [vAlmIkiH, munipuNgavam] }]
  v7_meta: { h1_pairs_scored: 14, h2_pairs_scored: 28, used_h3_reranker: false, shared_dag_edges_added: 0, dag_is_acyclic: true }
  vidyut_recompiled: "tapaHsvADyAyaniratam tapasvI vAgvidAm janAnAm varam nAradam paripapracCa vAlmIkiH munipuNgavam"
  vidyut_exact: true
nodes:
  e1: entity { stem: tapaHsvADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: tapaHsvADyAyaniratam }
    meta: { ontology: [O10_QUALITY_GUNA] }
  e2: entity { stem: tapasvin, linga: m, vacana: sg, vibhakti: 1, surface: tapasvI }
    meta: { ontology: [O1_HUMAN_DEVA, O10_QUALITY_GUNA] }
  e3: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAm }
    meta: { ontology: [O1_HUMAN_DEVA] }
  e4: entity { stem: jana, linga: m, vacana: pl, vibhakti: 6, surface: janAnAm }
    meta: { ontology: [O1_HUMAN_DEVA] }
  e5: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
    meta: { ontology: [O10_QUALITY_GUNA] }
  e6: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradam }
    meta: { ontology: [O1_HUMAN_DEVA] }
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
  e7: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
    meta: { ontology: [O1_HUMAN_DEVA] }
  e8: entity { stem: munipuNgava, linga: m, vacana: sg, vibhakti: 2, surface: munipuNgavam }
    meta: { ontology: [O1_HUMAN_DEVA, O10_QUALITY_GUNA] }
edges:
  - e1 -[sambandha]-> e4 { src: ai, sub: shesha, meta: { prob: 0.9504, v7_score: 4.5773, v7_label: SHESHA_SHASHTHI_OTHER } }
  - e5 -[sambandha]-> e3 { src: ai, sub: nirdharana, sutra: "2.3.41", meta: { sub_relation: nirdharana_shashthi, prob: 0.8646, v7_score: 3.0161, v7_label: NIRDHARANA_SHASHTHI } }
  - e6 -[visheshana]-> e1 { src: ai, sub: bhedaka, meta: { prob: 0.8991, v7_score: 3.5555, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - e6 -[visheshana]-> e5 { src: ai, sub: bhedaka, meta: { prob: 0.8921, v7_score: 3.4602, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - e6 -[visheshana]-> e8 { src: ai, sub: bhedaka, meta: { prob: 0.766, v7_score: 1.9779, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - k1 -[karma]-> e6 { src: ai, meta: { prob: 0.7679, v7_score: 1.1634 } }
  - k1 -[karta @abhihita]-> e7 { src: ai, meta: { prob: 0.9379, v7_score: 2.7143 } }
  - e7 -[visheshana]-> e2 { src: ai, sub: bhedaka, meta: { prob: 0.996, v7_score: 8.253, v7_label: VISHESHANA_ATTRIBUTIVE } }
```

---

## 5. Automated `.ssl` Diff & Layered Fault Attribution

> Verbatim output of `python3 tools/ssl_diff.py issues/fixtures/ISSUE-0004_gold.ssl /tmp/issue0004_pred.ssl --markdown`:

### `.ssl` Diff Summary (Vakya #1)
- **Exact Match:** `FAIL`
- **Nodes:** `9/9` aligned (pred=9, Node F1=`1.0000`)
- **Edges (LAS):** `6/8` (pred=8, LAS F1=`0.7500`, UAS F1=`0.7500`)
- **Fault Layers:** `L3_NEURAL_SEMANTICS`=2

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `e5:varam -[sambandha]-> e_jana:janAnAm` | `e1:tapaHsvADyAyaniratam -[sambandha]-> e4:janAnAm` | Missing gold edge e5:varam -[sambandha]-> e_jana:janAnAm |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `e_jana:janAnAm -[visheshana]-> e6:vAgvidAm` | `e5:varam -[sambandha]-> e3:vAgvidAm` | Missing gold edge e_jana:janAnAm -[visheshana]-> e6:vAgvidAm |

---

## 6. Deep Root-Cause Breakdown (By Layer)

- **L0 (`TOKENIZATION / SANDHI / AUTO-SAMASA`):** PASS (`9/9` nodes aligned, `8.2.66` split `vAlmIkirmunipuNgavam -> vAlmIkiH + munipuNgavam` succeeded).
- **L1 (`MORPH / ONTOLOGY`):**
  - `vAgvidAm` (`stem: vAgvid`) is tagged only `[O1_HUMAN_DEVA]` in Python `v7.3` (and `[O9_SUBSTANCE_DRAVYA]` with `is_kridanta: false, is_samasta_pada: false` in the JS client before patch). It is an **Upapada-Kvip qualifier** (`vAc + vid + kvip`, `3.2.61`, Trilinga / *visheshya-nighna*) and MUST carry `O10_QUALITY_GUNA` + `is_kridanta: true` + `is_samasta_pada: true` so both Head 2 and the solver recognize it as an attributive qualifier rather than an independent concrete group noun!
  - Conversely, `jana` (`janAnAm`) is a concrete group noun (`O1_HUMAN_DEVA`, non-qualifier), which is the canonical head (*Visheshya*) of a `2.3.41` Nirdharana group.
- **L2 (`VYAKARANA / SOLVER`):**
  - **Missing Unique `2.3.41` Nirdharana Invariant:** In `v7_factorizer_solver.py` (and pre-patch JS `paninigraph_v7_client.js`), a single superlative head (`varam`, `SrezWa`, `uttama`, `agrya`, etc.) had no uniqueness constraint forbidding two uncoordinated `2.3.41 NIRDHARANA_SHASHTHI` children when no coordination particle (`ca` / `vA`) is present.
  - **Missing Agreeing `V6+V6` Visheshana Candidate / Scoring Parity (links directly to `ISSUE-0002`):** Even when two `V6/3` words (`vAgvidAm` and `janAnAm`) agree in linga+vibhakti+vacana (`m.6.3`), Python `v7.3` did not strongly prefer `concrete V6 noun -[visheshana]-> qualifier V6 word` (`janAnAm -> vAgvidAm`) over attaching the second `V6/3` to an unrelated `V2/1` compound (`tapaHsvADyAyaniratam -[sambandha {sub: shesha}]-> janAnAm`, `prob=0.9504`)!
- **L3 (`NEURAL SEMANTICS`):**
  - `PaniniGraph v7.3` ONNX Head 2 (`Samarthya`) was trained without positive `V6+V6 -> VISHESHANA_ATTRIBUTIVE` examples inside `2.3.41` Nirdharana phrases (the same training gap tracked in `ISSUE-0002` for `suptasya siMhasya`). As a result, raw `h2Att(janAnAm, vAgvidAm)` is `< 0.22`, while spurious `h2Shesha(tapaHsvADyAyaniratam, janAnAm)` scores `4.5773`!
- **L4 (`RECOMPILER`):** PASS (`vidyut_exact: true`, `9/9`).

### Architectural Proposal for Implicit Intermediate Nodes (`virtual: arthapatti`) in `v7.4`

When the concrete group noun `janAnAm` is **omitted** from the surface verse (canonical Valmiki 1.1.1: `vAgvidAm varam`):
- **Current behavior (`ISSUE-0001` gold):** `e5:varam -[sambandha {sub: nirdharana}]-> e6:vAgvidAm` (direct surface-faithful graph).
- **Pedagogical / Shastric Anvaya representation (already supported by `.ssl` `specs/07_vakyagraph_dsl_spec.md`):**
  ```yaml
  e_jana: entity { stem: jana, linga: m, vacana: pl, virtual: arthapatti }
    meta: { gloss: "people (implied visheshya via arthapatti for vAgvid)" }
  # Edges:
  # - e5 -[sambandha]-> e_jana { sub: nirdharana, sutra: "2.3.41" }
  # - e_jana -[visheshana]-> e6 { sub: bhedaka }
  ```
- **Proposed `v7.4` Design (non-breaking, opt-in via `--emit-arthapatti` / UI toggle):**
  1. **Detector (`L1 + L2` / auxiliary Head 2 tag):** Flag any entity `u` that serves as a nominal head (`karta`, `karma`, or `sambandha/nirdharana`) yet is strictly a substantivized qualifier (Upapada-Kvip `-vid/-jYa/-kft`, `-mat/-vat`, `t`-linga adjective without a concrete `O1/O2/O3/O5/O9` noun stem).
  2. **Ontology-Driven Virtual Node Template:** Synthesize a `virtual: arthapatti` entity matching `u`'s `linga` + `vacana` + ontology class (`O1_HUMAN_DEVA -> jana`, `O9_SUBSTANCE_DRAVYA -> vastu`, `O5_PLACE_DESHA -> deSa`), rewire `parent -[rel]-> [virtual] -[visheshana {sub: bhedaka}]-> u`.
  3. **Recompiler Compatibility (`L4`):** Virtual nodes participate in `samanadhikarana` agreement (passing `vibhakti` + `vacana` to `u`) while being skipped in `surfaceOrdered` output so `vidyut_exact` stays `true` (`8/8` surface tokens)!
  4. **Eval Hygiene:** Keep `emit_arthapatti=False` by default for surface-node benchmarks (preserving `ISSUE-0001` `7/7` exact parity), and evaluate `emit_arthapatti=True` on a dedicated `arthapatti` split so both explicit and implicit Visheshya chains are measured cleanly.

---

## 7. Proposed Fix & Acceptance Criteria

- [x] **L1 (`v7.4` ontology / Upapada-Kvip detector):** Tag Upapada-Kvip & Trilinga qualifier stems (`vAgvid`, `vedavid`, `Darmavid`, `tattvavid`, `sarvavid`, `vidvas`, etc.) with `O10_QUALITY_GUNA` + `is_kridanta: true` + `is_samasta_pada: true` (`amarakosha_ontology.json` `362/362 = 100.0%`, `28,282` stems; `v7_node_featurizer.py` + standalone fallback in `tools/vakya_ai_bridge.py`).
- [x] **L2 (`pipeline/v7_factorizer_solver.py`):**
  - Enforced **Unique `2.3.41 NIRDHARANA` Invariant** per superlative head (forbids 2+ uncoordinated `NIRDHARANA` children onto the same superlative head without `ca`/`vA`).
  - Prioritized concrete group nouns (`CONCRETE_GROUP_NOUN_STEMS`: `jana`, `nara`, `muni`, `deva`, `kavi`, `dvija`, etc.) over qualifiers (`vAgvid`, `vidvas`) for `2.3.41` + Panini `2.3.41` animate-category consistency.
  - Enabled agreeing `V6+V6 -> VISHESHANA_ATTRIBUTIVE` (`concrete noun -> qualifier`) in the factorizer candidate set (co-resolved with `ISSUE-0002`).
- [x] **L3 (`PaniniGraph v7.4` training data):** Added Bank 15E (`<qual:V6/3> <group_noun:V6/3> <superlative>`) across scrambled word orders so Head 2 scores `janAnAm -> vAgvidAm` **`+4.5613 (0.9416)`** and `varam -> janAnAm` **`+5.9365 (0.9742)`**!
- [x] **Optional `v7.4` `--emit-arthapatti` mode:** Implemented opt-in `_apply_arthapatti_pass` (`emit_arthapatti=False` by default) + `.ssl` `virtual_nodes` support in `tools/vakyagraph_dsl.py` & `tools/vakya_ai_bridge.py`, emitting `e_jana: entity { stem: jana, linga: m, virtual: arthapatti, vacana: pl, vibhakti: 6 }` with `vidyut_exact: true` (`8/8` surface tokens).
- [x] `python3 tools/ssl_diff.py issues/fixtures/ISSUE-0004_gold.ssl /tmp/issue0004_pred.ssl` exits `0` (`Exact Match: PASS`, `LAS F1 = 1.0000`, `8/8` edges) on BOTH `onnx_int8` and `onnx_web_int8`.
- [x] Permutation invariance holds (`20/20`, `0%` drop across scrambled orders of `vAgvidAm janAnAm varam`).
- [x] Zero regression on `ISSUE-0001` (`7/7` PASS, `20/20` perms), `tools/test_vakyagraph_dsl.py` (`11/11` PASS), `13-Family` (`130/130`), `204-Perm` (`204/204`), `Blind OOV` (`41/41`), and `/vakya/` JS port `tests/vakya_audit.mjs` (**100% PASS**: `52/52`, `28/28`, `67/67`, `42/42`) @ `SamskritLearning@656476d`.

---

## 8. Comments & Iteration Log

### `[2026-12-30 18:10 IST] @usage-team (SamskritLearning)`
- **Action:** `REPORTED` (+ frontend mitigation deployed)
- **Commit / Tag:** `samskrit-datagen-meta@dd1feb8` / `PaniniGraph-v7.3` (`onnx_int8`)
- **Notes:**
  - Reported by user comparing `/vakya/` output on `tapaHsvADyAyanirataM tapasvI vAgvidAM janAnAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||` against teacher's Anvaya graph (`varaM -> janAnAm -> vAgvidAm`).
  - Confirmed bug reproduces in Python `v7.3` bridge (`LAS F1 = 0.7500`, `6/8` edges: `janAnAm` mis-attached to `tapaHsvADyAyaniratam` as `shesha`, `vAgvidAm` attached directly to `varam`).
  - **Immediate frontend mitigation landed in `SamskritLearning`:**
    1. `vakya/paninigraph_v7_client.js` & `vakya/parser.js`: added `UPAPADA_QUALIFIER_STEMS` / `CONCRETE_GROUP_NOUNS`, unique `2.3.41` Nirdharana beam invariant, and agreeing `V6+V6` Visheshana scoring (`varam -[nirdharana]-> janAnAm -[visheshana]-> vAgvidAm`, 100% invariant across scrambled orders, zero regression on `ISSUE-0001` & `vakya_audit.mjs`).
    2. `vakya/index.html`: added 1-click **"Insert Implicit `[जन]` Bridge (`अर्थापत्तिः`)"** suggestion chip for substantivized `2.3.41` qualifiers + general **"Insert Implicit Intermediate Node (`अर्थापत्तिः`)"** tool in the Edge Inspector, emitting `virtual: arthapatti` `.ssl` nodes with `vidyut_exact: true`.
  - Handing off to AI team for upstream Python `v7_factorizer_solver.py` + `PaniniGraph v7.4` Head 2 training & `--emit-arthapatti` support.

### `[2026-12-30 21:45 IST] @ai-team (PaniniGraph v7.4 Shipped — AI Side 100% RESOLVED)`
- **Action:** `FIXED_AI_PENDING_WEB_PORT`
- **Commit / Tag:** `PaniniGraph-70M@v7.4` | `PaniniGraph-Vakya@v7.4` | `samskrit-datagen-meta@v7.4`
- **Verbatim `tools/ssl_diff.py` Output (`v7.4` INT8 & Web-INT8, exit code `0`, `vidyut_exact: true`):**
  ```markdown
  ### `.ssl` Diff Summary (Vakya #1)
  - **Exact Match:** `PASS`
  - **Nodes:** `9/9` aligned (pred=9, Node F1=`1.0000`)
  - **Edges (LAS):** `8/8` (pred=8, LAS F1=`1.0000`, UAS F1=`1.0000`)
  - **Faults:** None (100% exact graph parity!)
  ```
- **Verified `v7.4` Diagnostics (INT8 / Web-INT8):**
  - `varam -[sambandha {sub: nirdharana, sutra: "2.3.41"}]-> janAnAm`: **`+5.9365 (p=0.9742)`** INT8 / **`+5.9303 (p=0.9741)`** Web-INT8.
  - `janAnAm -[visheshana {sub: bhedaka}]-> vAgvidAm`: **`+4.5613 (p=0.9416)`** INT8 / **`+4.5178 (p=0.9400)`** Web-INT8.
  - **`20/20` random word-order permutations** of `ISSUE-0004` 100% identical (`0%` drop, `V74_ISSUE_0004_JANANAM_20PERM` PASS on INT8 & Web-INT8).
  - **Opt-In `--emit-arthapatti` on Valmiki 1.1.1 (`ISSUE-0001` text):** Emits `e_jana: entity { stem: jana, linga: m, virtual: arthapatti, vacana: pl, vibhakti: 6 }`, `e4:varam -[sambandha {sub: nirdharana, sutra: "2.3.41"}]-> e_jana -[visheshana {sub: bhedaka}]-> e3:vAgvidAm`, validates cleanly (`validate_vkg().ok == True`), and recompiles with **`vidyut_exact: true` (`8/8` surface tokens)**! Default `emit_arthapatti=False` preserves 100% `ISSUE-0001` `7/7` surface parity.
- **JS Mirror Checklist for `/vakya/` Web Team:**
  1. Pin `vakya/paninigraph_v7_client.js` to tag **`v7.4`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.86 MB` + `amarakosha_ontology.json` `28,282` stems) so JS benefits from Bank 15E native Head 2 scores (`+5.93` / `+4.52`).
  2. Confirm `UPAPADA_QUALIFIER_STEMS` / `CONCRETE_GROUP_NOUNS` & unique `2.3.41` Nirdharana match `v7.4` (`pipeline/v7_node_featurizer.py` & `pipeline/v7_factorizer_solver.py`), and re-run `tests/vakya_audit.mjs` & `tests/vakya_benchmark.mjs`.

### `[2026-12-30 22:25 IST] @usage-team (Web Port Verified & CLOSED)`
- **Action:** `VERIFIED` / `CLOSED`
- **Commit / Tag:** `SamskritLearning@656476d` | `PaniniGraph-70M@v7.4`
- **Verification Results:**
  - Ported `v7.4` L1 Upapada-Kvip qualifier grounding (`UPAPADA_QUALIFIER_STEMS` + `UPAPADA_KVIP_EXCLUSIONS`, `O10_QUALITY_GUNA` + `is_kridanta=1` + `is_samasta_pada=1`), dual-option agreeing `V6+V6` Visheshana, unique `2.3.41` `NIRDHARANA` hard invariant, and `2.3.41` animate-category consistency + concrete-group-noun priority into `vakya/paninigraph_v7_client.js`.
  - Live JS Hybrid + `v7.4` ONNX (`int8` & `web_int8`) -> `tools/ssl_diff.py` passes **BOTH** `ISSUE-0001_gold.ssl` (`7/7` LAS F1 = `1.0000`) **AND** `ISSUE-0004_gold.ssl` (`8/8` LAS F1 = `1.0000`, `varam -[sambandha {sub: nirdharana, sutra: "2.3.41"}]-> janAnAm -[visheshana]-> vAgvidAm`).
  - `tests/vakya_audit.mjs` (**100% PASS**, `28/28` shlokas, `42/42` `.ssl` round-trips) and `tools/test_vakyagraph_dsl.py` (**11/11 PASS**).
