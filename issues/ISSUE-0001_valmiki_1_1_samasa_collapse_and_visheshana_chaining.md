# `ISSUE-0001` — Valmiki Ramayana 1.1.1: Auto-Samasa Collapse (`8.3.36`), `adj->adj` Visheshana Chaining & Dvikarmaka `1.4.51` Head/Modifier Stability

```yaml
issue_id: ISSUE-0001
status: OPEN
severity: P1
created_at: 2026-12-30
updated_at: 2026-12-30
reporter: usage-team
owners:
  - L0_TOKENIZATION
  - L2_VYAKARANA_SOLVER
  - L3_NEURAL_SEMANTICS
sutras:
  - "SUTRA:1.4.51"   # akathitaM ca (Dvikarmaka pracC: Gauna Karma nAradam + Pradhana Karma question)
  - "SUTRA:2.3.41"   # yataSca nirDAraRam (vAgvidAm -> varam)
  - "SUTRA:2.3.46"   # prAtipadikArTaliNgaparimARavacanamAtre praTamA (Abhihita Karta vAlmIkiH)
  - "SUTRA:8.2.66"   # sasajuzo ruH (vAlmIkirmunipuNgavam -> vAlmIkiH + munipuNgavam)
  - "SUTRA:8.3.36"   # vA Sari (internal visarga retained inside tapaHsvADyAyaniratam)
  - "SUTRA:2.1.56"   # upamitaM vyAGrAdiBiH sAmAnyAprayoge (munipuNgavam)
  - "SUTRA:5.2.102"  # tapas + vini -> tapasvin -> tapasvI (m.1.1)
ambiguity_codes:
  - "AMB-15"         # Dvikarmaka Pradhana vs Gauna Karma
  - "AMB-24"         # Visheshana vs Visheshya head selection among multiple agreeing V2 nouns
  - "AMB-29"         # Nirdharana Shashthi (2.3.41) attachment to superlative adjective
repro_env:
  hf_model: "CodeIsAbstract/PaniniGraph-70M"
  model_revision: "v7.2"
  backend: "onnx_int8"
  solver_mode: "full"
  ai_repo_commit: "5badb69"
  web_repo_commit: "37c045f"
  vidyut_version: "0.4.0"
```

---

## 1. Summary & Vakya Under Analysis

- **Source:** Valmiki Ramayana, Balakanda 1.1.1 (*Adi-Kavya*)
- **Input A (Spaced printing variant — common in user input):**
  - Devanagari: `तपः स्वाध्यायनिरतं तपस्वी वाग्विदां वरम् । नारदं परिपप्रच्छ वाल्मीकिर्मुनिपुङ्गवम् ॥`
  - SLP1: `tapaH svADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`
- **Input B (Canonical joined compound):**
  - Devanagari: `तपःस्वाध्यायनिरतं तपस्वी वाग्विदां वरम् । नारदं परिपप्रच्छ वाल्मीकिर्मुनिपुङ्गवम् ॥`
  - SLP1: `tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`
- **Expected Anvaya:** *(tapasvI)* **vAlmIkiH** *(tapaHsvADyAyaniratam, [vAgvidAm] varam, munipuNgavam)* **nAradam** **paripapracCa**
  — *"The ascetic Valmiki thoroughly inquired of Narada, the pre-eminent sage, foremost among the eloquent, ever-devoted to austerity and Vedic self-study."*
- **Symptoms:**
  1. **Case B (Joined compound) reaches 6/7 edges exact**, with **1 clean L2 solver defect**: Head 2 / Solver chains `tapaHsvADyAyanirataM -[visheshana]-> varam` (`adj -> adj`) instead of attaching `varam` directly to the noun *visheshya* `nAradam` in a flat star (`nAradam -[visheshana]-> varam`).
  2. **Case A (Spaced `tapaH svADyAyanirataM`) drops to 5/7 LAS F1 (`0.6667`)** because `tapaH` splits off as a stray `n.2.1` noun (`L0_TOKENIZATION`), which fills the 2nd Karma slot of Dvikarmaka `pracC` (`k1 -[karma]-> tapaH`) and triggers a cascading **L3 Head 2 inversion** (`k1 -[karma]-> varam`, `varam -[visheshana]-> nAradaM`).

---

## 2. Exact Reproducibility Steps

```bash
# 1. Pull exact commits / model revision
#    - samskrit-datagen-meta @ 5badb69 (or HEAD)
#    - SamskritLearning @ 37c045f (or HEAD)
#    - HF model: CodeIsAbstract/PaniniGraph-70M @ revision v7.2 (paninigraph_v7_yogyata_int8.onnx)

# 2. Save Section 3 below to /tmp/valmiki_gold.ssl and validate + recompile via Rust Python Vidyut:
python3 tools/vakyagraph_dsl.py validate /tmp/valmiki_gold.ssl
python3 tools/vakya_ai_bridge.py recompile /tmp/valmiki_gold.ssl --revision v7.2 --script slp1 --trace
# Expected: OK (1 vakya, 8 nodes, 7 edges, 0 warnings) & 8/8 exact=True

# 3. Reproduce Case A (Spaced) & Case B (Joined) via the Hybrid parser + v7.2 ONNX
#    (using SamskritLearning/vakya/parser.js + paninigraph_v7_client.js with V7_REV=v7.2),
#    export to /tmp/valmiki_pred_spaced.ssl and /tmp/valmiki_pred_joined.ssl, then diff:
python3 tools/ssl_diff.py /tmp/valmiki_gold.ssl /tmp/valmiki_pred_spaced.ssl --markdown
python3 tools/ssl_diff.py /tmp/valmiki_gold.ssl /tmp/valmiki_pred_joined.ssl --markdown
```

---

## 3. Human-Verified Gold Graph (`.ssl`)

> Validated **0 errors / 0 warnings** via `tools/vakyagraph_dsl.py validate` and verified **`8/8 exact=True`** in both Rust Python Vidyut (`tools/vakya_ai_bridge.py recompile`) and JS WASM Vidyut (`vakya/dsl.js`).

```yaml
ssl: 1
meta:
  text: "tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||"
  script: slp1
  shloka_ref: "Valmiki Ramayana 1.1.1"
  meter: anushtubh
  dhatu_valency: dvikarmaka_1.4.51
  note: "Pradhana Karma (the question itself) unfolds in verses 1.1.2-1.1.5; nAradam is the Gauna Karma (addressee)."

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
    meta: { gloss: "ever-devoted to austerity and Vedic self-study", samasa: "Saptami-Tatpurusha (tapasi ca svADyAye ca nirataH)", sandhi_note: "8.3.36 keeps internal visarga before sva" }
  e5: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
    meta: { gloss: "the foremost / best", superlative: true }
  e6: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAm }
    meta: { gloss: "among the knowers of speech", samasa: "Upapada-Tatpurusha (vAcaM vetti -> vAc + vid + kvip 3.2.61)", sandhi: "c->k->g (8.2.30, 8.2.39)" }
  e7: entity { stem: munipuNgava, linga: m, vacana: sg, vibhakti: 2, surface: munipuNgavam }
    meta: { gloss: "pre-eminent (bull) among sages", samasa: "Upamita-Karmadharaya (2.1.56: muniH puNgavaH iva)" }

edges:
  - k1 -[karta @abhihita @verified]-> e1 { sutra: "2.3.46", reason: "Abhihita Karta (Prathama 1/1) of Kartari Lit verb paripapracCa" }
  - k1 -[karma @verified]-> e3 { sutra: "1.4.51", reason: "Gauna Karma (Dvitiya 2/1) of Dvikarmaka dhatu pracC (person questioned)" }
  - e1 -[visheshana @verified]-> e2 { reason: "Attributive visheshana agreeing with vAlmIkiH (m.1.1 — Prathama, NOT Dvitiya)" }
  - e3 -[visheshana @verified]-> e4 { reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e5 { reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e7 { reason: "Attributive visheshana agreeing with nAradam (m.2.1, even though adjacent to vAlmIkiH)" }
  - e5 -[sambandha @verified]-> e6 { sutra: "2.3.41", reason: "Nirdharana Shashthi (yataSca nirDAraRam 2.3.41): foremost among knowers of speech", meta: { sub_relation: nirdharana_shashthi } }
```

---

## 4. Actual System Output (`.ssl`, Hybrid `parser.js` + `PaniniGraph v7.2` INT8 ONNX)

### Case A — Spaced Input (`tapaH svADyAyanirataM ...`)
```yaml
ssl: 1
meta:
  text: "tapaH svADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||"
  script: slp1
nodes:
  e1: entity { stem: tapas, linga: n, vacana: sg, vibhakti: 2, surface: tapaH }
  e2: entity { stem: svADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: svADyAyanirataM }
  e3: entity { stem: tapasvin, linga: m, vacana: sg, vibhakti: 1, surface: tapasvI }
  e4: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAM }
  e5: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
  e6: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradaM }
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
  e7: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
  e8: entity { stem: munipuNgava, linga: m, vacana: sg, vibhakti: 2, surface: munipuNgavam }
edges:
  - e5 -[sambandha]-> e4
  - e5 -[visheshana]-> e6
  - e6 -[visheshana]-> e2
  - e6 -[visheshana]-> e8
  - k1 -[karma]-> e1
  - k1 -[karma]-> e5
  - k1 -[karta @abhihita]-> e7
  - e7 -[visheshana]-> e3
```

### Case B — Joined Compound (`tapaHsvADyAyanirataM ...`)
```yaml
ssl: 1
meta:
  text: "tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||"
  script: slp1
nodes:
  e1: entity { stem: tapaHsvADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: tapaHsvADyAyanirataM }
  e2: entity { stem: tapasvin, linga: m, vacana: sg, vibhakti: 1, surface: tapasvI }
  e3: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAM }
  e4: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
  e5: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradaM }
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
  e6: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
  e7: entity { stem: munipuNgava, linga: m, vacana: sg, vibhakti: 2, surface: munipuNgavam }
edges:
  - e1 -[visheshana]-> e4
  - e4 -[sambandha]-> e3
  - e5 -[visheshana]-> e1
  - e5 -[visheshana]-> e7
  - k1 -[karma]-> e5
  - k1 -[karta @abhihita]-> e6
  - e6 -[visheshana]-> e2
```

---

## 5. Automated `.ssl` Diff & Layered Fault Attribution

### Case A — Spaced Input (`tools/ssl_diff.py` verbatim output)
- **Exact Match:** `FAIL`
- **Nodes:** `8/8` aligned (pred=9, Node F1=`0.9412`)
- **Edges (LAS):** `5/7` (pred=8, LAS F1=`0.6667`, UAS F1=`0.6667`)
- **Fault Layers:** `L0_TOKENIZATION`=3, `L3_NEURAL_SEMANTICS`=2

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L0_TOKENIZATION` | `EXTRA_NODE_SPLIT` | `(absent)` | `e1:tapaH` | Extra predicted node 'e1:tapaH' — appears to be split prefix of compound 'e4:tapaHsvADyAyaniratam' (Auto-Samasa Collapse candidate!) |
| `L0_TOKENIZATION` | `PARTIAL_COMPOUND_BOUNDARY` | `e4:tapaHsvADyAyaniratam` | `e2:svADyAyanirataM` | Token boundary mismatch: gold 'tapaHsvADyAyaniratam' vs pred 'svADyAyaniratam' |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `k1:paripapracCa -[karma]-> e3:nAradam` | `e5:varam -[visheshana]-> e6:nAradaM` | Missing gold edge k1:paripapracCa -[karma]-> e3:nAradam |
| `L3_NEURAL_SEMANTICS` | `HEAD_MODIFIER_INVERSION` | `e3:nAradam -[visheshana]-> e5:varam` | `k1:paripapracCa -[karma]-> e5:varam` | Inverted head/modifier direction between 'e3:nAradam' and 'e5:varam' |
| `L0_TOKENIZATION` | `CASCADING_EDGE_FROM_EXTRA_NODE` | `(none)` | `k1:paripapracCa -[karma]-> e1:tapaH` | Spurious edge caused by extra/unaligned token: k1:paripapracCa -[karma]-> e1:tapaH |

### Case B — Joined Compound (`tools/ssl_diff.py` verbatim output)
- **Exact Match:** `FAIL`
- **Nodes:** `8/8` aligned (pred=8, Node F1=`1.0000`)
- **Edges (LAS):** `6/7` (pred=7, LAS F1=`0.8571`, UAS F1=`0.8571`)
- **Fault Layers:** `L2_VYAKARANA_SOLVER`=1

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L2_VYAKARANA_SOLVER` | `ADJ_ON_ADJ_VISHESHANA_CHAINING` | `e3:nAradam -[visheshana]-> e5:varam` | `e1:tapaHsvADyAyanirataM -[visheshana]-> e4:varam` | Chained same-case modifier 'e4:tapaHsvADyAyaniratam' -> 'e5:varam' instead of flat star onto visheshya 'e3:nAradam' |

---

## 6. Deep Root-Cause Breakdown (By Layer)

1. **`L0_TOKENIZATION` — Missing Auto-Samasa Collapse (`8.3.36 vA Sari`):**
   - In printed Sanskrit texts and user input, internal-visarga Samasas (`tapaH + svADyAyaniratam`, `manaH + SAntiH`, `antaH + puram`, `yaSaH + kAyaH`, `punaH + janma`, `prAtaH + kAle`, `bahiH + dvAram`, `niH + sAraH`) frequently contain a typographic space after the visarga (`ः`).
   - Splitting `tapaH` breaks vibhakti/linga consistency: `tapas` (`n.1/2.1`) becomes an orphan noun, and on Dvikarmaka verbs (`1.4.51`) it illegally consumes the 2nd Karma slot.
   - **Recommended L0 Mechanism:** Add a deterministic/scored **Auto-Samasa Collapse** pre-pass (or candidate lattice merge) whenever a known `s`-stem visarga prefix (`tapaH`, `manaH`, `yaSaH`, `antaH`, `punaH`, `prAtaH`, `bahiH`, `niH`, `duH`, `tejaH`, `ojaH`, `vayaH`, `SiraH`, `uraH`) precedes a voiceless/sibilant-initial token (`8.3.36`) and collapsing eliminates a gender/karaka-inconsistent orphan. Log the collapse transparently in `.ssl` `meta.sandhi_ops`.
2. **`L2_VYAKARANA_SOLVER` — `adj -> adj` Same-Vibhakti Visheshana Chaining (Star-on-Visheshya Invariant):**
   - Even on the clean joined input (Case B), the solver allowed `tapaHsvADyAyanirataM -[visheshana]-> varam` (creating a 2-hop chain `nAradaM -> tapaHsvADyAyanirataM -> varam`) instead of a flat star on the noun *visheshya* `nAradaM`.
   - **Recommended L2 Mechanism (both `pipeline/v7_factorizer_solver.py` and `vakya/paninigraph_v7_client.js`):** Enforce a **Star-on-Visheshya** constraint in Stage 1/4: if node `H` is itself attached as a same-vibhakti `VISHESHANA_ATTRIBUTIVE` of a concrete head `V`, another agreeing `VISHESHANA_ATTRIBUTIVE` `M` MUST attach directly to `V` (star), NOT chain onto `H`! (Note: cross-vibhakti modifiers like `2.3.41` `vAgvidAm (V6) -> varam (V2)` are NOT same-vibhakti and remain cleanly attached to `varam`!)
3. **`L3_NEURAL_SEMANTICS` — Head/Modifier Priority on `O1_HUMAN_DEVA` Proper Nouns vs. Superlative Adjectives (`varam`) + Dvikarmaka `1.4.51`:**
   - In Case A, Head 2 inverted `varam -> nAradaM` (making the superlative adjective `varam` the Karma of `paripapracCa` instead of the proper noun `nAradaM`) once `tapaH` occupied the second Karma slot.
   - **AI Team Consideration (`v7.3` / next data bank):**
     - Ensure H2 training/negative mining strongly penalizes `superlative_adj (vara/SrezWa/uttama) -[VISHESHANA]-> proper_noun (O1_HUMAN_DEVA)` direction inversions even when the superlative already owns a `2.3.41` Nirdharana Shashthi (`vAgvidAm -> varam`).
     - Ensure Dvikarmaka `pracC` (`1.4.51`) distinguishes `GAUNA_KARMA` (animate `O1_HUMAN_DEVA` addressee, e.g. `nAradam`) vs. `PRADHANA_KARMA` (`O12_KNOWLEDGE_SPEECH` question/topic, e.g. `praSnam` / `vfttAntam`), and penalizes `O11_ACTION_BHAVA` / `O13` abstract stray nouns (`tapaH`) as false Karmas of `pracC`.
4. **`.ssl` DSL Evolution Considerations (Future `ssl/1.1`):**
   - Optional structured `samasa:` metadata on `entity` nodes (`samasa: { class: saptami_tatpurusha, parts: [tapas, svADyAya, nirata], sutra: "8.3.36" }`) so compounds remain **1 node** at the vakya graph level while exposing internal compound structure cleanly.
   - Optional `sandhi_ops:` in doc `meta:` to audit every L0 split (`8.2.66`) and collapse (`8.3.36`).
   - Optional `sub_role` metadata (`gauna_karma` vs `pradhana_karma`; `nirdharana_shashthi` vs `shesha_shashthi`).

---

## 7. Acceptance Criteria

- [ ] **Case B (Joined Compound):** `python3 tools/ssl_diff.py gold.ssl pred_joined.ssl` exits `0` (`Exact Match: PASS`, `7/7 LAS F1 = 1.0000`, `0` `ADJ_ON_ADJ_VISHESHANA_CHAINING` faults) on BOTH `pipeline/v7_factorizer_solver.py` and `vakya/paninigraph_v7_client.js`.
- [ ] **Case A (Spaced Input):** L0 Auto-Samasa Collapse collapses `tapaH + svADyAyanirataM -> tapaHsvADyAyanirataM` (logging `8.3.36` in `meta.sandhi_ops`) OR H2/H1 never inverts `varam -> nAradaM`; `ssl_diff.py` exits `0` (`Exact Match: PASS`).
- [ ] **Permutation Invariance:** `0%` edge diff across 20 random word-order permutations of the 8 padas.
- [ ] **Zero Regression:** All existing `v7.2` locked 7-split gates, `13-family`, `204-perm`, and `SamskritLearning/tests/vakya_audit.mjs` stay at `100%`.

---

## 8. Comments & Iteration Log

### `[2026-12-30 08:22 IST] @usage-team (SamskritLearning + Scholar Review)`
- **Action:** `REPORTED`
- **Commit / Tag:** `samskrit-datagen-meta@5badb69` / `SamskritLearning@37c045f` / `PaniniGraph-70M@v7.2`
- **Notes:** Filed as the inaugural `.ssl`-driven cross-team issue using `tools/ssl_diff.py` + `issues/ISSUE_TEMPLATE.md`. Scholar review confirmed: (1) `tapasvI` (`m.1.1`) strictly attaches to `vAlmIkiH` (`m.1.1`), NOT `nAradam` (`m.2.1`); (2) `tapaHsvADyAyaniratam` (`m.2.1`) must stay a single compound node for vibhakti consistency (`8.3.36`); (3) `munipuNgavam` (`m.2.1`) attaches to `nAradam` despite sandhi adjacency to `vAlmIkiH` (`8.2.66`); (4) `vAgvidAm` (`m.6.3`) attaches to `varam` via `2.3.41` Nirdharana Shashthi. Ready for AI + Grammar teams to triage L0/L2/L3 fixes independently!
