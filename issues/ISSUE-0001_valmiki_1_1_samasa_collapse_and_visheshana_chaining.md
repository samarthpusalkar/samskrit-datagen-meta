# `ISSUE-0001` — Valmiki Ramayana 1.1.1: `adj->adj` Visheshana Chaining (L2), `2.3.41` Nirdharana Label on `vara` (L1/L3) & Negative H2 Logits on Compound / `-vin` Adjectives (L1/L3)

```yaml
issue_id: ISSUE-0001
status: CLOSED
severity: P1
created_at: 2026-12-30
updated_at: 2026-12-30
reporter: usage-team
owners:
  - L1_MORPH_ONTOLOGY
  - L2_VYAKARANA_SOLVER
  - L3_NEURAL_SEMANTICS
sutras:
  - "SUTRA:1.4.51"   # akathitaM ca (Dvikarmaka pracC: Gauna Karma nAradam + Pradhana Karma in 1.1.2-5)
  - "SUTRA:2.3.41"   # yataSca nirDAraRam (vAgvidAm -> varam: NIRDHARANA_SHASHTHI)
  - "SUTRA:2.3.46"   # Abhihita Karta (vAlmIkiH)
  - "SUTRA:8.2.66"   # sasajuzo ruH (vAlmIkirmunipuNgavam -> vAlmIkiH + munipuNgavam)
  - "SUTRA:8.3.36"   # vA Sari (internal visarga retained inside single compound tapaHsvADyAyaniratam)
  - "SUTRA:2.1.56"   # upamitaM vyAGrAdiBiH sAmAnyAprayoge (munipuNgavam)
  - "SUTRA:5.2.102"  # tapas + vini -> tapasvin -> tapasvI (m.1.1 possessive adjective)
ambiguity_codes:
  - "AMB-15"         # Dvikarmaka Pradhana vs Gauna Karma
  - "AMB-24"         # Visheshana vs Visheshya head selection & star vs chain attachment
  - "AMB-29"         # Nirdharana Shashthi (2.3.41) on superlative/selectional adjectives (vara)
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

- **Source:** Valmiki Ramayana, Balakanda 1.1.1 (*Adi-Kavya*) — canonical unspaced compound `tapaHsvADyAyanirataM`
- **Input Text (Devanagari):** `तपःस्वाध्यायनिरतं तपस्वी वाग्विदां वरम् । नारदं परिपप्रच्छ वाल्मीकिर्मुनिपुङ्गवम् ॥`
- **Input Text (SLP1):** `tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||`
- **Expected Anvaya:** *(tapasvI)* **vAlmIkiH** *(tapaHsvADyAyaniratam, [vAgvidAm] varam, munipuNgavam)* **nAradam** **paripapracCa**
  — *"The ascetic Valmiki thoroughly inquired of Narada, the pre-eminent sage, foremost among the eloquent, ever-devoted to austerity and Vedic self-study."*
- **Verified Invariance:** `10/10` random word-order permutations produce the exact same graph (`unique graphs = 1`, `0%` order drop).
- **4 Genuine Issues Found (1 topological error + 3 deep L1/L3 semantic/label issues):**
  1. **`L2_VYAKARANA_SOLVER` (1/7 edge error):** Solver chains `tapaHsvADyAyaniratam -[VISHESHANA_ATTRIBUTIVE]-> varam` (`adj -> adj`) instead of flat star `nAradam -[VISHESHANA_ATTRIBUTIVE]-> varam`.
  2. **`L1_MORPH_ONTOLOGY` + `L3` (`2.3.41` label error):** `varam -> vAgvidAm` predicts `SHESHA_SHASHTHI_OTHER` (`2.3.50`) instead of **`NIRDHARANA_SHASHTHI` (`2.3.41`)** because **`vara` is missing from `SUPERLATIVE_ADJ_STEMS`** in `pipeline/v7_node_featurizer.py`!
  3. **`L1_MORPH_ONTOLOGY` (missing compound-tail / stem grounding):** `nirata` (tail of `tapaHsvADyAyanirata`, `2.4.26`) and `vAgvid` are missing from `amarakosha_ontology.json` (`None`) and `prat_vocab.json`, and `tapasvin` is tagged only `[0]` (`O1_HUMAN_DEVA`) with no `-vin` possessive-adjective flag in `h2_compat_flags`.
  4. **`L3_NEURAL_SEMANTICS` (fragile RAW H1 / negative H2 logits):**
     - In **RAW H1**, ungrounded OOV adjective `tapaHsvADyAyaniratam` (`prob=0.754, score=+1.122`) **outranks** `O1_HUMAN_DEVA` proper noun `nAradam` (`prob=0.709, score=+0.888`) as Karma of `paripapracCa`!
     - In **H2**, `vAlmIkiH -> tapasvI` gets **`score=-2.978 (prob=0.144)`** and `nAradam -> tapaHsvADyAyaniratam` gets **`score=-0.796 (prob=0.382)`** (both strongly negative; they only survive because the global solver forces attachment).

---

## 2. Exact Reproducibility Steps

```bash
# 1. Verify Gold .ssl (Section 3) via Python validator & Rust Vidyut recompiler:
python3 tools/vakyagraph_dsl.py validate /tmp/valmiki_gold.ssl
python3 tools/vakya_ai_bridge.py recompile /tmp/valmiki_gold.ssl --revision v7.2 --script slp1 --trace
# Expected: OK (1 vakya, 8 nodes, 7 edges, 0 warnings) & 8/8 exact=True

# 2. Inspect ontology & prat_vocab gaps directly from HF v7.2:
python3 -c '
import json
from huggingface_hub import hf_hub_download
ont = json.load(open(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "amarakosha_ontology.json", revision="v7.2")))
pv = json.load(open(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "prat_vocab.json", revision="v7.2")))
for st in ["vAlmIki", "tapasvin", "nArada", "tapaHsvADyAyanirata", "nirata", "vara", "vAgvid", "munipuNgava", "puNgava"]:
    print(f"{st:22s} | ont={str(ont.get(st)):10s} | pVocab={(\"PRAT:\"+st+\":1\") in pv}")
'

# 3. Diff Gold .ssl vs Predicted .ssl (Section 4):
python3 tools/ssl_diff.py /tmp/valmiki_gold.ssl /tmp/valmiki_pred.ssl --markdown
```

---

## 3. Human-Verified Gold Graph (`.ssl`)

> Validated **0 errors / 0 warnings** via `tools/vakyagraph_dsl.py validate` and verified **`8/8 exact=True`** in both Rust Python Vidyut and JS WASM Vidyut.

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
  - k1 -[karma @verified]-> e3 { sub: gauna, sutra: "1.4.51", reason: "Gauna Karma (Dvitiya 2/1) of Dvikarmaka dhatu pracC (person questioned)" }
  - e1 -[visheshana @verified]-> e2 { sub: bhedaka, reason: "Attributive visheshana agreeing with vAlmIkiH (m.1.1 — Prathama, NOT Dvitiya)" }
  - e3 -[visheshana @verified]-> e4 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e5 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1)" }
  - e3 -[visheshana @verified]-> e7 { sub: bhedaka, reason: "Attributive visheshana agreeing with nAradam (m.2.1, even though adjacent to vAlmIkiH)" }
  - e5 -[sambandha @verified]-> e6 { sub: nirdharana, sutra: "2.3.41", reason: "Nirdharana Shashthi (yataSca nirDAraRam 2.3.41): foremost among knowers of speech" }
```

---

## 4. Actual System Output (`.ssl` + Raw `v7.2` Diagnostic Scores)

```yaml
ssl: 1
meta:
  text: "tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||"
  script: slp1
  ai_model: PaniniGraph-v7.2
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
  - e1 -[visheshana]-> e4 { src: ai, meta: { prob: 0.341, v7_score: -1.139, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - e4 -[sambandha]-> e3 { src: ai, meta: { prob: 0.690, v7_score: 1.314, v7_label: SHESHA_SHASHTHI_OTHER } }
  - e5 -[visheshana]-> e1 { src: ai, meta: { prob: 0.382, v7_score: -0.796, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - e5 -[visheshana]-> e7 { src: ai, meta: { prob: 0.600, v7_score: 0.644, v7_label: VISHESHANA_ATTRIBUTIVE } }
  - k1 -[karma]-> e5 { src: ai, meta: { prob: 0.709, v7_score: 0.888, v7_label: KARMA } }
  - k1 -[karta @abhihita]-> e6 { src: ai, meta: { prob: 0.711, v7_score: 0.901, v7_label: KARTA } }
  - e6 -[visheshana]-> e2 { src: ai, meta: { prob: 0.144, v7_score: -2.978, v7_label: VISHESHANA_ATTRIBUTIVE } }
```

**Additional RAW H1 Diagnostic (`mode="raw"`, `PaniniGraph v7.2` INT8):**
- `paripapracCa -[KARMA]-> tapaHsvADyAyaniratam`: **`prob=0.754, score=+1.122`** *(beats `nAradam`!)*
- `paripapracCa -[KARMA]-> munipuNgavam`: `prob=0.711, score=+0.897`
- `paripapracCa -[KARMA]-> nAradam`: `prob=0.709, score=+0.888`
- `paripapracCa -[KARMA]-> varam`: `prob=0.290, score=-0.899`
- `paripapracCa -[KARTA]-> vAlmIkiH`: `prob=0.711, score=+0.901`
- `paripapracCa -[KARTA]-> tapasvI`: `prob=0.461, score=-0.156`

---

## 5. Automated `.ssl` Diff & Layered Fault Attribution

### `tools/ssl_diff.py` Verbatim Output
- **Exact Match:** `FAIL`
- **Nodes:** `8/8` aligned (pred=8, Node F1=`1.0000`)
- **Edges (LAS):** `6/7` (pred=7, LAS F1=`0.8571`, UAS F1=`0.8571`)
- **Fault Layers:** `L2_VYAKARANA_SOLVER`=1 *(plus sub-label `SHESHA_SHASHTHI_OTHER` vs `NIRDHARANA_SHASHTHI` & L1/L3 diagnostics below)*

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L2_VYAKARANA_SOLVER` | `ADJ_ON_ADJ_VISHESHANA_CHAINING` | `e3:nAradam -[visheshana]-> e5:varam` | `e1:tapaHsvADyAyanirataM -[visheshana]-> e4:varam` | Chained same-case modifier 'e4:tapaHsvADyAyaniratam' -> 'e5:varam' instead of flat star onto visheshya 'e3:nAradam' |

---

## 6. Deep Root-Cause Breakdown (By Layer)

1. **`L2_VYAKARANA_SOLVER` — `adj -> adj` Same-Vibhakti Visheshana Chaining (Star-on-Visheshya Invariant):**
   - In `pipeline/v7_factorizer_solver.py` (and mirrored JS `vakya/paninigraph_v7_client.js`), Stage 1/4 allows a `VISHESHANA_ATTRIBUTIVE` node (`tapaHsvADyAyaniratam`) to act as the head of another same-vibhakti `VISHESHANA_ATTRIBUTIVE` (`varam`), producing a 2-hop chain `nAradam -> tapaHsvADyAyaniratam -> varam`.
   - **Fix:** Enforce **Star-on-Visheshya** in Stage 4 (either as a hard solver constraint or post-assignment canonical flattening): whenever `M` attaches via same-vibhakti `VISHESHANA_ATTRIBUTIVE` to `H`, and `H` itself attaches via same-vibhakti `VISHESHANA_ATTRIBUTIVE` to `V`, re-parent `M` directly onto `V`! Cross-vibhakti modifiers (`vAgvidAm V6 -> varam V2`) are untouched.
2. **`L1_MORPH_ONTOLOGY` — 3 Concrete Lexical / Featurizer Gaps:**
   - **`vara` missing from `SUPERLATIVE_ADJ_STEMS`** (`pipeline/v7_node_featurizer.py:66-71`): `varizWa`, `SrezWa`, `uttama`, `pramuKa`, `agrya` are listed, but **`vara`** ("foremost/best") is absent! Adding `"vara"` immediately activates `h2_compat_flags` for **`2.3.41` `NIRDHARANA_SHASHTHI`** (`varam -> vAgvidAm`).
   - **`nirata` & `vAgvid` missing from `amarakosha_ontology.json`:** `tapaHsvADyAyanirata` has compound tail `nirata` (`ni+ram+kta` = "devoted to"), which maps to `None` instead of `O10_QUALITY_GUNA` (`[9]`); `vAgvid` ("knower of speech", tail `vid`) maps to `None` instead of `O1_HUMAN_DEVA` (`[0]`). Adding `nirata -> [9]` (and common `-rata`/`-nirata`/`-yukta`/`-sTa`/`-parAyaRa` compound adjective tails) plus `vAgvid -> [0]` gives `2.4.26` compound-tail grounding exact signal.
   - **`tapasvin` (`-vin`/`-in`/`-mat`/`-vat` possessive Taddhita adjectives `5.2.94/102`):** `tapasvin` is tagged only `[0]` (`O1_HUMAN_DEVA`), so `h2_compat_flags[3]` (`is_trilinga_adj`) is `0`, causing Head 2 to score `vAlmIkiH -[VISHESHANA]-> tapasvI` at **`-2.978 (prob=0.144)`**! Detecting productive possessive adjective suffixes (`-in`, `-vin`, `-min`, `-mat`, `-vat`) in `h2_compat_flags[3]` (or dual-tagging `[0, 9]`) generalizes cleanly across the entire language without hardcoding stems!
3. **`L3_NEURAL_SEMANTICS` — RAW H1 Proper-Noun vs. OOV-Compound Ranking & H2 Attributive Calibration:**
   - In RAW H1, `tapaHsvADyAyaniratam` (`0.754`) outranked `nAradam` (`0.709`) as Karma of `pracC`, and in H2 both `vAlmIkiH -> tapasvI` (`-2.978`) and `nAradam -> tapaHsvADyAyaniratam` (`-0.796`) were negative. Fixing the L1 ontology/adjective-flag gaps above + adding multi-epithet shloka frames (1 proper noun + 2-3 agreeing compound/`-vin`/superlative epithets + `2.3.41` Nirdharana Shashthi) will make both RAW H1 and H2 cleanly positive and well-calibrated.
4. **Optional Non-Blocking Note (UX / Pre-Parser Only):**
   - In the canonical verse `tapaHsvADyAyanirataM` has **no space** after `tapaH` (`8.3.36`). If a user accidentally types a space (`tapaH svADyAyanirataM`), `tapaH` splits off as a stray `n.2.1` node; an optional frontend/pre-parser `8.3.36` Auto-Samasa Collapse hint can be explored separately without conflating it with the core L1/L2/L3 fixes above.

---

## 7. Acceptance Criteria

- [ ] `python3 tools/ssl_diff.py gold.ssl pred.ssl` exits `0` (`Exact Match: PASS`, `7/7 LAS F1 = 1.0000`, `0` `ADJ_ON_ADJ_VISHESHANA_CHAINING` faults) on BOTH `pipeline/v7_factorizer_solver.py` (**DONE in `v7.3` on INT8 & Web-INT8!**) and `vakya/paninigraph_v7_client.js` *(pending 3 tiny JS mirror items below)*.
- [x] `varam -> vAgvidAm` predicts **`NIRDHARANA_SHASHTHI`** (`sub: nirdharana`, `2.3.41`, not `SHESHA_SHASHTHI_OTHER`) — verified `prob=0.8669 / +3.0461` (INT8) & `0.8653 / +3.0216` (Web-INT8).
- [x] `vAlmIkiH -> tapasvI` (`+8.2662 / 0.9961`) and `nAradam -> tapaHsvADyAyaniratam` (`+3.7866 / 0.9128`) achieve positive H2 attachment logits (`score > 0`, `prob > 0.50`), and `nAradam` (`0.7679 / +1.1963`) outranks `tapaHsvADyAyaniratam` (`0.6304 / +0.5340`) in RAW H1 `KARMA`.
- [x] `20/20` random word-order permutations remain `100%` identical (`0%` order drop) on BOTH INT8 and Web-INT8.
- [x] Zero regression across `v7.2` locked 7-split gates (**DONE: 35/35 `<= 0.294%` INT8 / `<= 0.285%` Web-INT8**), `13-family` (**130/130 FULL, 97.7% RAW**), `204-perm` (**204/204 FULL**), `tools/test_vakyagraph_dsl.py` (**8/8 PASS**), and `SamskritLearning/tests/vakya_audit.mjs` (**100% PASS across all 4 suites: 52/52 morph, 27/27 shlokas incl. 7/7 Valmiki 1.1.1, 65/65 layout, 40/40 `.ssl`**).

---

## 8. Comments & Iteration Log

### `[2026-12-30 08:22 IST] @usage-team (SamskritLearning + Scholar Review)`
- **Action:** `REPORTED`
- **Commit / Tag:** `samskrit-datagen-meta@5badb69` / `SamskritLearning@37c045f` / `PaniniGraph-70M@v7.2`
- **Notes:** Filed inaugural `.ssl`-driven issue using `tools/ssl_diff.py` + `issues/ISSUE_TEMPLATE.md`.

### `[2026-12-30 08:35 IST] @usage-team (Refinement & Deep Verification)`
- **Action:** `TRIAGED`
- **Commit / Tag:** `PaniniGraph-70M@v7.2` (`onnx_int8`)
- **Notes:** Clarified that the canonical shloka has **no space** in `tapaHsvADyAyanirataM` (`8.3.36`) and removed the accidental-space variant from primary scope so the AI team has zero distraction. Live `RAW` vs `FULL` + ontology audit on the true unspaced shloka isolated 4 genuine L1/L2/L3 root causes: (1) L2 `adj->adj` Visheshana chaining (`tapaHsvADyAyaniratam -> varam` instead of `nAradam -> varam`); (2) `vara` missing from `SUPERLATIVE_ADJ_STEMS` causing `SHESHA_SHASHTHI_OTHER` instead of `2.3.41` `NIRDHARANA_SHASHTHI` on `varam -> vAgvidAm`; (3) `nirata`/`vAgvid` missing from `amarakosha_ontology.json` + missing `-vin`/`-in`/`-mat`/`-vat` possessive-adjective compat flag on `tapasvin`; (4) RAW H1 (`tapaHsvADyAyaniratam 0.754 > nAradam 0.709`) and negative H2 logits (`vAlmIkiH->tapasvI -2.978`, `nAradam->tapaHsvADyAyaniratam -0.796`).

### `[2026-12-30 10:21 IST] @usage-team (DSL Alignment & AI Scope Clarification)`
- **Action:** `TRIAGED`
- **Commit / Tag:** `samskrit-datagen-meta@aef0e8f` (`specs/07_vakyagraph_dsl_spec.md`)
- **Notes:** Updated Gold `.ssl` edges to use the new first-class `sub:` property (`sub: nirdharana`, `sub: gauna`, `sub: bhedaka`), which `tools/vakyagraph_dsl.py` now auto-maps directly from `v7` Head-1/Head-2 labels (`NIRDHARANA_SHASHTHI`, `GAUNA_KARMA`, `VISHESHANA_ATTRIBUTIVE`). **Scope boundary for AI team:** Although `.ssl` now supports Shastric `virtual` modes (`nitya_adhyahara`, `arthapatti`, `anushanga`, `avivakshita`, `sandigdha`) for scholar commentary graphs (e.g., `varam -[sambandha { sub: nirdharana }]-> [janAnAm] (virtual: arthapatti) -[visheshana]-> vAgvidAm`), **PaniniGraph `v7` should NOT hallucinate virtual `arthapatti` nouns** — the neural target for `ISSUE-0001` remains strictly the 8-node surface graph (`varam -[sambandha { sub: nirdharana }]-> vAgvidAm`). Only `nitya_adhyahara` (`DROPPED_KARTA`/`DROPPED_KARMA` `1.4.105` & verbless `[asti]`) is in scope for inference.

### `[2026-12-30 15:08 IST] @ai-team (PaniniGraph v7.3 Shipped — AI Side 100% RESOLVED)`
- **Action:** `FIXED_AI_PENDING_WEB_PORT`
- **Commit / Tag:** `PaniniGraph-70M@v7.3` | `PaniniGraph-Vakya@v7.3` | `samskrit-datagen-meta@v7.3`
- **Summary of AI Fixes:**
  1. **`L1_MORPH_ONTOLOGY`:** Added `vara/pravara/sattama/agrya/muKya/jyezWa/kanizWa` to `SUPERLATIVE_ADJ_STEMS` and general `-vin`/`-min`/`-mat`/`-vat`/`-in` possessive Taddhita detection (`5.2.94/102`) in `pipeline/v7_node_featurizer.py`; updated `amarakosha_ontology.json` (`332/332 = 100.0%` purity, `28,259` stems, adding `nirata/rata/yukta/parAyaRa/... -> [9]`, `tapasvin/munipuNgava -> [0, 9]`, `nArada/vAgvid -> [0]`).
  2. **`L2_VYAKARANA_SOLVER`:** Enforced Stage 4 **Star-on-Visheshya** flattening in `pipeline/v7_factorizer_solver.py` (zero same-vibhakti `adj -> adj` chaining while keeping cross-vibhakti modifiers like `varam -> vAgvidAm` intact).
  3. **`L3_NEURAL_SEMANTICS`:** Added Bank 14 multi-epithet shloka + `2.3.41` Nirdharana training tuples (`pipeline/stage5_build_v7_tuples.py`) and built modular soup `s4_70_h1_50_00_50` (`Val Composite = 80.071`), exported as compact **`32.59 MB` INT8** (`<= 0.294%` 35/35 locked 7-split drift, `0.654/1.555 ms`, exact 37 ops, 0 `DequantizeLinear`) and **`44.86 MB` Web-INT8** (`<= 0.285%` 35/35 locked 7-split drift, `0.552/1.329 ms`, exact 37 ops, 0 `DequantizeLinear`).
  4. **`L0` & `.ssl` Tooling:** Added `NIRDHARANA -> sub: nirdharana` (`sutra: "2.3.41"`) mapping in `tools/vakyagraph_dsl.py` + `8.2.66` sandhi split & toggleable `8.3.36` Auto-Samasa Collapse in `tools/vakya_ai_bridge.py` (`tools/test_vakyagraph_dsl.py`: **8/8 PASS**).
- **Verbatim `tools/ssl_diff.py` Output (`v7.3` INT8 & Web-INT8, exit code `0`):**
  ```markdown
  ### `.ssl` Diff Summary (Vakya #1)
  - **Exact Match:** `PASS`
  - **Nodes:** `8/8` aligned (pred=8, Node F1=`1.0000`)
  - **Edges (LAS):** `7/7` (pred=7, LAS F1=`1.0000`, UAS F1=`1.0000`)
  - **Faults:** None (100% exact graph parity!)
  ```
- **Verified `v7.3` Diagnostics (INT8 / Web-INT8):**
  - `varam -[sambandha]-> vAgvidAm`: **`sub: nirdharana`**, **`sutra: "2.3.41"`**, `v7_label: NIRDHARANA_SHASHTHI` (`prob=0.8669 / +3.0461` INT8; `0.8653 / +3.0216` Web-INT8).
  - **RAW H1 `KARMA`:** `nAradam` (`0.7679 / +1.1963` INT8; `0.7623 / +1.1656` Web-INT8) > `tapaHsvADyAyaniratam` (`0.6304 / +0.5340`), `munipuNgavam` (`0.6038 / +0.4214`), `varam` (`0.2189 / -1.2723`).
  - **H2 Attributive Logits:** `vAlmIkiH -> tapasvI` **`+8.2662 (0.9961)`** (`+8.2801` Web-INT8); `nAradam -> tapaHsvADyAyaniratam` **`+3.7866 (0.9128)`** (`+3.6420` Web-INT8); `nAradam -> varam` **`+3.5628 (0.8989)`** (`+3.4560` Web-INT8); `nAradam -> munipuNgavam` **`+2.1914 (0.7894)`** (`+2.1429` Web-INT8).
  - **Permutations & Regressions:** `20/20` random word-order permutations 100% identical (`0%` drop); `130/130` (100% FULL / 97.7% RAW) 13-Family; `204/204` Live Perm; `52/52` Unseen Ashtadhyayi; `25/25` Blind OOV + Gap A/B/C + `ISSUE-0001` (`0/300` OOD DAG cycles); `332/332` Ontology Purity.
- **Tiny JS Mirror Items for `/vakya/` Web Team (to close `ISSUE-0001`):**
  1. Bump `vakya/paninigraph_v7_client.js` weights/ontology pull to tag **`v7.3`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.86 MB` + `amarakosha_ontology.json` `28,259` stems; 28-in/6-out ONNX signature unchanged).
  2. Mirror `v7_node_featurizer.py` L1 additions (`vara/pravara/sattama/agrya/muKya/jyezWa/kanizWa` in `SUPERLATIVE_ADJ_STEMS` + possessive `-vin`/`-min`/`-mat`/`-vat`/`-in` detection in `h2_compat_flags[3]`).
  3. Mirror `v7_factorizer_solver.py` Stage 4 **Star-on-Visheshya** flattening (no same-vibhakti `VISHESHANA_ATTRIBUTIVE` chaining onto another same-vibhakti `VISHESHANA_ATTRIBUTIVE`).

### `[2026-12-30 15:27 IST] @usage-team (Web Port Complete & Verified — CLOSED)`
- **Action:** `VERIFIED / CLOSED`
- **Commit / Tag:** `SamskritLearning@2ef175c` | `PaniniGraph-70M@v7.3` (`onnx_int8`) | `samskrit-datagen-meta@v7.3`
- **Summary of Web Verification & Port:**
  1. Upgraded `SamskritLearning/vakya/paninigraph_v7_client.js`, `vakya/index.html`, `vakya/dsl.js`, and `tests/vakya_audit.mjs` to pinned HuggingFace tag **`v7.3`** (`32.6 MB` INT8 / `44.9 MB` Web-INT8 + `28,259`-stem `amarakosha_ontology.json`).
  2. Mirrored all `v7.3` L1 (`SUPERLATIVE_ADJ_STEMS`, `TRILINGA_ADJ_STEMS`, `isPossessiveTaddhitaAdjNode`, `ont_only_tail` fallback) & L2 (**Star-on-Visheshya** anti-chaining, top-8 beam pruning, `1.4.105-108` active copula & `2.3.41` `sub: nirdharana` propagation) updates into JS.
  3. **Audit-caught bonus notes for AI team awareness:**
     - Keeping `resolveCompoundTail` gated on `!pVocab[stem]` (rather than `!in_ont`) preserves `sarvasampad -> sampad` (`PRAT:sampad:1`) so `RAMA_RAKSHA` (`ApadAm apahartAram dAtAram sarvasampadAm ...`) retains exact 2.3.65 pairing (`apahartAram->ApadAm`, `dAtAram->sarvasampadAm`) while still keeping `ontMap[stem]` ontology first.
     - Upgraded `vakya/parser.js` virtual copula synthesis for verbless 1st/2nd-person clauses (`aham CAtraH` -> `[asmi]` `purusha=2` per `1.4.107`), aligning cleanly with `v7.3`'s `1.4.105-108` copula invariant.
  4. **Verification Results (`v7.3` ONNX):**
     - `SamskritLearning/tests/vakya_audit.mjs`: **100% PASS** (`52/52` morph, `PASS` split, `27/27` shlokas including full `7/7` `VALMIKI_1_1_FULL` & `VALMIKI_1_1_SANDHI`, `65/65` layout, `40/40` `.ssl` round-trip).
     - **JS Hybrid + `v7.3` ONNX -> `tools/ssl_diff.py` vs `ISSUE-0001_gold.ssl`:** **Exact Match: `PASS` (`8/8` nodes, `7/7` LAS F1=`1.0000`, `10/10` random word-order permutations identical)** (`vAlmIkiH->tapasvI +8.28`, `varam-[nirdharana 2.3.41]->vAgvidAm +5.85`, `nAradam->varam +3.52`, `nAradam->tapaH.. +2.22`, `nAradam->munipuNgavam +2.15`, `paripapracCa->nAradam +1.16`).
     - **Python `tools/vakya_ai_bridge.py` (`v7.3`) -> `tools/ssl_diff.py`:** **Exact Match: `PASS` (`8/8` nodes, `7/7` LAS F1=`1.0000`)**; `tools/test_vakyagraph_dsl.py`: **8/8 PASS**.
- **Status:** **`CLOSED`**. Outstanding `.ssl`-driven cross-team collaboration!


