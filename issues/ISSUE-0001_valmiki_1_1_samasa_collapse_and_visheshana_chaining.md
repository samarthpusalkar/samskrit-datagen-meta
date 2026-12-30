# `ISSUE-0001` — Valmiki Ramayana 1.1.1: `adj->adj` Visheshana Chaining (L2), `2.3.41` Nirdharana Label on `vara` (L1/L3) & Negative H2 Logits on Compound / `-vin` Adjectives (L1/L3)

```yaml
issue_id: ISSUE-0001
status: OPEN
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

- [ ] `python3 tools/ssl_diff.py gold.ssl pred.ssl` exits `0` (`Exact Match: PASS`, `7/7 LAS F1 = 1.0000`, `0` `ADJ_ON_ADJ_VISHESHANA_CHAINING` faults) on BOTH `pipeline/v7_factorizer_solver.py` and `vakya/paninigraph_v7_client.js`.
- [ ] `varam -> vAgvidAm` predicts **`NIRDHARANA_SHASHTHI`** (`2.3.41`, not `SHESHA_SHASHTHI_OTHER`).
- [ ] `vAlmIkiH -> tapasvI` and `nAradam -> tapaHsvADyAyaniratam` achieve positive H2 attachment logits (`score > 0`, `prob > 0.50`), and `nAradam` outranks `tapaHsvADyAyaniratam` in RAW H1 `KARMA`.
- [ ] `10/10` random word-order permutations remain `100%` identical (`0%` order drop).
- [ ] Zero regression across `v7.2` locked 7-split gates, `13-family`, `204-perm`, `tools/test_vakyagraph_dsl.py`, and `SamskritLearning/tests/vakya_audit.mjs`.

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
