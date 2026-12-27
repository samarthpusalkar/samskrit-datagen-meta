# Spec 04: 4-Pillar Data Curation, Augmentation & Anti-Leakage Pipeline

**Core Axiom:** Never train semantic disambiguation on unconstrained random Paninian sentences. Real Sanskrit semantics (`Yogyata`, `Anekartha`, `Vivaksha`, `Samasa`) MUST originate from real Sanskrit corpora + Amarakosha ontology, and synthetic Paninian generation is strictly restricted to **semantic-preserving structural transformations** and **ontology-constrained last-resort tail backfill** (hard-capped at <= 25% of any slice).

---

## 1. The 4 Data Pillars

| Pillar | Tag | Target Volume | What It Supplies | Quality Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 1: Gold Real Corpora** | `P1_GOLD` | 25k - 60k sentences | Real `Yogyata`, natural `Vivaksha`, real `Samasa` & `Karaka` trees (`UoH STBC`, `DepNeCTI`, `DCS` gold subset, `UD Sanskrit`) | 100% human-annotated; Vidyut lattice match >= 99% (non-Paninian tagged `ARSHA_EPIC`). |
| **Pillar 2: Semantic-Preserving Augmentation** | `P2_AUGMENTED` | 400k - 1.2M sentences (from `train` P1 ONLY) | Voice invariance, `Tinanta <-> Kridanta` parity, `Vigraha <-> Samasa <-> Sanadi` parity, `Shloka` free-order invariance, hard semantic negatives | Deterministic Paninian round-trip (`INV-24`) = 100%; ZERO overlap with `val/test` `source_group_id`. |
| **Pillar 3: Panini-Constrained Silver Distillation** | `P3_SILVER` | 300k - 600k real DCS sentences | Broad real-world lexical coverage across all 2,229 Dhatus & 54k Kosha stems, multi-sentence discourse context | Teacher strictly constrained to Vidyut/Panini-legal candidates; ensemble agreement >= 0.80; passes `INV-01..INV-24`. |
| **Pillar 4: Adversarial Minimal Pairs & Class III Calibration** | `P4_ADVERSARIAL`, `P4_CALIBRATION` | 15k - 30k curated pairs | Guaranteed stress-tests for all 56 `AMB-*` codes + multi-hot soft targets for genuine Class III ambiguities | 100% verified by deterministic Paninian rules + human/expert audit. |

---

## 2. Pillar-2 Semantic-Preserving Rewrite Operators (Exact Spec)

Starting from a gold `(tokens, gold_graph)` in `train` Pillar 1, agents execute **7 deterministic, meaning-preserving Paninian operators**:

1. **`OP-VOICE-FLIP` (`Kartari <-> Karmani / Bhave`):**
   - Keeps identical semantic entities and roles; toggles `abhihita_slot` (`KARTA <-> KARMA/BHAVA`), updates `yak`, forces Atmanepada (`SUTRA:1.3.13`), flips `Karta` (`1st <-> 3rd`) and `Karma` (`2nd <-> 1st`), updates verb `purusha/vacana` to agree with the new Abhihita node.
2. **`OP-TIN-KRIT-SWAP` (`Tinanta <-> Kridanta`):**
   - Rewrites past/present/modal finite verbs to equivalent `Kta`, `Ktavatu`, `Kritya` (`Tavyat/Aniyar/Yat`), or `Shatri/Shanac` predicates while recomputing `2.3.65/66/71` case adjustments (`maya kartavyam` <-> `mama kartavyam`).
3. **`OP-VRITTI-COMPRESS` (`Vigraha <-> Samasa / Taddhita / Sanadi`):**
   - Applies `Samarthya` check (`2.1.1` — verifies no external `sapeksha` modifier blocks compression), then compresses/expands `Shashthi/Tatpurusha/Karmadharaya/Bahuvrihi`, `Apatya/Matup` Taddhita, and `Tumun + icchati <-> San` (`kartum icchati <-> cikirsati`).
4. **`OP-ORDER-SCRAMBLE` (`Prose <-> Shloka Hyperbaton`):**
   - Permutes token indices into valid prose permutations AND non-projective poetic hyperbaton (`V5 = SHLOKA_SCRAMBLED`) while keeping `gold_graph` unchanged (trains true order-agnostic `Anvaya`).
5. **`OP-NUMBER-PERSON-SWEEP`:**
   - Cycles `Vacana` (`SG -> DU -> PL`, fixing `Dvivacana` starvation!) and `Purusha` (`1 <-> 2 <-> 3`) on compatible animate subjects/objects, keeping ontology identical.
6. **`OP-DROPPED-ARG-ELLIPSIS` (`Adhyahara`):**
   - Drops overt `aham/tvam/sah` or copula `asti` on eligible sentences, marking the dropped node as `ADHYAHARA` so the model learns ellipsis recovery (`AMB-53`).
7. **`OP-HARD-SEMANTIC-NEGATIVE` (Contrastive Margin Training ONLY — NEVER positive gold):**
   - Generates Paninian-legal but semantically wrong competing graphs (e.g., swapping `Karta <-> Karana` on 3rd-case pairs, flipping `Visheshya <-> Visheshana`, attaching `4th Tadarthya` to main Kriya instead of `Tumun`, picking wrong `Dhatu` homonym) stored in `contrastive_negatives[]` so the loss function explicitly pushes down semantically broken parses!

---

## 3. Ontology-Constrained Backfill (Last Resort ONLY — Hard Cap <= 25%)

When `tools/coverage_auditor.py` reports a `RC1_ZERO_SUPPORT` or `RC2_LOW_SUPPORT_TAIL` cell on a rare Dhatu/Pratipadika that does not appear in DCS or UoH:
1. **Priority 1:** Mine DCS concordance for the exact `(dhatu_id/pratipadika_id, dim_value)` (`REAL_CORPUS_MINING`).
2. **Priority 2:** Apply `OP-VOICE-FLIP` / `OP-TIN-KRIT-SWAP` / `OP-NUMBER-PERSON-SWEEP` to an existing real sentence containing that root/stem (`AUGMENTATION_TARGETED`).
3. **Priority 3 (Last Resort):** Generate a sentence using the root's **Amarakosha Selectional Frame** (sampling ONLY nouns whose `ontology_classes` match the root's legal argument ontology, e.g., `Karta in {O1_HUMAN_DEVA, O2_ANIMAL}`, `Karana in {O5_TOOL_WEAPON}`, `Adhikarana in {O6_PLACE_SPACE}`), verified by teacher `Yogyata` sanity check + Paninian round-trip (`INV-24`).
   - **Hard Policy Guard:** No Tier-A or Tier-B ambiguity slice may exceed **25% Priority-3 synthetic share** (`real_plus_p2_ratio >= 0.75`).

---

## 4. Split Stratification & Zero-Leakage Contract

Create **5 strict splits** from `source_group_id` (work + chapter/sarga/kanda ID) **BEFORE** any Pillar-2 augmentation:
1. `train.jsonl` (~80% of P1 groups + all P2 augmentations of train P1 + train P3 silver + train P4)
2. `val.jsonl` (~10% of P1 groups + val P4 minimal pairs & calibration — **0% P2 synthetic augmentation**)
3. `test.jsonl` (~10% of P1 groups + test P4 minimal pairs & calibration — **locked; touched only at release**)
4. `ood_shloka.jsonl` (held-out unseen Kavya/Mahakavya sargas with heavy metrical hyperbaton & `Shlesha`)
5. `ood_shastra.jsonl` (held-out unseen Bhashya/Darshana commentary passages with deep nested compounds & `iti`-chains)

**Anti-Leakage Assertions (Checked Automatically by `validate_schemas.py`):**
- `source_group_id(train) ∩ source_group_id(val ∪ test ∪ ood_*) == empty`
- Normalized surface-SLP1 exact-match overlap between `train` and `val/test/ood_*` == `0`
- Every `AMB-01..AMB-56` code has >= `min_eval_samples` in `val` AND `test`.
