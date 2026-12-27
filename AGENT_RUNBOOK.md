# Autonomous Agent Execution Runbook (`AGENT_RUNBOOK.md`)

This runbook defines the deterministic, stage-gated workflow for remote AI workstations and autonomous agents executing dataset creation, coverage auditing, model training, and closed-loop error remediation.

**Rule 0 (Hard Stop Policy):** Never advance from Stage `N` to Stage `N+1` unless every Gate in Stage `N` returns `PASS`. Never bypass Paninian invariants (`registries/panini_invariants.yaml`). Never silently drop failing samples without logging them to `rejected_samples.jsonl` with an explicit rejection code.

---

## Workstation Directory Layout (Expected at Runtime)

```text
workstation_root/
├── samskrit-meta-data-rules/       # This specification & tooling repo (read-only specs)
├── reference_data/
│   ├── panini/                     # Copied from SamskritLearning/panini/data/
│   │   ├── dhatu_kosh.json         # 2,229 Dhatus
│   │   ├── shabda_kosh.json        # 4,004 Core Pratipadikas
│   │   ├── kosha_full.json         # 54,643 Full Dictionary Pratipadikas
│   │   ├── krut_pratyay.json       # 129 Kridanta Pratyayas
│   │   ├── sutras_kosh.json        # 3,983 Ashtadhyayi Sutras
│   │   └── ganapatha.json          # 262 Ganas
│   └── corpora/
│       ├── dcs/                    # Digital Corpus of Sanskrit (CoNLL-U / CSV)
│       ├── uoh_stbc/               # Univ. of Hyderabad Sanskrit Karaka Treebank
│       ├── depnecti_samasa/        # Compound Type & Bracketing Treebank
│       └── amarakosha_ontology/    # Amarakosha + IndoWordNet semantic classes
├── artifacts/
│   ├── profiles/                   # Generated per-Dhatu & per-Pratipadika dimension profiles
│   ├── datasets/
│   │   ├── pillar1_gold.jsonl
│   │   ├── pillar2_augmented.jsonl
│   │   ├── pillar3_silver.jsonl
│   │   ├── pillar4_adversarial_calib.jsonl
│   │   └── splits/{train,val,test,ood_shloka,ood_shastra}.jsonl
│   ├── coverage/
│   │   ├── coverage_cube_train.json
│   │   └── backfill_manifest.json
│   └── runs/<run_id>/
│       ├── predictions_val.jsonl
│       ├── predictions_test.jsonl
│       └── traceability_report.json
```

---

## Stage-by-Stage Execution Protocol

### Stage 0: Environment & Spec Integrity Check
1. Verify Vidyut (Python `vidyut-prakriya` / Rust CLI or WASM runner) and `reference_data/panini/` are installed and hash-verified.
2. Run:
   ```bash
   python3 tools/validate_schemas.py --check-repo
   ```
3. **Gate 0:** Exit code `0`, all 56 `AMB-*` codes valid, all 24 `INV-*` invariants loaded, zero orphan enum values.

### Stage 1: Build Lexical & Ontological Base Profiles (Dhatu + Pratipadika)
1. Assign every Dhatu (`2,229`) and Pratipadika (`4,004` core + `54,643` full) to a **Coverage Tier** (`TIER_A_CORE`, `TIER_B_STANDARD`, `TIER_C_LONGTAIL`) using DCS corpus frequency + pedagogical core lists.
2. Populate per-Dhatu metadata conforming to `schemas/dhatu_dimension_profile.schema.json`:
   - `dhatu_id`, `aupadeshika_slp1`, `gana`, `padi`, `it_status`, `karmakatva` (`A`/`S`/`D`),
   - **Upasarga-Dhatu Valency Table** (explicit overrides for `1.4.46-53`, `1.3.18-71`, and semantic shifts like `upa+vas`),
   - **Amarakosha Selectional Frames** (valid ontological classes `O1..O14` for `karta`, `karma`, `karana`, `sampradana`, `apadana`, `adhikarana`),
   - **Validity Mask** marking every Paninian-illegal `(D1..D12)` cell as `ILLEGAL_PANINI`.
3. Populate per-Pratipadika metadata conforming to `schemas/pratipadika_dimension_profile.schema.json`:
   - `pratipadika_id`, `slp1`, `base_linga`, `nitya_linga_flag`, `vritti_flags`, `ontology_classes` (`O1..O14`), `homonym_senses`, `syncretism_signature`,
   - **Validity Mask** marking Paninian-illegal `(P1..P11)` cells as `ILLEGAL_PANINI`.
4. **Gate 1:** 100% of `2,229` Dhatus and `4,004` Tier A/B Pratipadikas pass JSON Schema validation; 0 missing `ontology_classes` on Tier A stems.

### Stage 2: Pillar 1 Ingestion (Real Gold Corpora)
1. Ingest `UoH STBC`, `DepNeCTI Samasa`, and `DCS` gold annotations.
2. Map all tags into `schemas/vakya_sample.schema.json` (SLP1 canonical forms, Vidyut candidate lattices attached to EVERY token, gold reading + gold 3-bucket graph + `Karakatva-nirnaya-hetu` sutras).
3. Run Vidyut round-trip check: verify the gold reading appears in Vidyut's candidate lattice (log any `Arsha`/non-Paninian deviations with `register = ARSHA_EPIC` and `panini_deviation = true` rather than discarding silently).
4. **Gate 2:** >= 99.0% schema pass rate; every record passes `INV-01..INV-24` (or is explicitly tagged `ARSHA_EPIC`).

### Stage 3: Pillar 2 Semantic-Preserving Augmentation & Contrastive Negatives
1. **CRITICAL RULE:** Split Pillar 1 documents into `train / val / test` **by source text/chapter group FIRST** (before augmentation) so NO paraphrase/voice-flip of a `val`/`test` sentence EVER leaks into `train`!
2. On `train` Pillar-1 graphs ONLY, apply deterministic Paninian rewrites (`specs/04_data_curation_pipeline.md`):
   - `Kartari <-> Karmani` voice flips,
   - `Tinanta <-> Kridanta` (`Kta`, `Ktavatu`, `Kritya`, `Shatri/Shanac`) transformations,
   - `Vigraha <-> Samasa <-> Taddhita <-> Sanadi` compressions/expansions,
   - Prose <-> `Shloka` valid hyperbaton permutations,
   - Contrastive semantic-swap hard negatives (for contrastive margin loss).
3. **Gate 3:** Zero `source_group_id` overlap between `train` and `val/test`; 100% of augmented records pass deterministic round-trip recompilation and `INV-01..INV-24`.

### Stage 4: Pillar 3 Panini-Constrained Silver Distillation & Pillar 4 Adversarial/Calibration Sets
1. Run Vidyut candidate lattice builder across unannotated real DCS sentences (~500k sentences).
2. Run offline teacher model **strictly constrained to select ONLY from Paninian-legal candidate parses** (verified by Paninian constraint checker + round-trip check). Record teacher ensemble agreement score (`agreement_confidence`); reject parses below `0.80` unless flagged as Class III soft-target candidates.
3. Build Pillar 4:
   - Adversarial minimal pairs for all 56 `AMB-*` codes (minimum quotas in `registries/coverage_quotas.yaml`),
   - Class III soft-target calibration set (`multi_hot_targets`) where human/expert annotators confirm genuine single-sentence ambiguity.
4. **Gate 4:** Every `AMB-*` Class II code meets its `min_eval_samples` and `min_train_samples` quota.

### Stage 5: Dimensional Coverage Audit & Backfill Loop
1. Run:
   ```bash
   python3 tools/coverage_auditor.py \
     --dataset artifacts/datasets/splits/train.jsonl \
     --quotas registries/coverage_quotas.yaml \
     --ambiguity-registry schemas/ambiguity_registry.json \
     --out-cube artifacts/coverage/coverage_cube_train.json \
     --out-backfill artifacts/coverage/backfill_manifest.json
   ```
2. Inspect `backfill_manifest.json`. If any Tier-A Dhatu, Tier-A Pratipadika, or Class II `AMB-*` slice has `deficit > 0`:
   - Route `REAL_CORPUS_MINING` jobs to DCS concordance search first,
   - Route `AUGMENTATION_TARGETED` jobs to Pillar-2 semantic-preserving rewrites second,
   - Route `ONTOLOGY_CONSTRAINED_SYNTH` jobs (strictly obeying Amarakosha selectional frames) ONLY as last resort (capped at `<= 25%` of any slice's support).
3. Re-run `coverage_auditor.py` until **Gate 5** passes.
4. **Gate 5:**
   - Tier-A Dhatu valid 1-way marginal coverage >= `98%` and valid 2-way key interaction coverage >= `90%`.
   - Tier-A Pratipadika valid 1-way marginal coverage >= `98%` and valid 2-way key interaction coverage >= `90%`.
   - 100% of Class II `AMB-*` codes >= `min_train_samples` with >= `30%` real-corpus grounding.

### Stage 6: Train 50-90M Neuro-Symbolic Model
1. Train Factored Candidate-Graph Transformer (`specs/06_model_and_eval_contract.md`) with joint losses:
   - Unary reading cross-entropy (soft KL on Class III),
   - Biaffine arc + 3-bucket relation loss + contrastive margin against Pillar-2 hard negatives,
   - Compound bracketing + Samasa relation loss,
   - Temperature scaling calibration on `val`.
2. Decode `val`, `test`, `ood_shloka`, and `ood_shastra` through the deterministic **Paninian Constraint Decoder** (`INV-01..INV-24`).
3. **Gate 6:** `0.00%` Paninian invariant violations on decoded outputs; overall & per-slice metrics logged to `predictions_*.jsonl`.

### Stage 7: Error-to-Distribution Traceability & Closed-Loop Remediation
1. Run:
   ```bash
   python3 tools/error_tracer.py \
     --predictions artifacts/runs/<run_id>/predictions_val.jsonl \
     --coverage-cube artifacts/coverage/coverage_cube_train.json \
     --quotas registries/coverage_quotas.yaml \
     --out-report artifacts/runs/<run_id>/traceability_report.json \
     --out-backfill artifacts/runs/<run_id>/remediation_backfill.json
   ```
2. Review ranked `RC1..RC6` attributions:
   - `RC1_ZERO_SUPPORT` / `RC2_LOW_SUPPORT_TAIL` / `RC3_DISTRIBUTION_SKEW` / `RC4_SYNTHETIC_DOMAIN_GAP` -> **Feed `remediation_backfill.json` back into Stage 5 and retrain!**
   - `RC5_IRREDUCIBLE_CLASS_III` -> Verify Top-K recall and ECE calibration; add context window if needed.
   - `RC6_MODEL_OR_FEATURE_BOTTLENECK` -> Escalate to architecture/feature engineer (missing ontology tag, missing Upasarga valency override, or model capacity).
3. **Final Release Gate:** Meet all thresholds in `specs/06_model_and_eval_contract.md` across `test`, `ood_shloka`, and `ood_shastra`, with `< 1%` of remaining errors attributed to `RC1` or `RC2`.
