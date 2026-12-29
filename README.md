# samskrit-meta-data-rules

**Formal Dataset Specification, Dimensional Coverage Framework, and Error-to-Distribution Traceability System for Neuro-Symbolic Paninian Sanskrit Disambiguation (50-90M Parameter Class).**

This repository is the **single source of truth** designed to be copied or cloned onto a remote AI workstation so autonomous data-generation, validation, and model-training agents can execute the entire pipeline without guesswork, silent coverage gaps, or unexplainable model failures.

---

## Released Model & Dataset: `PaniniGraph-70M` (`v6.0-rc2`) + `PaniniGraph-Vakya` (`v6.0-rc2`)

> **Usage Team Update (4:00 PM IST Drop):** See [`USAGE_TEAM_UPDATE.md`](./USAGE_TEAM_UPDATE.md) for pull instructions, full delta status (`v6_final_delta_prompt.txt`), and the active 5:00 PM IST `v6.0` Final background polish roadmap!

- **Hugging Face Model:** [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M) (`87,666,248` trainable params; 4-member `v6` Pareto Weighted Soup with `+95,982` real DCS Pillar-3 trees, Delta-2 open-vocab scrambled multi-Kriya, 3-step Differentiable 2nd-Order MFVI, 32k freq-ranked `prat_vocab.json`, Mid-Backbone Order Gate & 11-way Nested Samasa CKY; **Per-Channel Dual INT8 ONNX: `87.21 MB` Main + `22.81 MB` Samasa CKY** at **`5.79 ms + 0.85 ms/sent` CPU**; **Browser WASM/WebGPU-Safe `WEB_INT8`: `109.60 MB` Main + `41.31 MB` Samasa**; **Primary-Sense `amarakosha_ontology.json`: `28,053` stems, `avg_tags=1.189`, `max_tags=2`, `262/262 (100.0% PASS)`**; **100% unchanged Dual ONNX 20-in/6-out & 9-in/3-out signatures**)
- **Hugging Face Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`273,189` train + 7 locked evaluation splits including canonical & scrambled `disjoint_vocab_eval`, purified `amarakosha_ontology.json`, `0/27` NFKD-OOD contamination, `0` exact & `M↔m` cross-split leakage)
- **Version Traceability & Rollback:** Both GitHub and Hugging Face maintain immutable release tags **`v6.0-rc2`** (latest), **`v6.0-rc1`**, **`v5.1`**, **`v5.0`** (`v5`), **`v5.0-rc1`**, **`v4.0`** (`v4`), and **`v3.0`** (with preserved [`reports/v3/`](./reports/v3/), [`reports/v4/`](./reports/v4/), [`reports/v5rc1/`](./reports/v5rc1/), [`reports/v5/`](./reports/v5/), [`reports/v5.1/`](./reports/v5.1/), and [`reports/v6.0-rc2/`](./reports/v6.0-rc2/) archives). Load any version explicitly via `revision="v6.0-rc2"`, `"v5.1"`, `"v5.0"`, `"v4.0"`, or `"v3.0"`.
- **Full Technical Report, Architecture, Ablations & Usage:** [`reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md)

### Locked 7-Split Evaluation (`v6.0-rc2` FP32, Dual INT8 & Web-INT8 vs `v5.1`)

| Split | Sentences | INV Viol (FP32 / INT8) | Unary Acc | DAG LAS F1 (`v5.1 INT8` -> **`v6.0-rc2 FP32`** / **`INT8`** / **`Web-INT8`**) | `v6.0-rc2` INT8 Samasa (Macro) | `v6.0-rc2` INT8 Worst C2 | `v6.0-rc2` INT8 Top-2 / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl` (LOCKED)** | `10,155` | **`0.00% / 0.00%`** | **`98.90%`** | `78.84%` -> **`79.31%`** / **`79.22%`** / **`79.19%`** (`+0.38%`) | `77.96% (83.14%)` | `68.11%` | `99.49% / 0.0076` |
| **`val.jsonl`** | `9,326` | **`0.00% / 0.00%`** | **`98.83%`** | `77.23%` -> **`78.25%`** / **`78.22%`** / **`78.19%`** (`+0.99%`) | `77.84% (83.35%)` | `62.60%` | `99.48% / 0.0102` |
| **`ood_shloka.jsonl` (LOCKED)** | `893` | **`0.00% / 0.00%`** | **`98.52%`** | `55.57%` -> `52.91%` / `52.37%` / `52.60%` (Web Δ`-0.31%`) | `63.15% (71.07%)` | `46.63%` | `100.00% / 0.0124` |
| **`ood_shastra.jsonl` (LOCKED)** | `894` | **`0.00% / 0.00%`** | **`98.04%`** | `56.73%` -> **`59.55%`** / **`59.49%`** / **`59.93%`** (**`+2.76% / +3.46%`**) | `68.75% (73.65%)` | **`52.94%`** | `100.00% / 0.0220` |
| **`scrambled_multikriya_stress.jsonl`** | `600` | **`0.00% / 0.00%`** | **`98.90%`** | `50.87%` -> **`54.27%`** / **`53.86%`** / **`53.99%`** (**`+2.99% / +3.24%`**) | **`94.90% (94.90%)`** | **`19.23%`** | `100.00% / 0.0071` |
| **`disjoint_vocab_eval.jsonl` (Canon)** | `1,500` | **`0.00% / 0.00%`** | **`99.67%`** | `96.74%` -> **`98.02%`** / **`98.00%`** / **`97.99%`** (**`+1.26%`**) | — | **`95.85%`** | `100.00% / 0.0023` |
| **`disjoint_vocab_eval_scrambled.jsonl`** | `1,500` | **`0.00% / 0.00%`** | **`99.62%`** | `96.19%` -> **`97.44%`** / **`97.49%`** / **`97.47%`** (**`+1.30%`**) | — | **`94.86%`** | `100.00% / 0.0035` |

- **Primary-Sense Ontology Purity (`tools/audit_ontology_purity.py`, Gate G2):** **`262 / 262 (100.0% PASS)`** across all `O1..O14` classes (`28,053` stems, `avg_tags=1.189`, `max_tags=2`, `tvarita` & manner adverbs fixed).
- **Live Verification Suite (`pipeline/verify_v5_1_live.py`):** `63 / 68` identical on BOTH `onnx_int8` and `onnx_web_int8` (`V6_DELTA2_PASSIVE_V3_SCRAMBLED` PASS; remaining 4 checks targeted for 5:00 PM IST `v6.0` Final).

### Quickstart Inference (Dual INT8 ONNX + Primary-Sense `amarakosha_ontology.json`)
```python
from pipeline.inference import PaniniGraphPipeline

# Compact Server/CPU Dual INT8 ONNX (87.21 MB Main + 22.81 MB Samasa CKY + Primary-Sense ontology):
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0-rc2")
parsed = pipe.parse_record(vakya_record)
print(parsed["edges"], parsed["samasa"], parsed["adhyahara_predictions"])

# Browser WASM/WebGPU-safe Dual INT8 ONNX (100% unchanged v4/v5/v6 I/O signatures):
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v6.0-rc2")

# Rollback to earlier immutable releases anytime:
pipe_v51 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.1")
pipe_v5 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.0")
pipe_v4 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v4.0")
pipe_v3 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v3.0")
```

---

## Core Design Principles

1. **Neuro-Symbolic Division of Labor:**
   - **Symbolic Engine (Vidyut + Paninian Rules):** Deterministically owns 100% of Class I grammar (morphology, inflection, Sandhi/Prakriya, legal candidate generation, and hard output constraints `INV-01..INV-24`).
   - **Neural Model (50-90M Factored Candidate-Graph Transformer):** Owns ONLY Class II sentence/discourse semantics (`Yogyata`, `Akanksha`, `Anekartha` sense, multi-kriya attachment, `Samasa`/`Taddhita` disambiguation, and `Vivaksha` scoring).
   - **Calibrated Uncertainty Layer:** Class III irreducible ambiguities (isolated `krishnasya kritih`, poetic `Shlesha`, cross-sentence dropped Karma) are modeled with **multi-hot soft targets** and evaluated by Top-K / Brier / ECE calibration — never forced to hallucinate 99% confidence.
2. **Scope Boundary (Segmentation Outsourced):**
   - Sandhi splitting and compound boundary segmentation (the NP-hard character-segmentation problem) are explicitly treated as an upstream module. Every record in this dataset begins from a **segmented pada sequence** (with optional pre-split compound component boundaries for `Samasta-pada`).
3. **Zero Synthetic-Semantics Trap:**
   - Random `(Dhatu, Pratipadika)` Paninian generation produces syntactically valid nonsense (`agnina sicyate`, `banena ramena ravanah hatah`).
   - All training semantics MUST be anchored in **real Sanskrit corpora + Amarakosha ontology** (Pillar 1), multiplied via **semantic-preserving Paninian transformations** (Pillar 2), scaled via **Panini-constrained silver distillation** (Pillar 3), and stress-tested via **adversarial minimal pairs + Class III calibration sets** (Pillar 4).
4. **Exhaustive Per-Root & Per-Stem Dimensional Coverage:**
   - Every Dhatu (`2,229` canonical Dhatupatha entries) is tracked across **12 variation dimensions (`D1..D12`)**.
   - Every Pratipadika (`4,004` core curated + `54,643` full Kosha entries) is tracked across **11 variation dimensions (`P1..P11`)**.
   - Every Vakya is tracked across **10 structural dimensions (`V1..V10`)**.
   - Impossible Paninian cells (e.g., Akarmaka root in Karmani voice, Parasmaipada in Karmani/Bhave per `1.3.13`) are formally marked `ILLEGAL_PANINI`, so coverage percentage is always measured over **legally valid cells only**.
5. **Closed-Loop Debuggability & Traceability:**
   - Every validation/test accuracy metric and every single wrong prediction is joined back against the **Training Distribution Coverage Cube** and automatically attributed to one of 6 root causes (`RC1_ZERO_SUPPORT` through `RC6_MODEL_OR_FEATURE_BOTTLENECK`), emitting a deterministic `backfill_manifest.json` for autonomous remediation.

---

## Repository Map

| Path | Role |
| :--- | :--- |
| [`initial_problem_prompt.txt`](./initial_problem_prompt.txt) | Copy-paste kickoff prompt with full problem context, GPU/resource header block, and final reporting contract for remote AI agents. |
| [`v4_upgrade_prompt.txt`](./v4_upgrade_prompt.txt) | Focused v4 upgrade prompt derived from live benchmark + traceability audit (Samasa ONNX export, treebank particle harmonization, live Kridanta AMB-21/28, OOD Shastra/Kavya, INT8 eval gate). |
| [`v5_upgrade_prompt.txt`](./v5_upgrade_prompt.txt) | Focused v5 upgrade prompt derived from v4 blind free-word-order & live audit (`amarakosha_ontology.json` export, AMB-14/35/38/01/24 fixes, real OOD Shastra/Kavya data without self-distillation, INT8 per-AMB reporting fix). |
| [`AGENT_RUNBOOK.md`](./AGENT_RUNBOOK.md) | Autonomous remote-agent execution protocol (Stages 0..7, acceptance gates, stop conditions). |
| [`specs/01_ambiguity_taxonomy.md`](./specs/01_ambiguity_taxonomy.md) | Exhaustive Class I / II / III ambiguity catalog (`AMB-01..AMB-56`) across all 8 Adhyayas + discourse hurdles. |
| [`specs/02_semantic_ir_spec.md`](./specs/02_semantic_ir_spec.md) | Formal bidirectional Vakya Semantic Graph IR (Recursive Pada, 3-Bucket Kriya Frame, `Vivaksha/Vritti` encoding dials). |
| [`specs/03_dimensional_coverage_spec.md`](./specs/03_dimensional_coverage_spec.md) | Per-Dhatu (12D), Per-Pratipadika (11D), Per-Vakya (10D) variation cubes, Tier A/B/C quotas, and validity masks. |
| [`specs/04_data_curation_pipeline.md`](./specs/04_data_curation_pipeline.md) | 4-Pillar data curation, semantic-preserving augmentation, contrastive negatives, and split/leakage rules. |
| [`specs/05_traceability_and_debugging.md`](./specs/05_traceability_and_debugging.md) | Error-to-Distribution Traceability framework (`RC1..RC6`), slice dashboards, and active-backfill loop. |
| [`specs/06_model_and_eval_contract.md`](./specs/06_model_and_eval_contract.md) | 50-90M Factored Candidate-Graph Transformer architecture, hard Paninian decoder, and release eval gates. |
| [`schemas/vakya_sample.schema.json`](./schemas/vakya_sample.schema.json) | Formal JSON Schema (Draft 2020-12) for every JSONL dataset record. |
| [`schemas/dhatu_dimension_profile.schema.json`](./schemas/dhatu_dimension_profile.schema.json) | Formal JSON Schema for per-Dhatu 12D profiles and coverage cubes. |
| [`schemas/pratipadika_dimension_profile.schema.json`](./schemas/pratipadika_dimension_profile.schema.json) | Formal JSON Schema for per-Pratipadika 11D profiles and coverage cubes. |
| [`schemas/ambiguity_registry.json`](./schemas/ambiguity_registry.json) | Machine-readable registry of all 56 formal Ambiguity Codes (`AMB-01..AMB-56`) with sutras and quotas. |
| [`schemas/traceability_report.schema.json`](./schemas/traceability_report.schema.json) | Formal JSON Schema for error attribution reports and auto-generated backfill manifests. |
| [`registries/dimension_axes.yaml`](./registries/dimension_axes.yaml) | Canonical enum definitions for all Dhatu, Pratipadika, Vakya, Samasa, and Amarakosha Ontology axes. |
| [`registries/panini_invariants.yaml`](./registries/panini_invariants.yaml) | Machine-checkable hard Paninian invariants (`INV-01..INV-24`). |
| [`registries/coverage_quotas.yaml`](./registries/coverage_quotas.yaml) | Minimum sample quotas per Tier, Dimension, Pairwise Interaction, and Ambiguity Code. |
| [`tools/validate_schemas.py`](./tools/validate_schemas.py) | Validates all JSON/YAML registries, dataset JSONL files, and hard Paninian invariants. |
| [`tools/coverage_auditor.py`](./tools/coverage_auditor.py) | Computes N-D coverage cubes, detects zero/sparse valid cells, and emits `backfill_manifest.json`. |
| [`tools/error_tracer.py`](./tools/error_tracer.py) | Joins model evaluation errors with training coverage cubes -> outputs ranked `RC1..RC6` root-cause report + remediation jobs. |
| [`pipeline/`](./pipeline/) | End-to-end Stages 1–7 production implementation (`panini_engine.py`, `paninigraph_model.py`, `inference.py`, `stage1..stage7` scripts, DCS MLM pretraining, Greedy Weighted Model Soup, ONNX INT8 export). |
| [`reports/`](./reports/) | Full technical report ([`PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md)), Hugging Face model card, locked `eval_scorecard.json`, `traceability_summary.json`, `export_manifest.json`, and `config.json`. |

---

## Canonical Encoding Standard

All machine-readable Sanskrit strings in JSONL records, registries, and IDs MUST use **SLP1** (matching Vidyut's native encoding) as the canonical key, with optional `iast` / `deva` display fields only in presentation exports:
- Canonical Dhatu ID: `DHATU:<code_from_dhatupatha>` (e.g., `DHATU:01.0001` for `BU`, `DHATU:08.0010` for `qukfY`).
- Canonical Pratipadika ID: `PRAT:<slp1_stem>:<homonym_idx>` (e.g., `PRAT:Apad:1`, `PRAT:rAma:1`, `PRAT:go:1`).
- Canonical Sutra ID: `SUTRA:<adhyaya>.<pada>.<number>` (e.g., `SUTRA:2.3.1`, `SUTRA:1.4.49`).
- Canonical Ambiguity ID: `AMB-<01..56>` from `schemas/ambiguity_registry.json`.

---

## Quick Verification (Zero External Dependencies Required)

```bash
python3 tools/validate_schemas.py --self-test
python3 tools/coverage_auditor.py --demo
python3 tools/error_tracer.py --demo
```
