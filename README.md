# samskrit-meta-data-rules

**Formal Dataset Specification, Dimensional Coverage Framework, and Error-to-Distribution Traceability System for Neuro-Symbolic Paninian Sanskrit Disambiguation (50-90M Parameter Class).**

This repository is the **single source of truth** designed to be copied or cloned onto a remote AI workstation so autonomous data-generation, validation, and model-training agents can execute the entire pipeline without guesswork, silent coverage gaps, or unexplainable model failures.

---

## Released Model & Dataset: `PaniniGraph-70M` (`v5.0`) + `PaniniGraph-Vakya` (`v5.1`)

- **Hugging Face Model:** [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M) (`84,261,653` trainable params; 4-member pure-`v5` Pareto Soup; `MAX_TOKS=64`, `max_rel_pos=32`, 16-dim pairwise morpho-semantic bias; **Dual INT8 ONNX: `83.03 MB` Main + `24.49 MB` Samasa CKY** at **`4.26 ms + 0.58 ms/sent` CPU**; **Browser WASM/WebGPU-Safe `WEB_INT8`: `125.39 MB` Main + `62.96 MB` Samasa**; **`amarakosha_ontology.json`: `55,899` Stage-1 Amarakosha SLP1 stems**; **`3.44 ms/sent` RTX 5080 BF16**)
- **Hugging Face Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`199,134` Paninian-verified Vakya graphs across 7 locked splits including `disjoint_vocab_eval`, full independent purity & provenance audit, `0/27` NFKD-OOD contamination, `0` exact & `M↔m` cross-split leakage)
- **Version Traceability & Rollback:** Both GitHub and Hugging Face maintain immutable release tags **`v5.0`** (`v5`, latest), **`v5.0-rc1`**, **`v4.0`** (`v4`), and **`v3.0`** (with preserved [`reports/v3/`](./reports/v3/), [`reports/v4/`](./reports/v4/), [`reports/v5rc1/`](./reports/v5rc1/), and [`reports/v5/`](./reports/v5/) archives). Load any version explicitly via `revision="v5.0"`, `"v5.0-rc1"`, `"v4.0"`, or `"v3.0"`.
- **Full Technical Report, Architecture, Ablations & Usage:** [`reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md)

### Locked 6-Split Evaluation (`v5.0` FP32 & Dual INT8 ONNX vs `v4.0` & `v3.0`)

| Split | Sentences | INV Viol (FP32 / INT8) | Unary Acc | DAG LAS F1 (`v3.0` -> `v4.0` -> **`v5.0 FP32`** / **`v5.0 INT8`**) | `v5.0` INT8 Samasa (Macro) | `v5.0` INT8 Worst C2 | `v5.0` INT8 Top-2 / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl` (LOCKED)** | `10,155` | **`0.00% / 0.00%`** | **`98.89%`** | `78.06%` -> `78.95%` -> **`78.72%`** / **`78.76%`** (`Δ=+0.04%`) | **`74.28% (80.21%)`** | **`68.08%`** | **`100.00% / 0.0012`** |
| **`val.jsonl`** | `9,326` | **`0.00% / 0.00%`** | **`98.90%`** | `76.73%` -> `77.65%` -> **`77.65%`** / **`77.62%`** (`Δ=-0.03%`) | **`73.89% (80.55%)`** | **`65.33%`** | **`100.00% / 0.0028`** |
| **`ood_shloka.jsonl` (LOCKED)** | `893` | **`0.00% / 0.00%`** | **`98.04%`** | `55.43%` -> `56.49%` -> **`55.84%`** / **`55.96%`** (`Δ=+0.12%`) | **`60.30% (67.72%)`** | **`47.62%`** | **`100.00% / 0.0181`** |
| **`ood_shastra.jsonl` (LOCKED)** | `894` | **`0.00% / 0.00%`** | **`97.74%`** | `55.83%` -> `56.27%` -> **`55.80%`** / **`55.38%`** (`Δ=-0.42%`) | **`63.71% (69.04%)`** | **`48.85%`** | **`100.00% / 0.0195`** |
| **`scrambled_multikriya_stress.jsonl`** | `600` | **`0.00% / 0.00%`** | **`98.88%`** | `48.36%` -> `52.52%` -> **`53.65%`** / **`53.53%`** (`Δ=-0.12%`) | **`94.90% (94.90%)`** | `15.38%` | **`100.00% / 0.0023`** |
| **`disjoint_vocab_eval.jsonl` (NEW `LIM-1`)** | `1,200` | **`0.00% / 0.00%`** | **`99.61%`** | `—` -> `58.27%` -> **`97.45%`** / **`97.50%`** (`+39.23%` vs `v4.0`!) | — | **`96.15%`** | **`100.00% / 0.0029`** |

- **Observed Lexical Coverage (`LIM-1` Open-Vocab):** **`2,141 / 2,229` (`96.1%`)** Ashtadhyayi Dhatupatha roots and **`47,275`** Pratipadikas (`17,075` open-vocab training stems × `987` Dhatus with **`0%` stem/Dhatu overlap** against `disjoint_vocab_eval`).
- **Live Free-Word-Order & `REQ-1..5` + `GAP-V5-A/B` Gate:** **`29 / 29 (100.0%)`** on `LIVE-1..5` + `REQ-2a/b/c/d` (canonical & scrambled) on BOTH `onnx_int8` and `onnx_web_int8`, plus `GAP-V5-A` (`sidDe -> rAtriBojane: KARTA`) and `GAP-V5-B` (`DROPPED_KARMA`).
- **Mandatory INT8 Quantization Gate (`REQ-4` Fixed):** **PASS** on all 6 splits — max LAS drop `-0.42%` (gate `<= -0.50%`), max ECE drift `+0.0005` (gate `<= 0.005`), **`0.00%`** Paninian invariant violations verified directly on Dual INT8 ONNX.

### Quickstart Inference (Dual INT8 ONNX + `amarakosha_ontology.json`)
```python
from pipeline.inference import PaniniGraphPipeline

# Compact Server/CPU Dual INT8 ONNX (83 MB Main + 24.5 MB Samasa CKY + amarakosha_ontology.json):
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v5.0")
parsed = pipe.parse_record(vakya_record)
print(parsed["edges"], parsed["samasa"], parsed["adhyahara_predictions"])

# Browser WASM/WebGPU-safe Dual INT8 ONNX (100% unchanged v4/v5 I/O signatures):
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v5.0")

# Rollback to earlier immutable releases anytime:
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
