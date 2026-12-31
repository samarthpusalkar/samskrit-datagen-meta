# samskrit-meta-data-rules

**Formal Dataset Specification, Dimensional Coverage Framework, and Error-to-Distribution Traceability System for Neuro-Symbolic Paninian Sanskrit Disambiguation (50-90M Parameter Class).**

This repository is the **single source of truth** designed to be copied or cloned onto a remote AI workstation so autonomous data-generation, validation, and model-training agents can execute the entire pipeline without guesswork, silent coverage gaps, or unexplainable model failures.

---

## Released Models & Datasets: `PaniniGraph v7.6` (`ISSUE-0006` Exhaustive Ashtadhyayi Sutra Coverage & Generalization) + `PaniniGraph-70M v6.0` (Untouched Baseline)

> **Usage Team Update (`v7.6` LIVE RELEASE):** See [`USAGE_TEAM_UPDATE.md`](./USAGE_TEAM_UPDATE.md), [`reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md`](./reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md), and [`issues/`](./issues/README.md) for **`v7.6`** pull instructions (`PaniniGraphV7Runner.from_pretrained(..., revision="v7.6")`), locked 28-in/6-out ONNX contract ([`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)), **strict AST Ashtadhyayi Sutra Coverage Gate `PASS` (`33/33` H1, `11/11` H2, `29/29` sutra blocks, `0` micro-list loops, `0` contradictory supervision)**, **`14/14` (`99.03%`) held-out Sutra Coverage Audit**, **all-time record `COMP = 81.196`**, **`100.0% / 100.0%` 13-Family RAW & `204/204 (100.0%)` 204-Perm RAW identical across FP32 / INT8 / Web-INT8 (`0.0 pp` divergence)**, **dynamic `v7_kosha_fixed_linga.json` (`76,507` stems) + audited `amarakosha_ontology.json` (`403/403 = 100.0%`, `28,305` stems)**, **`Gate V7.5-OOV` PASS (`1.159%` INT8 / `1.304%` Web-INT8 `< 1.50%`)**, **`16/16` Gold `.ssl` Exact Match (`ISSUE-0001..0006`, `LAS=1.0000`, `vidyut_exact=True`) + Valmiki Ramayana 1.1.3 (`1` vakya, `20n/20e`, `4` `ext:samuccaya`, `vidyut_exact=True`)**, **`0.00e+00` bitwise permutation invariance**, **`52/52` Unseen**, **`42/42` Blind OOV (`0/300` DAG cycles)**, **`90.35%` `disjoint_vocab_eval` (`0.0000%` drop)**, **`34.70 MB` INT8 @ `1.626 ms`** / **`44.97 MB` Web-INT8 @ `1.608 ms`** (exact 37-op Web-safe op set, zero `DequantizeLinear`), and **`<= 0.293%` INT8 / `<= 0.134%` Web-INT8 parity across ALL 35/35 locked 7-split metrics** — while keeping **`v6.0` and `v7.0..v7.5.1` 100% untouched**!

- **`PaniniGraph v7.6` (LATEST Parallel Release on [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M), tag `v7.6`):** Drop-in Ashtadhyayi Sutra Coverage & Generalization upgrade over `v7.5.1` (`27,150,755` trainable params, exact 28-in/6-out ONNX contract, exact 12-class `MOD_REL_LABELS`, **ZERO positional encodings anywhere**, `onnx_max_perm_diff = 0.0`, `disjoint_vocab_eval` Canon vs Scram **`90.35%` vs `90.35%`**, exact **`0.0000%`** drop across H1, H2, H3, and PipeLAS); reaches **`100.0%/100.0%`** 13-Family RAW & **`204/204`** 204-Perm RAW identically across FP32 / INT8 / Web-INT8 (`0.0 pp` divergence), **`14/14` (`99.03%`)** held-out Ashtadhyayi Sutra Audit, and **`16/16` (`ISSUE-0001..0006`) Gold `.ssl` Exact Match PASS (`vidyut_exact=True`)**; **`paninigraph_v7_yogyata_int8.onnx` (`34.70 MB` @ `0.710 / 1.626 ms` 1K/3K CPU)** & **`paninigraph_v7_yogyata_web_int8.onnx` (`44.97 MB` @ `0.688 / 1.608 ms`)** + `v7_kosha_fixed_linga.json` (`76,507` stems); shares untouched `paninigraph_70m_samasa_int8.onnx` (`22.81 MB`).
- **`PaniniGraph-70M v6.0` (100% Untouched Production Baseline on [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M), tag `v6.0`):** `87,666,248` trainable params; multi-lineage `v6` Pareto Weighted Soup trained on `+95,982` real DCS Pillar-3 trees, Delta-2 open-vocab scrambled multi-Kriya & Samasa CKY polish; **Dual INT8 ONNX: `91.71 MB` Main + `22.81 MB` Samasa CKY** at **`5.96 ms + 0.85 ms/sent` CPU**; **Browser WASM/WebGPU-Safe `WEB_INT8`: `114.10 MB` Main + `41.31 MB` Samasa**.
- **Hugging Face Dataset:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v7.6` updates `v7_tuples/` manifest with strict-audited open-vocab contrastive banks `1.57M` H1 / `558k` H2 / `16.4k` H3 + `5,600` balanced sutra train graphs alongside untouched `2.23M` / `853k` / `123k` corpus splits, audited `amarakosha_ontology.json` `403/403`, `v7_kosha_fixed_linga.json` `76,507` stems, and locked zero-oracle-leakage val splits while preserving all `v6.0..v7.5.1` splits `100%` untouched; `0/27` NFKD-OOD contamination, `0` exact & `M↔m` cross-split leakage).
- **Version Traceability & Rollback:** Both GitHub and Hugging Face maintain immutable release tags **`v7.6`** (latest), **`v7.5.1`**, **`v7.5`**, **`v7.4`**, **`v7.3`**, **`v7.2`**, **`v7.1`**, **`v7.0`**, **`v7.0-rc1`**, **`v6.0`**, **`v6.0-rc2`**, **`v6.0-rc1`**, **`v5.1`**, **`v5.0`** (`v5`), **`v5.0-rc1`**, **`v4.0`** (`v4`), and **`v3.0`** (with preserved [`reports/v3/`](./reports/v3/) .. [`reports/v7.6/`](./reports/v7.6/) archives). Load any version explicitly via `revision="v7.6"`, `"v7.5.1"`, `"v7.5"`, `"v7.4"`, `"v7.3"`, `"v7.2"`, `"v7.1"`, `"v7.0"`, `"v6.0"`, `"v5.1"`, etc.
- **Full Technical Reports:** [`reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md`](./reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md) (`v7.6`) | [`reports/v7.5.1/PANINIGRAPH_V7_5_1_TECHNICAL_REPORT.md`](./reports/v7.5.1/PANINIGRAPH_V7_5_1_TECHNICAL_REPORT.md) (`v7.5.1`) | [`reports/v7.5/PANINIGRAPH_V7_5_TECHNICAL_REPORT.md`](./reports/v7.5/PANINIGRAPH_V7_5_TECHNICAL_REPORT.md) (`v7.5`) | [`reports/v7.4/PANINIGRAPH_V7_4_TECHNICAL_REPORT.md`](./reports/v7.4/PANINIGRAPH_V7_4_TECHNICAL_REPORT.md) (`v7.4`) | [`reports/v7.3/PANINIGRAPH_V7_3_TECHNICAL_REPORT.md`](./reports/v7.3/PANINIGRAPH_V7_3_TECHNICAL_REPORT.md) (`v7.3`) | [`reports/v7.2/PANINIGRAPH_V7_2_TECHNICAL_REPORT.md`](./reports/v7.2/PANINIGRAPH_V7_2_TECHNICAL_REPORT.md) (`v7.2`) | [`reports/v7.1/PANINIGRAPH_V7_1_TECHNICAL_REPORT.md`](./reports/v7.1/PANINIGRAPH_V7_1_TECHNICAL_REPORT.md) (`v7.1`) | [`reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md`](./reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md) (`v7.0`) | [`reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md) (`v6.0`)

### Locked 7-Split Evaluation (`v6.0` Monolithic Baseline — Untouched)

| Split | Sentences | INV Viol (FP32 / INT8) | Unary Acc | DAG LAS F1 (`v5.1 INT8` -> **`v6.0 FP32`** / **`INT8`** / **`Web-INT8`**) | `v6.0` INT8 Samasa (Macro) | `v6.0` INT8 Worst C2 | `v6.0` INT8 Top-2 / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl` (LOCKED)** | `10,155` | **`0.00% / 0.00%`** | **`98.89%`** | `78.84%` -> **`79.40%`** / **`79.30%`** / **`79.33%`** (`+0.46%`) | `77.92% (83.06%)` | `68.04%` | `99.35% / 0.0068` |
| **`val.jsonl`** | `9,326` | **`0.00% / 0.00%`** | **`98.86%`** | `77.23%` -> **`78.48%`** / **`78.38%`** / **`78.37%`** (`+1.15%`) | `77.78% (83.39%)` | `63.13%` | `99.48% / 0.0130` |
| **`ood_shloka.jsonl` (LOCKED)** | `893` | **`0.00% / 0.00%`** | **`98.61%`** | `55.57%` -> `52.91%` / `53.30%` / `52.82%` (Δ`+0.39%/-0.09%`) | `63.15% (70.86%)` | `47.92%` | `100.00% / 0.0137` |
| **`ood_shastra.jsonl` (LOCKED)** | `894` | **`0.00% / 0.00%`** | **`98.02%`** | `56.73%` -> **`60.01%`** / **`60.21%`** / **`60.17%`** (**`+3.48%`**) | `68.25% (73.43%)` | **`53.07%`** | `100.00% / 0.0223` |
| **`scrambled_multikriya_stress.jsonl`** | `600` | **`0.00% / 0.00%`** | **`98.88%`** | `50.87%` -> **`54.16%`** / **`54.03%`** / **`54.18%`** (**`+3.16% / +3.43%`**) | **`95.92% (95.92%)`** | **`19.23%`** | `100.00% / 0.0076` |
| **`disjoint_vocab_eval.jsonl` (Canon)** | `1,500` | **`0.00% / 0.00%`** | **`99.65%`** | `96.74%` -> **`97.95%`** / **`97.88%`** / **`97.83%`** (**`+1.14%`**) | — | **`95.26%`** | `100.00% / 0.0018` |
| **`disjoint_vocab_eval_scrambled.jsonl`** | `1,500` | **`0.00% / 0.00%`** | **`99.68%`** | `96.19%` -> **`97.39%`** / **`97.52%`** / **`97.37%`** (**`+1.33%`**) | — | **`95.06%`** | `100.00% / 0.0020` |

- **Primary-Sense Ontology Purity (`tools/audit_ontology_purity.py`, Gate G2):** **`262 / 262 (100.0% PASS)`** across all `O1..O14` classes (`28,053` stems, `avg_tags=1.189`, `max_tags=2`, `tvarita` & ~65 manner adverbs fixed).
- **Live Verification Suite (`pipeline/verify_v5_1_live.py`):** **`68 / 68 (100.0% PASS)`** identical on BOTH `onnx_int8` and `onnx_web_int8` (all `V51_ISSUE1/2A/2B/2C`, `LIVE-1/2/3/5/6`, `REQ2A/2C/2D`, `V6_DELTA2_PASSIVE_V3_SCRAMBLED`, and `V6_DELTA2_SATI_HETU_SCRAMBLED` PASS!).
- **Gate G10 Quantization Parity:** **100% PASS** (`<= 0.39%` INT8 & `<= 0.16%` Web-INT8 drift across ALL 7 splits!).

### Quickstart Inference (Dual INT8 ONNX + Primary-Sense `amarakosha_ontology.json`)
```python
from pipeline.inference import PaniniGraphPipeline

# Compact Server/CPU Dual INT8 ONNX (91.71 MB Main + 22.81 MB Samasa CKY + Primary-Sense ontology):
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0")
parsed = pipe.parse_record(vakya_record)
print(parsed["edges"], parsed["samasa"], parsed["adhyahara_predictions"])

# Browser WASM/WebGPU-safe Dual INT8 ONNX (100% unchanged v4/v5/v6 I/O signatures):
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v6.0")

# Rollback to earlier immutable releases anytime:
pipe_rc2 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v6.0-rc2")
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
