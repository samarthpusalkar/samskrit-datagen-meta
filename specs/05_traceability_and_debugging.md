# Spec 05: Error-to-Distribution Traceability & Debuggability Framework

**Goal:** Every single percentage point of model accuracy — and every single inaccurate prediction on `val`, `test`, `ood_shloka`, or `ood_shastra` — MUST be mathematically traceable back to the exact training distribution slice that caused it. **No black-box debugging.**

---

## 1. End-to-End Provenance Keys (Carried on Every Record & Prediction)

Every record in `train.jsonl` and every prediction in `predictions_*.jsonl` carries deterministic join keys:
- `sample_id`, `source_group_id`, `provenance_pillar`
- Per-token: `dhatu_id` / `pratipadika_id`, `dim_slice_keys[]` (exact 1-way and 2-way `(dim=val)` keys from Spec 03), `sutra_ids[]`
- Per-edge/error: `ambiguity_codes[]` (`AMB-01..AMB-56`), `gold_label`, `pred_label`, `gold_prob`, `pred_prob`, `is_class_iii_soft`

---

## 2. The 6 Mutually Exclusive Root-Cause Attribution Codes (`RC1` .. `RC6`)

When `tools/error_tracer.py` inspects any wrong prediction `e` (unary reading mismatch, arc/relation mismatch, or Samasa tree mismatch), it queries the **Training Coverage Cube (`coverage_cube_train.json`)** for `e`'s exact `(entity_id, dim_slice, amb_code, gold_label, pred_label)` and assigns a deterministic root cause in strict priority order:

| Priority | Root-Cause Code | Exact Mathematical Trigger | Automated Action |
| :--- | :--- | :--- | :--- |
| **1** | **`RC5_IRREDUCIBLE_CLASS_III`** | `is_class_iii_soft == true` AND `pred_label` is in `soft_targets` with `prob >= 0.25` | **Not a true model error.** Route to Calibration / Top-K metric; if `ECE > 0.05`, adjust temperature scaling or expand `V8_context_window`. |
| **2** | **`RC1_ZERO_SUPPORT`** | `train_count(entity_id, dim_slice) == 0` OR `train_count(amb_code, gold_label) == 0` | **Critical Data Gap!** Emit `PRIORITY_1` job to `remediation_backfill.json` targeting exact `(entity_id, dim_slice, amb_code)`. |
| **3** | **`RC2_LOW_SUPPORT_TAIL`** | `1 <= train_count(slice) < quota_min(tier, slice)` | **Starved Tail!** Emit `PRIORITY_2` backfill job for `deficit = quota_min - train_count`. |
| **4** | **`RC3_DISTRIBUTION_SKEW`** | `train_count(slice) >= quota_min` AND `train_count(pred_label | context_slice) / max(1, train_count(gold_label | context_slice)) >= 5.0` | **Prior Bias!** Emit `PRIORITY_2` contrastive minimal-pair + minority-upsampling job balancing `gold_label` vs `pred_label`. |
| **5** | **`RC4_SYNTHETIC_DOMAIN_GAP`** | `train_count(slice) >= quota_min` AND `real_ratio(slice) < 0.25` (slice came >75% from Pillar-3/synthetic data, starved of Pillar-1 gold!) | **Domain Shift!** Emit `PRIORITY_2` `REAL_CORPUS_MINING` job (DCS/UoH) to replace synthetic dominance with real gold examples. |
| **6** | **`RC6_MODEL_OR_FEATURE_BOTTLENECK`** | High real training support (`>= quota_min`), balanced prior (`< 5.0`), real ratio `>= 0.25`, non-Class-III, yet model STILL failed! | **True Engineering/Modeling Bug!** Flag for human/architect inspection: check (a) missing Amarakosha ontology tag, (b) missing Upasarga valency override, (c) Paninian constraint bug, or (d) attention depth / capacity. |

---

## 3. Mandatory Traceability Dashboards (Emitted by `tools/error_tracer.py`)

Every evaluation run produces `traceability_report.json` conforming to `schemas/traceability_report.schema.json` containing:
1. **`overall_metrics`**: Exact Match (EM), Unary Reading F1, Unlabeled Attachment Score (UAS), Labeled Karaka/Bhinnartha F1 (LAS), Samasa Exact Tree F1, Paninian Invariant Violation Rate (must be `0.00%`), Class-III Top-2 Recall & ECE.
2. **`root_cause_breakdown`**: Exact count and percentage of all errors attributed to `RC1..RC6` (so you immediately see, e.g., *"62% of remaining errors are `RC1/RC2` data gaps, 18% are `RC3` skew, 12% are `RC5` Class III, only 8% are `RC6` model bottlenecks"*).
3. **`accuracy_vs_support_curve`**: Binned validation accuracy grouped by training support bucket (`0`, `1-4`, `5-19`, `20-99`, `100+` train samples) — directly proving whether performance scales with data coverage!
4. **`per_ambiguity_ledger`**: For every `AMB-01..AMB-56`: `(eval_count, accuracy, f1, train_support, train_real_ratio, dominant_rc, top_confusion_pair)`.
5. **`worst_dhatu_and_pratipadika_slices`**: Top-50 worst-performing `(entity_id, dim_slice)` cells joined side-by-side with their exact `train_count`, `real_count`, and `skew_ratio`.
6. **`remediation_backfill.json`**: Machine-executable job list directly consumable by remote data-generation agents to close `RC1-RC4` gaps before the next training iteration!

---

## 4. Closed-Loop Iteration Stopping Rule

Remote agents repeat the `Stage 5 (Backfill) -> Stage 6 (Train) -> Stage 7 (Trace)` loop until:
- `RC1_ZERO_SUPPORT` share of eval errors `< 0.5%`,
- `RC2_LOW_SUPPORT_TAIL` share of eval errors `< 2.0%`,
- Every Class II `AMB-*` code meets its minimum accuracy threshold in `specs/06_model_and_eval_contract.md`, AND
- Two consecutive iterations yield `< +0.2%` macro-F1 improvement (signaling convergence where remaining errors are genuine `RC5` or `RC6`).
