#!/usr/bin/env python3
"""
error_tracer.py — Error-to-Distribution Traceability & Automated Remediation Planner.

Joins model prediction records against coverage_cube_train.json and classifies EVERY error
into one of 6 mutually exclusive root causes:
  RC1_ZERO_SUPPORT
  RC2_LOW_SUPPORT_TAIL
  RC3_DISTRIBUTION_SKEW
  RC4_SYNTHETIC_DOMAIN_GAP
  RC5_IRREDUCIBLE_CLASS_III
  RC6_MODEL_OR_FEATURE_BOTTLENECK

Emits traceability_report.json (conforms to schemas/traceability_report.schema.json)
and remediation_backfill.json for closed-loop active retraining.

Usage:
  python3 tools/error_tracer.py --demo
  python3 tools/error_tracer.py --predictions val_preds.jsonl --coverage-cube cube.json --out-report report.json --out-backfill backfill.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from validate_schemas import REPO_ROOT, load_yaml_simple


RC_KEYS = [
    "RC1_ZERO_SUPPORT",
    "RC2_LOW_SUPPORT_TAIL",
    "RC3_DISTRIBUTION_SKEW",
    "RC4_SYNTHETIC_DOMAIN_GAP",
    "RC5_IRREDUCIBLE_CLASS_III",
    "RC6_MODEL_OR_FEATURE_BOTTLENECK",
]


def lookup_slice_stats(cube: dict, slice_key: str) -> dict:
    for table in ("dhatu_1way", "dhatu_2way", "pratipadika_1way", "pratipadika_2way", "ambiguity_counts"):
        if slice_key in cube.get(table, {}):
            return cube[table][slice_key]
    return {"total": 0, "real": 0, "augmented": 0, "silver": 0, "adversarial": 0}


def bin_label(count: int, bins: list) -> str:
    for lo, hi in bins:
        if lo <= count <= hi:
            return f"{lo}+" if hi >= 999999 else (f"{lo}" if lo == hi else f"{lo}-{hi}")
    return "other"


def trace_predictions(preds: list, cube: dict, quotas: dict, run_id: str = "demo_run", eval_split: str = "val"):
    t_cfg = quotas.get("traceability_thresholds", {})
    skew_trigger = float(t_cfg.get("skew_ratio_trigger", 5.0))
    min_real_ratio = float(t_cfg.get("min_real_ratio_for_non_domain_gap", 0.25))
    soft_accept_prob = float(t_cfg.get("class_iii_soft_target_accept_prob", 0.25))
    support_bins = t_cfg.get("support_bins", [[0, 0], [1, 4], [5, 19], [20, 99], [100, 999999999]])

    tier_cfg = quotas.get("tiers", {})
    label_priors = cube.get("label_priors", {})

    rc_counts = {k: 0 for k in RC_KEYS}
    bin_stats = defaultdict(lambda: {"eval": 0, "correct": 0})
    amb_ledger = defaultdict(lambda: {"eval": 0, "correct": 0, "errors": 0, "rcs": defaultdict(int), "confusions": defaultdict(int)})
    slice_errors = defaultdict(lambda: {"eval": 0, "errors": 0, "rc": "", "train_total": 0, "train_real": 0})

    total = len(preds)
    total_errors = 0
    inv_violations = 0
    remediation_map = {}

    for p in preds:
        slice_key = p["slice_key"]
        amb_code = p["ambiguity_code"]
        tier = p.get("tier", "TIER_A_CORE")
        gold = p["gold_label"]
        pred = p["pred_label"]
        ctx_key = p.get("context_prior_key", "")
        is_correct = (gold == pred)
        if p.get("panini_invariant_violated"):
            inv_violations += 1

        stats = lookup_slice_stats(cube, slice_key)
        train_total = int(stats.get("total", 0))
        train_real = int(stats.get("real", 0))
        real_ratio = (train_real / train_total) if train_total > 0 else 0.0
        qmin = int(tier_cfg.get(tier, {}).get("min_1way_samples_per_valid_cell", 20))

        b_name = bin_label(train_total, support_bins)
        bin_stats[b_name]["eval"] += 1
        amb_ledger[amb_code]["eval"] += 1
        slice_errors[slice_key]["eval"] += 1
        slice_errors[slice_key]["train_total"] = train_total
        slice_errors[slice_key]["train_real"] = train_real

        if is_correct:
            bin_stats[b_name]["correct"] += 1
            amb_ledger[amb_code]["correct"] += 1
            continue

        total_errors += 1
        amb_ledger[amb_code]["errors"] += 1
        amb_ledger[amb_code]["confusions"][f"{gold} -> {pred}"] += 1
        slice_errors[slice_key]["errors"] += 1

        # Deterministic RC1..RC6 Attribution
        soft_targets = p.get("soft_targets") or {}
        if p.get("is_class_iii_soft") and float(soft_targets.get(pred, 0.0)) >= soft_accept_prob:
            rc = "RC5_IRREDUCIBLE_CLASS_III"
            action = "CALIBRATION_CONTEXT"
            prio = "PRIORITY_3"
            deficit = 0
            strategy = "Keep multi-hot calibration target; expand multi-sentence discourse window."
        elif train_total == 0:
            rc = "RC1_ZERO_SUPPORT"
            action = "REAL_CORPUS_MINING"
            prio = "PRIORITY_1"
            deficit = qmin
            strategy = f"Mine real DCS/UoH samples for zero-support slice '{slice_key}' ({amb_code}); supplement via Pillar-2 semantic-preserving rewrites."
        elif train_total < qmin:
            rc = "RC2_LOW_SUPPORT_TAIL"
            action = "AUGMENTATION_TARGETED"
            prio = "PRIORITY_2"
            deficit = qmin - train_total
            strategy = f"Backfill {deficit} samples for starved slice '{slice_key}' using Pillar-2 voice/case/order augmentation."
        else:
            priors = label_priors.get(ctx_key, {})
            pred_prior = priors.get(pred, 0)
            gold_prior = max(1, priors.get(gold, 0))
            skew = pred_prior / gold_prior
            if skew >= skew_trigger:
                rc = "RC3_DISTRIBUTION_SKEW"
                action = "CONTRASTIVE_REBALANCE"
                prio = "PRIORITY_2"
                deficit = max(10, int(pred_prior * 0.25))
                strategy = f"Skew {skew:.1f}x toward '{pred}' over '{gold}' in {ctx_key}; add contrastive minimal pairs & minority upsampling."
            elif real_ratio < min_real_ratio:
                rc = "RC4_SYNTHETIC_DOMAIN_GAP"
                action = "REAL_CORPUS_MINING"
                prio = "PRIORITY_2"
                deficit = max(10, int(train_total * 0.30) - train_real)
                strategy = f"Real-corpus ratio is only {real_ratio:.0%}; mine real Pillar-1/DCS examples for '{slice_key}'."
            else:
                rc = "RC6_MODEL_OR_FEATURE_BOTTLENECK"
                action = "ARCHITECT_ESCALATION"
                prio = "PRIORITY_1"
                deficit = 0
                strategy = f"High real support ({train_total}, {real_ratio:.0%} real) & balanced prior yet failing -> inspect ontology tags, Upasarga valency override, or attention depth."

        rc_counts[rc] += 1
        amb_ledger[amb_code]["rcs"][rc] += 1
        slice_errors[slice_key]["rc"] = rc

        rem_key = f"{rc}|{slice_key}|{gold}->{pred}"
        if rem_key not in remediation_map:
            remediation_map[rem_key] = {
                "job_id": f"REM-{len(remediation_map) + 1:04d}",
                "priority": prio,
                "root_cause": rc,
                "action_type": action,
                "target_slice": slice_key,
                "ambiguity_code": amb_code,
                "confusion": f"{gold} -> {pred}",
                "deficit_count": deficit,
                "strategy": strategy,
            }

    acc_curve = []
    for lo, hi in support_bins:
        b_name = bin_label(lo, support_bins)
        bs = bin_stats[b_name]
        acc = (100.0 * bs["correct"] / bs["eval"]) if bs["eval"] else 0.0
        acc_curve.append({
            "support_bin": b_name,
            "eval_count": bs["eval"],
            "correct_count": bs["correct"],
            "accuracy_pct": round(acc, 2),
        })

    per_amb_out = {}
    for ac, d in sorted(amb_ledger.items()):
        acc = (100.0 * d["correct"] / d["eval"]) if d["eval"] else 0.0
        dom_rc = max(d["rcs"].items(), key=lambda x: x[1])[0] if d["rcs"] else "NONE"
        top_conf = max(d["confusions"].items(), key=lambda x: x[1])[0] if d["confusions"] else "NONE"
        ac_stats = lookup_slice_stats(cube, ac)
        per_amb_out[ac] = {
            "eval_count": d["eval"],
            "accuracy_pct": round(acc, 2),
            "errors": d["errors"],
            "train_support": ac_stats["total"],
            "dominant_rc": dom_rc,
            "top_confusion": top_conf,
        }

    worst_slices = sorted(
        [
            {"slice_key": k, **v, "error_rate_pct": round(100.0 * v["errors"] / max(1, v["eval"]), 2)}
            for k, v in slice_errors.items() if v["errors"] > 0
        ],
        key=lambda x: (-x["errors"], -x["error_rate_pct"]),
    )[:50]

    report = {
        "run_id": run_id,
        "eval_split": eval_split,
        "overall_metrics": {
            "total_predictions": total,
            "total_errors": total_errors,
            "accuracy_pct": round(100.0 * (total - total_errors) / max(1, total), 2),
            "panini_invariant_violation_pct": round(100.0 * inv_violations / max(1, total), 4),
        },
        "root_cause_breakdown": {
            k: {
                "count": rc_counts[k],
                "share_of_errors_pct": round(100.0 * rc_counts[k] / max(1, total_errors), 2),
            }
            for k in RC_KEYS
        },
        "accuracy_vs_support_curve": acc_curve,
        "per_ambiguity_ledger": per_amb_out,
        "worst_slices": worst_slices,
        "remediation_jobs": list(remediation_map.values()),
    }
    return report


def run_demo():
    quotas = load_yaml_simple(REPO_ROOT / "registries" / "coverage_quotas.yaml")
    demo_cube = {
        "pratipadika_1way": {
            "PRAT:putralABa:1|P3_vibhakti=V4": {"total": 0, "real": 0},         # RC1
            "PRAT:nagara:1|P4_vacana=DU": {"total": 3, "real": 2},              # RC2
            "PRAT:SilA:1|P3_vibhakti=V3": {"total": 60, "real": 30},            # RC3 (skew)
            "PRAT:Apad:1|P3_vibhakti=V6": {"total": 50, "real": 2},             # RC4 (domain gap)
            "PRAT:rAma:1|P3_vibhakti=V3": {"total": 150, "real": 90},           # RC6 (model bottleneck)
        },
        "ambiguity_counts": {"AMB-17": {"total": 200, "real": 100}},
        "label_priors": {"P3_vibhakti=V3": {"KARTA": 900, "KARANA": 80}},
    }
    demo_preds = [
        {"slice_key": "PRAT:putralABa:1|P3_vibhakti=V4", "ambiguity_code": "AMB-19", "gold_label": "TADARTHYA_PRAYOJANA", "pred_label": "SAMPRADANA"},
        {"slice_key": "PRAT:nagara:1|P4_vacana=DU", "ambiguity_code": "AMB-01", "gold_label": "V1_DU", "pred_label": "V7_SG"},
        {"slice_key": "PRAT:SilA:1|P3_vibhakti=V3", "ambiguity_code": "AMB-17", "context_prior_key": "P3_vibhakti=V3", "gold_label": "KARANA", "pred_label": "KARTA"},
        {"slice_key": "PRAT:Apad:1|P3_vibhakti=V6", "ambiguity_code": "AMB-21", "gold_label": "KARMA", "pred_label": "SHESHA_SHASHTHI_OTHER"},
        {"slice_key": "PRAT:kfzRa:1|P3_vibhakti=V6", "ambiguity_code": "AMB-22", "gold_label": "KARTA", "pred_label": "KARMA", "is_class_iii_soft": True, "soft_targets": {"KARTA": 0.5, "KARMA": 0.5}},
        {"slice_key": "PRAT:rAma:1|P3_vibhakti=V3", "ambiguity_code": "AMB-17", "gold_label": "KARTA", "pred_label": "KARANA"},
        {"slice_key": "PRAT:rAma:1|P3_vibhakti=V3", "ambiguity_code": "AMB-17", "gold_label": "KARTA", "pred_label": "KARTA"},
    ]
    report = trace_predictions(demo_preds, demo_cube, quotas)
    # Verify all 6 RC buckets triggered cleanly
    for k in RC_KEYS:
        assert report["root_cause_breakdown"][k]["count"] == 1, f"Expected 1 hit for {k}, got {report['root_cause_breakdown'][k]}"
    print(f"[PASS] error_tracer.py demo: all 6 root causes (RC1..RC6) attributed cleanly | remediation_jobs={len(report['remediation_jobs'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--predictions", type=str)
    ap.add_argument("--coverage-cube", type=str)
    ap.add_argument("--quotas", type=str, default=str(REPO_ROOT / "registries" / "coverage_quotas.yaml"))
    ap.add_argument("--run-id", type=str, default="run_001")
    ap.add_argument("--eval-split", type=str, default="val")
    ap.add_argument("--out-report", type=str)
    ap.add_argument("--out-backfill", type=str)
    args = ap.parse_args()

    if args.demo:
        run_demo()
        return

    if not args.predictions or not args.coverage_cube:
        raise SystemExit("Provide --demo or both --predictions and --coverage-cube")

    quotas = load_yaml_simple(Path(args.quotas))
    cube = json.loads(Path(args.coverage_cube).read_text(encoding="utf-8"))
    preds = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
    report = trace_predictions(preds, cube, quotas, run_id=args.run_id, eval_split=args.eval_split)

    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_backfill:
        Path(args.out_backfill).write_text(json.dumps({"jobs": report["remediation_jobs"]}, indent=2), encoding="utf-8")

    print(
        f"[PASS] error_tracer.py: acc={report['overall_metrics']['accuracy_pct']}% | "
        f"errors={report['overall_metrics']['total_errors']} | jobs={len(report['remediation_jobs'])}"
    )


if __name__ == "__main__":
    main()
