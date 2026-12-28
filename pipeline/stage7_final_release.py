#!/usr/bin/env python3
"""Stage 7 Final Locked Evaluation + Official Error Tracer + MLflow Release Logging for paninigraph_70m_final."""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
RUN_DIR = ROOT / "artifacts/runs/paninigraph_70m_final"
SPLITS_DIR = ROOT / "artifacts/datasets/splits"
COV_CUBE = ROOT / "artifacts/coverage/coverage_cube_train.json"
QUOTAS = SPEC_ROOT / "registries/coverage_quotas.yaml"


def run_cmd(cmd):
    print(f">>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, text=True, check=True)
    return res


def main():
    ckpt = RUN_DIR / "checkpoint_best.pt"
    assert ckpt.exists(), f"Missing final checkpoint: {ckpt}"

    # 1. Unlock & evaluate ALL 4 splits (reuse if already produced for this exact checkpoint)
    if not (RUN_DIR / "eval_scorecard.json").exists():
        run_cmd([
            sys.executable, "stage6_train_paninigraph.py",
            "--run-id", "paninigraph_70m_final",
            "--eval-only",
            "--checkpoint", str(ckpt),
            "--splits", "val", "test", "ood_shloka", "ood_shastra",
        ])

    # 2. Official error_tracer.py on val AND locked test!
    for sp, out_rep, out_bf in [
        ("val", RUN_DIR / "traceability_report_val.json", RUN_DIR / "remediation_backfill_val.json"),
        ("test", RUN_DIR / "traceability_report.json", RUN_DIR / "remediation_backfill.json"),
    ]:
        if not out_rep.exists():
            run_cmd([
                sys.executable, str(SPEC_ROOT / "tools/error_tracer.py"),
                "--predictions", str(RUN_DIR / f"predictions_{sp}.jsonl"),
                "--coverage-cube", str(COV_CUBE),
                "--quotas", str(QUOTAS),
                "--run-id", "paninigraph_70m_final",
                "--eval-split", sp,
                "--out-report", str(out_rep),
                "--out-backfill", str(out_bf),
            ])

    # 3. Export FP16 PyTorch + FP32/INT8/INT4 ONNX bundles & ORT latency benchmark!
    run_cmd([
        sys.executable, "stage7_export_onnx.py",
        "--checkpoint", str(ckpt),
        "--out-dir", str(ROOT / "exports/paninigraph-70m"),
    ])

    # 4. Print comprehensive final verification summary for report!
    scorecard = json.loads((RUN_DIR / "eval_scorecard.json").read_text(encoding="utf-8"))
    print("\n================ FINAL LOCKED RELEASE SCORECARD ================")
    for sp in ("val", "test", "ood_shloka", "ood_shastra"):
        m = scorecard[sp]
        print(
            f"  {sp:12s} (n={m['sentences']:5d}): INV_VIOL={m['panini_invariant_violation_pct']:.2f}% | "
            f"Unary={m['unary_acc_pct']:.2f}% (amb={m['unary_ambiguous_acc_pct']:.2f}%) | "
            f"UAS={m['dag_uas_f1_pct']:.2f}% LAS={m['dag_las_f1_pct']:.2f}% | "
            f"Samasa={m['samasa_full_f1_pct']:.2f}% (macro={m['samasa_macro_acc_pct']:.2f}%, n={m['samasa_total']}) | "
            f"C2_mean={m['mean_class_ii_amb_acc_pct']:.2f}% worst={m['worst_class_ii_amb_acc_pct']:.2f}% | "
            f"C3_Top2={m['class_iii_top2_recall_pct']:.2f}% ECE={m['class_iii_ece']:.4f} (all_ECE={m['overall_ece']:.4f})"
        )

    for label, rp in [("VAL", RUN_DIR / "traceability_report_val.json"), ("TEST (LOCKED)", RUN_DIR / "traceability_report.json")]:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        print(f"\n================ TRACEABILITY SUMMARY ({label}) ================")
        print("Summary:", json.dumps(rep.get("summary", {}), indent=2))
        print("Root Cause Breakdown:", json.dumps(rep["root_cause_breakdown"], indent=2))
        print("Accuracy vs Support Curve:", json.dumps(rep["accuracy_vs_support_curve"], indent=2))
        rc6_slices = [ws for ws in rep["worst_slices"] if ws.get("rc") == "RC6_MODEL_OR_FEATURE_BOTTLENECK"]
        print("Top 12 Remaining RC6 Bottlenecks:")
        for ws in rc6_slices[:12]:
            print(" ", ws)

    # Dataset split exact pillar counts
    print("\n================ DATASET SPLIT & PILLAR COUNTS ================")
    for sp in ("train", "val", "test", "ood_shloka", "ood_shastra"):
        c = Counter()
        tot = 0
        with (SPLITS_DIR / f"{sp}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    tot += 1
                    c[r["meta"].get("provenance_pillar", "?")] += 1
        print(f"  {sp:12s}: total={tot:6d} | pillars={dict(c)}")

    # Coverage cube & Stage 1 profile counts
    s1 = json.loads((ROOT / "artifacts/profiles/stage1.done.json").read_text(encoding="utf-8"))
    cube = json.loads(COV_CUBE.read_text(encoding="utf-8"))
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    amb_met = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) >= int(a["min_train"]))
    amb_nz = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) > 0)
    print("\n================ PROFILES & COVERAGE SUMMARY ================")
    print("Stage 1:", json.dumps(s1, indent=2))
    print(f"Observed Dhatus: {cube['observed_dhatu_count']} | Observed Pratipadikas: {cube['observed_pratipadika_count']} | AMB nonzero: {amb_nz}/56 | AMB >= quota: {amb_met}/56")

    # Export manifest
    exp_m = json.loads((ROOT / "exports/paninigraph-70m/export_manifest.json").read_text(encoding="utf-8"))
    print("\n================ EXPORT MANIFEST ================")
    print(json.dumps(exp_m["artifacts"], indent=2))
    print("Temperatures:", exp_m["temperatures"])

    # 5. Log final release run to MLflow!
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
        mlflow.set_experiment("PaniniGraph-70M")
        with mlflow.start_run(run_name="paninigraph_70m_final_release"):
            mlflow.log_params({
                "arch": "PaniniGraph70M-v3-Soup",
                "trainable_params": exp_m["trainable_params"],
                "export_dir": str(ROOT / "exports/paninigraph-70m"),
            })
            for sp in ("val", "test", "ood_shloka", "ood_shastra"):
                m = scorecard[sp]
                mlflow.log_metrics({
                    f"{sp}/unary_acc": m["unary_acc_pct"],
                    f"{sp}/dag_uas_f1": m["dag_uas_f1_pct"],
                    f"{sp}/dag_las_f1": m["dag_las_f1_pct"],
                    f"{sp}/samasa_full_f1": m["samasa_full_f1_pct"],
                    f"{sp}/samasa_macro_acc": m["samasa_macro_acc_pct"],
                    f"{sp}/worst_c2_amb_acc": m["worst_class_ii_amb_acc_pct"],
                    f"{sp}/c3_top2_recall": m["class_iii_top2_recall_pct"],
                    f"{sp}/c3_ece": m["class_iii_ece"],
                    f"{sp}/inv_violation_pct": m["panini_invariant_violation_pct"],
                })
            mlflow.log_artifact(str(RUN_DIR / "eval_scorecard.json"))
            mlflow.log_artifact(str(RUN_DIR / "traceability_report.json"))
            mlflow.log_artifact(str(ROOT / "exports/paninigraph-70m/export_manifest.json"))
        print("[PASS] Logged final release scorecard & artifacts to MLflow (PaniniGraph-70M).")
    except Exception as e:
        print(f"WARN: MLflow final logging failed ({e})")


if __name__ == "__main__":
    main()
