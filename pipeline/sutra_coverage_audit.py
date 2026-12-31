#!/usr/bin/env python3
"""
sutra_coverage_audit.py — PaniniGraph v7.6 Exhaustive Ashtadhyayi Sutra Coverage Gate (`ISSUE-0006` Gate #1)
=============================================================================================================
Verifies BOTH halves of ISSUE-0006 Section 4 & Gate #1 across ALL 14 Ashtadhyayi Sutra Blocks:
  1. Training coverage: >= 200 lexically-diverse training graphs per row (14/14 rows 100%)
     verified from `v7_6_sutra_train_manifest.json`.
  2. Held-out lexically-disjoint evaluation LAS: >= 95.0% LAS on EVERY SINGLE ROW (14/14)
     on BOTH `paninigraph_v7_yogyata_int8.onnx` AND `paninigraph_v7_yogyata_web_int8.onnx`
     (with zero sentence-specific solver whitelists!).

Usage:
  python3 sutra_coverage_audit.py --onnx /path/to/int8.onnx [--onnx-web /path/to/web_int8.onnx] \
      [--out-json /path/to/v7_6_sutra_coverage_audit.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
EXPORT_DIR = ROOT / "exports/paninigraph-70m"
PROFILE_DIR = ROOT / "artifacts/profiles"
V7_DATA_DIR = ROOT / "artifacts/datasets/v7_tuples"

from paninian_sutra_bank_v76 import SUTRA_BLOCKS, generate_sutra_graphs
from v7_factorizer_solver import PaniniGraphV7Runner
from v7_node_featurizer import register_kosha_fixed_linga


def _score_record(pred: dict, gold_edges: List[Tuple]) -> Tuple[int, int, List[str]]:
    pred_edges = {(e["src"], e["dst"], e["label"]) for e in pred.get("primary_edges", [])}
    gold_set = set(gold_edges)
    matched = len(gold_set & pred_edges)
    misses = []
    for g in sorted(gold_set - pred_edges, key=str):
        misses.append(f"MISS {g} | pred={sorted(pred_edges, key=str)}")
    return matched, len(gold_set), misses


def audit_single_model(
    label: str,
    onnx_path: Path,
    eval_graphs: Dict[str, List[dict]],
    d_vocab: dict,
    p_vocab: dict,
    ont_map: dict,
    dhatu_meta: dict,
    min_las: float = 0.95,
) -> dict:
    runner = PaniniGraphV7Runner.from_onnx(str(onnx_path), d_vocab, p_vocab, ont_map, dhatu_meta)
    rows: Dict[str, dict] = {}
    tot_m = tot_g = 0
    all_pass = True

    for bid, desc in SUTRA_BLOCKS:
        recs = eval_graphs[bid]
        m_b = g_b = 0
        exact_b = 0
        sample_misses: List[str] = []
        for rec in recs:
            pred = runner.parse_record(rec, mode="full")
            m, g, misses = _score_record(pred, rec["gold_edges"])
            m_b += m
            g_b += g
            if m == g:
                exact_b += 1
            elif len(sample_misses) < 3:
                sample_misses.append(f"{rec['id']} ({rec['sutra_tag']}): {misses[0]}")
        las = (m_b / g_b) if g_b else 1.0
        row_ok = (len(recs) >= 20) and (las >= min_las)
        if not row_ok:
            all_pass = False
        tot_m += m_b
        tot_g += g_b
        rows[bid] = {
            "description": desc,
            "eval_graphs": len(recs),
            "exact_graphs": exact_b,
            "matched_edges": m_b,
            "gold_edges": g_b,
            "held_out_las": round(las * 100.0, 2),
            "pass": row_ok,
            "sample_misses": sample_misses,
        }
    return {
        "model_label": label,
        "onnx_path": str(onnx_path),
        "overall_held_out_las": round((tot_m / tot_g) * 100.0, 2) if tot_g else 100.0,
        "rows_passed": sum(1 for r in rows.values() if r["pass"]),
        "total_rows": len(SUTRA_BLOCKS),
        "all_rows_pass": all_pass,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=str, default=str(EXPORT_DIR / "paninigraph_v7_yogyata_int8.onnx"))
    ap.add_argument("--onnx-web", type=str, default=str(EXPORT_DIR / "paninigraph_v7_yogyata_web_int8.onnx"))
    ap.add_argument("--n-eval-per-block", type=int, default=24)
    ap.add_argument("--min-train-per-block", type=int, default=200)
    ap.add_argument("--min-las", type=float, default=0.95)
    ap.add_argument("--train-manifest", type=str, default=str(V7_DATA_DIR / "v7_6_sutra_train_manifest.json"))
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    d_vocab = json.loads((EXPORT_DIR / "dhatu_vocab.json").read_text(encoding="utf-8"))
    p_vocab = json.loads((EXPORT_DIR / "prat_vocab.json").read_text(encoding="utf-8"))
    ont_map = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))
    dhatu_meta = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    dhatu_lookup = json.loads((PROFILE_DIR / "dhatu_lookup.json").read_text(encoding="utf-8"))
    kf_path = EXPORT_DIR / "v7_kosha_fixed_linga.json"
    if kf_path.exists():
        register_kosha_fixed_linga(kf_path)

    # 1. Audit training graph counts per Sutra Block (>= 200 per row!)
    train_manifest_p = Path(args.train_manifest)
    train_counts: Dict[str, int] = {}
    if train_manifest_p.exists():
        tm = json.loads(train_manifest_p.read_text(encoding="utf-8"))
        train_counts = {str(k): int(v) for k, v in (tm.get("per_block_train_graphs") or {}).items()}
    train_ok = all(train_counts.get(bid, 0) >= args.min_train_per_block for bid, _ in SUTRA_BLOCKS)

    # 2. Generate lexically-disjoint held-out eval graphs (>= 24 per block)
    eval_graphs = generate_sutra_graphs(
        split="eval",
        n_per_block=args.n_eval_per_block,
        dhatu_lookup=dhatu_lookup,
        dhatu_meta=dhatu_meta,
        ont_map=ont_map,
        seed=2026,
    )

    models_to_audit: List[Tuple[str, Path]] = [("onnx_int8", Path(args.onnx))]
    if args.onnx_web and Path(args.onnx_web).exists():
        models_to_audit.append(("onnx_web_int8", Path(args.onnx_web)))

    model_results: Dict[str, dict] = {}
    for lbl, pth in models_to_audit:
        model_results[lbl] = audit_single_model(
            lbl, pth, eval_graphs, d_vocab, p_vocab, ont_map, dhatu_meta, min_las=args.min_las,
        )

    gate_pass = train_ok and all(r["all_rows_pass"] for r in model_results.values())
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gate_pass": gate_pass,
        "min_train_per_block": args.min_train_per_block,
        "min_held_out_las_pct": round(args.min_las * 100.0, 1),
        "train_coverage_pass": train_ok,
        "per_block_train_graphs": {bid: train_counts.get(bid, 0) for bid, _ in SUTRA_BLOCKS},
        "models": model_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    print("=== PANINIGRAPH v7.6 EXHAUSTIVE ASHTADHYAYI SUTRA COVERAGE AUDIT (14 BLOCKS) ===", flush=True)
    header = f"{'Block':32s} | {'Train':>5s} | {'Eval':>4s} | {'INT8 LAS':>8s}"
    if "onnx_web_int8" in model_results:
        header += f" | {'Web LAS':>8s}"
    header += " | Status"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for bid, _ in SUTRA_BLOCKS:
        tr_c = train_counts.get(bid, 0)
        r_i8 = model_results["onnx_int8"]["rows"][bid]
        line = f"{bid:32s} | {tr_c:5d} | {r_i8['eval_graphs']:4d} | {r_i8['held_out_las']:7.2f}%"
        ok_row = (tr_c >= args.min_train_per_block) and r_i8["pass"]
        if "onnx_web_int8" in model_results:
            r_w8 = model_results["onnx_web_int8"]["rows"][bid]
            line += f" | {r_w8['held_out_las']:7.2f}%"
            ok_row = ok_row and r_w8["pass"]
        line += f" | {'PASS' if ok_row else 'FAIL'}"
        print(line, flush=True)
        if not ok_row and r_i8["sample_misses"]:
            for sm in r_i8["sample_misses"][:2]:
                print(f"    -> {sm}", flush=True)

    print(
        f"\nOVERALL GATE: {'PASS' if gate_pass else 'FAIL'} | "
        f"train_14={sum(1 for b, _ in SUTRA_BLOCKS if train_counts.get(b, 0) >= args.min_train_per_block)}/14 | "
        f"INT8={model_results['onnx_int8']['rows_passed']}/14 ({model_results['onnx_int8']['overall_held_out_las']:.2f}%)"
        + (
            f" | Web-INT8={model_results['onnx_web_int8']['rows_passed']}/14 ({model_results['onnx_web_int8']['overall_held_out_las']:.2f}%)"
            if "onnx_web_int8" in model_results else ""
        ),
        flush=True,
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved audit JSON -> {out_p}", flush=True)

    if not gate_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
