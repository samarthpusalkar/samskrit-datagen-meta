#!/usr/bin/env python3
"""
stage7_soup_v7.py — Multi-Seed Greedy Weighted Model Soup + Val Temperature Calibration
for PaniniGraph v7.
"""
import argparse
import copy
import json
from pathlib import Path

import torch

from paninigraph_v7_model import PaniniGraphV7
from stage6_train_v7 import V7_DATA_DIR, atomic_torch_save, calibrate_temperatures, evaluate_val


def blend_state_dicts(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    out = {}
    for k in sd_a:
        if sd_a[k].is_floating_point():
            out[k] = (1.0 - alpha) * sd_a[k].float() + alpha * sd_b[k].float()
        else:
            out[k] = sd_a[k].clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h1_va = torch.load(V7_DATA_DIR / "h1_val.pt", weights_only=False)
    h2_va = torch.load(V7_DATA_DIR / "h2_val.pt", weights_only=False)
    h3_va = torch.load(V7_DATA_DIR / "h3_val.pt", weights_only=False)

    model = PaniniGraphV7().to(device)
    scored = []
    for cp in args.ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        sd = ck["model"]
        model.load_state_dict(sd)
        m = evaluate_val(model, h1_va, h2_va, h3_va, device)
        print(f"  Candidate {Path(cp).parent.name}: COMP={m['composite_score']:.3f} | H1={m['h1_yog_acc']:.2f}% | H2={m['h2_rel_acc']:.2f}% | H3={m['h3_top1_acc']:.2f}%", flush=True)
        scored.append((m["composite_score"], cp, sd, m))

    scored.sort(key=lambda x: -x[0])
    best_sc, _, best_sd, best_m = scored[0]
    chosen = [Path(scored[0][1]).parent.name]

    for sc_c, cp, sd_c, _ in scored[1:]:
        trial_best_sc = best_sc
        trial_best_sd = None
        trial_best_m = None
        trial_alpha = 0.0
        for alpha in (0.50, 0.40, 0.30, 0.20):
            cand_sd = blend_state_dicts(best_sd, sd_c, alpha)
            model.load_state_dict(cand_sd)
            m = evaluate_val(model, h1_va, h2_va, h3_va, device)
            if m["composite_score"] > trial_best_sc:
                trial_best_sc = m["composite_score"]
                trial_best_sd = cand_sd
                trial_best_m = m
                trial_alpha = alpha
        if trial_best_sd is not None:
            best_sc = trial_best_sc
            best_sd = trial_best_sd
            best_m = trial_best_m
            chosen.append(f"{Path(cp).parent.name}@{trial_alpha:.2f}")
            print(f"  >>> SOUP IMPROVED: COMP={best_sc:.3f} (added {chosen[-1]})!", flush=True)

    model.load_state_dict(best_sd)
    calibrate_temperatures(model, h1_va, h2_va, device)
    final_m = evaluate_val(model, h1_va, h2_va, h3_va, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save({
        "arch_version": "v7",
        "soup_members": chosen,
        "best_score": final_m["composite_score"],
        "model": model.state_dict(),
        "val_metrics": final_m,
    }, out_dir / "checkpoint_best.pt")
    (out_dir / "best_val_metrics.json").write_text(json.dumps({"soup_members": chosen, **final_m}, indent=2), encoding="utf-8")
    print(f"[PASS] Saved v7 soup checkpoint to {out_dir}/checkpoint_best.pt | COMP={final_m['composite_score']:.3f}", flush=True)


if __name__ == "__main__":
    main()
