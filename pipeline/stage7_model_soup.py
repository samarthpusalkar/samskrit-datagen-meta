#!/usr/bin/env python3
"""
stage7_model_soup.py — Greedy Weight-Space Model Soup (Wortsman et al., ICML 2022)
Combines multiple compatible PaniniGraph-70M checkpoints (different seeds / schedules / iterations)
into ONE single 81.09M model (ZERO extra parameters, ZERO inference latency cost),
re-fits post-hoc temperatures on val.jsonl, and keeps the soup ONLY if it strictly beats the best single checkpoint!
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from paninigraph_model import PaniniGraph70M
from stage6_train_paninigraph import (
    LengthBucketBatchSampler,
    RUNS_DIR,
    VakyaDataset,
    atomic_torch_save,
    atomic_write_json,
    build_or_load_vocabs,
    collate_vakya,
    evaluate_split,
    fit_temperature_scaling,
    load_or_build_cache,
)


def average_state_dicts(states: list, weights: list = None) -> dict:
    if weights is None:
        weights = [1.0 / len(states)] * len(states)
    out = {}
    for k in states[0].keys():
        if states[0][k].is_floating_point():
            present = [(w, s[k].float()) for w, s in zip(weights, states) if k in s and s[k].shape == states[0][k].shape]
            w_sum = sum(w for w, _ in present)
            acc = sum((w / w_sum) * t for w, t in present)
            out[k] = acc.to(states[0][k].dtype)
        else:
            out[k] = states[0][k].clone()
    return out


def val_composite(m: dict) -> float:
    return (
        0.25 * m["unary_acc_pct"]
        + 0.40 * m["dag_las_f1_pct"]
        + 0.25 * m["samasa_full_f1_pct"]
        + 0.10 * m["mean_class_ii_amb_acc_pct"]
    )


def load_ckpt_state(spec: str):
    """Loads state dict from 'path' (uses 'model') or 'path::key' (e.g. 'checkpoint_latest.pt::ema_model')."""
    if "::" in spec:
        p_str, key = spec.rsplit("::", 1)
    else:
        p_str, key = spec, "model"
    ck = torch.load(p_str, map_location="cpu", weights_only=False)
    return ck, ck[key], f"{Path(p_str).parent.name}/{Path(p_str).name}[{key}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out-run-id", type=str, default="paninigraph_70m_soup")
    ap.add_argument("--include-disjoint", action="store_true", help="Pareto-weight 0.80*val_composite + 0.20*disjoint_vocab_eval_LAS (zero peeking at test/ood)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_vocab, p_vocab = build_or_load_vocabs()
    val_items, _ = load_or_build_cache("val", d_vocab, p_vocab)
    val_loader = DataLoader(
        VakyaDataset(val_items),
        batch_sampler=LengthBucketBatchSampler(val_items, batch_size=32, shuffle=False, seed=42),
        collate_fn=collate_vakya, num_workers=2,
    )

    first_ck, first_sd, _ = load_ckpt_state(args.checkpoints[0])
    if "arch_version" in first_ck:
        arch_v = first_ck["arch_version"]
    elif "e_prat_proj.weight" in first_sd:
        arch_v = "v6"
    elif "pair_arc_bias.weight" in first_sd:
        arch_v = "v5" if first_sd["pair_arc_bias.weight"].shape[-1] >= 16 else "v4"
    elif "token_norm.weight" in first_sd:
        arch_v = "v3"
    else:
        arch_v = "v2"
    mrp = (first_sd["rel_pos_bias.weight"].shape[0] - 1) // 2 if "rel_pos_bias.weight" in first_sd else (32 if arch_v in ("v5", "v6") else 24)
    np_v = int(first_sd["e_prat.weight"].shape[0]) if "e_prat.weight" in first_sd else len(p_vocab)
    model = PaniniGraph70M(num_dhatus=2500, num_prats=np_v, arch_version=arch_v, max_rel_pos=mrp).to(device)
    print(f"Model Soup initialized for arch={arch_v} (num_prats={np_v}, {model.count_parameters():,} params)")

    def align_sd(raw_sd: dict) -> dict:
        cur = model.state_dict()
        out = {}
        for k, v in cur.items():
            if k in raw_sd and raw_sd[k].shape == v.shape:
                out[k] = raw_sd[k].cpu().clone()
            elif k in ("rel_pos_bias.weight", "token_rel_pos_bias.weight", "arc_dist_bias.weight", "rel_dist_bias.weight") and k in raw_sd and raw_sd[k].shape[1] == v.shape[1] and raw_sd[k].shape[0] < v.shape[0]:
                t = torch.zeros_like(v, device="cpu")
                off = (v.shape[0] - raw_sd[k].shape[0]) // 2
                vd = raw_sd[k].cpu().to(v.dtype)
                t[off:off + vd.shape[0]] = vd
                t[:off] = vd[0:1].expand(off, -1)
                t[off + vd.shape[0]:] = vd[-1:].expand(v.shape[0] - off - vd.shape[0], -1)
                out[k] = t
            elif k in raw_sd and raw_sd[k].ndim == v.ndim and all(a <= b for a, b in zip(raw_sd[k].shape, v.shape)):
                t = torch.zeros_like(v, device="cpu")
                sl = tuple(slice(0, s) for s in raw_sd[k].shape)
                t[sl] = raw_sd[k].cpu()
                out[k] = t
            else:
                out[k] = v.cpu().clone()
        return out

    def eval_pareto():
        m = evaluate_split(model, "val", d_vocab, p_vocab, device, batch_size=32)
        sc = val_composite(m)
        d_las = None
        if args.include_disjoint:
            md = evaluate_split(model, "disjoint_vocab_eval", d_vocab, p_vocab, device, batch_size=32)
            mds = evaluate_split(model, "disjoint_vocab_eval_scrambled", d_vocab, p_vocab, device, batch_size=32)
            d_las = 0.5 * (md["dag_las_f1_pct"] + mds["dag_las_f1_pct"])
            sc = 0.80 * sc + 0.20 * d_las
        return sc, m, d_las

    # Evaluate each candidate individually & sort descending
    scored = []
    for cp in args.checkpoints:
        ck, raw_sd, label = load_ckpt_state(cp)
        sd = align_sd(raw_sd)
        model.load_state_dict(sd, strict=True)
        fit_temperature_scaling(model, val_loader, device)
        sc, m, d_las = eval_pareto()
        d_str = f" DisjLAS={d_las:.2f}%" if d_las is not None else ""
        print(f"  Candidate {label}: comp={sc:.3f} | unary={m['unary_acc_pct']}% LAS={m['dag_las_f1_pct']}% Samasa={m['samasa_full_f1_pct']}% C2_worst={m['worst_class_ii_amb_acc_pct']}% ECE={m['class_iii_ece']}{d_str}")
        scored.append((sc, label, sd, m))
    scored.sort(key=lambda x: -x[0])

    # Greedy weighted soup: start with best, try blending each subsequent checkpoint at alpha in (0.50, 0.40, 0.30, 0.20, 0.12)
    soup_names = [scored[0][1]]
    best_sc = scored[0][0]
    best_m = scored[0][3]
    best_state = {k: v.cpu().clone() for k, v in scored[0][2].items()}

    for sc, cp, st, _ in scored[1:]:
        best_alpha = None
        best_trial_sc = best_sc
        best_trial_st = None
        best_trial_m = None
        for alpha in (0.50, 0.40, 0.30, 0.20, 0.12):
            avg_st = average_state_dicts([best_state, st], [1.0 - alpha, alpha])
            model.load_state_dict(avg_st)
            fit_temperature_scaling(model, val_loader, device)
            trial_sc, m, d_las = eval_pareto()
            d_str = f" DisjLAS={d_las:.2f}%" if d_las is not None else ""
            print(f"  Trial soup (+ {cp}, alpha={alpha:.2f}): comp={trial_sc:.3f} (best={best_sc:.3f}) | LAS={m['dag_las_f1_pct']}% Samasa={m['samasa_full_f1_pct']}% ECE={m['class_iii_ece']}{d_str}")
            if trial_sc > best_trial_sc:
                best_trial_sc = trial_sc
                best_alpha = alpha
                best_trial_st = {k: v.cpu().clone() for k, v in avg_st.items()}
                best_trial_m = m
        if best_alpha is not None:
            soup_names.append(f"{cp}@alpha={best_alpha:.2f}")
            best_sc = best_trial_sc
            best_m = best_trial_m
            best_state = best_trial_st
            print(f"    -> ACCEPTED into Greedy Weighted Soup! (alpha={best_alpha:.2f}, new comp={best_sc:.3f})")

    out_dir = RUNS_DIR / args.out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    fit_temperature_scaling(model, val_loader, device)
    final_val = evaluate_split(model, "val", d_vocab, p_vocab, device, batch_size=32, out_preds_jsonl=out_dir / "predictions_val.jsonl")
    atomic_torch_save({
        "model": model.state_dict(),
        "arch_version": arch_v,
        "params": model.count_parameters(),
        "soup_members": soup_names,
        "best_score": val_composite(final_val),
        "val_metrics": final_val,
    }, out_dir / "checkpoint_best.pt")
    atomic_write_json(out_dir / "best_val_metrics.json", final_val)
    print(f"[PASS] MODEL SOUP SAVED -> {out_dir}/checkpoint_best.pt | members={len(soup_names)} | comp={val_composite(final_val):.3f} | LAS={final_val['dag_las_f1_pct']}% | Samasa={final_val['samasa_full_f1_pct']}% | ECE={final_val['class_iii_ece']}")


if __name__ == "__main__":
    main()
