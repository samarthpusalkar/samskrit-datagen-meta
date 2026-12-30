#!/usr/bin/env python3
"""
soup_v7_3_release.py — Reproducible v7.3 Model Soup Selection & Release Checkpoint Builder.

Evaluates weight blends between paninigraph_v7_2_release, paninigraph_v7_3_s3 (best & EMA),
and paninigraph_v7_3_s2 against:
  - Locked validation composite score (H1/H2/H3)
  - 13-family canonical RAW & FULL pass rates (requires 100% FULL and >= 97.5% RAW)
  - V72_GAP_A_BHAJA_GOVINDAM_ADJ (kAle -> sannihite & samprApte -> kAle)
  - ISSUE-0001 Valmiki 1.1.1 RAW H1 ranking (nAradam > tapaHsvADyAyaniratam)
    & positive H2 logits (vAlmIkiH -> tapasvI, nAradam -> tapaHsvADyAyaniratam, nAradam -> varam)
    & 2.3.41 NIRDHARANA on varam -> vAgvidAm
  - V7.2 polish: P(Yogyata(krItvA, pustakaM, KARMA)) > 0.88
"""
import copy
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from panini_engine import PaniniEngine
from paninigraph_model import EDGE_LABEL_TO_ID
from paninigraph_v7_model import PaniniGraphV7
from stage6_train_v7 import V7_DATA_DIR, atomic_torch_save, calibrate_temperatures, evaluate_val
from v7_factorizer_solver import PaniniGraphV7Runner, _select_best_morph_candidates
from v7_node_featurizer import pack_node_list_to_tensors
from verify_v7_13family import (
    EXPORT_DIR,
    PROFILE_DIR,
    _has,
    _make_kridanta_tok,
    _make_tinanta_tok,
    build_clean_v7_record,
    build_or_load_vocabs,
    get_13_family_suite,
)

ROOT = Path("/home/samarth/AIExp/samskrit-ml")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_sd(rel_path: str):
        p = ROOT / rel_path
        if not p.exists():
            return None
        return torch.load(p, map_location="cpu", weights_only=False)["model"]

    sd_72 = _load_sd("artifacts/runs/paninigraph_v7_2_release/checkpoint_best.pt")
    sd_s4 = _load_sd("artifacts/runs/paninigraph_v7_3_s4/checkpoint_best.pt")
    sd_s3 = _load_sd("artifacts/runs/paninigraph_v7_3_s3/checkpoint_best.pt")
    sd_s2 = _load_sd("artifacts/runs/paninigraph_v7_3_s2/checkpoint_best.pt")
    assert sd_72 is not None and sd_s4 is not None, "Missing v7_2_release or v7_3_s4 checkpoint!"

    h1_va = torch.load(V7_DATA_DIR / "h1_val.pt", weights_only=False)
    h2_va = torch.load(V7_DATA_DIR / "h2_val.pt", weights_only=False)
    h3_va = torch.load(V7_DATA_DIR / "h3_val.pt", weights_only=False)

    eng = PaniniEngine(load_kosha=True)
    dv, pv = build_or_load_vocabs()
    dm = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    om = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))

    def did(root: str) -> str:
        return (eng.dhatu_lookup.get(root) or ["DHATU:01.0001"])[0]

    spec_val = [
        {"surf": "tapaHsvADyAyaniratam", "stem": "tapaHsvADyAyanirata", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "tapasvI", "stem": "tapasvin", "vib": 1, "linga": "M"},
        {"surf": "vAgvidAm", "stem": "vAgvid", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varam", "stem": "vara", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "nAradam", "stem": "nArada", "vib": 2, "linga": "M"},
        _make_tinanta_tok("paripapracCa", "DHATU:06.0149", "DVIKARMAKA", "KARTA", upas=["pari"]),
        {"surf": "vAlmIkiH", "stem": "vAlmIki", "vib": 1, "linga": "M"},
        {"surf": "munipuNgavam", "stem": "munipuNgava", "vib": 2, "linga": "M"},
    ]
    rec_val = build_clean_v7_record(eng, "VAL", spec_val, use_fixed_amarakosha=True)
    _, rn_val = _select_best_morph_candidates(rec_val, dv, pv, om, dm)
    nt_val = pack_node_list_to_tensors(rn_val)

    spec_kri = [
        {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 2, "linga": "N"},
        _make_kridanta_tok("krItvA", "krItvA", did("krI"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
    ]
    rec_kri = build_clean_v7_record(eng, "KRI", spec_kri, use_fixed_amarakosha=True)
    _, rn_kri = _select_best_morph_candidates(rec_kri, dv, pv, om, dm)
    nt_kri = pack_node_list_to_tensors(rn_kri)

    spec_bg = [
        _make_kridanta_tok("samprApte", "samprApta", did("Ap"), "KTA", "KARTA", 7, "M", upas=["sam", "pra"]),
        {"surf": "sannihite", "stem": "sannihita", "vib": 7, "linga": "M", "linga_base": "TRI"},
        {"surf": "kAle", "stem": "kAla", "vib": 7, "linga": "M"},
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ]
    rec_bg = build_clean_v7_record(eng, "BG", spec_bg, use_fixed_amarakosha=True)

    suite13_raw = get_13_family_suite(eng)
    suite13 = [
        (cid, build_clean_v7_record(eng, cid, spec, use_fixed_amarakosha=True), checks)
        for _, cid, spec, checks, _ in suite13_raw
    ]
    dk = np.zeros((1, 1), dtype=np.int64)
    da = np.zeros((1, 1, 1), dtype=np.int64)
    dr = np.zeros((1, 1, 1), dtype=np.int64)
    dsm = np.zeros((1, 1, 1), dtype=bool)
    dcm = np.zeros((1, 1), dtype=bool)
    sig = lambda x: 1.0 / (1.0 + math.exp(-float(x)))

    def blend_modular(cfg):
        """Uniform or per-head weighted model soup."""
        out = {}
        for k in sd_72:
            if not sd_72[k].is_floating_point():
                out[k] = sd_72[k].clone()
                continue
            if k.startswith("h1_"):
                pairs = cfg["h1"]
            elif k.startswith("h2_"):
                pairs = cfg["h2"]
            elif k.startswith("h3_"):
                pairs = cfg["h3"]
            else:
                pairs = cfg["enc"]
            acc = None
            for w, sd in pairs:
                t = w * sd[k].float()
                acc = t if acc is None else (acc + t)
            out[k] = acc
        return out

    def _u(pairs):
        return {"enc": pairs, "h1": pairs, "h2": pairs, "h3": pairs}

    cands = [
        ("s4_70_h1_60_20_20", {
            "enc": [(0.35, sd_72), (0.50, sd_s4), (0.15, sd_s2)],
            "h1":  [(0.60, sd_72), (0.20, sd_s4), (0.20, sd_s2)],
            "h2":  [(0.30, sd_72), (0.55, sd_s4), (0.15, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_65_h1_55_20_25", {
            "enc": [(0.35, sd_72), (0.45, sd_s4), (0.20, sd_s2)],
            "h1":  [(0.55, sd_72), (0.20, sd_s4), (0.25, sd_s2)],
            "h2":  [(0.30, sd_72), (0.50, sd_s4), (0.20, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_65_h1_50_20_30", {
            "enc": [(0.35, sd_72), (0.45, sd_s4), (0.20, sd_s2)],
            "h1":  [(0.50, sd_72), (0.20, sd_s4), (0.30, sd_s2)],
            "h2":  [(0.30, sd_72), (0.55, sd_s4), (0.15, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_60_h1_50_15_35", {
            "enc": [(0.35, sd_72), (0.40, sd_s4), (0.25, sd_s2)],
            "h1":  [(0.50, sd_72), (0.15, sd_s4), (0.35, sd_s2)],
            "h2":  [(0.30, sd_72), (0.55, sd_s4), (0.15, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_60_h1_55_15_30", {
            "enc": [(0.35, sd_72), (0.40, sd_s4), (0.25, sd_s2)],
            "h1":  [(0.55, sd_72), (0.15, sd_s4), (0.30, sd_s2)],
            "h2":  [(0.30, sd_72), (0.55, sd_s4), (0.15, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_55_h1_60_10_30", {
            "enc": [(0.38, sd_72), (0.37, sd_s4), (0.25, sd_s2)],
            "h1":  [(0.60, sd_72), (0.10, sd_s4), (0.30, sd_s2)],
            "h2":  [(0.30, sd_72), (0.55, sd_s4), (0.15, sd_s2)],
            "h3":  [(0.92, sd_72), (0.08, sd_s4)],
        }),
        ("s4_65_h1_45_15_40", {
            "enc": [(0.35, sd_72), (0.45, sd_s4), (0.20, sd_s2)],
            "h1":  [(0.45, sd_72), (0.15, sd_s4), (0.40, sd_s2)],
            "h2":  [(0.30, sd_72), (0.60, sd_s4), (0.10, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_70_h1_50_00_50", {
            "enc": [(0.35, sd_72), (0.50, sd_s4), (0.15, sd_s2)],
            "h1":  [(0.50, sd_72), (0.50, sd_s2)],
            "h2":  [(0.30, sd_72), (0.60, sd_s4), (0.10, sd_s2)],
            "h3":  [(0.90, sd_72), (0.10, sd_s4)],
        }),
        ("s4_70_h1_55_00_45", {
            "enc": [(0.35, sd_72), (0.50, sd_s4), (0.15, sd_s2)],
            "h1":  [(0.55, sd_72), (0.45, sd_s2)],
            "h2":  [(0.28, sd_72), (0.62, sd_s4), (0.10, sd_s2)],
            "h3":  [(0.92, sd_72), (0.08, sd_s4)],
        }),
        ("s4_70_h1_60_00_40", {
            "enc": [(0.35, sd_72), (0.45, sd_s4), (0.20, sd_s2)],
            "h1":  [(0.60, sd_72), (0.40, sd_s2)],
            "h2":  [(0.28, sd_72), (0.62, sd_s4), (0.10, sd_s2)],
            "h3":  [(0.92, sd_72), (0.08, sd_s4)],
        }),
        ("s4_65_h1_65_00_35", {
            "enc": [(0.35, sd_72), (0.50, sd_s4), (0.15, sd_s2)],
            "h1":  [(0.65, sd_72), (0.35, sd_s2)],
            "h2":  [(0.28, sd_72), (0.62, sd_s4), (0.10, sd_s2)],
            "h3":  [(0.92, sd_72), (0.08, sd_s4)],
        }),
        ("s4_u_35_35_30", {
            "enc": [(0.35, sd_72), (0.35, sd_s4), (0.30, sd_s2)],
            "h1":  [(0.50, sd_72), (0.20, sd_s4), (0.30, sd_s2)],
            "h2":  [(0.30, sd_72), (0.50, sd_s4), (0.20, sd_s2)],
            "h3":  [(0.92, sd_72), (0.08, sd_s4)],
        }),
    ]

    best_pick = None
    for cname, cfg in cands:
        sd = blend_modular(cfg)
        m = PaniniGraphV7().to(device)
        m.load_state_dict(sd)
        calibrate_temperatures(m, h1_va, h2_va, device)
        vm = evaluate_val(m, h1_va, h2_va, h3_va, device)
        m_cpu = copy.deepcopy(m).to("cpu").eval()
        runner = PaniniGraphV7Runner(dv, pv, om, dm, model=m_cpu, device="cpu")
        p_full = runner.parse_record(rec_val, mode="full")
        p_bg = runner.parse_record(rec_bg, mode="full")
        bg_ok = _has(p_bg, "kAle", "sannihite", "VISHESHANA_ATTRIBUTIVE") and _has(p_bg, "samprApte", "kAle", "KARTA")
        emap = {
            (e["src_surface_slp1"], e["dst_surface_slp1"]): (e["label"], e["v7_score"], e["rel_prob"])
            for e in p_full["edges"]
        }
        y_val, _, _, _, _ = runner._run_neural(
            nt_val, [5, 5, 5, 5], [4, 0, 3, 7], [EDGE_LABEL_TO_ID["KARMA"]] * 4,
            [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
        )
        y_kri, _, _, _, _ = runner._run_neural(
            nt_kri, [2], [1], [EDGE_LABEL_TO_ID["KARMA"]],
            [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
        )
        p_nar, p_tap = sig(y_val[0]), sig(y_val[1])
        p_kri = sig(y_kri[0])
        vt = emap.get(("vAlmIkiH", "tapasvI"))
        nt_e = emap.get(("nAradam", "tapaHsvADyAyaniratam"))
        nv_e = emap.get(("nAradam", "varam"))
        vv_e = emap.get(("varam", "vAgvidAm"))
        r_ok = f_ok = 0
        raw_missed = []
        for cid, rec_c, checks in suite13:
            pr = runner.parse_record(rec_c, mode="raw")
            pf = runner.parse_record(rec_c, mode="full")
            if all(cfn(pr) for _, cfn in checks):
                r_ok += 1
            else:
                raw_missed.append(cid)
            if all(cfn(pf) for _, cfn in checks):
                f_ok += 1
        raw_pct = 100.0 * r_ok / len(suite13)
        full_pct = 100.0 * f_ok / len(suite13)
        vv_ok = bool(vv_e and vv_e[0] == "NIRDHARANA")
        ok_all = (
            bg_ok
            and vv_ok
            and full_pct == 100.0
            and raw_pct >= 97.5
            and p_nar > p_tap + 0.08
            and p_kri > 0.88
            and vt is not None and vt[1] > 0.5
            and nt_e is not None and nt_e[1] > 0.5
            and nv_e is not None and nv_e[1] > 0.0
        )
        c_sc = vm["composite_score"]
        h3_sc = vm["h3_top1_acc"]
        vt_s = f"{vt[1]:.2f}" if vt else "None"
        nt_s = f"{nt_e[1]:.2f}" if nt_e else "None"
        nv_s = f"{nv_e[1]:.2f}" if nv_e else "None"
        print(
            f"{cname:14s} ok={str(ok_all):5s} | COMP={c_sc:.3f} (H3={h3_sc:.2f}) | "
            f"13F_RAW={raw_pct:5.1f}% FULL={full_pct:5.1f}% miss={raw_missed} | bg={bg_ok} nirdh={vv_ok} | "
            f"nar={p_nar:.3f}>tap={p_tap:.3f} | krI={p_kri:.3f} | "
            f"vAl->tap={vt_s} nAr->tap={nt_s} nAr->var={nv_s}",
            flush=True,
        )
        if ok_all and (best_pick is None or (raw_pct, c_sc) > (best_pick[0], best_pick[1])):
            best_pick = (raw_pct, c_sc, cname, m.state_dict(), vm)

    assert best_pick is not None, "No candidate passed all gates!"
    raw_p, comp, pick_id, best_sd, best_vm = best_pick
    out_dir = ROOT / "artifacts/runs/paninigraph_v7_3_release"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "arch_version": "v7.3",
            "soup_members": [pick_id],
            "best_score": comp,
            "model": best_sd,
            "val_metrics": best_vm,
        },
        out_dir / "checkpoint_best.pt",
    )
    shutil.copy2(out_dir / "checkpoint_best.pt", ROOT / "backups/paninigraph_v7_3_release_checkpoint_best.pt")
    (out_dir / "best_val_metrics.json").write_text(
        json.dumps({"soup_members": [pick_id], **best_vm}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[PASS] Saved winning v7.3 release soup {pick_id} RAW={raw_p:.1f}% COMP={comp:.3f} -> {out_dir}/checkpoint_best.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
