#!/usr/bin/env python3
"""
soup_v7_6_release.py — Reproducible PaniniGraph v7.6 Modular Soup Selection & Release Checkpoint Builder.

Evaluates per-module (lex / enc / h1 / h2 / h3) weight blends across v7.5.1 and v7.6 multi-seed
checkpoints against ALL v7.6 release gates at the PyTorch level:
  - Locked val composite + Gate V7.5-OOV (< 1.5% max drop under 30% <UNK> masking)
  - 14-Block Exhaustive Ashtadhyayi Sutra Coverage Audit (14/14 blocks >= 95.0% held-out LAS)
  - 13-Family canon & scrambled RAW (>= 97.5% target >= 98.0%), FULL 100%, PermViol 0
  - 204-Perm FULL 204/204 & RAW >= 192/204, 52/52 Unseen FULL
  - ALL ISSUE-0001..0004 probes, ALL 6/6 ISSUE-0005 probes (including #5 mAm->ekam!),
    ALL 6/6 ISSUE-0006 probes + Valmiki Ramayana 1.1.3 1-vakya Mahavakya!

Usage:
  python3 soup_v7_6_release.py --grid grid.json [--save NAME] [--member NAME=PATH ...]
"""
import argparse
import contextlib
import copy
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from panini_engine import PaniniEngine
from paninian_sutra_bank_v76 import SUTRA_BLOCKS, generate_sutra_graphs
from paninigraph_model import EDGE_LABEL_TO_ID
from paninigraph_v7_model import PaniniGraphV7
from stage6_train_v7 import (
    V7_DATA_DIR,
    atomic_torch_save,
    calibrate_temperatures,
    evaluate_val,
    evaluate_val_oov_gate,
)
from sutra_coverage_audit import _score_record
from v7_factorizer_solver import PaniniGraphV7Runner, _select_best_morph_candidates
from v7_node_featurizer import ONTOLOGY_LIST, pack_node_list_to_tensors
from verify_v7_13family import (
    EXPORT_DIR,
    PROFILE_DIR,
    _has,
    _make_kridanta_tok,
    _make_tinanta_tok,
    build_clean_v7_record,
    build_or_load_vocabs,
    run_v7_audit,
)

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
RUN_NAME = "paninigraph_v7_6_release"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=str, required=True, help="JSON file (or inline JSON) of candidate module blends")
    ap.add_argument("--save", type=str, default="", help="Candidate name to save as the v7.6 release checkpoint")
    ap.add_argument("--member", action="append", default=[], help="Extra soup member NAME=PATH")
    ap.add_argument("--min-raw", type=float, default=97.5, help="Minimum canon & scrambled RAW pct for ok_all")
    ap.add_argument("--out-jsonl", type=str, default=str(ROOT / "artifacts/runs/soup_v7_6_grid.jsonl"))
    args = ap.parse_args()
    s_g = args.grid.lstrip()
    grid = json.loads(s_g) if s_g.startswith("{") else json.loads(Path(args.grid).read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_sd(rel_path: str, key: str = "model"):
        p = Path(rel_path) if rel_path.startswith("/") else ROOT / rel_path
        if not p.exists():
            return None
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return ck.get(key) or ck.get("model")

    members = {
        "v751": _load_sd("artifacts/runs/paninigraph_v7_5_1_release/checkpoint_best.pt"),
        "s1b": _load_sd("artifacts/runs/paninigraph_v7_6_s1/checkpoint_best.pt"),
        "s2b": _load_sd("artifacts/runs/paninigraph_v7_6_s2/checkpoint_best.pt"),
        "s3b": _load_sd("artifacts/runs/paninigraph_v7_6_s3/checkpoint_best.pt"),
        "s1e": _load_sd("artifacts/runs/paninigraph_v7_6_s1/checkpoint_latest.pt", "ema_model"),
        "s2e": _load_sd("artifacts/runs/paninigraph_v7_6_s2/checkpoint_latest.pt", "ema_model"),
        "s3e": _load_sd("artifacts/runs/paninigraph_v7_6_s3/checkpoint_latest.pt", "ema_model"),
    }
    for s_tag, run_id in [("s1", "paninigraph_v7_6_s1"), ("s2", "paninigraph_v7_6_s2"), ("s3", "paninigraph_v7_6_s3")]:
        for ep in range(1, 5):
            ep_p = ROOT / f"artifacts/runs/{run_id}/checkpoint_ep{ep}.pt"
            if ep_p.exists():
                members[f"{s_tag}_ep{ep}"] = _load_sd(str(ep_p), "model")
                members[f"{s_tag}_ep{ep}e"] = _load_sd(str(ep_p), "ema_model")
    for spec in args.member:
        nm, pth = spec.split("=", 1)
        members[nm] = _load_sd(pth)
    assert members["v751"] is not None, "Missing paninigraph_v7_5_1_release/checkpoint_best.pt!"
    sd_ref = members["v751"]

    h1_va = torch.load(V7_DATA_DIR / "h1_val.pt", weights_only=False)
    h2_va = torch.load(V7_DATA_DIR / "h2_val.pt", weights_only=False)
    h3_va = torch.load(V7_DATA_DIR / "h3_val.pt", weights_only=False)

    eng = PaniniEngine(load_kosha=True)
    dv, pv = build_or_load_vocabs()
    dm = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    dl = json.loads((PROFILE_DIR / "dhatu_lookup.json").read_text(encoding="utf-8"))
    om = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))

    # Pre-build held-out 14-block Ashtadhyayi evaluation graphs (seed=2026, matching sutra_coverage_audit.py)
    eval_blocks = generate_sutra_graphs(split="eval", n_per_block=24, dhatu_lookup=dl, dhatu_meta=dm, ont_map=om, seed=2026)

    def did(root: str) -> str:
        return (eng.dhatu_lookup.get(root) or ["DHATU:01.0001"])[0]

    def _make_v56_tok(surf: str, stem: str, lg: str = "M", vac: int = 1):
        ont_s = [ONTOLOGY_LIST[i] for i in om.get(stem, [0])]
        def _c(vb, cid):
            return {
                "candidate_id": cid, "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{stem}:1", "pratipadika_linga": lg, "pada_linga": lg,
                    "pada_vibhakti": vb, "pada_vacana": vac, "ontology_classes": ont_s,
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                },
            }
        return {"surface_slp1": surf, "candidates": [_c(5, "c_0"), _c(6, "c_1")]}

    def _make_dual_mn2_tok(surf: str, stem: str):
        ont_s = [ONTOLOGY_LIST[i] for i in om.get(stem, [14])]
        def _c(lg, vb, cid):
            return {
                "candidate_id": cid, "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{stem}:1", "pratipadika_linga": "TRI", "pada_linga": lg,
                    "pada_vibhakti": vb, "pada_vacana": 1, "ontology_classes": ont_s,
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                },
            }
        return {"surface_slp1": surf, "candidates": [_c("M", 2, "c_0"), _c("N", 2, "c_1"), _c("N", 1, "c_2")]}

    def _make_enclitic_v46_tok(surf: str, stem: str):
        def _c(vb, cid):
            return {
                "candidate_id": cid, "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{stem}:1", "pratipadika_linga": "TRI", "pada_linga": "M",
                    "pada_vibhakti": vb, "pada_vacana": 1, "ontology_classes": ["O1_HUMAN_DEVA"],
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                },
            }
        return {"surface_slp1": surf, "candidates": [_c(4, "c_0"), _c(6, "c_1")]}

    def _build_mc(cid_s: str, toks_raw: list) -> dict:
        out_toks = []
        for idx_t, item in enumerate(toks_raw):
            if "candidates" in item:
                out_toks.append({"token_id": f"t{idx_t}", "index": idx_t, "surface_slp1": item["surface_slp1"], "candidates": item["candidates"]})
            else:
                r1 = build_clean_v7_record(eng, f"{cid_s}_{idx_t}", [item], use_fixed_amarakosha=True)["tokens"][0]
                r1["token_id"] = f"t{idx_t}"; r1["index"] = idx_t
                out_toks.append(r1)
        return {"meta": {"sample_id": cid_s}, "tokens": out_toks}

    # --- ISSUE-0001..0005 probes ---
    rec_val = build_clean_v7_record(eng, "VAL", [
        {"surf": "tapaHsvADyAyaniratam", "stem": "tapaHsvADyAyanirata", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "tapasvI", "stem": "tapasvin", "vib": 1, "linga": "M"},
        {"surf": "vAgvidAm", "stem": "vAgvid", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varam", "stem": "vara", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "nAradam", "stem": "nArada", "vib": 2, "linga": "M"},
        _make_tinanta_tok("paripapracCa", "DHATU:06.0149", "DVIKARMAKA", "KARTA", upas=["pari"]),
        {"surf": "vAlmIkiH", "stem": "vAlmIki", "vib": 1, "linga": "M"},
        {"surf": "munipuNgavam", "stem": "munipuNgava", "vib": 2, "linga": "M"},
    ], use_fixed_amarakosha=True)
    _, rn_val = _select_best_morph_candidates(rec_val, dv, pv, om, dm)
    nt_val = pack_node_list_to_tensors(rn_val)

    rec_kri = build_clean_v7_record(eng, "KRI", [
        {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 2, "linga": "N"},
        _make_kridanta_tok("krItvA", "krItvA", did("krI"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    _, rn_kri = _select_best_morph_candidates(rec_kri, dv, pv, om, dm)
    nt_kri = pack_node_list_to_tensors(rn_kri)

    rec_i5_v5 = _build_mc("I5_V5", [
        {"surf": "sarvaDarmAn", "stem": "sarvaDarma", "vib": 2, "linga": "M", "vac": 3},
        _make_kridanta_tok("parityajya", "parityajya", "DHATU:01.1141", "KTVA_LYAP", "KARTA", 0, "AVY", upas=["pari"]),
        {"surf": "mAm", "stem": "asmad", "vib": 2, "linga": "M"},
        _make_dual_mn2_tok("ekam", "eka"),
        {"surf": "SaraRam", "stem": "SaraRa", "vib": 2, "linga": "N", "linga_base": "N"},
        _make_tinanta_tok("vraja", "DHATU:01.0286", "SAKARMAKA", "KARTA", pur=2),
    ])

    rec_i5_v6 = build_clean_v7_record(eng, "I5_V6", [
        {"surf": "SizyeRa", "stem": "Sizya", "vib": 3, "linga": "M"},
        {"surf": "guruH", "stem": "guru", "vib": 1, "linga": "M"},
        {"surf": "praSnam", "stem": "praSna", "vib": 2, "linga": "M", "linga_base": "M"},
        _make_tinanta_tok("pfcCyate", "DHATU:06.0149", "DVIKARMAKA", "KARMA"),
    ], use_fixed_amarakosha=True)

    # --- ISSUE-0006 ALL 6 PROBES ---
    rec_i6_v1 = _build_mc("I6_V1", [
        {"surf": "tam", "stem": "tad", "vib": 2, "linga": "M"},
        _make_dual_mn2_tok("ekam", "eka"),
        {"surf": "mitram", "stem": "mitra", "vib": 2, "linga": "N", "linga_base": "N"},
        _make_tinanta_tok("manye", "DHATU:04.0073", "SAKARMAKA", "KARTA", pur=3),
    ])

    rec_i6_v2 = build_clean_v7_record(eng, "I6_V2", [
        {"surf": "nfpaH", "stem": "nfpa", "vib": 1, "linga": "M"},
        {"surf": "Satrum", "stem": "Satru", "vib": 2, "linga": "M"},
        _make_tinanta_tok("saMkruDyati", "DHATU:04.0086", "SAKARMAKA", "KARTA", upas=["sam"]),
    ], use_fixed_amarakosha=True)

    rec_i6_v3 = build_clean_v7_record(eng, "I6_V3", [
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        {"surf": "SucivastraH", "stem": "Sucivastra", "vib": 1, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "udAracaritraH", "stem": "udAracaritra", "vib": 1, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "dakzaH", "stem": "dakza", "vib": 1, "linga": "M", "linga_base": "TRI"},
    ], use_fixed_amarakosha=True)

    rec_i6_v4 = _build_mc("I6_V4", [
        _make_tinanta_tok("svadate", "DHATU:01.0018", "AKARMAKA", "KARTA"),
        _make_enclitic_v46_tok("te", "yuzmad"),
        {"surf": "granTasya", "stem": "granTa", "vib": 6, "linga": "M"},
        _make_kridanta_tok("paWanam", "paWana", did("paW"), "LYUT_GHAN_KTIN", "BHAVA", 1, "N"),
        {"surf": "CAtreRa", "stem": "CAtra", "vib": 3, "linga": "M"},
    ])

    rec_i6_v5 = build_clean_v7_record(eng, "I6_V5", [
        {"surf": "kirAtaH", "stem": "kirAta", "vib": 1, "linga": "M"},
        {"surf": "vizARezu", "stem": "vizARa", "vib": 7, "linga": "N", "vac": 3},
        {"surf": "kuYjaram", "stem": "kuYjara", "vib": 2, "linga": "M"},
        _make_tinanta_tok("hanti", "DHATU:02.0002", "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)

    rec_i6_v6 = build_clean_v7_record(eng, "I6_V6", [
        {"surf": "DarmaH", "stem": "Darma", "vib": 1, "linga": "M"},
        {"surf": "eva", "stem": "eva", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("varDate", "DHATU:01.0863", "AKARMAKA", "KARTA"),
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "aDarmaH", "stem": "aDarma", "vib": 1, "linga": "M"},
    ], use_fixed_amarakosha=True)

    rec_i5_r113 = build_clean_v7_record(eng, "I5_R113", [
        {"surf": "cAritreRa", "stem": "cAritra", "vib": 3, "linga": "N"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        _make_kridanta_tok("yuktaH", "yukta", "DHATU:07.0007", "KTA", "KARMA", 1, "M"),
        {"surf": "sarvaBUtezu", "stem": "sarvaBUta", "vib": 7, "linga": "N", "vac": 3},
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        {"surf": "hitaH", "stem": "hita", "vib": 1, "linga": "M", "linga_base": "TRI"},
        {"surf": "vidvAn", "stem": "vidvas", "vib": 1, "linga": "M"},
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        {"surf": "samarTaH", "stem": "samarTa", "vib": 1, "linga": "M", "linga_base": "TRI"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "kaH", "stem": "kim", "vib": 1, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "ekapriyadarSanaH", "stem": "ekapriyadarSana", "vib": 1, "linga": "M", "linga_base": "TRI"},
    ], use_fixed_amarakosha=True)

    dk = np.zeros((1, 1), dtype=np.int64)
    da = np.zeros((1, 1, 1), dtype=np.int64)
    dr = np.zeros((1, 1, 1), dtype=np.int64)
    dsm = np.zeros((1, 1, 1), dtype=bool)
    dcm = np.zeros((1, 1), dtype=bool)
    sig = lambda x: 1.0 / (1.0 + math.exp(-float(x)))

    def _module_of(k: str, cfg: dict) -> str:
        if k.startswith("h1_"):
            return "h1"
        if k.startswith("h2_"):
            return "h2"
        if k.startswith("h3_"):
            return "h3"
        if "lex" in cfg and k.startswith(("e_prat", "char_cnn", "ont_proj")):
            return "lex"
        if "enc_k" in cfg and k.startswith(("kriya_", "e_dhatu")):
            return "enc_k"
        if "enc_a" in cfg and k.startswith(("arg_",)):
            return "enc_a"
        return "enc"

    def blend_modular(cfg):
        out = {}
        for k in sd_ref:
            if not sd_ref[k].is_floating_point():
                out[k] = sd_ref[k].clone()
                continue
            pairs = cfg[_module_of(k, cfg)]
            wsum = sum(float(w) for w, _ in pairs)
            assert abs(wsum - 1.0) < 1e-6, f"weights for {k} sum to {wsum}"
            acc = None
            for w, mname in pairs:
                assert members.get(mname) is not None, f"Missing soup member '{mname}'"
                t = float(w) * members[mname][k].float()
                acc = t if acc is None else (acc + t)
            out[k] = acc
        return out

    cands = list(grid.items())
    jsonl_f = open(args.out_jsonl, "a", encoding="utf-8")

    best_pick = None
    saved_pick = None
    for cname, cfg in cands:
        sd = blend_modular(cfg)
        m = PaniniGraphV7().to(device)
        m.load_state_dict(sd)
        calibrate_temperatures(m, h1_va, h2_va, device)
        vm = evaluate_val(m, h1_va, h2_va, h3_va, device)
        oov_res = evaluate_val_oov_gate(m, h1_va, h2_va, h3_va, device, base_metrics=vm, mask_rate=0.30, seed=75)
        m_cpu = copy.deepcopy(m).to("cpu").eval()
        runner = PaniniGraphV7Runner(dv, pv, om, dm, model=m_cpu, device="cpu")

        # 1. Valmiki + krItvA neural margin
        p_full = runner.parse_record(rec_val, mode="full")
        emap = {(e["src_surface_slp1"], e["dst_surface_slp1"]): (e["label"], e["v7_score"]) for e in p_full["edges"]}
        y_val, _, _, _, _ = runner._run_neural(
            nt_val, [5, 5, 5, 5], [4, 0, 3, 7], [EDGE_LABEL_TO_ID["KARMA"]] * 4,
            [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
        )
        y_kri, _, _, _, _ = runner._run_neural(
            nt_kri, [2], [1], [EDGE_LABEL_TO_ID["KARMA"]],
            [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
        )
        p_nar, p_tap, p_kri = sig(y_val[0]), sig(y_val[1]), sig(y_kri[0])
        i1_ok = (
            bool(emap.get(("varam", "vAgvidAm")) and emap[("varam", "vAgvidAm")][0] == "NIRDHARANA")
            and p_nar > p_tap + 0.05 and p_kri > 0.85
        )

        # 2. ISSUE-0005 #5/#6 + R113 + ALL 6 ISSUE-0006 probes
        p_55 = runner.parse_record(rec_i5_v5, mode="full")
        p_56 = runner.parse_record(rec_i5_v6, mode="full")
        p_r3 = runner.parse_record(rec_i5_r113, mode="full")
        p_61 = runner.parse_record(rec_i6_v1, mode="full")
        p_62 = runner.parse_record(rec_i6_v2, mode="full")
        p_63 = runner.parse_record(rec_i6_v3, mode="full")
        p_64 = runner.parse_record(rec_i6_v4, mode="full")
        p_65 = runner.parse_record(rec_i6_v5, mode="full")
        p_66 = runner.parse_record(rec_i6_v6, mode="full")

        g_flags = {
            "i5_v5": _has(p_55, "parityajya", "sarvaDarmAn", "KARMA") and _has(p_55, "vraja", "mAm", "KARMA") and _has(p_55, "vraja", "SaraRam", "VIDHEYA_KARMA") and _has(p_55, "mAm", "ekam", "VISHESHANA_ATTRIBUTIVE"),
            "i5_v6": _has(p_56, "pfcCyate", "SizyeRa", "KARTA") and _has(p_56, "pfcCyate", "guruH", "GAUNA_KARMA") and _has(p_56, "pfcCyate", "praSnam", "PRADHANA_KARMA"),
            "r113": sum(1 for e in p_r3["edges"] if e["label"] == "SAMUCCAYA") == 4,
            "i6_v1": _has(p_61, "manye", "tam", "KARMA") and _has(p_61, "manye", "mitram", "VIDHEYA_KARMA") and _has(p_61, "tam", "ekam", "VISHESHANA_ATTRIBUTIVE"),
            "i6_v2": _has(p_62, "saMkruDyati", "nfpaH", "KARTA") and _has(p_62, "saMkruDyati", "Satrum", "KARMA"),
            "i6_v3": any(e["dst_surface_slp1"] == "kaH" and e["label"] == "KARTA" for e in p_63["edges"]) and sum(1 for e in p_63["edges"] if e["label"] == "VIDHEYA_VISHESHANA") == 3,
            "i6_v4": _has(p_64, "svadate", "paWanam", "KARTA") and _has(p_64, "svadate", "te", "SAMPRADANA") and _has(p_64, "paWanam", "granTasya", "KARMA") and _has(p_64, "paWanam", "CAtreRa", "KARTA"),
            "i6_v5": _has(p_65, "hanti", "kirAtaH", "KARTA") and _has(p_65, "hanti", "kuYjaram", "KARMA") and _has(p_65, "hanti", "vizARezu", "NIMITTA"),
            "i6_v6": _has(p_66, "varDate", "DarmaH", "KARTA") and _has(p_66, "DarmaH", "eva", "PARTICLE_FOCUS") and any(e["dst_surface_slp1"] == "aDarmaH" and e["label"] == "KARTA" for e in p_66["edges"]),
        }
        gold_ok = i1_ok and all(g_flags.values())

        # 3. 14-Block Exhaustive Ashtadhyayi Sutra Audit (held-out)
        sutra_res = {}
        for bid, _desc in SUTRA_BLOCKS:
            m_b = g_b = 0
            for s_rec in eval_blocks[bid]:
                s_pred = runner.parse_record(s_rec, mode="full")
                m_e, g_e, _ = _score_record(s_pred, s_rec["gold_edges"])
                m_b += m_e; g_b += g_e
            sutra_res[bid] = {"las_pct": (100.0 * m_b / g_b) if g_b else 100.0}
        sutra_pass_n = sum(1 for bid, _ in SUTRA_BLOCKS if sutra_res[bid]["las_pct"] >= 95.0)
        sutra_min = min(sutra_res[bid]["las_pct"] for bid, _ in SUTRA_BLOCKS)
        sutra_avg = sum(sutra_res[bid]["las_pct"] for bid, _ in SUTRA_BLOCKS) / len(SUTRA_BLOCKS)
        sutra_fail_ids = [f"{bid[:3]}:{sutra_res[bid]['las_pct']:.1f}" for bid, _ in SUTRA_BLOCKS if sutra_res[bid]["las_pct"] < 95.0]
        sutra_ok = (sutra_pass_n == len(SUTRA_BLOCKS))

        # 4. 13-Family + 204-Perm + 52 Unseen
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            aud = run_v7_audit(runner, eng, tag=cname)
        ov = aud["overall"]
        c_raw, s_raw = ov["canon_raw_pct"], ov["scram_raw_pct"]
        full_pct = ov["full_pct"]
        p204 = aud["perm204"]
        v71 = aud["v71_unseen_suite"]
        raw_missed = [f["id"] for f in aud["failures_raw"]]
        full_missed = [f["id"] for f in aud["failures_full"]]
        oov_ok = bool(oov_res["gate_v75_oov_pass"])
        suite_ok = (
            full_pct == 100.0 and ov["perm_violations"] == 0
            and c_raw >= args.min_raw and s_raw >= args.min_raw
            and p204["pass"] == p204["total"] and p204["raw_pass"] >= 192
            and v71["pass"] == v71["total"]
        )
        ok_all = gold_ok and sutra_ok and oov_ok and suite_ok
        c_sc = vm["composite_score"]
        g_miss = [k for k, v in g_flags.items() if not v]
        print(
            f"{cname:30s} ok={str(ok_all):5s} | COMP={c_sc:.3f} OOV={oov_res['max_drop_pct']:.3f}% | "
            f"SUTRA={sutra_pass_n:2d}/14 (min={sutra_min:5.1f} avg={sutra_avg:5.1f} fail={sutra_fail_ids}) | "
            f"RAW c/s={c_raw:5.1f}/{s_raw:5.1f} FULL={full_pct:5.1f} PV={ov['perm_violations']} | "
            f"P204 F={p204['pass']} R={p204['raw_pass']} | U52={v71['pass']}/{v71['total']} | "
            f"gmiss={g_miss} rmiss={raw_missed}",
            flush=True,
        )
        jsonl_f.write(json.dumps({
            "cand": cname, "cfg": cfg, "ok_all": ok_all, "val": vm, "oov": oov_res,
            "sutra_pass": sutra_pass_n, "sutra_min": sutra_min, "sutra_avg": sutra_avg,
            "sutra_fail": sutra_fail_ids,
            "canon_raw": c_raw, "scram_raw": s_raw, "full_pct": full_pct, "perm_viol": ov["perm_violations"],
            "p204": {k: p204[k] for k in ("pass", "raw_pass", "total")},
            "u52": {k: v71[k] for k in ("pass", "raw_pass", "total")},
            "raw_missed": raw_missed, "full_missed": full_missed,
            "i1": i1_ok, "g_miss": g_miss,
        }, default=float) + "\n")
        jsonl_f.flush()
        key = (sutra_pass_n, min(c_raw, s_raw), p204["raw_pass"], sutra_avg, c_sc, -oov_res["max_drop_pct"])
        if ok_all and (best_pick is None or key > best_pick[0]):
            best_pick = (key, cname, copy.deepcopy(m.state_dict()), vm, oov_res, cfg)
        if args.save and cname == args.save:
            saved_pick = (ok_all, cname, copy.deepcopy(m.state_dict()), vm, oov_res, cfg)

    jsonl_f.close()
    if best_pick is not None:
        print(f"[BEST] {best_pick[1]} key={best_pick[0]}", flush=True)
    if not args.save:
        return
    assert saved_pick is not None, f"--save {args.save} not in grid!"
    assert saved_pick[0], f"--save {args.save} did NOT pass all v7.6 PyTorch-level gates; refusing to save."
    _, pick_id, best_sd, best_vm, best_oov, best_cfg = saved_pick
    out_dir = ROOT / "artifacts/runs" / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "arch_version": "v7.6",
            "soup_members": [pick_id],
            "soup_recipe": best_cfg,
            "best_score": best_vm["composite_score"],
            "model": best_sd,
            "val_metrics": best_vm,
            "oov_gate": best_oov,
        },
        out_dir / "checkpoint_best.pt",
    )
    (ROOT / "backups").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_dir / "checkpoint_best.pt", ROOT / f"backups/{RUN_NAME}_checkpoint_best.pt")
    (out_dir / "best_val_metrics.json").write_text(
        json.dumps({"soup_members": [pick_id], "soup_recipe": best_cfg, **best_vm}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "oov_gate_val.json").write_text(json.dumps(best_oov, indent=2), encoding="utf-8")
    print(
        f"[PASS] Saved v7.6 release soup {pick_id} COMP={best_vm['composite_score']:.3f} "
        f"OOV_max_drop={best_oov['max_drop_pct']:.3f}% -> {out_dir}/checkpoint_best.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
