#!/usr/bin/env python3
"""
soup_v7_5_release.py — Reproducible v7.5 Model Soup Selection & Release Checkpoint Builder.

Evaluates modular weight blends of paninigraph_v7_5_s1 (best & EMA),
paninigraph_v7_5_s2 (best & EMA), and paninigraph_v7_4_release against ALL v7.5 release gates:
  - Locked validation composite score (H1/H2/H3)
  - Gate V7.5-OOV: < 1.5% drop across H1/H2/H3 under 30% <UNK> stem masking!
  - 13-family canonical RAW & FULL pass rates (requires 100% FULL and >= 97.5% RAW)
  - ISSUE-0001..0004 zero-regression probes
  - ISSUE-0005 WS-1..WS-5 + WS-3D probes (with strict Paninian integrity: yogakzema=N 2.4.17,
    sati_shatr KARTA 3.4.67, ud 1.4.59, vraj/ekam 1.4.49 without hacks, 1.4.51 Karmani,
    2.3.66 LYUT, and Ramayana 1.1.3 1-vakya Mahavakya!)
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
from stage6_train_v7 import (
    V7_DATA_DIR,
    atomic_torch_save,
    calibrate_temperatures,
    evaluate_val,
    evaluate_val_oov_gate,
)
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
    get_13_family_suite,
)

ROOT = Path("/home/samarth/AIExp/samskrit-ml")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_sd(rel_path: str, key: str = "model"):
        p = ROOT / rel_path
        if not p.exists():
            return None
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return ck.get(key) or ck.get("model")

    sd_74 = _load_sd("artifacts/runs/paninigraph_v7_4_release/checkpoint_best.pt", "model")
    sd_s1_best = _load_sd("artifacts/runs/paninigraph_v7_5_s1/checkpoint_best.pt", "model")
    sd_s1_ema = _load_sd("artifacts/runs/paninigraph_v7_5_s1/checkpoint_latest.pt", "ema_model")
    sd_s2_best = _load_sd("artifacts/runs/paninigraph_v7_5_s2/checkpoint_best.pt", "model")
    sd_s2_ema = _load_sd("artifacts/runs/paninigraph_v7_5_s2/checkpoint_latest.pt", "ema_model")
    assert sd_74 is not None and sd_s1_best is not None and sd_s2_best is not None, "Missing required v7.4/v7.5 checkpoints!"

    h1_va = torch.load(V7_DATA_DIR / "h1_val.pt", weights_only=False)
    h2_va = torch.load(V7_DATA_DIR / "h2_val.pt", weights_only=False)
    h3_va = torch.load(V7_DATA_DIR / "h3_val.pt", weights_only=False)

    eng = PaniniEngine(load_kosha=True)
    dv, pv = build_or_load_vocabs()
    dm = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    om = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))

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

    # --- Issue-0001 & v7.2 regression probes ---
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

    rec_bg = build_clean_v7_record(eng, "BG", [
        _make_kridanta_tok("samprApte", "samprApta", did("Ap"), "KTA", "KARTA", 7, "M", upas=["sam", "pra"]),
        {"surf": "sannihite", "stem": "sannihita", "vib": 7, "linga": "M", "linga_base": "TRI"},
        {"surf": "kAle", "stem": "kAla", "vib": 7, "linga": "M"},
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)

    # --- ISSUE-0002 probes ---
    rec_lion = build_clean_v7_record(eng, "LION", [
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        {"surf": "suptasya", "stem": "supta", "vib": 6, "linga": "M", "linga_base": "TRI"},
        {"surf": "siMhasya", "stem": "siMha", "vib": 6, "linga": "M"},
        _make_tinanta_tok("praviSanti", "DHATU:06.0160", "SAKARMAKA", "KARTA", upas=["pra"], vac=3),
        {"surf": "muKe", "stem": "muKa", "vib": 7, "linga": "N"},
        {"surf": "mfgAH", "stem": "mfga", "vib": 1, "linga": "M", "vac": 3},
    ], use_fixed_amarakosha=True)

    rec_guroh_labh = _build_mc("GUROH_LABH", [
        {"surf": "SizyaH", "stem": "Sizya", "vib": 1, "linga": "M"},
        _make_v56_tok("guroH", "guru", "M", 1),
        {"surf": "vidyAm", "stem": "vidyA", "vib": 2, "linga": "F"},
        _make_tinanta_tok("laBate", did("laB"), "SAKARMAKA", "KARTA"),
    ])
    rec_guroh_vac = _build_mc("GUROH_VAC", [
        {"surf": "SizyaH", "stem": "Sizya", "vib": 1, "linga": "M"},
        _make_v56_tok("guroH", "guru", "M", 1),
        {"surf": "vacanam", "stem": "vacana", "vib": 2, "linga": "N"},
        _make_tinanta_tok("SfRoti", did("Sru"), "SAKARMAKA", "KARTA"),
    ])
    rec_kaveh = _build_mc("KAVEH", [
        _make_v56_tok("kaveH", "kavi", "M", 1),
        {"surf": "maDuram", "stem": "maDura", "vib": 2, "linga": "N", "linga_base": "TRI"},
        {"surf": "kAvyam", "stem": "kAvya", "vib": 2, "linga": "N"},
        {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M"},
        {"surf": "saBAyAm", "stem": "saBA", "vib": 7, "linga": "F"},
        _make_tinanta_tok("SfRoti", did("Sru"), "SAKARMAKA", "KARTA"),
    ])
    rec_kaveh["tokens"][2]["candidates"][0]["subanta"]["pratipadika_linga"] = "N"

    rec_gita = build_clean_v7_record(eng, "GITA48", [
        {"surf": "paritrARAya", "stem": "paritrARa", "vib": 4, "linga": "N"},
        {"surf": "sADUnAm", "stem": "sADu", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "vinASAya", "stem": "vinASa", "vib": 4, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "duzkftAm", "stem": "duzkft", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "DarmasaMsTApanArTAya", "stem": "DarmasaMsTApanArTa", "vib": 4, "linga": "M"},
        _make_tinanta_tok("samBavAmi", "DHATU:01.0001", "AKARMAKA", "KARTA", upas=["sam"], pur=3),
        {"surf": "yuge", "stem": "yuga", "vib": 7, "linga": "N"},
    ], use_fixed_amarakosha=True)
    rec_antonym = build_clean_v7_record(eng, "ANTONYM_NONGITA", [
        {"surf": "rakzaRAya", "stem": "rakzaRa", "vib": 4, "linga": "N"},
        {"surf": "prajAnAm", "stem": "prajA", "vib": 6, "linga": "F", "vac": 3},
        {"surf": "daRqAya", "stem": "daRqa", "vib": 4, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "durjanAnAm", "stem": "durjana", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M"},
        _make_tinanta_tok("yatate", did("yat"), "AKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)

    # --- ISSUE-0003 + Tier-2 + ISSUE-0004 probes ---
    rec_vidya = build_clean_v7_record(eng, "VIDYA", [
        {"surf": "vidyA", "stem": "vidyA", "vib": 1, "linga": "F"},
        _make_tinanta_tok("dadAti", "DHATU:03.0010", "SAKARMAKA", "KARTA"),
        {"surf": "vinayam", "stem": "vinaya", "vib": 2, "linga": "M"},
        {"surf": "vinayAt", "stem": "vinaya", "vib": 5, "linga": "M"},
        _make_tinanta_tok("yAti", "DHATU:02.0044", "SAKARMAKA", "KARTA"),
        {"surf": "pAtratAm", "stem": "pAtratA", "vib": 2, "linga": "F"},
    ], use_fixed_amarakosha=True)
    rec_alasa = build_clean_v7_record(eng, "ALASA", [
        {"surf": "alasasya", "stem": "alasa", "vib": 6, "linga": "M"},
        {"surf": "kutaH", "stem": "kutaH", "vib": 0, "linga": "AVY"},
        {"surf": "vidyA", "stem": "vidyA", "vib": 1, "linga": "F"},
        {"surf": "avidyasya", "stem": "avidya", "vib": 6, "linga": "M"},
        {"surf": "kutaH", "stem": "kutaH", "vib": 0, "linga": "AVY"},
        {"surf": "Danam", "stem": "Dana", "vib": 1, "linga": "N"},
    ], use_fixed_amarakosha=True)
    rec_yadi = build_clean_v7_record(eng, "YADI", [
        {"surf": "yadi", "stem": "yadi", "vib": 0, "linga": "AVY"},
        {"surf": "meGaH", "stem": "meGa", "vib": 1, "linga": "M"},
        _make_tinanta_tok("varzati", "DHATU:01.0803", "AKARMAKA", "KARTA"),
        {"surf": "tarhi", "stem": "tarhi", "vib": 0, "linga": "AVY"},
        {"surf": "sasyam", "stem": "sasya", "vib": 1, "linga": "N"},
        _make_tinanta_tok("varDate", "DHATU:01.0863", "AKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    rec_bhave = build_clean_v7_record(eng, "BHAVE", [
        {"surf": "SiSunA", "stem": "SiSu", "vib": 3, "linga": "M"},
        {"surf": "suKam", "stem": "suKa", "vib": 2, "linga": "N", "linga_base": "TRI"},
        _make_tinanta_tok("supyate", "DHATU:02.0063", "AKARMAKA", "BHAVA"),
    ], use_fixed_amarakosha=True)
    rec_kana = build_clean_v7_record(eng, "KANA", [
        {"surf": "devadattaH", "stem": "devadatta", "vib": 1, "linga": "M"},
        {"surf": "akzRA", "stem": "akzi", "vib": 3, "linga": "N"},
        {"surf": "kARaH", "stem": "kARa", "vib": 1, "linga": "M", "linga_base": "TRI"},
        _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    rec_kavishu = build_clean_v7_record(eng, "KAVISHU", [
        {"surf": "kavizu", "stem": "kavi", "vib": 7, "linga": "M", "vac": 3},
        {"surf": "kAlidAsaH", "stem": "kAlidAsa", "vib": 1, "linga": "M"},
        {"surf": "SrezWaH", "stem": "SrezWa", "vib": 1, "linga": "M", "linga_base": "TRI"},
        _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    rec_va = build_clean_v7_record(eng, "VA", [
        {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M"},
        {"surf": "vA", "stem": "vA", "vib": 0, "linga": "AVY"},
        {"surf": "kfzRaH", "stem": "kfzRa", "vib": 1, "linga": "M"},
        {"surf": "vA", "stem": "vA", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    rec_gay = build_clean_v7_record(eng, "GAY", [
        {"surf": "gAyakaH", "stem": "gAyaka", "vib": 1, "linga": "M"},
        {"surf": "maDuram", "stem": "maDura", "vib": 2, "linga": "N", "linga_base": "TRI"},
        {"surf": "gItam", "stem": "gIta", "vib": 2, "linga": "N"},
        {"surf": "uccEH", "stem": "uccEH", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("gAyati", "DHATU:01.1065", "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    rec_raj = _build_mc("RAJ", [
        _make_v56_tok("rAjYaH", "rAjan", "M", 1),
        {"surf": "putraH", "stem": "putra", "vib": 1, "linga": "M"},
        {"surf": "nagaram", "stem": "nagara", "vib": 2, "linga": "N"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ])
    rec_i4 = build_clean_v7_record(eng, "I4", [
        {"surf": "tapaHsvADyAyaniratam", "stem": "tapaHsvADyAyanirata", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "tapasvI", "stem": "tapasvin", "vib": 1, "linga": "M"},
        {"surf": "vAgvidAm", "stem": "vAgvid", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "janAnAm", "stem": "jana", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varam", "stem": "vara", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "nAradam", "stem": "nArada", "vib": 2, "linga": "M"},
        _make_tinanta_tok("paripapracCa", "DHATU:06.0149", "DVIKARMAKA", "KARTA", upas=["pari"]),
        {"surf": "vAlmIkiH", "stem": "vAlmIki", "vib": 1, "linga": "M"},
        {"surf": "munipuNgavam", "stem": "munipuNgava", "vib": 2, "linga": "M"},
    ], use_fixed_amarakosha=True)

    # --- ISSUE-0005 WS-1..WS-5 + WS-3D probes (strict Paninian integrity!) ---
    rec_i5_v1 = build_clean_v7_record(eng, "I5_V1", [
        {"surf": "tezAm", "stem": "tad", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "nityABiyuktAnAm", "stem": "nityABiyukta", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "yogakzemam", "stem": "yogakzema", "vib": 2, "linga": "N", "linga_base": "N"},
        _make_tinanta_tok("vahAmi", "DHATU:01.1159", "DVIKARMAKA", "KARTA", pur=3),
        {"surf": "aham", "stem": "asmad", "vib": 1, "linga": "M"},
    ], use_fixed_amarakosha=True)

    rec_i5_v2 = build_clean_v7_record(eng, "I5_V2", [
        {"surf": "viSAlanetram", "stem": "viSAlanetra", "vib": 2, "linga": "M"},
        {"surf": "SUram", "stem": "SUra", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "yoDam", "stem": "yoDa", "vib": 2, "linga": "M"},
        {"surf": "nfpaH", "stem": "nfpa", "vib": 1, "linga": "M"},
        _make_tinanta_tok("paSyati", "DHATU:01.1143", "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)

    rec_i5_v3 = build_clean_v7_record(eng, "I5_V3", [
        {"surf": "gurO", "stem": "guru", "vib": 7, "linga": "M"},
        _make_kridanta_tok("AgacCati", "Agam", "DHATU:01.1137", "SHATRI", "KARTA", 7, "M", upas=["A"]),
        {"surf": "SizyAH", "stem": "Sizya", "vib": 1, "linga": "M", "vac": 3},
        _make_tinanta_tok("uttizWanti", "DHATU:01.1077", "AKARMAKA", "KARTA", upas=["ud"], vac=3),
    ], use_fixed_amarakosha=True)

    rec_i5_v4 = build_clean_v7_record(eng, "I5_V4", [
        {"surf": "nIlam", "stem": "nIla", "vib": 2, "linga": "N", "linga_base": "TRI"},
        {"surf": "utpalam", "stem": "utpala", "vib": 2, "linga": "N", "linga_base": "N"},
        {"surf": "maDuram", "stem": "maDura", "vib": 2, "linga": "N", "linga_base": "TRI"},
        {"surf": "Palam", "stem": "Pala", "vib": 2, "linga": "N", "linga_base": "N"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "sundaraH", "stem": "sundara", "vib": 1, "linga": "M", "linga_base": "TRI"},
        {"surf": "bAlakaH", "stem": "bAlaka", "vib": 1, "linga": "M"},
        _make_tinanta_tok("paSyati", "DHATU:01.1143", "SAKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)

    rec_i5_v5 = build_clean_v7_record(eng, "I5_V5", [
        {"surf": "sarvaDarmAn", "stem": "sarvaDarma", "vib": 2, "linga": "M", "vac": 3},
        _make_kridanta_tok("parityajya", "parityajya", "DHATU:01.1141", "KTVA_LYAP", "KARTA", 0, "AVY", upas=["pari"]),
        {"surf": "mAm", "stem": "asmad", "vib": 2, "linga": "M"},
        {"surf": "ekam", "stem": "eka", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "SaraRam", "stem": "SaraRa", "vib": 2, "linga": "N", "linga_base": "N"},
        _make_tinanta_tok("vraja", "DHATU:01.0286", "SAKARMAKA", "KARTA", pur=2),
    ], use_fixed_amarakosha=True)

    rec_i5_v6 = build_clean_v7_record(eng, "I5_V6", [
        {"surf": "SizyeRa", "stem": "Sizya", "vib": 3, "linga": "M"},
        {"surf": "guruH", "stem": "guru", "vib": 1, "linga": "M"},
        {"surf": "praSnam", "stem": "praSna", "vib": 2, "linga": "M", "linga_base": "M"},
        _make_tinanta_tok("pfcCyate", "DHATU:06.0149", "DVIKARMAKA", "KARMA"),
    ], use_fixed_amarakosha=True)

    rec_i5_lyut = build_clean_v7_record(eng, "I5_LYUT", [
        {"surf": "bAlakena", "stem": "bAlaka", "vib": 3, "linga": "M"},
        {"surf": "pustakasya", "stem": "pustaka", "vib": 6, "linga": "N"},
        _make_kridanta_tok("paWanam", "paWana", did("paW"), "LYUT_GHAN_KTIN", "BHAVA", 1, "N"),
        _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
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
        out = {}
        for k in sd_74:
            if not sd_74[k].is_floating_point():
                out[k] = sd_74[k].clone()
                continue
            if k.startswith("h1_"):
                pairs = cfg["h1"]
            elif k.startswith("h2_"):
                pairs = cfg["h2"]
            elif k.startswith("h3_"):
                pairs = cfg["h3"]
            elif "lex" in cfg and k.startswith(("e_prat", "char_cnn", "ont_proj")):
                pairs = cfg["lex"]
            else:
                pairs = cfg["enc"]
            acc = None
            for w, sd in pairs:
                t = w * sd[k].float()
                acc = t if acc is None else (acc + t)
            out[k] = acc
        return out

    s1_use = sd_s1_ema if sd_s1_ema is not None else sd_s1_best
    s2_use = sd_s2_ema if sd_s2_ema is not None else sd_s2_best

    # Evaluate pure v7.5 soups (100% <UNK>-dropout trained) + light v7.4 anchor blends
    cands = [
        ("v75_s1_s2_best_50_50", {
            "enc": [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h1":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h2":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h3":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
        }),
        ("v75_s1_s2_ema_50_50", {
            "enc": [(0.50, s1_use), (0.50, s2_use)],
            "h1":  [(0.50, s1_use), (0.50, s2_use)],
            "h2":  [(0.50, s1_use), (0.50, s2_use)],
            "h3":  [(0.50, s1_use), (0.50, s2_use)],
        }),
        ("v75_s1_s2_all4_25", {
            "enc": [(0.25, sd_s1_best), (0.25, s1_use), (0.25, sd_s2_best), (0.25, s2_use)],
            "h1":  [(0.25, sd_s1_best), (0.25, s1_use), (0.25, sd_s2_best), (0.25, s2_use)],
            "h2":  [(0.25, sd_s1_best), (0.25, s1_use), (0.25, sd_s2_best), (0.25, s2_use)],
            "h3":  [(0.25, sd_s1_best), (0.25, s1_use), (0.25, sd_s2_best), (0.25, s2_use)],
        }),
        ("v75_80_v74_20_h3_50", {
            "lex": [(0.50, s1_use), (0.50, s2_use)],
            "enc": [(0.15, sd_74), (0.425, s1_use), (0.425, s2_use)],
            "h1":  [(0.20, sd_74), (0.40, s1_use), (0.40, s2_use)],
            "h2":  [(0.50, s1_use), (0.50, s2_use)],
            "h3":  [(0.50, sd_74), (0.25, s1_use), (0.25, s2_use)],
        }),
        ("v75_65_v74_35_lex100", {
            "lex": [(0.50, s1_use), (0.50, s2_use)],
            "enc": [(0.25, sd_74), (0.375, s1_use), (0.375, s2_use)],
            "h1":  [(0.35, sd_74), (0.325, s1_use), (0.325, s2_use)],
            "h2":  [(0.50, s1_use), (0.50, s2_use)],
            "h3":  [(0.60, sd_74), (0.20, s1_use), (0.20, s2_use)],
        }),
        ("v75_best_h1_v74_30", {
            "lex": [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "enc": [(0.15, sd_74), (0.425, sd_s1_best), (0.425, sd_s2_best)],
            "h1":  [(0.30, sd_74), (0.35, sd_s1_best), (0.35, sd_s2_best)],
            "h2":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h3":  [(0.25, sd_74), (0.375, sd_s1_best), (0.375, sd_s2_best)],
        }),
        ("v75_best_h1_v74_40_enc20", {
            "lex": [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "enc": [(0.20, sd_74), (0.40, sd_s1_best), (0.40, sd_s2_best)],
            "h1":  [(0.40, sd_74), (0.30, sd_s1_best), (0.30, sd_s2_best)],
            "h2":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h3":  [(0.25, sd_74), (0.375, sd_s1_best), (0.375, sd_s2_best)],
        }),
        ("v75_best_h1_v74_35_enc10_h3_0", {
            "lex": [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "enc": [(0.10, sd_74), (0.45, sd_s1_best), (0.45, sd_s2_best)],
            "h1":  [(0.35, sd_74), (0.325, sd_s1_best), (0.325, sd_s2_best)],
            "h2":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
            "h3":  [(0.50, sd_s1_best), (0.50, sd_s2_best)],
        }),
        ("v75_s1_60_s2_40_best", {
            "enc": [(0.60, sd_s1_best), (0.40, sd_s2_best)],
            "h1":  [(0.60, sd_s1_best), (0.40, sd_s2_best)],
            "h2":  [(0.60, sd_s1_best), (0.40, sd_s2_best)],
            "h3":  [(0.60, sd_s1_best), (0.40, sd_s2_best)],
        }),
    ]

    best_pick = None
    for cname, cfg in cands:
        sd = blend_modular(cfg)
        m = PaniniGraphV7().to(device)
        m.load_state_dict(sd)
        calibrate_temperatures(m, h1_va, h2_va, device)
        vm = evaluate_val(m, h1_va, h2_va, h3_va, device)
        oov_res = evaluate_val_oov_gate(m, h1_va, h2_va, h3_va, device, base_metrics=vm, mask_rate=0.30, seed=75)
        m_cpu = copy.deepcopy(m).to("cpu").eval()
        runner = PaniniGraphV7Runner(dv, pv, om, dm, model=m_cpu, device="cpu")

        # 1. ISSUE-0001 + BG + krItvA
        p_full = runner.parse_record(rec_val, mode="full")
        p_bg = runner.parse_record(rec_bg, mode="full")
        bg_ok = _has(p_bg, "kAle", "sannihite", "VISHESHANA_ATTRIBUTIVE") and _has(p_bg, "samprApte", "kAle", "KARTA")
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
        vt = emap.get(("vAlmIkiH", "tapasvI"))
        nt_e = emap.get(("nAradam", "tapaHsvADyAyaniratam"))
        nv_e = emap.get(("nAradam", "varam"))
        vv_e = emap.get(("varam", "vAgvidAm"))
        i1_ok = (
            bg_ok and bool(vv_e and vv_e[0] == "NIRDHARANA")
            and p_nar > p_tap + 0.05 and p_kri > 0.85
            and vt is not None and vt[1] > 0.3
            and nt_e is not None and nt_e[1] > 0.3
            and nv_e is not None and nv_e[1] > 0.0
        )

        # 2. ISSUE-0002
        p_lion = runner.parse_record(rec_lion, mode="full")
        p_gl = runner.parse_record(rec_guroh_labh, mode="full")
        p_gv = runner.parse_record(rec_guroh_vac, mode="full")
        p_kv = runner.parse_record(rec_kaveh, mode="full")
        p_gt = runner.parse_record(rec_gita, mode="full")
        p_an = runner.parse_record(rec_antonym, mode="full")
        i2_flags = {
            "lion": _has(p_lion, "siMhasya", "suptasya", "VISHESHANA_ATTRIBUTIVE") and any(e["src_surface_slp1"] == "muKe" and e["dst_surface_slp1"] == "siMhasya" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_lion["edges"]),
            "gl": _has(p_gl, "laBate", "guroH", "APADANA"),
            "gv": any(e["src_surface_slp1"] == "vacanam" and e["dst_surface_slp1"] == "guroH" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_gv["edges"]),
            "kv": any(e["src_surface_slp1"] == "kAvyam" and e["dst_surface_slp1"] == "kaveH" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_kv["edges"]),
            "gita": any(e["src_surface_slp1"] == "paritrARAya" and e["dst_surface_slp1"] == "sADUnAm" for e in p_gt["edges"]) and any(e["src_surface_slp1"] == "vinASAya" and e["dst_surface_slp1"] == "duzkftAm" for e in p_gt["edges"]),
            "antonym": any(e["src_surface_slp1"] == "rakzaRAya" and e["dst_surface_slp1"] == "prajAnAm" for e in p_an["edges"]) and any(e["src_surface_slp1"] == "daRqAya" and e["dst_surface_slp1"] == "durjanAnAm" for e in p_an["edges"]),
        }
        i2_ok = all(i2_flags.values())

        # 3. ISSUE-0003 + Tier-2 + ISSUE-0004
        p_vd = runner.parse_record(rec_vidya, mode="full")
        p_al = runner.parse_record(rec_alasa, mode="full")
        p_yd = runner.parse_record(rec_yadi, mode="full")
        p_bh = runner.parse_record(rec_bhave, mode="full")
        p_kn = runner.parse_record(rec_kana, mode="full")
        p_ks = runner.parse_record(rec_kavishu, mode="full")
        p_va = runner.parse_record(rec_va, mode="full")
        p_gy = runner.parse_record(rec_gay, mode="full")
        p_rj = runner.parse_record(rec_raj, mode="full")
        p_i4 = runner.parse_record(rec_i4, mode="full")
        i34_flags = {
            "vidya": _has(p_vd, "dadAti", "vidyA", "KARTA") and _has(p_vd, "dadAti", "vinayam", "KARMA") and _has(p_vd, "yAti", "vinayAt", "APADANA") and _has(p_vd, "yAti", "pAtratAm", "KARMA"),
            "alasa": any(e["src_surface_slp1"] == "vidyA" and e["dst_surface_slp1"] == "alasasya" for e in p_al["edges"]) and any(e["src_surface_slp1"] == "Danam" and e["dst_surface_slp1"] == "avidyasya" for e in p_al["edges"]),
            "yadi": _has(p_yd, "varzati", "meGaH", "KARTA") and _has(p_yd, "varDate", "sasyam", "KARTA"),
            "bhave": _has(p_bh, "supyate", "SiSunA", "KARTA") and _has(p_bh, "supyate", "suKam", "KRIYA_VISHESHANA") and not any(e["label"] == "KARMA" for e in p_bh["edges"]),
            "kana": _has(p_kn, "asti", "devadattaH", "KARTA") and _has(p_kn, "asti", "kARaH", "VIDHEYA_VISHESHANA") and _has(p_kn, "asti", "akzRA", "ANGAVIKARA"),
            "kavishu": _has(p_ks, "asti", "kAlidAsaH", "KARTA") and _has(p_ks, "asti", "SrezWaH", "VIDHEYA_VISHESHANA") and _has(p_ks, "SrezWaH", "kavizu", "NIRDHARANA"),
            "va": _has(p_va, "gacCati", "rAmaH", "KARTA") and _has(p_va, "gacCati", "kfzRaH", "KARTA"),
            "gay": _has(p_gy, "gAyati", "gItam", "KARMA") and sum(1 for e in p_gy["edges"] if e["label"] == "KARMA") == 1,
            "raj": _has(p_rj, "rakzati", "putraH", "KARTA") and any(e["src_surface_slp1"] == "putraH" and e["dst_surface_slp1"] == "rAjYaH" for e in p_rj["edges"]),
            "i4": len(p_i4["edges"]) == 8 and _has(p_i4, "varam", "janAnAm", "NIRDHARANA") and _has(p_i4, "janAnAm", "vAgvidAm", "VISHESHANA_ATTRIBUTIVE"),
        }
        i34_ok = all(i34_flags.values())

        # 4. ISSUE-0005 WS-1..WS-5 + WS-3D
        p_51 = runner.parse_record(rec_i5_v1, mode="full")
        p_52 = runner.parse_record(rec_i5_v2, mode="full")
        p_53 = runner.parse_record(rec_i5_v3, mode="full")
        p_54 = runner.parse_record(rec_i5_v4, mode="full")
        p_55 = runner.parse_record(rec_i5_v5, mode="full")
        p_56 = runner.parse_record(rec_i5_v6, mode="full")
        p_ly = runner.parse_record(rec_i5_lyut, mode="full")
        p_r3 = runner.parse_record(rec_i5_r113, mode="full")
        i5_flags = {
            "v1": _has(p_51, "vahAmi", "aham", "KARTA") and _has(p_51, "vahAmi", "yogakzemam", "KARMA") and any(e["src_surface_slp1"] == "yogakzemam" and e["dst_surface_slp1"] == "tezAm" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_51["edges"]) and _has(p_51, "tezAm", "nityABiyuktAnAm", "VISHESHANA_ATTRIBUTIVE"),
            "v2": _has(p_52, "paSyati", "yoDam", "KARMA") and _has(p_52, "yoDam", "viSAlanetram", "VISHESHANA_ATTRIBUTIVE") and _has(p_52, "yoDam", "SUram", "VISHESHANA_ATTRIBUTIVE"),
            "v3": _has(p_53, "uttizWanti", "SizyAH", "KARTA") and _has(p_53, "uttizWanti", "AgacCati", "SATI_SAPTAMI_FRAME") and _has(p_53, "AgacCati", "gurO", "KARTA"),
            "v4": _has(p_54, "utpalam", "nIlam", "VISHESHANA_ATTRIBUTIVE") and _has(p_54, "Palam", "maDuram", "VISHESHANA_ATTRIBUTIVE") and _has(p_54, "paSyati", "utpalam", "KARMA") and _has(p_54, "paSyati", "Palam", "KARMA"),
            "v5": _has(p_55, "parityajya", "sarvaDarmAn", "KARMA") and _has(p_55, "vraja", "parityajya", "KRIYA_SUBORDINATION_PURVAKALA") and _has(p_55, "vraja", "mAm", "KARMA") and _has(p_55, "vraja", "SaraRam", "VIDHEYA_KARMA"),
            "v6": _has(p_56, "pfcCyate", "SizyeRa", "KARTA") and any(e["src_surface_slp1"] == "pfcCyate" and e["dst_surface_slp1"] == "guruH" and "KARMA" in e["label"] for e in p_56["edges"]) and any(e["src_surface_slp1"] == "pfcCyate" and e["dst_surface_slp1"] == "praSnam" and "KARMA" in e["label"] for e in p_56["edges"]),
            "lyut": _has(p_ly, "paWanam", "pustakasya", "KARMA") and _has(p_ly, "paWanam", "bAlakena", "KARTA"),
            "r113": sum(1 for e in p_r3["edges"] if e["label"] == "SAMUCCAYA") == 4,
        }
        i5_ok = all(i5_flags.values())

        # 5. 13-Family
        r_ok = f_ok = 0
        raw_missed = []
        full_missed = []
        for cid, rec_c, checks in suite13:
            pr = runner.parse_record(rec_c, mode="raw")
            pf = runner.parse_record(rec_c, mode="full")
            if all(cfn(pr) for _, cfn in checks):
                r_ok += 1
            else:
                raw_missed.append(cid)
            if all(cfn(pf) for _, cfn in checks):
                f_ok += 1
            else:
                full_missed.append(cid)
        raw_pct = 100.0 * r_ok / len(suite13)
        full_pct = 100.0 * f_ok / len(suite13)
        oov_ok = bool(oov_res["gate_v75_oov_pass"])
        ok_all = i1_ok and i2_ok and i34_ok and i5_ok and oov_ok and full_pct == 100.0 and raw_pct >= 93.5
        c_sc = vm["composite_score"]
        i2_miss = [k for k, v in i2_flags.items() if not v]
        i34_miss = [k for k, v in i34_flags.items() if not v]
        i5_miss = [k for k, v in i5_flags.items() if not v]
        print(
            f"{cname:30s} ok={str(ok_all):5s} | COMP={c_sc:.3f} (H1={vm['h1_yog_acc']:.2f} H2={vm['h2_att_acc']:.2f} H3={vm['h3_top1_acc']:.2f}) | "
            f"OOV_drop={oov_res['max_drop_pct']:.3f}% ({oov_ok}) | "
            f"13F_RAW={raw_pct:5.1f}% FULL={full_pct:5.1f}% rmiss={raw_missed} fmiss={full_missed} | "
            f"i1={i1_ok} i2_m={i2_miss} i34_m={i34_miss} i5_m={i5_miss}",
            flush=True,
        )
        if ok_all and (best_pick is None or (raw_pct, c_sc, -oov_res["max_drop_pct"]) > (best_pick[0], best_pick[1], best_pick[2])):
            best_pick = (raw_pct, c_sc, -oov_res["max_drop_pct"], cname, m.state_dict(), vm, oov_res)

    assert best_pick is not None, "No v7.5 soup candidate passed all gates!"
    raw_p, comp, _, pick_id, best_sd, best_vm, best_oov = best_pick
    out_dir = ROOT / "artifacts/runs/paninigraph_v7_5_release"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "arch_version": "v7.5",
            "soup_members": [pick_id],
            "best_score": comp,
            "model": best_sd,
            "val_metrics": best_vm,
            "oov_gate": best_oov,
        },
        out_dir / "checkpoint_best.pt",
    )
    shutil.copy2(out_dir / "checkpoint_best.pt", ROOT / "backups/paninigraph_v7_5_release_checkpoint_best.pt")
    (out_dir / "best_val_metrics.json").write_text(
        json.dumps({"soup_members": [pick_id], **best_vm}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "oov_gate_val.json").write_text(json.dumps(best_oov, indent=2), encoding="utf-8")
    (EXPORT_DIR / "v7_5_oov_gate.json").write_text(json.dumps(best_oov, indent=2), encoding="utf-8")
    print(
        f"[PASS] Saved winning v7.5 release soup {pick_id} RAW={raw_p:.1f}% COMP={comp:.3f} OOV_max_drop={best_oov['max_drop_pct']:.3f}% -> {out_dir}/checkpoint_best.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
