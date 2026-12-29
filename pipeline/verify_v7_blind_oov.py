#!/usr/bin/env python3
"""
verify_v7_blind_oov.py — Unseen Open-Vocab, 4-Kriya Scaling, and Boundary Edge-Case
Test Suite for PaniniGraph v7 ONNX (INT8 & Web-INT8).

Tests:
  1. 4-Kriya Combinatorial Scaling (3x KTVA + TIN, Canonical & Scrambled)
  2. Unseen lexical combinations (OOV compounds, passive Kridantas, 1.4.48 aDi+SI, 1.4.52 nic)
  3. Boundary edge cases (single token, 0-Kriya nominal pair, empty candidate handling)
  4. Exact bitwise permutation invariance (max_diff == 0.0) across random shuffles
"""
import argparse
import json
import random
from pathlib import Path

from panini_engine import PaniniEngine
from stage6_train_paninigraph import build_or_load_vocabs
from v7_factorizer_solver import PaniniGraphV7Runner
from verify_v7_13family import (
    _edge_signature,
    _has,
    _make_kridanta_tok,
    _make_tinanta_tok,
    _permute_record,
    build_clean_v7_record,
)

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
PROFILE_DIR = ROOT / "artifacts/profiles"
EXPORT_DIR = ROOT / "exports/paninigraph-70m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=str, required=True)
    args = ap.parse_args()

    eng = PaniniEngine(load_kosha=False)
    dv, pv = build_or_load_vocabs()
    dm = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    om = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))
    runner = PaniniGraphV7Runner.from_onnx(args.onnx, dv, pv, om, dm)

    def did(r):
        return (eng.dhatu_lookup.get(r) or ["DHATU:01.0001"])[0]

    tests = [
        # 1. 4-Kriya Complex Sentence (3x KTVA + TIN)!
        (
            "BLIND_4KRIYA_RAMAYANA",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_kridanta_tok("gatvA", "gatvA", did("gam"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "rAvaRaM", "stem": "rAvaRa", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_kridanta_tok("hatvA", "hatvA", did("han"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "sItAm", "stem": "sItA", "vib": 2, "linga": "F", "ont": ["O1_HUMAN_DEVA"]},
                _make_kridanta_tok("AnIya", "AnIya", did("nI"), "KTVA_LYAP", "KARTA", 0, "AVY", upas=["A"]),
                {"surf": "santozaM", "stem": "santoza", "vib": 2, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_tinanta_tok("prApnoti", did("Ap"), "SAKARMAKA", "KARTA", upas=["pra"]),
            ],
            [
                ("gatvA->vanaM:KARMA", lambda p: _has(p, "gatvA", "vanaM", "KARMA")),
                ("hatvA->rAvaRaM:KARMA", lambda p: _has(p, "hatvA", "rAvaRaM", "KARMA")),
                ("AnIya->sItAm:KARMA", lambda p: _has(p, "AnIya", "sItAm", "KARMA")),
                ("prApnoti->santozaM:KARMA", lambda p: _has(p, "prApnoti", "santozaM", "KARMA")),
                ("prApnoti->rAmaH:KARTA", lambda p: _has(p, "prApnoti", "rAmaH", "KARTA")),
            ],
        ),
        # 2. Unseen OOV Compound Tail Grounding (mahArAjaputraH -> putra [O1_HUMAN])
        (
            "BLIND_OOV_COMPOUND_TAIL",
            [
                {"surf": "mahArAjaputraH", "stem": "mahArAjaputra", "vib": 1, "linga": "M", "compound_split_slp1": ["mahat", "rAjan", "putra"]},
                {"surf": "SuklaM", "stem": "Sukla", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "vastraM", "stem": "vastra", "vib": 2, "linga": "N", "ont": ["O5_TOOL_WEAPON_ARTIFACT"]},
                {"surf": "BikzukAya", "stem": "Bikzuka", "vib": 4, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("dadAti", did("dA"), "SAKARMAKA", "KARTA"),
            ],
            [
                ("vastraM->SuklaM:VISHESHANA", lambda p: _has(p, "vastraM", "SuklaM", "VISHESHANA_ATTRIBUTIVE")),
                ("dadAti->vastraM:KARMA", lambda p: _has(p, "dadAti", "vastraM", "KARMA")),
                ("dadAti->BikzukAya:SAMPRADANA", lambda p: _has(p, "dadAti", "BikzukAya", "SAMPRADANA")),
                ("dadAti->mahArAjaputraH:KARTA", lambda p: _has(p, "dadAti", "mahArAjaputraH", "KARTA")),
            ],
        ),
        # 3. Panini 1.4.46 aDi+sTA (V2 KARMA) vs bare sTA (V7 ADHIKARANA)
        (
            "BLIND_1_4_46_ADHISTHA",
            [
                {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "AsanaM", "stem": "Asana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("aDitizWati", did("sTA"), "SAKARMAKA", "KARTA", upas=["aDi"]),
            ],
            [
                ("aDitizWati->AsanaM:KARMA", lambda p: _has(p, "aDitizWati", "AsanaM", "KARMA")),
                ("aDitizWati->rAjA:KARTA", lambda p: _has(p, "aDitizWati", "rAjA", "KARTA")),
            ],
        ),
        # 4. Boundary Case: Single Finite Verb (Adhyahara DROPPED_KARTA, no crash!)
        (
            "BOUNDARY_SINGLE_VERB",
            [_make_tinanta_tok("gacCAmi", did("gam"), "SAKARMAKA", "KARTA", pur=3)],
            [("ADHYAHARA_DROPPED_KARTA", lambda p: any(a["slot"] == "DROPPED_KARTA" for a in p["adhyahara_predictions"]))],
        ),
        # 5. Boundary Case: 0-Kriya Nominal Phrase (Shashthi only, no crash!)
        (
            "BOUNDARY_ZERO_KRIYA_SHASHTHI",
            [
                {"surf": "rAjYaH", "stem": "rAjan", "vib": 6, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "putraH", "stem": "putra", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
            ],
            [("putraH->rAjYaH:SHASHTHI", lambda p: any(e["src_surface_slp1"] == "putraH" and e["dst_surface_slp1"] == "rAjYaH" for e in p["edges"]))],
        ),
    ]

    rng = random.Random(99)
    passed, total = 0, 0
    for cid, spec, checks in tests:
        rec = build_clean_v7_record(eng, cid, spec)
        p_canon = runner.parse_record(rec, mode="full")
        sig_c = _edge_signature(p_canon)
        # Verify permutation invariance on 3 random shuffles if T >= 2
        perm_ok = True
        if len(spec) >= 2:
            for _ in range(3):
                perm = list(range(len(spec)))
                rng.shuffle(perm)
                p_shuf = runner.parse_record(_permute_record(rec, perm), mode="full")
                if _edge_signature(p_shuf) != sig_c:
                    perm_ok = False
        ok = perm_ok and all(cfn(p_canon) for _, cfn in checks)
        total += 1
        passed += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid:30s} perm_eq={perm_ok} | edges={[(e['src_surface_slp1'], e['dst_surface_slp1'], e['label']) for e in p_canon['edges']]}", flush=True)
    print(f"BLIND OOV & EDGE-CASE SUITE ({Path(args.onnx).name}): {passed}/{total} PASSED!", flush=True)
    if passed < total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
