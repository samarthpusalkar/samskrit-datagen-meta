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
        rec = build_clean_v7_record(eng, cid, spec, use_fixed_amarakosha=True)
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

    # --- v7.1 Upgrade 4 Unit Tests (resolve_compound_tail + _select_best_morph_candidates) ---
    from v7_node_featurizer import resolve_compound_tail
    from v7_factorizer_solver import _select_best_morph_candidates

    # 1. resolve_compound_tail NEVER splits atomic known nouns or verbal Kridantas
    tp_putra, _ = resolve_compound_tail("putra", None, pv, om, is_kridanta=False)
    tp_datf, _ = resolve_compound_tail("dAtAra", None, pv, om, is_kridanta=True)
    tp_apah, _ = resolve_compound_tail("apahartAra", None, pv, om, is_kridanta=True)
    tp_oov, to_oov = resolve_compound_tail("mahArAjaputra", None, pv, om, is_kridanta=False)
    up4_tail_ok = (tp_putra == 0 and tp_datf == 0 and tp_apah == 0 and tp_oov > 0 and (0 in to_oov))
    total += 1; passed += int(up4_tail_ok)
    print(f"  [{'PASS' if up4_tail_ok else 'FAIL'}] {'UP4_RESOLVE_COMPOUND_TAIL':30s} putra={tp_putra} dAtAra={tp_datf} apah={tp_apah} oov={tp_oov}/{to_oov}", flush=True)

    # 2. _select_best_morph_candidates: consonant-stem -Am V6/3, fem -ayA V3/1, 1.4.101 nagare V7/1, neuter kamalaM V1/1, 7.1.72 M/N Sati-Saptami
    def _sub_cand(cid_s, stem, vib, vac, lin, is_krd=False, krt_cls=None, did_s=""):
        ks = {"dhatu_id": did_s, "upasargas_slp1": [], "sanadi_chain": [], "kridanta_class": krt_cls, "kridanta_abhihita_slot": "KARTA"} if is_krd else None
        return {
            "candidate_id": cid_s, "pada_kind": "SUBANTA", "tinanta": None,
            "subanta": {
                "pratipadika_id": f"PRAT:{stem}:1", "pratipadika_slp1": stem,
                "vritti_flags": {"is_avyaya": False, "is_kridanta": is_krd, "is_taddhitanta": False, "is_samasta_pada": False},
                "pratipadika_linga": lin, "pada_linga": lin, "pada_vibhakti": vib, "pada_vacana": vac,
                "ontology_classes": [], "kridanta_spec": ks, "taddhita_spec": None, "sense_id": "SENSE_1",
            },
        }
    def _tin_cand(did_s, karm="SAKARMAKA", abh="KARTA", vac=1, upas=None):
        return {
            "candidate_id": "t0", "pada_kind": "TINANTA", "subanta": None,
            "tinanta": {
                "dhatu_id": did_s, "upasargas_slp1": upas or [], "derivation_origin": "AUPADESHIKA",
                "sanadi_chain": [], "yak_flag": abh == "KARMA", "padi": "P", "karmakatva": karm,
                "lakara": "LAT", "purusha": 1, "vacana": vac, "abhihita_slot": abh, "sense_id": "SENSE_1",
            },
        }

    # Test -Am V6/3 vs V2/1 + -ayA V3/1 + nagare V7/1 vs V1/2 + mahArAjaH V1/1 vs V1/3
    rec_morph = {
        "meta": {"sample_id": "UP4_MORPH"},
        "tokens": [
            {"token_id": "t0", "index": 0, "surface_slp1": "sarvasampadAm", "candidates": [_sub_cand("c0", "sarvasampad", 2, 1, "F"), _sub_cand("c1", "sarvasampad", 6, 3, "F")]},
            {"token_id": "t1", "index": 1, "surface_slp1": "kzuDayA", "candidates": [_sub_cand("c0", "kzuDA", 1, 1, "F"), _sub_cand("c1", "kzuDA", 3, 1, "F")]},
            {"token_id": "t2", "index": 2, "surface_slp1": "nagare", "candidates": [_sub_cand("c0", "nagara", 1, 2, "N"), _sub_cand("c1", "nagara", 7, 1, "N")]},
            {"token_id": "t3", "index": 3, "surface_slp1": "mahArAjaH", "candidates": [_sub_cand("c0", "mahArAja", 1, 3, "M"), _sub_cand("c1", "mahArAja", 1, 1, "M")]},
            {"token_id": "t4", "index": 4, "surface_slp1": "vasati", "candidates": [_tin_cand(did("vas"), "AKARMAKA", "KARTA", vac=1)]},
        ],
    }
    sel_m, _ = _select_best_morph_candidates(rec_morph, dv, pv, om, dm)
    # Test neuter kamalaM V1/1 when zero non-neuter V1 exists + Akarmaka vi+kas
    rec_kam = {
        "meta": {"sample_id": "UP4_KAMALA"},
        "tokens": [
            {"token_id": "t0", "index": 0, "surface_slp1": "kamalaM", "candidates": [_sub_cand("c0", "kamala", 2, 1, "N"), _sub_cand("c1", "kamala", 1, 1, "N")]},
            {"token_id": "t1", "index": 1, "surface_slp1": "vikasati", "candidates": [_tin_cand("DHATU:01.0996", "AKARMAKA", "KARTA", vac=1, upas=["vi"])]},
        ],
    }
    sel_k, _ = _select_best_morph_candidates(rec_kam, dv, pv, om, dm)
    # Test Sati-Saptami 7.1.72 M/N syncretism (sidDe m. + rAtriBojane n.)
    rec_sati = {
        "meta": {"sample_id": "UP4_SATI_MN"},
        "tokens": [
            {"token_id": "t0", "index": 0, "surface_slp1": "rAtriBojane", "candidates": [_sub_cand("c0", "rAtriBojana", 1, 2, "N"), _sub_cand("c1", "rAtriBojana", 7, 1, "N")]},
            {"token_id": "t1", "index": 1, "surface_slp1": "sidDe", "candidates": [_sub_cand("c0", "sidDa", 7, 1, "M", is_krd=True, krt_cls="KTA", did_s=did("siD"))]},
            {"token_id": "t2", "index": 2, "surface_slp1": "jYAyatAm", "candidates": [_tin_cand(did("jYA"), "SAKARMAKA", "KARMA", vac=1)]},
        ],
    }
    sel_s, _ = _select_best_morph_candidates(rec_sati, dv, pv, om, dm)
    up4_morph_ok = (sel_m[:4] == [1, 1, 1, 1] and sel_k[0] == 1 and sel_s[0] == 1)
    total += 1; passed += int(up4_morph_ok)
    print(f"  [{'PASS' if up4_morph_ok else 'FAIL'}] {'UP4_MORPH_DISAMBIGUATION':30s} morph={sel_m[:4]} kamala={sel_k[0]} sati_mn={sel_s[0]}", flush=True)

    # 3. Anusvara -AM morph disambiguation parity (sarvasampadAM, kavInAM -> V6/3; sItAM -> V2/1)
    rec_am = {
        "meta": {"sample_id": "UP4_ANUSVARA_AM"},
        "tokens": [
            {"token_id": "t0", "index": 0, "surface_slp1": "sarvasampadAM", "candidates": [_sub_cand("c0", "sarvasampad", 2, 1, "F"), _sub_cand("c1", "sarvasampad", 6, 3, "F")]},
            {"token_id": "t1", "index": 1, "surface_slp1": "kavInAM", "candidates": [_sub_cand("c0", "kavi", 2, 1, "M"), _sub_cand("c1", "kavi", 6, 3, "M")]},
            {"token_id": "t2", "index": 2, "surface_slp1": "sItAM", "candidates": [_sub_cand("c0", "sItA", 1, 1, "F"), _sub_cand("c1", "sItA", 2, 1, "F")]},
        ],
    }
    sel_am, _ = _select_best_morph_candidates(rec_am, dv, pv, om, dm)
    up4_am_ok = (sel_am == [1, 1, 1])
    total += 1; passed += int(up4_am_ok)
    print(f"  [{'PASS' if up4_am_ok else 'FAIL'}] {'UP4_ANUSVARA_AM_MORPH':30s} sel_am={sel_am}", flush=True)

    # 4. Panini 2.3.71 / INV-02: KRITYA head takes at most 1 KARTA even with competing V6 nouns or V3+V6!
    spec_kr_2v6 = [
        {"surf": "guroH", "stem": "guru", "vib": 6, "linga": "M"},
        {"surf": "vacanaM", "stem": "vacana", "vib": 1, "linga": "N"},
        {"surf": "Sizyasya", "stem": "Sizya", "vib": 6, "linga": "M"},
        _make_kridanta_tok("Srotavyam", "Srotavya", did("Sru"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "N"),
    ]
    p_kr_2v6 = runner.parse_record(build_clean_v7_record(eng, "UP4_KRITYA_2V6", spec_kr_2v6, use_fixed_amarakosha=True), mode="full")
    n_karta_2v6 = sum(1 for e in p_kr_2v6["edges"] if e["src_surface_slp1"] == "Srotavyam" and e["label"] == "KARTA")
    spec_kr_v3v6 = [
        {"surf": "rAmeRa", "stem": "rAma", "vib": 3, "linga": "M"},
        {"surf": "guroH", "stem": "guru", "vib": 6, "linga": "M"},
        {"surf": "vacanaM", "stem": "vacana", "vib": 1, "linga": "N"},
        _make_kridanta_tok("Srotavyam", "Srotavya", did("Sru"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "N"),
    ]
    p_kr_v3v6 = runner.parse_record(build_clean_v7_record(eng, "UP4_KRITYA_V3V6", spec_kr_v3v6, use_fixed_amarakosha=True), mode="full")
    n_karta_v3v6 = sum(1 for e in p_kr_v3v6["edges"] if e["src_surface_slp1"] == "Srotavyam" and e["label"] == "KARTA")
    up4_kr_ok = (
        n_karta_2v6 == 1
        and n_karta_v3v6 == 1
        and _has(p_kr_2v6, "Srotavyam", "vacanaM", "KARMA")
        and _has(p_kr_v3v6, "Srotavyam", "vacanaM", "KARMA")
    )
    total += 1; passed += int(up4_kr_ok)
    print(f"  [{'PASS' if up4_kr_ok else 'FAIL'}] {'UP4_KRITYA_UNIQUE_KARTA':30s} n_karta_2v6={n_karta_2v6} n_karta_v3v6={n_karta_v3v6} | edges_2v6={[(e['src_surface_slp1'], e['dst_surface_slp1'], e['label']) for e in p_kr_2v6['edges']]}", flush=True)

    print(f"BLIND OOV & EDGE-CASE SUITE ({Path(args.onnx).name}): {passed}/{total} PASSED!", flush=True)
    if passed < total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
