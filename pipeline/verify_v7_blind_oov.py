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

    # --- v7.2 GAP A / B / C VERIFICATION SUITE (ZERO ORACLE ONTOLOGY, 0 CYCLES, PERM INVARIANT!) ---
    def _has_in(edges_list, src_s, dst_s, label=None):
        for e in edges_list:
            if e["src_surface_slp1"] == src_s and e["dst_surface_slp1"] == dst_s:
                if label is None or e["label"] == label:
                    return True
        return False

    def _run_v72_case(cid_s, spec_s, check_fn, mode_use="full", shared_dag_use=False):
        rec_s = build_clean_v7_record(eng, cid_s, spec_s, use_fixed_amarakosha=True)
        p_c = runner.parse_record(rec_s, mode=mode_use, shared_dag=shared_dag_use)
        sig_p = _edge_signature(p_c)
        sig_d = tuple(sorted((e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in p_c["dag_edges"]))
        perm_eq = True
        for _ in range(3):
            perm_i = list(range(len(spec_s)))
            rng.shuffle(perm_i)
            p_sh = runner.parse_record(_permute_record(rec_s, perm_i), mode=mode_use, shared_dag=shared_dag_use)
            sig_p_sh = _edge_signature(p_sh)
            sig_d_sh = tuple(sorted((e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in p_sh["dag_edges"]))
            if sig_p_sh != sig_p or sig_d_sh != sig_d or not p_sh["v7_meta"]["dag_is_acyclic"]:
                perm_eq = False
        ok_c = perm_eq and bool(p_c["v7_meta"]["dag_is_acyclic"]) and bool(check_fn(p_c))
        print(
            f"  [{'PASS' if ok_c else 'FAIL'}] {cid_s:30s} perm_eq={perm_eq} acyclic={p_c['v7_meta']['dag_is_acyclic']} "
            f"| primary={[(e['src_surface_slp1'], e['dst_surface_slp1'], e['label']) for e in p_c['primary_edges']]} "
            f"| shared={[(e['src_surface_slp1'], e['dst_surface_slp1'], e['label'], e.get('panini_rule')) for e in p_c['shared_edges']]}",
            flush=True,
        )
        return ok_c

    # Gap A.1: Bhaja Govindam (sannihite as V7/1 M TRI attributive Visheshana of kAle, NOT rakzati->ADHIKARANA!)
    spec_gap_a1 = [
        _make_kridanta_tok("samprApte", "samprApta", did("Ap"), "KTA", "KARTA", 7, "M", upas=["sam", "pra"]),
        {"surf": "sannihite", "stem": "sannihita", "vib": 7, "linga": "M", "linga_base": "TRI"},
        {"surf": "kAle", "stem": "kAla", "vib": 7, "linga": "M"},
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ]
    ok_a1 = _run_v72_case(
        "V72_GAP_A_BHAJA_GOVINDAM_ADJ", spec_gap_a1,
        lambda p: (
            _has(p, "kAle", "sannihite", "VISHESHANA_ATTRIBUTIVE")
            and _has(p, "samprApte", "kAle", "KARTA")
            and _has(p, "rakzati", "samprApte", "SATI_SAPTAMI_FRAME")
            and not _has(p, "rakzati", "sannihite", "ADHIKARANA_AUPASHLESHIKA")
        ),
    )
    total += 1; passed += int(ok_a1)

    # Gap A.2 + Gap B.2: Multi-Sati-Saptami (samprApte + sannihite both V7 KTA) -> Stage 5 2.3.37 shared kAle!
    spec_gap_a2 = [
        _make_kridanta_tok("samprApte", "samprApta", did("Ap"), "KTA", "KARTA", 7, "M", upas=["sam", "pra"]),
        _make_kridanta_tok("sannihite", "sannihita", did("DA"), "KTA", "KARMA", 7, "M", upas=["sam", "ni"]),
        {"surf": "kAle", "stem": "kAla", "vib": 7, "linga": "M"},
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ]
    ok_a2 = _run_v72_case(
        "V72_GAP_A_B_MULTI_SATI_DAG", spec_gap_a2,
        lambda p: (
            _has_in(p["dag_edges"], "samprApte", "kAle", "KARTA")
            and _has_in(p["dag_edges"], "sannihite", "kAle", "KARMA")
            and _has_in(p["dag_edges"], "rakzati", "samprApte", "SATI_SAPTAMI_FRAME")
            and _has_in(p["dag_edges"], "rakzati", "sannihite", "SATI_SAPTAMI_FRAME")
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_a2)

    # Gap B.1 + B.3 (Positive): saH pustakaM krItvA paWati -> Stage 5 shares KARTA (3.4.21) & KARMA (P>=0.70)!
    spec_gap_b1 = [
        {"surf": "saH", "stem": "tad", "vib": 1, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 2, "linga": "N"},
        _make_kridanta_tok("krItvA", "krItvA", did("krI"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
    ]
    ok_b1 = _run_v72_case(
        "V72_GAP_B_SHARED_KARMA_POS", spec_gap_b1,
        lambda p: (
            _has_in(p["dag_edges"], "paWati", "saH", "KARTA")
            and _has_in(p["dag_edges"], "krItvA", "saH", "KARTA")
            and _has_in(p["dag_edges"], "krItvA", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "paWati", "pustakaM", "KARMA")
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_b1)

    # Gap B.3 (Coordinated Positive): CAtraH pustakaM paWati liKati ca -> shared KARTA & KARMA!
    spec_gap_b2 = [
        {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 2, "linga": "N"},
        _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
        _make_tinanta_tok("liKati", did("liK"), "SAKARMAKA", "KARTA"),
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
    ]
    ok_b2 = _run_v72_case(
        "V72_GAP_B_COORD_SHARED_DAG", spec_gap_b2,
        lambda p: (
            _has_in(p["dag_edges"], "paWati", "CAtraH", "KARTA")
            and _has_in(p["dag_edges"], "liKati", "CAtraH", "KARTA")
            and _has_in(p["dag_edges"], "paWati", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "liKati", "pustakaM", "KARMA")
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_b2)

    # Gap B.3 (Negative Non-Sharing): bAlakaH BojanaM kftvA gacCati -> shares KARTA, REJECTS gacCati->BojanaM!
    spec_gap_b3 = [
        {"surf": "bAlakaH", "stem": "bAlaka", "vib": 1, "linga": "M"},
        {"surf": "BojanaM", "stem": "Bojana", "vib": 2, "linga": "N"},
        _make_kridanta_tok("kftvA", "kftvA", did("kf"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
    ]
    ok_b3 = _run_v72_case(
        "V72_GAP_B_SHARED_KARMA_NEG", spec_gap_b3,
        lambda p: (
            _has_in(p["dag_edges"], "gacCati", "bAlakaH", "KARTA")
            and _has_in(p["dag_edges"], "kftvA", "bAlakaH", "KARTA")
            and _has_in(p["dag_edges"], "kftvA", "BojanaM", "KARMA")
            and not _has_in(p["dag_edges"], "gacCati", "BojanaM", "KARMA")
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_b3)

    # Gap C.1: 4-Kriya N02 (nfpaH SatrUn jitvA rAjyam prApya prajAH pAlayitum nagaram praviSati)
    spec_gap_c1 = [
        {"surf": "nfpaH", "stem": "nfpa", "vib": 1, "linga": "M"},
        {"surf": "SatrUn", "stem": "Satru", "vib": 2, "linga": "M", "vac": 3},
        _make_kridanta_tok("jitvA", "jitvA", did("ji"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        {"surf": "rAjyam", "stem": "rAjya", "vib": 2, "linga": "N"},
        _make_kridanta_tok("prApya", "prApya", did("Ap"), "KTVA_LYAP", "KARTA", 0, "AVY", upas=["pra"]),
        {"surf": "prajAH", "stem": "prajA", "vib": 2, "linga": "F", "vac": 3},
        _make_kridanta_tok("pAlayitum", "pAlayitum", did("pAl"), "TUMUN", "KARTA", 0, "AVY"),
        {"surf": "nagaram", "stem": "nagara", "vib": 2, "linga": "N"},
        _make_tinanta_tok("praviSati", did("viS"), "SAKARMAKA", "KARTA", upas=["pra"]),
    ]
    ok_c1 = _run_v72_case(
        "V72_GAP_C1_N02_4KRIYA", spec_gap_c1,
        lambda p: (
            _has(p, "jitvA", "SatrUn", "KARMA")
            and _has(p, "prApya", "rAjyam", "KARMA")
            and _has(p, "pAlayitum", "prajAH", "KARMA")
            and _has(p, "praviSati", "nagaram", "KARMA")
            and _has(p, "praviSati", "nfpaH", "KARTA")
            and _has_in(p["dag_edges"], "jitvA", "nfpaH", "KARTA")
            and _has_in(p["dag_edges"], "prApya", "nfpaH", "KARTA")
            and _has_in(p["dag_edges"], "pAlayitum", "nfpaH", "KARTA")
        ),
    )
    total += 1; passed += int(ok_c1)

    # Gap C.2: BikzukaH pAdena KaYjaH asti (BOTH RAW and FULL must predict BikzukaH=KARTA, KaYjaH=VIDHEYA, pAdena=ANGAVIKARA!)
    spec_gap_c2 = [
        {"surf": "BikzukaH", "stem": "Bikzuka", "vib": 1, "linga": "M"},
        {"surf": "pAdena", "stem": "pAda", "vib": 3, "linga": "M"},
        {"surf": "KaYjaH", "stem": "KaYja", "vib": 1, "linga": "M", "linga_base": "TRI"},
        _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
    ]
    rec_c2 = build_clean_v7_record(eng, "V72_GAP_C2_BHIKSHUKA", spec_gap_c2, use_fixed_amarakosha=True)
    p_c2_raw = runner.parse_record(rec_c2, mode="raw")
    ok_c2 = _run_v72_case(
        "V72_GAP_C2_BHIKSHUKA_COPULA", spec_gap_c2,
        lambda p: (
            _has(p, "asti", "BikzukaH", "KARTA")
            and _has(p, "asti", "KaYjaH", "VIDHEYA_VISHESHANA")
            and _has(p, "asti", "pAdena", "ANGAVIKARA")
            and _has(p_c2_raw, "asti", "BikzukaH", "KARTA")
            and _has(p_c2_raw, "asti", "KaYjaH", "VIDHEYA_VISHESHANA")
            and _has(p_c2_raw, "asti", "pAdena", "ANGAVIKARA")
        ),
    )
    total += 1; passed += int(ok_c2)

    # Gap B/C Adversarial 1: COORD_SHARED_KARTA rejects 1st-person mismatch (paWAmi rAmaH ca gacCati) & preserves DROPPED_KARTA!
    spec_adv_coord_per = [
        _make_tinanta_tok("paWAmi", did("paW"), "SAKARMAKA", "KARTA", pur=3, vac=1),
        {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "vac": 1},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA", pur=1, vac=1),
    ]
    ok_adv1 = _run_v72_case(
        "V72_ADV_COORD_DIFF_PERSON", spec_adv_coord_per,
        lambda p: (
            _has_in(p["dag_edges"], "gacCati", "rAmaH", "KARTA")
            and not _has_in(p["dag_edges"], "paWAmi", "rAmaH", "KARTA")
            and any(a["slot"] == "DROPPED_KARTA" for a in p["adhyahara_predictions"])
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_adv1)

    # Gap B Adversarial 2: COORD_SHARED_KARTA rejects vacana mismatch (rAmaH paWati gacCanti ca)!
    spec_adv_coord_vac = [
        {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "vac": 1},
        _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA", pur=1, vac=1),
        _make_tinanta_tok("gacCanti", did("gam"), "SAKARMAKA", "KARTA", pur=1, vac=3),
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
    ]
    ok_adv2 = _run_v72_case(
        "V72_ADV_COORD_DIFF_VACANA", spec_adv_coord_vac,
        lambda p: (
            _has_in(p["dag_edges"], "paWati", "rAmaH", "KARTA")
            and not _has_in(p["dag_edges"], "gacCanti", "rAmaH", "KARTA")
        ),
        mode_use="dag",
    )
    total += 1; passed += int(ok_adv2)

    # Gap C.2 Adversarial 3: 1st-person active copula with dropped subject (`paRqitaH asmi` -> VIDHEYA + DROPPED_KARTA)
    spec_adv_cop1 = [
        {"surf": "paRqitaH", "stem": "paRqita", "vib": 1, "linga": "M", "linga_base": "TRI"},
        _make_tinanta_tok("asmi", "DHATU:02.0060", "AKARMAKA", "KARTA", pur=3),
    ]
    ok_adv3 = _run_v72_case(
        "V72_ADV_COPULA_1ST_PERSON", spec_adv_cop1,
        lambda p: (
            _has(p, "asmi", "paRqitaH", "VIDHEYA_VISHESHANA")
            and any(a["slot"] == "DROPPED_KARTA" for a in p["adhyahara_predictions"])
        ),
    )
    total += 1; passed += int(ok_adv3)

    # Head 3 Empty-Clause Adversarial 4: Akarmaka KTVA (`snAtvA`) & passive-main KTVA (`krItvA paWyate`) never steal main verb args!
    spec_adv_ak_ktva = [
        {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M"},
        _make_kridanta_tok("snAtvA", "snAtvA", did("snA"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        {"surf": "daRqena", "stem": "daRqa", "vib": 3, "linga": "M"},
        {"surf": "sarpaM", "stem": "sarpa", "vib": 2, "linga": "M"},
        _make_tinanta_tok("hanti", did("han"), "SAKARMAKA", "KARTA"),
    ]
    spec_adv_pass_ktva = [
        {"surf": "rAmeRa", "stem": "rAma", "vib": 3, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 1, "linga": "N"},
        _make_kridanta_tok("krItvA", "krItvA", did("krI"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("paWyate", did("paW"), "SAKARMAKA", "KARMA"),
    ]
    ok_adv4a = _run_v72_case(
        "V72_ADV_AKARMAKA_KTVA_H3", spec_adv_ak_ktva,
        lambda p: (
            _has(p, "hanti", "daRqena", "KARANA")
            and _has(p, "hanti", "sarpaM", "KARMA")
            and _has(p, "hanti", "rAmaH", "KARTA")
            and _has_in(p["dag_edges"], "snAtvA", "rAmaH", "KARTA")
        ),
    )
    ok_adv4b = _run_v72_case(
        "V72_ADV_PASSIVE_MAIN_KTVA_H3", spec_adv_pass_ktva,
        lambda p: (
            _has(p, "paWyate", "rAmeRa", "KARTA")
            and _has(p, "paWyate", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "krItvA", "rAmeRa", "KARTA")
        ),
    )
    total += 2; passed += int(ok_adv4a) + int(ok_adv4b)

    # --- v7.3 ISSUE-0001 VERIFICATION SUITE (Valmiki 1.1.1, OOV Multi-Epithet Star, krI Symmetry, 300 OOD DAG Acyclicity) ---
    # 1. Valmiki Ramayana 1.1.1 Canonical Unspaced (8 padas, 7 edges, 2.3.41 NIRDHARANA, RAW H1 ranking, H2 positive logits, 20-perm)
    spec_valmiki = [
        {"surf": "tapaHsvADyAyaniratam", "stem": "tapaHsvADyAyanirata", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "tapasvI", "stem": "tapasvin", "vib": 1, "linga": "M"},
        {"surf": "vAgvidAm", "stem": "vAgvid", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varam", "stem": "vara", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "nAradam", "stem": "nArada", "vib": 2, "linga": "M"},
        _make_tinanta_tok("paripapracCa", "DHATU:06.0149", "DVIKARMAKA", "KARTA", upas=["pari"]),
        {"surf": "vAlmIkiH", "stem": "vAlmIki", "vib": 1, "linga": "M"},
        {"surf": "munipuNgavam", "stem": "munipuNgava", "vib": 2, "linga": "M"},
    ]
    rec_val = build_clean_v7_record(eng, "V73_ISSUE_0001_VALMIKI", spec_valmiki, use_fixed_amarakosha=True)
    p_val_full = runner.parse_record(rec_val, mode="full")
    sig_val = _edge_signature(p_val_full)
    perm20_ok = True
    for _ in range(20):
        pi = list(range(len(spec_valmiki)))
        rng.shuffle(pi)
        p_sh = runner.parse_record(_permute_record(rec_val, pi), mode="full")
        if _edge_signature(p_sh) != sig_val:
            perm20_ok = False
    # Check exact H2 positive logits & RAW H1 KARMA ranking directly
    def _edge_obj(p_d, s, d, lb=None):
        for e in p_d["edges"]:
            if e["src_surface_slp1"] == s and e["dst_surface_slp1"] == d and (lb is None or e["label"] == lb):
                return e
        return None
    e_val_tap = _edge_obj(p_val_full, "vAlmIkiH", "tapasvI", "VISHESHANA_ATTRIBUTIVE")
    e_nar_tap = _edge_obj(p_val_full, "nAradam", "tapaHsvADyAyaniratam", "VISHESHANA_ATTRIBUTIVE")
    e_nar_var = _edge_obj(p_val_full, "nAradam", "varam", "VISHESHANA_ATTRIBUTIVE")
    e_nar_mun = _edge_obj(p_val_full, "nAradam", "munipuNgavam", "VISHESHANA_ATTRIBUTIVE")
    e_var_vag = _edge_obj(p_val_full, "varam", "vAgvidAm", "NIRDHARANA")
    e_k_nar = _edge_obj(p_val_full, "paripapracCa", "nAradam", "KARMA")
    e_k_val = _edge_obj(p_val_full, "paripapracCa", "vAlmIkiH", "KARTA")
    # Inspect RAW H1 KARMA scores for nAradam vs tapaHsvADyAyaniratam using direct neural pass
    from v7_factorizer_solver import _select_best_morph_candidates
    from v7_node_featurizer import pack_node_list_to_tensors
    from paninigraph_model import EDGE_LABEL_TO_ID
    _, rnodes_val = _select_best_morph_candidates(rec_val, dv, pv, om, dm)
    nt_val = pack_node_list_to_tensors(rnodes_val)
    import numpy as np, math as _m
    dk, da, dr = np.zeros((1, 1), dtype=np.int64), np.zeros((1, 1, 1), dtype=np.int64), np.zeros((1, 1, 1), dtype=np.int64)
    dsm, dcm = np.zeros((1, 1, 1), dtype=bool), np.zeros((1, 1), dtype=bool)
    h1_y_val, _, _, _, _ = runner._run_neural(
        nt_val, [5, 5, 5, 5], [4, 0, 3, 7], [EDGE_LABEL_TO_ID["KARMA"]] * 4,
        [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
    )
    h1_p_nar = 1.0 / (1.0 + _m.exp(-float(h1_y_val[0])))
    h1_p_tapa = 1.0 / (1.0 + _m.exp(-float(h1_y_val[1])))
    h1_p_vara = 1.0 / (1.0 + _m.exp(-float(h1_y_val[2])))
    h1_p_muni = 1.0 / (1.0 + _m.exp(-float(h1_y_val[3])))
    raw_h1_rank_ok = (float(h1_y_val[0]) > float(h1_y_val[1])) and (float(h1_y_val[0]) > float(h1_y_val[2]))
    h2_pos_ok = bool(
        e_val_tap and e_val_tap["v7_score"] > 0 and e_val_tap["rel_prob"] > 0.50
        and e_nar_tap and e_nar_tap["v7_score"] > 0 and e_nar_tap["rel_prob"] > 0.50
    )
    ok_valmiki = bool(
        perm20_ok and len(p_val_full["edges"]) == 7
        and all(x is not None for x in (e_val_tap, e_nar_tap, e_nar_var, e_nar_mun, e_var_vag, e_k_nar, e_k_val))
        and raw_h1_rank_ok and h2_pos_ok
    )
    total += 1; passed += int(ok_valmiki)
    print(
        f"  [{'PASS' if ok_valmiki else 'FAIL'}] {'V73_ISSUE_0001_VALMIKI_1_1_1':30s} perm20={perm20_ok} "
        f"RAW_H1(nArada={h1_p_nar:.3f} > tapaH..={h1_p_tapa:.3f}, vara={h1_p_vara:.3f}, muni={h1_p_muni:.3f}) "
        f"H2(vAl->tap={e_val_tap['v7_score'] if e_val_tap else None}/{e_val_tap['rel_prob'] if e_val_tap else None}, "
        f"nAr->tap={e_nar_tap['v7_score'] if e_nar_tap else None}/{e_nar_tap['rel_prob'] if e_nar_tap else None}, "
        f"nAr->var={e_nar_var['v7_score'] if e_nar_var else None}/{e_nar_var['rel_prob'] if e_nar_var else None}) "
        f"2.3.41={e_var_vag['label'] if e_var_vag else None}",
        flush=True,
    )

    # 2. Unseen Open-Vocab Multi-Epithet Star + Possessive -vin + 2.3.41 + Dvikarmaka pracC
    spec_oov_star = [
        {"surf": "yaSasvI", "stem": "yaSasvin", "vib": 1, "linga": "M"},
        {"surf": "kaviH", "stem": "kavi", "vib": 1, "linga": "M"},
        {"surf": "dvijAnAm", "stem": "dvija", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varizWam", "stem": "varizWa", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "DarmaparAyaRam", "stem": "DarmaparAyaRa", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "vasizWam", "stem": "vasizWa", "vib": 2, "linga": "M"},
        {"surf": "praSnam", "stem": "praSna", "vib": 2, "linga": "M"},
        _make_tinanta_tok("pfcCati", "DHATU:06.0149", "DVIKARMAKA", "KARTA"),
    ]
    ok_oov_star = _run_v72_case(
        "V73_OOV_MULTI_EPITHET_STAR", spec_oov_star,
        lambda p: (
            _has(p, "pfcCati", "kaviH", "KARTA")
            and _has(p, "kaviH", "yaSasvI", "VISHESHANA_ATTRIBUTIVE")
            and _has(p, "vasizWam", "varizWam", "VISHESHANA_ATTRIBUTIVE")
            and _has(p, "vasizWam", "DarmaparAyaRam", "VISHESHANA_ATTRIBUTIVE")
            and _has(p, "varizWam", "dvijAnAm", "NIRDHARANA")
            and any(e["src_surface_slp1"] == "pfcCati" and e["dst_surface_slp1"] == "vasizWam" and e["label"] in ("KARMA", "GAUNA_KARMA") for e in p["edges"])
            and any(e["src_surface_slp1"] == "pfcCati" and e["dst_surface_slp1"] == "praSnam" and e["label"] in ("KARMA", "PRADHANA_KARMA") for e in p["edges"])
        ),
    )
    total += 1; passed += int(ok_oov_star)

    # 3. Bonus v7.2 Polish: P(Yogyata(krItvA, pustakaM/granTaM/mAlAm, KARMA)) > 0.85 + 3-Verb Shared-Karma DAG
    spec_kri_3v = [
        {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M"},
        {"surf": "pustakaM", "stem": "pustaka", "vib": 2, "linga": "N"},
        _make_kridanta_tok("krItvA", "krItvA", did("krI"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_kridanta_tok("paWitvA", "paWitvA", did("paW"), "KTVA_LYAP", "KARTA", 0, "AVY"),
        _make_tinanta_tok("dadAti", did("dA"), "SAKARMAKA", "KARTA"),
    ]
    rec_kri = build_clean_v7_record(eng, "V73_KRI_3VERB_DAG", spec_kri_3v, use_fixed_amarakosha=True)
    _, rnodes_kri = _select_best_morph_candidates(rec_kri, dv, pv, om, dm)
    nt_kri = pack_node_list_to_tensors(rnodes_kri)
    h1_y_kri, _, _, _, _ = runner._run_neural(
        nt_kri, [2], [1], [EDGE_LABEL_TO_ID["KARMA"]],
        [0], [0], [np.zeros(8, dtype=np.float32)], dk, da, dr, dsm, dcm,
    )
    p_kri_pust = 1.0 / (1.0 + _m.exp(-float(h1_y_kri[0])))
    ok_kri = _run_v72_case(
        "V73_KRI_SHARED_KARMA_GT085", spec_kri_3v,
        lambda p: (
            p_kri_pust > 0.85
            and _has_in(p["dag_edges"], "krItvA", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "paWitvA", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "dadAti", "pustakaM", "KARMA")
            and _has_in(p["dag_edges"], "krItvA", "CAtraH", "KARTA")
            and _has_in(p["dag_edges"], "paWitvA", "CAtraH", "KARTA")
            and _has_in(p["dag_edges"], "dadAti", "CAtraH", "KARTA")
        ),
        mode_use="dag",
    )
    print(f"    -> P(Yogyata(krItvA, pustakaM, KARMA)) = {p_kri_pust:.4f} (gate > 0.85)", flush=True)
    total += 1; passed += int(ok_kri)

    # 4. 300-Sentence OOD DAG Acyclicity Stress Check (0/300 cycles!)
    ood_cycles = 0
    ood_checked = 0
    for sp_fn in ("ood_shloka.jsonl", "ood_shastra.jsonl"):
        sp_p = ROOT / "artifacts/datasets/splits" / sp_fn
        if not sp_p.exists():
            continue
        with open(sp_p, "r", encoding="utf-8") as f:
            for line in f:
                if ood_checked >= 300:
                    break
                if not line.strip():
                    continue
                rec_o = json.loads(line)
                p_o = runner.parse_record(rec_o, mode="dag")
                ood_checked += 1
                if not p_o["v7_meta"]["dag_is_acyclic"]:
                    ood_cycles += 1
    ok_ood_dag = (ood_checked == 300 and ood_cycles == 0)
    total += 1; passed += int(ok_ood_dag)
    print(f"  [{'PASS' if ok_ood_dag else 'FAIL'}] {'V73_OOD_300_DAG_ACYCLIC':30s} cycles={ood_cycles}/{ood_checked}", flush=True)

    # =========================================================================
    # --- v7.4 UNIFIED VERIFICATION SUITE (ISSUE-0002 + ISSUE-0003 + ISSUE-0004) ---
    # =========================================================================
    # Helper to build multi-candidate V5/V6 syncretic token for Shadow V5/V6 tests
    def _make_v56_tok(surf: str, stem: str, lg: str = "M", vac: int = 1):
        ont_s = [ONTOLOGY_LIST[i] for i in om.get(stem, [0])] if "ONTOLOGY_LIST" in globals() else []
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

    def _build_multi_cand_rec(cid_s: str, toks_raw: list) -> dict:
        out_toks = []
        for idx_t, item in enumerate(toks_raw):
            if "candidates" in item:
                out_toks.append({"token_id": f"t{idx_t}", "index": idx_t, "surface_slp1": item["surface_slp1"], "candidates": item["candidates"]})
            else:
                r1 = build_clean_v7_record(eng, f"{cid_s}_{idx_t}", [item], use_fixed_amarakosha=True)["tokens"][0]
                r1["token_id"] = f"t{idx_t}"; r1["index"] = idx_t
                out_toks.append(r1)
        return {"meta": {"sample_id": cid_s}, "tokens": out_toks}

    # ISSUE-0002.1: Agreeing V6+V6 Visheshana (`na hi suptasya siMhasya praviSanti muKe mfgAH`)
    spec_i2_lion = [
        {"surf": "na", "stem": "na", "vib": 0, "linga": "AVY"},
        {"surf": "hi", "stem": "hi", "vib": 0, "linga": "AVY"},
        {"surf": "suptasya", "stem": "supta", "vib": 6, "linga": "M", "linga_base": "TRI"},
        {"surf": "siMhasya", "stem": "siMha", "vib": 6, "linga": "M"},
        _make_tinanta_tok("praviSanti", "DHATU:06.0160", "SAKARMAKA", "KARTA", upas=["pra"], vac=3),
        {"surf": "muKe", "stem": "muKa", "vib": 7, "linga": "N"},
        {"surf": "mfgAH", "stem": "mfga", "vib": 1, "linga": "M", "vac": 3},
    ]
    ok_i2_1 = _run_v72_case(
        "V74_I2_SUPTASYA_SIMHASYA", spec_i2_lion,
        lambda p: (
            _has(p, "praviSanti", "mfgAH", "KARTA")
            and _has(p, "praviSanti", "muKe", "ADHIKARANA_AUPASHLESHIKA")
            and any(e["src_surface_slp1"] == "muKe" and e["dst_surface_slp1"] == "siMhasya" and e["label"].startswith("SHESHA_SHASHTHI") for e in p["edges"])
            and _has(p, "siMhasya", "suptasya", "VISHESHANA_ATTRIBUTIVE")
        ),
    )
    total += 1; passed += int(ok_i2_1)

    # ISSUE-0002.2: Shadow V5/V6 Syncretism (guroH vidyAM laBate vs guroH vacanaM SfRoti vs kaveH kAvyaM saBAyAM SfRoti)
    rec_v56_a = _build_multi_cand_rec("V74_I2_GUROH_LABHATE", [
        {"surf": "SizyaH", "stem": "Sizya", "vib": 1, "linga": "M"},
        _make_v56_tok("guroH", "guru", "M", 1),
        {"surf": "vidyAm", "stem": "vidyA", "vib": 2, "linga": "F"},
        _make_tinanta_tok("laBate", did("laB"), "SAKARMAKA", "KARTA"),
    ])
    p_v56_a = runner.parse_record(rec_v56_a, mode="full")
    ok_v56_a = _has(p_v56_a, "laBate", "guroH", "APADANA") and _has(p_v56_a, "laBate", "vidyAm", "KARMA") and _has(p_v56_a, "laBate", "SizyaH", "KARTA")
    print(f"  [{'PASS' if ok_v56_a else 'FAIL'}] {'V74_I2_GUROH_VIDYAM_LABHATE':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_v56_a['edges']]}", flush=True)
    total += 1; passed += int(ok_v56_a)

    rec_v56_b = _build_multi_cand_rec("V74_I2_GUROH_VACANAM", [
        {"surf": "SizyaH", "stem": "Sizya", "vib": 1, "linga": "M"},
        _make_v56_tok("guroH", "guru", "M", 1),
        {"surf": "vacanam", "stem": "vacana", "vib": 2, "linga": "N"},
        _make_tinanta_tok("SfRoti", did("Sru"), "SAKARMAKA", "KARTA"),
    ])
    p_v56_b = runner.parse_record(rec_v56_b, mode="full")
    ok_v56_b = any(e["src_surface_slp1"] == "vacanam" and e["dst_surface_slp1"] == "guroH" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_v56_b["edges"])
    print(f"  [{'PASS' if ok_v56_b else 'FAIL'}] {'V74_I2_GUROH_VACANAM_SRNOTI':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_v56_b['edges']]}", flush=True)
    total += 1; passed += int(ok_v56_b)

    rec_v56_c = _build_multi_cand_rec("V74_I2_KAVEH_KAVYAM", [
        _make_v56_tok("kaveH", "kavi", "M", 1),
        {"surf": "maDuram", "stem": "maDura", "vib": 2, "linga": "N", "linga_base": "TRI"},
        {"surf": "kAvyam", "stem": "kAvya", "vib": 2, "linga": "N"},
        {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M"},
        {"surf": "saBAyAm", "stem": "saBA", "vib": 7, "linga": "F"},
        _make_tinanta_tok("SfRoti", did("Sru"), "SAKARMAKA", "KARTA"),
    ])
    # Exact live-Vidyut parity: kAvya pratipadika_linga = N
    rec_v56_c["tokens"][2]["candidates"][0]["subanta"]["pratipadika_linga"] = "N"
    p_v56_c = runner.parse_record(rec_v56_c, mode="full")
    ok_v56_c = any(e["src_surface_slp1"] == "kAvyam" and e["dst_surface_slp1"] == "kaveH" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_v56_c["edges"]) and _has(p_v56_c, "kAvyam", "maDuram", "VISHESHANA_ATTRIBUTIVE")
    print(f"  [{'PASS' if ok_v56_c else 'FAIL'}] {'V74_I2_KAVEH_KAVYAM_SABHAYAM':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_v56_c['edges']]}", flush=True)
    total += 1; passed += int(ok_v56_c)

    # ISSUE-0002.3: Gita 4.8 Antonymous Shashthi + Non-Gita Open-Vocab Antonym Pair (zero position heuristics!)
    spec_gita48 = [
        {"surf": "paritrARAya", "stem": "paritrARa", "vib": 4, "linga": "N"},
        {"surf": "sADUnAm", "stem": "sADu", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "vinASAya", "stem": "vinASa", "vib": 4, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "duzkftAm", "stem": "duzkft", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "DarmasaMsTApanArTAya", "stem": "DarmasaMsTApanArTa", "vib": 4, "linga": "M"},
        _make_tinanta_tok("samBavAmi", "DHATU:01.0001", "AKARMAKA", "KARTA", upas=["sam"], pur=3),
        {"surf": "yuge", "stem": "yuga", "vib": 7, "linga": "N"},
    ]
    ok_gita48 = _run_v72_case(
        "V74_I2_GITA_4_8_ANTONYMY", spec_gita48,
        lambda p: (
            any(e["src_surface_slp1"] == "paritrARAya" and e["dst_surface_slp1"] == "sADUnAm" for e in p["edges"])
            and any(e["src_surface_slp1"] == "vinASAya" and e["dst_surface_slp1"] == "duzkftAm" for e in p["edges"])
        ),
    )
    total += 1; passed += int(ok_gita48)

    spec_nongita_ant = [
        {"surf": "rakzaRAya", "stem": "rakzaRa", "vib": 4, "linga": "N"},
        {"surf": "prajAnAm", "stem": "prajA", "vib": 6, "linga": "F", "vac": 3},
        {"surf": "daRqAya", "stem": "daRqa", "vib": 4, "linga": "M"},
        {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
        {"surf": "durjanAnAm", "stem": "durjana", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M"},
        _make_tinanta_tok("yatate", did("yat"), "AKARMAKA", "KARTA"),
    ]
    ok_nongita_ant = _run_v72_case(
        "V74_I2_NON_GITA_ANTONYMY", spec_nongita_ant,
        lambda p: (
            any(e["src_surface_slp1"] == "rakzaRAya" and e["dst_surface_slp1"] == "prajAnAm" for e in p["edges"])
            and any(e["src_surface_slp1"] == "daRqAya" and e["dst_surface_slp1"] == "durjanAnAm" for e in p["edges"])
        ),
    )
    total += 1; passed += int(ok_nongita_ant)

    # ISSUE-0003.1: Unpunctuated Multi-Clause (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`)
    rec_i3_vidya = build_clean_v7_record(eng, "V74_I3_VIDYA_DADATI", [
        {"surf": "vidyA", "stem": "vidyA", "vib": 1, "linga": "F"},
        _make_tinanta_tok("dadAti", "DHATU:03.0010", "SAKARMAKA", "KARTA"),
        {"surf": "vinayam", "stem": "vinaya", "vib": 2, "linga": "M"},
        {"surf": "vinayAt", "stem": "vinaya", "vib": 5, "linga": "M"},
        _make_tinanta_tok("yAti", "DHATU:02.0044", "SAKARMAKA", "KARTA"),
        {"surf": "pAtratAm", "stem": "pAtratA", "vib": 2, "linga": "F"},
    ], use_fixed_amarakosha=True)
    p_i3_v = runner.parse_record(rec_i3_vidya, mode="full")
    ok_i3_1 = (
        _has(p_i3_v, "dadAti", "vidyA", "KARTA")
        and _has(p_i3_v, "dadAti", "vinayam", "KARMA")
        and _has(p_i3_v, "yAti", "vinayAt", "APADANA")
        and _has(p_i3_v, "yAti", "pAtratAm", "KARMA")
    )
    print(f"  [{'PASS' if ok_i3_1 else 'FAIL'}] {'V74_I3_VIDYA_DADATI_MULTICLAUSE':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_i3_v['edges']]}", flush=True)
    total += 1; passed += int(ok_i3_1)

    # ISSUE-0003.2: Parallel Verbless (`alasasya kutaH vidyA avidyasya kutaH Danam`)
    rec_i3_alasa = build_clean_v7_record(eng, "V74_I3_ALASASYA_KUTAH", [
        {"surf": "alasasya", "stem": "alasa", "vib": 6, "linga": "M"},
        {"surf": "kutaH", "stem": "kutaH", "vib": 0, "linga": "AVY"},
        {"surf": "vidyA", "stem": "vidyA", "vib": 1, "linga": "F"},
        {"surf": "avidyasya", "stem": "avidya", "vib": 6, "linga": "M"},
        {"surf": "kutaH", "stem": "kutaH", "vib": 0, "linga": "AVY"},
        {"surf": "Danam", "stem": "Dana", "vib": 1, "linga": "N"},
    ], use_fixed_amarakosha=True)
    p_i3_a = runner.parse_record(rec_i3_alasa, mode="full")
    ok_i3_2 = (
        any(e["src_surface_slp1"] == "vidyA" and e["dst_surface_slp1"] == "alasasya" for e in p_i3_a["edges"])
        and any(e["src_surface_slp1"] == "Danam" and e["dst_surface_slp1"] == "avidyasya" for e in p_i3_a["edges"])
    )
    print(f"  [{'PASS' if ok_i3_2 else 'FAIL'}] {'V74_I3_ALASASYA_KUTAH_VIDYA':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_i3_a['edges']]}", flush=True)
    total += 1; passed += int(ok_i3_2)

    # ISSUE-0003.3: Correlative 2-Clause (`yadi meGaH varzati tarhi sasyaM varDate`)
    rec_i3_yadi = build_clean_v7_record(eng, "V74_I3_YADI_MEGHAH", [
        {"surf": "yadi", "stem": "yadi", "vib": 0, "linga": "AVY"},
        {"surf": "meGaH", "stem": "meGa", "vib": 1, "linga": "M"},
        _make_tinanta_tok("varzati", "DHATU:01.0803", "AKARMAKA", "KARTA"),
        {"surf": "tarhi", "stem": "tarhi", "vib": 0, "linga": "AVY"},
        {"surf": "sasyam", "stem": "sasya", "vib": 1, "linga": "N"},
        _make_tinanta_tok("varDate", "DHATU:01.0863", "AKARMAKA", "KARTA"),
    ], use_fixed_amarakosha=True)
    p_i3_y = runner.parse_record(rec_i3_yadi, mode="full")
    ok_i3_3 = _has(p_i3_y, "varzati", "meGaH", "KARTA") and _has(p_i3_y, "varDate", "sasyam", "KARTA")
    print(f"  [{'PASS' if ok_i3_3 else 'FAIL'}] {'V74_I3_YADI_MEGHAH_VARZATI':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_i3_y['edges']]}", flush=True)
    total += 1; passed += int(ok_i3_3)

    # ISSUE-0003 Sec 3 (All 4 Tier-2 Blind Holdout Findings!)
    # (3.1) Bhave Passive INV-11 (`SiSunA suKaM supyate`)
    ok_t2_1 = _run_v72_case(
        "V74_T2_BHAVE_SISUNA_SUPYATE",
        [
            {"surf": "SiSunA", "stem": "SiSu", "vib": 3, "linga": "M"},
            {"surf": "suKam", "stem": "suKa", "vib": 2, "linga": "N", "linga_base": "TRI"},
            _make_tinanta_tok("supyate", "DHATU:02.0063", "AKARMAKA", "BHAVA"),
        ],
        lambda p: (
            _has(p, "supyate", "SiSunA", "KARTA")
            and _has(p, "supyate", "suKam", "KRIYA_VISHESHANA")
            and not any(e["label"] == "KARMA" for e in p["edges"])
        ),
    )
    # (3.2a) Copula VIDHEYA (`devadattaH akzRA kARaH asti`)
    ok_t2_2a = _run_v72_case(
        "V74_T2_COPULA_DEVADATTA_KANA",
        [
            {"surf": "devadattaH", "stem": "devadatta", "vib": 1, "linga": "M"},
            {"surf": "akzRA", "stem": "akzi", "vib": 3, "linga": "N"},
            {"surf": "kARaH", "stem": "kARa", "vib": 1, "linga": "M", "linga_base": "TRI"},
            _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
        ],
        lambda p: (
            _has(p, "asti", "devadattaH", "KARTA")
            and _has(p, "asti", "kARaH", "VIDHEYA_VISHESHANA")
            and _has(p, "asti", "akzRA", "ANGAVIKARA")
        ),
    )
    # (3.2b) Copula VIDHEYA + Nirdharana (`kavizu kAlidAsaH SrezWaH asti`)
    ok_t2_2b = _run_v72_case(
        "V74_T2_COPULA_KAVISHU_SHRESHTHA",
        [
            {"surf": "kavizu", "stem": "kavi", "vib": 7, "linga": "M", "vac": 3},
            {"surf": "kAlidAsaH", "stem": "kAlidAsa", "vib": 1, "linga": "M"},
            {"surf": "SrezWaH", "stem": "SrezWa", "vib": 1, "linga": "M", "linga_base": "TRI"},
            _make_tinanta_tok("asti", "DHATU:02.0060", "AKARMAKA", "KARTA"),
        ],
        lambda p: (
            _has(p, "asti", "kAlidAsaH", "KARTA")
            and _has(p, "asti", "SrezWaH", "VIDHEYA_VISHESHANA")
            and _has(p, "SrezWaH", "kavizu", "NIRDHARANA")
        ),
    )
    # (3.3) Disjunction vA (`rAmaH vA kfzRaH vA gacCati`)
    ok_t2_3 = _run_v72_case(
        "V74_T2_DISJUNCTION_VA_KARTA",
        [
            {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M"},
            {"surf": "vA", "stem": "vA", "vib": 0, "linga": "AVY"},
            {"surf": "kfzRaH", "stem": "kfzRa", "vib": 1, "linga": "M"},
            {"surf": "vA", "stem": "vA", "vib": 0, "linga": "AVY"},
            _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
        ],
        lambda p: (
            _has(p, "gacCati", "rAmaH", "KARTA")
            and _has(p, "gacCati", "kfzRaH", "KARTA")
            and not _has(p, "rAmaH", "kfzRaH", "VISHESHANA_ATTRIBUTIVE")
        ),
    )
    # (3.4) Duplicate-Slot Fallback Guard (`gAyakaH maDuraM gItaM uccEH gAyati` & `rAjYaH putraH nagaraM rakzati`)
    ok_t2_4a = _run_v72_case(
        "V74_T2_NO_DUP_KARMA_GAYATI",
        [
            {"surf": "gAyakaH", "stem": "gAyaka", "vib": 1, "linga": "M"},
            {"surf": "maDuram", "stem": "maDura", "vib": 2, "linga": "N", "linga_base": "TRI"},
            {"surf": "gItam", "stem": "gIta", "vib": 2, "linga": "N"},
            {"surf": "uccEH", "stem": "uccEH", "vib": 0, "linga": "AVY"},
            _make_tinanta_tok("gAyati", "DHATU:01.1065", "SAKARMAKA", "KARTA"),
        ],
        lambda p: (
            _has(p, "gAyati", "gAyakaH", "KARTA")
            and _has(p, "gAyati", "gItam", "KARMA")
            and sum(1 for e in p["edges"] if e["label"] == "KARMA") == 1
            and sum(1 for e in p["edges"] if e["label"] == "KARTA") == 1
        ),
    )
    rec_t2_4b = _build_multi_cand_rec("V74_T2_NO_DUP_KARTA_RAJYAH", [
        _make_v56_tok("rAjYaH", "rAjan", "M", 1),
        {"surf": "putraH", "stem": "putra", "vib": 1, "linga": "M"},
        {"surf": "nagaram", "stem": "nagara", "vib": 2, "linga": "N"},
        _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
    ])
    p_t2_4b = runner.parse_record(rec_t2_4b, mode="full")
    ok_t2_4b = (
        _has(p_t2_4b, "rakzati", "putraH", "KARTA")
        and _has(p_t2_4b, "rakzati", "nagaram", "KARMA")
        and any(e["src_surface_slp1"] == "putraH" and e["dst_surface_slp1"] == "rAjYaH" and e["label"].startswith("SHESHA_SHASHTHI") for e in p_t2_4b["edges"])
        and sum(1 for e in p_t2_4b["edges"] if e["label"] == "KARTA") == 1
        and sum(1 for e in p_t2_4b["edges"] if e["label"] == "KARMA") == 1
    )
    print(f"  [{'PASS' if ok_t2_4b else 'FAIL'}] {'V74_T2_NO_DUP_KARTA_RAJYAH':30s} edges={[(e['src_surface_slp1'],e['dst_surface_slp1'],e['label']) for e in p_t2_4b['edges']]}", flush=True)
    total += 6; passed += int(ok_t2_1) + int(ok_t2_2a) + int(ok_t2_2b) + int(ok_t2_3) + int(ok_t2_4a) + int(ok_t2_4b)

    # ISSUE-0004: Explicit `vAgvidAm janAnAm varam` (9 nodes, 8 edges, 20/20 permutations = 0% drop!)
    spec_i4 = [
        {"surf": "tapaHsvADyAyaniratam", "stem": "tapaHsvADyAyanirata", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "tapasvI", "stem": "tapasvin", "vib": 1, "linga": "M"},
        {"surf": "vAgvidAm", "stem": "vAgvid", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "janAnAm", "stem": "jana", "vib": 6, "linga": "M", "vac": 3},
        {"surf": "varam", "stem": "vara", "vib": 2, "linga": "M", "linga_base": "TRI"},
        {"surf": "nAradam", "stem": "nArada", "vib": 2, "linga": "M"},
        _make_tinanta_tok("paripapracCa", "DHATU:06.0149", "DVIKARMAKA", "KARTA", upas=["pari"]),
        {"surf": "vAlmIkiH", "stem": "vAlmIki", "vib": 1, "linga": "M"},
        {"surf": "munipuNgavam", "stem": "munipuNgava", "vib": 2, "linga": "M"},
    ]
    rec_i4 = build_clean_v7_record(eng, "V74_ISSUE_0004_EXPLICIT_JANANAM", spec_i4, use_fixed_amarakosha=True)
    p_i4 = runner.parse_record(rec_i4, mode="full")
    sig_i4 = _edge_signature(p_i4)
    perm20_i4 = True
    for _ in range(20):
        pi = list(range(len(spec_i4)))
        rng.shuffle(pi)
        if _edge_signature(runner.parse_record(_permute_record(rec_i4, pi), mode="full")) != sig_i4:
            perm20_i4 = False
    ok_i4 = (
        perm20_i4
        and len(p_i4["edges"]) == 8
        and _has(p_i4, "varam", "janAnAm", "NIRDHARANA")
        and _has(p_i4, "janAnAm", "vAgvidAm", "VISHESHANA_ATTRIBUTIVE")
        and _has(p_i4, "paripapracCa", "nAradam", "KARMA")
        and _has(p_i4, "paripapracCa", "vAlmIkiH", "KARTA")
        and _has(p_i4, "nAradam", "varam", "VISHESHANA_ATTRIBUTIVE")
        and _has(p_i4, "nAradam", "tapaHsvADyAyaniratam", "VISHESHANA_ATTRIBUTIVE")
        and _has(p_i4, "nAradam", "munipuNgavam", "VISHESHANA_ATTRIBUTIVE")
        and _has(p_i4, "vAlmIkiH", "tapasvI", "VISHESHANA_ATTRIBUTIVE")
    )
    print(f"  [{'PASS' if ok_i4 else 'FAIL'}] {'V74_ISSUE_0004_JANANAM_20PERM':30s} perm20={perm20_i4} edges={len(p_i4['edges'])}/8", flush=True)
    total += 1; passed += int(ok_i4)

    # ISSUE-0004: Opt-in --emit-arthapatti on canonical Valmiki 1.1.1 (`vAgvidAm varam`)
    p_val_art = runner.parse_record(rec_val, mode="dag", emit_arthapatti=True)
    ok_i4_art = (
        len(p_val_art.get("virtual_nodes", [])) == 1
        and p_val_art["virtual_nodes"][0]["id"] == "e_jana"
        and p_val_art["virtual_nodes"][0]["virtual"] == "arthapatti"
        and any(e["src_surface_slp1"] == "varam" and e["dst"] == "e_jana" and e["label"] == "NIRDHARANA" for e in p_val_art["edges"])
        and any(e["src"] == "e_jana" and e["dst_surface_slp1"] == "vAgvidAm" and e["label"] == "VISHESHANA_ATTRIBUTIVE" for e in p_val_art["edges"])
        and len(p_val_full.get("virtual_nodes", [])) == 0
    )
    print(f"  [{'PASS' if ok_i4_art else 'FAIL'}] {'V74_ISSUE_0004_ARTHAPATTI_OPTIN':30s} vnodes={len(p_val_art.get('virtual_nodes', []))} default_vnodes={len(p_val_full.get('virtual_nodes', []))}", flush=True)
    total += 1; passed += int(ok_i4_art)

    print(f"BLIND OOV & v7.2/v7.3/v7.4 ISSUE-0001..0004 SUITE ({Path(args.onnx).name}): {passed}/{total} PASSED!", flush=True)
    if passed < total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
