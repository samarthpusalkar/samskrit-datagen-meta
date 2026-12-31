#!/usr/bin/env python3
"""
verify_v7_13family.py — Unmasked 13-Family (130-Test) Sanskrit Grammar Stress Suite
+ 204-Permutation Live Regression Suite + Gate V7-1..V7-6 Auditor for PaniniGraph v7.

Reports BOTH:
  1. v7-RAW:  Pure neural Head 1 + Head 2 argmax (ZERO Akanksha solver, ZERO Head 3!)
  2. v7-FULL: Full PaniniGraph v7 (Deterministic Factorizer + Global Akanksha Solver + Head 3)
on ALL 13 Families (46 Canonical sentences x Canonical + 2 Scrambled orders = 130 tests!)
AND ALL 204 Permutations of the Live Regression Suite!

Also verifies Gate V7-1 (exact 0.00% canonical vs scrambled drop + bitwise identical edges
across permutations) and Gate V7-2..V7-6 transparently with ZERO metric hiding!
"""
import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from panini_engine import PaniniEngine
from stage6_train_paninigraph import build_or_load_vocabs
from v7_factorizer_solver import PaniniGraphV7Runner
from verify_v4_live import build_live_record

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
PROFILE_DIR = ROOT / "artifacts/profiles"
EXPORT_DIR = ROOT / "exports/paninigraph-70m"


def _has(parsed: dict, src: str, dst: str, label: str = None) -> bool:
    for e in parsed["edges"]:
        if e["src_surface_slp1"] == src and e["dst_surface_slp1"] == dst:
            if label is None or e["label"] == label:
                return True
    return False


def _has_any(parsed: dict, src: str, dst: str, labels: Tuple[str, ...]) -> bool:
    return any(_has(parsed, src, dst, lb) for lb in labels)


def _no_label(parsed: dict, dst: str, bad_label: str) -> bool:
    return all(not (e["dst_surface_slp1"] == dst and e["label"] == bad_label) for e in parsed["edges"])


def _make_kridanta_tok(surf: str, stem: str, dhatu_id: str, krt_class: str, abh: str, vib: int, linga: str = "M", vac: int = 1, upas: List[str] = None, ont: List[str] = None) -> dict:
    """Explicit clean token spec for Kridantas (matches clean frontend Vidyut input in spec Sec 2)."""
    return {
        "surf": surf, "stem": stem, "vib": vib, "linga": linga, "vac": vac,
        "ont": ont or [],
        "force_krt": {
            "dhatu_id": dhatu_id,
            "upasargas_slp1": upas or [],
            "sanadi_chain": [],
            "kridanta_class": krt_class,
            "kridanta_abhihita_slot": abh,
            "is_live_kriya": True,
        },
    }


def _make_tinanta_tok(surf: str, dhatu_id: str, karm: str = "SAKARMAKA", abh: str = "KARTA", upas: List[str] = None, sanadi: List[str] = None, pur: int = 1, vac: int = 1, lak: str = "LAT") -> dict:
    return {
        "surf": surf,
        "force_tin": {
            "dhatu_id": dhatu_id,
            "upasargas_slp1": upas or [],
            "derivation_origin": "ATIDESHIKA" if sanadi else "AUPADESHIKA",
            "sanadi_chain": sanadi or [],
            "yak_flag": abh in ("KARMA", "BHAVA"),
            "padi": "A" if abh in ("KARMA", "BHAVA") else "P",
            "karmakatva": karm,
            "lakara": lak,
            "purusha": pur,
            "vacana": vac,
            "abhihita_slot": abh,
            "sense_id": "SENSE_1",
        },
    }


def build_clean_v7_record(engine: PaniniEngine, cid: str, spec: List[dict], reg: str = "PROSE_KATHA", use_fixed_amarakosha: bool = True) -> dict:
    """
    Builds a clean Vakya record matching verified frontend Vidyut morphological output.
    When `use_fixed_amarakosha=True` (v7.1 default — ZERO oracle ontology swapping!),
    leaves `ontology_classes` empty so `featurize_v7_node` strictly pulls the fixed
    vector from `amarakosha_ontology.json` (exact production `/vakya/` parity!).
    """
    tokens = []
    for idx, sp in enumerate(spec):
        surf = sp["surf"]
        tok = {
            "token_id": f"t{idx}",
            "index": idx,
            "surface_slp1": surf,
            "quote_span_id": None,
            "compound_split_slp1": sp.get("compound_split_slp1"),
            "candidates": [],
        }
        if "force_tin" in sp:
            tok["candidates"] = [{
                "candidate_id": "c0", "pada_kind": "TINANTA",
                "tinanta": sp["force_tin"], "subanta": None,
            }]
        elif "force_krt" in sp:
            fk = sp["force_krt"]
            pid, pmeta = engine.resolve_pratipadika(sp.get("stem", surf))
            is_avy = fk["kridanta_class"] in ("KTVA_LYAP", "TUMUN")
            tok["candidates"] = [{
                "candidate_id": "c0", "pada_kind": "SUBANTA", "tinanta": None,
                "subanta": {
                    "pratipadika_id": pid,
                    "pratipadika_slp1": sp.get("stem", surf),
                    "vritti_flags": {
                        "is_avyaya": is_avy, "is_kridanta": True,
                        "is_taddhitanta": False, "is_samasta_pada": bool(sp.get("compound_split_slp1")),
                    },
                    "pratipadika_linga": "AVY" if is_avy else sp.get("linga", "M"),
                    "pada_linga": "AVY" if is_avy else sp.get("linga", "M"),
                    "pada_vibhakti": 0 if is_avy else int(sp.get("vib", 1)),
                    "pada_vacana": 0 if is_avy else int(sp.get("vac", 1)),
                    "ontology_classes": [] if use_fixed_amarakosha else list(sp.get("ont") or pmeta.get("ontology_classes") or []),
                    "kridanta_spec": fk,
                    "taddhita_spec": None,
                    "sense_id": "SENSE_1",
                },
            }]
        else:
            stem = sp.get("stem", surf)
            pid, pmeta = engine.resolve_pratipadika(stem)
            vib = int(sp.get("vib", 1))
            linga = sp.get("linga", "AVY" if vib == 0 else "M")
            is_avy = (vib == 0 or linga == "AVY")
            vac = 0 if is_avy else int(sp.get("vac", 1))
            base_l = "AVY" if is_avy else (pmeta.get("base_linga") or linga)
            tok["candidates"] = [{
                "candidate_id": "c0", "pada_kind": "SUBANTA", "tinanta": None,
                "subanta": {
                    "pratipadika_id": pid,
                    "pratipadika_slp1": stem,
                    "vritti_flags": {
                        "is_avyaya": is_avy, "is_kridanta": False,
                        "is_taddhitanta": pmeta.get("vritti_origin") == "TADDHITANTA",
                        "is_samasta_pada": bool(sp.get("compound_split_slp1")),
                    },
                    "pratipadika_linga": base_l,
                    "pada_linga": "AVY" if is_avy else linga,
                    "pada_vibhakti": 0 if is_avy else vib,
                    "pada_vacana": vac,
                    "ontology_classes": [] if use_fixed_amarakosha else list(sp.get("ont") or pmeta.get("ontology_classes") or []),
                    "kridanta_spec": None,
                    "taddhita_spec": None,
                    "sense_id": "SENSE_1",
                },
            }]
        tokens.append(tok)
    return {"meta": {"sample_id": cid, "register": reg}, "tokens": tokens}


def get_13_family_suite(engine: PaniniEngine) -> List[Tuple[str, str, List[dict], List[Tuple[str, Callable]], bool]]:
    """
    Returns all 46 canonical classical Sanskrit test cases across Families A..M
    matching V7_ARCHITECTURE_SPEC.txt Section 2:
      A: 4x3=12, B: 5x3=15, C: 3x3=9, D: 3x3=9, E: 5x3=15, F: 3x3=9, G: 2x3=6,
      H: 4x3=12, I: 1x3=3, J: 4x3=12, K: 3x3=9, L: 4x3=12, M: 7x1=7 -> TOTAL = 130 tests!
    Each tuple: (family, case_id, token_specs, checks, expand_2_scrambles)
    """
    EXACT_ROOT_MAP = {"rac": "DHATU:10.0403", "as": "DHATU:02.0060"}

    def did(r):
        if r in EXACT_ROOT_MAP:
            return EXACT_ROOT_MAP[r]
        return (engine.dhatu_lookup.get(r) or ["DHATU:01.0001"])[0]

    suite = [
        # === FAMILY A: 0-Tinanta Multi-Kriya (4 x 3 = 12) ===
        (
            "A. 0-Tinanta Multi-Kriya", "A01_KTVA_KTA_PASSIVE",
            [
                {"surf": "rAmeRa", "stem": "rAma", "vib": 3, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "granTaM", "stem": "granTa", "vib": 2, "linga": "M", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("paWitvA", "paWitvA", did("paW"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "kAvyaM", "stem": "kAvya", "vib": 1, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("racitam", "racita", did("rac"), "KTA", "KARMA", 1, "N"),
            ],
            [("racitam->rAmeRa:KARTA", lambda p: _has(p, "racitam", "rAmeRa", "KARTA")),
             ("racitam->kAvyaM:KARMA", lambda p: _has(p, "racitam", "kAvyaM", "KARMA")),
             ("paWitvA->granTaM:KARMA", lambda p: _has(p, "paWitvA", "granTaM", "KARMA")),
             ("racitam->paWitvA:PURVAKALA", lambda p: _has(p, "racitam", "paWitvA", "KRIYA_SUBORDINATION_PURVAKALA"))],
            True,
        ),
        (
            "A. 0-Tinanta Multi-Kriya", "A02_KTVA_KTAVATU",
            [
                {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "uttaraM", "stem": "uttara", "vib": 2, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("uktvA", "uktvA", did("vac"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "santozaM", "stem": "santoza", "vib": 2, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_kridanta_tok("prAptavAn", "prAptavat", did("Ap"), "KTAVATU", "KARTA", 1, "M", upas=["pra"]),
            ],
            [("prAptavAn->CAtraH:KARTA", lambda p: _has(p, "prAptavAn", "CAtraH", "KARTA")),
             ("uktvA->uttaraM:KARMA", lambda p: _has(p, "uktvA", "uttaraM", "KARMA")),
             ("prAptavAn->santozaM:KARMA", lambda p: _has(p, "prAptavAn", "santozaM", "KARMA")),
             ("prAptavAn->uktvA:PURVAKALA", lambda p: _has(p, "prAptavAn", "uktvA", "KRIYA_SUBORDINATION_PURVAKALA"))],
            True,
        ),
        (
            "A. 0-Tinanta Multi-Kriya", "A03_TUMUN_KTAVATU",
            [
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "jalaM", "stem": "jala", "vib": 2, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA"]},
                _make_kridanta_tok("pAtum", "pAtum", did("pA"), "TUMUN", "KARTA", 0, "AVY"),
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_kridanta_tok("gatavAn", "gatavat", did("gam"), "KTAVATU", "KARTA", 1, "M"),
            ],
            [("gatavAn->muniH:KARTA", lambda p: _has(p, "gatavAn", "muniH", "KARTA")),
             ("pAtum->jalaM:KARMA", lambda p: _has(p, "pAtum", "jalaM", "KARMA")),
             ("gatavAn->vanaM:KARMA", lambda p: _has(p, "gatavAn", "vanaM", "KARMA")),
             ("gatavAn->pAtum:HETU_TUMUN", lambda p: _has(p, "gatavAn", "pAtum", "KRIYA_SUBORDINATION_HETU_TUMUN"))],
            True,
        ),
        (
            "A. 0-Tinanta Multi-Kriya", "A04_KTVA_KRITYA_PASSIVE",
            [
                {"surf": "rAjYA", "stem": "rAjan", "vib": 3, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "SatruM", "stem": "Satru", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_kridanta_tok("hatvA", "hatvA", did("han"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "rAjyaM", "stem": "rAjya", "vib": 1, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_kridanta_tok("rakzitavyam", "rakzitavya", did("rakz"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "N"),
            ],
            [("rakzitavyam->rAjYA:KARTA", lambda p: _has(p, "rakzitavyam", "rAjYA", "KARTA")),
             ("rakzitavyam->rAjyaM:KARMA", lambda p: _has(p, "rakzitavyam", "rAjyaM", "KARMA")),
             ("hatvA->SatruM:KARMA", lambda p: _has(p, "hatvA", "SatruM", "KARMA"))],
            True,
        ),

        # === FAMILY B: Polysemous Adj/Adv/Noun (5 x 3 = 15) ===
        (
            "B. Polysemous Adj/Adv/Noun", "B01_SATYAM_ADJ_VACANAM",
            [
                {"surf": "paRqitaH", "stem": "paRqita", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "satyaM", "stem": "satya", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "vacanaM", "stem": "vacana", "vib": 2, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("vadati", did("vad"), "SAKARMAKA", "KARTA"),
            ],
            [("vacanaM->satyaM:VISHESHANA", lambda p: _has(p, "vacanaM", "satyaM", "VISHESHANA_ATTRIBUTIVE")),
             ("vadati->vacanaM:KARMA", lambda p: _has(p, "vadati", "vacanaM", "KARMA")),
             ("vadati->paRqitaH:KARTA", lambda p: _has(p, "vadati", "paRqitaH", "KARTA"))],
            True,
        ),
        (
            "B. Polysemous Adj/Adv/Noun", "B02_SATYAM_STANDALONE_KARMA",
            [
                {"surf": "paRqitaH", "stem": "paRqita", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "satyaM", "stem": "satya", "vib": 2, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("vadati", did("vad"), "SAKARMAKA", "KARTA"),
            ],
            [("vadati->satyaM:KARMA", lambda p: _has(p, "vadati", "satyaM", "KARMA")),
             ("vadati->paRqitaH:KARTA", lambda p: _has(p, "vadati", "paRqitaH", "KARTA"))],
            True,
        ),
        (
            "B. Polysemous Adj/Adv/Noun", "B03_MADHURAM_ADJ_PHALAM",
            [
                {"surf": "bAlaH", "stem": "bAla", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "maDuraM", "stem": "maDura", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "PalaM", "stem": "Pala", "vib": 2, "linga": "N", "ont": ["O3_PLANT_NATURAL"]},
                _make_tinanta_tok("KAdati", did("KAd"), "SAKARMAKA", "KARTA"),
            ],
            [("PalaM->maDuraM:VISHESHANA", lambda p: _has(p, "PalaM", "maDuraM", "VISHESHANA_ATTRIBUTIVE")),
             ("KAdati->PalaM:KARMA", lambda p: _has(p, "KAdati", "PalaM", "KARMA"))],
            True,
        ),
        (
            "B. Polysemous Adj/Adv/Noun", "B04_MADHURAM_ADV_GAYATI",
            [
                {"surf": "kaviH", "stem": "kavi", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "maDuraM", "stem": "maDura", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                _make_tinanta_tok("gAyati", did("gE"), "SAKARMAKA", "KARTA"),
            ],
            [("gAyati->maDuraM:KRIYA_VISHESHANA", lambda p: _has(p, "gAyati", "maDuraM", "KRIYA_VISHESHANA")),
             ("gAyati->kaviH:KARTA", lambda p: _has(p, "gAyati", "kaviH", "KARTA"))],
            True,
        ),
        (
            "B. Polysemous Adj/Adv/Noun", "B05_SHIGHRAM_ADV_WITH_KARMA",
            [
                {"surf": "bAlaH", "stem": "bAla", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "SIGraM", "stem": "SIGra", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "PalaM", "stem": "Pala", "vib": 2, "linga": "N", "ont": ["O3_PLANT_NATURAL"]},
                _make_tinanta_tok("KAdati", did("KAd"), "SAKARMAKA", "KARTA"),
            ],
            [("KAdati->SIGraM:KRIYA_VISHESHANA", lambda p: _has(p, "KAdati", "SIGraM", "KRIYA_VISHESHANA")),
             ("KAdati->PalaM:KARMA", lambda p: _has(p, "KAdati", "PalaM", "KARMA"))],
            True,
        ),

        # === FAMILY C: Same-Verb 2-Kriya (3 x 3 = 9) ===
        (
            "C. Same-Verb 2-Kriya", "C01_RAME_CITRAKUTAM_GATE_DASHARATHA_SVARGAM",
            [
                {"surf": "rAme", "stem": "rAma", "vib": 7, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "citrakUwaM", "stem": "citrakUwa", "vib": 2, "linga": "M", "ont": ["O6_PLACE_SPACE"]},
                _make_kridanta_tok("gate", "gata", did("gam"), "KTA", "KARTA", 7, "M"),
                {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "daSaraTaH", "stem": "daSaraTa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "svargaM", "stem": "svarga", "vib": 2, "linga": "M", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("jagAma", did("gam"), "SAKARMAKA", "KARTA", lak="LIT"),
            ],
            [("gate->rAme:KARTA", lambda p: _has(p, "gate", "rAme", "KARTA")),
             ("gate->citrakUwaM:KARMA", lambda p: _has(p, "gate", "citrakUwaM", "KARMA")),
             ("jagAma->svargaM:KARMA", lambda p: _has(p, "jagAma", "svargaM", "KARMA")),
             ("jagAma->gate:SATI_SAPTAMI", lambda p: _has(p, "jagAma", "gate", "SATI_SAPTAMI_FRAME"))],
            True,
        ),
        (
            "C. Same-Verb 2-Kriya", "C02_KTVA_SAME_DFSH",
            [
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "jalaM", "stem": "jala", "vib": 2, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA"]},
                _make_kridanta_tok("pItvA", "pItvA", did("pA"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("paSyati", did("dfS"), "SAKARMAKA", "KARTA"),
            ],
            [("pItvA->jalaM:KARMA", lambda p: _has(p, "pItvA", "jalaM", "KARMA")),
             ("paSyati->vanaM:KARMA", lambda p: _has(p, "paSyati", "vanaM", "KARMA")),
             ("paSyati->muniH:KARTA", lambda p: _has(p, "paSyati", "muniH", "KARTA"))],
            True,
        ),
        (
            "C. Same-Verb 2-Kriya", "C03_KTVA_KR_AHVE",
            [
                {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "izwiM", "stem": "izwi", "vib": 2, "linga": "F", "ont": ["O11_ACTION_BHAVA"]},
                _make_kridanta_tok("kftvA", "kftvA", did("kf"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "fziM", "stem": "fzi", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("Ahvayati", did("hve"), "SAKARMAKA", "KARTA", upas=["A"]),
            ],
            [("kftvA->izwiM:KARMA", lambda p: _has(p, "kftvA", "izwiM", "KARMA")),
             ("Ahvayati->fziM:KARMA", lambda p: _has(p, "Ahvayati", "fziM", "KARMA")),
             ("Ahvayati->rAjA:KARTA", lambda p: _has(p, "Ahvayati", "rAjA", "KARTA"))],
            True,
        ),

        # === FAMILY D: 3-Kriya Complex (3 x 3 = 9) ===
        (
            "D. 3-Kriya Complex", "D01_2KTVA_TIN_RAMAYANA",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_kridanta_tok("gatvA", "gatvA", did("gam"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "rAvaRaM", "stem": "rAvaRa", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_kridanta_tok("hatvA", "hatvA", did("han"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "sItAm", "stem": "sItA", "vib": 2, "linga": "F", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("Anayati", did("nI"), "SAKARMAKA", "KARTA", upas=["A"]),
            ],
            [("gatvA->vanaM:KARMA", lambda p: _has(p, "gatvA", "vanaM", "KARMA")),
             ("hatvA->rAvaRaM:KARMA", lambda p: _has(p, "hatvA", "rAvaRaM", "KARMA")),
             ("Anayati->sItAm:KARMA", lambda p: _has(p, "Anayati", "sItAm", "KARMA")),
             ("Anayati->rAmaH:KARTA", lambda p: _has(p, "Anayati", "rAmaH", "KARTA"))],
            True,
        ),
        (
            "D. 3-Kriya Complex", "D02_KTVA_TUMUN_TIN_SHASTRA",
            [
                {"surf": "CAtraH", "stem": "CAtra", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "granTaM", "stem": "granTa", "vib": 2, "linga": "M", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("paWitvA", "paWitvA", did("paW"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "arTaM", "stem": "arTa", "vib": 2, "linga": "M", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("jYAtuM", "jYAtuM", did("jYA"), "TUMUN", "KARTA", 0, "AVY"),
                {"surf": "guruM", "stem": "guru", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("pfcCati", did("pracC"), "SAKARMAKA", "KARTA"),
            ],
            [("paWitvA->granTaM:KARMA", lambda p: _has(p, "paWitvA", "granTaM", "KARMA")),
             ("jYAtuM->arTaM:KARMA", lambda p: _has(p, "jYAtuM", "arTaM", "KARMA")),
             ("pfcCati->guruM:KARMA", lambda p: _has(p, "pfcCati", "guruM", "KARMA")),
             ("pfcCati->CAtraH:KARTA", lambda p: _has(p, "pfcCati", "CAtraH", "KARTA"))],
            True,
        ),
        (
            "D. 3-Kriya Complex", "D03_SATI_KTVA_TIN",
            [
                {"surf": "sUrye", "stem": "sUrya", "vib": 7, "linga": "M", "ont": ["O3_PLANT_NATURAL"]},
                _make_kridanta_tok("udite", "udita", did("i"), "KTA", "KARTA", 7, "M", upas=["ud"]),
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "jalaM", "stem": "jala", "vib": 2, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA"]},
                _make_kridanta_tok("pItvA", "pItvA", did("pA"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "vedaM", "stem": "veda", "vib": 2, "linga": "M", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
            ],
            [("udite->sUrye:KARTA", lambda p: _has(p, "udite", "sUrye", "KARTA")),
             ("pItvA->jalaM:KARMA", lambda p: _has(p, "pItvA", "jalaM", "KARMA")),
             ("paWati->vedaM:KARMA", lambda p: _has(p, "paWati", "vedaM", "KARMA")),
             ("paWati->muniH:KARTA", lambda p: _has(p, "paWati", "muniH", "KARTA"))],
            True,
        ),

        # === FAMILY E: Passive V3 / Hetu / Upapada (5 x 3 = 15) ===
        (
            "E. Passive V3 / Hetu / Upapada", "E01_PASSIVE_KARTA_KARANA",
            [
                {"surf": "rAmeRa", "stem": "rAma", "vib": 3, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "bARena", "stem": "bARa", "vib": 3, "linga": "M", "ont": ["O5_TOOL_WEAPON_ARTIFACT"]},
                {"surf": "rAvaRaH", "stem": "rAvaRa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("hanyate", did("han"), "SAKARMAKA", "KARMA"),
            ],
            [("hanyate->rAmeRa:KARTA", lambda p: _has(p, "hanyate", "rAmeRa", "KARTA")),
             ("hanyate->bARena:KARANA", lambda p: _has(p, "hanyate", "bARena", "KARANA")),
             ("hanyate->rAvaRaH:KARMA", lambda p: _has(p, "hanyate", "rAvaRaH", "KARMA"))],
            True,
        ),
        (
            "E. Passive V3 / Hetu / Upapada", "E02_PASSIVE_MAHARAJA_SHILA",
            [
                {"surf": "mahArAjena", "stem": "mahArAja", "vib": 3, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "SilayA", "stem": "SilA", "vib": 3, "linga": "F", "ont": ["O5_TOOL_WEAPON_ARTIFACT"]},
                {"surf": "BavanaM", "stem": "Bavana", "vib": 1, "linga": "N", "ont": ["O5_TOOL_WEAPON_ARTIFACT"]},
                _make_tinanta_tok("kriyate", did("kf"), "SAKARMAKA", "KARMA"),
            ],
            [("kriyate->mahArAjena:KARTA", lambda p: _has(p, "kriyate", "mahArAjena", "KARTA")),
             ("kriyate->SilayA:KARANA", lambda p: _has(p, "kriyate", "SilayA", "KARANA")),
             ("kriyate->BavanaM:KARMA", lambda p: _has(p, "kriyate", "BavanaM", "KARMA"))],
            True,
        ),
        (
            "E. Passive V3 / Hetu / Upapada", "E03_V3_HETU_BHAYENA",
            [
                {"surf": "bAlaH", "stem": "bAla", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "Bayena", "stem": "Baya", "vib": 3, "linga": "N", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                {"surf": "gfhaM", "stem": "gfha", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("gacCati->Bayena:HETU", lambda p: _has(p, "gacCati", "Bayena", "HETU")),
             ("gacCati->gfhaM:KARMA", lambda p: _has(p, "gacCati", "gfhaM", "KARMA"))],
            True,
        ),
        (
            "E. Passive V3 / Hetu / Upapada", "E04_UPAPADA_SAHA",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "sItayA", "stem": "sItA", "vib": 3, "linga": "F", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "saha", "stem": "saha", "vib": 0, "linga": "AVY"},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("gacCati->sItayA:SAHAYUKTA", lambda p: _has(p, "gacCati", "sItayA", "SAHAYUKTA")),
             ("gacCati->vanaM:KARMA", lambda p: _has(p, "gacCati", "vanaM", "KARMA"))],
            True,
        ),
        (
            "E. Passive V3 / Hetu / Upapada", "E05_PASSIVE_KTA_V3",
            [
                {"surf": "kavinA", "stem": "kavi", "vib": 3, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "leKanyA", "stem": "leKanI", "vib": 3, "linga": "F", "ont": ["O5_TOOL_WEAPON_ARTIFACT"]},
                {"surf": "kAvyaM", "stem": "kAvya", "vib": 1, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_kridanta_tok("liKitam", "liKita", did("liK"), "KTA", "KARMA", 1, "N"),
            ],
            [("liKitam->kavinA:KARTA", lambda p: _has(p, "liKitam", "kavinA", "KARTA")),
             ("liKitam->leKanyA:KARANA", lambda p: _has(p, "liKitam", "leKanyA", "KARANA")),
             ("liKitam->kAvyaM:KARMA", lambda p: _has(p, "liKitam", "kAvyaM", "KARMA"))],
            True,
        ),

        # === FAMILY F: Visheshana-Kridanta (3 x 3 = 9) ===
        (
            "F. Visheshana-Krdanta", "F01_SHATRI_VISHESHANA",
            [
                _make_kridanta_tok("gacCan", "gacCat", did("gam"), "SHATRI", "KARTA", 1, "M"),
                {"surf": "bAlaH", "stem": "bAla", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "gItaM", "stem": "gIta", "vib": 2, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("gAyati", did("gE"), "SAKARMAKA", "KARTA"),
            ],
            [("gAyati->bAlaH:KARTA", lambda p: _has(p, "gAyati", "bAlaH", "KARTA")),
             ("gAyati->gItaM:KARMA", lambda p: _has(p, "gAyati", "gItaM", "KARMA")),
             ("bAlaH/gAyati->gacCan:VISH/SAMAKALA", lambda p: _has(p, "bAlaH", "gacCan", "VISHESHANA_ATTRIBUTIVE") or _has(p, "gAyati", "gacCan", "KRIYA_SUBORDINATION_SAMAKALA"))],
            True,
        ),
        (
            "F. Visheshana-Krdanta", "F02_KTA_VISHESHANA_V2",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_kridanta_tok("patitaM", "patita", did("pat"), "KTA", "KARTA", 2, "N"),
                {"surf": "PalaM", "stem": "Pala", "vib": 2, "linga": "N", "ont": ["O3_PLANT_NATURAL"]},
                _make_tinanta_tok("KAdati", did("KAd"), "SAKARMAKA", "KARTA"),
            ],
            [("PalaM->patitaM:VISHESHANA", lambda p: _has(p, "PalaM", "patitaM", "VISHESHANA_ATTRIBUTIVE")),
             ("KAdati->PalaM:KARMA", lambda p: _has(p, "KAdati", "PalaM", "KARMA"))],
            True,
        ),
        (
            "F. Visheshana-Krdanta", "F03_KTA_VISHESHANA_V1",
            [
                _make_kridanta_tok("krudDaH", "krudDa", did("kruD"), "KTA", "KARTA", 1, "M"),
                {"surf": "siMhaH", "stem": "siMha", "vib": 1, "linga": "M", "ont": ["O2_ANIMAL_PRANI"]},
                {"surf": "mfgaM", "stem": "mfga", "vib": 2, "linga": "M", "ont": ["O2_ANIMAL_PRANI"]},
                _make_tinanta_tok("hanti", did("han"), "SAKARMAKA", "KARTA"),
            ],
            [("siMhaH->krudDaH:VISHESHANA", lambda p: _has(p, "siMhaH", "krudDaH", "VISHESHANA_ATTRIBUTIVE")),
             ("hanti->siMhaH:KARTA", lambda p: _has(p, "hanti", "siMhaH", "KARTA")),
             ("hanti->mfgaM:KARMA", lambda p: _has(p, "hanti", "mfgaM", "KARMA"))],
            True,
        ),

        # === FAMILY G: True Adj Inside 2-Kriya (2 x 3 = 6) ===
        (
            "G. True Adj Inside 2-Kriya", "G01_NILAM_UTPALAM_2K",
            [
                {"surf": "bAlakaH", "stem": "bAlaka", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "nIlaM", "stem": "nIla", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "utpalaM", "stem": "utpala", "vib": 2, "linga": "N", "ont": ["O3_PLANT_NATURAL"]},
                _make_kridanta_tok("dfzwvA", "dfzwvA", did("dfS"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                _make_tinanta_tok("hasati", did("has"), "AKARMAKA", "KARTA"),
            ],
            [("utpalaM->nIlaM:VISHESHANA", lambda p: _has(p, "utpalaM", "nIlaM", "VISHESHANA_ATTRIBUTIVE")),
             ("dfzwvA->utpalaM:KARMA", lambda p: _has(p, "dfzwvA", "utpalaM", "KARMA")),
             ("hasati->bAlakaH:KARTA", lambda p: _has(p, "hasati", "bAlakaH", "KARTA"))],
            True,
        ),
        (
            "G. True Adj Inside 2-Kriya", "G02_SUNDARAM_PUSHPAM_2K",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "sundaraM", "stem": "sundara", "vib": 2, "linga": "N", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "puzpaM", "stem": "puzpa", "vib": 2, "linga": "N", "ont": ["O3_PLANT_NATURAL"]},
                _make_kridanta_tok("AnIya", "AnIya", did("nI"), "KTVA_LYAP", "KARTA", 0, "AVY", upas=["A"]),
                {"surf": "devAya", "stem": "deva", "vib": 4, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("dadAti", did("dA"), "SAKARMAKA", "KARTA"),
            ],
            [("puzpaM->sundaraM:VISHESHANA", lambda p: _has(p, "puzpaM", "sundaraM", "VISHESHANA_ATTRIBUTIVE")),
             ("dadAti->devAya:SAMPRADANA", lambda p: _has(p, "dadAti", "devAya", "SAMPRADANA")),
             ("dadAti->rAmaH:KARTA", lambda p: _has(p, "dadAti", "rAmaH", "KARTA"))],
            True,
        ),

        # === FAMILY H: Samasa in Context (4 x 3 = 12) ===
        (
            "H. Samasa in Context", "H01_RAJAPUTRAH_VANAM_GACCHATI",
            [
                {"surf": "rAjaputraH", "stem": "rAjaputra", "vib": 1, "linga": "M", "compound_split_slp1": ["rAjan", "putra"]},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("gacCati->rAjaputraH:KARTA", lambda p: _has(p, "gacCati", "rAjaputraH", "KARTA")),
             ("gacCati->vanaM:KARMA", lambda p: _has(p, "gacCati", "vanaM", "KARMA"))],
            True,
        ),
        (
            "H. Samasa in Context", "H02_PITAMBARAH_HARIH_BAHUVRIHI",
            [
                {"surf": "pItAmbaraH", "stem": "pItAmbara", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"], "compound_split_slp1": ["pIta", "ambara"]},
                {"surf": "hariH", "stem": "hari", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "BaktaM", "stem": "Bakta", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
            ],
            [("hariH->pItAmbaraH:VISH/APPOS", lambda p: _has_any(p, "hariH", "pItAmbaraH", ("VISHESHANA_ATTRIBUTIVE", "APPOSITION", "SAMANADHIKARANA_SHARED_ENTITY"))),
             ("rakzati->hariH:KARTA", lambda p: _has(p, "rakzati", "hariH", "KARTA")),
             ("rakzati->BaktaM:KARMA", lambda p: _has(p, "rakzati", "BaktaM", "KARMA"))],
            True,
        ),
        (
            "H. Samasa in Context", "H03_SARVASAMPADAM_DATARAM",
            [
                {"surf": "sarvasampadAm", "stem": "sarvasampad", "vib": 6, "linga": "F", "vac": 3, "compound_split_slp1": ["sarva", "sampad"]},
                _make_kridanta_tok("dAtAraM", "dAtf", did("dA"), "TRIN_NVUL", "KARTA", 2, "M", ont=["O1_HUMAN_DEVA"]),
                {"surf": "rAmaM", "stem": "rAma", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("namAmi", did("nam"), "SAKARMAKA", "KARTA", pur=3),
            ],
            [("dAtAraM->sarvasampadAm:KARMA", lambda p: _has(p, "dAtAraM", "sarvasampadAm", "KARMA")),
             ("namAmi->rAmaM:KARMA", lambda p: _has(p, "namAmi", "rAmaM", "KARMA"))],
            True,
        ),
        (
            "H. Samasa in Context", "H04_PUTRALABHAYA_SAMASA",
            [
                {"surf": "daSaraTaH", "stem": "daSaraTa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "putralABAya", "stem": "putralABa", "vib": 4, "linga": "M", "compound_split_slp1": ["putra", "lABa"]},
                {"surf": "yajYaM", "stem": "yajYa", "vib": 2, "linga": "M", "ont": ["O11_ACTION_BHAVA"]},
                _make_tinanta_tok("karoti", did("kf"), "SAKARMAKA", "KARTA"),
            ],
            [("karoti->putralABAya:TADARTHYA", lambda p: _has(p, "karoti", "putralABAya", "TADARTHYA_PRAYOJANA")),
             ("karoti->yajYaM:KARMA", lambda p: _has(p, "karoti", "yajYaM", "KARMA"))],
            True,
        ),

        # === FAMILY I: Correlative 2-Tinanta (1 x 3 = 3) ===
        (
            "I. Correlative 2-Tinanta", "I01_YADA_TADA_2TIN",
            [
                {"surf": "yadA", "stem": "yadA", "vib": 0, "linga": "AVY"},
                {"surf": "meGaH", "stem": "meGa", "vib": 1, "linga": "M", "ont": ["O3_PLANT_NATURAL"]},
                _make_tinanta_tok("garjati", did("garj"), "AKARMAKA", "KARTA"),
                {"surf": "tadA", "stem": "tadA", "vib": 0, "linga": "AVY"},
                {"surf": "mayUraH", "stem": "mayUra", "vib": 1, "linga": "M", "ont": ["O2_ANIMAL_PRANI"]},
                _make_tinanta_tok("nftyati", did("nft"), "AKARMAKA", "KARTA"),
            ],
            [("garjati->meGaH:KARTA", lambda p: _has(p, "garjati", "meGaH", "KARTA")),
             ("nftyati->mayUraH:KARTA", lambda p: _has(p, "nftyati", "mayUraH", "KARTA"))],
            True,
        ),

        # === FAMILY J: 5-Way Shashthi (4 x 3 = 12) ===
        (
            "J. 5-Way Shashthi (V6)", "J01_JANYAJANAKA_DASHARATHASYA_PUTRAH",
            [
                {"surf": "daSaraTasya", "stem": "daSaraTa", "vib": 6, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "putraH", "stem": "putra", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("putraH->daSaraTasya:SHASHTHI", lambda p: _has_any(p, "putraH", "daSaraTasya", ("SHESHA_SHASHTHI_JANYAJANAKA", "SHESHA_SHASHTHI_SVASVAMI", "SHESHA_SHASHTHI_OTHER"))),
             ("gacCati->putraH:KARTA", lambda p: _has(p, "gacCati", "putraH", "KARTA")),
             ("gacCati->vanaM:KARMA", lambda p: _has(p, "gacCati", "vanaM", "KARMA"))],
            True,
        ),
        (
            "J. 5-Way Shashthi (V6)", "J02_SVASVAMI_RAJNAH_GRHAM",
            [
                {"surf": "rAjYaH", "stem": "rAjan", "vib": 6, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "gfhaM", "stem": "gfha", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("paSyati", did("dfS"), "SAKARMAKA", "KARTA"),
            ],
            [("gfhaM->rAjYaH:SVASVAMI", lambda p: _has_any(p, "gfhaM", "rAjYaH", ("SHESHA_SHASHTHI_SVASVAMI", "SHESHA_SHASHTHI_OTHER"))),
             ("paSyati->gfhaM:KARMA", lambda p: _has(p, "paSyati", "gfhaM", "KARMA"))],
            True,
        ),
        (
            "J. 5-Way Shashthi (V6)", "J03_AVAYAVA_VRKSHASYA_SHAKHA",
            [
                {"surf": "vfkzasya", "stem": "vfkza", "vib": 6, "linga": "M", "ont": ["O3_PLANT_NATURAL"]},
                {"surf": "SAKA", "stem": "SAKA", "vib": 1, "linga": "F", "ont": ["O3_PLANT_NATURAL"]},
                {"surf": "BUmO", "stem": "BUmi", "vib": 7, "linga": "F", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("patati", did("pat"), "AKARMAKA", "KARTA"),
            ],
            [("SAKA->vfkzasya:AVAYAVA", lambda p: _has_any(p, "SAKA", "vfkzasya", ("SHESHA_SHASHTHI_AVAYAVA", "SHESHA_SHASHTHI_OTHER"))),
             ("patati->SAKA:KARTA", lambda p: _has(p, "patati", "SAKA", "KARTA"))],
            True,
        ),
        (
            "J. 5-Way Shashthi (V6)", "J04_KARMA_2_3_65_APADAM_APAHARTARAM",
            [
                {"surf": "ApadAm", "stem": "Apad", "vib": 6, "linga": "F", "vac": 3, "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_kridanta_tok("apahartAraM", "apahartf", did("hf"), "TRIN_NVUL", "KARTA", 2, "M", upas=["apa"], ont=["O1_HUMAN_DEVA"]),
                {"surf": "SrIrAmaM", "stem": "SrIrAma", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"], "compound_split_slp1": ["SrI", "rAma"]},
                _make_tinanta_tok("namAmi", did("nam"), "SAKARMAKA", "KARTA", pur=3),
            ],
            [("apahartAraM->ApadAm:KARMA", lambda p: _has(p, "apahartAraM", "ApadAm", "KARMA")),
             ("namAmi->SrIrAmaM:KARMA", lambda p: _has(p, "namAmi", "SrIrAmaM", "KARMA"))],
            True,
        ),

        # === FAMILY K: Causative Nic & Dvikarmaka (3 x 3 = 9) ===
        (
            "K. Causative Nic & Dvikarmaka", "K01_DVIKARMAKA_DUH",
            [
                {"surf": "gopaH", "stem": "gopa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "gAm", "stem": "go", "vib": 2, "linga": "F", "ont": ["O2_ANIMAL_PRANI"]},
                {"surf": "payaH", "stem": "payas", "vib": 2, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA"]},
                _make_tinanta_tok("dogDi", did("duh"), "DVIKARMAKA", "KARTA"),
            ],
            [("dogDi->gopaH:KARTA", lambda p: _has(p, "dogDi", "gopaH", "KARTA")),
             ("dogDi->gAm:GAUNA_KARMA", lambda p: _has(p, "dogDi", "gAm", "GAUNA_KARMA")),
             ("dogDi->payaH:PRADHANA_KARMA", lambda p: _has(p, "dogDi", "payaH", "PRADHANA_KARMA"))],
            True,
        ),
        (
            "K. Causative Nic & Dvikarmaka", "K02_DVIKARMAKA_YAC",
            [
                {"surf": "vAmanaH", "stem": "vAmana", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "baliM", "stem": "bali", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "vasuDAm", "stem": "vasuDA", "vib": 2, "linga": "F", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("yAcate", did("yAc"), "DVIKARMAKA", "KARTA"),
            ],
            [("yAcate->vAmanaH:KARTA", lambda p: _has(p, "yAcate", "vAmanaH", "KARTA")),
             ("yAcate->baliM:GAUNA_KARMA", lambda p: _has(p, "yAcate", "baliM", "GAUNA_KARMA")),
             ("yAcate->vasuDAm:PRADHANA_KARMA", lambda p: _has(p, "yAcate", "vasuDAm", "PRADHANA_KARMA"))],
            True,
        ),
        (
            "K. Causative Nic & Dvikarmaka", "K03_NIC_CAUSATIVE_PATHAYATI",
            [
                {"surf": "guruH", "stem": "guru", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "SizyaM", "stem": "Sizya", "vib": 2, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "vedaM", "stem": "veda", "vib": 2, "linga": "M", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("pAWayati", did("paW"), "DVIKARMAKA", "KARTA", sanadi=["nic"]),
            ],
            [("pAWayati->guruH:PRAYOJAKA/KARTA", lambda p: _has_any(p, "pAWayati", "guruH", ("PRAYOJAKA_KARTA", "KARTA"))),
             ("pAWayati->SizyaM:PRAYOJYA_KARTA", lambda p: _has(p, "pAWayati", "SizyaM", "PRAYOJYA_KARTA")),
             ("pAWayati->vedaM:KARMA", lambda p: _has(p, "pAWayati", "vedaM", "KARMA"))],
            True,
        ),

        # === FAMILY L: 4-Way Saptami (V7) incl. 1.4.48 bare vas vs upa+vas (4 x 3 = 12) ===
        (
            "L. 4-Way Saptami (V7)", "L01_BARE_VAS_ADHIKARANA",
            [
                {"surf": "nagare", "stem": "nagara", "vib": 7, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("vasati", did("vas"), "AKARMAKA", "KARTA", upas=[]),
            ],
            [("vasati->nagare:ADHIKARANA", lambda p: _has(p, "vasati", "nagare", "ADHIKARANA_AUPASHLESHIKA")),
             ("nagare_NOT_KARMA", lambda p: _no_label(p, "nagare", "KARMA")),
             ("vasati->rAjA:KARTA", lambda p: _has(p, "vasati", "rAjA", "KARTA"))],
            True,
        ),
        (
            "L. 4-Way Saptami (V7)", "L02_UPAVAS_1_4_48_KARMA",
            [
                {"surf": "nagaraM", "stem": "nagara", "vib": 2, "linga": "N", "ont": ["O6_PLACE_SPACE"]},
                {"surf": "rAjA", "stem": "rAjan", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                _make_tinanta_tok("upavasati", did("vas"), "SAKARMAKA", "KARTA", upas=["upa"]),
            ],
            [("upavasati->nagaraM:KARMA", lambda p: _has(p, "upavasati", "nagaraM", "KARMA")),
             ("upavasati->rAjA:KARTA", lambda p: _has(p, "upavasati", "rAjA", "KARTA"))],
            True,
        ),
        (
            "L. 4-Way Saptami (V7)", "L03_VAISHAYIKA_MOKSHE",
            [
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "mokze", "stem": "mokza", "vib": 7, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_tinanta_tok("ramate", did("ram"), "AKARMAKA", "KARTA"),
            ],
            [("ramate->mokze:VAISHAYIKA", lambda p: _has(p, "ramate", "mokze", "ADHIKARANA_VAISHAYIKA")),
             ("ramate->muniH:KARTA", lambda p: _has(p, "ramate", "muniH", "KARTA"))],
            True,
        ),
        (
            "L. 4-Way Saptami (V7)", "L04_SATI_SAPTAMI_RATRIBHOJANE",
            [
                {"surf": "rAtriBojane", "stem": "rAtriBojana", "vib": 7, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA", "O11_ACTION_BHAVA"], "compound_split_slp1": ["rAtri", "Bojana"]},
                _make_kridanta_tok("sidDe", "sidDa", did("siD"), "KTA", "KARTA", 7, "N"),
                {"surf": "atra", "stem": "atra", "vib": 0, "linga": "AVY"},
                _make_tinanta_tok("jYAyatAm", did("jYA"), "SAKARMAKA", "KARMA", lak="LOT"),
            ],
            [("sidDe->rAtriBojane:KARTA", lambda p: _has(p, "sidDe", "rAtriBojane", "KARTA")),
             ("jYAyatAm->sidDe:SATI_SAPTAMI", lambda p: _has(p, "jYAyatAm", "sidDe", "SATI_SAPTAMI_FRAME"))],
            True,
        ),

        # === FAMILY M: Real Classical Shlokas & Prose (7 x 1 = 7) ===
        (
            "M. Real Classical Shloka/Prose", "M01_VIDYA_DADATI_VINAYAM",
            [
                {"surf": "vidyA", "stem": "vidyA", "vib": 1, "linga": "F", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("dadAti", did("dA"), "SAKARMAKA", "KARTA"),
                {"surf": "vinayaM", "stem": "vinaya", "vib": 2, "linga": "M", "ont": ["O10_QUALITY_GUNA"]},
            ],
            [("dadAti->vidyA:KARTA", lambda p: _has(p, "dadAti", "vidyA", "KARTA")),
             ("dadAti->vinayaM:KARMA", lambda p: _has(p, "dadAti", "vinayaM", "KARMA"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M02_DHARMO_RAKSHATI_RAKSHITAH",
            [
                {"surf": "DarmaH", "stem": "Darma", "vib": 1, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
                _make_kridanta_tok("rakzitaH", "rakzita", did("rakz"), "KTA", "KARMA", 1, "M"),
            ],
            [("rakzati->DarmaH:KARTA", lambda p: _has(p, "rakzati", "DarmaH", "KARTA"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M03_PAROPAKARAYA_PHALANTI_VRKSHAH",
            [
                {"surf": "paropakArAya", "stem": "paropakAra", "vib": 4, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"], "compound_split_slp1": ["para", "upakAra"]},
                _make_tinanta_tok("Palanti", did("Pal"), "AKARMAKA", "KARTA", vac=3),
                {"surf": "vfkzAH", "stem": "vfkza", "vib": 1, "linga": "M", "vac": 3, "ont": ["O3_PLANT_NATURAL"]},
            ],
            [("Palanti->paropakArAya:TADARTHYA", lambda p: _has(p, "Palanti", "paropakArAya", "TADARTHYA_PRAYOJANA")),
             ("paropakArAya_NOT_PURVAKALA", lambda p: _no_label(p, "paropakArAya", "KRIYA_SUBORDINATION_PURVAKALA")),
             ("Palanti->vfkzAH:KARTA", lambda p: _has(p, "Palanti", "vfkzAH", "KARTA"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M04_SATYAM_EVA_JAYATE",
            [
                {"surf": "satyaM", "stem": "satya", "vib": 1, "linga": "N", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                {"surf": "eva", "stem": "eva", "vib": 0, "linga": "AVY"},
                _make_tinanta_tok("jayate", did("ji"), "AKARMAKA", "KARTA"),
            ],
            [("jayate->satyaM:KARTA", lambda p: _has(p, "jayate", "satyaM", "KARTA")),
             ("jayate->eva:FOCUS", lambda p: _has(p, "jayate", "eva", "PARTICLE_FOCUS"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M05_AHIMSA_PARAMO_DHARMAH",
            [
                {"surf": "ahiMsA", "stem": "ahiMsA", "vib": 1, "linga": "F", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                {"surf": "paramaH", "stem": "parama", "vib": 1, "linga": "M", "ont": ["O10_QUALITY_GUNA"]},
                {"surf": "DarmaH", "stem": "Darma", "vib": 1, "linga": "M", "ont": ["O13_ABSTRACT_VALUE_GOAL"]},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("DarmaH->paramaH:VISHESHANA", lambda p: _has(p, "DarmaH", "paramaH", "VISHESHANA_ATTRIBUTIVE"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M06_SURYE_UDITE_GRAMAM_GACCHATI",
            [
                {"surf": "sUrye", "stem": "sUrya", "vib": 7, "linga": "M", "ont": ["O3_PLANT_NATURAL"]},
                _make_kridanta_tok("udite", "udita", did("i"), "KTA", "KARTA", 7, "M", upas=["ud"]),
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "grAmaM", "stem": "grAma", "vib": 2, "linga": "M", "ont": ["O6_PLACE_SPACE"]},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("udite->sUrye:KARTA", lambda p: _has(p, "udite", "sUrye", "KARTA")),
             ("gacCati->udite:SATI_SAPTAMI", lambda p: _has(p, "gacCati", "udite", "SATI_SAPTAMI_FRAME")),
             ("gacCati->rAmaH:KARTA", lambda p: _has(p, "gacCati", "rAmaH", "KARTA")),
             ("gacCati->grAmaM:KARMA", lambda p: _has(p, "gacCati", "grAmaM", "KARMA"))],
            False,
        ),
        (
            "M. Real Classical Shloka/Prose", "M07_RAMAH_SHASTRA_MASAM_PATHATI",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "mAsaM", "stem": "mAsa", "vib": 2, "linga": "M", "ont": ["O7_TIME_KALA"]},
                {"surf": "SAstraM", "stem": "SAstra", "vib": 2, "linga": "N", "ont": ["O12_KNOWLEDGE_SPEECH"]},
                _make_tinanta_tok("paWati", did("paW"), "SAKARMAKA", "KARTA"),
            ],
            [("paWati->mAsaM:ATYANTASAMYOGA", lambda p: _has(p, "paWati", "mAsaM", "ATYANTASAMYOGA_KALA_ADHVA")),
             ("paWati->SAstraM:KARMA", lambda p: _has(p, "paWati", "SAstraM", "KARMA")),
             ("paWati->rAmaH:KARTA", lambda p: _has(p, "paWati", "rAmaH", "KARTA"))],
            False,
        ),
    ]
    return suite


def get_v71_unseen_ashtadhyayi_suite(engine: PaniniEngine) -> List[Tuple[str, str, List[dict], List[Tuple[str, Callable]], bool]]:
    """
    v7.1 Acceptance Gate & Unseen 8-Family Ashtadhyayi Coverage Suite (ALL evaluated
    strictly with REAL fixed `amarakosha_ontology.json` — ZERO oracle ontology swapping!):
      - Usage-Team target regressions: A02 (vidyAlayaM gataH), B02 (satyaM vacanaM + satyaM uktvA),
        J03 (mama kAryaM kartavyam), J04 (kavInAM kAlidAsaH SrezWaH), L04 (narezu rAmaH uttamaH),
        I02 (yatra DUmaH tatra vahniH asti), M01 (full Rama-Raksha shloka)
      - Unseen 8-Family Ashtadhyayi & Scaling: 4-Kriya A+gam return chain (vyADaH),
        2.3.21 predicate apposition (muniH jawABiH tApasaH dfSyate), 2.3.20 angavikara,
        Upgrade 4 (non-V7 Sakarmaka SHATRI, ca coordination, Akarmaka vi+kas),
        ADV2_5KRIYA_SCALING (5-Kriya sequential chain!)
    """
    EXACT = {"rac": "DHATU:10.0403", "as": "DHATU:02.0060", "kas": "DHATU:01.0996"}

    def did(root: str) -> str:
        if root in EXACT:
            return EXACT[root]
        c = engine.dhatu_lookup.get(root) or []
        return c[0] if c else "DHATU:01.0001"

    return [
        (
            "V71-1. Upgrade 1 Fixed Ont (A02)", "V71_A02_VIDYALAYAM_GATAH",
            [
                {"surf": "bAlakaH", "stem": "bAlaka", "vib": 1, "linga": "M"},
                {"surf": "BojanaM", "stem": "Bojana", "vib": 2, "linga": "N"},
                _make_kridanta_tok("kftvA", "kftvA", did("kf"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "vidyAlayaM", "stem": "vidyAlaya", "vib": 2, "linga": "M"},
                _make_kridanta_tok("gataH", "gata", did("gam"), "KTA", "KARTA", 1, "M"),
            ],
            [("kftvA->BojanaM:KARMA", lambda p: _has(p, "kftvA", "BojanaM", "KARMA")),
             ("gataH->vidyAlayaM:KARMA", lambda p: _has(p, "gataH", "vidyAlayaM", "KARMA")),
             ("gataH->bAlakaH:KARTA", lambda p: _has(p, "gataH", "bAlakaH", "KARTA"))],
            True,
        ),
        (
            "V71-2. Upgrade 2 Fixed Ont Polysemy (B02)", "V71_B02_SATYAM_VACANAM_FIXED",
            [
                {"surf": "paRqitaH", "stem": "paRqita", "vib": 1, "linga": "M"},
                {"surf": "satyaM", "stem": "satya", "vib": 2, "linga": "N"},
                {"surf": "vacanaM", "stem": "vacana", "vib": 2, "linga": "N"},
                _make_tinanta_tok("vadati", did("vad"), "SAKARMAKA", "KARTA"),
            ],
            [("vacanaM->satyaM:VISHESHANA", lambda p: _has(p, "vacanaM", "satyaM", "VISHESHANA_ATTRIBUTIVE")),
             ("vadati->vacanaM:KARMA", lambda p: _has(p, "vadati", "vacanaM", "KARMA")),
             ("vadati->paRqitaH:KARTA", lambda p: _has(p, "vadati", "paRqitaH", "KARTA"))],
            True,
        ),
        (
            "V71-2. Upgrade 2 Fixed Ont Polysemy (B02)", "V71_B02b_SATYAM_UKTVA_YASHAH",
            [
                {"surf": "paRqitaH", "stem": "paRqita", "vib": 1, "linga": "M"},
                {"surf": "satyaM", "stem": "satya", "vib": 2, "linga": "N"},
                _make_kridanta_tok("uktvA", "uktvA", did("vac"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "yaSaH", "stem": "yaSas", "vib": 2, "linga": "N"},
                _make_tinanta_tok("laBate", did("laB"), "SAKARMAKA", "KARTA"),
            ],
            [("uktvA->satyaM:KARMA", lambda p: _has(p, "uktvA", "satyaM", "KARMA")),
             ("laBate->yaSaH:KARMA", lambda p: _has(p, "laBate", "yaSaH", "KARMA")),
             ("laBate->paRqitaH:KARTA", lambda p: _has(p, "laBate", "paRqitaH", "KARTA"))],
            True,
        ),
        (
            "V71-3A. Panini 2.3.71 Kritya V6 (J03)", "V71_J03_MAMA_KARYAM_KARTAVYAM",
            [
                {"surf": "mama", "stem": "asmad", "vib": 6, "linga": "M"},
                {"surf": "kAryaM", "stem": "kArya", "vib": 1, "linga": "N"},
                _make_kridanta_tok("kartavyam", "kartavya", did("kf"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "N"),
            ],
            [("kartavyam->mama:KARTA", lambda p: _has(p, "kartavyam", "mama", "KARTA")),
             ("kartavyam->kAryaM:KARMA", lambda p: _has(p, "kartavyam", "kAryaM", "KARMA"))],
            True,
        ),
        (
            "V71-3A. Panini 2.3.71 Kritya V6 (J03)", "V71_J03b_TAVA_GRANTHAH_PATHITAVYAH",
            [
                {"surf": "tava", "stem": "yuzmad", "vib": 6, "linga": "M"},
                {"surf": "granTaH", "stem": "granTa", "vib": 1, "linga": "M"},
                _make_kridanta_tok("paWitavyaH", "paWitavya", did("paW"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "M"),
            ],
            [("paWitavyaH->tava:KARTA", lambda p: _has(p, "paWitavyaH", "tava", "KARTA")),
             ("paWitavyaH->granTaH:KARMA", lambda p: _has(p, "paWitavyaH", "granTaH", "KARMA"))],
            True,
        ),
        (
            "V71-3A. Panini 2.3.71 Kritya V6 (J03)", "V71_J03c_RAMASYA_VACANAM_SHROTAVYAM",
            [
                {"surf": "rAmasya", "stem": "rAma", "vib": 6, "linga": "M"},
                {"surf": "vacanaM", "stem": "vacana", "vib": 1, "linga": "N"},
                _make_kridanta_tok("Srotavyam", "Srotavya", did("Sru"), "KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", 1, "N"),
            ],
            [("Srotavyam->rAmasya:KARTA", lambda p: _has(p, "Srotavyam", "rAmasya", "KARTA")),
             ("Srotavyam->vacanaM:KARMA", lambda p: _has(p, "Srotavyam", "vacanaM", "KARMA"))],
            True,
        ),
        (
            "V71-3B. Panini 2.3.41 Nirdharana (J04/L04)", "V71_J04_KAVINAM_KALIDASAH_SHRESHTHAH",
            [
                {"surf": "kavInAm", "stem": "kavi", "vib": 6, "linga": "M", "vac": 3},
                {"surf": "kAlidAsaH", "stem": "kAlidAsa", "vib": 1, "linga": "M"},
                {"surf": "SrezWaH", "stem": "SrezWa", "vib": 1, "linga": "M"},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("SrezWaH->kavInAm:NIRDHARANA", lambda p: _has(p, "SrezWaH", "kavInAm", "NIRDHARANA")),
             ("asti->kAlidAsaH:KARTA", lambda p: _has(p, "asti", "kAlidAsaH", "KARTA"))],
            True,
        ),
        (
            "V71-3B. Panini 2.3.41 Nirdharana (J04/L04)", "V71_L04_NARESHU_RAMAH_UTTAMAH",
            [
                {"surf": "narezu", "stem": "nara", "vib": 7, "linga": "M", "vac": 3},
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M"},
                {"surf": "uttamaH", "stem": "uttama", "vib": 1, "linga": "M"},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("uttamaH->narezu:NIRDHARANA", lambda p: _has(p, "uttamaH", "narezu", "NIRDHARANA")),
             ("asti->rAmaH:KARTA", lambda p: _has(p, "asti", "rAmaH", "KARTA"))],
            True,
        ),
        (
            "V71-3B. Panini 2.3.41 Nirdharana (J04/L04)", "V71_L04b_PARVATESHU_HIMALAYAH",
            [
                {"surf": "parvatezu", "stem": "parvata", "vib": 7, "linga": "M", "vac": 3},
                {"surf": "himAlayaH", "stem": "himAlaya", "vib": 1, "linga": "M"},
                {"surf": "unnatatamaH", "stem": "unnatatama", "vib": 1, "linga": "M"},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("unnatatamaH->parvatezu:NIRDHARANA", lambda p: _has(p, "unnatatamaH", "parvatezu", "NIRDHARANA")),
             ("asti->himAlayaH:KARTA", lambda p: _has(p, "asti", "himAlayaH", "KARTA"))],
            True,
        ),
        (
            "V71-3C. 4/5-Kriya Chains & Rama-Raksha (M01)", "V71_M01_RAMA_RAKSHA_FULL",
            [
                {"surf": "ApadAm", "stem": "Apad", "vib": 6, "linga": "F", "vac": 3},
                _make_kridanta_tok("apahartAraM", "apahartf", did("hf"), "TRIN_NVUL", "KARTA", 2, "M", upas=["apa"]),
                _make_kridanta_tok("dAtAraM", "dAtf", did("dA"), "TRIN_NVUL", "KARTA", 2, "M"),
                {"surf": "sarvasampadAm", "stem": "sarvasampad", "vib": 6, "linga": "F", "vac": 3, "compound_split_slp1": ["sarva", "sampad"]},
                {"surf": "SrIrAmaM", "stem": "SrIrAma", "vib": 2, "linga": "M", "compound_split_slp1": ["SrI", "rAma"]},
                _make_tinanta_tok("namAmi", did("nam"), "SAKARMAKA", "KARTA", pur=3),
            ],
            [("apahartAraM->ApadAm:KARMA", lambda p: _has(p, "apahartAraM", "ApadAm", "KARMA")),
             ("dAtAraM->sarvasampadAm:KARMA", lambda p: _has(p, "dAtAraM", "sarvasampadAm", "KARMA")),
             ("namAmi->SrIrAmaM:KARMA", lambda p: _has(p, "namAmi", "SrIrAmaM", "KARMA"))],
            True,
        ),
        (
            "V71-3C. 4/5-Kriya Chains & Rama-Raksha (M01)", "V71_3C_4KRIYA_VYADHA_AGAM",
            [
                {"surf": "vyADaH", "stem": "vyADa", "vib": 1, "linga": "M"},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N"},
                _make_kridanta_tok("gatvA", "gatvA", did("gam"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "mfgaM", "stem": "mfga", "vib": 2, "linga": "M"},
                _make_kridanta_tok("hatvA", "hatvA", did("han"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "mAMsaM", "stem": "mAMsa", "vib": 2, "linga": "N"},
                _make_kridanta_tok("gfhItvA", "gfhItvA", did("grah"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "gfhaM", "stem": "gfha", "vib": 2, "linga": "N"},
                _make_tinanta_tok("AgacCati", did("gam"), "SAKARMAKA", "KARTA", upas=["A"]),
            ],
            [("gatvA->vanaM:KARMA", lambda p: _has(p, "gatvA", "vanaM", "KARMA")),
             ("hatvA->mfgaM:KARMA", lambda p: _has(p, "hatvA", "mfgaM", "KARMA")),
             ("gfhItvA->mAMsaM:KARMA", lambda p: _has(p, "gfhItvA", "mAMsaM", "KARMA")),
             ("AgacCati->gfhaM:KARMA", lambda p: _has(p, "AgacCati", "gfhaM", "KARMA")),
             ("AgacCati->vyADaH:KARTA", lambda p: _has(p, "AgacCati", "vyADaH", "KARTA"))],
            True,
        ),
        (
            "V71-3C. 4/5-Kriya Chains & Rama-Raksha (M01)", "ADV2_5KRIYA_SCALING",
            [
                {"surf": "rAmaH", "stem": "rAma", "vib": 1, "linga": "M"},
                {"surf": "vanaM", "stem": "vana", "vib": 2, "linga": "N"},
                _make_kridanta_tok("gatvA", "gatvA", did("gam"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "rAvaRaM", "stem": "rAvaRa", "vib": 2, "linga": "M"},
                _make_kridanta_tok("hatvA", "hatvA", did("han"), "KTVA_LYAP", "KARTA", 0, "AVY"),
                {"surf": "sItAm", "stem": "sItA", "vib": 2, "linga": "F"},
                _make_kridanta_tok("AnIya", "AnIya", did("nI"), "KTVA_LYAP", "KARTA", 0, "AVY", upas=["A"]),
                {"surf": "rAjyaM", "stem": "rAjya", "vib": 2, "linga": "N"},
                _make_kridanta_tok("prApya", "prApya", did("Ap"), "KTVA_LYAP", "KARTA", 0, "AVY", upas=["pra"]),
                {"surf": "DarmaM", "stem": "Darma", "vib": 2, "linga": "M"},
                _make_tinanta_tok("rakzati", did("rakz"), "SAKARMAKA", "KARTA"),
            ],
            [("gatvA->vanaM:KARMA", lambda p: _has(p, "gatvA", "vanaM", "KARMA")),
             ("hatvA->rAvaRaM:KARMA", lambda p: _has(p, "hatvA", "rAvaRaM", "KARMA")),
             ("AnIya->sItAm:KARMA", lambda p: _has(p, "AnIya", "sItAm", "KARMA")),
             ("prApya->rAjyaM:KARMA", lambda p: _has(p, "prApya", "rAjyaM", "KARMA")),
             ("rakzati->DarmaM:KARMA", lambda p: _has(p, "rakzati", "DarmaM", "KARMA")),
             ("rakzati->rAmaH:KARTA", lambda p: _has(p, "rakzati", "rAmaH", "KARTA"))],
            True,
        ),
        (
            "V71-3D. Correlatives & 2.3.20/21 (I02)", "V71_I02_YATRA_DHUMAH_TATRA_VAHNIH",
            [
                {"surf": "yatra", "stem": "yatra", "vib": 0, "linga": "AVY"},
                {"surf": "DUmaH", "stem": "DUma", "vib": 1, "linga": "M"},
                {"surf": "tatra", "stem": "tatra", "vib": 0, "linga": "AVY"},
                {"surf": "vahniH", "stem": "vahni", "vib": 1, "linga": "M"},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("NO_VISHESHANA_DHUMA_VAHNI", lambda p: not _has(p, "vahniH", "DUmaH", "VISHESHANA_ATTRIBUTIVE") and not _has(p, "DUmaH", "vahniH", "VISHESHANA_ATTRIBUTIVE")),
             ("NO_APPOS_DHUMA_VAHNI", lambda p: not _has(p, "vahniH", "DUmaH", "APPOSITION") and not _has(p, "DUmaH", "vahniH", "APPOSITION")),
             ("asti->vahniH_or_DUmaH:KARTA", lambda p: _has(p, "asti", "vahniH", "KARTA") or _has(p, "asti", "DUmaH", "KARTA"))],
            True,
        ),
        (
            "V71-3D. Correlatives & 2.3.20/21 (I02)", "V71_3D_2_3_21_MUNI_JATABHIH_TAPASAH",
            [
                {"surf": "muniH", "stem": "muni", "vib": 1, "linga": "M"},
                {"surf": "jawABiH", "stem": "jawA", "vib": 3, "linga": "F", "vac": 3},
                {"surf": "tApasaH", "stem": "tApasa", "vib": 1, "linga": "M"},
                _make_tinanta_tok("dfSyate", did("dfS"), "SAKARMAKA", "KARMA"),
            ],
            [("dfSyate->tApasaH:VIDHEYA", lambda p: _has(p, "dfSyate", "tApasaH", "VIDHEYA_VISHESHANA")),
             ("dfSyate->muniH:KARMA", lambda p: _has(p, "dfSyate", "muniH", "KARMA")),
             ("dfSyate->jawABiH:LAKSHANA", lambda p: _has(p, "dfSyate", "jawABiH", "ITTHAMBHUTA_LAKSHANA"))],
            True,
        ),
        (
            "V71-3D. Correlatives & 2.3.20/21 (I02)", "V71_3D_2_3_20_ANGAVIKARA_KANA",
            [
                {"surf": "naraH", "stem": "nara", "vib": 1, "linga": "M"},
                {"surf": "akzRA", "stem": "akzi", "vib": 3, "linga": "N"},
                {"surf": "kARaH", "stem": "kARa", "vib": 1, "linga": "M"},
                _make_tinanta_tok("asti", did("as"), "AKARMAKA", "KARTA"),
            ],
            [("asti->akzRA:ANGAVIKARA", lambda p: _has(p, "asti", "akzRA", "ANGAVIKARA")),
             ("asti->naraH:KARTA", lambda p: _has(p, "asti", "naraH", "KARTA"))],
            True,
        ),
        (
            "V71-4. Upgrade 4 Solver Parity", "V71_UP4_SHATRI_PATHAN_PATHAM",
            [
                {"surf": "bAlaH", "stem": "bAla", "vib": 1, "linga": "M"},
                {"surf": "granTaM", "stem": "granTa", "vib": 2, "linga": "M"},
                _make_kridanta_tok("paWan", "paWat", did("paW"), "SHATRI", "KARTA", 1, "M"),
                {"surf": "grAmaM", "stem": "grAma", "vib": 2, "linga": "M"},
                _make_tinanta_tok("gacCati", did("gam"), "SAKARMAKA", "KARTA"),
            ],
            [("paWan->granTaM:KARMA", lambda p: _has(p, "paWan", "granTaM", "KARMA")),
             ("gacCati->grAmaM:KARMA", lambda p: _has(p, "gacCati", "grAmaM", "KARMA")),
             ("gacCati->bAlaH:KARTA", lambda p: _has(p, "gacCati", "bAlaH", "KARTA"))],
            True,
        ),
        (
            "V71-4. Upgrade 4 Solver Parity", "V71_UP4_COORD_CA_HARIM_GURUM",
            [
                {"surf": "hariM", "stem": "hari", "vib": 2, "linga": "M"},
                {"surf": "guruM", "stem": "guru", "vib": 2, "linga": "M"},
                {"surf": "ca", "stem": "ca", "vib": 0, "linga": "AVY"},
                _make_tinanta_tok("namAmi", did("nam"), "SAKARMAKA", "KARTA", pur=3),
            ],
            [("namAmi->hariM:KARMA", lambda p: _has(p, "namAmi", "hariM", "KARMA")),
             ("namAmi->guruM:KARMA", lambda p: _has(p, "namAmi", "guruM", "KARMA")),
             ("namAmi->ca:COORD", lambda p: _has(p, "namAmi", "ca", "COORDINATION_CA_VA"))],
            True,
        ),
        (
            "V71-4. Upgrade 4 Solver Parity", "V71_UP1_AKARMAKA_KAMALAM_VIKASATI",
            [
                {"surf": "kamalaM", "stem": "kamala", "vib": 1, "linga": "N"},
                _make_tinanta_tok("vikasati", did("kas"), "AKARMAKA", "KARTA", upas=["vi"]),
            ],
            [("vikasati->kamalaM:KARTA", lambda p: _has(p, "vikasati", "kamalaM", "KARTA"))],
            False,
        ),
    ]


def _permute_record(rec: dict, perm: List[int]) -> dict:
    """Permutes rec['tokens'] cleanly without touching any token content."""
    toks = [dict(rec["tokens"][i]) for i in perm]
    for new_i, t in enumerate(toks):
        t["index"] = new_i
        t["token_id"] = f"t{new_i}"
    return {"meta": rec["meta"], "tokens": toks}


def _edge_signature(parsed: dict) -> Tuple[Tuple[str, str, str], ...]:
    """Order-independent edge set signature (src_surf, dst_surf, label) for bitwise invariance check."""
    return tuple(sorted((e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in parsed["edges"]))


def run_v7_audit(runner: PaniniGraphV7Runner, engine: PaniniEngine, tag: str = "v7") -> dict:
    suite = get_13_family_suite(engine)
    rng = random.Random(2026)

    fam_stats = defaultdict(lambda: {"n": 0, "raw_pass": 0, "full_pass": 0, "canon_n": 0, "canon_raw": 0, "canon_full": 0, "scram_n": 0, "scram_raw": 0, "scram_full": 0})
    perm_invariance_violations = 0
    failures_full = []
    failures_raw = []

    for fam, cid, spec, checks, do_scram in suite:
        base_rec = build_clean_v7_record(engine, cid, spec, use_fixed_amarakosha=True)
        T = len(spec)
        # Canonical + 2 deterministic non-identity scrambles
        orders = [("CANON", list(range(T)))]
        if do_scram and T >= 3:
            seen_o = {tuple(range(T))}
            for s_idx in range(1, 3):
                for _ in range(30):
                    p = list(range(T))
                    rng.shuffle(p)
                    if tuple(p) not in seen_o:
                        seen_o.add(tuple(p))
                        orders.append((f"SCRAM{s_idx}", p))
                        break

        canon_sig_raw = None
        canon_sig_full = None
        for ord_name, perm in orders:
            rec_use = base_rec if ord_name == "CANON" else _permute_record(base_rec, perm)
            p_raw = runner.parse_record(rec_use, mode="raw")
            p_full = runner.parse_record(rec_use, mode="full")

            sig_raw = _edge_signature(p_raw)
            sig_full = _edge_signature(p_full)
            if ord_name == "CANON":
                canon_sig_raw = sig_raw
                canon_sig_full = sig_full
            else:
                if sig_raw != canon_sig_raw or sig_full != canon_sig_full:
                    perm_invariance_violations += 1

            ok_raw = all(cfn(p_raw) for _, cfn in checks)
            ok_full = all(cfn(p_full) for _, cfn in checks)

            st = fam_stats[fam]
            st["n"] += 1
            st["raw_pass"] += int(ok_raw)
            st["full_pass"] += int(ok_full)
            if ord_name == "CANON":
                st["canon_n"] += 1; st["canon_raw"] += int(ok_raw); st["canon_full"] += int(ok_full)
            else:
                st["scram_n"] += 1; st["scram_raw"] += int(ok_raw); st["scram_full"] += int(ok_full)

            if not ok_full and ord_name == "CANON":
                failures_full.append({
                    "id": cid, "fam": fam,
                    "edges": [(e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in p_full["edges"]],
                    "missed": [cn for cn, cfn in checks if not cfn(p_full)],
                })
            if not ok_raw and ord_name == "CANON":
                failures_raw.append({
                    "id": cid, "fam": fam,
                    "edges": [(e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in p_raw["edges"]],
                    "missed": [cn for cn, cfn in checks if not cfn(p_raw)],
                })

    # --- v7.1 UNSEEN ASHTADHYAYI + ACCEPTANCE GATE SUITE (ZERO ORACLE ONTOLOGY!) ---
    v71_suite = get_v71_unseen_ashtadhyayi_suite(engine)
    v71_total = v71_full_pass = v71_raw_pass = 0
    v71_case_results = {}
    v71_failures = []
    for fam, cid, spec, checks, do_scram in v71_suite:
        base_rec = build_clean_v7_record(engine, cid, spec, use_fixed_amarakosha=True)
        T = len(spec)
        orders = [("CANON", list(range(T)))]
        if do_scram and T >= 3:
            seen_o = {tuple(range(T))}
            for s_idx in range(1, 3):
                for _ in range(30):
                    p = list(range(T))
                    rng.shuffle(p)
                    if tuple(p) not in seen_o:
                        seen_o.add(tuple(p))
                        orders.append((f"SCRAM{s_idx}", p))
                        break
        canon_sig_f = None
        c_ok_all = True
        c_raw_all = True
        for ord_name, perm in orders:
            rec_use = base_rec if ord_name == "CANON" else _permute_record(base_rec, perm)
            p_raw = runner.parse_record(rec_use, mode="raw")
            p_full = runner.parse_record(rec_use, mode="full")
            sf = _edge_signature(p_full)
            if ord_name == "CANON":
                canon_sig_f = sf
            elif sf != canon_sig_f:
                perm_invariance_violations += 1
            ok_r = all(cfn(p_raw) for _, cfn in checks)
            ok_f = all(cfn(p_full) for _, cfn in checks)
            v71_total += 1
            v71_raw_pass += int(ok_r)
            v71_full_pass += int(ok_f)
            c_ok_all = c_ok_all and ok_f
            c_raw_all = c_raw_all and ok_r
            if not ok_f and ord_name == "CANON":
                v71_failures.append({
                    "id": cid, "fam": fam,
                    "edges": [(e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in p_full["edges"]],
                    "missed": [cn for cn, cfn in checks if not cfn(p_full)],
                })
        v71_case_results[cid] = {"full_pass": c_ok_all, "raw_pass": c_raw_all}

    # --- 204-PERMUTATION LIVE REGRESSION SUITE ---
    perm204_cases = [
        x for x in suite if x[1] in {
            "A01_KTVA_KTA_PASSIVE", "A02_KTVA_KTAVATU", "A03_TUMUN_KTAVATU",
            "B01_SATYAM_ADJ_VACANAM", "B03_MADHURAM_ADJ_PHALAM", "B05_SHIGHRAM_ADV_WITH_KARMA",
            "C01_RAME_CITRAKUTAM_GATE_DASHARATHA_SVARGAM", "C02_KTVA_SAME_DFSH",
            "D01_2KTVA_TIN_RAMAYANA", "D02_KTVA_TUMUN_TIN_SHASTRA",
            "E01_PASSIVE_KARTA_KARANA", "E03_V3_HETU_BHAYENA", "G01_NILAM_UTPALAM_2K",
            "H01_RAJAPUTRAH_VANAM_GACCHATI", "J01_JANYAJANAKA_DASHARATHASYA_PUTRAH",
            "K01_DVIKARMAKA_DUH", "L04_SATI_SAPTAMI_RATRIBHOJANE",
        }
    ]
    p204_total, p204_pass, p204_raw_pass = 0, 0, 0
    for fam, cid, spec, checks, _ in perm204_cases:
        base_rec = build_clean_v7_record(engine, cid, spec, use_fixed_amarakosha=True)
        T = len(spec)
        all_perms = list(itertools.permutations(range(T))) if T <= 4 else None
        if all_perms and len(all_perms) <= 12:
            chosen_perms = [list(p) for p in all_perms]
            while len(chosen_perms) < 12:
                chosen_perms.append(list(all_perms[len(chosen_perms) % len(all_perms)]))
        else:
            chosen_perms = [list(range(T))]
            seen_p = {tuple(range(T))}
            while len(chosen_perms) < 12:
                p = list(range(T))
                rng.shuffle(p)
                if tuple(p) not in seen_p:
                    seen_p.add(tuple(p))
                    chosen_perms.append(p)
        for p in chosen_perms:
            rec_p = _permute_record(base_rec, p)
            pr = runner.parse_record(rec_p, mode="raw")
            pf = runner.parse_record(rec_p, mode="full")
            p204_total += 1
            p204_raw_pass += int(all(cfn(pr) for _, cfn in checks))
            p204_pass += int(all(cfn(pf) for _, cfn in checks))

    # Print formatted table matching V7_ARCHITECTURE_SPEC.txt Section 2 (REAL FIXED ONTOLOGY!)
    print(f"\n================ UNMASKED 13-FAMILY AUDIT (FIXED ONT) [{tag}] ================", flush=True)
    print(f"{'Family':34s} {'N':>4s} {'v7-RAW':>8s} {'v7-FULL':>8s} {'Canon':>8s} {'Scram':>8s}", flush=True)
    print("-" * 74, flush=True)
    tot_n = tot_raw = tot_full = tot_cn = tot_cf = tot_sn = tot_sf = tot_cr = tot_sr = 0
    fam_summary = {}
    for fam in sorted(fam_stats.keys()):
        s = fam_stats[fam]
        raw_p = 100.0 * s["raw_pass"] / max(1, s["n"])
        full_p = 100.0 * s["full_pass"] / max(1, s["n"])
        c_p = 100.0 * s["canon_full"] / max(1, s["canon_n"])
        sc_p = 100.0 * s["scram_full"] / max(1, s["scram_n"]) if s["scram_n"] > 0 else c_p
        print(f"{fam:34s} {s['n']:4d} {raw_p:7.1f}% {full_p:7.1f}% {c_p:7.1f}% {sc_p:7.1f}%", flush=True)
        fam_summary[fam] = {"n": s["n"], "raw_pct": round(raw_p, 1), "full_pct": round(full_p, 1), "canon_pct": round(c_p, 1), "scram_pct": round(sc_p, 1)}
        tot_n += s["n"]; tot_raw += s["raw_pass"]; tot_full += s["full_pass"]
        tot_cn += s["canon_n"]; tot_cf += s["canon_full"]; tot_cr += s["canon_raw"]
        tot_sn += s["scram_n"]; tot_sf += s["scram_full"]; tot_sr += s["scram_raw"]

    ov_raw = 100.0 * tot_raw / max(1, tot_n)
    ov_full = 100.0 * tot_full / max(1, tot_n)
    ov_cf = 100.0 * tot_cf / max(1, tot_cn)
    ov_sf = 100.0 * tot_sf / max(1, tot_sn)
    ov_cr = 100.0 * tot_cr / max(1, tot_cn)
    ov_sr = 100.0 * tot_sr / max(1, tot_sn)
    p204_pct = 100.0 * p204_pass / max(1, p204_total)
    p204_raw_pct = 100.0 * p204_raw_pass / max(1, p204_total)
    v71_full_pct = 100.0 * v71_full_pass / max(1, v71_total)
    v71_raw_pct = 100.0 * v71_raw_pass / max(1, v71_total)

    print("-" * 74, flush=True)
    print(f"{'OVERALL (130 tests)':34s} {tot_n:4d} {ov_raw:7.1f}% {ov_full:7.1f}% {ov_cf:7.1f}% {ov_sf:7.1f}%", flush=True)
    print(f"  Canonical RAW={ov_cr:.1f}% FULL={ov_cf:.1f}% | Scrambled RAW={ov_sr:.1f}% FULL={ov_sf:.1f}% | PermViol={perm_invariance_violations}", flush=True)
    print(f"  204-Permutation Regression Suite: FULL={p204_pass}/{p204_total} ({p204_pct:.1f}%) | RAW={p204_raw_pass}/{p204_total} ({p204_raw_pct:.1f}%)", flush=True)
    print(f"  v7.1 Unseen Ashtadhyayi + 5-Kriya Suite: FULL={v71_full_pass}/{v71_total} ({v71_full_pct:.1f}%) | RAW={v71_raw_pass}/{v71_total} ({v71_raw_pct:.1f}%)", flush=True)

    if failures_full:
        print("\nFULL-PIPELINE FAILURES (13-Family Canonical):", flush=True)
        for fl in failures_full:
            print(f"  [FAIL-FULL] {fl['id']} ({fl['fam']}): missed={fl['missed']} | edges={fl['edges']}", flush=True)
    if v71_failures:
        print("\nv7.1 ASHTADHYAYI SUITE FAILURES (Canonical):", flush=True)
        for fl in v71_failures:
            print(f"  [FAIL-V71]  {fl['id']} ({fl['fam']}): missed={fl['missed']} | edges={fl['edges']}", flush=True)
    if failures_raw:
        print(f"\nRAW-NEURAL FAILURES (13-Family Canonical, {len(failures_raw)} cases):", flush=True)
        for fl in failures_raw[:15]:
            print(f"  [FAIL-RAW]  {fl['id']} ({fl['fam']}): missed={fl['missed']}", flush=True)

    # Check ALL Ship Gates V7.1
    gates = {
        "GATE_V7_1_perm_0pct": (perm_invariance_violations == 0),
        "GATE_V7_2_famA_ge_95": fam_summary["A. 0-Tinanta Multi-Kriya"]["full_pct"] >= 95.0,
        "GATE_V7_3_famD_ge_85": fam_summary["D. 3-Kriya Complex"]["full_pct"] >= 85.0,
        "GATE_V7_3_famC_ge_85": fam_summary["C. Same-Verb 2-Kriya"]["full_pct"] >= 85.0,
        "GATE_V7_4_famB_ge_90": fam_summary["B. Polysemous Adj/Adv/Noun"]["full_pct"] >= 90.0,
        "GATE_V7_4_famG_ge_90": fam_summary["G. True Adj Inside 2-Kriya"]["full_pct"] >= 90.0,
        "GATE_V7_4_famJ_ge_90": fam_summary["J. 5-Way Shashthi (V6)"]["full_pct"] >= 90.0,
        "GATE_V7_5_famL_ge_90": fam_summary["L. 4-Way Saptami (V7)"]["full_pct"] >= 90.0,
        "GATE_V7_5_famM_raw_ge_95": fam_summary["M. Real Classical Shloka/Prose"]["raw_pct"] >= 95.0,
        "GATE_V7_6_perm204_100": (p204_pass == p204_total),
        "GATE_V7_1_overall_full_ge_95": ov_full >= 95.0,
        "GATE_V7_1_overall_raw_ge_85": ov_raw >= 85.0,
        "GATE_V7_1_targets_100": len(v71_failures) == 0,
    }
    print(f"\nSHIP GATES [{tag}]: {gates}", flush=True)
    return {
        "tag": tag,
        "fixed_ontology_no_oracle": True,
        "overall": {"n": tot_n, "raw_pct": round(ov_raw, 2), "full_pct": round(ov_full, 2), "canon_full_pct": round(ov_cf, 2), "scram_full_pct": round(ov_sf, 2), "canon_raw_pct": round(ov_cr, 2), "scram_raw_pct": round(ov_sr, 2), "perm_violations": perm_invariance_violations},
        "perm204": {"pass": p204_pass, "raw_pass": p204_raw_pass, "total": p204_total, "full_pct": round(p204_pct, 2), "raw_pct": round(p204_raw_pct, 2)},
        "v71_unseen_suite": {"pass": v71_full_pass, "raw_pass": v71_raw_pass, "total": v71_total, "full_pct": round(v71_full_pct, 2), "raw_pct": round(v71_raw_pct, 2), "cases": v71_case_results, "failures": v71_failures},
        "families": fam_summary,
        "failures_full": failures_full,
        "failures_raw": failures_raw,
        "gates": gates,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--onnx", type=str, default=None)
    ap.add_argument("--lambda-h3", type=float, default=0.85)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    engine = PaniniEngine(load_kosha=True)
    d_vocab, p_vocab = build_or_load_vocabs()
    dhatu_meta = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
    ont_map = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))

    if args.onnx:
        runner = PaniniGraphV7Runner.from_onnx(args.onnx, d_vocab, p_vocab, ont_map, dhatu_meta, lambda_h3=args.lambda_h3)
        tag = Path(args.onnx).name
    else:
        runner = PaniniGraphV7Runner.from_checkpoint(args.checkpoint, d_vocab, p_vocab, ont_map, dhatu_meta, device="cpu", lambda_h3=args.lambda_h3)
        tag = Path(args.checkpoint).parent.name

    res = run_v7_audit(runner, engine, tag=tag)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
