#!/usr/bin/env python3
"""
stage5_build_v5_dataset.py — PaniniGraph-70M v5.0 Targeted Data Expansion & Structural Long-Sentence Upgrade.

Reads immutable splits_v4/ -> writes harmonized splits/ (keeping ALL 5 eval splits
val, test, ood_shloka, ood_shastra, scrambled_multikriya_stress 100% untouched & locked!).

Strict ZERO self-distillation from v3/v4 checkpoints (per v5_upgrade_prompt.txt REQ-3)
and strict ZERO leakage against ALL 5 eval splits + 27 held-out OOD works!

Additions strictly into train.jsonl:
  0. Unused real human gold VST (uoh_stbc_sandp/data/ud_pos_ner_dp_train_VST) — ~250-292 gold trees.
  1. REQ-2a (AMB-14, SUTRA:2.3.5): >= 2,600 Kala/Adhva Atyantasamyoga V2 vs overt V2 Karma pairs
     (canonical + scrambled + EDGE_LABEL_CONFUSION negatives, Amarakosha O7/O8 grounded).
  2. REQ-2b (AMB-38, SUTRA:2.3.2): >= 2,600 Frozen neuter n.2.1 Kriya-Visheshana vs Neuter V2 Karma
     (+ contrastive true attributive neuter adjectives + WRONG_HEAD_CONFUSION & EDGE_LABEL_CONFUSION negatives).
  3. REQ-2c (AMB-35 / AMB-52): >= 2,600 O10 Quality/Guna vs O1/O2/O3/O6/O9 Dravya head-modifier
     directionality under hyperbaton (explicit anti-inversion WRONG_HEAD_CONFUSION negatives).
  4. REQ-2d: >= 2,400 records:
     - 1,200 Passive Neuter V1/V2 syncretic Karmani pairs (with explicit competing V1+V2 candidates)
     - 1,200 Split Sati-Saptami (SUTRA:2.3.37) hyperbaton pairs (WRONG_HEAD_CONFUSION vs V1 noun)
  5. REQ-3 Structural Long-Sentence & Enumeration Generators (zero teacher noise):
     - 2,500 Shastra Enumerative & Definition Trees (P2-SHAS5-*, 8-22 tok, exact UD first-conjunct COORDINATION_CA_VA)
     - 3,500 Long Classical Kavya Stacked-Visheshana + Multi-Clause Trees (P2-KAVY5-*, 10-22 tok)
     - 2,000 Additional Non-STBC Multi-Kriya Cross-Clause Scrambles (P2-MKSC5-*)
"""
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_V4_DIR = DS_DIR / "splits_v4"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, load_yaml_simple, validate_record_invariants
from coverage_auditor import compute_coverage_cube

from panini_engine import PaniniEngine, clean_slp1
from stage2_ingest_p1 import (
    CASE_UD_TO_INT,
    GEN_UD_TO_CANON,
    NUM_UD_TO_INT,
    TENSE_MOOD_TO_LAKARA,
    assemble_kriya_frames_and_record,
    map_ud_deprel_to_panini,
    pick_or_synthesize_candidate,
)
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl
from stage5_build_v4_dataset import (
    build_vakya_record,
    generate_multikriya_cross_scrambles,
    harmonize_record_conventions,
    make_subanta_token,
    make_tinanta_token as _base_make_tinanta_token,
    permute_record,
)


def make_tinanta_token(engine: PaniniEngine, tid: str, surf: str, *args, **kwargs):
    tok, gold_cid = _base_make_tinanta_token(engine, tid, surf, *args, **kwargs)
    # Attach real Vidyut competing non-TINANTA candidates (e.g. V7 SHATRI homonyms on -ati verbs!)
    # so the unary head learns rock-solid TINANTA vs V7-SHATRI disambiguation!
    if surf.endswith(("ati", "te", "anti", "ante")):
        vc = engine.get_candidates(surf, max_cands=4)
        ci = len(tok["candidates"])
        for c in vc:
            if c["pada_kind"] != "TINANTA":
                cc = copy.deepcopy(c)
                cc["candidate_id"] = f"{tid}-C{ci}"
                tok["candidates"].append(cc)
                ci += 1
                if ci >= 3:
                    break
    return tok, gold_cid


def _surf_key(rec: dict) -> str:
    return " ".join(t["surface_slp1"] for t in rec["tokens"])


def _safe_permute(rec: dict, perm: List[int], new_sid: str, wom: str = "SHLOKA_SCRAMBLED") -> dict:
    r2 = permute_record(rec, perm, new_sid)
    r2["meta"]["word_order_mode"] = wom
    return r2


def _ensure_ont(engine: PaniniEngine, stem: str, required_ont: List[str]) -> List[str]:
    pid = engine.prat_lookup.get(stem, f"PRAT:{stem}:1")
    base = list(engine.prat_meta[pid]["ontology_classes"]) if pid in engine.prat_meta else []
    for o in required_ont:
        if o not in base:
            base.append(o)
    return base


# ---------------------------------------------------------------------------
# 0. REAL HUMAN GOLD VST INGESTION (uoh_stbc_sandp/data/ud_pos_ner_dp_train_VST)
# ---------------------------------------------------------------------------
def ingest_unused_real_gold_vst(
    engine: PaniniEngine,
    seen: Set[str],
    eval_surfaces: Set[str],
    eval_groups: Set[str],
    valid_ambs: Set[str],
) -> List[dict]:
    p = CORP_DIR / "uoh_stbc_sandp/data/ud_pos_ner_dp_train_VST"
    if not p.exists():
        print("  WARN: ud_pos_ner_dp_train_VST not found, skipping.", flush=True)
        return []
    blocks = [b.strip() for b in p.read_text(encoding="utf-8", errors="ignore").strip().split("\n\n") if b.strip()]
    out = []
    seq = 0
    for bi, blk in enumerate(blocks):
        rows = []
        for line in blk.splitlines():
            parts = line.split("\t")
            if len(parts) >= 6 and parts[0].strip().isdigit():
                rows.append(parts)
        if not (2 <= len(rows) <= 35):
            continue
        raw_sk = " ".join(clean_slp1(r[1]) for r in rows if clean_slp1(r[1]))
        if not raw_sk or raw_sk in seen or raw_sk in eval_surfaces:
            continue
        gid = f"VST_V5GOLD_G{bi // 25:04d}"
        if gid in eval_groups:
            continue

        id_to_idx = {int(r[0]): idx for idx, r in enumerate(rows)}
        tokens, nodes = [], []
        any_dev = False
        ok = True
        for idx, r in enumerate(rows):
            surf = clean_slp1(r[1])
            lem = clean_slp1(r[3])
            if not surf:
                ok = False
                break
            feat_col = r[2].strip()
            feats = dict(kv.split("=", 1) for kv in feat_col.split("|") if "=" in kv)
            is_part = feats.get("VerbForm") in ("Part", "Conv", "Inf", "Gdv")
            is_verb = ("Person" in feats or "Mood" in feats) and not is_part
            is_avy = (
                feat_col in ("PART", "ADV", "CCONJ", "SCONJ", "ADP", "INTJ", "Ind")
                or feats.get("VerbForm") in ("Conv", "Inf")
            )
            vib = 0 if is_avy else CASE_UD_TO_INT.get(feats.get("Case", ""), 1)
            vac = 0 if is_avy else NUM_UD_TO_INT.get(feats.get("Number", ""), 1)
            linga = "AVY" if is_avy else GEN_UD_TO_CANON.get(feats.get("Gender", ""), "M")
            voice = "KARMA" if feats.get("Voice") == "Pass" else "KARTA"
            lak = TENSE_MOOD_TO_LAKARA.get((feats.get("Tense", "Pres"), feats.get("Mood", "Ind")), "LAT")
            p_ud = feats.get("Person", "3")
            pur = 3 if p_ud == "1" else (2 if p_ud == "2" else 1)
            krt_cls = (
                "KTVA_LYAP" if feats.get("VerbForm") == "Conv"
                else ("TUMUN" if feats.get("VerbForm") == "Inf"
                      else ("KRITYA_TAVYAT_ANIYAR_YAT" if feats.get("VerbForm") == "Gdv" else "KTA"))
            )
            cands, cid, dev = pick_or_synthesize_candidate(
                engine, surf, lem, is_verb, is_avy, vib, vac, linga, voice, lak, pur,
                is_kridanta=is_part, krt_class=krt_cls, is_samasta=False,
            )
            if dev:
                any_dev = True
            tokens.append({
                "token_id": f"t{idx}", "index": idx, "surface_slp1": surf,
                "quote_span_id": None, "compound_split_slp1": None, "candidates": cands,
            })
            nodes.append({
                "node_id": f"n{idx}", "is_adhyahara": False,
                "token_id": f"t{idx}", "selected_candidate_id": cid, "adhyahara_spec": None,
            })
        if not ok:
            continue

        raw_edges = []
        for idx, r in enumerate(rows):
            try:
                hid = int(r[4])
            except ValueError:
                continue
            dr = r[5].strip()
            if hid == 0 or hid not in id_to_idx or dr in ("punct", "root", "orphan"):
                continue
            s_i = id_to_idx[hid]
            if s_i == idx:
                continue
            dep_c = next(c for c in tokens[idx]["candidates"] if c["candidate_id"] == nodes[idx]["selected_candidate_id"])
            dep_vib = dep_c["subanta"]["pada_vibhakti"] if dep_c.get("subanta") else 0
            head_c = next(c for c in tokens[s_i]["candidates"] if c["candidate_id"] == nodes[s_i]["selected_candidate_id"])
            bkt, lbl, sut = map_ud_deprel_to_panini(dr, dep_vib, tokens[idx]["surface_slp1"], head_c["pada_kind"] == "TINANTA")
            raw_edges.append((s_i, idx, bkt, lbl, sut))

        if not raw_edges:
            continue
        seq += 1
        rec = assemble_kriya_frames_and_record(
            engine, f"P1-VST5-{seq:05d}", gid, "ARSHA_EPIC", "FREE_PROSE",
            tokens, nodes, raw_edges, [], any_dev,
        )
        harmonize_record_conventions(rec)
        sk = _surf_key(rec)
        if sk in seen or sk in eval_surfaces:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 1. REQ-2a: AMB-14 (SUTRA:2.3.5 ATYANTASAMYOGA_KALA_ADHVA vs V2 KARMA)
# ---------------------------------------------------------------------------
def generate_req2a_amb14(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int = 2600,
) -> List[dict]:
    agents = [
        ("rAmaH", "rAma", "M", 1, ["O1_HUMAN_DEVA"]),
        ("bAlaH", "bAla", "M", 1, ["O1_HUMAN_DEVA"]),
        ("CAtraH", "CAtra", "M", 1, ["O1_HUMAN_DEVA"]),
        ("muniH", "muni", "M", 1, ["O1_HUMAN_DEVA"]),
        ("SizyaH", "Sizya", "M", 1, ["O1_HUMAN_DEVA"]),
        ("nfpaH", "nfpa", "M", 1, ["O1_HUMAN_DEVA"]),
        ("kaviH", "kavi", "M", 1, ["O1_HUMAN_DEVA"]),
        ("guruH", "guru", "M", 1, ["O1_HUMAN_DEVA"]),
        ("sItA", "sItA", "F", 1, ["O1_HUMAN_DEVA"]),
        ("kanyA", "kanyA", "F", 1, ["O1_HUMAN_DEVA"]),
        ("paTikaH", "paTika", "M", 1, ["O1_HUMAN_DEVA"]),
        ("sEnikaH", "sEnika", "M", 1, ["O1_HUMAN_DEVA"]),
        ("brAhmaRaH", "brAhmaRa", "M", 1, ["O1_HUMAN_DEVA"]),
        ("rAjA", "rAjan", "M", 1, ["O1_HUMAN_DEVA"]),
        ("devaH", "deva", "M", 1, ["O1_HUMAN_DEVA"]),
        ("vaRik", "vaRij", "M", 1, ["O1_HUMAN_DEVA"]),
        ("yogI", "yogin", "M", 1, ["O1_HUMAN_DEVA"]),
        ("dUtaH", "dUta", "M", 1, ["O1_HUMAN_DEVA"]),
    ]
    time_nouns = [
        ("mAsam", "mAsa", "M", 1, ["O7_TIME_KALA"]),
        ("mAsAn", "mAsa", "M", 3, ["O7_TIME_KALA"]),
        ("varzam", "varza", "N", 1, ["O7_TIME_KALA"]),
        ("varzARi", "varza", "N", 3, ["O7_TIME_KALA"]),
        ("dinam", "dina", "N", 1, ["O7_TIME_KALA"]),
        ("dinAni", "dina", "N", 3, ["O7_TIME_KALA"]),
        ("divasam", "divasa", "M", 1, ["O7_TIME_KALA"]),
        ("rAtrim", "rAtri", "F", 1, ["O7_TIME_KALA"]),
        ("ahorAtram", "ahorAtra", "N", 1, ["O7_TIME_KALA"]),
        ("saMvatsaram", "saMvatsara", "M", 1, ["O7_TIME_KALA"]),
        ("pakzam", "pakza", "M", 1, ["O7_TIME_KALA"]),
        ("muhUrtam", "muhUrta", "M", 1, ["O7_TIME_KALA"]),
        ("kzaRam", "kzaRa", "M", 1, ["O7_TIME_KALA"]),
        ("ftum", "ftu", "M", 1, ["O7_TIME_KALA"]),
        ("zaRmAsAn", "zaRmAsa", "M", 3, ["O7_TIME_KALA"]),
    ]
    path_nouns = [
        ("kroSam", "kroSa", "M", 1, ["O8_PATH_ADHVA"]),
        ("kroSAn", "kroSa", "M", 3, ["O8_PATH_ADHVA"]),
        ("yojanam", "yojana", "N", 1, ["O8_PATH_ADHVA"]),
        ("yojanAni", "yojana", "N", 3, ["O8_PATH_ADHVA"]),
        ("panTAnam", "paTin", "M", 1, ["O8_PATH_ADHVA"]),
        ("mArgam", "mArga", "M", 1, ["O8_PATH_ADHVA"]),
        ("aDvAnam", "aDvan", "M", 1, ["O8_PATH_ADHVA"]),
        ("gavyUtim", "gavyUti", "F", 1, ["O8_PATH_ADHVA"]),
        ("saraRim", "saraRi", "F", 1, ["O8_PATH_ADHVA"]),
        ("paTam", "paTa", "M", 1, ["O8_PATH_ADHVA"]),
    ]
    # (verb_surf, dhatu_id, karm, compatible_objects)
    study_objs = [
        ("SAstram", "SAstra", "N", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("vedam", "veda", "M", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("kAvyam", "kAvya", "N", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("granTam", "granTa", "M", 1, ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("pustakam", "pustaka", "N", 1, ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("mantram", "mantra", "M", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("vyAkaraRam", "vyAkaraRa", "N", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("nyAyam", "nyAya", "M", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("gItam", "gIta", "N", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("Darmam", "Darma", "M", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("Slokam", "Sloka", "M", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("sUtram", "sUtra", "N", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
        ("guRAn", "guRa", "M", 3, ["O10_QUALITY_GUNA"]),
        ("nItim", "nIti", "F", 1, ["O13_ABSTRACT_VALUE_GOAL"]),
    ]
    motion_objs = [
        ("grAmam", "grAma", "M", 1, ["O6_PLACE_SPACE"]),
        ("nagaram", "nagara", "N", 1, ["O6_PLACE_SPACE"]),
        ("vanam", "vana", "N", 1, ["O6_PLACE_SPACE"]),
        ("ASramam", "ASrama", "M", 1, ["O6_PLACE_SPACE"]),
        ("tIrTam", "tIrTa", "N", 1, ["O6_PLACE_SPACE"]),
        ("nadIm", "nadI", "F", 1, ["O6_PLACE_SPACE"]),
        ("girim", "giri", "M", 1, ["O6_PLACE_SPACE"]),
        ("gfham", "gfha", "N", 1, ["O6_PLACE_SPACE"]),
        ("kzetram", "kzetra", "N", 1, ["O6_PLACE_SPACE"]),
        ("rAjyam", "rAjya", "N", 1, ["O6_PLACE_SPACE"]),
    ]
    verbs_study = [
        ("paWati", "DHATU:01.0381", "SAKARMAKA", "P"),
        ("aDIte", "DHATU:02.0041", "SAKARMAKA", "A"),
        ("liKati", "DHATU:06.0092", "SAKARMAKA", "P"),
        ("smarati", "DHATU:01.1080", "SAKARMAKA", "P"),
        ("racayati", "DHATU:10.0398", "SAKARMAKA", "P"),
        ("gAyati", "DHATU:01.1064", "SAKARMAKA", "P"),
        ("SrRoti", "DHATU:05.0024", "SAKARMAKA", "P"),
        ("cintayati", "DHATU:10.0002", "SAKARMAKA", "P"),
        ("apaWat", "DHATU:01.0381", "SAKARMAKA", "P"),
        ("paWizyati", "DHATU:01.0381", "SAKARMAKA", "P"),
    ]
    verbs_motion = [
        ("gacCati", "DHATU:01.1137", "SAKARMAKA", "P"),
        ("carati", "DHATU:01.0640", "SAKARMAKA", "P"),
        ("DAvati", "DHATU:01.0691", "SAKARMAKA", "P"),
        ("Bramati", "DHATU:01.0985", "SAKARMAKA", "P"),
        ("vrajati", "DHATU:01.0286", "SAKARMAKA", "P"),
        ("yAti", "DHATU:02.0044", "SAKARMAKA", "P"),
        ("praviSati", "DHATU:06.0160", "SAKARMAKA", "P"),
        ("agacCat", "DHATU:01.1137", "SAKARMAKA", "P"),
    ]
    locs = [
        ("ASrame", "ASrama", "M", 1, ["O6_PLACE_SPACE"]),
        ("vane", "vana", "N", 1, ["O6_PLACE_SPACE"]),
        ("nagare", "nagara", "N", 1, ["O6_PLACE_SPACE"]),
        ("gfhe", "gfha", "N", 1, ["O6_PLACE_SPACE"]),
        ("saBAyAm", "saBA", "F", 1, ["O6_PLACE_SPACE"]),
        ("gurukule", "gurukula", "N", 1, ["O6_PLACE_SPACE"]),
        ("tIre", "tIra", "N", 1, ["O6_PLACE_SPACE"]),
    ]
    adjs_karta = [
        ("vidvAn", "vidvas", "M", 1), ("DArmikaH", "DArmika", "M", 1),
        ("vIraH", "vIra", "M", 1), ("SAntaH", "SAnta", "M", 1), ("mahAn", "mahat", "M", 1),
    ]

    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 8:
        attempts += 1
        ag = rng.choice(agents)
        use_path = rng.random() < 0.42
        dur = rng.choice(path_nouns if use_path else time_nouns)
        if use_path:
            v_surf, v_did, v_karm, v_padi = rng.choice(verbs_motion if rng.random() < 0.7 else verbs_study)
            obj = rng.choice(motion_objs if v_did in ("DHATU:01.1137", "DHATU:01.0640", "DHATU:01.0286", "DHATU:02.0044", "DHATU:06.0160") else study_objs)
        else:
            v_surf, v_did, v_karm, v_padi = rng.choice(verbs_study if rng.random() < 0.78 else verbs_motion)
            obj = rng.choice(study_objs if v_surf in [x[0] for x in verbs_study] else motion_objs)

        tok_pairs = []
        edges = []
        # 0: Karta, 1: Atyantasamyoga (V2 time/path), 2: Karma (V2 obj), [optional 3: Loc or Adj], last: Kriya
        tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, ag[3], _ensure_ont(engine, ag[1], ag[4])))
        tok_pairs.append(make_subanta_token(engine, "t1", dur[0], dur[1], dur[2], 2, dur[3], _ensure_ont(engine, dur[1], dur[4])))
        tok_pairs.append(make_subanta_token(engine, "t2", obj[0], obj[1], obj[2], 2, obj[3], _ensure_ont(engine, obj[1], obj[4])))
        opt_loc_idx = None
        opt_adj_idx = None
        if rng.random() < 0.45:
            lc = rng.choice(locs)
            opt_loc_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, lc[3], _ensure_ont(engine, lc[1], lc[4])))
        if ag[2] == "M" and rng.random() < 0.30:
            ad = rng.choice(adjs_karta)
            opt_adj_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{opt_adj_idx}", ad[0], ad[1], ad[2], 1, ad[3], _ensure_ont(engine, ad[1], ["O10_QUALITY_GUNA"])))
        v_idx = len(tok_pairs)
        lak = "LAN" if v_surf.startswith("a") and v_surf != "aDIte" else ("LRT" if "zya" in v_surf else "LAT")
        tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara=lak, padi=v_padi, purusha=1, vacana=1, karmakatva=v_karm, abhihita_slot="KARTA"))

        edges.append((v_idx, 0, "KARTA"))
        edges.append((v_idx, 1, "ATYANTASAMYOGA_KALA_ADHVA"))
        edges.append((v_idx, 2, "KARMA"))
        if opt_loc_idx is not None:
            edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
        if opt_adj_idx is not None:
            edges.append((0, opt_adj_idx, "VISHESHANA_ATTRIBUTIVE"))

        negs = [
            {
                "negative_type": "EDGE_LABEL_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}",
                "corrupted_edge_dst": "N1",
                "corrupted_label": "KARMA",
                "gold_label": "ATYANTASAMYOGA_KALA_ADHVA",
                "reason": "SUTRA:2.3.5 time/path V2 is ATYANTASAMYOGA_KALA_ADHVA, not KARMA",
            },
            {
                "negative_type": "EDGE_LABEL_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}",
                "corrupted_edge_dst": "N2",
                "corrupted_label": "ATYANTASAMYOGA_KALA_ADHVA",
                "gold_label": "KARMA",
                "reason": "Non-time/path V2 object is KARMA, not ATYANTASAMYOGA_KALA_ADHVA",
            },
        ]
        seq += 1
        sid = f"P4-AMB14V5-{seq:05d}"
        reg = rng.choice(["SHASTRA_BHASHYA", "PROSE_KATHA", "KAVYA_VERSE"])
        rec = build_vakya_record(
            engine, sid, f"V5_AMB14_G{seq // 40:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, v_idx, ["AMB-14"], contrastive_negatives=negs,
        )
        # 55% scrambled hyperbaton orders!
        if rng.random() < 0.55:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 2. REQ-2b: AMB-38 (Frozen Neuter n.2.1 KRIYA_VISHESHANA vs Neuter V2 KARMA)
# ---------------------------------------------------------------------------
def generate_req2b_amb38(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int = 2600,
) -> List[dict]:
    agents = [
        ("rAmaH", "rAma", "M", 1, ["O1_HUMAN_DEVA"]),
        ("bAlaH", "bAla", "M", 1, ["O1_HUMAN_DEVA"]),
        ("kaviH", "kavi", "M", 1, ["O1_HUMAN_DEVA"]),
        ("sItA", "sItA", "F", 1, ["O1_HUMAN_DEVA"]),
        ("kanyA", "kanyA", "F", 1, ["O1_HUMAN_DEVA"]),
        ("muniH", "muni", "M", 1, ["O1_HUMAN_DEVA"]),
        ("guruH", "guru", "M", 1, ["O1_HUMAN_DEVA"]),
        ("SizyaH", "Sizya", "M", 1, ["O1_HUMAN_DEVA"]),
        ("gAyakaH", "gAyaka", "M", 1, ["O1_HUMAN_DEVA"]),
        ("nfpaH", "nfpa", "M", 1, ["O1_HUMAN_DEVA"]),
        ("vIraH", "vIra", "M", 1, ["O1_HUMAN_DEVA"]),
        ("mAtA", "mAtf", "F", 1, ["O1_HUMAN_DEVA"]),
        ("paTikaH", "paTika", "M", 1, ["O1_HUMAN_DEVA"]),
        ("KagaH", "Kaga", "M", 1, ["O2_ANIMAL_PRANI"]),
        ("gajaH", "gaja", "M", 1, ["O2_ANIMAL_PRANI"]),
        ("aSvaH", "aSva", "M", 1, ["O2_ANIMAL_PRANI"]),
    ]
    # Frozen neuter n.2.1 manner adverbs (O10_QUALITY_GUNA)
    kv_adverbs = [
        ("mandam", "manda"),
        ("SIGram", "SIGra"),
        ("maDuram", "maDura"),
        ("drutam", "druta"),
        ("sPuTam", "sPuTa"),
        ("tIvram", "tIvra"),
        ("mfdulam", "mfdula"),
        ("satatam", "satata"),
        ("nityam", "nitya"),
        ("kzipram", "kzipra"),
        ("sUkzmam", "sUkzma"),
        ("gAQam", "gAQa"),
        ("spazwam", "spazwa"),
        ("dIrGam", "dIrGa"),
        ("sTiram", "sTira"),
        ("nirantaram", "nirantara"),
        ("laGu", "laGu"),
        ("gamBIram", "gamBIra"),
        ("suKam", "suKa"),
        ("sADu", "sADu"),
        ("vispazwam", "vispazwa"),
        ("cAru", "cAru"),
        ("ciram", "cira"),
        ("prakaTam", "prakaTa"),
        ("Samam", "Sama"),
    ]
    # True attributive neuter adjectives (contrastive ~20% minimal pairs so model doesn't over-fire KV!)
    true_neut_adjs = [
        ("nUtanam", "nUtana"),
        ("pakvam", "pakva"),
        ("SItalam", "SItala"),
        ("raktam", "rakta"),
        ("Svetam", "Sveta"),
        ("mahat", "mahat"),
        ("uttamam", "uttama"),
        ("ramyam", "ramya"),
        ("pavitram", "pavitra"),
        ("divyam", "divya"),
        ("haritam", "harita"),
        ("nIlam", "nIla"),
    ]
    neut_objects = [
        ("gItam", "gIta", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("Palam", "Pala", ["O3_PLANT_NATURAL"]),
        ("jalam", "jala", ["O9_SUBSTANCE_DRAVYA"]),
        ("pustakam", "pustaka", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("kAvyam", "kAvya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("vAkyam", "vAkya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("vacanam", "vacana", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("SAstram", "SAstra", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("puzpam", "puzpa", ["O3_PLANT_NATURAL"]),
        ("annam", "anna", ["O3_PLANT_NATURAL"]),
        ("vastram", "vastra", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("Danam", "Dana", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("vanam", "vana", ["O6_PLACE_SPACE"]),
        ("nagaram", "nagara", ["O6_PLACE_SPACE"]),
        ("gfham", "gfha", ["O6_PLACE_SPACE"]),
        ("patram", "patra", ["O3_PLANT_NATURAL"]),
        ("ratnam", "ratna", ["O9_SUBSTANCE_DRAVYA"]),
        ("rAjyam", "rAjya", ["O6_PLACE_SPACE"]),
        ("yAnam", "yAna", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("citram", "citra", ["O5_TOOL_WEAPON_ARTIFACT"]),
    ]
    verbs = [
        ("gAyati", "DHATU:01.1064", "P"),
        ("paWati", "DHATU:01.0381", "P"),
        ("vadati", "DHATU:01.1164", "P"),
        ("liKati", "DHATU:06.0092", "P"),
        ("KAdati", "DHATU:01.0051", "P"),
        ("pibati", "DHATU:01.1074", "P"),
        ("paSyati", "DHATU:01.1143", "P"),
        ("gacCati", "DHATU:01.1137", "P"),
        ("karoti", "DHATU:08.0010", "P"),
        ("nayati", "DHATU:01.1049", "P"),
        ("racayati", "DHATU:10.0398", "P"),
        ("SrRoti", "DHATU:05.0024", "P"),
        ("dadAti", "DHATU:03.0010", "P"),
        ("rakzati", "DHATU:01.0741", "P"),
        ("vahati", "DHATU:01.1159", "P"),
    ]
    locs = [
        ("vane", "vana", "N"), ("gfhe", "gfha", "N"), ("saBAyAm", "saBA", "F"),
        ("nagare", "nagara", "N"), ("udyAne", "udyAna", "N"), ("ASrame", "ASrama", "M"),
    ]

    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 8:
        attempts += 1
        ag = rng.choice(agents)
        obj = rng.choice(neut_objects)
        v_surf, v_did, v_padi = rng.choice(verbs)
        is_contrastive_attr = (rng.random() < 0.20)

        tok_pairs = []
        edges = []
        negs = []
        tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, ag[3], _ensure_ont(engine, ag[1], ag[4])))

        if not is_contrastive_attr:
            adv_surf, adv_stem = rng.choice(kv_adverbs)
            # Mark as N, V2, vac=1, O10_QUALITY_GUNA (frozen neuter adverb — exact AMB-38 signature!)
            tok_pairs.append(make_subanta_token(engine, "t1", adv_surf, adv_stem, "N", 2, 1, _ensure_ont(engine, adv_stem, ["O10_QUALITY_GUNA"])))
            tok_pairs.append(make_subanta_token(engine, "t2", obj[0], obj[1], "N", 2, 1, _ensure_ont(engine, obj[1], obj[2])))
            opt_attr_idx = None
            if rng.random() < 0.30:
                ta_surf, ta_stem = rng.choice(true_neut_adjs)
                opt_attr_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_attr_idx}", ta_surf, ta_stem, "N", 2, 1, _ensure_ont(engine, ta_stem, ["O10_QUALITY_GUNA"])))
            opt_loc_idx = None
            if rng.random() < 0.30:
                lc = rng.choice(locs)
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, _ensure_ont(engine, lc[1], ["O6_PLACE_SPACE"])))
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara="LAT", padi=v_padi, purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"))

            edges.append((v_idx, 0, "KARTA"))
            edges.append((v_idx, 1, "KRIYA_VISHESHANA"))
            edges.append((v_idx, 2, "KARMA"))
            if opt_attr_idx is not None:
                edges.append((2, opt_attr_idx, "VISHESHANA_ATTRIBUTIVE"))
            if opt_loc_idx is not None:
                edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))

            # CRITICAL REQ-2b hard negatives: penalize attaching frozen neuter adverb to the neuter V2 object!
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N2",
                "corrupted_edge_dst": "N1",
                "gold_head": f"N{v_idx}",
                "corrupted_label": "VISHESHANA_ATTRIBUTIVE",
                "gold_label": "KRIYA_VISHESHANA",
                "reason": "AMB-38: frozen neuter n.2.1 manner adverb modifies TINANTA (KRIYA_VISHESHANA), NOT neuter V2 KARMA!",
            })
            negs.append({
                "negative_type": "EDGE_LABEL_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}",
                "corrupted_edge_dst": "N1",
                "corrupted_label": "KARMA",
                "gold_label": "KRIYA_VISHESHANA",
                "reason": "AMB-38: frozen neuter adverb is KRIYA_VISHESHANA, not a second KARMA",
            })
        else:
            # Contrastive true attributive neuter adjective modifying neuter V2 KARMA
            ta_surf, ta_stem = rng.choice(true_neut_adjs)
            tok_pairs.append(make_subanta_token(engine, "t1", ta_surf, ta_stem, "N", 2, 1, _ensure_ont(engine, ta_stem, ["O10_QUALITY_GUNA"])))
            tok_pairs.append(make_subanta_token(engine, "t2", obj[0], obj[1], "N", 2, 1, _ensure_ont(engine, obj[1], obj[2])))
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara="LAT", padi=v_padi, purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"))
            edges.append((v_idx, 0, "KARTA"))
            edges.append((2, 1, "VISHESHANA_ATTRIBUTIVE"))
            edges.append((v_idx, 2, "KARMA"))
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}",
                "corrupted_edge_dst": "N1",
                "gold_head": "N2",
                "corrupted_label": "KRIYA_VISHESHANA",
                "gold_label": "VISHESHANA_ATTRIBUTIVE",
                "reason": "True concrete neuter adjective modifies neuter KARMA (VISHESHANA_ATTRIBUTIVE)",
            })

        seq += 1
        sid = f"P4-AMB38V5-{seq:05d}"
        reg = rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, sid, f"V5_AMB38_G{seq // 40:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, v_idx, ["AMB-38"], contrastive_negatives=negs,
        )
        # 55% scrambled orders (including placing adv adjacent to obj and far from verb!)
        if rng.random() < 0.55:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 3. REQ-2c: AMB-35 / AMB-52 (O10 Quality/Guna vs Dravya Head-Modifier Hyperbaton)
# ---------------------------------------------------------------------------
def generate_req2c_amb35_52(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int = 2600,
) -> List[dict]:
    # Masc sg V1/V2/V3/V6/V7 paradigms: (stem, v1, v2, v3, v6, v7, ont)
    masc_nouns = [
        ("rAma", "rAmaH", "rAmam", "rAmeRa", "rAmasya", "rAme", ["O1_HUMAN_DEVA"]),
        ("nfpa", "nfpaH", "nfpam", "nfpeRa", "nfpasya", "nfpe", ["O1_HUMAN_DEVA"]),
        ("bAla", "bAlaH", "bAlam", "bAlena", "bAlasya", "bAle", ["O1_HUMAN_DEVA"]),
        ("muni", "muniH", "munim", "muninA", "muneH", "munO", ["O1_HUMAN_DEVA"]),
        ("guru", "guruH", "gurum", "guruRA", "guroH", "gurO", ["O1_HUMAN_DEVA"]),
        ("sEnika", "sEnikaH", "sEnikam", "sEnikena", "sEnikasya", "sEnike", ["O1_HUMAN_DEVA"]),
        ("brAhmaRa", "brAhmaRaH", "brAhmaRam", "brAhmaRena", "brAhmaRasya", "brAhmaRe", ["O1_HUMAN_DEVA"]),
        ("Sizya", "SizyaH", "Sizyam", "Sizyena", "Sizyasya", "Sizye", ["O1_HUMAN_DEVA"]),
        ("kavi", "kaviH", "kavim", "kavinA", "kaveH", "kavO", ["O1_HUMAN_DEVA"]),
        ("deva", "devaH", "devam", "devena", "devasya", "deve", ["O1_HUMAN_DEVA"]),
        ("gaja", "gajaH", "gajam", "gajena", "gajasya", "gaje", ["O2_ANIMAL_PRANI"]),
        ("siMha", "siMhaH", "siMham", "siMhena", "siMhasya", "siMhe", ["O2_ANIMAL_PRANI"]),
        ("aSva", "aSvaH", "aSvam", "aSvena", "aSvasya", "aSve", ["O2_ANIMAL_PRANI"]),
        ("vfkza", "vfkzaH", "vfkzam", "vfkzeRa", "vfkzasya", "vfkze", ["O3_PLANT_NATURAL"]),
        ("giri", "giriH", "girim", "giriRA", "gireH", "girO", ["O6_PLACE_SPACE"]),
        ("grAma", "grAmaH", "grAmam", "grAmeRa", "grAmasya", "grAme", ["O6_PLACE_SPACE"]),
        ("ASrama", "ASramaH", "ASramam", "ASrameRa", "ASramasya", "ASrame", ["O6_PLACE_SPACE"]),
        ("Kaga", "KagaH", "Kagam", "Kagena", "Kagasya", "Kage", ["O2_ANIMAL_PRANI"]),
    ]
    masc_adjs = [
        ("vIra", "vIraH", "vIram", "vIreRa", "vIrasya", "vIre"),
        ("DArmika", "DArmikaH", "DArmikam", "DArmikeRa", "DArmikasya", "DArmike"),
        ("prAjYa", "prAjYaH", "prAjYam", "prAjYena", "prAjYasya", "prAjYe"),
        ("dIrGa", "dIrGaH", "dIrGam", "dIrGeRa", "dIrGasya", "dIrGe"),
        ("SuBra", "SuBraH", "SuBram", "SuBreRa", "SuBrasya", "SuBre"),
        ("sundara", "sundaraH", "sundaram", "sundareRa", "sundarasya", "sundare"),
        ("uttama", "uttamaH", "uttamam", "uttamena", "uttamasya", "uttame"),
        ("SrezWa", "SrezWaH", "SrezWam", "SrezWena", "SrezWasya", "SrezWe"),
        ("vfdDa", "vfdDaH", "vfdDam", "vfdDena", "vfdDasya", "vfdDe"),
        ("taruRa", "taruRaH", "taruRam", "taruRena", "taruRasya", "taruRe"),
        ("SUra", "SUraH", "SUram", "SUreRa", "SUrasya", "SUre"),
        ("DIra", "DIraH", "DIram", "DIreRa", "DIrasya", "DIre"),
        ("SAnta", "SAntaH", "SAntam", "SAntena", "SAntasya", "SAnte"),
        ("krUra", "krUraH", "krUram", "krUreRa", "krUrasya", "krUre"),
        ("prabala", "prabalaH", "prabalam", "prabalena", "prabalasya", "prabale"),
        ("kuSala", "kuSalaH", "kuSalam", "kuSalena", "kuSalasya", "kuSale"),
        ("pavitra", "pavitraH", "pavitram", "pavitreRa", "pavitrasya", "pavitre"),
        ("mahat", "mahAn", "mahAntam", "mahatA", "mahataH", "mahati"),
        ("vidvas", "vidvAn", "vidvAMsam", "viduzA", "viduzaH", "viduzi"),
        ("balavat", "balavAn", "balavantam", "balavatA", "balavataH", "balavati"),
        ("dayAlu", "dayAluH", "dayAlum", "dayAlunA", "dayAloH", "dayAlO"),
        ("nIla", "nIlaH", "nIlam", "nIlena", "nIlasya", "nIle"),
        ("Sveta", "SvetaH", "Svetam", "Svetena", "Svetasya", "Svete"),
        ("rakta", "raktaH", "raktam", "raktena", "raktasya", "rakte"),
        ("tIkzRa", "tIkzRaH", "tIkzRam", "tIkzRena", "tIkzRasya", "tIkzRe"),
        ("gamBIra", "gamBIraH", "gamBIram", "gamBIreRa", "gamBIrasya", "gamBIre"),
    ]
    fem_nouns = [
        ("sItA", "sItA", "sItAm", "sItayA", "sItAyAH", "sItAyAm", ["O1_HUMAN_DEVA"]),
        ("kanyA", "kanyA", "kanyAm", "kanyayA", "kanyAyAH", "kanyAyAm", ["O1_HUMAN_DEVA"]),
        ("senA", "senA", "senAm", "senayA", "senAyAH", "senAyAm", ["O1_HUMAN_DEVA"]),
        ("latA", "latA", "latAm", "latayA", "latAyAH", "latAyAm", ["O3_PLANT_NATURAL"]),
        ("saBA", "saBA", "saBAm", "saBayA", "saBAyAH", "saBAyAm", ["O6_PLACE_SPACE"]),
        ("nadI", "nadI", "nadIm", "nadyA", "nadyAH", "nadyAm", ["O6_PLACE_SPACE"]),
        ("devI", "devI", "devIm", "devyA", "devyAH", "devyAm", ["O1_HUMAN_DEVA"]),
        ("nagarI", "nagarI", "nagarIm", "nagaryA", "nagaryAH", "nagaryAm", ["O6_PLACE_SPACE"]),
    ]
    fem_adjs = [
        ("sundarI", "sundarI", "sundarIm", "sundaryA", "sundaryAH", "sundaryAm"),
        ("uttamA", "uttamA", "uttamAm", "uttamayA", "uttamAyAH", "uttamAyAm"),
        ("SAntA", "SAntA", "SAntAm", "SAntayA", "SAntAyAH", "SAntAyAm"),
        ("pavitrA", "pavitrA", "pavitrAm", "pavitrayA", "pavitrAyAH", "pavitrAyAm"),
        ("dIrGA", "dIrGA", "dIrGAm", "dIrGayA", "dIrGAyAH", "dIrGAyAm"),
        ("SuBrA", "SuBrA", "SuBrAm", "SuBrayA", "SuBrAyAH", "SuBrAyAm"),
        ("SrezWA", "SrezWA", "SrezWAm", "SrezWayA", "SrezWAyAH", "SrezWAyAm"),
        ("mahatI", "mahatI", "mahatIm", "mahatyA", "mahatyAH", "mahatyAm"),
        ("prabalA", "prabalA", "prabalAm", "prabalayA", "prabalAyAH", "prabalAyAm"),
        ("DArmikA", "DArmikA", "DArmikAm", "DArmikayA", "DArmikAyAH", "DArmikAyAm"),
    ]
    verbs = [
        ("paSyati", "DHATU:01.1143"), ("rakzati", "DHATU:01.0741"), ("jayati", "DHATU:01.0642"),
        ("gacCati", "DHATU:01.1137"), ("smarati", "DHATU:01.1080"), ("pUjayati", "DHATU:10.0140"),
        ("nayati", "DHATU:01.1049"), ("dadAti", "DHATU:03.0010"), ("karoti", "DHATU:08.0010"),
        ("paWati", "DHATU:01.0381"), ("praviSati", "DHATU:06.0160"), ("tyajati", "DHATU:01.1141"),
    ]
    vib_to_idx = {1: 1, 2: 2, 3: 3, 6: 4, 7: 5}

    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 8:
        attempts += 1
        use_fem = rng.random() < 0.25
        n_pool = fem_nouns if use_fem else masc_nouns
        a_pool = fem_adjs if use_fem else masc_adjs
        linga = "F" if use_fem else "M"

        n1 = rng.choice(n_pool)
        n2 = rng.choice(masc_nouns if not use_fem else n_pool)
        while n2[0] == n1[0]:
            n2 = rng.choice(masc_nouns)
        a1 = rng.choice(a_pool)
        v_surf, v_did = rng.choice(verbs)

        # Pick which slot gets the Guna modifier (50% V1 Karta, 30% V2 Karma, 20% V7 Loc)
        mode = rng.choices(["V1", "V2", "V7"], weights=[0.50, 0.30, 0.20])[0]
        tok_pairs = []
        edges = []
        negs = []

        if mode == "V1":
            # 0: Head Noun (V1), 1: Guna Adj (V1), 2: Karma (V2), [opt 3: Loc V7], last: Verb
            tok_pairs.append(make_subanta_token(engine, "t0", n1[1], n1[0], linga, 1, 1, _ensure_ont(engine, n1[0], n1[6])))
            tok_pairs.append(make_subanta_token(engine, "t1", a1[1], a1[0], linga, 1, 1, _ensure_ont(engine, a1[0], ["O10_QUALITY_GUNA"])))
            tok_pairs.append(make_subanta_token(engine, "t2", n2[2], n2[0], "M", 2, 1, _ensure_ont(engine, n2[0], n2[6])))
            head_idx, adj_idx = 0, 1
            v_idx = 3
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, purusha=1, vacana=1))
            edges.extend([(v_idx, 0, "KARTA"), (0, 1, "VISHESHANA_ATTRIBUTIVE"), (v_idx, 2, "KARMA")])
            # Explicit anti-inversion + wrong-head negatives!
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N1", "corrupted_edge_dst": "N0", "gold_head": f"N{v_idx}",
                "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "KARTA",
                "reason": "AMB-35/52 anti-inversion: O10 Guna adjective CANNOT head Dravya noun!",
            })
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N1", "gold_head": "N0",
                "corrupted_label": "KARTA", "gold_label": "VISHESHANA_ATTRIBUTIVE",
                "reason": "AMB-35/52: Dravya noun (not Guna adj) is KARTA; Guna adj attaches to Dravya!",
            })
        elif mode == "V2":
            # 0: Karta (V1), 1: Head Karma (V2), 2: Guna Adj (V2), 3: Verb
            tok_pairs.append(make_subanta_token(engine, "t0", n2[1], n2[0], "M", 1, 1, _ensure_ont(engine, n2[0], n2[6])))
            tok_pairs.append(make_subanta_token(engine, "t1", n1[2], n1[0], linga, 2, 1, _ensure_ont(engine, n1[0], n1[6])))
            tok_pairs.append(make_subanta_token(engine, "t2", a1[2], a1[0], linga, 2, 1, _ensure_ont(engine, a1[0], ["O10_QUALITY_GUNA"])))
            head_idx, adj_idx = 1, 2
            v_idx = 3
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, purusha=1, vacana=1))
            edges.extend([(v_idx, 0, "KARTA"), (v_idx, 1, "KARMA"), (1, 2, "VISHESHANA_ATTRIBUTIVE")])
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N2", "corrupted_edge_dst": "N1", "gold_head": f"N{v_idx}",
                "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "KARMA",
                "reason": "AMB-35/52 anti-inversion: O10 Guna adjective CANNOT head Dravya Karma!",
            })
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N2", "gold_head": "N1",
                "corrupted_label": "KARMA", "gold_label": "VISHESHANA_ATTRIBUTIVE",
                "reason": "AMB-35/52: Guna adj modifies Dravya Karma, not direct KARMA of verb!",
            })
        else:
            # V7 locative noun + V7 Guna adj
            loc_n = rng.choice([x for x in n_pool if "O6_PLACE_SPACE" in x[6]] or n_pool)
            n3 = rng.choice(masc_nouns)
            while n3[0] == n2[0]:
                n3 = rng.choice(masc_nouns)
            tok_pairs.append(make_subanta_token(engine, "t0", n2[1], n2[0], "M", 1, 1, _ensure_ont(engine, n2[0], n2[6])))
            tok_pairs.append(make_subanta_token(engine, "t1", n3[2], n3[0], "M", 2, 1, _ensure_ont(engine, n3[0], n3[6])))
            tok_pairs.append(make_subanta_token(engine, "t2", loc_n[5], loc_n[0], linga, 7, 1, _ensure_ont(engine, loc_n[0], loc_n[6])))
            tok_pairs.append(make_subanta_token(engine, "t3", a1[5], a1[0], linga, 7, 1, _ensure_ont(engine, a1[0], ["O10_QUALITY_GUNA"])))
            head_idx, adj_idx = 2, 3
            v_idx = 4
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, purusha=1, vacana=1))
            edges.extend([(v_idx, 0, "KARTA"), (v_idx, 1, "KARMA"), (v_idx, 2, "ADHIKARANA_AUPASHLESHIKA"), (2, 3, "VISHESHANA_ATTRIBUTIVE")])
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N3", "corrupted_edge_dst": "N2", "gold_head": f"N{v_idx}",
                "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "ADHIKARANA_AUPASHLESHIKA",
                "reason": "AMB-35/52 anti-inversion: V7 Guna adj CANNOT head V7 Place noun!",
            })

        # Optional second Guna adjective on the same head (25% -> builds stacked modifier invariance too!)
        if rng.random() < 0.25:
            a2 = rng.choice(a_pool)
            if a2[0] != a1[0]:
                vib_val = 1 if mode == "V1" else (2 if mode == "V2" else 7)
                vi = vib_to_idx[vib_val]
                idx2 = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{idx2}", a2[vi], a2[0], linga, vib_val, 1, _ensure_ont(engine, a2[0], ["O10_QUALITY_GUNA"])))
                edges.append((head_idx, idx2, "VISHESHANA_ATTRIBUTIVE"))

        seq += 1
        sid = f"P4-AMB35V5-{seq:05d}"
        reg = rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, sid, f"V5_AMB35_G{seq // 40:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, v_idx, ["AMB-35", "AMB-52"], contrastive_negatives=negs,
        )
        # 65% hyperbaton (explicitly force non-adjacency between head_idx & adj_idx when scrambling!)
        n_t = len(tok_pairs)
        if rng.random() < 0.65:
            perm = list(range(n_t))
            for _ in range(8):
                rng.shuffle(perm)
                if abs(perm.index(head_idx) - perm.index(adj_idx)) >= 2:
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        elif rng.random() < 0.50:
            # Canonical Adj-before-Noun order
            perm = list(range(n_t))
            hi_p, ai_p = perm.index(head_idx), perm.index(adj_idx)
            perm[hi_p], perm[ai_p] = perm[ai_p], perm[hi_p]
            rec = _safe_permute(rec, perm, sid, wom="SOV_CANONICAL")

        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 4. REQ-2d: Passive Neuter V1/V2 Syncretism (1,200) + Split Sati-Saptami (1,200)
# ---------------------------------------------------------------------------
def generate_req2d_passive_neuter_and_sati(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    n_passive: int = 1200,
    n_sati: int = 1200,
) -> List[dict]:
    out = []

    # --- Part A: Passive Neuter V1/V2 Syncretism ---
    v3_agents = [
        ("rAmeRa", "rAma", "M", 1), ("bAlena", "bAla", "M", 1), ("muninA", "muni", "M", 1),
        ("sItayA", "sItA", "F", 1), ("nfpeRa", "nfpa", "M", 1), ("kavinA", "kavi", "M", 1),
        ("guruRA", "guru", "M", 1), ("Sizyena", "Sizya", "M", 1), ("devEH", "deva", "M", 3),
        ("CAtrEH", "CAtra", "M", 3), ("janEH", "jana", "M", 3), ("mAtrA", "mAtf", "F", 1),
        ("kanyayA", "kanyA", "F", 1), ("brAhmaRena", "brAhmaRa", "M", 1), ("sEnikena", "sEnika", "M", 1),
        ("tena", "tad", "M", 1), ("mayA", "asmad", "M", 1), ("tvayA", "yuzmad", "M", 1),
    ]
    # (surf_sg, surf_pl, stem, ont)
    neut_karmas = [
        ("Palam", "PalAni", "Pala", ["O3_PLANT_NATURAL"]),
        ("gItam", "gItAni", "gIta", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("jalam", "jalAni", "jala", ["O9_SUBSTANCE_DRAVYA"]),
        ("pustakam", "pustakAni", "pustaka", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("kAvyam", "kAvyAni", "kAvya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("SAstram", "SAstrARi", "SAstra", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("annam", "annAni", "anna", ["O3_PLANT_NATURAL"]),
        ("puzpam", "puzpARi", "puzpa", ["O3_PLANT_NATURAL"]),
        ("vacanam", "vacanAni", "vacana", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("rAjyam", "rAjyAni", "rAjya", ["O6_PLACE_SPACE"]),
        ("vastram", "vastrARi", "vastra", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("Danam", "DanAni", "Dana", ["O5_TOOL_WEAPON_ARTIFACT"]),
        ("patram", "patrARi", "patra", ["O3_PLANT_NATURAL"]),
        ("ratnam", "ratnAni", "ratna", ["O9_SUBSTANCE_DRAVYA"]),
        ("vAkyam", "vAkyAni", "vAkya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("citram", "citrARi", "citra", ["O5_TOOL_WEAPON_ARTIFACT"]),
    ]
    # (surf_sg, surf_pl, dhatu_id)
    pass_verbs = [
        ("KAdyate", "KAdyante", "DHATU:01.0051"),
        ("gIyate", "gIyante", "DHATU:01.1064"),
        ("pIyate", "pIyante", "DHATU:01.1074"),
        ("paWyate", "paWyante", "DHATU:01.0381"),
        ("liKyate", "liKyante", "DHATU:06.0092"),
        ("dfSyate", "dfSyante", "DHATU:01.1143"),
        ("kriyate", "kriyante", "DHATU:08.0010"),
        ("SrUyate", "SrUyante", "DHATU:05.0024"),
        ("dIyate", "dIyante", "DHATU:03.0010"),
        ("smaryate", "smaryante", "DHATU:01.1080"),
        ("rakzyate", "rakzyante", "DHATU:01.0741"),
        ("nIyate", "nIyante", "DHATU:01.1049"),
        ("laByate", "laByante", "DHATU:01.1130"),
        ("ucyate", "ucyante", "DHATU:02.0058"),
    ]
    locs = [("vane", "vana", "N"), ("gfhe", "gfha", "N"), ("ASrame", "ASrama", "M"), ("nagare", "nagara", "N"), ("saBAyAm", "saBA", "F")]
    advs = [("mandam", "manda"), ("SIGram", "SIGra"), ("maDuram", "maDura"), ("nityam", "nitya"), ("spazwam", "spazwa")]

    seq = 0
    attempts = 0
    made_pass = 0
    while made_pass < n_passive and attempts < n_passive * 8:
        attempts += 1
        ag = rng.choice(v3_agents)
        km = rng.choice(neut_karmas)
        pv = rng.choice(pass_verbs)
        is_pl = rng.random() < 0.30
        k_surf = km[1] if is_pl else km[0]
        k_vac = 3 if is_pl else 1
        v_surf = pv[1] if is_pl else pv[0]
        ont_k = _ensure_ont(engine, km[2], km[3])

        # Build competing V2 candidate on the syncretic neuter Karma so unary head MUST learn V1 under KARMANI!
        v2_competing = {
            "pada_kind": "SUBANTA",
            "subanta": {
                "pratipadika_id": engine.prat_lookup.get(km[2], f"PRAT:{km[2]}:1"),
                "pratipadika_linga": "N",
                "pada_linga": "N",
                "pada_vibhakti": 2,
                "pada_vacana": k_vac,
                "ontology_classes": ont_k,
                "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                "sense_id": "SENSE_1",
            },
        }
        tok_pairs = []
        edges = []
        tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 3, ag[3], _ensure_ont(engine, ag[1], ["O1_HUMAN_DEVA"])))
        tok_pairs.append(make_subanta_token(engine, "t1", k_surf, km[2], "N", 1, k_vac, ont_k, extra_cands=[v2_competing]))
        opt_loc_idx = None
        if rng.random() < 0.40:
            lc = rng.choice(locs)
            opt_loc_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, _ensure_ont(engine, lc[1], ["O6_PLACE_SPACE"])))
        opt_adv_idx = None
        if rng.random() < 0.35:
            ad = rng.choice(advs)
            opt_adv_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{opt_adv_idx}", ad[0], ad[1], "N", 2, 1, _ensure_ont(engine, ad[1], ["O10_QUALITY_GUNA"])))
        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, pv[2], lakara="LAT", padi="A", purusha=1, vacana=k_vac, karmakatva="SAKARMAKA", abhihita_slot="KARMA"))

        edges.append((v_idx, 0, "KARTA"))
        edges.append((v_idx, 1, "KARMA"))
        if opt_loc_idx is not None:
            edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
        if opt_adv_idx is not None:
            edges.append((v_idx, opt_adv_idx, "KRIYA_VISHESHANA"))

        negs = [{
            "negative_type": "UNARY_SYNCRETISM_CONFUSION",
            "token_id": "t1",
            "corrupted_vibhakti": 2,
            "gold_vibhakti": 1,
            "reason": "AMB-01/25: Under KARMANI passive, neuter Karma is Abhihita V1 (not V2)!",
        }]
        seq += 1
        sid = f"P4-PASSNEUT5-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5_PASSNEUT_G{seq // 40:04d}", "P4_SYNTHETIC",
            rng.choice(["PROSE_KATHA", "SHASTRA_BHASHYA", "KAVYA_VERSE"]),
            tok_pairs, edges, v_idx, ["AMB-01", "AMB-25"], contrastive_negatives=negs,
        )
        if rng.random() < 0.50:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
            made_pass += 1

    # --- Part B: Split Sati-Saptami (SUTRA:2.3.37) Hyperbaton ---
    sati_subjs = [
        ("sUrye", "sUrya", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("candre", "candra", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("rAme", "rAma", "M", ["O1_HUMAN_DEVA"]),
        ("nfpe", "nfpa", "M", ["O1_HUMAN_DEVA"]),
        ("meGe", "meGa", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("gurO", "guru", "M", ["O1_HUMAN_DEVA"]),
        ("varze", "varza", "M", ["O7_TIME_KALA"]),
        ("kAle", "kAla", "M", ["O7_TIME_KALA"]),
        ("SatrO", "Satru", "M", ["O1_HUMAN_DEVA"]),
        ("mitre", "mitra", "N", ["O1_HUMAN_DEVA"]),
        ("vAyO", "vAyu", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("vasante", "vasanta", "M", ["O7_TIME_KALA"]),
        ("deve", "deva", "M", ["O1_HUMAN_DEVA"]),
        ("munO", "muni", "M", ["O1_HUMAN_DEVA"]),
        ("pradoze", "pradoza", "M", ["O7_TIME_KALA"]),
    ]
    sati_parts = [
        ("udite", "udita", "KTA", "DHATU:02.0040"),
        ("gate", "gata", "KTA", "DHATU:01.1137"),
        ("sati", "sat", "SHATRI", "DHATU:02.0060"),
        ("prApte", "prApta", "KTA", "DHATU:05.0016"),
        ("jAte", "jAta", "KTA", "DHATU:04.0044"),
        ("nazwe", "nazwa", "KTA", "DHATU:04.0091"),
        ("patite", "patita", "KTA", "DHATU:01.0979"),
        ("pravizwe", "pravizwa", "KTA", "DHATU:06.0160"),
        ("samApte", "samApta", "KTA", "DHATU:05.0016"),
        ("sTite", "sTita", "KTA", "DHATU:01.1077"),
        ("krudDe", "krudDa", "KTA", "DHATU:04.0086"),
        ("astamite", "astamita", "KTA", "DHATU:02.0040"),
        ("Agate", "Agata", "KTA", "DHATU:01.1137"),
        ("prasfte", "prasfta", "KTA", "DHATU:01.1085"),
    ]
    main_kartas = [
        ("rAmaH", "rAma", "M"), ("bAlaH", "bAla", "M"), ("muniH", "muni", "M"),
        ("sItA", "sItA", "F"), ("kaviH", "kavi", "M"), ("nfpaH", "nfpa", "M"),
        ("SizyaH", "Sizya", "M"), ("paTikaH", "paTika", "M"), ("sEnikaH", "sEnika", "M"),
        ("brAhmaRaH", "brAhmaRa", "M"), ("KagaH", "Kaga", "M"), ("janaH", "jana", "M"),
    ]
    main_karmas = [
        ("grAmam", "grAma", "M", ["O6_PLACE_SPACE"]),
        ("vanam", "vana", "N", ["O6_PLACE_SPACE"]),
        ("gfham", "gfha", "N", ["O6_PLACE_SPACE"]),
        ("vedam", "veda", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("kAryam", "kArya", "N", ["O11_ACTION_BHAVA"]),
        ("nagaram", "nagara", "N", ["O6_PLACE_SPACE"]),
        ("SAstram", "SAstra", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("puzpam", "puzpa", "N", ["O3_PLANT_NATURAL"]),
        ("ASramam", "ASrama", "M", ["O6_PLACE_SPACE"]),
        ("mArgam", "mArga", "M", ["O8_PATH_ADHVA"]),
    ]
    main_verbs = [
        ("gacCati", "DHATU:01.1137"), ("paWati", "DHATU:01.0381"), ("karoti", "DHATU:08.0010"),
        ("paSyati", "DHATU:01.1143"), ("praviSati", "DHATU:06.0160"), ("tyajati", "DHATU:01.1141"),
        ("smarati", "DHATU:01.1080"), ("rakzati", "DHATU:01.0741"), ("vrajati", "DHATU:01.0286"),
        ("gAyati", "DHATU:01.1064"), ("aDIte", "DHATU:02.0041"), ("yAti", "DHATU:02.0044"),
    ]

    seq_s = 0
    attempts = 0
    made_sati = 0
    while made_sati < n_sati and attempts < n_sati * 8:
        attempts += 1
        ss = rng.choice(sati_subjs)
        sp = rng.choice(sati_parts)
        mk = rng.choice(main_kartas)
        if mk[1] == ss[1]:
            continue
        mo = rng.choice(main_karmas)
        mv_surf, mv_did = rng.choice(main_verbs)

        # 0: V7 Subject, 1: V7 Participle (live Kridanta), 2: Main Karta (V1), 3: Main Karma (V2), 4: Main Tinanta
        tok_pairs = [
            make_subanta_token(engine, "t0", ss[0], ss[1], ss[2], 7, 1, _ensure_ont(engine, ss[1], ss[3])),
            make_subanta_token(engine, "t1", sp[0], sp[1], ss[2], 7, 1, _ensure_ont(engine, sp[1], ["O11_ACTION_BHAVA"]),
                               is_krd=True, krt_class=sp[2], krt_dhatu_id=sp[3], krt_karm="AKARMAKA", krt_abh="KARTA"),
            make_subanta_token(engine, "t2", mk[0], mk[1], mk[2], 1, 1, _ensure_ont(engine, mk[1], ["O1_HUMAN_DEVA"])),
            make_subanta_token(engine, "t3", mo[0], mo[1], mo[2], 2, 1, _ensure_ont(engine, mo[1], mo[3])),
            make_tinanta_token(engine, "t4", mv_surf, mv_did, lakara="LAT", padi="A" if mv_surf == "aDIte" else "P", purusha=1, vacana=1),
        ]
        edges = [
            (4, 1, "SATI_SAPTAMI_FRAME"),
            (1, 0, "KARTA"),
            (4, 2, "KARTA"),
            (4, 3, "KARMA"),
        ]
        # CRITICAL REQ-2d hard negative: V7 participle MUST attach to main Tinanta (4), NEVER to V1 Karta (2)!
        # And V7 subject (0) MUST attach to V7 participle (1), NEVER to V1 Karta (2)!
        negs = [
            {
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N2", "corrupted_edge_dst": "N1", "gold_head": "N4",
                "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "SATI_SAPTAMI_FRAME",
                "reason": "AMB-24/LIVE-5: V7 Sati-Saptami participle attaches to main Tinanta, NEVER to V1 noun!",
            },
            {
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": "N0", "corrupted_edge_dst": "N2", "gold_head": "N4",
                "corrupted_label": "KARTA", "gold_label": "KARTA",
                "reason": "LIVE-5: Non-Kriya V7 noun CANNOT head V1 KARTA when a finite Tinanta exists!",
            },
        ]
        seq_s += 1
        sid = f"P4-SATI5-{seq_s:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5_SATI_G{seq_s // 40:04d}", "P4_SYNTHETIC",
            rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, 4, ["AMB-24"], contrastive_negatives=negs,
        )
        # 70% Split Sati-Saptami hyperbaton (explicitly separate 0 & 1 across main clause tokens!)
        if rng.random() < 0.70:
            perm = [0, 1, 2, 3, 4]
            for _ in range(8):
                rng.shuffle(perm)
                if abs(perm.index(0) - perm.index(1)) >= 2:
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
            made_sati += 1

    return out


# ---------------------------------------------------------------------------
# 5A. REQ-3: SHASTRA ENUMERATIVE & NOMINAL DEFINITION TREES (P2-SHAS5-*, 8-22 tok)
# Exact UD first-conjunct COORDINATION_CA_VA attachment matching DCS Shastra!
# ---------------------------------------------------------------------------
def generate_req3_shastra_enumerations(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int = 2500,
) -> List[dict]:
    # Shastra concepts across M/F/N (stem, v1_sg, v2_sg, v6_sg, v7_sg, linga, ont)
    shastra_items = [
        ("Darma", "DarmaH", "Darmam", "Darmasya", "Darme", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("arTa", "arTaH", "arTam", "arTasya", "arTe", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("kAma", "kAmaH", "kAmam", "kAmasya", "kAme", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("mokza", "mokzaH", "mokzam", "mokzasya", "mokze", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("pratyakza", "pratyakzam", "pratyakzam", "pratyakzasya", "pratyakze", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("anumAna", "anumAnam", "anumAnam", "anumAnasya", "anumAne", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("upamAna", "upamAnam", "upamAnam", "upamAnasya", "upamAne", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("Sabda", "SabdaH", "Sabdam", "Sabdasya", "Sabde", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("dravya", "dravyam", "dravyam", "dravyasya", "dravye", "N", ["O9_SUBSTANCE_DRAVYA"]),
        ("guRa", "guRaH", "guRam", "guRasya", "guRe", "M", ["O10_QUALITY_GUNA"]),
        ("karman", "karma", "karma", "karmaRaH", "karmaRi", "N", ["O11_ACTION_BHAVA"]),
        ("sAmAnya", "sAmAnyam", "sAmAnyam", "sAmAnyasya", "sAmAnye", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("viSeza", "viSezaH", "viSezam", "viSezasya", "viSeze", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("samavAya", "samavAyaH", "samavAyam", "samavAyasya", "samavAye", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("aBAva", "aBAvaH", "aBAvam", "aBAvasya", "aBAve", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("pfTivI", "pfTivI", "pfTivIm", "pfTivyAH", "pfTivyAm", "F", ["O9_SUBSTANCE_DRAVYA"]),
        ("ap", "ApaH", "apaH", "apAm", "apsu", "F", ["O9_SUBSTANCE_DRAVYA"]),
        ("tejas", "tejaH", "tejaH", "tejasaH", "tejasi", "N", ["O9_SUBSTANCE_DRAVYA"]),
        ("vAyu", "vAyuH", "vAyum", "vAyoH", "vAyO", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("AkASa", "AkASaH", "AkASam", "AkASasya", "AkASe", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("kAla", "kAlaH", "kAlam", "kAlasya", "kAle", "M", ["O7_TIME_KALA"]),
        ("diS", "dik", "diSam", "diSaH", "diSi", "F", ["O6_PLACE_SPACE"]),
        ("Atman", "AtmA", "AtmAnam", "AtmanaH", "Atmani", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("manas", "manaH", "manaH", "manasaH", "manasi", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("rUpa", "rUpam", "rUpam", "rUpasya", "rUpe", "N", ["O10_QUALITY_GUNA"]),
        ("rasa", "rasaH", "rasam", "rasasya", "rase", "M", ["O10_QUALITY_GUNA"]),
        ("ganDa", "ganDaH", "ganDam", "ganDasya", "ganDe", "M", ["O10_QUALITY_GUNA"]),
        ("sparSa", "sparSaH", "sparSam", "sparSasya", "sparSe", "M", ["O10_QUALITY_GUNA"]),
        ("saNKyA", "saNKyA", "saNKyAm", "saNKyAyAH", "saNKyAyAm", "F", ["O10_QUALITY_GUNA"]),
        ("parimARa", "parimARam", "parimARam", "parimARasya", "parimARe", "N", ["O10_QUALITY_GUNA"]),
        ("saMyoga", "saMyogaH", "saMyogam", "saMyogasya", "saMyoge", "M", ["O10_QUALITY_GUNA"]),
        ("viBAga", "viBAgaH", "viBAgam", "viBAgasya", "viBAge", "M", ["O10_QUALITY_GUNA"]),
        ("budDi", "budDiH", "budDim", "budDeH", "budDO", "F", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("suKa", "suKam", "suKam", "suKasya", "suKe", "N", ["O10_QUALITY_GUNA"]),
        ("duHKa", "duHKam", "duHKam", "duHKasya", "duHKe", "N", ["O10_QUALITY_GUNA"]),
        ("icCA", "icCA", "icCAm", "icCAyAH", "icCAyAm", "F", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("dveza", "dvezaH", "dvezam", "dvezasya", "dveze", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("prayatna", "prayatnaH", "prayatnam", "prayatnasya", "prayatne", "M", ["O11_ACTION_BHAVA"]),
        ("vAta", "vAtaH", "vAtam", "vAtasya", "vAte", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("pitta", "pittam", "pittam", "pittasya", "pitte", "N", ["O9_SUBSTANCE_DRAVYA"]),
        ("kaPa", "kaPaH", "kaPam", "kaPasya", "kaPe", "M", ["O9_SUBSTANCE_DRAVYA"]),
        ("satya", "satyam", "satyam", "satyasya", "satye", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("ahiMsA", "ahiMsA", "ahiMsAm", "ahiMsAyAH", "ahiMsAyAm", "F", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("dAna", "dAnam", "dAnam", "dAnasya", "dAne", "N", ["O11_ACTION_BHAVA"]),
        ("tapas", "tapaH", "tapaH", "tapasaH", "tapasi", "N", ["O11_ACTION_BHAVA"]),
        ("yajYa", "yajYaH", "yajYam", "yajYasya", "yajYe", "M", ["O11_ACTION_BHAVA"]),
        ("svADyAya", "svADyAyaH", "svADyAyam", "svADyAyasya", "svADyAye", "M", ["O11_ACTION_BHAVA"]),
        ("Sruti", "SrutiH", "Srutim", "SruteH", "SrutO", "F", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("smfti", "smftiH", "smftim", "smfteH", "smftO", "F", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("nyAya", "nyAyaH", "nyAyam", "nyAyasya", "nyAye", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("yoga", "yogaH", "yogam", "yogasya", "yoge", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("hetu", "hetuH", "hetum", "hetoH", "hetO", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("udAharaRa", "udAharaRam", "udAharaRam", "udAharaRasya", "udAharaRe", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("sidDAnta", "sidDAntaH", "sidDAntam", "sidDAntasya", "sidDAnte", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("pramARa", "pramARam", "pramARam", "pramARasya", "pramARe", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("prameya", "prameyam", "prameyam", "prameyasya", "prameye", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("saMSaya", "saMSayaH", "saMSayam", "saMSayasya", "saMSaye", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("prayojana", "prayojanam", "prayojanam", "prayojanasya", "prayojane", "N", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("dfzwAnta", "dfzwAntaH", "dfzwAntam", "dfzwAntasya", "dfzwAnte", "M", ["O13_ABSTRACT_VALUE_GOAL"]),
    ]
    categories_pl = [
        ("padArTAH", "padArTa", "M"), ("pramARAni", "pramARa", "N"), ("guRAH", "guRa", "M"),
        ("dravyARi", "dravya", "N"), ("aNgAni", "aNga", "N"), ("lakzaRAni", "lakzaRa", "N"),
        ("sADanAni", "sADana", "N"), ("tattvAni", "tattva", "N"), ("dozAH", "doza", "M"),
        ("BedAH", "Beda", "M"), ("DarmAH", "Darma", "M"), ("hetavaH", "hetu", "M"),
    ]
    shastra_verbs_pl = [
        ("Bavanti", "DHATU:01.0001", "P", "AKARMAKA", "KARTA"),
        ("santi", "DHATU:02.0060", "P", "AKARMAKA", "KARTA"),
        ("ucyante", "DHATU:02.0058", "A", "SAKARMAKA", "KARMA"),
        ("smftAH", None, None, None, None),  # skip non-tinanta in verb slot; keep finite!
        ("kaTyante", "DHATU:10.0397", "A", "SAKARMAKA", "KARMA"),
        ("jYAyante", "DHATU:09.0043", "A", "SAKARMAKA", "KARMA"),
        ("dfSyante", "DHATU:01.1143", "A", "SAKARMAKA", "KARMA"),
        ("vidyante", "DHATU:04.0067", "A", "AKARMAKA", "KARTA"),
    ]
    shastra_verbs_pl = [v for v in shastra_verbs_pl if v[1] is not None]
    shastra_verbs_sg_obj = [
        ("jAnAti", "DHATU:09.0043", "P"), ("vadati", "DHATU:01.1164", "P"),
        ("varRayati", "DHATU:10.0491", "P"), ("vicArayati", "DHATU:10.0155", "P"),
        ("smarati", "DHATU:01.1080", "P"), ("pratipAdayati", "DHATU:10.0150", "P"),
        ("aDIte", "DHATU:02.0041", "A"), ("rakzati", "DHATU:01.0741", "P"),
    ]
    thinkers = [
        ("AcAryaH", "AcArya", "M"), ("muniH", "muni", "M"), ("paRqitaH", "paRqita", "M"),
        ("vidvAn", "vidvas", "M"), ("SAstrakAraH", "SAstrakAra", "M"), ("guruH", "guru", "M"),
        ("fziH", "fzi", "M"), ("BAzyakAraH", "BAzyakAra", "M"), ("sUtrakAraH", "sUtrakAra", "M"),
        ("vyAKyAtA", "vyAKyAtf", "M"),
    ]
    shastra_locs = [
        ("SAstre", "SAstra", "N"), ("sUtre", "sUtra", "N"), ("BAzye", "BAzya", "N"),
        ("smftO", "smfti", "F"), ("vede", "veda", "M"), ("tattve", "tattva", "N"),
        ("darSane", "darSana", "N"), ("loke", "loka", "M"), ("tantre", "tantra", "N"),
        ("granTe", "granTa", "M"), ("nyAye", "nyAya", "M"),
    ]

    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 6:
        attempts += 1
        k_items = rng.randint(3, 7)
        chosen = rng.sample(shastra_items, k_items)
        pattern = rng.choice(["V1_ENUM", "V2_ENUM", "V6_CHAIN_ENUM"])
        conj_word = rng.choice(["ca", "ca", "ca", "vA"])

        tok_pairs = []
        edges = []
        negs = []

        if pattern == "V1_ENUM":
            # [opt Loc V7] + Item_1(V1) Item_2(V1) ... Item_k(V1) + ca/vA + [opt iti] + [opt Category_pl] + Verb_pl
            opt_loc_idx = None
            if rng.random() < 0.65:
                lc = rng.choice(shastra_locs)
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, _ensure_ont(engine, lc[1], ["O6_PLACE_SPACE"])))
            # Optional V6 modifier before first item
            opt_gen_idx = None
            if rng.random() < 0.50:
                gn = rng.choice(shastra_items)
                if gn not in chosen:
                    opt_gen_idx = len(tok_pairs)
                    tok_pairs.append(make_subanta_token(engine, f"t{opt_gen_idx}", gn[3], gn[0], gn[5], 6, 1, _ensure_ont(engine, gn[0], gn[6])))
            first_idx = len(tok_pairs)
            item_indices = []
            for it in chosen:
                ii = len(tok_pairs)
                item_indices.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[1], it[0], it[5], 1, 1, _ensure_ont(engine, it[0], it[6])))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_word, conj_word, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            iti_idx = None
            if rng.random() < 0.45:
                iti_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{iti_idx}", "iti", "iti", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            cat_idx = None
            if rng.random() < 0.60:
                ct = rng.choice(categories_pl)
                cat_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{cat_idx}", ct[0], ct[1], ct[2], 1, 3, _ensure_ont(engine, ct[1], ["O13_ABSTRACT_VALUE_GOAL"])))
            v_surf, v_did, v_padi, v_karm, v_abh = rng.choice(shastra_verbs_pl)
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara="LAT", padi=v_padi, purusha=1, vacana=3, karmakatva=v_karm, abhihita_slot=v_abh))

            # UD first-conjunct coordination edges (matching DCS Shastra!):
            # Verb -> first_idx (KARTA or KARMA); first_idx -> Item_2..Item_k (COORDINATION_CA_VA); last_idx -> ca (COORDINATION_CA_VA)
            main_role = "KARMA" if v_abh == "KARMA" else "KARTA"
            edges.append((v_idx, first_idx, main_role))
            for ii in item_indices[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((item_indices[-1], ca_idx, "COORDINATION_CA_VA"))
            if iti_idx is not None:
                edges.append((first_idx, iti_idx, "QUOTATION_ITI"))
            if cat_idx is not None:
                edges.append((v_idx, cat_idx, "VIDHEYA_VISHESHANA"))
            if opt_loc_idx is not None:
                edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
            if opt_gen_idx is not None:
                edges.append((first_idx, opt_gen_idx, "SHESHA_SHASHTHI_OTHER"))
            # Penalize adjacent chaining (Item_{k-1} -> Item_k) instead of first-conjunct (Item_1 -> Item_k)!
            if len(item_indices) >= 3:
                negs.append({
                    "negative_type": "WRONG_HEAD_CONFUSION",
                    "corrupted_edge_src": f"N{item_indices[-2]}",
                    "corrupted_edge_dst": f"N{item_indices[-1]}",
                    "gold_head": f"N{first_idx}",
                    "corrupted_label": "COORDINATION_CA_VA",
                    "gold_label": "COORDINATION_CA_VA",
                    "reason": "DCS Shastra UD first-conjunct coordination: all conjuncts attach to first conjunct Item_1!",
                })
        elif pattern == "V2_ENUM":
            # Thinker(V1) + [opt Loc] + Item_1(V2) Item_2(V2) ... Item_k(V2) + ca/vA + Verb_sg
            th = rng.choice(thinkers)
            tok_pairs.append(make_subanta_token(engine, "t0", th[0], th[1], th[2], 1, 1, _ensure_ont(engine, th[1], ["O1_HUMAN_DEVA"])))
            opt_loc_idx = None
            if rng.random() < 0.70:
                lc = rng.choice(shastra_locs)
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, _ensure_ont(engine, lc[1], ["O6_PLACE_SPACE"])))
            first_idx = len(tok_pairs)
            item_indices = []
            for it in chosen:
                ii = len(tok_pairs)
                item_indices.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[2], it[0], it[5], 2, 1, _ensure_ont(engine, it[0], it[6])))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_word, conj_word, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            ev_idx = None
            if rng.random() < 0.40:
                fp = rng.choice(["eva", "api", "tu", "hi"])
                ev_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{ev_idx}", fp, fp, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            v_surf, v_did, v_padi = rng.choice(shastra_verbs_sg_obj)
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara="LAT", padi=v_padi, purusha=1, vacana=1))

            edges.append((v_idx, 0, "KARTA"))
            edges.append((v_idx, first_idx, "KARMA"))
            for ii in item_indices[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((item_indices[-1], ca_idx, "COORDINATION_CA_VA"))
            if opt_loc_idx is not None:
                edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
            if ev_idx is not None:
                edges.append((v_idx, ev_idx, "PARTICLE_FOCUS"))
            if len(item_indices) >= 3:
                negs.append({
                    "negative_type": "WRONG_HEAD_CONFUSION",
                    "corrupted_edge_src": f"N{item_indices[-2]}",
                    "corrupted_edge_dst": f"N{item_indices[-1]}",
                    "gold_head": f"N{first_idx}",
                    "corrupted_label": "COORDINATION_CA_VA",
                    "gold_label": "COORDINATION_CA_VA",
                    "reason": "DCS Shastra UD first-conjunct coordination for V2 object list!",
                })
        else:
            # V6_CHAIN_ENUM: Item_1(V6) Item_2(V6) ... Item_k(V6) + ca + HeadNoun(V1) + [opt Loc V7] + [opt na] + Verb_sg
            first_idx = 0
            item_indices = []
            for it in chosen:
                ii = len(tok_pairs)
                item_indices.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[3], it[0], it[5], 6, 1, _ensure_ont(engine, it[0], it[6])))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_word, conj_word, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            head_it = rng.choice([x for x in shastra_items if x not in chosen])
            head_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{head_idx}", head_it[1], head_it[0], head_it[5], 1, 1, _ensure_ont(engine, head_it[0], head_it[6])))
            opt_loc_idx = None
            if rng.random() < 0.65:
                lc = rng.choice(shastra_locs)
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, _ensure_ont(engine, lc[1], ["O6_PLACE_SPACE"])))
            neg_idx = None
            if rng.random() < 0.30:
                neg_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{neg_idx}", "na", "na", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            v_idx = len(tok_pairs)
            v_surf, v_did, v_padi, v_karm, v_abh = rng.choice([
                ("Bavati", "DHATU:01.0001", "P", "AKARMAKA", "KARTA"),
                ("asti", "DHATU:02.0060", "P", "AKARMAKA", "KARTA"),
                ("ucyate", "DHATU:02.0058", "A", "SAKARMAKA", "KARMA"),
                ("dfSyate", "DHATU:01.1143", "A", "SAKARMAKA", "KARMA"),
                ("jYAyate", "DHATU:09.0043", "A", "SAKARMAKA", "KARMA"),
            ])
            tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara="LAT", padi=v_padi, purusha=1, vacana=1, karmakatva=v_karm, abhihita_slot=v_abh))

            edges.append((v_idx, head_idx, "KARMA" if v_abh == "KARMA" else "KARTA"))
            edges.append((head_idx, first_idx, "SHESHA_SHASHTHI_OTHER"))
            for ii in item_indices[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((item_indices[-1], ca_idx, "COORDINATION_CA_VA"))
            if opt_loc_idx is not None:
                edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
            if neg_idx is not None:
                edges.append((v_idx, neg_idx, "NEGATION_PRASAJYA"))

        seq += 1
        sid = f"P2-SHAS5-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5_SHAS_G{seq // 40:04d}", "P2_AUGMENTED", "SHASTRA_BHASHYA",
            tok_pairs, edges, v_idx, ["AMB-42"], contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 5B. REQ-3: LONG CLASSICAL KAVYA STACKED-VISHESHANA + MULTI-CLAUSE TREES
# (P2-KAVY5-*, 10-22 tokens, directly fixing STBC/Kavya #1 error: VISHESHANA_ATTRIBUTIVE!)
# ---------------------------------------------------------------------------
def generate_req3_long_kavya_visheshana(
    engine: PaniniEngine,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int = 3500,
) -> List[dict]:
    # Rich classical Kavya nouns (stem, v1, v2, v3, v6, v7, linga, ont)
    nouns_m = [
        ("nfpa", "nfpaH", "nfpam", "nfpeRa", "nfpasya", "nfpe", ["O1_HUMAN_DEVA"]),
        ("rAma", "rAmaH", "rAmam", "rAmeRa", "rAmasya", "rAme", ["O1_HUMAN_DEVA"]),
        ("hari", "hariH", "harim", "hariRA", "hareH", "harO", ["O1_HUMAN_DEVA"]),
        ("muni", "muniH", "munim", "muninA", "muneH", "munO", ["O1_HUMAN_DEVA"]),
        ("kavi", "kaviH", "kavim", "kavinA", "kaveH", "kavO", ["O1_HUMAN_DEVA"]),
        ("sUrya", "sUryaH", "sUryam", "sUryeRa", "sUryasya", "sUrye", ["O9_SUBSTANCE_DRAVYA"]),
        ("candra", "candraH", "candram", "candreRa", "candrasya", "candre", ["O9_SUBSTANCE_DRAVYA"]),
        ("gaja", "gajaH", "gajam", "gajena", "gajasya", "gaje", ["O2_ANIMAL_PRANI"]),
        ("siMha", "siMhaH", "siMham", "siMhena", "siMhasya", "siMhe", ["O2_ANIMAL_PRANI"]),
        ("aSva", "aSvaH", "aSvam", "aSvena", "aSvasya", "aSve", ["O2_ANIMAL_PRANI"]),
        ("giri", "giriH", "girim", "giriRA", "gireH", "girO", ["O6_PLACE_SPACE"]),
        ("meGa", "meGaH", "meGam", "meGena", "meGasya", "meGe", ["O9_SUBSTANCE_DRAVYA"]),
        ("vfkza", "vfkzaH", "vfkzam", "vfkzeRa", "vfkzasya", "vfkze", ["O3_PLANT_NATURAL"]),
        ("vAyu", "vAyuH", "vAyum", "vAyunA", "vAyoH", "vAyO", ["O9_SUBSTANCE_DRAVYA"]),
        ("sAgara", "sAgaraH", "sAgaram", "sAgareRa", "sAgarasya", "sAgare", ["O6_PLACE_SPACE"]),
        ("ASrama", "ASramaH", "ASramam", "ASrameRa", "ASramasya", "ASrame", ["O6_PLACE_SPACE"]),
        ("sEnika", "sEnikaH", "sEnikam", "sEnikena", "sEnikasya", "sEnike", ["O1_HUMAN_DEVA"]),
        ("dUta", "dUtaH", "dUtam", "dUtena", "dUtasya", "dUte", ["O1_HUMAN_DEVA"]),
        ("Satru", "SatruH", "Satrum", "SatruRA", "SatroH", "SatrO", ["O1_HUMAN_DEVA"]),
        ("deva", "devaH", "devam", "devena", "devasya", "deve", ["O1_HUMAN_DEVA"]),
    ]
    adjs_m = [
        ("vIra", "vIraH", "vIram", "vIreRa", "vIrasya", "vIre"),
        ("DArmika", "DArmikaH", "DArmikam", "DArmikeRa", "DArmikasya", "DArmike"),
        ("mahat", "mahAn", "mahAntam", "mahatA", "mahataH", "mahati"),
        ("SuBra", "SuBraH", "SuBram", "SuBreRa", "SuBrasya", "SuBre"),
        ("dIrGa", "dIrGaH", "dIrGam", "dIrGeRa", "dIrGasya", "dIrGe"),
        ("sundara", "sundaraH", "sundaram", "sundareRa", "sundarasya", "sundare"),
        ("tIvra", "tIvraH", "tIvram", "tIvreRa", "tIvrasya", "tIvre"),
        ("nIla", "nIlaH", "nIlam", "nIlena", "nIlasya", "nIle"),
        ("uttama", "uttamaH", "uttamam", "uttamena", "uttamasya", "uttame"),
        ("SrezWa", "SrezWaH", "SrezWam", "SrezWena", "SrezWasya", "SrezWe"),
        ("DIra", "DIraH", "DIram", "DIreRa", "DIrasya", "DIre"),
        ("SAnta", "SAntaH", "SAntam", "SAntena", "SAntasya", "SAnte"),
        ("prabala", "prabalaH", "prabalam", "prabalena", "prabalasya", "prabale"),
        ("pavitra", "pavitraH", "pavitram", "pavitreRa", "pavitrasya", "pavitre"),
        ("ujjvala", "ujjvalaH", "ujjvalam", "ujjvalena", "ujjvalasya", "ujjvale"),
        ("gamBIra", "gamBIraH", "gamBIram", "gamBIreRa", "gamBIrasya", "gamBIre"),
        ("divya", "divyaH", "divyam", "divyena", "divyasya", "divye"),
        ("amala", "amalaH", "amalam", "amalena", "amalasya", "amale"),
        ("balavat", "balavAn", "balavantam", "balavatA", "balavataH", "balavati"),
        ("vidvas", "vidvAn", "vidvAMsam", "viduzA", "viduzaH", "viduzi"),
        ("asO", "asO", "amum", "amunA", "amuzYa", "amuzmin"),
        ("saH", "saH", "tam", "tena", "tasya", "tasmin"),
        ("ayam", "ayam", "imam", "anena", "asya", "asmin"),
    ]
    nouns_n = [
        ("vanam", "vana", "vane", "vanasya", ["O6_PLACE_SPACE"]),
        ("nagaram", "nagara", "nagare", "nagarasya", ["O6_PLACE_SPACE"]),
        ("kAvyam", "kAvya", "kAvye", "kAvyasya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("puzpam", "puzpa", "puzpe", "puzpasya", ["O3_PLANT_NATURAL"]),
        ("jalam", "jala", "jale", "jalasya", ["O9_SUBSTANCE_DRAVYA"]),
        ("rAjyam", "rAjya", "rAjye", "rAjyasya", ["O6_PLACE_SPACE"]),
        ("gfham", "gfha", "gfhe", "gfhasya", ["O6_PLACE_SPACE"]),
        ("vacanam", "vacana", "vacane", "vacanasya", ["O13_ABSTRACT_VALUE_GOAL"]),
        ("ratnam", "ratna", "ratne", "ratnasya", ["O9_SUBSTANCE_DRAVYA"]),
        ("kAntAram", "kAntAra", "kAntAre", "kAntArasya", ["O6_PLACE_SPACE"]),
    ]
    adjs_n = [
        ("ramyam", "ramya", "ramye"), ("gahanam", "gahana", "gahane"), ("SItalam", "SItala", "SItale"),
        ("divyam", "divya", "divye"), ("pavitram", "pavitra", "pavitre"), ("mahat", "mahat", "mahati"),
        ("SuBram", "SuBra", "SuBre"), ("uttamam", "uttama", "uttame"), ("nUtanam", "nUtana", "nUtane"),
        ("Svetam", "Sveta", "Svete"), ("raktam", "rakta", "rakte"), ("nIlam", "nIla", "nIle"),
    ]
    ktvas = [
        ("dfzwvA", "DHATU:01.1143"), ("SrutvA", "DHATU:05.0024"), ("gatvA", "DHATU:01.1137"),
        ("kftvA", "DHATU:08.0010"), ("prApya", "DHATU:05.0016"), ("tyaktvA", "DHATU:01.1141"),
        ("smftvA", "DHATU:01.1080"), ("jYAtvA", "DHATU:09.0043"), ("Agatya", "DHATU:01.1137"),
        ("vilokya", "DHATU:01.0079"), ("samAsAdya", "DHATU:01.0990"), ("pUjayitvA", "DHATU:10.0140"),
    ]
    tumuns = [
        ("drazwum", "DHATU:01.1143"), ("gantum", "DHATU:01.1137"), ("kartum", "DHATU:08.0010"),
        ("rakzitum", "DHATU:01.0741"), ("jetum", "DHATU:01.0642"), ("Srotum", "DHATU:05.0024"),
    ]
    verbs = [
        ("paSyati", "DHATU:01.1143"), ("praviSati", "DHATU:06.0160"), ("rakzati", "DHATU:01.0741"),
        ("jayati", "DHATU:01.0642"), ("vadati", "DHATU:01.1164"), ("gacCati", "DHATU:01.1137"),
        ("karoti", "DHATU:08.0010"), ("smarati", "DHATU:01.1080"), ("tyajati", "DHATU:01.1141"),
        ("jagAda", "DHATU:01.0053"), ("prAviSat", "DHATU:06.0160"), ("akarot", "DHATU:08.0010"),
        ("apaSyat", "DHATU:01.1143"), ("uvAca", "DHATU:02.0058"),
    ]
    advs = [("mandam", "manda"), ("SIGram", "SIGra"), ("maDuram", "maDura"), ("saraBasam", "saraBasa"), ("sPuTam", "sPuTa")]

    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 6:
        attempts += 1
        # Pick distinct nouns: Karta(M, V1), Karma(M or N, V2), Loc(M or N, V7), Gen(M, V6)
        m_sample = rng.sample(nouns_m, 4)
        karta_n, karma_m, loc_m, gen_n = m_sample
        use_neut_karma = rng.random() < 0.45
        use_neut_loc = rng.random() < 0.45
        karma_n = rng.choice(nouns_n)
        loc_n = rng.choice([x for x in nouns_n if x[1] != karma_n[1]])

        # Pick 2-3 stacked adjectives for Karta, 1-2 for Karma, 1-2 for Loc!
        karta_adjs = rng.sample(adjs_m, rng.randint(2, 3))
        if use_neut_karma:
            karma_adjs = rng.sample(adjs_n, rng.randint(1, 2))
        else:
            karma_adjs = rng.sample([a for a in adjs_m if a not in karta_adjs], rng.randint(1, 2))
        if use_neut_loc:
            loc_adjs = rng.sample([a for a in adjs_n if not use_neut_karma or a not in karma_adjs], rng.randint(1, 2))
        else:
            loc_adjs = rng.sample([a for a in adjs_m if a not in karta_adjs and (use_neut_karma or a not in karma_adjs)], rng.randint(1, 2))

        tok_pairs = []
        edges = []
        negs = []

        # 1. Karta + stacked V1 Visheshanas (+ optional V6 modifier)
        karta_adj_idxs = []
        for a in karta_adjs:
            idx = len(tok_pairs)
            karta_adj_idxs.append(idx)
            tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[1], a[0], "M", 1, 1, _ensure_ont(engine, a[0], ["O10_QUALITY_GUNA"])))
        gen_idx = None
        if rng.random() < 0.65:
            gen_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{gen_idx}", gen_n[4], gen_n[0], "M", 6, 1, _ensure_ont(engine, gen_n[0], gen_n[6])))
        karta_idx = len(tok_pairs)
        tok_pairs.append(make_subanta_token(engine, f"t{karta_idx}", karta_n[1], karta_n[0], "M", 1, 1, _ensure_ont(engine, karta_n[0], karta_n[6])))

        # 2. Optional subordinate clause (Ktva/Lyap or Tumun) with its own V2 Karma!
        sub_kriya_idx = None
        sub_kriya_lbl = None
        sub_karma_idx = None
        if rng.random() < 0.60:
            sub_obj = rng.choice([x for x in nouns_n if x[1] not in (karma_n[1], loc_n[1])])
            sub_karma_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{sub_karma_idx}", sub_obj[0], sub_obj[1], "N", 2, 1, _ensure_ont(engine, sub_obj[1], sub_obj[4])))
            sub_kriya_idx = len(tok_pairs)
            if rng.random() < 0.72:
                kv_s, kv_d = rng.choice(ktvas)
                tok_pairs.append(make_subanta_token(engine, f"t{sub_kriya_idx}", kv_s, kv_s, "AVY", 0, 0, ["O11_ACTION_BHAVA"],
                                                    is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=kv_d))
                sub_kriya_lbl = "KRIYA_SUBORDINATION_PURVAKALA"
            else:
                tm_s, tm_d = rng.choice(tumuns)
                tok_pairs.append(make_subanta_token(engine, f"t{sub_kriya_idx}", tm_s, tm_s, "AVY", 0, 0, ["O11_ACTION_BHAVA"],
                                                    is_avy=True, is_krd=True, krt_class="TUMUN", krt_dhatu_id=tm_d))
                sub_kriya_lbl = "KRIYA_SUBORDINATION_HETU_TUMUN"

        # 3. Locative + stacked V7 Visheshanas
        loc_adj_idxs = []
        for a in loc_adjs:
            idx = len(tok_pairs)
            loc_adj_idxs.append(idx)
            if use_neut_loc:
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[2], a[1], "N", 7, 1, _ensure_ont(engine, a[1], ["O10_QUALITY_GUNA"])))
            else:
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[5], a[0], "M", 7, 1, _ensure_ont(engine, a[0], ["O10_QUALITY_GUNA"])))
        loc_idx = len(tok_pairs)
        if use_neut_loc:
            tok_pairs.append(make_subanta_token(engine, f"t{loc_idx}", loc_n[2], loc_n[1], "N", 7, 1, _ensure_ont(engine, loc_n[1], loc_n[4])))
        else:
            tok_pairs.append(make_subanta_token(engine, f"t{loc_idx}", loc_m[5], loc_m[0], "M", 7, 1, _ensure_ont(engine, loc_m[0], loc_m[6])))

        # 4. Main Karma + stacked V2 Visheshanas
        karma_adj_idxs = []
        for a in karma_adjs:
            idx = len(tok_pairs)
            karma_adj_idxs.append(idx)
            if use_neut_karma:
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[0], a[1], "N", 2, 1, _ensure_ont(engine, a[1], ["O10_QUALITY_GUNA"])))
            else:
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[2], a[0], "M", 2, 1, _ensure_ont(engine, a[0], ["O10_QUALITY_GUNA"])))
        karma_idx = len(tok_pairs)
        if use_neut_karma:
            tok_pairs.append(make_subanta_token(engine, f"t{karma_idx}", karma_n[0], karma_n[1], "N", 2, 1, _ensure_ont(engine, karma_n[1], karma_n[4])))
        else:
            tok_pairs.append(make_subanta_token(engine, f"t{karma_idx}", karma_m[2], karma_m[0], "M", 2, 1, _ensure_ont(engine, karma_m[0], karma_m[6])))

        # 5. Optional Kriya-Visheshana + Main Tinanta
        adv_idx = None
        if rng.random() < 0.35:
            ad = rng.choice(advs)
            adv_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{adv_idx}", ad[0], ad[1], "N", 2, 1, _ensure_ont(engine, ad[1], ["O10_QUALITY_GUNA"])))
        v_surf, v_did = rng.choice(verbs)
        v_idx = len(tok_pairs)
        lak = "LIT" if v_surf in ("jagAda", "uvAca") else ("LAN" if v_surf in ("prAviSat", "akarot", "apaSyat") else "LAT")
        tok_pairs.append(make_tinanta_token(engine, f"t{v_idx}", v_surf, v_did, lakara=lak, purusha=1, vacana=1))

        # Edges
        edges.append((v_idx, karta_idx, "KARTA"))
        for ai in karta_adj_idxs:
            edges.append((karta_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        if gen_idx is not None:
            edges.append((karta_idx, gen_idx, "SHESHA_SHASHTHI_OTHER"))
        edges.append((v_idx, loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
        for ai in loc_adj_idxs:
            edges.append((loc_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        edges.append((v_idx, karma_idx, "KARMA"))
        for ai in karma_adj_idxs:
            edges.append((karma_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        if sub_kriya_idx is not None:
            edges.append((v_idx, sub_kriya_idx, sub_kriya_lbl))
            edges.append((sub_kriya_idx, sub_karma_idx, "KARMA"))
        if adv_idx is not None:
            edges.append((v_idx, adv_idx, "KRIYA_VISHESHANA"))

        # Hard negatives: prevent attaching Karta's adjective to Karma/Loc or chaining adj->adj!
        negs.append({
            "negative_type": "WRONG_HEAD_CONFUSION",
            "corrupted_edge_src": f"N{karma_idx}", "corrupted_edge_dst": f"N{karta_adj_idxs[0]}",
            "gold_head": f"N{karta_idx}", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "VISHESHANA_ATTRIBUTIVE",
            "reason": "Long Kavya Visheshana agreement: V1 adjective attaches ONLY to V1 Karta noun!",
        })
        if len(karta_adj_idxs) >= 2:
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION",
                "corrupted_edge_src": f"N{karta_adj_idxs[1]}", "corrupted_edge_dst": f"N{karta_adj_idxs[0]}",
                "gold_head": f"N{karta_idx}", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "VISHESHANA_ATTRIBUTIVE",
                "reason": "Stacked Visheshanas all attach directly to the head noun (never chained adj->adj)!",
            })

        seq += 1
        sid = f"P2-KAVY5-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5_KAVY_G{seq // 40:04d}", "P2_AUGMENTED", "KAVYA_VERSE",
            tok_pairs, edges, v_idx, ["AMB-35", "AMB-52"], contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        # 40% gentle poetic hyperbaton (swapping 1-2 spans while keeping natural Kavya flow!)
        if rng.random() < 0.40:
            perm = list(range(len(tok_pairs)))
            # Displace 1-2 adjectives away from their head noun to teach long-distance Visheshana recovery!
            for _ in range(rng.randint(1, 2)):
                i1, i2 = rng.sample(range(len(perm) - 1), 2)
                perm[i1], perm[i2] = perm[i2], perm[i1]
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")

        sk = _surf_key(rec)
        if sk not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            out.append(rec)
    return out


def main():
    t0 = time.time()
    rng = random.Random(5050)
    engine = PaniniEngine(load_kosha=True)
    quotas = load_yaml_simple(SPEC_ROOT / "registries/coverage_quotas.yaml")
    axes = load_yaml_simple(SPEC_ROOT / "registries/dimension_axes.yaml")
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # 1. Load immutable splits_v4 (ALL 5 eval splits remain 100% IDENTICAL & LOCKED!)
    splits = {}
    for sp in ("train", "val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        recs = load_jsonl(SPLITS_V4_DIR / f"{sp}.jsonl")
        splits[sp] = recs
        print(f"Loaded v4 {sp}: {len(recs)} records", flush=True)

    eval_surfaces, eval_groups = set(), set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        for r in splits[sp]:
            eval_surfaces.add(_surf_key(r))
            eval_groups.add(r["meta"]["source_group_id"])

    train_all = list(splits["train"])
    seen = set(eval_surfaces) | {_surf_key(r) for r in train_all}

    # 2. Run all v5.0 targeted additions (ZERO teacher self-distillation, ZERO OOD leakage!)
    vst_recs = ingest_unused_real_gold_vst(engine, seen, eval_surfaces, eval_groups, valid_ambs)
    print(f"  + Real Human Gold VST (ud_pos_ner_dp_train_VST): {len(vst_recs)}", flush=True)

    amb14_recs = generate_req2a_amb14(engine, rng, seen, valid_ambs, target_n=2600)
    print(f"  + REQ-2a AMB-14 (Atyantasamyoga Kala/Adhva vs Karma): {len(amb14_recs)}", flush=True)

    amb38_recs = generate_req2b_amb38(engine, rng, seen, valid_ambs, target_n=2600)
    print(f"  + REQ-2b AMB-38 (Frozen n.2.1 Kriya-Visheshana vs Neuter Karma): {len(amb38_recs)}", flush=True)

    amb35_recs = generate_req2c_amb35_52(engine, rng, seen, valid_ambs, target_n=2600)
    print(f"  + REQ-2c AMB-35/52 (Guna vs Dravya Hyperbaton Anti-Inversion): {len(amb35_recs)}", flush=True)

    req2d_recs = generate_req2d_passive_neuter_and_sati(engine, rng, seen, valid_ambs, n_passive=1200, n_sati=1200)
    print(f"  + REQ-2d (Passive Neuter Syncretism + Split Sati-Saptami): {len(req2d_recs)}", flush=True)

    shas5_recs = generate_req3_shastra_enumerations(engine, rng, seen, valid_ambs, target_n=2500)
    print(f"  + REQ-3 Shastra Enumerative & Definition Trees (P2-SHAS5): {len(shas5_recs)}", flush=True)

    kavy5_recs = generate_req3_long_kavya_visheshana(engine, rng, seen, valid_ambs, target_n=3500)
    print(f"  + REQ-3 Long Classical Kavya Stacked-Visheshana Trees (P2-KAVY5): {len(kavy5_recs)}", flush=True)

    mk_non_stbc = [r for r in (train_all + vst_recs) if "-STBC" not in r["meta"]["sample_id"]]
    mk5_recs = generate_multikriya_cross_scrambles(
        mk_non_stbc, rng, seen, valid_ambs, prefix="P2-MKSC5", target_n=2000, pillar_override="P2_AUGMENTED",
    )
    print(f"  + REQ-3 Additional Multi-Kriya Cross-Clause Scrambles (P2-MKSC5): {len(mk5_recs)}", flush=True)

    # Merge into train + strict zero-leakage barrier
    added = vst_recs + amb14_recs + amb38_recs + amb35_recs + req2d_recs + shas5_recs + kavy5_recs + mk5_recs
    train_all.extend(added)
    train_all = [
        r for r in train_all
        if (_surf_key(r) not in eval_surfaces)
        and (r["meta"]["source_group_id"] not in eval_groups)
    ]

    # Write ALL 6 splits cleanly (eval splits strictly preserved from v4!)
    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_all)
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        atomic_write_jsonl(SPLITS_DIR / f"{sp}.jsonl", splits[sp])

    # Recompute coverage_cube_train.json & verify ZERO leakage across ALL 6 splits!
    cube, manifest = compute_coverage_cube(train_all, quotas, amb_reg, axes)
    atomic_write_json(COV_DIR / "coverage_cube_train.json", cube)
    atomic_write_json(COV_DIR / "backfill_manifest.json", manifest)

    leak_errs = check_split_leakage([
        str(SPLITS_DIR / "train.jsonl"),
        str(SPLITS_DIR / "val.jsonl"),
        str(SPLITS_DIR / "test.jsonl"),
        str(SPLITS_DIR / "ood_shloka.jsonl"),
        str(SPLITS_DIR / "ood_shastra.jsonl"),
    ])
    assert not leak_errs, f"LEAKAGE DETECTED: {leak_errs[:10]}"
    tr_surf = {_surf_key(r) for r in train_all}
    st_surf = {_surf_key(r) for r in splits["scrambled_multikriya_stress"]}
    assert len(tr_surf & st_surf) == 0, f"Stress surface leakage: {len(tr_surf & st_surf)}"

    amb_met = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) >= int(a["min_train"]))
    pillars = Counter(r["meta"]["provenance_pillar"] for r in train_all)
    regs = Counter(r["meta"]["register"] for r in train_all)
    summary = {
        "stage": "stage5_v5_dataset",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_total": len(train_all),
        "train_added_v5": len(added),
        "train_pillars": dict(pillars),
        "train_registers": dict(regs),
        "added_breakdown": {
            "real_gold_vst": len(vst_recs),
            "req2a_amb14_kala_adhva": len(amb14_recs),
            "req2b_amb38_kriya_visheshana": len(amb38_recs),
            "req2c_amb35_52_guna_dravya": len(amb35_recs),
            "req2d_passive_neuter_and_sati": len(req2d_recs),
            "req3_shastra_enumerations": len(shas5_recs),
            "req3_long_kavya_visheshana": len(kavy5_recs),
            "req3_multikriya_cross_scrambles": len(mk5_recs),
        },
        "eval_splits_unchanged_from_v4": {sp: len(splits[sp]) for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress")},
        "observed_dhatus": cube["observed_dhatu_count"],
        "observed_pratipadikas": cube["observed_pratipadika_count"],
        "amb_codes_meeting_quota": f"{amb_met}/56",
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(COV_DIR / "stage5_v5.done.json", summary)
    print("[PASS] V5 DATASET BUILD COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
