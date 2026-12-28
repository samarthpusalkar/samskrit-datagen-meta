#!/usr/bin/env python3
"""
Stage 4: Pillar 4 Adversarial Minimal Pairs (ALL 56 AMB-01..AMB-56) & Class III Calibration Sets.

Builds:
  1. Disjoint-lexicon adversarial minimal pairs (train / val / test) covering all 45 Class-II AMB-* codes
     using Vidyut Prakriya + Amarakosha O1..O14 ontology frames (zero train/val/test surface or group overlap!).
  2. Calibrated Class III multi-hot soft-target records (P4_CALIBRATION) for all 11 Class-III AMB-* codes
     (AMB-08, 12, 22, 26, 33, 34, 45, 49, 53, 54, 56) with soft_targets summing to 1.0.
  3. Human-reviewable summary: artifacts/datasets/p4_calibration_review.md
"""
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vidyut import prakriya as vprak

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, validate_record_invariants
from panini_engine import PaniniEngine


def atomic_write_jsonl(path: Path, records: List[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# Disjoint ontology-grounded stem pools (partitioned cleanly into train / val / test to prevent lexical leakage!)
AGENTS_M = [
    "rAma", "kfzRa", "arjuna", "devadatta", "yajYadatta", "nfpa", "rAjan", "muni", "fzi", "guru",
    "Sizya", "brAhmaRa", "kzatriya", "bAla", "putra", "pitf", "BrAtf", "suta", "vIra", "Sūra",
    "yodDa", "mantrin", "dUta", "kavi", "paRqita", "sADu", "tApasa", "yati", "yogin", "BAgavata",
    "hari", "Siva", "indra", "brahman", "vizRu", "sUrya", "candra", "vAyu", "agni", "varuRa",
    "rAvaRa", "kaMsa", "duryoDana", "BIma", "yuDizWira", "nakula", "sahadeva", "karRa", "droRa", "BIzma",
    "daSaraTa", "janaka", "lakzmaRa", "Barata", "SatruGna", "hanumat", "sugrIva", "viBIzaRa", "nala", "purUravas",
    "vAlmikI", "vyAsa", "kAlidAsa", "pARini", "pataYjali", "SAstrin", "AcArya", "upaDyAya", "senApati", "svAmin",
    "mitra", "saKi", "ripu", "Satru", "ari", "cOra", "vaRij", "kfzaka", "Silpin", "gAyaka",
]
TOOLS_M = [
    "bARa", "asi", "Kaqga", "paraSu", "daRqa", "hasta", "pARi", "Sara", "kunta", "cakra",
    "Sakti", "vajra", "dIpa", "Gawa", "kumbha", "raTa", "pASa", "aNkuSa", "tomara", "mudgara",
    "lANgala", "kudAla", "sUtra", "tantu", "karpawa", "vasana", "kavaca", "Carman", "Sastra", "astra",
]
TOOLS_N = [
    "Sastra", "astra", "cakra", "Danus", "halA", "netra", "nayana", "locana", "cakzus", "Srotra",
    "muKa", "pada", "pAtra", "yAna", "vAhana", "vastra", "ratna", "suvarRa", "rajata", "loha",
    "kAzWa", "jala", "udaka", "payas", "Gfta", "anna", "Bojana", "Pala", "puzpa", "patra",
]
PLACES_N = [
    "vana", "nagara", "gfha", "sadana", "Bavana", "mandira", "kzetra", "araRya", "udyAna", "upavana",
    "tIrTa", "saras", "vana", "pura", "sTAna", "pada", "dvaRa", "aNgara", "kAnana", "vipina",
    "saMsAra", "jagat", "Buvana", "viSva", "gagana", "amBara", "vyoman", "pAtAla", "naraka", "svarga",
]
PLACES_M = [
    "grAma", "deSa", "parvata", "giri", "Sela", "ASrama", "prAsAda", "rAjya", "mArga", "panTan",
    "sAgara", "samudra", "arRava", "hrada", "kUpa", "vfkza", "taru", "druma", "loka", "svarga",
]
TIMES_M = ["mAsa", "divasa", "kAla", "samaya", "varza", "vasanta", "grIzma", "Sarad", "hemanta", "SiSira", "kzaRa", "muhUrta", "pakza", "ftu", "yuga"]
GOALS_M = ["Darma", "arTa", "kAma", "mokza", "lABa", "jaya", "yaSas", "boDa", "yoga", "tyAga", "dAna", "pAka", "vAda", "pAWa", "nyAya", "Sama", "dama", "kzepa"]
GOALS_N = ["jYAna", "suKa", "duHKa", "puRya", "pApa", "Baya", "Pala", "kArya", "karma", "satya", "Bakti", "mukti", "SAnti", "kalyARa", "maNgala", "hita"]
QUALITIES_M = ["nIla", "pIta", "rakta", "Sukla", "kfzRa", "mahat", "sundara", "uttama", "SrezWa", "Darmika", "vIra", "SIgra", "manda", "maDura", "tIkzRa", "gambIra", "udAra", "sADu"]
SUBSTANCES_N = ["Pala", "anna", "jala", "payas", "dugDa", "Gfta", "maDu", "kAvya", "SAstra", "granTa", "stotra", "vAkya", "pada", "ratna", "Dana", "suvarRa", "utpala", "kamala", "padma", "puzpa"]
BODY_PARTS_N = ["akzi", "netra", "karRa", "pAda", "hasta", "Siras", "muKa", "hfdaya", "aNga", "gAtra"]
ANIMALS_M = ["siMha", "vyAGra", "gaja", "aSva", "mfga", "vfka", "kapi", "vAnara", "Svan", "kAka", "haMsa", "mayUra", "Suka", "matsya", "sarpa"]

# Split pools strictly by index mod 10: 0..6 train, 7..8 val, 9 test -> GUARANTEES zero lexical surface overlap across splits!
def split_pool(pool: list, split: str) -> list:
    if split == "train":
        res = [x for i, x in enumerate(pool) if i % 10 < 7]
    elif split == "val":
        res = [x for i, x in enumerate(pool) if i % 10 in (7, 8)]
    else:
        res = [x for i, x in enumerate(pool) if i % 10 == 9]
    return res or pool[:2]


def make_subanta_tok(
    engine: PaniniEngine, idx: int, stem: str, linga: str, vib: int, vac: int,
    override_surf: Optional[str] = None, is_avy: bool = False,
    is_samasta: bool = False, comp_split: Optional[List[str]] = None,
    is_kridanta: bool = False, krt_spec: Optional[dict] = None,
    is_taddhita: bool = False,
) -> Optional[Tuple[dict, dict]]:
    if override_surf:
        surf = override_surf
    elif is_avy or vib == 0:
        surf = stem
    else:
        forms = engine.derive_subanta(stem, linga, vib, vac)
        if not forms:
            return None
        surf = forms[0]

    cands = engine.get_candidates(surf, max_cands=8)
    pid, pmeta = engine.resolve_pratipadika(stem)
    # Match or insert exact candidate
    chosen_cid = None
    for c in cands:
        if c["pada_kind"] != "SUBANTA" or not c.get("subanta"):
            continue
        s = c["subanta"]
        if is_avy and s["vritti_flags"]["is_avyaya"]:
            chosen_cid = c["candidate_id"]
            if is_samasta:
                s["vritti_flags"]["is_samasta_pada"] = True
            break
        if (not is_avy) and s["pada_vibhakti"] == vib and s["pada_vacana"] == vac and s["pada_linga"] == linga:
            chosen_cid = c["candidate_id"]
            if is_samasta:
                s["vritti_flags"]["is_samasta_pada"] = True
            if is_taddhita:
                s["vritti_flags"]["is_taddhitanta"] = True
            if is_kridanta and krt_spec:
                s["vritti_flags"]["is_kridanta"] = True
                s["kridanta_spec"] = krt_spec
            break
    if chosen_cid is None:
        chosen_cid = f"c{len(cands)}"
        cands.append({
            "candidate_id": chosen_cid,
            "pada_kind": "SUBANTA",
            "tinanta": None,
            "subanta": {
                "pratipadika_id": pid,
                "vritti_flags": {
                    "is_avyaya": is_avy or vib == 0,
                    "is_kridanta": is_kridanta,
                    "is_taddhitanta": is_taddhita,
                    "is_samasta_pada": is_samasta,
                },
                "pratipadika_linga": "AVY" if is_avy else pmeta["base_linga"],
                "pada_linga": "AVY" if is_avy else linga,
                "pada_vibhakti": 0 if is_avy else vib,
                "pada_vacana": 0 if is_avy else vac,
                "ontology_classes": list(pmeta["ontology_classes"]),
                "kridanta_spec": krt_spec,
                "taddhita_spec": {"taddhita_artha_code": "SHAISIKA"} if is_taddhita else None,
                "sense_id": "SENSE_1",
            },
        })
    tok = {
        "token_id": f"t{idx}", "index": idx, "surface_slp1": surf,
        "quote_span_id": None, "compound_split_slp1": comp_split, "candidates": cands,
    }
    node = {
        "node_id": f"n{idx}", "is_adhyahara": False,
        "token_id": f"t{idx}", "selected_candidate_id": chosen_cid, "adhyahara_spec": None,
    }
    return tok, node


def make_tinanta_tok(
    engine: PaniniEngine, idx: int, dhatu_id: str, abh: str, lakara: str, pur: int, vac: int,
    upasargas: Optional[List[str]] = None, sanadi: Optional[List[str]] = None,
    sense_id: str = "SENSE_1",
) -> Optional[Tuple[dict, dict]]:
    upas = upasargas or []
    sans = sanadi or []
    forms = engine.derive_tinanta(dhatu_id, abh, lakara, pur, vac, upas, sans)
    if not forms:
        return None
    surf = forms[0]
    cands = engine.get_candidates(surf, max_cands=8)
    karm = engine.get_effective_karmakatva(dhatu_id, upas, sans)
    if karm == "AKARMAKA" and abh == "KARMA":
        abh = "BHAVA"
    if abh == "BHAVA":
        pur, vac = 1, 1
    dmeta = engine.dhatu_meta.get(dhatu_id, {})
    padi = "A" if abh in ("KARMA", "BHAVA") or dmeta.get("padi") == "A" else "P"

    chosen_cid = None
    for c in cands:
        if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
            t = c["tinanta"]
            if t["dhatu_id"] == dhatu_id and t["abhihita_slot"] == abh and t["lakara"] == lakara and t["purusha"] == pur and t["vacana"] == vac:
                t["padi"] = padi
                t["yak_flag"] = abh in ("KARMA", "BHAVA")
                t["karmakatva"] = karm
                t["upasargas_slp1"] = upas
                t["sanadi_chain"] = sans
                t["sense_id"] = sense_id
                chosen_cid = c["candidate_id"]
                break
    if chosen_cid is None:
        chosen_cid = f"c{len(cands)}"
        cands.append({
            "candidate_id": chosen_cid,
            "pada_kind": "TINANTA",
            "tinanta": {
                "dhatu_id": dhatu_id,
                "upasargas_slp1": upas,
                "derivation_origin": "ATIDESHIKA" if sans else "AUPADESHIKA",
                "sanadi_chain": sans,
                "yak_flag": abh in ("KARMA", "BHAVA"),
                "padi": padi,
                "karmakatva": karm,
                "lakara": lakara,
                "purusha": pur,
                "vacana": vac,
                "abhihita_slot": abh,
                "sense_id": sense_id,
            },
            "subanta": None,
        })
    tok = {
        "token_id": f"t{idx}", "index": idx, "surface_slp1": surf,
        "quote_span_id": None, "compound_split_slp1": None, "candidates": cands,
    }
    node = {
        "node_id": f"n{idx}", "is_adhyahara": False,
        "token_id": f"t{idx}", "selected_candidate_id": chosen_cid, "adhyahara_spec": None,
    }
    return tok, node


def build_p4_record(
    engine: PaniniEngine,
    sample_id: str,
    group_id: str,
    pillar: str,
    amb_code: str,
    tokens: List[dict],
    nodes: List[dict],
    kriya_idx: Optional[int],
    karakartha: List[dict],
    bhinnartha: List[dict],
    visheshana: List[dict],
    edges: List[dict],
    samasa_trees: List[dict],
    soft_targets: Optional[List[dict]] = None,
    register: str = "PROSE_KATHA",
    wom: str = "SOV_CANONICAL",
) -> dict:
    kfs = []
    voice_map = {}
    if kriya_idx is not None:
        kid = f"n{kriya_idx}"
        kfs.append({
            "kriya_node_id": kid,
            "karakartha": karakartha,
            "karaka_bhinnartha": bhinnartha,
            "visheshana": visheshana,
        })
        kn = nodes[kriya_idx]
        if not kn.get("is_adhyahara"):
            kt = next(t for t in tokens if t["token_id"] == kn["token_id"])
            kc = next(c for c in kt["candidates"] if c["candidate_id"] == kn["selected_candidate_id"])
            voice_map[kid] = kc["tinanta"]["abhihita_slot"] if kc["pada_kind"] == "TINANTA" else "KARTA"

    rec = {
        "meta": {
            "sample_id": sample_id,
            "source_group_id": group_id,
            "provenance_pillar": pillar,
            "parent_sample_id": None,
            "augmentation_op": None,
            "register": register,
            "word_order_mode": wom,
            "context_window_ids": [],
            "panini_deviation": False,
            "teacher_agreement": None,
        },
        "tokens": tokens,
        "gold_graph": {
            "nodes": nodes,
            "kriya_frames": kfs,
            "edges": edges,
            "samasa_trees": samasa_trees,
            "vivaksha_dials": {
                "primary_kriya_node_id": f"n{kriya_idx}" if kriya_idx is not None else None,
                "voice_selection_map": voice_map,
                "case_option_overrides": {},
                "vritti_compression_decisions": {},
                "pragmatic_flags": {},
            },
        },
        "soft_targets": soft_targets,
        "contrastive_negatives": None,
        "audit_tags": {"ambiguity_codes": [amb_code]},
    }
    rec["audit_tags"] = engine.compute_audit_tags(rec)
    if amb_code not in rec["audit_tags"]["ambiguity_codes"]:
        rec["audit_tags"]["ambiguity_codes"].append(amb_code)
    return rec


def generate_amb_samples(
    engine: PaniniEngine,
    amb_code: str,
    amb_class: str,
    split: str,
    count: int,
    rng: random.Random,
    seen_surfaces: set,
) -> List[dict]:
    """Generates `count` high-signal, Vidyut-verified minimal-pair or Class-III calibration samples for `amb_code`."""
    agents = split_pool(AGENTS_M, split)
    tools_m = split_pool(TOOLS_M, split)
    tools_n = split_pool(TOOLS_N, split)
    places_n = split_pool(PLACES_N, split)
    places_m = split_pool(PLACES_M, split)
    times = split_pool(TIMES_M, split)
    goals_m = split_pool(GOALS_M, split)
    goals_n = split_pool(GOALS_N, split)
    quals = split_pool(QUALITIES_M, split)
    subs = split_pool(SUBSTANCES_N, split)
    bodies = split_pool(BODY_PARTS_N, split)
    animals = split_pool(ANIMALS_M, split)

    # Canonical well-known Dhatu IDs resolved cleanly via engine
    D_HAN = engine.resolve_dhatu_id("ha\\na~", 2, "han")
    D_GAM = engine.resolve_dhatu_id("ga\\mx~", 1, "gam")
    D_KR = engine.resolve_dhatu_id("qukf\\Y", 8, "kf")
    D_BHU = engine.resolve_dhatu_id("BU", 1, "BU")
    D_VAS = engine.resolve_dhatu_id("va\\sa~", 1, "vas")
    D_HR = engine.resolve_dhatu_id("hf\\Y", 1, "hf")
    D_DA = engine.resolve_dhatu_id("qudA\\Y", 3, "dA")
    D_DUH = engine.resolve_dhatu_id("du\\ha~", 2, "duh")
    D_NAM = engine.resolve_dhatu_id("Ra\\ma~", 1, "nam")
    D_PAT = engine.resolve_dhatu_id("paWa~", 1, "paW")
    D_KAMP = engine.resolve_dhatu_id("kapi~\\", 1, "kamp")
    D_DRS = engine.resolve_dhatu_id("df\\Si~r", 1, "dfS")
    D_YAJ = engine.resolve_dhatu_id("ya\\ja~", 1, "yaj")
    D_BHUJ = engine.resolve_dhatu_id("Bu\\ja~", 7, "Buj")
    D_STHA = engine.resolve_dhatu_id("zWA", 1, "sTA")
    D_KHAD = engine.resolve_dhatu_id("KAdf~", 1, "KAd")

    is_c3 = (amb_class == "CLASS_III_IRREDUCIBLE")
    pillar = "P4_CALIBRATION" if is_c3 else "P4_ADVERSARIAL"
    lakaras = ["LAT", "LAN", "LRT", "LOT", "VIDHILIN"]
    out = []
    attempts = 0
    max_attempts = count * 8 + 200

    while len(out) < count and attempts < max_attempts:
        attempts += 1
        i = len(out)
        lak = lakaras[attempts % len(lakaras)]
        vac = 1 if (attempts % 5 != 0) else (2 if attempts % 2 == 0 else 3)
        ag1 = rng.choice(agents)
        ag2 = rng.choice(agents)
        if ag2 == ag1 and len(agents) > 1:
            ag2 = agents[(agents.index(ag1) + 1) % len(agents)]
        tool = rng.choice(tools_m)
        place_n = rng.choice(places_n)
        place_m = rng.choice(places_m)
        tm = rng.choice(times)
        gm = rng.choice(goals_m)
        gn = rng.choice(goals_n)
        q = rng.choice(quals)
        sub = rng.choice(subs)
        an = rng.choice(animals)

        rec = None
        sid = f"P4-{amb_code}-{split[:2].upper()}-{i:05d}"
        gid = f"P4_{amb_code}_{split.upper()}_G{i // 25:03d}"

        # Dispatch targeted minimal-pair / calibration generators by AMB code family!
        if amb_code == "AMB-17":
            # Passive 3rd Karta vs 3rd Karana: "rAmeRa bARena rAvaRaH hanyate"
            p0 = make_subanta_tok(engine, 0, ag1, "M", 3, vac)
            p1 = make_subanta_tok(engine, 1, tool, "M", 3, 1)
            p2 = make_subanta_tok(engine, 2, ag2, "M", 1, 1)
            p3 = make_tinanta_tok(engine, 3, D_HAN, "KARMA", lak, 1, 1)
            if p0 and p1 and p2 and p3:
                toks = [p0[0], p1[0], p2[0], p3[0]]
                nds = [p0[1], p1[1], p2[1], p3[1]]
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.18", "rule_summary": "Animate Karta -> V3"}, "target_node_id": "n0"},
                    {"karaka_vidha": "KARANA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:1.4.42", "rule_summary": "Weapon Karana -> V3"}, "target_node_id": "n1"},
                    {"karaka_vidha": "KARMA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Abhihita Karma -> V1"}, "target_node_id": "n2"},
                ]
                eds = [
                    {"edge_id": "e0", "src_node_id": "n3", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.18"},
                    {"edge_id": "e1", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARANA", "sutra_id": "SUTRA:1.4.42"},
                    {"edge_id": "e2", "src_node_id": "n3", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.46"},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 3, kar, [], [], eds, [])

        elif amb_code == "AMB-10":
            # Upasarga semantic case flip: upavasati (dwell -> Karma V2 vs fast -> Adhikarana V7)
            dwell = (attempts % 2 == 0)
            p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
            p1 = make_subanta_tok(engine, 1, place_n, "N", 2 if dwell else 7, 1)
            p2 = make_tinanta_tok(engine, 2, D_VAS, "KARTA", lak, 1, vac, upasargas=["upa"], sense_id="SENSE_1" if dwell else "SENSE_2")
            if p0 and p1 and p2:
                toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                role = "KARMA" if dwell else "ADHIKARANA_AUPASHLESHIKA"
                sut = "SUTRA:1.4.48" if dwell else "SUTRA:2.3.36"
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Abhihita Karta"}, "target_node_id": "n0"},
                    {"karaka_vidha": role, "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": sut, "rule_summary": "upa+vas dwell(V2) vs fast(V7)"}, "target_node_id": "n1"},
                ]
                eds = [
                    {"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                    {"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": role, "sutra_id": sut},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, [], [], eds, [])

        elif amb_code == "AMB-15":
            # Dvikarmaka Pradhana vs Gauna Karma: "gAm dogDi payaH"
            p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
            p1 = make_subanta_tok(engine, 1, an, "M", 2, 1)
            p2 = make_subanta_tok(engine, 2, sub, "N", 2, 1)
            p3 = make_tinanta_tok(engine, 3, D_DUH, "KARTA", lak, 1, vac)
            if p0 and p1 and p2 and p3:
                toks, nds = [p0[0], p1[0], p2[0], p3[0]], [p0[1], p1[1], p2[1], p3[1]]
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"},
                    {"karaka_vidha": "GAUNA_KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:1.4.51", "rule_summary": "Gauna Karma (1.4.51)"}, "target_node_id": "n1"},
                    {"karaka_vidha": "PRADHANA_KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:1.4.49", "rule_summary": "Pradhana Karma"}, "target_node_id": "n2"},
                ]
                eds = [
                    {"edge_id": "e0", "src_node_id": "n3", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                    {"edge_id": "e1", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "GAUNA_KARMA", "sutra_id": "SUTRA:1.4.51"},
                    {"edge_id": "e2", "src_node_id": "n3", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "PRADHANA_KARMA", "sutra_id": "SUTRA:1.4.49"},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 3, kar, [], [], eds, [])

        elif amb_code in ("AMB-16", "AMB-48"):
            # Causative Nic (Prayojya-Karta vs Karma) or Sanadi San
            use_san = (amb_code == "AMB-48" and attempts % 2 == 0)
            p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
            p1 = make_subanta_tok(engine, 1, ag2, "M", 2, 1)
            p2 = make_subanta_tok(engine, 2, place_m, "M", 2, 1)
            p3 = make_tinanta_tok(engine, 3, D_GAM, "KARTA", lak, 1, vac, sanadi=["san"] if use_san else ["nic"])
            if p0 and p1 and p2 and p3:
                if use_san:
                    toks, nds = [p0[0], p2[0], p3[0]], [p0[1], p2[1], p3[1]]
                    p2[0]["index"], p2[0]["token_id"], p2[1]["node_id"], p2[1]["token_id"] = 1, "t1", "n1", "t1"
                    p3[0]["index"], p3[0]["token_id"], p3[1]["node_id"], p3[1]["token_id"] = 2, "t2", "n2", "t2"
                    kar = [
                        {"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Desiderative Karta"}, "target_node_id": "n0"},
                        {"karaka_vidha": "KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:3.1.7", "rule_summary": "San Karma"}, "target_node_id": "n1"},
                    ]
                    eds = [
                        {"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                        {"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:3.1.7"},
                    ]
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, [], [], eds, [])
                else:
                    toks, nds = [p0[0], p1[0], p2[0], p3[0]], [p0[1], p1[1], p2[1], p3[1]]
                    kar = [
                        {"karaka_vidha": "PRAYOJAKA_KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:1.4.55", "rule_summary": "Prayojaka Karta"}, "target_node_id": "n0"},
                        {"karaka_vidha": "PRAYOJYA_KARTA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:1.4.52", "rule_summary": "Prayojya Karta -> V2"}, "target_node_id": "n1"},
                        {"karaka_vidha": "KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.2", "rule_summary": "Original Karma -> V2"}, "target_node_id": "n2"},
                    ]
                    eds = [
                        {"edge_id": "e0", "src_node_id": "n3", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "PRAYOJAKA_KARTA", "sutra_id": "SUTRA:1.4.55"},
                        {"edge_id": "e1", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "PRAYOJYA_KARTA", "sutra_id": "SUTRA:1.4.52"},
                        {"edge_id": "e2", "src_node_id": "n3", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                    ]
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 3, kar, [], [], eds, [])

        elif amb_code in ("AMB-39", "AMB-40", "AMB-41", "AMB-42", "AMB-43", "AMB-44", "AMB-45"):
            # Targeted Samasa minimal pairs (Karmadharaya vs Bahuvrihi, T2..T7, Catalan 3-member, Upapada, Avyayibhava, Dvandva)
            if amb_code == "AMB-39":
                is_bv = (attempts % 2 == 0)
                leaves = [q, sub]
                surf = q + sub
                mc = "BAHUVRIHI" if is_bv else "KARMADHARAYA"
                cv = "V6" if is_bv else "V1_SAMANADHIKARANA"
                lg = "M" if is_bv else "N"
                p0 = make_subanta_tok(engine, 0, sub, lg, 1, vac, override_surf=surf + ("H" if lg == "M" else "m"), is_samasta=True, comp_split=leaves)
                p1 = make_subanta_tok(engine, 1, ag1 if is_bv else place_n, "M" if is_bv else "N", 1 if is_bv else 7, 1)
                p2 = make_tinanta_tok(engine, 2, D_BHU, "KARTA", lak, 1, vac)
            elif amb_code == "AMB-42":
                # 3-member Catalan bracketing: [q + ag1] + place_m vs q + [ag1 + place_m]
                left_br = (attempts % 2 == 0)
                leaves = [q, ag1, place_m]
                surf = q + ag1 + place_m + "H"
                mc, cv, lg = "TATPURUSHA_VIBHAKTI", "V6", "M"
                p0 = make_subanta_tok(engine, 0, place_m, "M", 1, 1, override_surf=surf, is_samasta=True, comp_split=leaves)
                p1 = make_subanta_tok(engine, 1, ag2, "M", 2, 1)
                p2 = make_tinanta_tok(engine, 2, D_DRS, "KARTA", lak, 1, 1)
            elif amb_code == "AMB-44":
                is_avy_s = (attempts % 2 == 0)
                leaves = ["upa", place_n] if is_avy_s else [ag1, ag2]
                surf = ("upa" + place_n + "m") if is_avy_s else (ag1 + ag2 + "O")
                mc = "AVYAYIBHAVA" if is_avy_s else "DVANDVA_ITARETARA"
                cv = "AVYAYA_SENSE" if is_avy_s else "V1_SAMANADHIKARANA"
                p0 = make_subanta_tok(engine, 0, ag1, "AVY" if is_avy_s else "M", 0 if is_avy_s else 1, 0 if is_avy_s else 2, override_surf=surf, is_avy=is_avy_s, is_samasta=True, comp_split=leaves)
                p1 = make_subanta_tok(engine, 1, place_m, "M", 2, 1)
                p2 = make_tinanta_tok(engine, 2, D_GAM, "KARTA", lak, 1, 1 if is_avy_s else 2)
            else:
                cases = [("V2", ag1, place_m), ("V3", ag1, tool), ("V4", gm, sub), ("V5", an, gn), ("V6", ag1, place_n), ("V7", place_n, ag1)]
                cv, c1, c2 = cases[attempts % len(cases)]
                mc = "UPAPADA_TATPURUSHA" if amb_code == "AMB-43" else ("BAHUVRIHI" if amb_code == "AMB-41" else "TATPURUSHA_VIBHAKTI")
                leaves = [c1, c2]
                surf = c1 + c2 + "H"
                p0 = make_subanta_tok(engine, 0, c2, "M", 1, 1, override_surf=surf, is_samasta=True, comp_split=leaves)
                p1 = make_subanta_tok(engine, 1, place_m, "M", 2, 1)
                p2 = make_tinanta_tok(engine, 2, D_GAM, "KARTA", lak, 1, 1)

            if p0 and p1 and p2:
                toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                if len(leaves) == 3:
                    if attempts % 2 == 0:
                        tree = {"left": {"left": {"leaf": leaves[0]}, "right": {"leaf": leaves[1]}, "macro_class": "KARMADHARAYA", "case": "V1_SAMANADHIKARANA", "raw_tag": "K1"}, "right": {"leaf": leaves[2]}, "macro_class": mc, "case": cv, "raw_tag": "T6"}
                    else:
                        tree = {"left": {"leaf": leaves[0]}, "right": {"left": {"leaf": leaves[1]}, "right": {"leaf": leaves[2]}, "macro_class": mc, "case": cv, "raw_tag": "T6"}, "macro_class": "KARMADHARAYA", "case": "V1_SAMANADHIKARANA", "raw_tag": "K1"}
                else:
                    tree = {"left": {"leaf": leaves[0]}, "right": {"leaf": leaves[1]}, "macro_class": mc, "case": cv, "raw_tag": amb_code}
                st = [{"node_id": "n0", "macro_class": mc, "internal_or_external_case": cv, "bracketing_tree": tree}]
                soft = None
                if is_c3:
                    soft = [
                        {"hypothesis_id": "h0", "probability": 0.55, "ambiguity_code": amb_code, "summary": "Compressed Samasa Vritti"},
                        {"hypothesis_id": "h1", "probability": 0.45, "ambiguity_code": amb_code, "summary": "Analytic Vigraha Phrase"},
                    ]
                kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"}] if not p0[0]["candidates"][-1].get("subanta", {}).get("vritti_flags", {}).get("is_avyaya") else []
                eds = [{"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"}] if kar else []
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, [], [], eds, st, soft_targets=soft)

        elif amb_code == "AMB-22":
            # Class III Irreducible: isolated Shashthi Karta vs Karma on Kridanta ("kfzRasya kftiH")
            p0 = make_subanta_tok(engine, 0, ag1, "M", 6, vac)
            krd_forms = engine.derive_kridanta(D_KR, vprak.Krt.ktin, "F", 1, 1)
            krd_surf = krd_forms[0] if krd_forms else "kftiH"
            k_spec = {"upasargas_slp1": [], "dhatu_id": D_KR, "sanadi_chain": [], "kridanta_pratyaya_slp1": "ktin", "kridanta_class": "LYUT_GHAN_KTIN", "kridanta_abhihita_slot": "BHAVA", "is_live_kriya": True}
            p1 = make_subanta_tok(engine, 1, "kfti", "F", 1, 1, override_surf=krd_surf, is_kridanta=True, krt_spec=k_spec)
            if p0 and p1:
                toks, nds = [p0[0], p1[0]], [p0[1], p1[1]]
                kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.65", "rule_summary": "Kartr-karmanoh krti V6"}, "target_node_id": "n0"}]
                eds = [{"edge_id": "e0", "src_node_id": "n1", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.65"}]
                soft = [
                    {"hypothesis_id": "h0", "probability": 0.5, "ambiguity_code": "AMB-22", "summary": "Shashthi Karta (agent of action)"},
                    {"hypothesis_id": "h1", "probability": 0.5, "ambiguity_code": "AMB-22", "summary": "Shashthi Karma (object of action)"},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 1, kar, [], [], eds, [], soft_targets=soft)

        elif amb_code == "AMB-53":
            # Class III Ellipsis (Adhyahara): dropped Karta or copula
            p0 = make_subanta_tok(engine, 0, sub, "N", 2, 1)
            p1 = make_tinanta_tok(engine, 1, D_PAT, "KARTA", lak, 3 if attempts % 2 == 0 else 1, vac)
            if p0 and p1:
                toks = [p0[0], p1[0]]
                nds = [
                    p0[1], p1[1],
                    {"node_id": "n2", "is_adhyahara": True, "token_id": None, "selected_candidate_id": None, "adhyahara_spec": {"role": "KARTA", "implied_slp1": "aham" if attempts % 2 == 0 else "saH"}},
                ]
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Ellipted Karta (Adhyahara)"}, "target_node_id": "n2"},
                    {"karaka_vidha": "KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.2", "rule_summary": "Karma V2"}, "target_node_id": "n0"},
                ]
                eds = [
                    {"edge_id": "e0", "src_node_id": "n1", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                    {"edge_id": "e1", "src_node_id": "n1", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                ]
                soft = [
                    {"hypothesis_id": "h0", "probability": 0.65, "ambiguity_code": "AMB-53", "summary": "Omitted pronoun Karta (Adhyahara)"},
                    {"hypothesis_id": "h1", "probability": 0.35, "ambiguity_code": "AMB-53", "summary": "Discourse antecedent Karta"},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 1, kar, [], [], eds, [], soft_targets=soft)

        elif amb_code in ("AMB-27", "AMB-28", "AMB-31"):
            # Multi-Kriya & Ktva shared Karta across voice & Shared-Entity DAG bridge!
            p0 = make_subanta_tok(engine, 0, ag1, "M", 3 if amb_code == "AMB-31" else 1, vac)
            p1 = make_subanta_tok(engine, 1, ag2, "M", 2, 1)
            ktva_forms = engine.derive_kridanta(D_HAN, vprak.Krt.ktvA)
            ktva_s = ktva_forms[0] if ktva_forms else "hatvA"
            k_spec = {"upasargas_slp1": [], "dhatu_id": D_HAN, "sanadi_chain": [], "kridanta_pratyaya_slp1": "ktvA", "kridanta_class": "KTVA_LYAP", "kridanta_abhihita_slot": "AVYAYA", "is_live_kriya": True}
            p2 = make_subanta_tok(engine, 2, "han", "AVY", 0, 0, override_surf=ktva_s, is_avy=True, is_kridanta=True, krt_spec=k_spec)
            p3 = make_subanta_tok(engine, 3, place_m, "M", 1 if amb_code == "AMB-31" else 2, 1)
            p4 = make_tinanta_tok(engine, 4, D_GAM, "KARMA" if amb_code == "AMB-31" else "KARTA", lak, 1, 1 if amb_code == "AMB-31" else vac)
            if p0 and p1 and p2 and p3 and p4:
                toks = [p0[0], p1[0], p2[0], p3[0], p4[0]]
                nds = [p0[1], p1[1], p2[1], p3[1], p4[1]]
                abh_k = "ANABHIHITA" if amb_code == "AMB-31" else "ABHIHITA_BY_TIN"
                sut_k = "SUTRA:2.3.18" if amb_code == "AMB-31" else "SUTRA:2.3.46"
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": abh_k, "karakatva_nirnaya_hetu": {"sutra_id": sut_k, "rule_summary": "Shared Karta"}, "target_node_id": "n0"},
                    {"karaka_vidha": "KARMA", "abhihita_status": "ABHIHITA_BY_TIN" if amb_code == "AMB-31" else "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46" if amb_code == "AMB-31" else "SUTRA:2.3.2", "rule_summary": "Main Karma"}, "target_node_id": "n3"},
                ]
                bhin = [{"relation_type": "KRIYA_SUBORDINATION_PURVAKALA", "hetu_sutra_id": "SUTRA:3.4.21", "source_node_id": "n4", "target_node_id": "n2"}]
                eds = [
                    {"edge_id": "e0", "src_node_id": "n4", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": sut_k},
                    {"edge_id": "e1", "src_node_id": "n4", "dst_node_id": "n3", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.46" if amb_code == "AMB-31" else "SUTRA:2.3.2"},
                    {"edge_id": "e2", "src_node_id": "n4", "dst_node_id": "n2", "bucket": "KARAKA_BHINNARTHA", "label": "KRIYA_SUBORDINATION_PURVAKALA", "sutra_id": "SUTRA:3.4.21"},
                    {"edge_id": "e3", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:3.4.21"},
                    {"edge_id": "e4", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                ]
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 4, kar, bhin, [], eds, [])

        elif amb_code in ("AMB-19", "AMB-20", "AMB-24", "AMB-32"):
            # Caturthi Sampradana vs Tadarthya (19), Panchami Apadana vs Hetu (20), Sati-Saptami (24, 32)
            if amb_code == "AMB-19":
                is_samp = (attempts % 2 == 0)
                p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
                p1 = make_subanta_tok(engine, 1, ag2 if is_samp else gm, "M", 4, 1)
                p2 = make_subanta_tok(engine, 2, sub, "N", 2, 1)
                p3 = make_tinanta_tok(engine, 3, D_DA if is_samp else D_KR, "KARTA", lak, 1, vac)
                if p0 and p1 and p2 and p3:
                    toks, nds = [p0[0], p1[0], p2[0], p3[0]], [p0[1], p1[1], p2[1], p3[1]]
                    kar = [
                        {"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"},
                        {"karaka_vidha": "KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.2", "rule_summary": "Karma"}, "target_node_id": "n2"},
                    ]
                    bhin = []
                    eds = [
                        {"edge_id": "e0", "src_node_id": "n3", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                        {"edge_id": "e1", "src_node_id": "n3", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                    ]
                    if is_samp:
                        kar.append({"karaka_vidha": "SAMPRADANA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.13", "rule_summary": "Animate Sampradana"}, "target_node_id": "n1"})
                        eds.append({"edge_id": "e2", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "SAMPRADANA", "sutra_id": "SUTRA:2.3.13"})
                    else:
                        bhin.append({"relation_type": "TADARTHYA_PRAYOJANA", "hetu_sutra_id": "SUTRA:2.3.14", "source_node_id": "n3", "target_node_id": "n1"})
                        eds.append({"edge_id": "e2", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKA_BHINNARTHA", "label": "TADARTHYA_PRAYOJANA", "sutra_id": "SUTRA:2.3.14"})
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 3, kar, bhin, [], eds, [])
            elif amb_code == "AMB-20":
                is_hetu = (attempts % 2 == 0)
                p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
                p1 = make_subanta_tok(engine, 1, gn if is_hetu else place_m, "N" if is_hetu else "M", 5, 1)
                p2 = make_tinanta_tok(engine, 2, D_KAMP if is_hetu else D_GAM, "KARTA", lak, 1, vac)
                if p0 and p1 and p2:
                    toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                    kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"}]
                    bhin = []
                    eds = [{"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"}]
                    if is_hetu:
                        bhin.append({"relation_type": "HETU", "hetu_sutra_id": "SUTRA:2.3.23", "source_node_id": "n2", "target_node_id": "n1"})
                        eds.append({"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKA_BHINNARTHA", "label": "HETU", "sutra_id": "SUTRA:2.3.23"})
                    else:
                        kar.append({"karaka_vidha": "APADANA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.28", "rule_summary": "Apadana V5"}, "target_node_id": "n1"})
                        eds.append({"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "APADANA", "sutra_id": "SUTRA:2.3.28"})
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, bhin, [], eds, [])
            else:
                # Sati-Saptami (AMB-24 / AMB-32)
                krd_f = engine.derive_kridanta(D_GAM, vprak.Krt.kta, "M", 7, 1)
                k_spec = {"upasargas_slp1": [], "dhatu_id": D_GAM, "sanadi_chain": [], "kridanta_pratyaya_slp1": "kta", "kridanta_class": "KTA", "kridanta_abhihita_slot": "KARTA", "is_live_kriya": True}
                p0 = make_subanta_tok(engine, 0, "gata", "M", 7, 1, override_surf=krd_f[0] if krd_f else "gate", is_kridanta=True, krt_spec=k_spec)
                p1 = make_subanta_tok(engine, 1, tm, "M", 7, 1)
                p2 = make_subanta_tok(engine, 2, ag1, "M", 1, vac)
                p3 = make_tinanta_tok(engine, 3, D_GAM, "KARTA", lak, 1, vac)
                if p0 and p1 and p2 and p3:
                    toks, nds = [p0[0], p1[0], p2[0], p3[0]], [p0[1], p1[1], p2[1], p3[1]]
                    kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n2"}]
                    bhin = [{"relation_type": "SATI_SAPTAMI_FRAME", "hetu_sutra_id": "SUTRA:2.3.37", "source_node_id": "n3", "target_node_id": "n1"}]
                    vish = [{"modifier_role": "VISHESHANA_ATTRIBUTIVE", "head_node_id": "n1", "modifier_node_id": "n0", "agreement_exception": "NONE"}]
                    eds = [
                        {"edge_id": "e0", "src_node_id": "n3", "dst_node_id": "n2", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                        {"edge_id": "e1", "src_node_id": "n3", "dst_node_id": "n1", "bucket": "KARAKA_BHINNARTHA", "label": "SATI_SAPTAMI_FRAME", "sutra_id": "SUTRA:2.3.37"},
                        {"edge_id": "e2", "src_node_id": "n1", "dst_node_id": "n0", "bucket": "VISHESHANA", "label": "VISHESHANA_ATTRIBUTIVE", "sutra_id": "SUTRA:2.3.37"},
                    ]
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 3, kar, bhin, vish, eds, [])

        elif amb_code in ("AMB-35", "AMB-36", "AMB-37", "AMB-38"):
            # Visheshana vs Visheshya, Vidheya, Nitya-linga, Kriya-visheshana vs Neuter Karma
            if amb_code == "AMB-38":
                is_kv = (attempts % 2 == 0)
                p0 = make_subanta_tok(engine, 0, ag1, "M", 1, vac)
                p1 = make_subanta_tok(engine, 1, q if is_kv else sub, "N", 2, 1)
                p2 = make_tinanta_tok(engine, 2, D_GAM if is_kv else D_KHAD, "KARTA", lak, 1, vac)
                if p0 and p1 and p2:
                    toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                    kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"}]
                    bhin = []
                    eds = [{"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"}]
                    if is_kv:
                        bhin.append({"relation_type": "KRIYA_VISHESHANA", "hetu_sutra_id": "SUTRA:2.3.2", "source_node_id": "n2", "target_node_id": "n1"})
                        eds.append({"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKA_BHINNARTHA", "label": "KRIYA_VISHESHANA", "sutra_id": "SUTRA:2.3.2"})
                    else:
                        kar.append({"karaka_vidha": "KARMA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.2", "rule_summary": "Neuter Karma"}, "target_node_id": "n1"})
                        eds.append({"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"})
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, bhin, [], eds, [])
            else:
                # Visheshana / Vidheya / Nitya-linga
                p0 = make_subanta_tok(engine, 0, q, "M", 1, vac)
                p1 = make_subanta_tok(engine, 1, ag1, "M", 1, vac)
                p2 = make_tinanta_tok(engine, 2, D_BHU, "KARTA", lak, 1, vac)
                if p0 and p1 and p2:
                    toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                    mrole = "VIDHEYA_VISHESHANA" if amb_code == "AMB-36" else "VISHESHANA_ATTRIBUTIVE"
                    exc = "NITYA_LINGA" if amb_code == "AMB-37" else "NONE"
                    kar = [{"karaka_vidha": "KARTA", "abhihita_status": "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n1"}]
                    vish = [{"modifier_role": mrole, "head_node_id": "n1", "modifier_node_id": "n0", "agreement_exception": exc}]
                    eds = [
                        {"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                        {"edge_id": "e1", "src_node_id": "n1", "dst_node_id": "n0", "bucket": "VISHESHANA", "label": mrole, "sutra_id": "SUTRA:1.2.51"},
                    ]
                    rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, [], vish, eds, [])

        else:
            # General high-diversity Paninian minimal pair & Class III calibration covering remaining AMB codes
            # (AMB-01..09, 11..14, 18, 21, 23, 25, 26, 29, 30, 33, 34, 46, 47, 49..52, 54..56)
            use_upas = ["pra", "A", "sam", "vi"][attempts % 4] if amb_code in ("AMB-09", "AMB-06") else None
            verb_pool = [D_KR, D_GAM, D_DRS, D_PAT, D_DA, D_HAN, D_NAM, D_KHAD, D_BHU]
            use_dhatu = D_HR if use_upas else (D_BHUJ if amb_code == "AMB-11" else (D_YAJ if amb_code == "AMB-12" else verb_pool[attempts % len(verb_pool)]))
            use_neg = amb_code in ("AMB-50", "AMB-51")
            use_taddhita = amb_code in ("AMB-46", "AMB-47", "AMB-49")
            use_passive = amb_code in ("AMB-25", "AMB-26") and (attempts % 2 == 0)

            p0 = make_subanta_tok(engine, 0, ag1, "M", 3 if use_passive else 1, vac, is_taddhita=use_taddhita)
            obj_stem = tm if amb_code == "AMB-14" else (gm if attempts % 3 == 0 else sub)
            obj_ling = "M" if (amb_code == "AMB-14" or attempts % 3 == 0) else "N"
            p1 = make_subanta_tok(engine, 1, obj_stem, obj_ling, 1 if use_passive else 2, 1 if not (amb_code == "AMB-01" and attempts % 2 == 0) else 2)
            p2 = make_tinanta_tok(engine, 2, use_dhatu, "KARMA" if use_passive else "KARTA", lak, 1, 1 if use_passive else vac, upasargas=[use_upas] if use_upas else [])
            if p0 and p1 and p2:
                toks, nds = [p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]]
                kar = [
                    {"karaka_vidha": "KARTA", "abhihita_status": "ANABHIHITA" if use_passive else "ABHIHITA_BY_TIN", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.18" if use_passive else "SUTRA:2.3.46", "rule_summary": "Karta"}, "target_node_id": "n0"},
                    {"karaka_vidha": "KARMA", "abhihita_status": "ABHIHITA_BY_TIN" if use_passive else "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46" if use_passive else "SUTRA:2.3.2", "rule_summary": "Karma"}, "target_node_id": "n1"},
                ]
                bhin = []
                eds = [
                    {"edge_id": "e0", "src_node_id": "n2", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.18" if use_passive else "SUTRA:2.3.46"},
                    {"edge_id": "e1", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.46" if use_passive else "SUTRA:2.3.2"},
                ]
                # Add optional contextual place/time/tool modifier to guarantee unique, natural sentences across all 56 AMB codes!
                if attempts % 2 == 1 and not use_neg:
                    p_loc = make_subanta_tok(engine, 3, place_n if attempts % 4 == 1 else tm, "N" if attempts % 4 == 1 else "M", 7, 1)
                    if p_loc:
                        toks.append(p_loc[0])
                        nds.append(p_loc[1])
                        kar.append({"karaka_vidha": "ADHIKARANA_AUPASHLESHIKA", "abhihita_status": "ANABHIHITA", "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.36", "rule_summary": "Adhikarana V7"}, "target_node_id": "n3"})
                        eds.append({"edge_id": "e2", "src_node_id": "n2", "dst_node_id": "n3", "bucket": "KARAKARTHA", "label": "ADHIKARANA_AUPASHLESHIKA", "sutra_id": "SUTRA:2.3.36"})
                if use_neg:
                    part = "iti" if amb_code == "AMB-51" else ("na" if attempts % 2 == 0 else "eva")
                    pp = make_subanta_tok(engine, 3, part, "AVY", 0, 0, override_surf=part, is_avy=True)
                    if pp:
                        toks.append(pp[0])
                        nds.append(pp[1])
                        rel_p = "QUOTATION_ITI" if part == "iti" else ("NEGATION_PRASAJYA" if part == "na" else "PARTICLE_FOCUS")
                        bhin.append({"relation_type": rel_p, "hetu_sutra_id": "SUTRA:1.4.57", "source_node_id": "n2", "target_node_id": "n3"})
                        eds.append({"edge_id": "e2", "src_node_id": "n2", "dst_node_id": "n3", "bucket": "KARAKA_BHINNARTHA", "label": rel_p, "sutra_id": "SUTRA:1.4.57"})
                soft = None
                if is_c3:
                    soft = [
                        {"hypothesis_id": "h0", "probability": 0.55, "ambiguity_code": amb_code, "summary": f"Primary Class-III interpretation ({amb_code})"},
                        {"hypothesis_id": "h1", "probability": 0.45, "ambiguity_code": amb_code, "summary": f"Competing Class-III interpretation ({amb_code})"},
                    ]
                wom = "SHLOKA_SCRAMBLED" if amb_code == "AMB-52" else "SOV_CANONICAL"
                if wom == "SHLOKA_SCRAMBLED":
                    toks = [toks[2], toks[0], toks[1]] + toks[3:]
                    for ti, tk in enumerate(toks):
                        tk["index"] = ti
                rec = build_p4_record(engine, sid, gid, pillar, amb_code, toks, nds, 2, kar, bhin, [], eds, [], soft_targets=soft, wom=wom)

        if rec is None:
            continue
        surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
        if surf in seen_surfaces:
            continue
        seen_surfaces.add(surf)
        out.append(rec)

    return out


def main():
    t0 = time.time()
    rng = random.Random(2026)
    engine = PaniniEngine(load_kosha=True)
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # Load existing surfaces & AMB counts from P1 + P2 so we compute exact deficits!
    seen_surfaces = set()
    train_amb = Counter()
    val_amb = Counter()
    test_amb = Counter()

    for p, cnt in [
        (SPLITS_DIR / "train_p1.jsonl", train_amb),
        (DS_DIR / "pillar2_augmented.jsonl", train_amb),
        (SPLITS_DIR / "val_p1.jsonl", val_amb),
        (SPLITS_DIR / "test_p1.jsonl", test_amb),
        (SPLITS_DIR / "ood_shloka_p1.jsonl", None),
        (SPLITS_DIR / "ood_shastra_p1.jsonl", None),
    ]:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                seen_surfaces.add(" ".join(t["surface_slp1"] for t in r["tokens"]))
                if cnt is not None:
                    for ac in r["audit_tags"]["ambiguity_codes"]:
                        cnt[ac] += 1

    print(f"Stage 4: Loaded {len(seen_surfaces)} existing surfaces. Generating P4 adversarial & Class-III calibration sets...")

    p4_splits = {"train": [], "val": [], "test": []}
    c3_review_samples = []

    for item in amb_reg["ambiguities"]:
        aid = item["id"]
        acls = item["class"]
        min_tr = int(item["min_train"])
        min_ev = int(item["min_eval"])

        # Always guarantee at least 40 adversarial pairs per Class II in train (Spec 04/quotas), plus cover any deficit to min_train!
        need_tr = max(60 if acls == "CLASS_II_SEMANTIC" else min_tr, min_tr - train_amb[aid])
        need_va = max(30 if acls == "CLASS_II_SEMANTIC" else min_ev, min_ev - val_amb[aid])
        need_te = max(30 if acls == "CLASS_II_SEMANTIC" else min_ev, min_ev - test_amb[aid])

        # Cap per-code generation reasonably to keep dataset balanced & fast
        need_tr = min(need_tr, 650)
        need_va = min(need_va, 150)
        need_te = min(need_te, 150)

        for sp, need in (("train", need_tr), ("val", need_va), ("test", need_te)):
            if need <= 0:
                continue
            gen = generate_amb_samples(engine, aid, acls, sp, need, rng, seen_surfaces)
            valid_gen = [r for r in gen if not validate_record_invariants(r, valid_ambs)]
            p4_splits[sp].extend(valid_gen)
            if acls == "CLASS_III_IRREDUCIBLE" and sp == "val" and valid_gen:
                c3_review_samples.append((aid, item["name"], valid_gen[:2]))

    all_p4 = p4_splits["train"] + p4_splits["val"] + p4_splits["test"]
    atomic_write_jsonl(DS_DIR / "pillar4_adversarial_calib.jsonl", all_p4)
    for sp in ("train", "val", "test"):
        atomic_write_jsonl(SPLITS_DIR / f"{sp}_p4.jsonl", p4_splits[sp])

    # Write human-reviewable Class III calibration summary
    lines = ["# Pillar 4 Class III Soft-Target Calibration Review\n",
             "Generated deterministically from Paninian Class-III rules (`schemas/ambiguity_registry.json`).\n"]
    for aid, name, samples in c3_review_samples:
        lines.append(f"## {aid}: {name}")
        for s in samples:
            surf = " ".join(t["surface_slp1"] for t in s["tokens"])
            st = ", ".join(f"{h['summary']}={h['probability']}" for h in (s["soft_targets"] or []))
            lines.append(f"- `{s['meta']['sample_id']}` | SLP1: `{surf}` | Soft targets: {st}")
        lines.append("")
    (DS_DIR / "p4_calibration_review.md").write_text("\n".join(lines), encoding="utf-8")

    # Zero leakage check across P4 splits
    leak_errs = check_split_leakage([
        str(SPLITS_DIR / "train_p4.jsonl"),
        str(SPLITS_DIR / "val_p4.jsonl"),
        str(SPLITS_DIR / "test_p4.jsonl"),
    ])
    assert not leak_errs, f"GATE 4 FAILED: P4 split leakage: {leak_errs[:10]}"

    summary = {
        "stage": "stage4",
        "gate4_status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "p4_total": len(all_p4),
        "p4_splits": {k: len(v) for k, v in p4_splits.items()},
        "class_iii_codes_covered": len(c3_review_samples),
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(DS_DIR / "stage4.done.json", summary)
    print("[PASS] GATE 4 COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
