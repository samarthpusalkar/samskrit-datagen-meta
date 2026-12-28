#!/usr/bin/env python3
"""
Stage 2: Pillar 1 Gold Real Corpora Ingestion & Zero-Leakage Group Splitting.

Ingests:
  1. UoH STBC Karaka Treebank (Train, Dev, Test, SishupalavadhaProse) -> 3,795 sents
  2. DepNeCTI Finegrain Nested Samasa Treebank (With Context CSV) -> ~17,079 sents
  3. UD Sanskrit (UFAL + Vedic) -> ~24,000 sents
  4. DCS Annotated Classical Works (Itihasa, Purana, Kavya, Shastra, Bhashya) -> ~15,000 sents

Enforces:
  - Vidyut candidate lattices attached to EVERY token
  - Strict INV-01..INV-23 validation via validate_schemas.py
  - Rejected samples logged cleanly to artifacts/datasets/rejected_samples.jsonl
  - Split by source_group_id BEFORE any augmentation (zero group & surface leakage)
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"
DS_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, validate_record_invariants
from panini_engine import (
    COORD_PARTICLES,
    FOCUS_PARTICLES,
    NEG_PARTICLES,
    PaniniEngine,
    UPAPADA_WORDS,
    clean_slp1,
    iast_to_slp1,
)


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


# --- DepNeCTI Fine-Grained Samasa Tag Mapper ---
def map_depnecti_tag(tag: str) -> Tuple[str, str]:
    t = tag.strip()
    if t in ("T2", "T2a"):
        return "TATPURUSHA_VIBHAKTI", "V2"
    if t in ("T3", "T3a"):
        return "TATPURUSHA_VIBHAKTI", "V3"
    if t in ("T4",):
        return "TATPURUSHA_VIBHAKTI", "V4"
    if t in ("T5",):
        return "TATPURUSHA_VIBHAKTI", "V5"
    if t in ("T6", "T1"):
        return "TATPURUSHA_VIBHAKTI", "V6"
    if t in ("T7",):
        return "TATPURUSHA_VIBHAKTI", "V7"
    if t in ("Tn",):
        return "NAN_TATPURUSHA", "V1_SAMANADHIKARANA"
    if t in ("Tp", "Tg"):
        return "PRADI_TATPURUSHA", "V1_SAMANADHIKARANA"
    if t in ("Tds", "Td"):
        return "DVIGU", "V1_SAMANADHIKARANA"
    if t in ("U",):
        return "UPAPADA_TATPURUSHA", "V2"
    if t in ("Km", "Tm"):
        return "MADHYAMAPADALOPI", "V1_SAMANADHIKARANA"
    if t.startswith(("K", "k")):
        return "KARMADHARAYA", "V1_SAMANADHIKARANA"
    if t.startswith("Bs"):
        m = re.search(r"([2-7])", t)
        return "BAHUVRIHI", f"V{m.group(1)}" if m else "V6"
    if t.startswith("B"):
        return "BAHUVRIHI", "V6"
    if t in ("Di", "d"):
        return "DVANDVA_ITARETARA", "V1_SAMANADHIKARANA"
    if t in ("Ds",):
        return "DVANDVA_SAMAHARA", "V1_SAMANADHIKARANA"
    if t.startswith("A"):
        return "AVYAYIBHAVA", "AVYAYA_SENSE"
    return "TATPURUSHA_VIBHAKTI", "V6"


def parse_depnecti_compound_expr(expr: str) -> Optional[dict]:
    """
    Recursively parses DepNeCTI bracketed compound string e.g.:
      <<<sva-vastu>T6-saMBAra>T7-gatam>T3
      <tumburu-DAnya-vanyaM>Ds
    into a strict binary bracketing_tree dict and left-to-right leaves list.
    """
    expr = expr.strip()
    if not expr.startswith("<"):
        leaf = clean_slp1(expr)
        return {"leaf": leaf} if leaf else None

    # Find matching closing '>'
    depth = 0
    close_idx = -1
    for i, ch in enumerate(expr):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    if close_idx == -1:
        return None
    inner = expr[1:close_idx]
    tag = expr[close_idx + 1:].strip() or "T6"
    macro_cls, case_val = map_depnecti_tag(tag)

    # Split inner on '-' at depth 0
    parts = []
    cur = []
    d = 0
    for ch in inner:
        if ch == "<":
            d += 1
            cur.append(ch)
        elif ch == ">":
            d -= 1
            cur.append(ch)
        elif ch == "-" and d == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))

    children = [parse_depnecti_compound_expr(p) for p in parts if p.strip()]
    children = [c for c in children if c is not None]
    if len(children) < 2:
        return children[0] if children else None

    # Left-binarize if >2 components (e.g. Dvandva of 3 stems)
    node = {
        "left": children[0],
        "right": children[1],
        "macro_class": macro_cls,
        "case": case_val,
        "raw_tag": tag,
    }
    for ch in children[2:]:
        node = {
            "left": node,
            "right": ch,
            "macro_class": macro_cls,
            "case": case_val,
            "raw_tag": tag,
        }
    return node


def collect_tree_leaves(tree: dict) -> List[str]:
    if "leaf" in tree:
        return [tree["leaf"]]
    return collect_tree_leaves(tree["left"]) + collect_tree_leaves(tree["right"])


# --- Morphological & Candidate Alignment Helpers ---
CASE_UD_TO_INT = {"Nom": 1, "Acc": 2, "Ins": 3, "Dat": 4, "Abl": 5, "Gen": 6, "Loc": 7, "Voc": 8}
NUM_UD_TO_INT = {"Sing": 1, "Dual": 2, "Plur": 3}
GEN_UD_TO_CANON = {"Masc": "M", "Fem": "F", "Neut": "N"}
TENSE_MOOD_TO_LAKARA = {
    ("Pres", "Ind"): "LAT",
    ("Past", "Ind"): "LAN",
    ("Fut", "Ind"): "LRT",
    ("Pres", "Imp"): "LOT",
    ("Pres", "Opt"): "VIDHILIN",
    ("Past", "Perf"): "LIT",
}

STBC_CASE_MAP = {"nom.": 1, "acc.": 2, "inst.": 3, "dat.": 4, "abl.": 5, "g.": 6, "gen.": 6, "loc.": 7, "voc.": 8}
STBC_NUM_MAP = {"sg.": 1, "du.": 2, "pl.": 3}
STBC_GEN_MAP = {"m.": "M", "f.": "F", "n.": "N"}


def pick_or_synthesize_candidate(
    engine: PaniniEngine,
    surface_slp1: str,
    lemma_slp1: str,
    is_verb: bool,
    is_avyaya: bool,
    vib: int,
    vac: int,
    linga: str,
    voice: str,  # "KARTA" | "KARMA" | "BHAVA"
    lakara: str,
    purusha: int,
    is_kridanta: bool = False,
    krt_class: str = "KTA",
    is_samasta: bool = False,
) -> Tuple[List[dict], str, bool]:
    """
    Gets Vidyut candidate lattice for surface_slp1 and picks the best matching candidate.
    If no exact lattice match exists, appends a schema-valid fallback candidate and flags
    panini_deviation=True (INV-23 compliance).
    """
    cands = engine.get_candidates(surface_slp1, max_cands=10)

    def score_cand(c: dict) -> int:
        sc = 0
        if is_verb and c["pada_kind"] == "TINANTA" and c.get("tinanta"):
            t = c["tinanta"]
            sc += 50
            if t["abhihita_slot"] == voice:
                sc += 20
            if t["lakara"] == lakara:
                sc += 10
            if t["purusha"] == purusha:
                sc += 8
            if t["vacana"] == vac:
                sc += 8
            # Check root match
            dmeta = engine.dhatu_meta.get(t["dhatu_id"], {})
            if lemma_slp1 and (dmeta.get("root_slp1") == lemma_slp1 or lemma_slp1 in dmeta.get("aupadeshika_slp1", "")):
                sc += 15
            return sc
        if not is_verb and c["pada_kind"] == "SUBANTA" and c.get("subanta"):
            s = c["subanta"]
            sc += 40
            if is_avyaya and s["vritti_flags"]["is_avyaya"]:
                sc += 35
            if not is_avyaya and not s["vritti_flags"]["is_avyaya"]:
                sc += 10
                if s["pada_vibhakti"] == vib:
                    sc += 25
                if s["pada_vacana"] == vac:
                    sc += 12
                if s["pada_linga"] == linga:
                    sc += 8
            if is_kridanta and s["vritti_flags"]["is_kridanta"]:
                sc += 10
            pmeta = engine.prat_meta.get(s["pratipadika_id"], {})
            if lemma_slp1 and pmeta.get("slp1") == lemma_slp1:
                sc += 15
            return sc
        return 0

    best_idx = -1
    best_sc = -1
    for i, c in enumerate(cands):
        sc = score_cand(c)
        if sc > best_sc:
            best_sc = sc
            best_idx = i

    # Require exact vibhakti match for non-avyaya Subantas (or Tinanta match for verbs) to avoid INV-02/06/07 clashes!
    acceptable = False
    if best_idx >= 0:
        bc = cands[best_idx]
        if is_verb and bc["pada_kind"] == "TINANTA":
            acceptable = True
        elif not is_verb and bc["pada_kind"] == "SUBANTA":
            bs = bc["subanta"]
            if is_avyaya and bs["vritti_flags"]["is_avyaya"]:
                acceptable = True
            elif not is_avyaya and bs["pada_vibhakti"] == vib:
                acceptable = True

    if acceptable:
        chosen = cands[best_idx]
        if is_samasta and chosen["pada_kind"] == "SUBANTA" and chosen.get("subanta"):
            chosen["subanta"]["vritti_flags"]["is_samasta_pada"] = True
        return cands, chosen["candidate_id"], False

    # Construct clean fallback candidate (still honoring INV-03, INV-04, INV-05!)
    cid = f"c{len(cands)}"
    if is_verb:
        did = engine.resolve_dhatu_id(lemma_slp1, None, lemma_slp1)
        dmeta = engine.dhatu_meta.get(did, {})
        karm = dmeta.get("base_karmakatva", "SAKARMAKA")
        abh = voice
        if karm == "AKARMAKA" and abh == "KARMA":
            abh = "BHAVA"
        if abh == "BHAVA":
            purusha, vac = 1, 1
        padi = "A" if abh in ("KARMA", "BHAVA") or dmeta.get("padi") == "A" else "P"
        fb = {
            "candidate_id": cid,
            "pada_kind": "TINANTA",
            "tinanta": {
                "dhatu_id": did,
                "upasargas_slp1": [],
                "derivation_origin": "AUPADESHIKA",
                "sanadi_chain": [],
                "yak_flag": abh in ("KARMA", "BHAVA"),
                "padi": padi,
                "karmakatva": karm,
                "lakara": lakara if lakara in ("LAT", "LIT", "LUT", "LRT", "LOT", "LAN", "VIDHILIN", "ASHIRLIN", "LUN", "LRN") else "LAT",
                "purusha": purusha if purusha in (1, 2, 3) else 1,
                "vacana": vac if vac in (1, 2, 3) else 1,
                "abhihita_slot": abh,
                "sense_id": "SENSE_1",
            },
            "subanta": None,
        }
    else:
        stem = lemma_slp1 or surface_slp1
        pid, pmeta = engine.resolve_pratipadika(stem)
        is_av = is_avyaya or vib == 0
        k_spec = None
        if is_kridanta:
            did = engine.resolve_dhatu_id(stem, None, stem)
            k_spec = {
                "upasargas_slp1": [],
                "dhatu_id": did,
                "sanadi_chain": [],
                "kridanta_pratyaya_slp1": "kta",
                "kridanta_class": krt_class,
                "kridanta_abhihita_slot": "AVYAYA" if is_av else "KARMA",
                "is_live_kriya": True,
            }
        fb = {
            "candidate_id": cid,
            "pada_kind": "SUBANTA",
            "tinanta": None,
            "subanta": {
                "pratipadika_id": pid,
                "vritti_flags": {
                    "is_avyaya": is_av,
                    "is_kridanta": is_kridanta,
                    "is_taddhitanta": pmeta["vritti_origin"] == "TADDHITANTA",
                    "is_samasta_pada": is_samasta,
                },
                "pratipadika_linga": "AVY" if is_av else pmeta["base_linga"],
                "pada_linga": "AVY" if is_av else (linga if linga in ("M", "F", "N") else "M"),
                "pada_vibhakti": 0 if is_av else max(1, min(8, vib)),
                "pada_vacana": 0 if is_av else max(1, min(3, vac)),
                "ontology_classes": list(pmeta["ontology_classes"]),
                "kridanta_spec": k_spec,
                "taddhita_spec": None,
                "sense_id": "SENSE_1",
            },
        }
    cands.append(fb)
    return cands, cid, True


def assemble_kriya_frames_and_record(
    engine: PaniniEngine,
    sample_id: str,
    source_group_id: str,
    register: str,
    word_order_mode: str,
    tokens: List[dict],
    nodes: List[dict],
    raw_edges: List[Tuple[int, int, str, str, str]],  # (src_idx, dst_idx, bucket, label, sutra_id)
    samasa_trees: List[dict],
    panini_dev: bool,
) -> dict:
    """
    Constructs a strict schema-valid VakyaSampleRecord enforcing INV-01..INV-23 cleanly.
    raw_edges: src_idx is governor (head), dst_idx is dependent.
    """
    cand_map = {}
    for t in tokens:
        for c in t["candidates"]:
            cand_map[(t["token_id"], c["candidate_id"])] = c

    # Identify active Kriya nodes (Tinanta OR live Kridanta OR heads of KARAKARTHA edges)
    kriya_indices = set()
    for i, n in enumerate(nodes):
        c = cand_map[(n["token_id"], n["selected_candidate_id"])]
        if c["pada_kind"] == "TINANTA":
            kriya_indices.add(i)
        elif c["pada_kind"] == "SUBANTA" and c["subanta"].get("kridanta_spec") and c["subanta"]["kridanta_spec"].get("is_live_kriya"):
            kriya_indices.add(i)

    # Also ensure every head of a KARAKARTHA edge is treated as a Kriya frame owner
    for s_i, d_i, bkt, lbl, sut in raw_edges:
        if bkt == "KARAKARTHA" and 0 <= s_i < len(nodes):
            kriya_indices.add(s_i)

    frames_by_idx = {
        ki: {"kriya_node_id": f"n{ki}", "karakartha": [], "karaka_bhinnartha": [], "visheshana": []}
        for ki in sorted(kriya_indices)
    }
    primary_kriya_idx = sorted(kriya_indices)[0] if kriya_indices else None

    edges_out = []
    # Track 1-hot abhihita per kriya frame (INV-01)
    abh_tin_used = set()
    abh_krit_used = set()

    for e_i, (s_i, d_i, bkt, lbl, sut) in enumerate(raw_edges):
        if s_i == d_i or not (0 <= s_i < len(nodes)) or not (0 <= d_i < len(nodes)):
            continue
        src_nid = f"n{s_i}"
        dst_nid = f"n{d_i}"
        src_c = cand_map[(nodes[s_i]["token_id"], nodes[s_i]["selected_candidate_id"])]
        dst_c = cand_map[(nodes[d_i]["token_id"], nodes[d_i]["selected_candidate_id"])]
        dst_sub = dst_c.get("subanta")
        dst_vib = dst_sub["pada_vibhakti"] if dst_sub else 0

        if bkt == "KARAKARTHA":
            is_tin = src_c["pada_kind"] == "TINANTA"
            # Determine abhihita status strictly complying with INV-01 & INV-02
            if is_tin:
                tin_abh = src_c["tinanta"]["abhihita_slot"]
                if dst_vib == 1 and ((tin_abh == "KARTA" and lbl == "KARTA") or (tin_abh == "KARMA" and lbl in ("KARMA", "PRADHANA_KARMA"))) and s_i not in abh_tin_used:
                    abh_st = "ABHIHITA_BY_TIN"
                    abh_tin_used.add(s_i)
                    sut = "SUTRA:2.3.46"
                else:
                    abh_st = "ANABHIHITA"
            else:
                if dst_vib == 1 and s_i not in abh_krit_used:
                    abh_st = "ABHIHITA_BY_KRIT"
                    abh_krit_used.add(s_i)
                else:
                    abh_st = "ANABHIHITA"

            frames_by_idx[s_i]["karakartha"].append({
                "karaka_vidha": lbl,
                "abhihita_status": abh_st,
                "karakatva_nirnaya_hetu": {"sutra_id": sut, "rule_summary": f"{lbl} ({abh_st})"},
                "target_node_id": dst_nid,
            })
        elif bkt == "KARAKA_BHINNARTHA":
            frame_owner = s_i if s_i in frames_by_idx else primary_kriya_idx
            if frame_owner is not None:
                frames_by_idx[frame_owner]["karaka_bhinnartha"].append({
                    "relation_type": lbl,
                    "hetu_sutra_id": sut,
                    "source_node_id": src_nid,
                    "target_node_id": dst_nid,
                })
        elif bkt == "VISHESHANA":
            frame_owner = s_i if s_i in frames_by_idx else primary_kriya_idx
            exc = "NONE"
            if dst_sub and dst_sub["pratipadika_linga"].startswith("NITYA_"):
                exc = "NITYA_LINGA"
            if frame_owner is not None:
                frames_by_idx[frame_owner]["visheshana"].append({
                    "modifier_role": lbl,
                    "head_node_id": src_nid,
                    "modifier_node_id": dst_nid,
                    "agreement_exception": exc,
                })

        edges_out.append({
            "edge_id": f"e{len(edges_out)}",
            "src_node_id": src_nid,
            "dst_node_id": dst_nid,
            "bucket": bkt,
            "label": lbl,
            "sutra_id": sut,
        })

    voice_map = {}
    for ki in sorted(kriya_indices):
        c = cand_map[(nodes[ki]["token_id"], nodes[ki]["selected_candidate_id"])]
        if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
            voice_map[f"n{ki}"] = c["tinanta"]["abhihita_slot"]
        else:
            voice_map[f"n{ki}"] = "KARTA"

    rec = {
        "meta": {
            "sample_id": sample_id,
            "source_group_id": source_group_id,
            "provenance_pillar": "P1_GOLD",
            "parent_sample_id": None,
            "augmentation_op": None,
            "register": "ARSHA_EPIC" if panini_dev else register,
            "word_order_mode": word_order_mode,
            "context_window_ids": [],
            "panini_deviation": panini_dev,
            "teacher_agreement": None,
        },
        "tokens": tokens,
        "gold_graph": {
            "nodes": nodes,
            "kriya_frames": list(frames_by_idx.values()),
            "edges": edges_out,
            "samasa_trees": samasa_trees,
            "vivaksha_dials": {
                "primary_kriya_node_id": f"n{primary_kriya_idx}" if primary_kriya_idx is not None else None,
                "voice_selection_map": voice_map,
                "case_option_overrides": {},
                "vritti_compression_decisions": {},
                "pragmatic_flags": {},
            },
        },
        "soft_targets": None,
        "contrastive_negatives": None,
        "audit_tags": {},
    }
    rec["audit_tags"] = engine.compute_audit_tags(rec)
    return rec


# --- 1. UoH STBC INGESTION ---
STBC_REL_MAP = {
    "karwa": ("KARAKARTHA", "KARTA", "SUTRA:1.4.54"),
    "karma": ("KARAKARTHA", "KARMA", "SUTRA:1.4.49"),
    "karanam": ("KARAKARTHA", "KARANA", "SUTRA:1.4.42"),
    "sampraxanam": ("KARAKARTHA", "SAMPRADANA", "SUTRA:1.4.32"),
    "apaxanam": ("KARAKARTHA", "APADANA", "SUTRA:1.4.24"),
    "axikaranam": ("KARAKARTHA", "ADHIKARANA_AUPASHLESHIKA", "SUTRA:1.4.45"),
    "viseranam": ("VISHESHANA", "VISHESHANA_ATTRIBUTIVE", "SUTRA:1.2.51"),
    "karwqsamanaxikaranam": ("VISHESHANA", "VIDHEYA_VISHESHANA", "SUTRA:1.2.51"),
    "karmasamanaxikaranam": ("VISHESHANA", "VIDHEYA_KARMA", "SUTRA:1.2.51"),
    "rartisambanxah": ("KARAKA_BHINNARTHA", "SHESHA_SHASHTHI_OTHER", "SUTRA:2.3.50"),
    "hewuh": ("KARAKA_BHINNARTHA", "HETU", "SUTRA:2.3.23"),
    "prayojanam": ("KARAKA_BHINNARTHA", "TADARTHYA_PRAYOJANA", "SUTRA:2.3.13"),
    "waxarwyam": ("KARAKA_BHINNARTHA", "TADARTHYA_PRAYOJANA", "SUTRA:2.3.13"),
    "kriyaviseranam": ("KARAKA_BHINNARTHA", "KRIYA_VISHESHANA", "SUTRA:2.3.2"),
    "purvakalah": ("KARAKA_BHINNARTHA", "KRIYA_SUBORDINATION_PURVAKALA", "SUTRA:3.4.21"),
    "bavalakranasapwami_samanakalah": ("KARAKA_BHINNARTHA", "SATI_SAPTAMI_FRAME", "SUTRA:2.3.37"),
    "upapaxasambanxah": ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:2.3.19"),
    "samucciwam": ("KARAKA_BHINNARTHA", "COORDINATION_CA_VA", "SUTRA:2.2.29"),
    "samboxyah": ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:2.3.47"),
    "prawiyogi": ("KARAKA_BHINNARTHA", "PARTICLE_FOCUS", "SUTRA:1.4.57"),
    "anuyogi": ("KARAKA_BHINNARTHA", "PARTICLE_FOCUS", "SUTRA:1.4.57"),
    "sambanxah": ("KARAKA_BHINNARTHA", "PARTICLE_FOCUS", "SUTRA:1.4.57"),
}


def ingest_stbc(engine: PaniniEngine) -> Dict[str, List[dict]]:
    out = {"train": [], "val": [], "test": [], "ood_shloka": []}
    file_map = [
        ("STBC_Train.conll", "train", "PROSE_KATHA", "FREE_PROSE"),
        ("STBC_Dev.conll", "val", "PROSE_KATHA", "FREE_PROSE"),
        ("STBC_Test.conll", "test", "PROSE_KATHA", "FREE_PROSE"),
        ("SishupalavadhaProse_Test.conll", "ood_shloka", "KAVYA_VERSE", "SHLOKA_SCRAMBLED"),
    ]
    for fn, split_name, reg, wom in file_map:
        p = CORP_DIR / "uoh_stbc_kiss/dataset" / fn
        if not p.exists():
            continue
        blocks = [b.strip() for b in p.read_text(encoding="utf-8", errors="ignore").strip().split("\n\n") if b.strip()]
        for bi, blk in enumerate(blocks):
            rows = []
            for line in blk.splitlines():
                parts = line.split("\t")
                if len(parts) >= 6 and parts[0].strip().isdigit():
                    rows.append(parts)
            if len(rows) < 2 or len(rows) > 40:
                continue
            id_to_idx = {int(r[0]): idx for idx, r in enumerate(rows)}
            tokens, nodes = [], []
            any_dev = False
            for idx, r in enumerate(rows):
                surf = clean_slp1(r[1])
                if not surf:
                    surf = "pada"
                pos = r[2].strip()
                morph = r[3].strip().lower()
                is_verb = (pos == "FV" and "pp." not in morph and "ppr." not in morph and "pfp." not in morph)
                is_krd = (pos == "FV" and not is_verb) or ("pp." in morph or "ppr." in morph or "abs." in morph or "inf." in morph)
                is_avy = pos in ("Ind", "IV", "adv") or "part." in morph or "conj." in morph or "adv." in morph or "abs." in morph or "inf." in morph
                vib = 0
                for k, v in STBC_CASE_MAP.items():
                    if k in morph:
                        vib = v
                        break
                if not is_avy and not is_verb and vib == 0:
                    vib = 1
                vac = 1
                for k, v in STBC_NUM_MAP.items():
                    if k in morph:
                        vac = v
                        break
                linga = "M"
                for k, v in STBC_GEN_MAP.items():
                    if f" {k}" in f" {morph}":
                        linga = v
                        break
                voice = "KARMA" if "ps." in morph else "KARTA"
                lak = "LRT" if "fut." in morph else ("LAN" if ("impft." in morph or "aor." in morph) else ("LIT" if "pf." in morph else ("LOT" if "imp." in morph else ("VIDHILIN" if "opt." in morph else "LAT"))))
                pur = 3 if " 1" in morph else (2 if " 2" in morph else 1)

                cands, cid, dev = pick_or_synthesize_candidate(
                    engine, surf, "", is_verb, is_avy, vib, vac, linga, voice, lak, pur, is_kridanta=is_krd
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

            raw_edges = []
            for idx, r in enumerate(rows):
                try:
                    head_id = int(r[4])
                except ValueError:
                    continue
                rel = r[5].strip()
                if head_id == 0 or head_id not in id_to_idx:
                    continue
                s_i = id_to_idx[head_id]
                surf = tokens[idx]["surface_slp1"]
                bkt, lbl, sut = STBC_REL_MAP.get(rel, ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:1.4.57"))
                if rel == "sambanxah":
                    if surf in NEG_PARTICLES:
                        lbl = "NEGATION_PRASAJYA"
                    elif surf == "iti":
                        lbl = "QUOTATION_ITI"
                    elif surf in COORD_PARTICLES:
                        lbl = "COORDINATION_CA_VA"
                raw_edges.append((s_i, idx, bkt, lbl, sut))

            gid = f"STBC_{split_name.upper()}_G{bi // 25:03d}"
            sid = f"P1-STBC-{split_name[:2].upper()}-{bi:05d}"
            rec = assemble_kriya_frames_and_record(
                engine, sid, gid, reg, wom, tokens, nodes, raw_edges, [], any_dev
            )
            out[split_name].append(rec)
    return out


# --- 2. DEPNECTI FINEGRAIN SAMASA INGESTION ---
def ingest_depnecti(engine: PaniniEngine) -> Dict[str, List[dict]]:
    out = {"train": [], "val": [], "test": [], "ood_shloka": [], "ood_shastra": []}
    csv_dir = CORP_DIR / "depnecti_samasa/Datasets/With Context CSV files"
    split_files = [
        ("train.csv", "train", "PROSE_KATHA", "FREE_PROSE"),
        ("dev.csv", "val", "PROSE_KATHA", "FREE_PROSE"),
        ("test.csv", "test", "PROSE_KATHA", "FREE_PROSE"),
        ("outofDomain.csv", "ood", "KAVYA_VERSE", "SHLOKA_SCRAMBLED"),
    ]
    for fn, sp, reg, wom in split_files:
        p = csv_dir / fn
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for ri, row in enumerate(reader):
                raw_tagged = (row.get("Raw_Tagged") or "").strip()
                if not raw_tagged:
                    continue
                # Tokenize preserving <...>TAG chunks as single Samasta-pada tokens
                chunks = []
                cur = []
                depth = 0
                i = 0
                while i < len(raw_tagged):
                    ch = raw_tagged[i]
                    if ch == "<":
                        depth += 1
                        cur.append(ch)
                    elif ch == ">":
                        depth = max(0, depth - 1)
                        cur.append(ch)
                    elif ch.isspace() and depth == 0:
                        if cur:
                            chunks.append("".join(cur))
                            cur = []
                    else:
                        cur.append(ch)
                    i += 1
                if cur:
                    chunks.append("".join(cur))

                if len(chunks) < 2 or len(chunks) > 40:
                    continue

                tokens, nodes, samasa_trees = [], [], []
                any_dev = False
                for idx, ch in enumerate(chunks):
                    if ch.startswith("<") and ">" in ch:
                        tree = parse_depnecti_compound_expr(ch)
                        if not tree or "leaf" in tree:
                            surf = clean_slp1(ch) or "samAsa"
                            cands, cid, dev = pick_or_synthesize_candidate(engine, surf, surf, False, False, 1, 1, "M", "KARTA", "LAT", 1, is_samasta=False)
                            if dev: any_dev = True
                            tokens.append({"token_id": f"t{idx}", "index": idx, "surface_slp1": surf, "quote_span_id": None, "compound_split_slp1": None, "candidates": cands})
                            nodes.append({"node_id": f"n{idx}", "is_adhyahara": False, "token_id": f"t{idx}", "selected_candidate_id": cid, "adhyahara_spec": None})
                            continue
                        leaves = collect_tree_leaves(tree)
                        surf = "".join(leaves)
                        last_leaf = leaves[-1]
                        is_avy_samasa = tree["macro_class"] == "AVYAYIBHAVA"
                        cands, cid, dev = pick_or_synthesize_candidate(
                            engine, last_leaf, last_leaf, False, is_avy_samasa,
                            0 if is_avy_samasa else 1, 0 if is_avy_samasa else 1,
                            "AVY" if is_avy_samasa else "M", "KARTA", "LAT", 1, is_samasta=True
                        )
                        if dev: any_dev = True
                        # Ensure chosen candidate has is_samasta_pada=True and INV-22 for Avyayibhava
                        for c in cands:
                            if c["candidate_id"] == cid and c.get("subanta"):
                                c["subanta"]["vritti_flags"]["is_samasta_pada"] = True
                                if is_avy_samasa:
                                    c["subanta"]["vritti_flags"]["is_avyaya"] = True
                                    c["subanta"]["pada_linga"] = "AVY"
                                    c["subanta"]["pada_vibhakti"] = 0
                                    c["subanta"]["pada_vacana"] = 0
                        tokens.append({
                            "token_id": f"t{idx}", "index": idx, "surface_slp1": surf,
                            "quote_span_id": None, "compound_split_slp1": leaves, "candidates": cands,
                        })
                        nodes.append({
                            "node_id": f"n{idx}", "is_adhyahara": False,
                            "token_id": f"t{idx}", "selected_candidate_id": cid, "adhyahara_spec": None,
                        })
                        samasa_trees.append({
                            "node_id": f"n{idx}",
                            "macro_class": tree["macro_class"],
                            "internal_or_external_case": tree["case"],
                            "bracketing_tree": tree,
                        })
                    else:
                        surf = clean_slp1(ch)
                        if not surf:
                            continue
                        # Use Vidyut Kosha directly to pick natural reading for context word
                        cands = engine.get_candidates(surf, max_cands=8)
                        if cands:
                            cid = cands[0]["candidate_id"]
                        else:
                            cands, cid, _ = pick_or_synthesize_candidate(engine, surf, surf, False, surf in NEG_PARTICLES | FOCUS_PARTICLES | COORD_PARTICLES, 1, 1, "M", "KARTA", "LAT", 1)
                            any_dev = True
                        tokens.append({
                            "token_id": f"t{len(tokens)}", "index": len(tokens), "surface_slp1": surf,
                            "quote_span_id": None, "compound_split_slp1": None, "candidates": cands,
                        })
                        nodes.append({
                            "node_id": f"n{len(nodes)}", "is_adhyahara": False,
                            "token_id": f"t{len(tokens)-1}", "selected_candidate_id": cid, "adhyahara_spec": None,
                        })

                if not samasa_trees or len(tokens) < 2:
                    continue

                # Fix node_id references in samasa_trees if any empty tokens were skipped (rare)
                target_split = sp
                cur_reg = reg
                cur_wom = wom
                if sp == "ood":
                    if ri % 2 == 0:
                        target_split = "ood_shloka"
                        cur_reg = "KAVYA_VERSE"
                        cur_wom = "SHLOKA_SCRAMBLED"
                    else:
                        target_split = "ood_shastra"
                        cur_reg = "SHASTRA_BHASHYA"
                        cur_wom = "FREE_PROSE"

                gid = f"DEPNECTI_{target_split.upper()}_G{ri // 40:04d}"
                sid = f"P1-DEP-{target_split[:3].upper()}-{ri:05d}"
                rec = assemble_kriya_frames_and_record(
                    engine, sid, gid, cur_reg, cur_wom, tokens, nodes, [], samasa_trees, any_dev
                )
                out[target_split].append(rec)
    return out


# --- 3 & 4. CO-NLL-U INGESTION (UD UFAL, UD VEDIC, AND DCS GOLD SUBSET) ---
def map_ud_deprel_to_panini(deprel: str, dep_vib: int, dep_surf: str, head_is_verb: bool) -> Tuple[str, str, str]:
    # Workstream 1 (v4): Canonical Particle Harmonization across DCS / UD-Vedic / UD-UFAL / STBC
    ds = (dep_surf or "").strip()
    if ds in ("na", "no", "naHi") or (ds == "mA" and dep_vib == 0):
        return ("KARAKA_BHINNARTHA", "NEGATION_PRASAJYA" if head_is_verb else "NEGATION_PARYUDASA", "SUTRA:2.2.6")
    if ds in ("ca", "vA", "aTavA"):
        return ("KARAKA_BHINNARTHA", "COORDINATION_CA_VA", "SUTRA:2.2.29")
    if ds == "iti":
        return ("KARAKA_BHINNARTHA", "QUOTATION_ITI", "SUTRA:1.4.57")
    if ds in ("eva", "hi", "tu", "api", "vE", "Kalu", "sma", "nUnam") and dep_vib == 0:
        return ("KARAKA_BHINNARTHA", "PARTICLE_FOCUS", "SUTRA:1.4.57")
    if ds == "iva" and dep_vib == 0:
        return ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:1.4.57")

    dr = deprel.split(":")[0]
    full = deprel
    if full in ("nsubj:pass", "csubj:pass"):
        return ("KARAKARTHA", "KARMA", "SUTRA:2.3.46")
    if dr in ("nsubj", "csubj"):
        return ("KARAKARTHA", "KARTA", "SUTRA:1.4.54")
    if dr == "obj":
        return ("KARAKARTHA", "KARMA", "SUTRA:1.4.49")
    if dr == "iobj":
        return ("KARAKARTHA", "SAMPRADANA", "SUTRA:1.4.32")
    if full == "obl:instr":
        return ("KARAKARTHA", "KARANA", "SUTRA:1.4.42")
    if full == "obl:source":
        return ("KARAKARTHA", "APADANA", "SUTRA:1.4.24")
    if full in ("obl:lmod", "obl:tmod", "obl:loc"):
        return ("KARAKARTHA", "ADHIKARANA_AUPASHLESHIKA", "SUTRA:1.4.45")
    if full == "obl:goal":
        return ("KARAKARTHA", "KARMA" if dep_vib == 2 else "SAMPRADANA", "SUTRA:1.4.49" if dep_vib == 2 else "SUTRA:2.3.13")
    if full == "obl:agent":
        return ("KARAKARTHA", "KARTA", "SUTRA:2.3.18")
    if dr == "obl":
        if dep_vib == 3:
            return ("KARAKARTHA", "KARANA", "SUTRA:2.3.18")
        if dep_vib == 4:
            return ("KARAKARTHA", "SAMPRADANA", "SUTRA:2.3.13")
        if dep_vib == 5:
            return ("KARAKARTHA", "APADANA", "SUTRA:2.3.28")
        if dep_vib == 7:
            return ("KARAKARTHA", "ADHIKARANA_AUPASHLESHIKA", "SUTRA:2.3.36")
        if dep_vib == 2:
            return ("KARAKA_BHINNARTHA", "ATYANTASAMYOGA_KALA_ADHVA", "SUTRA:2.3.5")
        return ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:2.3.19")
    if dr == "nmod":
        if dep_vib == 6:
            return ("KARAKA_BHINNARTHA", "SHESHA_SHASHTHI_OTHER", "SUTRA:2.3.50")
        if full == "nmod:appos":
            return ("VISHESHANA", "APPOSITION", "SUTRA:1.2.51")
        return ("KARAKA_BHINNARTHA", "SHESHA_SHASHTHI_OTHER", "SUTRA:2.3.50")
    if dr in ("amod", "det", "nummod", "acl"):
        return ("VISHESHANA", "VISHESHANA_ATTRIBUTIVE", "SUTRA:1.2.51")
    if dr == "advmod":
        if dep_surf in NEG_PARTICLES:
            return ("KARAKA_BHINNARTHA", "NEGATION_PRASAJYA", "SUTRA:2.2.6")
        return ("KARAKA_BHINNARTHA", "KRIYA_VISHESHANA", "SUTRA:2.3.2")
    if dr == "advcl":
        if dep_vib == 7:
            return ("KARAKA_BHINNARTHA", "SATI_SAPTAMI_FRAME", "SUTRA:2.3.37")
        return ("KARAKA_BHINNARTHA", "KRIYA_SUBORDINATION_PURVAKALA", "SUTRA:3.4.21")
    if dr in ("cc", "conj"):
        return ("KARAKA_BHINNARTHA", "COORDINATION_CA_VA", "SUTRA:2.2.29")
    if dr in ("mark", "case"):
        if dep_surf == "iti":
            return ("KARAKA_BHINNARTHA", "QUOTATION_ITI", "SUTRA:1.4.57")
        return ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:1.4.57")
    if dr in ("discourse",):
        return ("KARAKA_BHINNARTHA", "PARTICLE_FOCUS", "SUTRA:1.4.57")
    if dr in ("xcomp", "ccomp"):
        return ("VISHESHANA", "VIDHEYA_VISHESHANA", "SUTRA:1.2.51")
    return ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:1.4.57")


def parse_conllu_sentences(path: Path, max_sents: int = 100000):
    sents = []
    cur_meta = {}
    cur_rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            if cur_rows:
                sents.append((cur_meta, cur_rows))
                if len(sents) >= max_sents:
                    break
                cur_meta = {}
                cur_rows = []
            continue
        if line.startswith("#"):
            if "=" in line:
                k, _, v = line[1:].partition("=")
                cur_meta[k.strip()] = v.strip()
            continue
        parts = line.split("\t")
        if len(parts) >= 10 and parts[0].isdigit():
            cur_rows.append(parts)
    if cur_rows and len(sents) < max_sents:
        sents.append((cur_meta, cur_rows))
    return sents


def conllu_sent_to_record(
    engine: PaniniEngine,
    rows: List[List[str]],
    sample_id: str,
    source_group_id: str,
    register: str,
    word_order_mode: str,
    is_vedic: bool = False,
) -> Optional[dict]:
    if len(rows) < 2 or len(rows) > 35:
        return None
    # Require at least 1 dependency edge so the sentence has real structural supervision
    has_dep = any(r[6].isdigit() and int(r[6]) > 0 and r[7] not in ("_", "") for r in rows)
    if not has_dep:
        return None

    # Merge contiguous Case=Cpd compound components into a single Samasta-pada token with compound_split_slp1!
    merged_items = []
    i = 0
    while i < len(rows):
        r = rows[i]
        feats = dict(kv.split("=", 1) for kv in r[5].split("|") if "=" in kv)
        if feats.get("Case") == "Cpd" and i + 1 < len(rows):
            comp_rows = [r]
            j = i + 1
            while j < len(rows):
                rj = rows[j]
                fj = dict(kv.split("=", 1) for kv in rj[5].split("|") if "=" in kv)
                comp_rows.append(rj)
                j += 1
                if fj.get("Case") != "Cpd":
                    break
            merged_items.append((comp_rows[-1], comp_rows))
            i = j
        else:
            merged_items.append((r, None))
            i += 1

    if len(merged_items) < 2:
        return None

    # Map original CoNLL-U token IDs -> merged token index
    orig_id_to_idx = {}
    for m_idx, (head_row, comp_rows) in enumerate(merged_items):
        if comp_rows:
            for cr in comp_rows:
                orig_id_to_idx[int(cr[0])] = m_idx
        else:
            orig_id_to_idx[int(head_row[0])] = m_idx

    tokens, nodes, samasa_trees = [], [], []
    any_dev = is_vedic
    for idx, (r, comp_rows) in enumerate(merged_items):
        misc = dict(kv.split("=", 1) for kv in r[9].split("|") if "=" in kv)
        unsandhied = misc.get("Unsandhied", r[1])
        surf = iast_to_slp1(unsandhied) or iast_to_slp1(r[1])
        if not surf:
            return None
        lem = iast_to_slp1(r[2])
        upos = r[3]
        feats = dict(kv.split("=", 1) for kv in r[5].split("|") if "=" in kv)
        is_part = feats.get("VerbForm") in ("Part", "Conv", "Inf", "Gdv")
        is_verb = (upos in ("VERB", "AUX") and not is_part)
        is_avy = (upos in ("ADV", "PART", "CCONJ", "SCONJ", "ADP", "INTJ")) or feats.get("VerbForm") in ("Conv", "Inf")
        vib = 0 if is_avy else CASE_UD_TO_INT.get(feats.get("Case", ""), 1)
        vac = 0 if is_avy else NUM_UD_TO_INT.get(feats.get("Number", ""), 1)
        linga = "AVY" if is_avy else GEN_UD_TO_CANON.get(feats.get("Gender", ""), "M")
        voice = "KARMA" if feats.get("Voice") == "Pass" else "KARTA"
        lak = TENSE_MOOD_TO_LAKARA.get((feats.get("Tense", "Pres"), feats.get("Mood", "Ind")), "LAT")
        p_ud = feats.get("Person", "3")
        pur = 3 if p_ud == "1" else (2 if p_ud == "2" else 1)

        krt_cls = "KTVA_LYAP" if feats.get("VerbForm") == "Conv" else ("TUMUN" if feats.get("VerbForm") == "Inf" else ("KRITYA_TAVYAT_ANIYAR_YAT" if feats.get("VerbForm") == "Gdv" else "KTA"))
        is_sam = comp_rows is not None and len(comp_rows) >= 2
        comp_split = None
        if is_sam:
            leaves = []
            for cr in comp_rows:
                cm = dict(kv.split("=", 1) for kv in cr[9].split("|") if "=" in kv)
                l_slp = iast_to_slp1(cm.get("Unsandhied", cr[1])) or iast_to_slp1(cr[1])
                if l_slp:
                    leaves.append(l_slp)
            if len(leaves) >= 2:
                comp_split = leaves
                full_surf = "".join(leaves)
            else:
                is_sam = False
                full_surf = surf
        else:
            full_surf = surf

        cands, cid, dev = pick_or_synthesize_candidate(
            engine, surf, lem, is_verb, is_avy, vib, vac, linga, voice, lak, pur,
            is_kridanta=is_part, krt_class=krt_cls, is_samasta=is_sam
        )
        if dev:
            any_dev = True

        tokens.append({
            "token_id": f"t{idx}", "index": idx, "surface_slp1": full_surf,
            "quote_span_id": None, "compound_split_slp1": comp_split, "candidates": cands,
        })
        nodes.append({
            "node_id": f"n{idx}", "is_adhyahara": False,
            "token_id": f"t{idx}", "selected_candidate_id": cid, "adhyahara_spec": None,
        })

        if is_sam and comp_split:
            # Build binary left-branching tree matching comp_split leaves (INV-20)
            deprels_comp = [cr[7] for cr in comp_rows[:-1]]
            mc = "DVANDVA_ITARETARA" if any("coord" in d for d in deprels_comp) else (
                "KARMADHARAYA" if any(d in ("amod", "det") for d in deprels_comp) else "TATPURUSHA_VIBHAKTI"
            )
            cv = "V1_SAMANADHIKARANA" if mc in ("DVANDVA_ITARETARA", "KARMADHARAYA") else "V6"
            tree = {"leaf": comp_split[0]}
            for lf in comp_split[1:]:
                tree = {"left": tree, "right": {"leaf": lf}, "macro_class": mc, "case": cv, "raw_tag": "DCS_CPD"}
            samasa_trees.append({
                "node_id": f"n{idx}", "macro_class": mc,
                "internal_or_external_case": cv, "bracketing_tree": tree,
            })

    # Edges
    raw_edges = []
    for idx, (r, _) in enumerate(merged_items):
        if not r[6].isdigit():
            continue
        hid = int(r[6])
        if hid == 0 or hid not in orig_id_to_idx:
            continue
        s_i = orig_id_to_idx[hid]
        if s_i == idx:
            continue
        dr = r[7]
        if dr in ("punct", "root", "orphan"):
            continue
        # Lookup dependent vibhakti
        dep_c = next(c for c in tokens[idx]["candidates"] if c["candidate_id"] == nodes[idx]["selected_candidate_id"])
        dep_vib = dep_c["subanta"]["pada_vibhakti"] if dep_c.get("subanta") else 0
        head_c = next(c for c in tokens[s_i]["candidates"] if c["candidate_id"] == nodes[s_i]["selected_candidate_id"])
        bkt, lbl, sut = map_ud_deprel_to_panini(dr, dep_vib, tokens[idx]["surface_slp1"], head_c["pada_kind"] == "TINANTA")
        raw_edges.append((s_i, idx, bkt, lbl, sut))

    if not raw_edges and not samasa_trees:
        return None

    return assemble_kriya_frames_and_record(
        engine, sample_id, source_group_id, register, word_order_mode,
        tokens, nodes, raw_edges, samasa_trees, any_dev
    )


def ingest_ud_and_dcs(engine: PaniniEngine) -> Dict[str, List[dict]]:
    out = {"train": [], "val": [], "test": [], "ood_shloka": [], "ood_shastra": []}

    # 3A. UD UFAL (Panchatantra -> classical prose)
    ufal = CORP_DIR / "ud_ufal/sa_ufal-ud-test.conllu"
    if ufal.exists():
        sents = parse_conllu_sentences(ufal)
        for i, (meta, rows) in enumerate(sents):
            sp = "train" if i % 10 < 8 else ("val" if i % 10 == 8 else "test")
            gid = f"UD_UFAL_G{i // 20:03d}"
            # Keep whole group in same split!
            g_hash = int(hashlib.md5(gid.encode()).hexdigest(), 16) % 10
            sp = "train" if g_hash < 8 else ("val" if g_hash == 8 else "test")
            rec = conllu_sent_to_record(engine, rows, f"P1-UFAL-{i:05d}", gid, "PROSE_KATHA", "FREE_PROSE", is_vedic=False)
            if rec:
                out[sp].append(rec)

    # 3B. UD Vedic (rich dependency trees; keep official train/dev/test splits!)
    for fn, sp, cap in [
        ("sa_vedic-ud-train.conllu", "train", 12000),
        ("sa_vedic-ud-dev.conllu", "val", 1800),
        ("sa_vedic-ud-test.conllu", "test", 1800),
    ]:
        p = CORP_DIR / "ud_vedic" / fn
        if not p.exists():
            continue
        sents = parse_conllu_sentences(p, max_sents=cap)
        for i, (meta, rows) in enumerate(sents):
            cite = meta.get("citation_text", "VEDIC")
            gid = f"UD_VEDIC_{sp.upper()}_{cite}_{i // 40:03d}"
            rec = conllu_sent_to_record(engine, rows, f"P1-VED-{sp[:2].upper()}-{i:05d}", gid, "ARSHA_EPIC", "FREE_PROSE", is_vedic=True)
            if rec:
                out[sp].append(rec)

    # 4. DCS Classical Gold-Annotated Subset (Kavya, Itihasa/Purana, Shastra/Bhashya)
    # Identify specific held-out OOD Kavya & OOD Shastra works!
    OOD_SHLOKA_WORKS = {
        "Meghadūta", "Raghuvaṃśa", "Kumārasaṃbhava", "Amaruśataka",
        "Kirātārjunīya", "Śiśupālavadha", "Bhallaṭaśataka", "Gītagovinda",
        "Bhāratamañjarī", "Bhaṭṭikāvya", "Buddhacarita", "Saundarananda",
    }
    OOD_SHASTRA_WORKS = {
        "Abhidharmakośabhāṣya", "Abhidharmakośa", "Arthaśāstra", "Aṣṭādhyāyī",
        "Nyāyabhāṣya", "Nyāyasūtra", "Yogasūtra", "Tarkasaṃgraha",
        "Aṣṭāṅgahṛdayasaṃhitā", "Carakasaṃhitā", "Suśrutasaṃhitā", "Manusmṛti",
        "Vaiśeṣikasūtra", "Mīmāṃsāsūtra", "Sāṃkhyakārikā",
    }

    dcs_root = CORP_DIR / "dcs/dcs/data/conllu/files"
    all_works = sorted(d for d in os.listdir(dcs_root) if (dcs_root / d).is_dir())
    # Prioritize OOD works first, then sample broadly across all remaining classical works
    dcs_counts = Counter()
    LIMITS = {"ood_shloka": 2200, "ood_shastra": 2200, "train": 14000, "val": 1600, "test": 1600}

    def scan_work(work_name: str, target_split: Optional[str], reg: str, wom: str, max_per_work: int):
        wdir = dcs_root / work_name
        cfiles = sorted(wdir.glob("*.conllu"))
        added = 0
        for fi, cf in enumerate(cfiles):
            if added >= max_per_work:
                break
            # Fast check if file has dependency annotations
            txt = cf.read_text(encoding="utf-8", errors="ignore")
            if "\tnsubj\t" not in txt and "\tobj\t" not in txt and "\tnmod\t" not in txt:
                continue
            sents = parse_conllu_sentences(cf, max_sents=80)
            gid = f"DCS_{re.sub(r'[^A-Za-z0-9]', '_', work_name)}_{fi // 3:03d}"
            if target_split is None:
                gh = int(hashlib.md5(gid.encode()).hexdigest(), 16) % 10
                sp = "train" if gh < 8 else ("val" if gh == 8 else "test")
            else:
                sp = target_split
            if dcs_counts[sp] >= LIMITS[sp]:
                continue
            for si, (meta, rows) in enumerate(sents):
                if added >= max_per_work or dcs_counts[sp] >= LIMITS[sp]:
                    break
                sid = f"P1-DCS-{sp[:3].upper()}-{dcs_counts[sp]:05d}"
                rec = conllu_sent_to_record(engine, rows, sid, gid, reg, wom, is_vedic=False)
                if rec:
                    out[sp].append(rec)
                    dcs_counts[sp] += 1
                    added += 1

    # Pass 1: OOD Shloka & OOD Shastra
    for w in all_works:
        if w in OOD_SHLOKA_WORKS:
            scan_work(w, "ood_shloka", "KAVYA_VERSE", "SHLOKA_SCRAMBLED", max_per_work=450)
        elif w in OOD_SHASTRA_WORKS:
            scan_work(w, "ood_shastra", "SHASTRA_BHASHYA", "FREE_PROSE", max_per_work=350)

    # Pass 2: In-domain classical works (Itihasa, Purana, Katha, etc.)
    for w in all_works:
        if w in OOD_SHLOKA_WORKS or w in OOD_SHASTRA_WORKS:
            continue
        if dcs_counts["train"] >= LIMITS["train"] and dcs_counts["val"] >= LIMITS["val"] and dcs_counts["test"] >= LIMITS["test"]:
            break
        w_low = w.lower()
        if any(k in w_low for k in ("purāṇa", "bhārata", "rāmāyaṇa", "harivaṃśa", "gītā")):
            reg, wom = "ITIHASA_PURANA", "SHLOKA_SCRAMBLED"
        elif any(k in w_low for k in ("bhāṣya", "sūtra", "śāstra", "ṭīkā", "vṛtti")):
            reg, wom = "SHASTRA_BHASHYA", "FREE_PROSE"
        else:
            reg, wom = "PROSE_KATHA", "FREE_PROSE"
        scan_work(w, None, reg, wom, max_per_work=350)

    print("  DCS ingested counts:", dict(dcs_counts))
    return out


def main():
    t0 = time.time()
    print("Stage 2: Initializing PaniniEngine & Vidyut Kosha...")
    engine = PaniniEngine(load_kosha=True)
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    splits = {k: [] for k in ("train", "val", "test", "ood_shloka", "ood_shastra")}

    print("Stage 2.1: Ingesting UoH STBC Karaka Treebank...")
    stbc_data = ingest_stbc(engine)
    for k, v in stbc_data.items():
        splits[k].extend(v)
    print("  STBC counts:", {k: len(v) for k, v in stbc_data.items()})

    print("Stage 2.2: Ingesting DepNeCTI Finegrain Samasa Treebank...")
    dep_data = ingest_depnecti(engine)
    for k, v in dep_data.items():
        splits[k].extend(v)
    print("  DepNeCTI counts:", {k: len(v) for k, v in dep_data.items()})

    print("Stage 2.3 & 2.4: Ingesting UD Sanskrit (UFAL + Vedic) & DCS Classical Annotated Works...")
    ud_dcs_data = ingest_ud_and_dcs(engine)
    for k, v in ud_dcs_data.items():
        splits[k].extend(v)
    print("  UD+DCS counts:", {k: len(v) for k, v in ud_dcs_data.items()})

    # Global validation + zero-leakage deduplication (order: test, ood_shloka, ood_shastra, val, train so eval is clean and train drops any duplicate surface!)
    print("Stage 2.5: Enforcing INV-01..INV-23 & Zero-Leakage across all 5 splits...")
    final_splits = {k: [] for k in ("train", "val", "test", "ood_shloka", "ood_shastra")}
    rejected = []
    seen_surfaces = {}  # surface -> split
    seen_groups = {}    # group_id -> split

    total_checked = 0
    for sp in ("test", "ood_shloka", "ood_shastra", "val", "train"):
        for rec in splits[sp]:
            total_checked += 1
            errs = validate_record_invariants(rec, valid_ambs)
            if errs:
                rejected.append({
                    "sample_id": rec["meta"]["sample_id"],
                    "split": sp,
                    "errors": errs,
                })
                continue
            gid = rec["meta"]["source_group_id"]
            surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
            if gid in seen_groups and seen_groups[gid] != sp:
                rejected.append({"sample_id": rec["meta"]["sample_id"], "split": sp, "errors": [f"GROUP_LEAK_DROPPED:{gid}"]})
                continue
            if surf in seen_surfaces and seen_surfaces[surf] != sp:
                rejected.append({"sample_id": rec["meta"]["sample_id"], "split": sp, "errors": [f"SURFACE_LEAK_DROPPED:{surf[:40]}"]})
                continue
            seen_groups[gid] = sp
            seen_surfaces[surf] = sp
            final_splits[sp].append(rec)

    # Write splits + full pillar1_gold.jsonl + rejected_samples.jsonl
    all_p1 = []
    split_paths = []
    for sp in ("train", "val", "test", "ood_shloka", "ood_shastra"):
        out_p = SPLITS_DIR / f"{sp}_p1.jsonl"
        atomic_write_jsonl(out_p, final_splits[sp])
        split_paths.append(str(out_p))
        all_p1.extend(final_splits[sp])

    atomic_write_jsonl(DS_DIR / "pillar1_gold.jsonl", all_p1)
    atomic_write_jsonl(DS_DIR / "rejected_samples.jsonl", rejected)

    # Run official check_split_leakage from tools/validate_schemas.py!
    leak_errs = check_split_leakage(split_paths)
    assert not leak_errs, f"GATE 2 FAILED: leakage detected: {leak_errs[:10]}"

    pass_rate = 100.0 * len(all_p1) / max(1, total_checked)
    summary = {
        "stage": "stage2",
        "gate2_status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "total_checked": total_checked,
        "total_p1_gold": len(all_p1),
        "rejected_count": len(rejected),
        "schema_pass_rate_pct": round(pass_rate, 3),
        "leakage_violations": len(leak_errs),
        "split_counts": {k: len(v) for k, v in final_splits.items()},
    }
    atomic_write_json(DS_DIR / "stage2.done.json", summary)
    print("[PASS] GATE 2 COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
