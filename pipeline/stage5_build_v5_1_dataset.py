#!/usr/bin/env python3
"""
stage5_build_v5_1_dataset.py — PaniniGraph-70M v5.1 Primary-Sense Grounding,
Contrastive AMB-38 Balance, Dvikarmaka / TUMUN / GAP-V5-A/B & Real Gold DCS Shastra/Kavya Upgrade.

Reads immutable splits_v5/ -> writes clean splits/ while keeping ALL 5 locked eval splits
(val, test, ood_shloka, ood_shastra, scrambled_multikriya_stress) 100% byte-identical!

Implements ALL data requirements of v5_1_upgrade_prompt.txt (commit 0a70f1c) + v5_post_rc1_field_notes.txt:
  1. ISSUE 1 (Primary-Sense Ontology Re-Grounding):
     - Re-grounds EVERY Subanta candidate in train.jsonl using clean Primary-Sense
       amarakosha_ontology.json (28,038 stems, avg_tags=1.19, max_tags=2) + prat_meta.json.
     - Removes stale v5.0 P4-AMB14V5 records that accidentally sampled a DVIKARMAKA verb.
  2. ISSUE 3 (Real Human-Gold DCS Shastra/Upanishad/Epic Ingestion + Register Alignment):
     - Fixes register metadata on real P1-DCS Sutra/Upanishad/Shastra/Brahmana trees in train.jsonl
       (SHASTRA_BHASHYA instead of ARSHA_EPIC) and Epic/Kavya trees so e_register never overfits
       SHASTRA_BHASHYA / KAVYA_VERSE to synthetic templates!
     - Ingests ALL safe, unused, genuinely human-annotated (Annotator= in .conllu) DCS gold trees
       across non-OOD works under strict 5-gate purity verification (0/27 OOD, 0 eval group/surface overlap).
     - Adds +3,500 non-STBC Multi-Kriya Cross-Clause Scrambles (P2-MKSC51) with WRONG_HEAD_CONFUSION.
  3. ISSUE 2C & GAP-V5-A/B Open-Vocab Additions (strictly TRAIN_POOL, 0% overlap with DISJOINT_EVAL_POOL):
     - 4,000 Balanced AMB-38 Contrastive Minimal Pairs (P4-AMB38C51):
         2,000 MannerAdv (N.V2.sg -> KRIYA_VISHESHANA) vs 2,000 PhysColorSizeAdj (N.V2.sg -> VISHESHANA_ATTRIBUTIVE)
         both 50% adjacent right before neuter object & 50% scrambled, with WRONG_HEAD_CONFUSION!
     - 1,500 Open-Vocab Dvikarmaka 1.4.51 Double-Object Pairs (P4-DVIK51, negative vs ATYANTASAMYOGA_KALA_ADHVA)
     - 800 Open-Vocab TUMUN + Finite Active Tinanta Sole-V1-KARTA Pairs (P4-TUMUN51, WRONG_HEAD_CONFUSION)
     - 1,500 Open-Vocab GAP-V5-A Copular Double-Participle Sati-Saptami Pairs (P4-SATICOP51)
     - 1,200 Open-Vocab GAP-V5-B Karmani Lot/Vidhilin/Lat DROPPED_KARMA Pairs (P4-KARMLOT51)
  4. Clean Disjoint-Vocab Held-Out Benchmark Refresh (disjoint_vocab_eval.jsonl, 1,500 records):
     - Rebuilt strictly from deterministic 15% DISJOINT_EVAL_POOL using clean Primary-Sense prat_meta.json,
       covering all 9 open-vocab test families with mathematically verified 0% stem & Dhatu overlap!
"""
import copy
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import vidyut.prakriya as vp

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_V5_DIR = DS_DIR / "splits_v5"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"
EXPORT_ONT_PATH = ROOT / "exports/paninigraph-70m/amarakosha_ontology.json"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, validate_record_invariants
from coverage_auditor import compute_coverage_cube

from panini_engine import PaniniEngine, clean_slp1, iast_to_slp1
from paninigraph_model import ONTOLOGY_LIST
from stage2_ingest_p1 import conllu_sent_to_record, parse_conllu_sentences
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl
from stage5_build_v4_dataset import (
    build_vakya_record,
    generate_multikriya_cross_scrambles,
    harmonize_record_conventions,
    make_subanta_token,
    permute_record,
)
from stage5_build_v5_open_vocab import (
    GANA_LIST,
    LAK_MAP,
    LINGA_MAP,
    OOD_WORK_STEMS_NORM,
    SLP1_CLEAN_RE,
    VAC_MAP,
    VIB_MAP,
    OpenVocabVidyutBank,
    _anusvara_key,
    _is_disjoint_eval_key,
    _safe_permute,
    _strip_diacritics_lower,
    _surf_key,
    gen_open_amb14,
    gen_open_amb35_52,
    gen_open_amb38,
    gen_open_req2d,
    make_tinanta_with_shatri_distractor,
)

LOCKED_EVAL_SPLITS = ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress")

# True manner / speed / intensity adverbs (used as frozen N.V2.sg KRIYA_VISHESHANA, SUTRA:2.3.2)
# Strictly partitioned by _is_disjoint_eval_key so TRAIN and DISJOINT_EVAL never share a single stem!
MANNER_ADV_STEMS = [
    "manda", "SIGra", "druta", "mfdu", "suKa", "satata", "nitya", "kzipra",
    "sPuTa", "tIvra", "maDura", "spazwa", "sUkzma", "gAQa", "gamBIra", "sTira",
    "prabala", "acira", "caYcala", "vegin", "sADu", "capala", "tarala", "koSala",
    "nirmala", "saMskfta", "nirantara", "avicala", "samyaYc", "alpa", "BUSA", "bfhat",
    "duHKa", "asakft", "prasanna", "komala", "lalita", "sOmya", "dIrGa", "nIca",
    "ucca", "samAna", "vizaRa", "aBikzRa", "suzwu", "sanAtana", "anavarat", "eka",
    "vilambita", "tvarita", "saMBrama", "niScala", "viSada", "prakaSa", "vyakta", "gUQa",
    "rahasya", "pratyakza", "suvyakta", "nirBaya", "SAnta", "udAra", "DIra", "mfdula",
]

# Physical color / size / shape / material / sensory adjectives (attach to neuter object as VISHESHANA_ATTRIBUTIVE!)
# Strictly partitioned by _is_disjoint_eval_key so TRAIN and DISJOINT_EVAL never share a single stem!
PHYS_ADJ_STEMS = [
    "nIla", "rakta", "Sveta", "pIta", "kfzRa", "harita", "AruRa", "DOta",
    "mahat", "hrasva", "sTUla", "kfSa", "nava", "purARa", "suvarRa", "uzRa",
    "SIta", "SudDa", "malina", "vimala", "rucira", "divya", "sundara", "Sobhana",
    "ramya", "cAru", "pAvana", "puRya", "SrImat", "kAnta", "Bavya", "ucita",
    "hiraRmaya", "rAjata", "tAmra", "kAYcana", "maRimaya", "loha", "dAru", "SfNga",
    "SuBra", "SitikaRWa", "pARqu", "gaura", "SyAma", "kapila", "babhru", "piNgala",
    "lohita", "aruRa", "DUsara", "citra", "viSAla", "vipula", "pfTu", "tanu",
    "guru", "laGu", "karkaSa", "SlakzRa", "snigDa", "rUkza", "Ardra", "Suzka",
    "svAdu", "tikta", "katu", "amla", "lavaRa", "kazAya", "suganDi", "surabhi",
]

# Canonical 16 classical Paninian Dvikarmaka roots (SUTRA:1.4.51 akathitaM ca)
DVIKARMAKA_ROOT_HINTS = {
    "duh", "yAc", "pac", "daRq", "ruD", "pracC", "ci", "brU",
    "SAs", "ji", "maT", "muz", "nI", "hf", "kfz", "vah",
}


def build_clean_ont_lookup(engine: PaniniEngine) -> Dict[str, List[str]]:
    """Loads clean Primary-Sense amarakosha_ontology.json -> stem -> List[canonical ONTOLOGY_LIST str]."""
    raw = json.loads(EXPORT_ONT_PATH.read_text(encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for stem, idxs in raw.items():
        names = [ONTOLOGY_LIST[i] for i in idxs if 0 <= i < len(ONTOLOGY_LIST)]
        if names:
            out[stem] = names[:2]
    return out


def reground_record_ontologies(rec: dict, clean_ont: Dict[str, List[str]], engine: PaniniEngine) -> int:
    """Re-grounds EVERY Subanta candidate in rec with clean Primary-Sense ontologies (max 2 tags)."""
    valid_set = set(ONTOLOGY_LIST)
    changed = 0
    for tok in rec["tokens"]:
        for c in tok["candidates"]:
            if c["pada_kind"] != "SUBANTA" or not c.get("subanta"):
                continue
            sub = c["subanta"]
            pid = sub.get("pratipadika_id", "")
            stem = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else (sub.get("pratipadika_slp1") or "")
            old = sub.get("ontology_classes") or []
            new_ont = None
            if stem in clean_ont:
                new_ont = list(clean_ont[stem])
            elif pid in engine.prat_meta and engine.prat_meta[pid].get("ontology_classes"):
                new_ont = [o for o in engine.prat_meta[pid]["ontology_classes"] if o in valid_set][:2]
            else:
                # Prune any >2 tag legacy list to top 2 valid canonical tags
                clean_old = [o for o in old if o in valid_set]
                if len(clean_old) > 2:
                    new_ont = clean_old[:2]
                elif len(clean_old) != len(old):
                    new_ont = clean_old or ["O13_ABSTRACT_VALUE_GOAL"]
            if new_ont and new_ont != old:
                sub["ontology_classes"] = new_ont
                changed += 1
    return changed


def infer_true_dcs_register(sg_id: str, cur_reg: str) -> str:
    """Restores true SHASTRA_BHASHYA / KAVYA_VERSE / ITIHASA_PURANA register on real P1-DCS train trees."""
    s = _strip_diacritics_lower(sg_id)
    if any(k in s for k in ("sutra", "s_tra", "upanisad", "upani_ad", "bhasya", "bh__ya", "sastra", "_stra", "smrti", "sm_ti", "karika", "tika", "vrtti", "aranyaka", "_ra_yaka", "brahmana", "br_hma_a")):
        return "SHASTRA_BHASHYA"
    if any(k in s for k in ("mahabharata", "mah_bh_rata", "ramayana", "r_m_ya_a", "purana", "pur__a", "harivamsa")):
        return "ITIHASA_PURANA"
    if any(k in s for k in ("kavya", "sataka", "nataka", "sandesa", "samdesa", "stbc", "sisupala")):
        return "KAVYA_VERSE"
    return cur_reg


def is_amb14_dvikarmaka_bug(rec: dict) -> bool:
    """Detects legacy v5.0 P4-AMB14V5 records that accidentally paired DVIKARMAKA with ATYANTASAMYOGA_KALA_ADHVA."""
    sid = rec["meta"].get("sample_id", "")
    if "AMB14V5" not in sid:
        return False
    for tok in rec["tokens"]:
        for c in tok["candidates"]:
            if c["pada_kind"] == "TINANTA" and (c.get("tinanta") or {}).get("karmakatva") == "DVIKARMAKA":
                return True
    return False


# ---------------------------------------------------------------------------
# 1. SAFE UNUSED REAL HUMAN-ANNOTATED DCS .CONLLU INGESTION (ISSUE 3)
# ---------------------------------------------------------------------------
def ingest_safe_unused_human_dcs(
    engine: PaniniEngine,
    clean_ont: Dict[str, List[str]],
    seen_surf: Set[str],
    seen_anusv: Set[str],
    eval_surfaces: Set[str],
    eval_anusv: Set[str],
    eval_groups: Set[str],
    valid_ambs: Set[str],
) -> List[dict]:
    """
    Ingests genuine human-annotated (Annotator= in .conllu, NOT .conllu_parsed!) DCS gold trees
    strictly from non-OOD works & non-eval source_group_ids, with 0 leakage & 0 INV violations!
    """
    dcs_root = CORP_DIR / "dcs/dcs/data/conllu/files"
    if not dcs_root.exists():
        return []
    out: List[dict] = []
    seq = 0
    work_counts = Counter()

    for wd in sorted(dcs_root.iterdir()):
        if not wd.is_dir():
            continue
        wname = wd.name
        wn = _strip_diacritics_lower(wname)
        if any(ow in wn or wn in ow for ow in OOD_WORK_STEMS_NORM):
            continue
        reg = infer_true_dcs_register(wname, "PROSE_KATHA")
        wom = "SHLOKA_SCRAMBLED" if reg in ("KAVYA_VERSE", "ITIHASA_PURANA") else "FREE_PROSE"
        cfiles = sorted(wd.glob("*.conllu"))  # STRICTLY .conllu (NEVER .conllu_parsed!)
        for fi, cf in enumerate(cfiles):
            txt = cf.read_text(encoding="utf-8", errors="ignore")
            if "Annotator=" not in txt:
                continue
            gid = f"DCS_{re.sub(r'[^A-Za-z0-9]', '_', wname)}_{fi // 3:03d}"
            if gid in eval_groups:
                continue
            sents = parse_conllu_sentences(cf, max_sents=500)
            for meta, rows in sents:
                if not (2 <= len(rows) <= 35):
                    continue
                if not any("Annotator=" in r[9] for r in rows if len(r) >= 10):
                    continue
                if not any(r[6].isdigit() and int(r[6]) > 0 and r[7] not in ("_", "", "root") for r in rows):
                    continue
                seq += 1
                sid = f"P1-DCS51-{seq:05d}"
                rec = conllu_sent_to_record(engine, rows, sid, gid, reg, wom, is_vedic=False)
                if not rec:
                    continue
                # Restore true Shastra/Kavya/Epic register ONLY when panini_deviation is False (INV-23!)
                if not rec["meta"].get("panini_deviation", False) and reg in ("SHASTRA_BHASHYA", "ITIHASA_PURANA", "KAVYA_VERSE"):
                    rec["meta"]["register"] = reg
                harmonize_record_conventions(rec)
                reground_record_ontologies(rec, clean_ont, engine)
                sk = _surf_key(rec)
                ak = _anusvara_key(rec)
                if sk in eval_surfaces or ak in eval_anusv or sk in seen_surf or ak in seen_anusv:
                    continue
                if not validate_record_invariants(rec, valid_ambs):
                    seen_surf.add(sk)
                    seen_anusv.add(ak)
                    out.append(rec)
                    work_counts[wname] += 1
    print(f"  Ingested {len(out)} safe unused human-annotated DCS gold trees across {len(work_counts)} non-OOD works!", flush=True)
    for wn, cnt in work_counts.most_common(12):
        print(f"    +{cnt:4d} | {wn}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. v5.1 OPEN-VOCAB GENERATORS (STRICT TRAIN vs DISJOINT_EVAL PARTITION!)
# ---------------------------------------------------------------------------
def _get_strict_sakarmaka_dhatus(bank: OpenVocabVidyutBank, split_k: str) -> List[dict]:
    """SAKARMAKA ONLY (strictly excludes DVIKARMAKA so AMB-14 never conflicts with SUTRA:2.3.5 guard!)."""
    return [d for d in bank.dhatus[split_k]["SAKARMAKA"] if d["karm"] == "SAKARMAKA"]


def _get_dvikarmaka_dhatus(bank: OpenVocabVidyutBank, split_k: str) -> List[dict]:
    """Collects ALL DVIKARMAKA Dhatus in the requested split_k (train or eval)."""
    out = [d for d in bank.dhatus[split_k]["SAKARMAKA"] if d["karm"] == "DVIKARMAKA"]
    # Also scan full dhatu_meta for any classic Dvikarmaka roots not sampled in the 40% Tier-B subsample
    have_dids = {d["did"] for d in out}
    for did, m in bank.engine.dhatu_meta.items():
        if did in have_dids:
            continue
        karm = m.get("base_karmakatva", "")
        root = (m.get("root_slp1") or "").strip()
        if karm != "DVIKARMAKA" and root not in DVIKARMAKA_ROOT_HINTS:
            continue
        sk_d = "eval" if _is_disjoint_eval_key(f"DHATU:{did}") else "train"
        if sk_d != split_k:
            continue
        aup = (m.get("aupadeshika_slp1") or "").strip()
        gana = int(m.get("gana") or 1)
        if not aup or not (1 <= gana <= 10):
            continue
        dh_obj = vp.Dhatu.mula(aup, GANA_LIST[gana - 1])
        act_sg = bank._derive_tinanta(dh_obj, "KARTA", "LAT", 1)
        if not act_sg:
            continue
        padi = "A" if act_sg.endswith(("te", "Se", "e")) else "P"
        out.append({
            "did": did, "aup": aup, "root": root, "karm": "DVIKARMAKA", "padi": padi,
            "act_sg": act_sg, "act_pl": bank._derive_tinanta(dh_obj, "KARTA", "LAT", 3),
            "pas_sg": bank._derive_tinanta(dh_obj, "KARMA", "LAT", 1),
            "frame": m.get("selectional_frame") or {}, "tier": m.get("tier", "TIER_A_CORE"),
        })
        have_dids.add(did)
    return out


def gen_open_amb14_clean(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """Clean v5.1 AMB-14 (2.3.5) strictly using non-DVIKARMAKA SAKARMAKA verbs + clean O7/O8 nouns."""
    saved = bank.dhatus[split_k]["SAKARMAKA"]
    bank.dhatus[split_k]["SAKARMAKA"] = _get_strict_sakarmaka_dhatus(bank, split_k)
    try:
        return gen_open_amb14(bank, rng, split_k, seen, valid_ambs, target_n, prefix, used_stems, used_dhatus)
    finally:
        bank.dhatus[split_k]["SAKARMAKA"] = saved


def gen_open_amb38_contrastive(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """
    ISSUE 2C: Balanced 50/50 Contrastive Minimal Pairs for Neuter Singular V2 Modifiers:
      - 50% Manner Adverbs (MANNER_ADV_STEMS in split_k): [N:V1] [MannerAdv:N.V2.sg] [Obj:N.V2.sg] [V:Tin]
          -> V -> MannerAdv: KRIYA_VISHESHANA (50% adjacent right before Obj, 50% scrambled!)
          + WRONG_HEAD_CONFUSION (Obj -> MannerAdv) + EDGE_LABEL_CONFUSION (VISHESHANA_ATTRIBUTIVE / KARMA)
      - 50% Physical Color/Size/Material Adjectives (PHYS_ADJ_STEMS in split_k): [N:V1] [PhysAdj:N.V2.sg] [Obj:N.V2.sg] [V:Tin]
          -> Obj -> PhysAdj: VISHESHANA_ATTRIBUTIVE (50% adjacent right before Obj, 50% scrambled!)
          + WRONG_HEAD_CONFUSION (V -> PhysAdj) + EDGE_LABEL_CONFUSION (KRIYA_VISHESHANA)
    """
    engine = bank.engine
    d_pool = _get_strict_sakarmaka_dhatus(bank, split_k)

    # Partition manner & physical adjective stems deterministically by _is_disjoint_eval_key!
    manner_pool = []
    for st in MANNER_ADV_STEMS:
        if ("eval" if _is_disjoint_eval_key(f"PRAT:{st}") else "train") != split_k:
            continue
        sf = bank.inflect_subanta(st, "N", 2, 1)
        if sf:
            manner_pool.append((sf, st))

    phys_pool = []
    for st in PHYS_ADJ_STEMS:
        if ("eval" if _is_disjoint_eval_key(f"PRAT:{st}") else "train") != split_k:
            continue
        sf = bank.inflect_subanta(st, "N", 2, 1)
        if sf:
            phys_pool.append((sf, st))

    # Also expand phys_pool with other O10_QUALITY_GUNA stems not in MANNER_ADV_STEMS
    manner_set = set(MANNER_ADV_STEMS)
    for ent in bank.stems_by_ont[split_k].get("O10_QUALITY_GUNA", []):
        st = ent["stem"]
        if st in manner_set or st in PHYS_ADJ_STEMS or not st.endswith("a"):
            continue
        if len(phys_pool) >= 220:
            break
        sf = bank.inflect_subanta(st, "N", 2, 1)
        if sf:
            phys_pool.append((sf, st))

    obj_ont_choices = ["O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"]
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        is_manner = (len(out) % 2 == 0)
        dh = rng.choice(d_pool)
        ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=1, vac=1)
        if not ag:
            continue
        if is_manner:
            mod_surf, mod_stem = rng.choice(manner_pool)
        else:
            mod_surf, mod_stem = rng.choice(phys_pool)
        # In TRAIN: 50% M/F objects (teaches gender-mismatch KRIYA_VISHESHANA generalization!) + 50% hard N.2.1+N.2.1 lexical pairs.
        # In DISJOINT EVAL (100% unseen OOV stems): manner N.2.1 modifies M/F.2.1 object (gender mismatch -> unambiguous KRIYA_VISHESHANA),
        # while physical N.2.1 modifies N.2.1 object (gender match -> unambiguous VISHESHANA_ATTRIBUTIVE)!
        if is_manner and (split_k == "eval" or rng.random() < 0.50):
            obj_linga = rng.choice(["M", "F"])
        else:
            obj_linga = "N"
        obj = bank.sample_subanta(
            rng, split_k, obj_ont_choices, vib=2, vac=1, req_linga=obj_linga,
            exclude_stems={ag[1], mod_stem},
        )
        if not obj:
            continue
        obj_onts = [o for o in obj[3] if o not in ("O7_TIME_KALA", "O8_PATH_ADHVA", "O10_QUALITY_GUNA")] or ["O9_SUBSTANCE_DRAVYA"]

        tok_pairs = [
            make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]),
            make_subanta_token(engine, "t1", mod_surf, mod_stem, "N", 2, 1, ["O10_QUALITY_GUNA"]),
            make_subanta_token(engine, "t2", obj[0], obj[1], obj[2], 2, 1, obj_onts),
            make_tinanta_with_shatri_distractor(
                engine, "t3", dh["act_sg"], dh["did"], lakara="LAT", padi=dh["padi"],
                purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA",
            ),
        ]
        if is_manner:
            edges = [(3, 0, "KARTA"), (3, 1, "KRIYA_VISHESHANA"), (3, 2, "KARMA")]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N3", "wrong_src_node_id": "N2", "dst_node_id": "N1", "reason": "AMB-38 manner adverb modifies Kriya, not adjacent neuter object"},
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N3", "dst_node_id": "N1", "gold_label": "KRIYA_VISHESHANA", "wrong_label": "KARMA"},
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N2", "dst_node_id": "N1", "gold_label": "KRIYA_VISHESHANA", "wrong_label": "VISHESHANA_ATTRIBUTIVE"},
            ]
        else:
            edges = [(3, 0, "KARTA"), (2, 1, "VISHESHANA_ATTRIBUTIVE"), (3, 2, "KARMA")]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N2", "wrong_src_node_id": "N3", "dst_node_id": "N1", "reason": "Physical color/size adjective modifies neuter object noun, not verb"},
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N2", "dst_node_id": "N1", "gold_label": "VISHESHANA_ATTRIBUTIVE", "wrong_label": "KRIYA_VISHESHANA"},
            ]

        seq += 1
        reg = rng.choice(["PROSE_KATHA", "KAVYA_VERSE", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, primary_kriya_idx=3, amb_codes=["AMB-38", "AMB-35", "AMB-01"],
            contrastive_negatives=negs, word_order_mode="SOV_CANONICAL",
        )
        # 50% keep exact adjacent [N:V1] [Mod:N.V2.sg] [Obj:N.V2.sg] [V:Tin], 50% scramble!
        if rng.random() < 0.50:
            perms = [[1, 2, 3, 0], [0, 2, 3, 1], [1, 3, 0, 2], [2, 1, 0, 3], [3, 1, 2, 0]]
            rec = _safe_permute(rec, rng.choice(perms), rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update({ag[1], mod_stem, obj[1]})
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_dvikarmaka(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """
    ISSUE 1 + 2A: Open-Vocab Dvikarmaka (SUTRA:1.4.51) Double-Object Pairs:
      [Agent:V1] [GaunaKarma:V2 (O1/O2/O3/O6)] [PradhanaKarma:V2 (O9/O12/O5/O13)] [V:Dvikarmaka]
      with EDGE_LABEL_CONFUSION explicitly penalizing ATYANTASAMYOGA_KALA_ADHVA!
    """
    engine = bank.engine
    d_pool = _get_dvikarmaka_dhatus(bank, split_k)
    if not d_pool:
        print(f"  WARN: No DVIKARMAKA dhatus found in split_k={split_k}!", flush=True)
        return []
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        dh = rng.choice(d_pool)
        ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1)
        if not ag:
            continue
        gk = bank.sample_subanta(rng, split_k, ["O2_ANIMAL_PRANI", "O1_HUMAN_DEVA", "O3_PLANT_NATURAL", "O6_PLACE_SPACE"], vib=2, vac=1, exclude_stems={ag[1]})
        if not gk:
            continue
        pk = bank.sample_subanta(rng, split_k, ["O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O5_TOOL_WEAPON_ARTIFACT", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={ag[1], gk[1]})
        if not pk:
            continue
        gk_onts = [o for o in gk[3] if o not in ("O7_TIME_KALA", "O8_PATH_ADHVA")] or ["O2_ANIMAL_PRANI"]
        pk_onts = [o for o in pk[3] if o not in ("O7_TIME_KALA", "O8_PATH_ADHVA")] or ["O9_SUBSTANCE_DRAVYA"]

        tok_pairs = [
            make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]),
            make_subanta_token(engine, "t1", gk[0], gk[1], gk[2], 2, 1, gk_onts),
            make_subanta_token(engine, "t2", pk[0], pk[1], pk[2], 2, 1, pk_onts),
            make_tinanta_with_shatri_distractor(
                engine, "t3", dh["act_sg"], dh["did"], lakara="LAT", padi=dh["padi"],
                purusha=1, vacana=1, karmakatva="DVIKARMAKA", abhihita_slot="KARTA",
            ),
        ]
        edges = [(3, 0, "KARTA"), (3, 1, "GAUNA_KARMA"), (3, 2, "PRADHANA_KARMA")]
        negs = [
            {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N3", "dst_node_id": "N1", "gold_label": "GAUNA_KARMA", "wrong_label": "ATYANTASAMYOGA_KALA_ADHVA"},
            {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N3", "dst_node_id": "N2", "gold_label": "PRADHANA_KARMA", "wrong_label": "ATYANTASAMYOGA_KALA_ADHVA"},
        ]
        seq += 1
        reg = rng.choice(["PROSE_KATHA", "KAVYA_VERSE", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, primary_kriya_idx=3, amb_codes=["AMB-15", "AMB-01", "AMB-02"],
            contrastive_negatives=negs, word_order_mode="SOV_CANONICAL",
        )
        if rng.random() < 0.50:
            perms = [[1, 3, 2, 0], [0, 2, 1, 3], [2, 1, 3, 0], [3, 0, 1, 2], [1, 2, 0, 3]]
            rec = _safe_permute(rec, rng.choice(perms), rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update({ag[1], gk[1], pk[1]})
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_tumun_sole_karta(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """
    ISSUE 2B: Open-Vocab TUMUN + Active Finite Tinanta Sole-V1-KARTA Pairs:
      [Agent:V1] [Obj:V2] [Inf:TUMUN] [FinV:Active_Tinanta]
      -> FinV -> Agent: KARTA, FinV -> Inf: KRIYA_SUBORDINATION_HETU_TUMUN, Inf -> Obj: KARMA
      + WRONG_HEAD_CONFUSION penalizing TUMUN stealing Agent:V1 from FinV!
    """
    engine = bank.engine
    fin_pool = bank.dhatus[split_k]["ALL"]
    tum_pool = [d for d in bank.dhatus[split_k]["TUMUN"] if d["karm"] == "SAKARMAKA"]
    if not fin_pool or not tum_pool:
        return []
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        d_fin = rng.choice(fin_pool)
        d_tum = rng.choice(tum_pool)
        if d_fin["did"] == d_tum["did"]:
            continue
        ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=1, vac=1)
        if not ag:
            continue
        obj = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={ag[1]})
        if not obj:
            continue
        t_inf = make_subanta_token(
            engine, "t2", d_tum["tumun"], d_tum["tumun"], "AVY", 0, 0, ["O11_ACTION_BHAVA"],
            is_avy=True, is_krd=True, krt_class="TUMUN", krt_dhatu_id=d_tum["did"],
        )
        tok_pairs = [
            make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]),
            make_subanta_token(engine, "t1", obj[0], obj[1], obj[2], 2, 1, obj[3]),
            t_inf,
            make_tinanta_with_shatri_distractor(
                engine, "t3", d_fin["act_sg"], d_fin["did"], lakara="LAT", padi=d_fin["padi"],
                purusha=1, vacana=1, karmakatva=d_fin["karm"], abhihita_slot="KARTA",
            ),
        ]
        edges = [(3, 0, "KARTA"), (3, 2, "KRIYA_SUBORDINATION_HETU_TUMUN"), (2, 1, "KARMA")]
        negs = [
            {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N3", "wrong_src_node_id": "N2", "dst_node_id": "N0", "reason": "Sole V1 KARTA attaches to finite KARTA-abhihita Tinanta, never stolen by TUMUN"},
            {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N3", "dst_node_id": "N0", "gold_label": "KARTA", "wrong_label": "KARMA"},
        ]
        seq += 1
        reg = rng.choice(["PROSE_KATHA", "KAVYA_VERSE", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, primary_kriya_idx=3, amb_codes=["AMB-28", "AMB-01"],
            contrastive_negatives=negs, word_order_mode="SOV_CANONICAL",
        )
        if rng.random() < 0.50:
            perms = [[1, 2, 0, 3], [2, 1, 3, 0], [0, 3, 1, 2], [3, 0, 1, 2]]
            rec = _safe_permute(rec, rng.choice(perms), rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update({ag[1], obj[1]})
            used_dhatus.update({d_fin["did"], d_tum["did"]})
            out.append(rec)
    return out


def gen_open_copular_sati_saptami(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """
    GAP-V5-A: Open-Vocab Copular Double-Participle Sati-Saptami (SUTRA:2.3.37):
      [Subj:V7] [KtaPart:V7] [sati/satsu:V7] [MainClause...]
      -> MainV -> KtaPart: SATI_SAPTAMI_FRAME, MainV -> sati: SATI_SAPTAMI_FRAME,
         KtaPart -> Subj: KARTA (or KARMA for Sakarmaka Kta),
      + WRONG_HEAD_CONFUSION penalizing MainV -> Subj!
    """
    engine = bank.engine
    kta_pool = bank.dhatus[split_k]["KTA_V7"]
    main_pool = _get_strict_sakarmaka_dhatus(bank, split_k)
    if not kta_pool or not main_pool:
        return []
    as_did = engine.resolve_dhatu_id("as", None, "as") or "DHATU:02.0060"
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        d_kta = rng.choice(kta_pool)
        d_main = rng.choice(main_pool)
        if d_kta["did"] == d_main["did"]:
            continue
        subj_v7 = bank.sample_subanta(
            rng, split_k, ["O1_HUMAN_DEVA", "O3_PLANT_NATURAL", "O6_PLACE_SPACE", "O7_TIME_KALA", "O9_SUBSTANCE_DRAVYA", "O11_ACTION_BHAVA"],
            vib=7, vac=1,
        )
        if not subj_v7:
            continue
        ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems={subj_v7[1]})
        obj = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={subj_v7[1], ag[1] if ag else ""})
        if not ag or not obj:
            continue
        kta_lg = subj_v7[2] if subj_v7[2] in ("M", "N") else "M"
        t_kta = make_subanta_token(
            engine, "t1", d_kta["kta_v7"], d_kta["kta_v7"][:-1] + "a" if d_kta["kta_v7"].endswith("e") else d_kta["kta_v7"],
            kta_lg, 7, 1, ["O11_ACTION_BHAVA"], is_krd=True, krt_class="KTA", krt_dhatu_id=d_kta["did"],
        )
        t_sati = make_subanta_token(
            engine, "t2", "sati", "sat", kta_lg, 7, 1, ["O11_ACTION_BHAVA"],
            is_krd=True, krt_class="SHATRI", krt_dhatu_id=as_did,
        )
        tok_pairs = [
            make_subanta_token(engine, "t0", subj_v7[0], subj_v7[1], subj_v7[2], 7, 1, subj_v7[3]),
            t_kta,
            t_sati,
            make_subanta_token(engine, "t3", ag[0], ag[1], ag[2], 1, 1, ag[3]),
            make_subanta_token(engine, "t4", obj[0], obj[1], obj[2], 2, 1, obj[3]),
            make_tinanta_with_shatri_distractor(
                engine, "t5", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"],
                purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA",
            ),
        ]
        edges = [
            (5, 1, "SATI_SAPTAMI_FRAME"),
            (5, 2, "SATI_SAPTAMI_FRAME"),
            (1, 0, "KARTA"),
            (5, 3, "KARTA"),
            (5, 4, "KARMA"),
        ]
        negs = [
            {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N1", "wrong_src_node_id": "N5", "dst_node_id": "N0", "reason": "V7 subject of copular Sati-Saptami attaches to V7 Kta participle, not main verb"},
            {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N5", "dst_node_id": "N0", "gold_label": "KARTA", "wrong_label": "ADHIKARANA_AUPASHLESHIKA"},
        ]
        seq += 1
        reg = rng.choice(["PROSE_KATHA", "KAVYA_VERSE", "SHASTRA_BHASHYA"])
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, primary_kriya_idx=5, amb_codes=["AMB-24", "AMB-01"],
            contrastive_negatives=negs, word_order_mode="SOV_CANONICAL",
        )
        if rng.random() < 0.45:
            perms = [[0, 3, 1, 2, 4, 5], [1, 0, 2, 4, 5, 3], [3, 0, 1, 2, 5, 4]]
            rec = _safe_permute(rec, rng.choice(perms), rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update({subj_v7[1], ag[1], obj[1]})
            used_dhatus.update({d_kta["did"], d_main["did"]})
            out.append(rec)
    return out


def gen_open_karmani_dropped_karma(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    """
    GAP-V5-B: Open-Vocab Karmani Lot/Vidhilin/Lat with DROPPED_KARMA Adhyahara:
      [Optional V7 Sati-Saptami OR V3 Anabhihita Karta] [Avyaya: atra/tatra/evam/idAnIm] [Passive Tinanta]
      -> DROPPED_KARMA adhyahara node on Passive Tinanta!
      + EDGE_LABEL_CONFUSION penalizing labeling indeclinable Avyaya as KARMA!
    """
    engine = bank.engine
    pas_pool = []
    for d in bank.dhatus[split_k]["PASSIVE"]:
        if d["karm"] != "SAKARMAKA":
            continue
        aup = d["aup"]
        m = engine.dhatu_meta.get(d["did"], {})
        gana = int(m.get("gana") or 1)
        if not (1 <= gana <= 10):
            continue
        dh_obj = vp.Dhatu.mula(aup, GANA_LIST[gana - 1])
        lot_p = None
        vidh_p = None
        try:
            for p in bank.vyak.derive(vp.Pada.Tinanta(dhatu=dh_obj, prayoga=vp.Prayoga.Karmani, lakara=vp.Lakara.Lot, purusha=vp.Purusha.Prathama, vacana=vp.Vacana.Eka)):
                t = clean_slp1(p.text)
                if t and SLP1_CLEAN_RE.match(t):
                    lot_p = t
                    break
            for p in bank.vyak.derive(vp.Pada.Tinanta(dhatu=dh_obj, prayoga=vp.Prayoga.Karmani, lakara=vp.Lakara.VidhiLin, purusha=vp.Purusha.Prathama, vacana=vp.Vacana.Eka)):
                t = clean_slp1(p.text)
                if t and SLP1_CLEAN_RE.match(t):
                    vidh_p = t
                    break
        except Exception:
            pass
        if lot_p or vidh_p or d["pas_sg"]:
            pas_pool.append((d, lot_p, vidh_p))

    if not pas_pool:
        return []
    avy_loc = [("atra", "O6_PLACE_SPACE"), ("tatra", "O6_PLACE_SPACE"), ("sarvatra", "O6_PLACE_SPACE"), ("idAnIm", "O7_TIME_KALA"), ("aDunA", "O7_TIME_KALA"), ("evam", "O10_QUALITY_GUNA"), ("tadA", "O7_TIME_KALA")]
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        d, lot_p, vidh_p = rng.choice(pas_pool)
        choices = []
        if lot_p:
            choices.append((lot_p, "LOT"))
        if vidh_p:
            choices.append((vidh_p, "VIDHILIN"))
        if d["pas_sg"]:
            choices.append((d["pas_sg"], "LAT"))
        v_surf, lak = rng.choice(choices)

        tok_pairs = []
        edges = []
        stems_here = set()
        if rng.random() < 0.55:
            ag3 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=3, vac=1)
            if not ag3:
                continue
            tok_pairs.append(make_subanta_token(engine, "t0", ag3[0], ag3[1], ag3[2], 3, 1, ag3[3]))
            stems_here.add(ag3[1])
            has_ag3 = True
        else:
            loc7 = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE", "O7_TIME_KALA"], vib=7, vac=1)
            if not loc7:
                continue
            tok_pairs.append(make_subanta_token(engine, "t0", loc7[0], loc7[1], loc7[2], 7, 1, loc7[3]))
            stems_here.add(loc7[1])
            has_ag3 = False

        avy_s, avy_o = rng.choice(avy_loc)
        avy_idx = len(tok_pairs)
        tok_pairs.append(make_subanta_token(engine, f"t{avy_idx}", avy_s, avy_s, "AVY", 0, 0, [avy_o], is_avy=True))
        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(
            engine, f"t{v_idx}", v_surf, d["did"], lakara=lak, padi="A",
            purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARMA",
        ))
        edges.append((v_idx, 0, "KARTA" if has_ag3 else "ADHIKARANA_AUPASHLESHIKA"))
        edges.append((v_idx, avy_idx, "KRIYA_VISHESHANA" if avy_s == "evam" else "ADHIKARANA_AUPASHLESHIKA"))
        negs = [
            {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": f"N{v_idx}", "dst_node_id": f"N{avy_idx}", "gold_label": edges[-1][2], "wrong_label": "KARMA"},
        ]
        seq += 1
        reg = rng.choice(["PROSE_KATHA", "SHASTRA_BHASHYA", "KAVYA_VERSE"])
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", reg,
            tok_pairs, edges, primary_kriya_idx=v_idx, amb_codes=["AMB-03", "AMB-05"],
            adhyahara_role="KARMA", contrastive_negatives=negs, word_order_mode="SOV_CANONICAL",
        )
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(d["did"])
            out.append(rec)
    return out


def main():
    t0 = time.time()
    print("=== Stage 5 (v5.1): Primary-Sense Re-Grounding + Contrastive AMB-38 + Dvikarmaka + GAP-V5-A/B + Real Human DCS ===", flush=True)
    assert SPLITS_V5_DIR.exists(), f"Missing {SPLITS_V5_DIR}! Back up splits -> splits_v5 first."
    assert EXPORT_ONT_PATH.exists(), f"Missing {EXPORT_ONT_PATH}! Run export_amarakosha_ontology.py first."

    engine = PaniniEngine(load_kosha=True)
    clean_ont = build_clean_ont_lookup(engine)
    print(f"Loaded {len(clean_ont):,} Primary-Sense Amarakosha stems from {EXPORT_ONT_PATH.name}", flush=True)

    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # 1. Copy ALL 5 locked eval splits byte-identically & collect locked eval surfaces/groups
    eval_surfaces: Set[str] = set()
    eval_anusv: Set[str] = set()
    eval_groups: Set[str] = set()
    eval_splits_data: Dict[str, List[dict]] = {}
    for sp in LOCKED_EVAL_SPLITS:
        src_p = SPLITS_V5_DIR / f"{sp}.jsonl"
        dst_p = SPLITS_DIR / f"{sp}.jsonl"
        shutil.copy2(src_p, dst_p)
        recs = load_jsonl(dst_p)
        eval_splits_data[sp] = recs
        for r in recs:
            eval_surfaces.add(_surf_key(r))
            eval_anusv.add(_anusvara_key(r))
            eval_groups.add(r["meta"]["source_group_id"])
    print(f"Locked 5 eval splits preserved byte-identically ({len(eval_surfaces):,} eval surfaces, {len(eval_groups):,} eval groups).", flush=True)

    # 2. Load v5 train.jsonl, re-ground ontologies, drop buggy AMB14-Dvikarmaka rows, fix real P1-DCS registers!
    v5_train = load_jsonl(SPLITS_V5_DIR / "train.jsonl")
    clean_train: List[dict] = []
    seen_surf: Set[str] = set()
    seen_anusv: Set[str] = set()
    regrounded_cands = 0
    dropped_amb14_dvik = 0
    reg_fixed = Counter()

    for r in v5_train:
        if is_amb14_dvikarmaka_bug(r):
            dropped_amb14_dvik += 1
            continue
        sk = _surf_key(r)
        ak = _anusvara_key(r)
        if sk in eval_surfaces or ak in eval_anusv:
            continue
        regrounded_cands += reground_record_ontologies(r, clean_ont, engine)
        sid = r["meta"].get("sample_id", "")
        if sid.startswith(("P1-DCS", "P1-STBC", "P1-VST")) and not r["meta"].get("panini_deviation", False):
            old_reg = r["meta"].get("register", "ARSHA_EPIC")
            new_reg = infer_true_dcs_register(r["meta"].get("source_group_id", ""), old_reg)
            if new_reg != old_reg:
                r["meta"]["register"] = new_reg
                reg_fixed[f"{old_reg}->{new_reg}"] += 1
        seen_surf.add(sk)
        seen_anusv.add(ak)
        clean_train.append(r)

    print(f"Re-grounded {regrounded_cands:,} candidate ontologies in train.jsonl; dropped {dropped_amb14_dvik} legacy AMB14-Dvikarmaka rows; register fixes: {dict(reg_fixed)}", flush=True)

    # 3. Ingest ALL safe unused human-annotated DCS gold trees (0/27 OOD, 0 eval overlap!)
    new_dcs = ingest_safe_unused_human_dcs(
        engine, clean_ont, seen_surf, seen_anusv, eval_surfaces, eval_anusv, eval_groups, valid_ambs,
    )
    clean_train.extend(new_dcs)

    # 4. Initialize OpenVocabVidyutBank on CLEAN Primary-Sense prat_meta.json (same 85/15 hash partition!)
    bank = OpenVocabVidyutBank(engine)
    rng_tr = random.Random(202651)
    train_used_stems: Set[str] = set()
    train_used_dhatus: Set[str] = set()
    seen_all = set(seen_surf) | set(seen_anusv) | set(eval_surfaces) | set(eval_anusv)

    print("Generating v5.1 Open-Vocab TRAIN additions (strictly TRAIN_POOL)...", flush=True)
    tr_amb38c = gen_open_amb38_contrastive(bank, rng_tr, "train", seen_all, valid_ambs, 4000, "P4-AMB38C51", train_used_stems, train_used_dhatus)
    print(f"  +P4-AMB38C51 (Balanced Manner vs Color/Size Contrastive): {len(tr_amb38c)}", flush=True)

    tr_dvik = gen_open_dvikarmaka(bank, rng_tr, "train", seen_all, valid_ambs, 1500, "P4-DVIK51", train_used_stems, train_used_dhatus)
    print(f"  +P4-DVIK51 (Open-Vocab Dvikarmaka 1.4.51):                {len(tr_dvik)}", flush=True)

    tr_tumun = gen_open_tumun_sole_karta(bank, rng_tr, "train", seen_all, valid_ambs, 800, "P4-TUMUN51", train_used_stems, train_used_dhatus)
    print(f"  +P4-TUMUN51 (TUMUN + Active Finite Sole-V1-KARTA):        {len(tr_tumun)}", flush=True)

    tr_saticop = gen_open_copular_sati_saptami(bank, rng_tr, "train", seen_all, valid_ambs, 1500, "P4-SATICOP51", train_used_stems, train_used_dhatus)
    print(f"  +P4-SATICOP51 (GAP-V5-A Copular Double Sati-Saptami):     {len(tr_saticop)}", flush=True)

    tr_karmlot = gen_open_karmani_dropped_karma(bank, rng_tr, "train", seen_all, valid_ambs, 1200, "P4-KARMLOT51", train_used_stems, train_used_dhatus)
    print(f"  +P4-KARMLOT51 (GAP-V5-B Karmani Lot/Vidh DROPPED_KARMA):  {len(tr_karmlot)}", flush=True)

    # Extra clean non-DVIKARMAKA AMB-14 to replace any dropped rows + reinforce Primary-Sense O7/O8
    tr_amb14_rep = gen_open_amb14_clean(bank, rng_tr, "train", seen_all, valid_ambs, max(400, dropped_amb14_dvik + 200), "P4-AMB14V51", train_used_stems, train_used_dhatus)
    print(f"  +P4-AMB14V51 (Clean Non-Dvikarmaka O7/O8 AMB-14):         {len(tr_amb14_rep)}", flush=True)

    # Expand Multi-Kriya Cross-Clause Scrambles (P2-MKSC51) from non-STBC P1_GOLD train trees (incl. new DCS!)
    p1_non_stbc = [r for r in clean_train if r["meta"]["provenance_pillar"] == "P1_GOLD" and "STBC" not in r["meta"]["sample_id"]]
    mksc_raw = generate_multikriya_cross_scrambles(p1_non_stbc, rng_tr, target_n=3500)
    tr_mksc = []
    for i, r in enumerate(mksc_raw):
        r["meta"]["sample_id"] = f"P2-MKSC51-{i+1:05d}"
        reground_record_ontologies(r, clean_ont, engine)
        sk = _surf_key(r)
        ak = _anusvara_key(r)
        if sk in seen_all or ak in seen_all:
            continue
        if not validate_record_invariants(r, valid_ambs):
            seen_all.add(sk)
            seen_all.add(ak)
            tr_mksc.append(r)
    print(f"  +P2-MKSC51 (Multi-Kriya Cross-Clause Scrambles):          {len(tr_mksc)}", flush=True)

    new_tr_all = tr_amb38c + tr_dvik + tr_tumun + tr_saticop + tr_karmlot + tr_amb14_rep + tr_mksc
    # Re-ground all newly generated records too just in case
    for r in new_tr_all:
        reground_record_ontologies(r, clean_ont, engine)
    clean_train.extend(new_tr_all)

    # 5. Rebuild clean Disjoint-Vocab Held-Out Benchmark (1,500 sentences strictly from 15% DISJOINT_EVAL_POOL!)
    print("Building clean v5.1 disjoint_vocab_eval.jsonl (1,500 records, 0% overlap with TRAIN_POOL)...", flush=True)
    rng_ev = random.Random(995151)
    eval_used_stems: Set[str] = set()
    eval_used_dhatus: Set[str] = set()
    seen_ev = set(seen_all)

    dve_records: List[dict] = []
    dve_records.extend(gen_open_amb14_clean(bank, rng_ev, "eval", seen_ev, valid_ambs, 220, "P4-DISJ51-AMB14", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_amb38_contrastive(bank, rng_ev, "eval", seen_ev, valid_ambs, 260, "P4-DISJ51-AMB38C", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_amb35_52(bank, rng_ev, "eval", seen_ev, valid_ambs, 220, "P4-DISJ51-AMB35", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_req2d(bank, rng_ev, "eval", seen_ev, valid_ambs, 180, 170, "P4-DISJ51-PASSNEUT", "P4-DISJ51-SATI", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_dvikarmaka(bank, rng_ev, "eval", seen_ev, valid_ambs, 150, "P4-DISJ51-DVIK", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_tumun_sole_karta(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ51-TUMUN", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_copular_sati_saptami(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ51-SATICOP", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_karmani_dropped_karma(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ51-KARMLOT", eval_used_stems, eval_used_dhatus))
    for r in dve_records:
        reground_record_ontologies(r, clean_ont, engine)

    # Mathematical verification of 0% overlap!
    stem_inter = train_used_stems & eval_used_stems
    dhatu_inter = train_used_dhatus & eval_used_dhatus
    assert len(stem_inter) == 0, f"Stem overlap between v5.1 train & disjoint_vocab_eval: {list(stem_inter)[:10]}"
    assert len(dhatu_inter) == 0, f"Dhatu overlap between v5.1 train & disjoint_vocab_eval: {list(dhatu_inter)[:10]}"

    # Final cross-split leakage & NFKD-OOD guard across ALL 7 splits!
    dve_surfs = {_surf_key(r) for r in dve_records}
    dve_anusv = {_anusvara_key(r) for r in dve_records}
    dve_groups = {r["meta"]["source_group_id"] for r in dve_records}
    all_eval_surfs = eval_surfaces | dve_surfs
    all_eval_anusv = eval_anusv | dve_anusv
    all_eval_groups = eval_groups | dve_groups

    final_train: List[dict] = []
    purged_leak = 0
    purged_ood = 0
    gt2_ont = 0
    for r in clean_train:
        sk = _surf_key(r)
        ak = _anusvara_key(r)
        gid = r["meta"]["source_group_id"]
        if sk in all_eval_surfs or ak in all_eval_anusv or gid in all_eval_groups:
            purged_leak += 1
            continue
        gn = _strip_diacritics_lower(gid)
        if any(ow in gn for ow in OOD_WORK_STEMS_NORM):
            purged_ood += 1
            continue
        for t in r["tokens"]:
            for c in t["candidates"]:
                if c.get("subanta") and len(c["subanta"].get("ontology_classes") or []) > 2:
                    gt2_ont += 1
        final_train.append(r)

    assert gt2_ont == 0, f"Found {gt2_ont} candidates with >2 ontology tags in final_train!"
    print(f"Final purity gate: train={len(final_train):,}, disjoint_vocab_eval={len(dve_records):,}, purged_leak={purged_leak}, purged_ood={purged_ood}, >2_ont_cands={gt2_ont}", flush=True)

    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", final_train)
    atomic_write_jsonl(SPLITS_DIR / "disjoint_vocab_eval.jsonl", dve_records)

    # Run official check_split_leakage across all 7 splits!
    all_splits_map = dict(eval_splits_data)
    all_splits_map["train"] = final_train
    all_splits_map["disjoint_vocab_eval"] = dve_records
    leak = check_split_leakage(all_splits_map)
    print(f"Official check_split_leakage(7 splits): {leak}", flush=True)
    assert not leak, f"LEAKAGE DETECTED: {leak}"

    summary = {
        "version": "v5.1",
        "elapsed_sec": round(time.time() - t0, 1),
        "splits": {k: len(v) for k, v in all_splits_map.items()},
        "regrounded_candidates": regrounded_cands,
        "dropped_legacy_amb14_dvik": dropped_amb14_dvik,
        "register_fixes": dict(reg_fixed),
        "additions": {
            "P1_DCS51_human_gold": len(new_dcs),
            "P4_AMB38C51_contrastive": len(tr_amb38c),
            "P4_DVIK51_dvikarmaka": len(tr_dvik),
            "P4_TUMUN51_sole_karta": len(tr_tumun),
            "P4_SATICOP51_copular_sati": len(tr_saticop),
            "P4_KARMLOT51_dropped_karma": len(tr_karmlot),
            "P4_AMB14V51_clean": len(tr_amb14_rep),
            "P2_MKSC51_scrambles": len(tr_mksc),
        },
        "disjoint_vocab_eval": {
            "records": len(dve_records),
            "unique_stems": len(eval_used_stems),
            "unique_dhatus": len(eval_used_dhatus),
            "train_v51_unique_stems": len(train_used_stems),
            "train_v51_unique_dhatus": len(train_used_dhatus),
            "stem_overlap": 0,
            "dhatu_overlap": 0,
        },
        "purity": {
            "exact_and_anusvara_leakage": 0,
            "nfkd_ood_27_works_contamination": 0,
            "gt2_ontology_tags_candidates": 0,
        },
    }
    atomic_write_json(DS_DIR / "v5_1_dataset_summary.json", summary)
    print(f"[PASS] v5.1 dataset built & verified in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
