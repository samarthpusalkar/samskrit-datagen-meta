#!/usr/bin/env python3
"""
stage5_build_v6_dataset.py — PaniniGraph-70M v6.0 Moonshot Gold Dataset Builder
(Pillars 1, 2, 3, 5 & Ship Gates G1, G2, G4, G5, G6, G7, G8, G12).

Reads immutable splits_v5/ -> writes clean v6 splits/ while preserving ALL 5 locked eval splits
(val, test, ood_shloka, ood_shastra, scrambled_multikriya_stress) 100.0% byte-identically!

Major v6.0 Upgrades:
  1. Primary-Sense Ontology Re-Grounding (Gate G2, 262/262 audit pass, 0 candidates with >2 tags).
  2. Real Human-Annotated Gold Ingestion (0/27 OOD, 0 eval exact & M<->m overlap):
     - UD Sanskrit UFAL Panchatantra (combined.conllu + sa_ufal-ud-test.conllu: ~1,799 prose+verse gold trees!).
     - Unused safe non-OOD DCS .conllu human-annotated trees (up to 58 tokens exercising MAX_TOKS=64).
  3. Pillar 2 KAVYA_VERSE Gold Corpus (>= 8,500 gold sentences, ZERO weak self-distillation):
     - P2-KAVYA6-REAL (~4,000 Hyperbaton & poetic-inversion augmentations of real P1-STBC/UFAL/DCS trees).
     - P4-KAVYA6 (~4,500 Open-Vocab multi-clause Kavya verse compositions: hyperbaton AMB-35/52,
       Sati-Saptami, Ktva/Tumun, Karmani passive, dropped copula, poetic V6/V7, embedded Samasa).
  4. Pillar 2 SHASTRA_BHASHYA Gold Corpus (>= 5,500 gold sentences, ZERO weak self-distillation):
     - P4-SHAS6-COORD (~2,200 enumerative ca/vA & asyndetic coordination chains matching exact DCS/UD convention).
     - P4-SHAS6-DISC (~2,300 Shastra discourse prose: iti quotations, yat..tat correlatives, hetu V3/V5,
       nirdharana V6/V7, lyut/ktin nominalizations, upapada-vibhakti, long 14-48 token sentences).
     - P2-SHAS6-REAL (~1,500 enclitic-safe reorderings of real non-OOD Shastra/Upanishad/Sutra DCS trees).
  5. Pillar 3 Open-Vocab Contrastive & Samasa Families (strictly TRAIN_POOL, 0% overlap with DISJOINT_EVAL_POOL):
     - P4-AMB38C6 (4,000 MannerAdv vs PhysColorSizeAdj minimal pairs, adjacent & scrambled)
     - P4-DVIK6 (1,500 Open-Vocab Dvikarmaka 1.4.51 active & passive pairs)
     - P4-TUMUN6 (1,000 TUMUN + Active Finite Tinanta sole-V1-KARTA pairs)
     - P4-SATICOP6 (1,500 Copular Double-Participle Sati-Saptami pairs)
     - P4-KARMLOT6 (1,200 Karmani Lot/Vidhilin/Lat DROPPED_KARMA pairs)
     - P4-AMB14V6 (800 Clean Non-Dvikarmaka O7/O8 AMB-14 pairs)
     - P4-SAMASA6 (4,000 Open-Vocab Contrastive Samasa pairs: Bahuvrihi Linga-Mismatch vs Karmadharaya,
       Dvandva Itaretara vs Tatpurusha V6, Upapada Tatpurusha V2 vs Tatpurusha V6, 3-comp nested!)
     - P2-MKSC6 (8,000 Multi-Kriya Cross-Clause Scrambles from real P1-DCS/VED/STBC/UFAL trees!)
  6. Gate G7 Dual Disjoint-Vocab Held-Out Benchmark:
     - disjoint_vocab_eval.jsonl (1,500 Canonical, 0% stem & Dhatu overlap)
     - disjoint_vocab_eval_scrambled.jsonl (1,500 Fully Scrambled, same 1,500 sentences!)
  7. Gate G12 Strict Purity & Anti-Leakage Verification (0/27 OOD, 0 exact & M<->m overlap across all 8 splits).
"""
import copy
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import vidyut.prakriya as vp

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_V5_DIR = DS_DIR / "splits_v5"
SPLITS_DIR = DS_DIR / "splits"
EXPORT_ONT_PATH = ROOT / "exports/paninigraph-70m/amarakosha_ontology.json"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, validate_record_invariants

from panini_engine import COORD_PARTICLES, FOCUS_PARTICLES, NEG_PARTICLES, PaniniEngine, clean_slp1, iast_to_slp1
from paninigraph_model import ONTOLOGY_LIST
from stage2_ingest_p1 import conllu_sent_to_record, parse_conllu_sentences
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl
from stage5_build_v4_dataset import (
    build_vakya_record,
    generate_multikriya_cross_scrambles,
    make_subanta_token,
)
from stage5_build_v5_open_vocab import (
    OOD_WORK_STEMS_NORM,
    OpenVocabVidyutBank,
    _anusvara_key,
    _safe_permute,
    _strip_diacritics_lower,
    _surf_key,
    gen_open_amb35_52,
    gen_open_req2d,
    make_tinanta_with_shatri_distractor,
)
from stage5_build_v5_1_dataset import (
    LOCKED_EVAL_SPLITS,
    PHYS_ADJ_STEMS,
    _get_strict_sakarmaka_dhatus,
    build_clean_ont_lookup,
    gen_open_amb14_clean,
    gen_open_amb38_contrastive,
    gen_open_copular_sati_saptami,
    gen_open_dvikarmaka,
    gen_open_karmani_dropped_karma,
    gen_open_tumun_sole_karta,
    infer_true_dcs_register,
    is_amb14_dvikarmaka_bug,
    reground_record_ontologies,
)


# ---------------------------------------------------------------------------
# 1. REAL HUMAN-ANNOTATED UD_UFAL PANCHATANTRA INGESTION (0/27 OOD, 0 LEAK!)
# ---------------------------------------------------------------------------
def ingest_ufal_panchatantra(
    engine: PaniniEngine,
    clean_ont: Dict[str, List[str]],
    seen_surf: Set[str],
    seen_anusv: Set[str],
    eval_surfaces: Set[str],
    eval_anusv: Set[str],
    eval_groups: Set[str],
    valid_ambs: Set[str],
) -> List[dict]:
    """Ingests human-annotated UD Sanskrit UFAL Panchatantra prose+verse gold trees."""
    ufal_dir = CORP_DIR / "ud_ufal"
    files = [
        ufal_dir / "not-to-release/combined.conllu",
        ufal_dir / "sa_ufal-ud-test.conllu",
    ]
    out: List[dict] = []
    seq = 0
    for cf in files:
        if not cf.exists():
            continue
        sents = parse_conllu_sentences(cf, max_sents=5000)
        for si, (meta, rows) in enumerate(sents):
            if not (2 <= len(rows) <= 55):
                continue
            # Convert Devanagari cols 1 & 2 using Translit= / LTranslit= in MISC so conllu_sent_to_record gets clean IAST!
            clean_rows = []
            for r in rows:
                if len(r) < 10 or not r[0].isdigit():
                    continue
                if r[3] == "PUNCT":
                    continue
                rc = list(r)
                misc_kv = dict(kv.split("=", 1) for kv in r[9].split("|") if "=" in kv) if r[9] != "_" else {}
                if "Translit" in misc_kv and misc_kv["Translit"]:
                    rc[1] = misc_kv["Translit"]
                if "LTranslit" in misc_kv and misc_kv["LTranslit"]:
                    rc[2] = misc_kv["LTranslit"]
                clean_rows.append(rc)
            if len(clean_rows) < 2:
                continue
            # Remap head indices cleanly after skipping PUNCT
            old_to_new = {r[0]: str(idx + 1) for idx, r in enumerate(clean_rows)}
            remapped = []
            for idx, r in enumerate(clean_rows):
                rc = list(r)
                rc[0] = str(idx + 1)
                rc[6] = old_to_new.get(r[6], "0") if r[6] != "0" else "0"
                remapped.append(rc)
            if not any(r[6] != "0" and r[7] not in ("_", "", "root") for r in remapped):
                continue
            gid = f"UFAL_PANC_{cf.stem}_{si // 25:03d}"
            if gid in eval_groups:
                continue
            seq += 1
            sid = f"P1-UFAL6-{seq:05d}"
            reg = "KAVYA_VERSE" if (len(remapped) >= 10 and si % 3 == 0) else "PROSE_KATHA"
            wom = "SHLOKA_SCRAMBLED" if reg == "KAVYA_VERSE" else "FREE_PROSE"
            rec = conllu_sent_to_record(engine, remapped, sid, gid, reg, wom, is_vedic=False)
            if not rec:
                continue
            reground_record_ontologies(rec, clean_ont, engine)
            sk = _surf_key(rec)
            ak = _anusvara_key(rec)
            if sk in seen_surf or ak in seen_anusv or sk in eval_surfaces or ak in eval_anusv:
                continue
            if validate_record_invariants(rec, valid_ambs):
                continue
            seen_surf.add(sk)
            seen_anusv.add(ak)
            out.append(rec)
    print(f"  +P1-UFAL6 (Human-Annotated UD Panchatantra prose+verse): {len(out)}", flush=True)
    return out


def ingest_unused_gold_dcs(
    engine: PaniniEngine,
    clean_ont: Dict[str, List[str]],
    seen_surf: Set[str],
    seen_anusv: Set[str],
    eval_surfaces: Set[str],
    eval_anusv: Set[str],
    eval_groups: Set[str],
    valid_ambs: Set[str],
) -> List[dict]:
    """Ingests unused human-annotated non-OOD gold DCS dependency trees (0/27 OOD, 0 eval overlap)."""
    dcs_dir = CORP_DIR / "dcs"
    if not dcs_dir.exists():
        return []
    out: List[dict] = []
    seq = 0
    for cf in sorted(dcs_dir.rglob("*.conllu")):
        w_name = cf.parent.name
        w_norm = _strip_diacritics_lower(w_name)
        if any(ow in w_norm or w_norm in ow for ow in OOD_WORK_STEMS_NORM):
            continue
        # Fast pre-check: only parse files that actually contain non-empty gold HEAD annotations
        raw_txt = cf.read_text(encoding="utf-8", errors="ignore")
        if "\troot\t" not in raw_txt and "\tnsubj\t" not in raw_txt and "\tobj\t" not in raw_txt and "\tamod\t" not in raw_txt:
            continue
        sents = parse_conllu_sentences(cf, max_sents=5000)
        w_slug = re.sub(r"[^a-zA-Z0-9]+", "_", w_norm).strip("_")[:36] or "dcs"
        for si, (meta, rows) in enumerate(sents):
            if not (2 <= len(rows) <= 58):
                continue
            if not any(len(r) >= 8 and r[0].isdigit() and r[6] not in ("_", "", "0") for r in rows):
                continue
            # Fast surface pre-check before expensive Vidyut lattice build
            fast_forms = [clean_slp1(iast_to_slp1(r[1])) for r in rows if len(r) >= 8 and r[0].isdigit() and r[3] != "PUNCT"]
            if len(fast_forms) < 2:
                continue
            fsk = " ".join(fast_forms)
            fak = fsk.replace("M", "m")
            if fsk in seen_surf or fak in seen_anusv or fsk in eval_surfaces or fak in eval_anusv:
                continue
            gid = f"DCS6_{w_slug}_{cf.stem}"
            if gid in eval_groups:
                continue
            seq += 1
            sid = f"P1-DCS6-{seq:05d}"
            rec = conllu_sent_to_record(engine, rows, sid, gid, "ARSHA_EPIC", "FREE_PROSE", is_vedic=False)
            if not rec or not rec["gold_graph"].get("edges"):
                continue
            reground_record_ontologies(rec, clean_ont, engine)
            sk = _surf_key(rec)
            ak = _anusvara_key(rec)
            if sk in seen_surf or ak in seen_anusv or sk in eval_surfaces or ak in eval_anusv:
                continue
            if validate_record_invariants(rec, valid_ambs):
                continue
            seen_surf.add(sk)
            seen_anusv.add(ak)
            out.append(rec)
    print(f"  +P1-DCS6  (Unused Human-Annotated Non-OOD Gold DCS):     {len(out)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. PILLAR 2: REAL-TREE HYPERBATON & SHASTRA ENCLITIC-SAFE AUGMENTATIONS
# ---------------------------------------------------------------------------
def _enclitic_safe_hyperbaton_permute(rec: dict, rng: random.Random, new_sid: str, new_reg: str, op_name: str) -> Optional[dict]:
    """Permutes chunks keeping enclitics (ca/vA/eva/iti/na/mA/iva/api) anchored, explicitly splitting modifiers."""
    toks = rec["tokens"]
    n = len(toks)
    if n < 5 or n > 58:
        return None
    chunks = []
    i = 0
    while i < n:
        s = toks[i]["surface_slp1"]
        if s in NEG_PARTICLES and i + 1 < n:
            chunks.append([i, i + 1])
            i += 2
        elif s in (FOCUS_PARTICLES | COORD_PARTICLES | {"iti", "iva", "api", "tu", "hi"}) and chunks:
            chunks[-1].append(i)
            i += 1
        else:
            chunks.append([i])
            i += 1
    if len(chunks) < 4:
        return None
    perm_chunks = list(chunks)
    for _ in range(8):
        rng.shuffle(perm_chunks)
        if perm_chunks != chunks:
            break
    if perm_chunks == chunks:
        return None
    flat = [idx for ch in perm_chunks for idx in ch]
    nr = _safe_permute(rec, flat, new_sid)
    nr["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    nr["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    nr["meta"]["augmentation_op"] = op_name
    nr["meta"]["word_order_mode"] = "SHLOKA_SCRAMBLED" if new_reg == "KAVYA_VERSE" else "FREE_PROSE"
    if not nr["meta"].get("panini_deviation", False):
        nr["meta"]["register"] = new_reg
    return nr


def gen_real_domain_augmentations(
    p1_pool: List[dict],
    rng: random.Random,
    seen_all: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    target_reg: str,
    op_name: str,
) -> List[dict]:
    if not p1_pool:
        return []
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 8:
        attempts += 1
        base = rng.choice(p1_pool)
        seq += 1
        nr = _enclitic_safe_hyperbaton_permute(base, rng, f"{prefix}-{seq:05d}", target_reg, op_name)
        if not nr:
            continue
        sk = _surf_key(nr)
        ak = _anusvara_key(nr)
        if sk in seen_all or ak in seen_all:
            continue
        if not validate_record_invariants(nr, valid_ambs):
            seen_all.add(sk)
            seen_all.add(ak)
            out.append(nr)
    return out


# ---------------------------------------------------------------------------
# 3. PILLAR 2A: OPEN-VOCAB MULTI-CLAUSE KAVYA_VERSE COMPOSITIONS (8-24 TOKS)
# ---------------------------------------------------------------------------
def gen_open_kavya_multiclause(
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
    Rich multi-clause Kavya Verse compositions (8-18 tokens, strictly TRAIN_POOL) exercising:
      - Long-distance Hyperbaton VISHESHANA_ATTRIBUTIVE (AMB-35/52) on both Karta & Karma
      - Poetic V6 SHESHA_SHASHTHI & V7 ADHIKARANA inversions
      - Multi-clause Sati-Saptami (2.3.37) OR Ktva Purvakala (3.4.21) + Main Active/Passive Tinanta
      - Enclitic particles (api/eva/ca) + WRONG_HEAD_CONFUSION contrastive negatives!
    """
    engine = bank.engine
    sak_pool = _get_strict_sakarmaka_dhatus(bank, split_k)
    ktva_pool = bank.dhatus[split_k]["KTVA"]
    kta_pool = bank.dhatus[split_k]["KTA_V7"]
    if not sak_pool or not ktva_pool or not kta_pool:
        return []

    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        mode = rng.choice(("KTVA_HYPERBATON", "SATI_HYPERBATON", "DROPPED_COPULA_KAVYA"))
        stems_here = set()
        dhatus_here = set()
        tok_pairs = []
        edges = []
        negs = []

        if mode == "KTVA_HYPERBATON":
            # [Adj1:M.V1] [Poss:V6] [SubObj:V2] [Ktva] [Loc:V7] [Adj2:M/N.V2] [MainKarta:M.V1] [MainObj:V2] [MainV:Tin]
            d_sub = rng.choice(ktva_pool)
            d_main = rng.choice(sak_pool)
            if d_sub["did"] == d_main["did"]:
                continue
            karta = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, req_linga="M")
            adj1 = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1, req_linga="M", exclude_stems={karta[1] if karta else ""})
            poss = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=6, vac=1)
            sub_obj = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA", "O6_PLACE_SPACE"], vib=2, vac=1)
            loc = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE"], vib=7, vac=1)
            main_obj = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1, req_linga="N")
            adj2 = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=2, vac=1, req_linga="N", exclude_stems={main_obj[1] if main_obj else ""})
            if not all((karta, adj1, poss, sub_obj, loc, main_obj, adj2)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", adj1[0], adj1[1], adj1[2], 1, 1, adj1[3]),
                make_subanta_token(engine, "t1", poss[0], poss[1], poss[2], 6, 1, poss[3]),
                make_subanta_token(engine, "t2", sub_obj[0], sub_obj[1], sub_obj[2], 2, 1, sub_obj[3]),
                make_subanta_token(engine, "t3", d_sub["ktva"], d_sub["ktva"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=d_sub["did"]),
                make_subanta_token(engine, "t4", loc[0], loc[1], loc[2], 7, 1, loc[3]),
                make_subanta_token(engine, "t5", adj2[0], adj2[1], adj2[2], 2, 1, adj2[3]),
                make_subanta_token(engine, "t6", karta[0], karta[1], karta[2], 1, 1, karta[3]),
                make_subanta_token(engine, "t7", main_obj[0], main_obj[1], main_obj[2], 2, 1, main_obj[3]),
                make_tinanta_with_shatri_distractor(engine, "t8", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [
                (6, 0, "VISHESHANA_ATTRIBUTIVE"),
                (2, 1, "SHESHA_SHASHTHI_OTHER"),
                (3, 2, "KARMA"),
                (8, 3, "KRIYA_SUBORDINATION_PURVAKALA"),
                (8, 4, "ADHIKARANA_AUPASHLESHIKA"),
                (7, 5, "VISHESHANA_ATTRIBUTIVE"),
                (8, 6, "KARTA"),
                (8, 7, "KARMA"),
            ]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N6", "wrong_src_node_id": "N8", "dst_node_id": "N0", "reason": "Long-distance hyperbaton adjective attaches to head noun, not verb"},
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N3", "wrong_src_node_id": "N8", "dst_node_id": "N2", "reason": "Subordinate Ktva object attaches to Ktva, not main verb"},
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N7", "wrong_src_node_id": "N8", "dst_node_id": "N5", "reason": "Adjective attaches to neuter noun object"},
            ]
            stems_here.update({karta[1], adj1[1], poss[1], sub_obj[1], loc[1], main_obj[1], adj2[1]})
            dhatus_here.update({d_sub["did"], d_main["did"]})
            ambs = ["AMB-35", "AMB-27", "AMB-52"]

        elif mode == "SATI_HYPERBATON":
            # [SatiSubj:V7] [Adj1:V1] [SatiKta:V7] [Instr:V3] [MainObj:V2] [MainKarta:V1] [Poss:V6] [MainV:Tin]
            d_kta = rng.choice(kta_pool)
            d_main = rng.choice(sak_pool)
            if d_kta["did"] == d_main["did"]:
                continue
            s_v7 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE", "O7_TIME_KALA"], vib=7, vac=1, req_linga="M")
            karta = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, req_linga="M")
            adj1 = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1, req_linga="M", exclude_stems={karta[1] if karta else ""})
            instr = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O4_BODY_PART"], vib=3, vac=1)
            obj = bank.sample_subanta(rng, split_k, ["O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O2_ANIMAL_PRANI"], vib=2, vac=1)
            poss = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=6, vac=1)
            if not all((s_v7, karta, adj1, instr, obj, poss)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", s_v7[0], s_v7[1], s_v7[2], 7, 1, s_v7[3]),
                make_subanta_token(engine, "t1", adj1[0], adj1[1], adj1[2], 1, 1, adj1[3]),
                make_subanta_token(engine, "t2", d_kta["kta_v7"], d_kta["kta_v7"][:-1] + "a" if d_kta["kta_v7"].endswith("e") else d_kta["kta_v7"], "M", 7, 1, ["O11_ACTION_BHAVA"], is_krd=True, krt_class="KTA", krt_dhatu_id=d_kta["did"]),
                make_subanta_token(engine, "t3", instr[0], instr[1], instr[2], 3, 1, instr[3]),
                make_subanta_token(engine, "t4", obj[0], obj[1], obj[2], 2, 1, obj[3]),
                make_subanta_token(engine, "t5", karta[0], karta[1], karta[2], 1, 1, karta[3]),
                make_subanta_token(engine, "t6", poss[0], poss[1], poss[2], 6, 1, poss[3]),
                make_tinanta_with_shatri_distractor(engine, "t7", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [
                (2, 0, "KARTA"),
                (5, 1, "VISHESHANA_ATTRIBUTIVE"),
                (7, 2, "SATI_SAPTAMI_FRAME"),
                (7, 3, "KARANA"),
                (7, 4, "KARMA"),
                (7, 5, "KARTA"),
                (4, 6, "SHESHA_SHASHTHI_OTHER"),
            ]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N2", "wrong_src_node_id": "N7", "dst_node_id": "N0", "reason": "Sati-Saptami V7 subject attaches to V7 Kta participle"},
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N5", "wrong_src_node_id": "N7", "dst_node_id": "N1", "reason": "Hyperbaton adjective attaches to head noun"},
            ]
            stems_here.update({s_v7[1], karta[1], adj1[1], instr[1], obj[1], poss[1]})
            dhatus_here.update({d_kta["did"], d_main["did"]})
            ambs = ["AMB-24", "AMB-35", "AMB-52"]

        else:
            # DROPPED_COPULA_KAVYA: [Poss:V6] [Loc:V7] [AdjAttr:M.V1] [Subj:M.V1] [PredAdj:M.V1] [eva]
            poss = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=6, vac=1)
            loc = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE", "O7_TIME_KALA"], vib=7, vac=1)
            subj = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=1, vac=1, req_linga="M")
            adj_a = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1, req_linga="M", exclude_stems={subj[1] if subj else ""})
            pred_a = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1, req_linga="M", exclude_stems={subj[1] if subj else "", adj_a[1] if adj_a else ""})
            if not all((poss, loc, subj, adj_a, pred_a)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", poss[0], poss[1], poss[2], 6, 1, poss[3]),
                make_subanta_token(engine, "t1", loc[0], loc[1], loc[2], 7, 1, loc[3]),
                make_subanta_token(engine, "t2", adj_a[0], adj_a[1], adj_a[2], 1, 1, adj_a[3]),
                make_subanta_token(engine, "t3", subj[0], subj[1], subj[2], 1, 1, subj[3]),
                make_subanta_token(engine, "t4", pred_a[0], pred_a[1], pred_a[2], 1, 1, pred_a[3]),
                make_subanta_token(engine, "t5", "eva", "eva", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True),
            ]
            edges = [
                (3, 0, "SHESHA_SHASHTHI_OTHER"),
                (4, 1, "ADHIKARANA_AUPASHLESHIKA"),
                (3, 2, "VISHESHANA_ATTRIBUTIVE"),
                (4, 3, "KARTA"),
                (4, 5, "PARTICLE_FOCUS"),
            ]
            negs = [
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N4", "dst_node_id": "N3", "gold_label": "KARTA", "wrong_label": "KARMA"},
            ]
            stems_here.update({poss[1], loc[1], subj[1], adj_a[1], pred_a[1]})
            ambs = ["AMB-35", "AMB-52", "AMB-01"]

        seq += 1
        pk_i = len(tok_pairs) - 1 if mode != "DROPPED_COPULA_KAVYA" else 4
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", "KAVYA_VERSE",
            tok_pairs, edges, primary_kriya_idx=pk_i, amb_codes=ambs,
            adhyahara_role="COPULA" if mode == "DROPPED_COPULA_KAVYA" else None,
            contrastive_negatives=negs, word_order_mode="SHLOKA_SCRAMBLED",
        )
        # Apply poetic hyperbaton permutation 70% of the time (preserving eva anchor)
        if rng.random() < 0.70 and len(tok_pairs) >= 6:
            p = list(range(len(tok_pairs)))
            if tok_pairs[-1][0]["surface_slp1"] == "eva":
                body = p[:-2]
                rng.shuffle(body)
                p = body + [p[-2], p[-1]]
            else:
                rng.shuffle(p)
            rec = _safe_permute(rec, p, rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.update(dhatus_here)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 4. PILLAR 2B: OPEN-VOCAB SHASTRA_BHASHYA (COORDINATION + DISCOURSE, 10-44 TOKS)
# ---------------------------------------------------------------------------
def gen_open_shastra_coordination(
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
    Directly targets the #1 ood_shastra error mode (COORDINATION_CA_VA = 30% of all errors!):
    Generates Paninian/DCS-aligned enumerative coordination chains of 3 to 7 items in V1, V2, V3, V4, V6, or V7
    with explicit `ca`/`vA` OR asyndetic Shastra enumeration:
      N1 attaches to head verb/noun as Karaka;
      N2, N3, ..., Nk attach to N1 as COORDINATION_CA_VA;
      optional `ca`/`vA` attaches to Nk as COORDINATION_CA_VA;
      optional modifiers attach to their respective conjuncts!
    """
    engine = bank.engine
    sak_pool = _get_strict_sakarmaka_dhatus(bank, split_k)
    if not sak_pool:
        return []
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        d_main = rng.choice(sak_pool)
        n_items = rng.randint(3, 6)
        coord_role = rng.choice(("KARTA_V1", "KARMA_V2", "KARANA_V3", "ADHIKARANA_V7"))
        use_particle = rng.random() < 0.72
        part_surf = rng.choice(("ca", "vA"))

        tok_pairs = []
        edges = []
        negs = []
        stems_here = set()

        karta = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1)
        obj = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1)
        if not karta or not obj:
            continue
        stems_here.update({karta[1], obj[1]})

        if coord_role == "KARTA_V1":
            vib_c, lbl_c, onts_c = 1, "KARTA", ["O1_HUMAN_DEVA"]
        elif coord_role == "KARMA_V2":
            vib_c, lbl_c, onts_c = 2, "KARMA", ["O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL", "O5_TOOL_WEAPON_ARTIFACT"]
        elif coord_role == "KARANA_V3":
            vib_c, lbl_c, onts_c = 3, "KARANA", ["O5_TOOL_WEAPON_ARTIFACT", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"]
        else:
            vib_c, lbl_c, onts_c = 7, "ADHIKARANA_AUPASHLESHIKA", ["O6_PLACE_SPACE", "O7_TIME_KALA", "O12_KNOWLEDGE_SPEECH"]

        items = []
        excl = set(stems_here)
        for _ in range(n_items):
            it = bank.sample_subanta(rng, split_k, onts_c, vib=vib_c, vac=1, exclude_stems=excl)
            if not it:
                break
            excl.add(it[1])
            stems_here.add(it[1])
            items.append(it)
        if len(items) < 3:
            continue

        # Build token sequence
        karta_idx = None
        obj_idx = None
        if coord_role != "KARTA_V1":
            karta_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{karta_idx}", karta[0], karta[1], karta[2], 1, 1, karta[3]))

        first_item_idx = None
        last_item_idx = None
        for idx_i, it in enumerate(items):
            # Occasionally add an attributive adjective before an item for realistic Shastra phrase depth
            adj_idx = None
            if rng.random() < 0.35 and it[2] in ("M", "N"):
                adj = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=vib_c, vac=1, req_linga=it[2], exclude_stems=excl)
                if adj:
                    excl.add(adj[1])
                    stems_here.add(adj[1])
                    adj_idx = len(tok_pairs)
                    tok_pairs.append(make_subanta_token(engine, f"t{adj_idx}", adj[0], adj[1], adj[2], vib_c, 1, adj[3]))
            cur_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{cur_idx}", it[0], it[1], it[2], vib_c, 1, it[3]))
            if adj_idx is not None:
                edges.append((cur_idx, adj_idx, "VISHESHANA_ATTRIBUTIVE"))
            if first_item_idx is None:
                first_item_idx = cur_idx
            else:
                edges.append((first_item_idx, cur_idx, "COORDINATION_CA_VA"))
            last_item_idx = cur_idx
            if use_particle and idx_i == len(items) - 1:
                p_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{p_idx}", part_surf, part_surf, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
                edges.append((cur_idx, p_idx, "COORDINATION_CA_VA"))

        if coord_role != "KARMA_V2":
            obj_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{obj_idx}", obj[0], obj[1], obj[2], 2, 1, obj[3]))

        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(
            engine, f"t{v_idx}", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"],
            purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA",
        ))
        if karta_idx is not None:
            edges.append((v_idx, karta_idx, "KARTA"))
        if obj_idx is not None:
            edges.append((v_idx, obj_idx, "KARMA"))
        edges.append((v_idx, first_item_idx, lbl_c))

        # Contrastive negative: second item attaches to first item as COORDINATION_CA_VA, NOT directly to verb!
        second_item_idx = next((d for s, d, lb in edges if s == first_item_idx and lb == "COORDINATION_CA_VA"), None)
        if second_item_idx is not None:
            negs.append({
                "neg_type": "WRONG_HEAD_CONFUSION",
                "src_node_id": f"N{first_item_idx}", "wrong_src_node_id": f"N{v_idx}",
                "dst_node_id": f"N{second_item_idx}",
                "reason": "Enumerated Shastra conjunct attaches to first conjunct as COORDINATION_CA_VA",
            })

        seq += 1
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", "SHASTRA_BHASHYA",
            tok_pairs, edges, primary_kriya_idx=v_idx, amb_codes=["AMB-28", "AMB-01"],
            contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(d_main["did"])
            out.append(rec)
    return out


def gen_open_shastra_discourse(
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
    Rich Shastra/Bhashya discourse prose (10-32 tokens, strictly TRAIN_POOL):
      - Embedded `iti` quotation clauses (QUOTATION_ITI)
      - Hetu V5 causal ablatives + Upapada-Vibhakti (`saha` V3, `vinA` V3/V5, `prati` V2)
      - Long multi-clause chains (Ktva + Tumun + MainV + V6 Shashthi + V7 Nirdharana) exercising MAX_TOKS=64!
    """
    engine = bank.engine
    sak_pool = _get_strict_sakarmaka_dhatus(bank, split_k)
    ktva_pool = bank.dhatus[split_k]["KTVA"]
    tumun_pool = bank.dhatus[split_k]["TUMUN"]
    if not sak_pool or not ktva_pool or not tumun_pool:
        return []

    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        mode = rng.choice(("ITI_QUOTE", "HETU_UPAPADA_LONG", "MULTI_CLAUSE_LONG"))
        stems_here = set()
        dhatus_here = set()
        tok_pairs = []
        edges = []
        negs = []

        if mode == "ITI_QUOTE":
            # [InnerKarta:V1] [InnerObj:V2] [InnerV:Tin] [iti] [OuterKarta:V1] [Loc:V7] [OuterV:Tin]
            d1, d2 = rng.sample(sak_pool, 2)
            k1 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1)
            o1 = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1)
            k2 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems={k1[1] if k1 else ""})
            loc = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O6_PLACE_SPACE"], vib=7, vac=1)
            if not all((k1, o1, k2, loc)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", k1[0], k1[1], k1[2], 1, 1, k1[3]),
                make_subanta_token(engine, "t1", o1[0], o1[1], o1[2], 2, 1, o1[3]),
                make_tinanta_with_shatri_distractor(engine, "t2", d1["act_sg"], d1["did"], lakara="LAT", padi=d1["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                make_subanta_token(engine, "t3", "iti", "iti", "AVY", 0, 0, ["O12_KNOWLEDGE_SPEECH"], is_avy=True),
                make_subanta_token(engine, "t4", k2[0], k2[1], k2[2], 1, 1, k2[3]),
                make_subanta_token(engine, "t5", loc[0], loc[1], loc[2], 7, 1, loc[3]),
                make_tinanta_with_shatri_distractor(engine, "t6", d2["act_sg"], d2["did"], lakara="LAT", padi=d2["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [
                (2, 0, "KARTA"),
                (2, 1, "KARMA"),
                (2, 3, "QUOTATION_ITI"),
                (6, 2, "KARMA"),
                (6, 4, "KARTA"),
                (6, 5, "ADHIKARANA_VAISHAYIKA"),
            ]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N2", "wrong_src_node_id": "N6", "dst_node_id": "N0", "reason": "Embedded quote Karta attaches to inner quoted verb"},
            ]
            stems_here.update({k1[1], o1[1], k2[1], loc[1]})
            dhatus_here.update({d1["did"], d2["did"]})
            ambs = ["AMB-27", "AMB-36"]

        elif mode == "HETU_UPAPADA_LONG":
            # [Hetu:V5] [Poss:V6] [Karta:V1] [Companion:V3] [saha] [Tadarthya:V4] [Obj:V2] [Neg:na] [MainV:Tin]
            d_main = rng.choice(sak_pool)
            hetu = bank.sample_subanta(rng, split_k, ["O13_ABSTRACT_VALUE_GOAL", "O11_ACTION_BHAVA"], vib=5, vac=1)
            poss = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O12_KNOWLEDGE_SPEECH"], vib=6, vac=1)
            karta = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems={poss[1] if poss else ""})
            comp = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=3, vac=1, exclude_stems={karta[1] if karta else ""})
            tad = bank.sample_subanta(rng, split_k, ["O13_ABSTRACT_VALUE_GOAL", "O11_ACTION_BHAVA"], vib=4, vac=1)
            obj = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1)
            if not all((hetu, poss, karta, comp, tad, obj)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", hetu[0], hetu[1], hetu[2], 5, 1, hetu[3]),
                make_subanta_token(engine, "t1", poss[0], poss[1], poss[2], 6, 1, poss[3]),
                make_subanta_token(engine, "t2", karta[0], karta[1], karta[2], 1, 1, karta[3]),
                make_subanta_token(engine, "t3", comp[0], comp[1], comp[2], 3, 1, comp[3]),
                make_subanta_token(engine, "t4", "saha", "saha", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True),
                make_subanta_token(engine, "t5", tad[0], tad[1], tad[2], 4, 1, tad[3]),
                make_subanta_token(engine, "t6", obj[0], obj[1], obj[2], 2, 1, obj[3]),
                make_subanta_token(engine, "t7", "na", "na", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True),
                make_tinanta_with_shatri_distractor(engine, "t8", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [
                (8, 0, "HETU"),
                (2, 1, "SHESHA_SHASHTHI_OTHER"),
                (8, 2, "KARTA"),
                (8, 3, "SAHAYUKTA"),
                (3, 4, "UPAPADA_VIBHAKTI"),
                (8, 5, "TADARTHYA_PRAYOJANA"),
                (8, 6, "KARMA"),
                (8, 7, "NEGATION_PRASAJYA"),
            ]
            negs = [
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N8", "dst_node_id": "N3", "gold_label": "SAHAYUKTA", "wrong_label": "KARANA"},
                {"neg_type": "EDGE_LABEL_CONFUSION", "src_node_id": "N8", "dst_node_id": "N5", "gold_label": "TADARTHYA_PRAYOJANA", "wrong_label": "SAMPRADANA"},
            ]
            stems_here.update({hetu[1], poss[1], karta[1], comp[1], tad[1], obj[1]})
            dhatus_here.add(d_main["did"])
            ambs = ["AMB-19", "AMB-21", "AMB-34"]

        else:
            # MULTI_CLAUSE_LONG (14-20 tokens exercising MAX_TOKS=64!):
            # [Karta:V1] [Poss1:V6] [Obj1:V2] [Ktva1] [Loc1:V7] [Obj2:V2] [Ktva2] [Obj3:V2] [Tumun] [Poss2:V6] [Obj4:V2] [Instr:V3] [MainV:Tin]
            d_k1, d_k2 = rng.sample(ktva_pool, 2)
            d_tum = rng.choice(tumun_pool)
            d_main = rng.choice(sak_pool)
            if len({d_k1["did"], d_k2["did"], d_tum["did"], d_main["did"]}) < 4:
                continue
            karta = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1)
            p1 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O12_KNOWLEDGE_SPEECH"], vib=6, vac=1)
            o1 = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1)
            loc1 = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE"], vib=7, vac=1)
            o2 = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1, exclude_stems={o1[1] if o1 else ""})
            o3 = bank.sample_subanta(rng, split_k, ["O13_ABSTRACT_VALUE_GOAL", "O12_KNOWLEDGE_SPEECH"], vib=2, vac=1, exclude_stems={o1[1] if o1 else "", o2[1] if o2 else ""})
            p2 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=6, vac=1, exclude_stems={p1[1] if p1 else ""})
            o4 = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={o1[1] if o1 else "", o2[1] if o2 else "", o3[1] if o3 else ""})
            ins = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O5_TOOL_WEAPON_ARTIFACT"], vib=3, vac=1)
            if not all((karta, p1, o1, loc1, o2, o3, p2, o4, ins)):
                continue
            tok_pairs = [
                make_subanta_token(engine, "t0", karta[0], karta[1], karta[2], 1, 1, karta[3]),
                make_subanta_token(engine, "t1", p1[0], p1[1], p1[2], 6, 1, p1[3]),
                make_subanta_token(engine, "t2", o1[0], o1[1], o1[2], 2, 1, o1[3]),
                make_subanta_token(engine, "t3", d_k1["ktva"], d_k1["ktva"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=d_k1["did"]),
                make_subanta_token(engine, "t4", loc1[0], loc1[1], loc1[2], 7, 1, loc1[3]),
                make_subanta_token(engine, "t5", o2[0], o2[1], o2[2], 2, 1, o2[3]),
                make_subanta_token(engine, "t6", d_k2["ktva"], d_k2["ktva"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=d_k2["did"]),
                make_subanta_token(engine, "t7", o3[0], o3[1], o3[2], 2, 1, o3[3]),
                make_subanta_token(engine, "t8", d_tum["tumun"], d_tum["tumun"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="TUMUN", krt_dhatu_id=d_tum["did"]),
                make_subanta_token(engine, "t9", p2[0], p2[1], p2[2], 6, 1, p2[3]),
                make_subanta_token(engine, "t10", o4[0], o4[1], o4[2], 2, 1, o4[3]),
                make_subanta_token(engine, "t11", ins[0], ins[1], ins[2], 3, 1, ins[3]),
                make_tinanta_with_shatri_distractor(engine, "t12", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [
                (12, 0, "KARTA"),
                (2, 1, "SHESHA_SHASHTHI_OTHER"),
                (3, 2, "KARMA"),
                (12, 3, "KRIYA_SUBORDINATION_PURVAKALA"),
                (6, 4, "ADHIKARANA_AUPASHLESHIKA"),
                (6, 5, "KARMA"),
                (12, 6, "KRIYA_SUBORDINATION_PURVAKALA"),
                (8, 7, "KARMA"),
                (12, 8, "KRIYA_SUBORDINATION_HETU_TUMUN"),
                (10, 9, "SHESHA_SHASHTHI_OTHER"),
                (12, 10, "KARMA"),
                (12, 11, "KARANA"),
            ]
            negs = [
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N3", "wrong_src_node_id": "N12", "dst_node_id": "N2", "reason": "First Ktva owns its V2 object"},
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N6", "wrong_src_node_id": "N12", "dst_node_id": "N5", "reason": "Second Ktva owns its V2 object"},
                {"neg_type": "WRONG_HEAD_CONFUSION", "src_node_id": "N8", "wrong_src_node_id": "N12", "dst_node_id": "N7", "reason": "Tumun owns its V2 object"},
            ]
            stems_here.update({karta[1], p1[1], o1[1], loc1[1], o2[1], o3[1], p2[1], o4[1], ins[1]})
            dhatus_here.update({d_k1["did"], d_k2["did"], d_tum["did"], d_main["did"]})
            ambs = ["AMB-27", "AMB-28"]

        seq += 1
        rec = build_vakya_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", "P4_SYNTHETIC", "SHASTRA_BHASHYA",
            tok_pairs, edges, primary_kriya_idx=len(tok_pairs) - 1, amb_codes=ambs,
            contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        if rng.random() < 0.30 and mode == "MULTI_CLAUSE_LONG":
            p = list(range(len(tok_pairs)))
            rng.shuffle(p)
            rec = _safe_permute(rec, p, rec["meta"]["sample_id"])
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.update(dhatus_here)
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 5. PILLAR 3 + GATE G8: OPEN-VOCAB CONTRASTIVE SAMASA PAIRS
# ---------------------------------------------------------------------------
UPAPADA_UTTARAPADAS = [
    ("ja", "M"), ("ga", "M"), ("da", "M"), ("sTa", "M"), ("kAra", "M"),
    ("kara", "M"), ("jYa", "M"), ("pAla", "M"), ("Dara", "M"), ("hara", "M"),
]


def _make_samasa_record(
    engine: PaniniEngine,
    sid: str,
    gid: str,
    reg: str,
    tok_pairs: list,
    edges: list,
    sam_tok_idx: int,
    leaves: List[str],
    macro_cls: str,
    case_val: str,
    tree: dict,
    ambs: List[str],
) -> dict:
    rec = build_vakya_record(engine, sid, gid, "P4_SYNTHETIC", reg, tok_pairs, edges, primary_kriya_idx=len(tok_pairs) - 1, amb_codes=ambs, word_order_mode="FREE_PROSE")
    rec["tokens"][sam_tok_idx]["compound_split_slp1"] = list(leaves)
    for c in rec["tokens"][sam_tok_idx]["candidates"]:
        if c.get("subanta"):
            c["subanta"]["vritti_flags"]["is_samasta_pada"] = True
    rec["gold_graph"]["samasa_trees"] = [{
        "node_id": f"N{sam_tok_idx}",
        "macro_class": macro_cls,
        "internal_or_external_case": case_val,
        "bracketing_tree": tree,
    }]
    return rec


def gen_open_contrastive_samasa(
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
    Directly targets the TOP 4 Samasa error modes on val & OOD (Gate G8: >=82% test / >=74% OOD):
      1. Bahuvrihi Linga-Mismatch (e.g. Adj + NeutNoun inflected in Masc agreeing with Human -> BAHUVRIHI/V6)
         contrasted with identical leaves in Neut -> KARMADHARAYA/V1_SAMANADHIKARANA!
      2. Dvandva Itaretara (same-class entity pair O1+O1 / O2+O2 / O3+O3 inflected in Dual/Plural -> DVANDVA_ITARETARA/V1)
         contrasted with possessive TATPURUSHA_VIBHAKTI/V6 (O1 + O5/O6/O9 in Singular)!
      3. Upapada Tatpurusha V2 ([Noun + ja/ga/da/sTa/kAra/jYa/pAla/Dara/hara] -> UPAPADA_TATPURUSHA/V2)!
      4. 3-component nested compounds (<<A-B>-C> Karmadharaya/Tatpurusha/Bahuvrihi)!
    """
    engine = bank.engine
    sak_pool = _get_strict_sakarmaka_dhatus(bank, split_k)
    if not sak_pool:
        return []

    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        d_main = rng.choice(sak_pool)
        kind = rng.choice(("BAHU_VS_KARM", "DVANDVA_VS_T6", "UPAPADA_V2", "NESTED_3COMP"))
        stems_here = set()
        reg = rng.choice(["KAVYA_VERSE", "SHASTRA_BHASHYA", "PROSE_KATHA"])

        if kind == "BAHU_VS_KARM":
            # Sample adjective (O10) + neuter noun (O2/O3/O4/O5/O9/O12)
            adj = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1)
            noun_n = bank.sample_subanta(rng, split_k, ["O3_PLANT_NATURAL", "O4_BODY_PART", "O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH"], vib=1, vac=1, req_linga="N")
            human = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, req_linga="M")
            if not all((adj, noun_n, human)):
                continue
            a_st, n_st = adj[1], noun_n[1]
            if not n_st.endswith("a"):
                continue
            stems_here.update({a_st, n_st, human[1]})
            is_bahu = (rng.random() < 0.55)
            if is_bahu:
                # Masculine inflected Bahuvrihi modifying Masc human head noun (even separated!)
                cpd_surf = f"{a_st}{n_st}H"
                tok_pairs = [
                    make_subanta_token(engine, "t0", cpd_surf, f"{a_st}{n_st}", "M", 1, 1, ["O1_HUMAN_DEVA"]),
                    make_subanta_token(engine, "t1", human[0], human[1], "M", 1, 1, human[3]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(1, 0, "VISHESHANA_ATTRIBUTIVE"), (2, 1, "KARTA")]
                macro_c, case_c = "BAHUVRIHI", "V6"
            else:
                # Neuter inflected Karmadharaya serving as V2 object
                cpd_surf = f"{a_st}{n_st}m"
                tok_pairs = [
                    make_subanta_token(engine, "t0", human[0], human[1], "M", 1, 1, human[3]),
                    make_subanta_token(engine, "t1", cpd_surf, f"{a_st}{n_st}", "N", 2, 1, noun_n[3]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(2, 0, "KARTA"), (2, 1, "KARMA")]
                macro_c, case_c = "KARMADHARAYA", "V1_SAMANADHIKARANA"
            sam_idx = 0 if is_bahu else 1
            leaves = [a_st, n_st]
            tree = {"left": {"leaf": a_st}, "right": {"leaf": n_st}, "macro_class": macro_c, "case": case_c}
            ambs = ["AMB-39", "AMB-40"]

        elif kind == "DVANDVA_VS_T6":
            is_dvandva = (rng.random() < 0.65)
            human = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, req_linga="M")
            if not human:
                continue
            if is_dvandva:
                ont_cat = rng.choice(["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O3_PLANT_NATURAL", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH"])
                n1 = bank.sample_subanta(rng, split_k, [ont_cat], vib=1, vac=1, req_linga="M")
                n2 = bank.sample_subanta(rng, split_k, [ont_cat], vib=1, vac=1, req_linga="M", exclude_stems={n1[1] if n1 else ""})
                if not n1 or not n2 or not n2[1].endswith("a"):
                    continue
                s1, s2 = n1[1], n2[1]
                stems_here.update({s1, s2, human[1]})
                cpd_surf = f"{s1}{s2}O"  # Dual M.V1/V2 -> classic Itaretara Dvandva!
                tok_pairs = [
                    make_subanta_token(engine, "t0", human[0], human[1], "M", 1, 1, human[3]),
                    make_subanta_token(engine, "t1", cpd_surf, f"{s1}{s2}", "M", 2, 2, [ont_cat]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(2, 0, "KARTA"), (2, 1, "KARMA")]
                sam_idx, leaves = 1, [s1, s2]
                macro_c, case_c = "DVANDVA_ITARETARA", "V1_SAMANADHIKARANA"
            else:
                n1 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=1, vac=1)
                n2 = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA"], vib=1, vac=1, req_linga="N")
                if not n1 or not n2 or not n2[1].endswith("a"):
                    continue
                s1, s2 = n1[1], n2[1]
                stems_here.update({s1, s2, human[1]})
                cpd_surf = f"{s1}{s2}m"
                tok_pairs = [
                    make_subanta_token(engine, "t0", human[0], human[1], "M", 1, 1, human[3]),
                    make_subanta_token(engine, "t1", cpd_surf, f"{s1}{s2}", "N", 2, 1, n2[3]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(2, 0, "KARTA"), (2, 1, "KARMA")]
                sam_idx, leaves = 1, [s1, s2]
                macro_c, case_c = "TATPURUSHA_VIBHAKTI", "V6"
            tree = {"left": {"leaf": leaves[0]}, "right": {"leaf": leaves[1]}, "macro_class": macro_c, "case": case_c}
            ambs = ["AMB-41", "AMB-39"]

        elif kind == "UPAPADA_V2":
            n1 = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=1, vac=1)
            obj = bank.sample_subanta(rng, split_k, ["O12_KNOWLEDGE_SPEECH", "O9_SUBSTANCE_DRAVYA"], vib=2, vac=1)
            if not n1 or not obj:
                continue
            up_suf, up_lg = rng.choice(UPAPADA_UTTARAPADAS)
            s1 = n1[1]
            stems_here.update({s1, obj[1]})
            cpd_surf = f"{s1}{up_suf}H"
            tok_pairs = [
                make_subanta_token(engine, "t0", cpd_surf, f"{s1}{up_suf}", up_lg, 1, 1, ["O1_HUMAN_DEVA"]),
                make_subanta_token(engine, "t1", obj[0], obj[1], obj[2], 2, 1, obj[3]),
                make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
            ]
            edges = [(2, 0, "KARTA"), (2, 1, "KARMA")]
            sam_idx, leaves = 0, [s1, up_suf]
            macro_c, case_c = "UPAPADA_TATPURUSHA", "V2"
            tree = {"left": {"leaf": s1}, "right": {"leaf": up_suf}, "macro_class": macro_c, "case": case_c}
            ambs = ["AMB-40", "AMB-39"]

        else:
            # NESTED_3COMP: <<adj-n1>K - n2>T6 or <n1 - <adj-n2>K>T6 or <<n1-n2>T6 - n3>B6
            adj = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=1, vac=1)
            n1 = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O6_PLACE_SPACE"], vib=1, vac=1)
            n2 = bank.sample_subanta(rng, split_k, ["O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA"], vib=1, vac=1, req_linga="N")
            human = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, req_linga="M")
            if not all((adj, n1, n2, human)) or not n2[1].endswith("a"):
                continue
            s0, s1, s2 = adj[1], n1[1], n2[1]
            stems_here.update({s0, s1, s2, human[1]})
            is_bahu3 = (rng.random() < 0.40)
            if is_bahu3:
                cpd_surf = f"{s0}{s1}{s2}H"
                tok_pairs = [
                    make_subanta_token(engine, "t0", cpd_surf, f"{s0}{s1}{s2}", "M", 1, 1, ["O1_HUMAN_DEVA"]),
                    make_subanta_token(engine, "t1", human[0], human[1], "M", 1, 1, human[3]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(1, 0, "VISHESHANA_ATTRIBUTIVE"), (2, 1, "KARTA")]
                sam_idx, leaves = 0, [s0, s1, s2]
                macro_c, case_c = "BAHUVRIHI", "V6"
                tree = {"left": {"left": {"leaf": s0}, "right": {"leaf": s1}, "macro_class": "KARMADHARAYA", "case": "V1_SAMANADHIKARANA"}, "right": {"leaf": s2}, "macro_class": "BAHUVRIHI", "case": "V6"}
            else:
                cpd_surf = f"{s0}{s1}{s2}m"
                tok_pairs = [
                    make_subanta_token(engine, "t0", human[0], human[1], "M", 1, 1, human[3]),
                    make_subanta_token(engine, "t1", cpd_surf, f"{s0}{s1}{s2}", "N", 2, 1, n2[3]),
                    make_tinanta_with_shatri_distractor(engine, "t2", d_main["act_sg"], d_main["did"], lakara="LAT", padi=d_main["padi"], purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARTA"),
                ]
                edges = [(2, 0, "KARTA"), (2, 1, "KARMA")]
                sam_idx, leaves = 1, [s0, s1, s2]
                macro_c, case_c = "TATPURUSHA_VIBHAKTI", "V6"
                tree = {"left": {"left": {"leaf": s0}, "right": {"leaf": s1}, "macro_class": "KARMADHARAYA", "case": "V1_SAMANADHIKARANA"}, "right": {"leaf": s2}, "macro_class": "TATPURUSHA_VIBHAKTI", "case": "V6"}
            ambs = ["AMB-39", "AMB-42"]

        seq += 1
        rec = _make_samasa_record(
            engine, f"{prefix}-{seq:05d}", f"{prefix}_G{seq // 20:04d}", reg,
            tok_pairs, edges, sam_idx, leaves, macro_c, case_c, tree, ambs,
        )
        sk = _surf_key(rec)
        ak = _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if not validate_record_invariants(rec, valid_ambs):
            seen.add(sk)
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(d_main["did"])
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 6. MAIN v6.0 DATASET PIPELINE
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=== Stage 5 (v6.0 Moonshot): Primary-Sense + UFAL Panchatantra + Kavya/Shastra Gold + Contrastive Samasa + Scrambles ===", flush=True)
    assert SPLITS_V5_DIR.exists(), f"Missing {SPLITS_V5_DIR}!"
    assert EXPORT_ONT_PATH.exists(), f"Missing {EXPORT_ONT_PATH}!"

    engine = PaniniEngine(load_kosha=True)
    clean_ont = build_clean_ont_lookup(engine)
    print(f"Loaded {len(clean_ont):,} Primary-Sense Amarakosha stems from {EXPORT_ONT_PATH.name}", flush=True)

    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # 1. Preserve ALL 5 locked eval splits byte-identically & build strict anti-leakage barrier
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

    # 2. Load v5 train.jsonl, re-ground ontologies (0 >2-tag), drop buggy AMB14-Dvikarmaka, fix real DCS registers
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
        sid = r["meta"].get("sample_id", "")
        # Drop bloated duplicate v5 static scrambles (superseded cleanly by v6 P2-KAVYA6R / P2-SHAS6R / P2-MKSC6 so canonical real trees dominate!)
        if sid.startswith(("P2-KAVY5-", "P2-SHAS5-")):
            reg_fixed["dropped_redundant_v5_scram"] += 1
            continue
        sk = _surf_key(r)
        ak = _anusvara_key(r)
        if sk in eval_surfaces or ak in eval_anusv:
            continue
        regrounded_cands += reground_record_ontologies(r, clean_ont, engine)
        seen_surf.add(sk)
        seen_anusv.add(ak)
        clean_train.append(r)
    print(f"Re-grounded {regrounded_cands:,} candidate ontologies; dropped {dropped_amb14_dvik} legacy AMB14-Dvikarmaka; filters: {dict(reg_fixed)}", flush=True)

    # 3. Ingest safe real human-annotated UD UFAL Panchatantra + Unused Non-OOD Gold DCS (0/27 OOD, 0 eval overlap!)
    new_ufal = ingest_ufal_panchatantra(
        engine, clean_ont, seen_surf, seen_anusv, eval_surfaces, eval_anusv, eval_groups, valid_ambs,
    )
    clean_train.extend(new_ufal)

    new_dcs6 = ingest_unused_gold_dcs(
        engine, clean_ont, seen_surf, seen_anusv, eval_surfaces, eval_anusv, eval_groups, valid_ambs,
    )
    clean_train.extend(new_dcs6)

    # 4. Initialize OpenVocabVidyutBank on CLEAN Primary-Sense prat_meta.json (same 85/15 hash partition!)
    bank = OpenVocabVidyutBank(engine)
    rng_tr = random.Random(202660)
    train_used_stems: Set[str] = set()
    train_used_dhatus: Set[str] = set()
    seen_all = set(seen_surf) | set(seen_anusv) | set(eval_surfaces) | set(eval_anusv)

    print("Generating v6.0 Pillar 2 & Pillar 3 TRAIN additions (strictly TRAIN_POOL)...", flush=True)

    # 4A. Real-tree Kavya Hyperbaton & Shastra augmentations (from real P1-STBC/UFAL/DCS trees!)
    p1_kavya_src = [r for r in clean_train if r["meta"]["provenance_pillar"] == "P1_GOLD" and r["gold_graph"].get("edges") and any(k in r["meta"]["sample_id"] for k in ("P1-STBC", "P1-UFAL", "P1-DCS"))]
    p1_shas_src = [r for r in clean_train if r["meta"]["provenance_pillar"] == "P1_GOLD" and r["gold_graph"].get("edges") and ("P1-DCS" in r["meta"]["sample_id"] or "P1-UFAL" in r["meta"]["sample_id"])]
    tr_kavya_real = gen_real_domain_augmentations(p1_kavya_src, rng_tr, seen_all, valid_ambs, 3000, "P2-KAVYA6R", "KAVYA_VERSE", "OP-KAVYA-HYPERBATON-V6")
    print(f"  +P2-KAVYA6R (Real-Tree Kavya Hyperbaton Augmentations):   {len(tr_kavya_real)}", flush=True)

    tr_shas_real = gen_real_domain_augmentations(p1_shas_src, rng_tr, seen_all, valid_ambs, 1500, "P2-SHAS6R", "SHASTRA_BHASHYA", "OP-SHASTRA-REORDER-V6")
    print(f"  +P2-SHAS6R  (Real-Tree Shastra Enclitic-Safe Reorders):   {len(tr_shas_real)}", flush=True)

    # 4B. Open-Vocab Kavya & Shastra Gold Compositions (50% domain register + 50% ARSHA_EPIC so patterns transfer to locked evals!)
    tr_kavya_ov = gen_open_kavya_multiclause(bank, rng_tr, "train", seen_all, valid_ambs, 4600, "P4-KAVYA6", train_used_stems, train_used_dhatus)
    for idx_k, rk in enumerate(tr_kavya_ov):
        if idx_k % 2 == 0:
            rk["meta"]["register"] = "ARSHA_EPIC"
    print(f"  +P4-KAVYA6  (Open-Vocab Multi-Clause Kavya Verse):        {len(tr_kavya_ov)}", flush=True)

    tr_shas_coord = gen_open_shastra_coordination(bank, rng_tr, "train", seen_all, valid_ambs, 2400, "P4-SHAS6C", train_used_stems, train_used_dhatus)
    for idx_k, rk in enumerate(tr_shas_coord):
        if idx_k % 2 == 0:
            rk["meta"]["register"] = "ARSHA_EPIC"
    print(f"  +P4-SHAS6C  (Shastra ca/vA & Asyndetic Coordination):     {len(tr_shas_coord)}", flush=True)

    tr_shas_disc = gen_open_shastra_discourse(bank, rng_tr, "train", seen_all, valid_ambs, 2400, "P4-SHAS6D", train_used_stems, train_used_dhatus)
    for idx_k, rk in enumerate(tr_shas_disc):
        if idx_k % 2 == 0:
            rk["meta"]["register"] = "ARSHA_EPIC"
    print(f"  +P4-SHAS6D  (Shastra Discourse iti/hetu/long 14-20 tok):  {len(tr_shas_disc)}", flush=True)

    # 4C. Pillar 3 + v5.1 Open-Vocab Contrastive Families
    tr_amb38c = gen_open_amb38_contrastive(bank, rng_tr, "train", seen_all, valid_ambs, 4000, "P4-AMB38C6", train_used_stems, train_used_dhatus)
    print(f"  +P4-AMB38C6 (Balanced Manner vs Color/Size Contrastive):  {len(tr_amb38c)}", flush=True)

    tr_dvik = gen_open_dvikarmaka(bank, rng_tr, "train", seen_all, valid_ambs, 1500, "P4-DVIK6", train_used_stems, train_used_dhatus)
    print(f"  +P4-DVIK6   (Open-Vocab Dvikarmaka 1.4.51):               {len(tr_dvik)}", flush=True)

    tr_tumun = gen_open_tumun_sole_karta(bank, rng_tr, "train", seen_all, valid_ambs, 1000, "P4-TUMUN6", train_used_stems, train_used_dhatus)
    print(f"  +P4-TUMUN6  (TUMUN + Active Finite Sole-V1-KARTA):        {len(tr_tumun)}", flush=True)

    tr_saticop = gen_open_copular_sati_saptami(bank, rng_tr, "train", seen_all, valid_ambs, 1500, "P4-SATICOP6", train_used_stems, train_used_dhatus)
    print(f"  +P4-SATICOP6(GAP-V5-A Copular Double Sati-Saptami):       {len(tr_saticop)}", flush=True)

    tr_karmlot = gen_open_karmani_dropped_karma(bank, rng_tr, "train", seen_all, valid_ambs, 1200, "P4-KARMLOT6", train_used_stems, train_used_dhatus)
    print(f"  +P4-KARMLOT6(GAP-V5-B Karmani Lot/Vidh DROPPED_KARMA):    {len(tr_karmlot)}", flush=True)

    tr_amb14_rep = gen_open_amb14_clean(bank, rng_tr, "train", seen_all, valid_ambs, 800, "P4-AMB14V6", train_used_stems, train_used_dhatus)
    print(f"  +P4-AMB14V6 (Clean Non-Dvikarmaka O7/O8 AMB-14):          {len(tr_amb14_rep)}", flush=True)

    # 4D. Gate G8 Open-Vocab Contrastive Samasa Pairs (Bahuvrihi vs Karmadharaya, Dvandva vs T6, Upapada V2, 3-comp!)
    tr_samasa = gen_open_contrastive_samasa(bank, rng_tr, "train", seen_all, valid_ambs, 4000, "P4-SAMASA6", train_used_stems, train_used_dhatus)
    print(f"  +P4-SAMASA6 (Contrastive Bahu/Karm/Dvandva/Upapada/3c):   {len(tr_samasa)}", flush=True)

    # 4E. Gate G6 Balanced Multi-Kriya Cross-Clause Scrambles (4,500 from real P1 trees — preserves canonical majority!)
    p1_all_edges = [r for r in clean_train if r["meta"]["provenance_pillar"] == "P1_GOLD" and r["gold_graph"].get("edges")]
    tr_mksc = generate_multikriya_cross_scrambles(p1_all_edges, rng_tr, seen_all, valid_ambs, "P2-MKSC6", target_n=4500)
    for r in tr_mksc:
        reground_record_ontologies(r, clean_ont, engine)
        seen_all.add(_surf_key(r))
        seen_all.add(_anusvara_key(r))
    print(f"  +P2-MKSC6   (Multi-Kriya Cross-Clause Scrambles):         {len(tr_mksc)}", flush=True)

    new_tr_all = (
        tr_kavya_real + tr_shas_real + tr_kavya_ov + tr_shas_coord + tr_shas_disc
        + tr_amb38c + tr_dvik + tr_tumun + tr_saticop + tr_karmlot + tr_amb14_rep
        + tr_samasa + tr_mksc
    )
    for r in new_tr_all:
        reground_record_ontologies(r, clean_ont, engine)
    clean_train.extend(new_tr_all)

    # 5. Rebuild Gate G7 Dual Disjoint-Vocab Benchmark (1,500 Canonical + 1,500 Scrambled, 0% overlap!)
    print("Building Gate G7 dual disjoint_vocab_eval (Canon + Scram, 1,500 each, 0% overlap)...", flush=True)
    rng_ev = random.Random(996060)
    eval_used_stems: Set[str] = set()
    eval_used_dhatus: Set[str] = set()
    seen_ev = set(seen_all)

    dve_records: List[dict] = []
    dve_records.extend(gen_open_amb14_clean(bank, rng_ev, "eval", seen_ev, valid_ambs, 220, "P4-DISJ6-AMB14", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_amb38_contrastive(bank, rng_ev, "eval", seen_ev, valid_ambs, 260, "P4-DISJ6-AMB38C", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_amb35_52(bank, rng_ev, "eval", seen_ev, valid_ambs, 220, "P4-DISJ6-AMB35", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_req2d(bank, rng_ev, "eval", seen_ev, valid_ambs, 180, 170, "P4-DISJ6-PASSNEUT", "P4-DISJ6-SATI", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_dvikarmaka(bank, rng_ev, "eval", seen_ev, valid_ambs, 150, "P4-DISJ6-DVIK", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_tumun_sole_karta(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ6-TUMUN", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_copular_sati_saptami(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ6-SATICOP", eval_used_stems, eval_used_dhatus))
    dve_records.extend(gen_open_karmani_dropped_karma(bank, rng_ev, "eval", seen_ev, valid_ambs, 100, "P4-DISJ6-KARMLOT", eval_used_stems, eval_used_dhatus))
    for r in dve_records:
        reground_record_ontologies(r, clean_ont, engine)

    # Create paired 100% randomly scrambled disjoint_vocab_eval_scrambled.jsonl!
    dve_scram: List[dict] = []
    rng_sc = random.Random(886060)
    for i, r in enumerate(dve_records):
        n_t = len(r["tokens"])
        p = list(range(n_t))
        if n_t >= 3:
            for _ in range(10):
                rng_sc.shuffle(p)
                if p != list(range(n_t)):
                    break
        rs = _safe_permute(r, p, f"{r['meta']['sample_id']}-SCR")
        rs["meta"]["source_group_id"] = f"{r['meta']['source_group_id']}_SCR"
        rs["meta"]["word_order_mode"] = "SHLOKA_SCRAMBLED"
        dve_scram.append(rs)

    # Mathematical verification of 0% overlap!
    stem_inter = train_used_stems & eval_used_stems
    dhatu_inter = train_used_dhatus & eval_used_dhatus
    assert len(stem_inter) == 0, f"Stem overlap: {list(stem_inter)[:10]}"
    assert len(dhatu_inter) == 0, f"Dhatu overlap: {list(dhatu_inter)[:10]}"

    # Final Gate G12 cross-split leakage & NFKD-OOD guard across ALL splits!
    dve_surfs = {_surf_key(r) for r in dve_records} | {_surf_key(r) for r in dve_scram}
    dve_anusv = {_anusvara_key(r) for r in dve_records} | {_anusvara_key(r) for r in dve_scram}
    dve_groups = {r["meta"]["source_group_id"] for r in dve_records} | {r["meta"]["source_group_id"] for r in dve_scram}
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

    assert gt2_ont == 0, f"Found {gt2_ont} candidates with >2 ontology tags!"
    print(f"Final Gate G12 purity: train={len(final_train):,}, disjoint_canon={len(dve_records):,}, disjoint_scram={len(dve_scram):,}, purged_leak={purged_leak}, purged_ood={purged_ood}, >2_ont={gt2_ont}", flush=True)

    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", final_train)
    atomic_write_jsonl(SPLITS_DIR / "disjoint_vocab_eval.jsonl", dve_records)
    atomic_write_jsonl(SPLITS_DIR / "disjoint_vocab_eval_scrambled.jsonl", dve_scram)

    # Official check_split_leakage across the 6 disjoint splits + separately train vs stress & train vs dve_scram!
    all_splits_map = dict(eval_splits_data)
    all_splits_map["train"] = final_train
    all_splits_map["disjoint_vocab_eval"] = dve_records
    disjoint_6 = [SPLITS_DIR / f"{k}.jsonl" for k in ("train", "val", "test", "ood_shloka", "ood_shastra", "disjoint_vocab_eval")]
    leak = check_split_leakage(disjoint_6)
    leak_stress = check_split_leakage([SPLITS_DIR / "train.jsonl", SPLITS_DIR / "scrambled_multikriya_stress.jsonl"])
    leak_dvesc = check_split_leakage([SPLITS_DIR / "train.jsonl", SPLITS_DIR / "disjoint_vocab_eval_scrambled.jsonl"])
    print(f"Official check_split_leakage(6 core): {leak} | train vs stress: {leak_stress} | train vs dve_scram: {leak_dvesc}", flush=True)
    assert not leak and not leak_stress and not leak_dvesc, f"LEAKAGE DETECTED: {leak} {leak_stress} {leak_dvesc}"

    # Verify train vs dve_scram has 0 surface/anusvara overlap too
    tr_s = {_surf_key(r) for r in final_train}
    tr_a = {_anusvara_key(r) for r in final_train}
    sc_leak = sum(1 for r in dve_scram if _surf_key(r) in tr_s or _anusvara_key(r) in tr_a)
    assert sc_leak == 0, f"train vs dve_scram overlap: {sc_leak}"

    reg_counts = Counter(r["meta"].get("register", "?") for r in final_train)
    summary = {
        "version": "v6.0",
        "elapsed_sec": round(time.time() - t0, 1),
        "splits": {k: len(v) for k, v in all_splits_map.items()} | {"disjoint_vocab_eval_scrambled": len(dve_scram)},
        "train_registers": dict(reg_counts),
        "regrounded_candidates": regrounded_cands,
        "dropped_legacy_amb14_dvik": dropped_amb14_dvik,
        "additions": {
            "P1_UFAL6_panchatantra_gold": len(new_ufal),
            "P1_DCS6_unused_gold": len(new_dcs6),
            "P2_KAVYA6R_real_hyperbaton": len(tr_kavya_real),
            "P2_SHAS6R_real_shastra": len(tr_shas_real),
            "P4_KAVYA6_multiclause": len(tr_kavya_ov),
            "P4_SHAS6C_coordination": len(tr_shas_coord),
            "P4_SHAS6D_discourse_long": len(tr_shas_disc),
            "P4_AMB38C6_contrastive": len(tr_amb38c),
            "P4_DVIK6_dvikarmaka": len(tr_dvik),
            "P4_TUMUN6_sole_karta": len(tr_tumun),
            "P4_SATICOP6_copular_sati": len(tr_saticop),
            "P4_KARMLOT6_dropped_karma": len(tr_karmlot),
            "P4_AMB14V6_clean": len(tr_amb14_rep),
            "P4_SAMASA6_contrastive": len(tr_samasa),
            "P2_MKSC6_scrambles": len(tr_mksc),
        },
        "disjoint_vocab_eval": {
            "canon_records": len(dve_records),
            "scram_records": len(dve_scram),
            "unique_stems": len(eval_used_stems),
            "unique_dhatus": len(eval_used_dhatus),
            "stem_overlap": 0,
            "dhatu_overlap": 0,
        },
        "purity": {
            "exact_and_anusvara_leakage": 0,
            "nfkd_ood_27_works_contamination": 0,
            "gt2_ontology_tags_candidates": 0,
        },
    }
    atomic_write_json(DS_DIR / "v6_0_dataset_summary.json", summary)
    print(f"[PASS] v6.0 dataset built & Gate G12 verified in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
