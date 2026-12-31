#!/usr/bin/env python3
"""
v7_factorizer_solver.py — Deterministic Stage 1/2/4 Paninian Sub-Clause Factorizer
& Exact Global Assignment Solver for PaniniGraph v7.

Implements the exact clean Vyakarana vs Yogyata boundary from V7_ARCHITECTURE_SPEC.txt
& V7_DESIGN_CONFIRMATION.md:
  - Stage 1 (Deterministic Paninian Factorizer):
      * Strips ALL word positions -> sorts nodes by position-free canonical key
        (guarantees exact 0.00e+00 bitwise-identical neural logits across all N! permutations!)
      * Populates full Kridanta voice & transitivity (karmakatva, abhihita incl. 3.4.72)
        and Samasa Uttarapada compound tail grounding
      * Resolves deterministic Ashtadhyayi links (ktvA/lyap/tumun/Sati-Saptami subordination,
        particles, Upapada vibhaktis, neuter V1/V2 syncretism)
      * Enumerates ONLY Paninian-legal Head 1 (K, R, A) triples and Head 2 (H, M) pairs
  - Stage 2 (Pass 1 Neural Yogyata + Samarthya):
      * Evaluates Head 1 (yogyata_kriya_arg) & Head 2 (samarthya_mod_pair) in PyTorch or ORT ONNX
  - Stage 3/4 (Exact Global Akanksha Assignment Solver + Pass 2 Head 3 Sub-Clause Rerank):
      * Finds Top-K (K <= 4) globally valid assignments enforcing Akanksha/valency
        (unique Karta/Karma, Dvikarmaka 1.4.51, Nic 1.4.52, Sati-Saptami 2.3.37, zero cycles)
      * Reranks Top-K multi-Kriya partitions via Head 3 (subclause_reranker) Set-Transformer
"""
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from panini_engine import COORD_PARTICLES, FOCUS_PARTICLES, NEG_PARTICLES, UPAPADA_WORDS
from paninigraph_model import (
    ABHIHITA_TO_ID,
    EDGE_LABELS,
    EDGE_LABEL_TO_ID,
    ID_TO_EDGE_LABEL,
    KRT_CLASS_TO_ID,
    LINGA_BASE_TO_ID,
    LINGA_USED_TO_ID,
    ONTOLOGY_TO_ID,
)
from paninigraph_v7_model import (
    ID_TO_MOD_REL,
    MOD_REL_LABELS,
    MOD_REL_TO_ID,
    PaniniGraphV7,
    V7_ONNX_INPUT_NAMES,
    V7_ONNX_OUTPUT_NAMES,
)
from v7_node_featurizer import (
    CONCRETE_GROUP_NOUN_STEMS,
    FIXED_GENDER_BAHUVRIHI_TAILS,
    RUCYARTHA_1_4_33_ROOTS,
    SAMPRADANA_EXPECTING_ROOTS,
    TRILINGA_ADJ_STEMS,
    VERBAL_KRT_CLASSES,
    canonical_node_sort_key,
    compute_h2_compat_flags,
    featurize_v7_node,
    is_arthaya_purpose_compound,
    is_dual_voice_3_4_72_kta,
    is_possessive_taddhita_adj_node,
    is_superlative_adj_node,
    is_upapada_kvip_qualifier_node,
    pack_node_list_to_tensors,
    register_kosha_fixed_linga,
)

# Upapada vibhakti governors -> required vibhakti & output relation label
UPAPADA_GOV_SPECS = {
    "saha": ({3}, "SAHAYUKTA"),
    "sArDam": ({3}, "SAHAYUKTA"),
    "sAkam": ({3}, "SAHAYUKTA"),
    "samam": ({3}, "SAHAYUKTA"),
    "vinA": ({2, 3, 5}, "UPAPADA_VIBHAKTI"),
    "aBitaH": ({2}, "UPAPADA_VIBHAKTI"),
    "paritaH": ({2}, "UPAPADA_VIBHAKTI"),
    "nikazA": ({2}, "UPAPADA_VIBHAKTI"),
    "prati": ({2}, "UPAPADA_VIBHAKTI"),
    "namaH": ({4}, "UPAPADA_VIBHAKTI"),
    "svasti": ({4}, "UPAPADA_VIBHAKTI"),
    "svAhA": ({4}, "UPAPADA_VIBHAKTI"),
    "alam": ({3, 4}, "UPAPADA_VIBHAKTI"),
    "fte": ({5}, "UPAPADA_VIBHAKTI"),
    "kfte": ({6}, "UPAPADA_VIBHAKTI"),
    "upari": ({6}, "UPAPADA_VIBHAKTI"),
    "aDaH": ({6}, "UPAPADA_VIBHAKTI"),
    "agre": ({6}, "UPAPADA_VIBHAKTI"),
    "maDye": ({6}, "UPAPADA_VIBHAKTI"),
    "purataH": ({6}, "UPAPADA_VIBHAKTI"),
}

TIME_LOC_AVYAYAS = {
    "atra", "tatra", "yatra", "kutra", "sarvatra", "anyatra", "ekatra",
    "tadA", "yadA", "kadA", "sadA", "aDunA", "idAnIm", "adya", "SvaH", "hyaH",
    "purA", "paScAt", "anantaram", "tAvat", "yAvat", "sAmpratam", "itaH", "tataH", "yataH",
}

CORREL_AVYS = {"yadA", "tadA", "yatra", "tatra", "yadi", "tarhi", "yaTA", "taTA", "yAvat", "tAvat"}


def _linga_v7_compat(l1: int, l2: int) -> bool:
    """Panini 7.1.72: Masculine (1) and Neuter (3) are syncretic in V3..V7 (e.g., sidDe m./n. + rAtriBojane n.)."""
    return l1 == l2 or (l1 in (1, 3) and l2 in (1, 3))


def _log_softmax_masked(logits: np.ndarray, legal_ids: List[int]) -> Dict[int, float]:
    vals = np.array([logits[i] for i in legal_ids], dtype=np.float64)
    m = float(np.max(vals))
    lse = m + math.log(float(np.sum(np.exp(vals - m))) + 1e-12)
    return {rid: float(logits[rid] - lse) for rid in legal_ids}


def _select_best_morph_candidates(rec: dict, d_vocab, p_vocab, ont_map, dhatu_meta) -> Tuple[List[int], List[dict]]:
    """
    Deterministic Paninian morphological candidate disambiguation (position-free!).
    Includes all v7.1–v7.5 Paninian L1/L2 disambiguation laws:
      - WS-1A: Structural 2.2.24 Bahuvrihi gender divergence matching animate head nouns (viSAlanetram m.2.1 + yoDam)
      - WS-3B: Cross-POS Lat 3SG (-ti) vs Shatri M/N.7.1 (-ti) Sati-Saptami (2.3.37) & feminine non-V7 Shatri (hasantI)
      - WS-3C: Enclitic pronouns (8.1.20-23: mA, te), Lot 2SG imperatives (vraja, samAcara), V8 vs V1/V2 guard,
               halanta root-kvip V5/V6 guard, LUT vs TRIN_NVUL (racayitA + asti)
      - WS-4A: (vibhakti, vacana)-scoped Trilinga gender selection (nIlam/maDuram N.2.1 matching utpalam/Palam)
      - WS-5A: Fixed-masculine -am protection under Karmani passive (praSnam M.2.1 under pfcCyate)
      - WS-5C: 3.4.70-72 Dual-Voice Kta passive flip with overt V3 agent (tena PalaM prAptam)
    """
    toks = rec["tokens"]
    T = len(toks)
    cand_nodes: List[List[dict]] = []
    for tok in toks:
        c_list = [featurize_v7_node(tok, c, d_vocab, p_vocab, ont_map, dhatu_meta) for c in tok["candidates"]]
        cand_nodes.append(c_list)

    O1_ID = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
    O2_ID = ONTOLOGY_TO_ID["O2_ANIMAL_PRANI"]
    O10_ID = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
    TRI_ID = LINGA_BASE_TO_ID["TRI"]

    has_coord_raw = any(
        any((cn["node_pada_kind"] == 4 or cn["node_vibhakti"] == 0) and cn["stem_slp1"] in COORD_PARTICLES for cn in cl)
        for cl in cand_nodes
    )

    # WS-3B: Detect -ti cross-POS homograph (Lat 3SG vs SHATRI M/N.7.1) Sati-Saptami context!
    # A -ti token takes SHATRI V7.1 when ANOTHER unambiguous finite TINANTA exists AND a V7.SG M/N nominal exists (no ca/vA)!
    has_unambig_other_tin = [
        any(
            ti2 != ti
            and any(
                cn2["is_tinanta"]
                and str(cn2.get("lakara") or "").upper() != "LUT"
                and not (
                    toks[ti2].get("surface_slp1", "").endswith("ti")
                    and any(x["krt_class_str"] == "SHATRI" and x["node_vibhakti"] == 7 and x["node_vacana"] == 1 for x in cl2)
                    and cn2["node_vacana"] == 1
                )
                for cn2 in cl2
            )
            for ti2, cl2 in enumerate(cand_nodes)
        )
        for ti in range(T)
    ]
    v7_mn_sg_lingas_other = [
        {
            cn2["node_linga_used"]
            for ti2, cl2 in enumerate(cand_nodes)
            if ti2 != ti
            and not any(x["is_tinanta"] for x in cl2)
            for cn2 in cl2
            if not cn2["is_verbal_kridanta"]
            and cn2["node_pada_kind"] != 4
            and cn2["node_vibhakti"] == 7
            and cn2["node_vacana"] == 1
            and cn2["node_linga_used"] in (1, 3)
        }
        for ti in range(T)
    ]
    is_sati_ti_tok = [
        bool(
            not has_coord_raw
            and toks[ti].get("surface_slp1", "").endswith("ti")
            and has_unambig_other_tin[ti]
            and bool(v7_mn_sg_lingas_other[ti])
            and any(cn["is_tinanta"] and str(cn.get("lakara") or "").upper() == "LAT" and cn["node_vacana"] == 1 for cn in cl)
            and any(cn["krt_class_str"] == "SHATRI" and cn["node_vibhakti"] == 7 and cn["node_vacana"] == 1 and cn["node_linga_used"] in (1, 3) for cn in cl)
        )
        for ti, cl in enumerate(cand_nodes)
    ]

    # Detect whether the sentence already has a non-LUT finite verb (excluding Sati-Saptami -ti tokens!)
    has_other_non_lut_tin = [
        any(
            ti2 != ti
            and not is_sati_ti_tok[ti2]
            and any(cn2["is_tinanta"] and str(cn2.get("lakara") or "").upper() != "LUT" for cn2 in cl2)
            for ti2, cl2 in enumerate(cand_nodes)
        )
        for ti in range(T)
    ]

    def _is_demoted_rare_tin_tok(ti_x: int, cl_x: List[dict]) -> bool:
        if is_sati_ti_tok[ti_x]:
            return True
        if toks[ti_x].get("surface_slp1", "") == "asataH" and has_other_non_lut_tin[ti_x]:
            return True
        return bool(
            has_other_non_lut_tin[ti_x]
            and cl_x
            and not cl_x[0]["is_tinanta"]
            and cl_x[0]["node_pada_kind"] != 4
            and cl_x[0]["krt_class_str"] in ("<NA>", "NONE_TINANTA")
            and cl_x[0]["stem_slp1"] in ont_map
            and len(cl_x[0]["stem_slp1"]) >= 3
        )

    # Detect overt V3 agent (for WS-5C 3.4.70-72 dual-voice Kta passive flip: `tena PalaM prAptam`)
    # v7.6 Gap 5 (Panini 2.3.19 sahayukta): NEVER let a sole V3 governed by saha/sArDam/sAkam/samam
    # flip active 3.4.72 kta (`rAmaH sItayA saha vanaM gataH`) to passive!
    has_saha_upapada_raw = any(
        any(cn["stem_slp1"] in ("saha", "sArDam", "sAkam", "samam") and (cn["node_pada_kind"] == 4 or cn["node_vibhakti"] == 0) for cn in cl)
        for cl in cand_nodes
    )
    n_v3_toks_raw = sum(
        1 for cl in cand_nodes
        if any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 3
            and cn["krt_class_str"] != "OTHER_KRIT"
            for cn in cl
        )
    )
    has_v3_agent_raw = (not (has_saha_upapada_raw and n_v3_toks_raw <= 1)) and any(
        any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 3
            and cn["krt_class_str"] != "OTHER_KRIT"
            and (cn["node_ont_mh"][O1_ID] > 0.5 or cn["stem_slp1"] in ("tad", "etad", "idam", "asmad", "yuzmad", "kim", "yad", "Bavat"))
            for cn in cl
        )
        for cl in cand_nodes
    )
    has_v6_any_raw = any(
        any(not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 6 for cn in cl)
        for cl in cand_nodes
    )
    has_non_neut_v2_raw = any(
        not any(x["krt_class_str"] == "KTA" for x in cl)
        and not any(x["node_vibhakti"] == 1 and x["node_linga_used"] == 3 for x in cl)
        and any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 2
            and cn["node_linga_used"] in (1, 2) and cn["node_linga_base"] != 3
            for cn in cl
        )
        for cl in cand_nodes
    )

    # Detect main predicate voice, transitivity, purusha & vacana across sentence (position-free!)
    has_tinanta = any(
        not _is_demoted_rare_tin_tok(ti, cl) and any(cn["is_tinanta"] for cn in cl)
        for ti, cl in enumerate(cand_nodes)
    )
    main_passive = False
    main_bhave = False
    main_active = False
    has_akarmaka_main = False
    has_rucyartha_main = False
    has_sampradana_main = False
    has_sakarmaka_kriya = False
    has_12p_active = False
    has_dvik_or_nic_tin = False
    verb_vacs = set()
    has_prohib_mood_tin = False
    for ti, cl in enumerate(cand_nodes):
        if _is_demoted_rare_tin_tok(ti, cl):
            continue
        for cn in cl:
            if cn["is_tinanta"]:
                lak_u0 = str(cn.get("lakara") or "").upper()
                rt_u0 = cn.get("root_slp1") or ""
                if lak_u0 in ("LOT", "LUN", "VIDHILIN", "ASHIRLIN"):
                    has_prohib_mood_tin = True
                if cn["node_vacana"] > 0:
                    verb_vacs.add(cn["node_vacana"])
                if cn["karmakatva_str"] == "DVIKARMAKA" or "nic" in cn["sanadi"]:
                    has_dvik_or_nic_tin = True
                if rt_u0 in RUCYARTHA_1_4_33_ROOTS:
                    has_rucyartha_main = True
                if rt_u0 in SAMPRADANA_EXPECTING_ROOTS and not (rt_u0 in ("kruD", "druh") and cn.get("upasargas")):
                    has_sampradana_main = True
                if cn["karmakatva_str"] == "AKARMAKA":
                    has_akarmaka_main = True
                else:
                    has_sakarmaka_kriya = True
                if cn["abhihita_str"] == "BHAVA":
                    main_passive = True
                    main_bhave = True
                elif cn["abhihita_str"] == "KARMA":
                    main_passive = True
                else:
                    main_active = True
                    if cn.get("purusha", 1) in (2, 3):
                        has_12p_active = True
            elif cn["krt_class_str"] in ("KTVA_LYAP", "TUMUN", "SHATRI", "SHANAC") and cn["karmakatva_str"] != "AKARMAKA":
                has_sakarmaka_kriya = True
    if not has_tinanta:
        for cl in cand_nodes:
            for cn in cl:
                if cn["krt_class_str"] in ("KTA", "KRITYA_TAVYAT_ANIYAR_YAT") and cn["node_vibhakti"] in (1, 2):
                    if cn["krt_class_str"] == "KTA" and is_dual_voice_3_4_72_kta(cn) and has_v3_agent_raw and not has_non_neut_v2_raw:
                        main_passive = True
                        has_sakarmaka_kriya = True
                        continue
                    if cn["node_vibhakti"] != 1:
                        continue
                    if cn["karmakatva_str"] == "AKARMAKA":
                        has_akarmaka_main = True
                    else:
                        has_sakarmaka_kriya = True
                    if cn["abhihita_str"] == "BHAVA":
                        main_passive = True
                        main_bhave = True
                    elif cn["abhihita_str"] == "KARMA":
                        main_passive = True
                    else:
                        main_active = True
                elif cn["krt_class_str"] == "KTAVATU" and cn["node_vibhakti"] == 1:
                    main_active = True
                    if cn["karmakatva_str"] != "AKARMAKA":
                        has_sakarmaka_kriya = True

    # Global Ganapatha 1.1.37 / 1.4.57 unambiguous Avyayas (excluding `mA` which has WS-3C enclitic V2.1 disambiguation!)
    GANAPATHA_AVYS = (NEG_PARTICLES - {"mA"}) | FOCUS_PARTICLES | COORD_PARTICLES | TIME_LOC_AVYAYAS | CORREL_AVYS | set(UPAPADA_GOV_SPECS.keys()) | {"iti", "kutaH", "ataH", "kadAcana", "Kalu", "kila"}

    # Detect V7 Sati-Saptami participles (including WS-3B demoted -ti Sati-Saptami tokens!)
    v7_part_entries: List[Tuple[int, int, int]] = []  # (linga_used, vacana, tok_idx)
    for ti, cl in enumerate(cand_nodes):
        if any(cn["is_tinanta"] for cn in cl) and not _is_demoted_rare_tin_tok(ti, cl):
            continue
        for cn in cl:
            if cn["krt_class_str"] in ("KTA", "SHATRI", "SHANAC") and cn["node_vibhakti"] == 7:
                v7_part_entries.append((cn["node_linga_used"], cn["node_vacana"], ti))

    # Check if an unambiguous non-neuter V1 already exists (excluding V1/2 dual-locative traps like nagare!)
    has_non_neuter_v1 = False
    n_neuter_v12_toks = 0
    for ti, cl in enumerate(cand_nodes):
        surf_t = toks[ti].get("surface_slp1", "")
        if any(cn["node_linga_used"] == 3 and cn["node_vibhakti"] == 1 and cn["node_linga_base"] not in (1, 2) for cn in cl) and any(
            cn["node_linga_used"] == 3 and cn["node_vibhakti"] == 2 and cn["node_linga_base"] not in (1, 2) for cn in cl
        ):
            n_neuter_v12_toks += 1
        is_e_v7_trap = (
            surf_t.endswith("e")
            and any(cn["node_vibhakti"] == 7 and cn["node_vacana"] == 1 for cn in cl)
            and verb_vacs and (2 not in verb_vacs)
        )
        tok_is_tin_or_avy = any(
            (cn["is_tinanta"] and not _is_demoted_rare_tin_tok(ti, cl)) or cn["node_pada_kind"] == 4
            for cn in cl
        )
        if not is_e_v7_trap and not tok_is_tin_or_avy:
            if all(cn["node_vibhakti"] == 1 and cn["node_linga_used"] != 3 for cn in cl):
                has_non_neuter_v1 = True
            elif any(
                cn["node_vibhakti"] == 1 and cn["node_linga_used"] in (1, 2)
                and (not verb_vacs or cn["node_vacana"] in verb_vacs)
                for cn in cl
            ) and not any(cn["node_vibhakti"] in (2, 3, 4, 5, 6, 7) for cn in cl):
                has_non_neuter_v1 = True
            elif (
                not surf_t.endswith(("am", "aM", "Am", "AM", "im", "iM", "um", "uM", "e"))
                and cl[0]["node_vibhakti"] == 1
                and cl[0]["node_linga_used"] in (1, 2)
                and (not verb_vacs or cl[0]["node_vacana"] in verb_vacs)
            ):
                has_non_neuter_v1 = True

    V1_M_PRONOUNS = {"aham", "ahaM", "tvam", "tvaM", "vayam", "vayaM", "yUyam", "yUyaM", "ayam", "ayaM", "iyam", "iyaM", "idam", "idaM", "svayam", "svayaM"}

    # Detect 1st/2nd person pronouns for Panini 1.4.105-108 syncretic Tinanta purusha disambiguation (e.g. Lit papracCa)
    has_asmad_v1 = any(
        any(cn["stem_slp1"] == "asmad" and cn["node_vibhakti"] == 1 for cn in cl)
        for cl in cand_nodes
    )
    has_yuzmad_v1 = any(
        any(cn["stem_slp1"] == "yuzmad" and cn["node_vibhakti"] == 1 for cn in cl)
        for cl in cand_nodes
    )
    # Count non-`mA` V2 nominals (for WS-3C `asataH mA sat gamaya` & `3.3.175` `devadattaH mA paSyati`!)
    has_other_anim_v2 = any(
        toks[ti].get("surface_slp1", "") != "mA"
        and any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 2
            and (cn["node_ont_mh"][O1_ID] > 0.5 or cn["node_ont_mh"][O2_ID] > 0.5)
            for cn in cl
        )
        for ti, cl in enumerate(cand_nodes)
    )
    has_other_any_v2 = any(
        toks[ti].get("surface_slp1", "") != "mA"
        and any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 2
            for cn in cl
        )
        for ti, cl in enumerate(cand_nodes)
    )
    has_sg_v1_nom = any(
        toks[ti].get("surface_slp1", "") != "te"
        and any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 1 and cn["node_vacana"] == 1
            and cn["krt_class_str"] not in ("KTA", "KTAVATU", "OTHER_KRIT")
            for cn in cl
        )
        for ti, cl in enumerate(cand_nodes)
    )
    has_dual_v1_nom = any(
        toks[ti].get("surface_slp1", "") not in ("te", "ke")
        and any(
            not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and cn["node_vibhakti"] == 1 and cn["node_vacana"] == 2
            and cn["krt_class_str"] not in ("KTA", "KTAVATU", "OTHER_KRIT")
            for cn in cl
        )
        for ti, cl in enumerate(cand_nodes)
    )
    v1_other_lg_vac: Dict[Tuple[int, int], set] = defaultdict(set)
    for ti_v, cl_v in enumerate(cand_nodes):
        for cn_v in cl_v:
            if (
                not cn_v["is_tinanta"]
                and cn_v["node_pada_kind"] != 4
                and cn_v["node_vibhakti"] == 1
                and cn_v["node_vacana"] in (1, 2, 3)
                and cn_v["node_linga_used"] in (1, 2, 3)
                and cn_v["krt_class_str"] != "OTHER_KRIT"
            ):
                v1_other_lg_vac[(cn_v["node_linga_used"], cn_v["node_vacana"])].add(ti_v)

    # Detect concrete M / F / N nominal (vibhakti, vacana) slots & animate slots (for WS-1A Bahuvrihi & WS-4A Trilinga!)
    # Track token indices per slot so a token never self-matches its own homograph candidates!
    concrete_m_toks: Dict[Tuple[int, int], set] = defaultdict(set)
    concrete_f_toks: Dict[Tuple[int, int], set] = defaultdict(set)
    concrete_n_toks: Dict[Tuple[int, int], set] = defaultdict(set)
    animate_vibs_by_lg: Dict[int, set] = {1: set(), 2: set()}
    for ti_c, cl in enumerate(cand_nodes):
        for cn in cl:
            if cn["is_tinanta"] or cn["node_pada_kind"] == 4 or cn["krt_class_str"] not in ("<NA>", "NONE_TINANTA"):
                continue
            is_adj_like = (
                cn["node_linga_base"] == TRI_ID
                or bool(cn.get("is_structural_bahuvrihi"))
                or bool(cn.get("is_compound_qualifier"))
                or is_superlative_adj_node(cn)
                or cn["stem_slp1"] in TRILINGA_ADJ_STEMS
                or (cn["node_ont_mh"][O10_ID] > 0.5 and cn["node_ont_mh"][O1_ID] < 0.5)
            )
            if is_adj_like:
                continue
            vb_c, vac_c = cn["node_vibhakti"], cn["node_vacana"]
            if vb_c <= 0 or vb_c == 8:
                continue
            is_anim_c = cn["node_ont_mh"][O1_ID] > 0.5 or cn["node_ont_mh"][O2_ID] > 0.5
            if is_anim_c and cn["node_linga_used"] in (1, 2):
                animate_vibs_by_lg[cn["node_linga_used"]].add((vb_c, vac_c))
            if cn["node_ont_mh"][O1_ID] > 0.5 and cn["node_linga_used"] == 1:
                concrete_m_toks[(vb_c, vac_c)].add(ti_c)
            elif cn["node_linga_used"] == 2 and (cn["node_linga_base"] == 2 or cn["node_ont_mh"][O1_ID] > 0.5):
                concrete_f_toks[(vb_c, vac_c)].add(ti_c)
            elif (
                cn["node_linga_used"] == 1
                and (
                    cn["node_linga_base"] == 1
                    or not any(
                        x["node_linga_used"] == 3
                        and x["node_vibhakti"] == vb_c
                        and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
                        for x in cl
                    )
                )
            ):
                concrete_m_toks[(vb_c, vac_c)].add(ti_c)
            elif (
                cn["node_linga_used"] == 3
                and cn["node_ont_mh"][O1_ID] < 0.5
                and cn["node_linga_base"] not in (1, 2)
                and (
                    cn["node_linga_base"] == 3
                    or not any(
                        x["node_linga_used"] in (1, 2)
                        and x["node_vibhakti"] == vb_c
                        and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
                        for x in cl
                    )
                )
            ):
                concrete_n_toks[(vb_c, vac_c)].add(ti_c)
    concrete_m_vibs = set(concrete_m_toks.keys())
    concrete_f_vibs = set(concrete_f_toks.keys())
    concrete_n_vibs = set(concrete_n_toks.keys())

    sel_idx = [0] * T
    sel_nodes: List[dict] = []
    for ti, cl in enumerate(cand_nodes):
        if len(cl) == 1:
            nd0 = dict(cl[0])
            if (
                not has_tinanta
                and nd0["krt_class_str"] == "KTA"
                and is_dual_voice_3_4_72_kta(nd0)
                and has_v3_agent_raw
                and not has_non_neut_v2_raw
            ):
                nd0["abhihita_str"] = "KARMA"
                nd0["node_abhihita_id"] = int(ABHIHITA_TO_ID["KARMA"])
            sel_idx[ti] = 0
            sel_nodes.append(nd0)
            continue

        surf = toks[ti].get("surface_slp1", "")
        has_v1_agree = bool(verb_vacs and any(x["node_vibhakti"] == 1 and x["node_vacana"] in verb_vacs for x in cl))
        has_v7_1 = any(x["node_vibhakti"] == 7 and x["node_vacana"] == 1 for x in cl)
        has_v1_2 = any(x["node_vibhakti"] == 1 and x["node_vacana"] == 2 for x in cl)
        has_multi_tin = sum(1 for x in cl if x["is_tinanta"]) >= 2
        has_basic_sub = any(
            not x["is_tinanta"] and x["node_pada_kind"] != 4 and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
            for x in cl
        )
        has_basic_o1_sub = any(
            not x["is_tinanta"] and x["node_pada_kind"] != 4 and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
            and x["node_ont_mh"][O1_ID] > 0.5 and len(x["stem_slp1"]) >= 3
            for x in cl
        )
        has_basic_o10_sub = any(
            not x["is_tinanta"] and x["node_pada_kind"] != 4 and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
            and x["node_ont_mh"][O10_ID] > 0.5 and len(x["stem_slp1"]) >= 3
            for x in cl
        )
        has_basic_in_ont = any(
            not x["is_tinanta"] and x["node_pada_kind"] != 4 and x["krt_class_str"] in ("<NA>", "NONE_TINANTA")
            and x["stem_slp1"] in ont_map and len(x["stem_slp1"]) >= 3
            for x in cl
        )
        has_trin_nvul = any(x["krt_class_str"] == "TRIN_NVUL" for x in cl)
        has_tin_cand = any(x["is_tinanta"] for x in cl)
        has_non_v8_sub = any(not x["is_tinanta"] and x["node_vibhakti"] not in (0, 8) for x in cl)

        best_i = 0
        best_sc = -1e9
        for ci, cn in enumerate(cl):
            sc = 0.0
            if ci == 0:
                sc += 0.1
            if surf in GANAPATHA_AVYS and cn["node_pada_kind"] == 4:
                sc += 8.0

            # WS-3C: Enclitic `mA` (asmad V2.1) vs prohibitive `mA` (AVYAYA, Panini 3.3.175 mANi luN / Lot)
            if surf == "mA":
                is_indicative_needs_v2 = (
                    has_tinanta and not has_prohib_mood_tin and has_sakarmaka_kriya and not has_other_any_v2
                )
                if (has_dvik_or_nic_tin and not has_other_anim_v2) or is_indicative_needs_v2:
                    sc += 10.0 if (cn["stem_slp1"] == "asmad" and cn["node_vibhakti"] == 2) else -4.0
                else:
                    sc += 8.0 if cn["node_pada_kind"] == 4 else -2.0

            # WS-3C & v7.6 Gap 4: Enclitic 8.1.20-23 pronouns (te, me, naH, vaH) V4 vs V6 vs V2 disambiguation
            if surf == "te":
                if (verb_vacs and 3 not in verb_vacs) or (not verb_vacs and has_sg_v1_nom):
                    if cn["stem_slp1"] == "yuzmad" and cn["node_vibhakti"] in (4, 6):
                        sc += 5.5
                        if has_sampradana_main and cn["node_vibhakti"] == 4:
                            sc += 0.8
                    elif cn["stem_slp1"] == "tad":
                        sc -= 5.0
            elif surf in ("me", "naH", "vaH") and cn["stem_slp1"] in ("asmad", "yuzmad"):
                if has_sampradana_main and cn["node_vibhakti"] == 4:
                    sc += 4.2
                elif surf in ("naH", "vaH") and not has_sakarmaka_kriya and cn["node_vibhakti"] == 2:
                    sc -= 3.5

            # WS-3B: Cross-POS -ti Lat 3SG vs SHATRI M/N.7.1 Sati-Saptami (2.3.37)
            if is_sati_ti_tok[ti]:
                if cn["krt_class_str"] == "SHATRI" and cn["node_vibhakti"] == 7 and cn["node_vacana"] == 1:
                    sc += 12.0
                    if cn["node_linga_used"] in v7_mn_sg_lingas_other[ti]:
                        sc += 2.0
                elif cn["is_tinanta"]:
                    sc -= 4.0

            if cn["is_tinanta"]:
                lak_u = str(cn.get("lakara") or "").upper()
                pur_t = cn.get("purusha", 1)
                is_taH_kta_homograph = bool(
                    surf.endswith("taH")
                    and cn["node_vacana"] == 2
                    and has_sg_v1_nom
                    and not has_dual_v1_nom
                    and not has_coord_raw
                    and any(x["krt_class_str"] == "KTA" and x["node_vibhakti"] == 1 and x["node_vacana"] == 1 for x in cl)
                )
                if surf == "asataH" and has_other_non_lut_tin[ti]:
                    sc -= 10.0
                elif is_taH_kta_homograph:
                    # Panini 1.4.101: -taH (aDItaH) with singular V1 nominal & no dual V1 selects KTA M.1.1 over TIN 3DU!
                    sc -= 4.0
                elif has_basic_o1_sub and ci > 0 and pur_t in (2, 3) and lak_u != "LOT" and not (
                    (pur_t == 3 and has_asmad_v1) or (pur_t == 2 and has_yuzmad_v1)
                ):
                    sc -= 4.0
                elif lak_u == "LUT" and has_other_non_lut_tin[ti] and (has_basic_o1_sub or has_trin_nvul):
                    sc -= 3.5
                elif has_basic_in_ont and ci > 0 and has_other_non_lut_tin[ti] and not (lak_u in ("LOT", "VIDHILIN") and pur_t in (1, 2)):
                    sc -= 2.5
                elif lak_u == "LOT" and pur_t == 2 and (not has_other_non_lut_tin[ti] or not has_basic_in_ont):
                    sc += 10.0  # WS-3C & v7.6 Gap 6: Protect Lot 2SG/2PL imperatives (vraja, gacCata, paWata)!
                elif lak_u == "LAT" and pur_t in (2, 3) and not has_other_non_lut_tin[ti] and not has_basic_o1_sub:
                    sc += 10.0  # v7.6 Gap 1: Protect sole-verb LAT 1SG/2SG (manye, jAne, asmi) while never hijacking O1 nouns (rAmaH)!
                else:
                    sc += 8.5
                if has_multi_tin:
                    if pur_t == 3:
                        sc += 2.5 if has_asmad_v1 else -2.5
                    elif pur_t == 2:
                        sc += 2.5 if has_yuzmad_v1 else -2.5
                    elif pur_t == 1 and not has_asmad_v1 and not has_yuzmad_v1:
                        sc += 1.5
            elif cn["krt_class_str"] in ("KTVA_LYAP", "TUMUN", "KTAVATU"):
                sc += 2.5
            elif cn["krt_class_str"] == "TRIN_NVUL":
                # Guard: do NOT let spurious TRIN_NVUL (`pU->pavitrA`, `pusti->pustakam`) beat grounded basic nouns/adjs!
                is_agentive_trin_surf = surf.endswith(("tA", "tAraH", "tAram", "tAraM", "akaH", "akAH"))
                if not has_basic_o1_sub and (not has_basic_in_ont or is_agentive_trin_surf):
                    sc += 3.0
                elif has_basic_in_ont:
                    sc -= 1.5
            elif cn["krt_class_str"] in ("KTA", "SHATRI", "SHANAC", "KRITYA_TAVYAT_ANIYAR_YAT"):
                if cn["krt_class_str"] == "SHATRI" and len(cn["stem_slp1"]) <= 2 and has_basic_o1_sub:
                    pass
                elif cn["krt_class_str"] == "KRITYA_TAVYAT_ANIYAR_YAT" and has_basic_in_ont:
                    sc -= 1.0
                elif (
                    cn["krt_class_str"] == "KTA"
                    and surf.startswith("yukta")
                    and not has_tinanta
                    and has_v3_agent_raw
                ):
                    # WS-3D AMB-30: cAritreRa ca ko yuktaH -> prefer Sakarmaka 07.0007 KTA!
                    sc += 4.0
                elif (
                    cn["krt_class_str"] == "KTA"
                    and not has_tinanta
                    and not has_basic_o1_sub
                    and has_v3_agent_raw
                    and not has_non_neut_v2_raw
                    and (is_dual_voice_3_4_72_kta(cn) or cn["abhihita_str"] == "KARMA")
                ):
                    # WS-5C 3.4.70-72: Verbless passive KTA (`tena PalaM prAptam`, `SizyeRa SAstraM paWitam`)
                    # MUST select V1 agreeing with the passive Karma rather than V2 or static nominal!
                    sc += 5.5 if cn["node_vibhakti"] == 1 else -2.0
                    if cn["node_vibhakti"] == 1:
                        vb_k, vac_k, lg_k = cn["node_vibhakti"], cn["node_vacana"], cn["node_linga_used"]
                        if lg_k == 3 and any(tc != ti for tc in concrete_n_toks.get((vb_k, vac_k), ())):
                            sc += 2.5
                        elif lg_k == 1 and any(tc != ti for tc in concrete_m_toks.get((vb_k, vac_k), ())):
                            sc += 2.5
                        elif lg_k == 2 and any(tc != ti for tc in concrete_f_toks.get((vb_k, vac_k), ())):
                            sc += 2.5
                elif (
                    cn["krt_class_str"] == "KTA"
                    and not has_tinanta
                    and is_dual_voice_3_4_72_kta(cn)
                    and cn["node_vibhakti"] == 1
                    and len(cn["stem_slp1"]) >= 3
                ):
                    # Active 3.4.72 Kta predicate in verbless clause (putreRa saha AgataH pitA, rAmaH vanaM gataH)
                    sc += 5.5
                elif cn["krt_class_str"] == "KTA" and cn["node_vibhakti"] != 7 and (has_basic_in_ont or has_basic_o10_sub):
                    sc -= 1.0
                else:
                    sc += 1.5
                # WS-3B: Non-V7 SHATRI/SHANAC gender agreement (`bAlikA hasantI gfhaM gacCati`: F.1.1 beats N.1.2/2.2!)
                if cn["krt_class_str"] in ("SHATRI", "SHANAC") and cn["node_vibhakti"] != 7:
                    vb_k, vac_k, lg_k = cn["node_vibhakti"], cn["node_vacana"], cn["node_linga_used"]
                    if lg_k == 2 and any(tc != ti for tc in concrete_f_toks.get((vb_k, vac_k), ())):
                        sc += 4.5
                    elif lg_k == 1 and any(tc != ti for tc in concrete_m_toks.get((vb_k, vac_k), ())):
                        sc += 3.0
                    elif lg_k == 3 and any(tc != ti for tc in concrete_n_toks.get((vb_k, vac_k), ())):
                        sc += 3.0
            elif cn["krt_class_str"] == "LYUT_GHAN_KTIN" and has_v6_any_raw and surf.endswith(("anam", "anaM", "aRam", "aRaM")) and cn["node_linga_used"] == 3:
                # v7.6 Gap 4 (Panini 2.3.65/2.3.66): Prefer nominalized krt_lyut (paWanam, Bojanam, gamanam)
                # when a V6 nominal co-occurs in the clause so it governs inner V6 KARMA (+ V3 KARTA)!
                dm_ly = dhatu_meta.get(cn["dhatu_str"]) or {}
                is_tier_a_ly = (dm_ly.get("tier") == "TIER_A_CORE") and int(dm_ly.get("gana") or 1) != 10
                sc += 6.2 if is_tier_a_ly else 4.2
            elif cn["krt_class_str"] in ("OTHER_KRIT", "LYUT_GHAN_KTIN") and has_basic_sub:
                sc -= 0.8
                if cn["krt_class_str"] == "OTHER_KRIT" and surf.endswith("aH") and cn["node_vibhakti"] in (5, 6) and has_basic_in_ont:
                    sc -= 4.0  # WS-3C: Guard ungrounded halanta root-kvip V5/V6 (yukt, hit, samarTi)!
            elif (
                cn["node_pada_kind"] != 4
                and cn["krt_class_str"] in ("<NA>", "NONE_TINANTA")
                and cn["stem_slp1"] in ont_map
                and len(cn["stem_slp1"]) >= 3
            ):
                sc += 2.5
                if cn["node_linga_base"] == 3 and cn["node_linga_used"] == 3:
                    sc += 2.5

            # WS-3C: Never prefer V8 Sambodhana when a valid non-V8 case exists on the same token (guRAH, sat, karma, vayaH)!
            if not cn["is_tinanta"] and cn["node_vibhakti"] == 8 and has_non_v8_sub:
                sc -= 5.0

            # Sati-Saptami (2.3.37 + 7.1.72 M/N syncretism) V7 agreement boosts ONLY non-verbal nominal subjects
            if (
                not cn["is_tinanta"]
                and not cn["is_verbal_kridanta"]
                and cn["node_vibhakti"] == 7
                and any(
                    other_t != ti and pvac == cn["node_vacana"] and _linga_v7_compat(cn["node_linga_used"], plin)
                    for plin, pvac, other_t in v7_part_entries
                )
            ):
                sc += 5.0

            # Pure Paninian surface-case sanity (4.1.2) + v7.1-v7.5 fixes
            if not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and len(surf) >= 3:
                surf_m = (surf[:-1] + "m") if surf.endswith("M") else surf
                vb = cn["node_vibhakti"]
                vac = cn["node_vacana"]
                st_c = cn["stem_slp1"]
                is_trilinga_participle = cn["krt_class_str"] in ("KTA", "KTAVATU", "SHATRI", "SHANAC", "KRITYA_TAVYAT_ANIYAR_YAT")
                is_ungrounded_krit_over_basic = (
                    has_basic_in_ont
                    and cn["krt_class_str"] in ("OTHER_KRIT", "LYUT_GHAN_KTIN", "TRIN_NVUL")
                )
                if surf_m.endswith(("AnAm", "InAm", "UnAm", "fRAm", "RAm", "nAm")) and vb == 6:
                    sc += 3.0
                elif surf_m.endswith("Am") and not st_c.endswith("A") and vb == 6 and vac == 3:
                    sc += 3.5
                elif surf_m.endswith("Am") and not st_c.endswith("A") and vb == 2 and any(x["node_vibhakti"] == 6 and x["node_vacana"] == 3 for x in cl):
                    sc -= 2.0
                elif (
                    surf not in V1_M_PRONOUNS
                    and surf_m.endswith(("am", "Am", "im", "um"))
                    and cn["node_linga_used"] in (1, 2)
                    and cn["node_linga_base"] not in (3, TRI_ID)
                    and not is_trilinga_participle
                    and not is_ungrounded_krit_over_basic
                ):
                    if vb == 2:
                        sc += 3.5
                    elif vb == 1:
                        sc -= 2.5
                elif surf_m.endswith("ayA") and vb == 3 and vac == 1:
                    sc += 3.0
                elif surf_m.endswith(("ena", "eRa", "ABiH", "eBiH")) and vb == 3:
                    sc += 2.5
                elif surf_m.endswith(("Aya", "eByaH")) and vb == 4:
                    sc += 2.5
                elif surf_m.endswith("At") and cn["krt_class_str"] != "SHATRI" and vb == 5:
                    sc += 2.5
                elif surf_m.endswith(("asya", "AnAm", "InAm", "UnAm")) and vb == 6:
                    sc += 2.5
                elif surf_m.endswith(("ezu", "Asu", "izu", "uzu")) and vb == 7:
                    sc += 2.5

                # Panini 1.4.101 & 1.4.105-108 Verb-Number & Purusha Agreement on V1
                if verb_vacs and vb == 1 and not (
                    main_active and has_12p_active and not main_passive and st_c not in ("asmad", "yuzmad")
                ):
                    if vac in verb_vacs:
                        sc += 1.8
                    elif has_v1_agree:
                        sc -= 1.8
                if surf.endswith("e") and has_v7_1 and has_v1_2 and verb_vacs and (2 not in verb_vacs):
                    if vb == 7 and vac == 1:
                        sc += 3.0
                    elif vb == 1 and vac == 2:
                        sc -= 2.0

                # WS-1A: Structural 2.2.24 Bahuvrihi selection (e.g. viSAlanetram m.2.1 agreeing with animate yoDam m.2.1!)
                tail_fl = cn.get("tail_fixed_linga") or ""
                if (
                    tail_fl
                    and cn["node_vritti_flags"][3] > 0.5
                    and vb > 0
                ):
                    tail_fl_id = LINGA_USED_TO_ID.get(tail_fl, 0)
                    has_anim_div_match = any(
                        lg_a != tail_fl_id and (vb, vac) in anim_set
                        for lg_a, anim_set in animate_vibs_by_lg.items()
                    )
                    if has_anim_div_match:
                        if cn["node_linga_used"] in animate_vibs_by_lg and (vb, vac) in animate_vibs_by_lg[cn["node_linga_used"]] and cn["node_linga_used"] != tail_fl_id:
                            sc += 5.0
                        elif cn["node_linga_used"] == tail_fl_id:
                            sc -= 2.0

                # WS-5A: Protect fixed-masculine `-am` nouns (`praSnam M.2.1` under `pfcCyate`) from bogus N.1.1 coercion!
                # NEVER apply to Trilinga participles (`KTA`/`SHATRI`) or ungrounded kridantas overriding basic nouns (`Dana`/`liNga`/`pustaka`)!
                if (
                    cn["node_linga_base"] == 1
                    and surf_m.endswith("am")
                    and not is_trilinga_participle
                    and not is_ungrounded_krit_over_basic
                    and not cn.get("is_structural_bahuvrihi")
                    and not (tail_fl and cn["node_vritti_flags"][3] > 0.5)
                ):
                    if cn["node_linga_used"] == 1 and vb == 2:
                        sc += 2.5
                    elif cn["node_linga_used"] == 3:
                        sc -= 2.5

                # v7.3/v7.5 Paninian Linga Grounding:
                if st_c in ("kim", "tad", "etad", "idam", "yad") and vb == 1 and cn["node_linga_used"] in (1, 2, 3):
                    if any(tc != ti for tc in v1_other_lg_vac.get((cn["node_linga_used"], vac), ())):
                        sc += 3.0
                if cn["node_ont_mh"][O1_ID] > 0.5:
                    if cn["node_linga_used"] == 1:
                        sc += 2.0
                    elif cn["node_linga_used"] == 3:
                        sc -= 2.0
                # WS-4A: Trilinga / O10 adjectives agree in gender (M vs N vs F) strictly at the SAME (vib, vac)!
                elif (
                    cn["node_linga_base"] == TRI_ID
                    or is_superlative_adj_node(cn)
                    or st_c in TRILINGA_ADJ_STEMS
                    or cn["node_ont_mh"][O10_ID] > 0.5
                    or bool(cn.get("is_compound_qualifier"))
                ):
                    has_m_same = any(x["node_linga_used"] == 1 and x["node_vibhakti"] == vb and x["node_vacana"] == vac for x in cl)
                    has_n_same = any(x["node_linga_used"] == 3 and x["node_vibhakti"] == vb and x["node_vacana"] == vac for x in cl)
                    if has_m_same and has_n_same:
                        in_m = any(tc != ti for tc in concrete_m_toks.get((vb, vac), ()))
                        in_n = any(tc != ti for tc in concrete_n_toks.get((vb, vac), ()))
                        if in_m and not in_n:
                            sc += 3.2 if cn["node_linga_used"] == 1 else -1.8
                        elif in_n and not in_m:
                            sc += 3.2 if cn["node_linga_used"] == 3 else -1.8

            # Neuter V1/V2 syncretism disambiguation (Panini 2.3.46 / 3.4.69 / 1.4.105-108 + Bhave INV-11 + v7.6 Gap 1!)
            # v7.6 Gap 1: On Trilinga / Sarvanama tokens having BOTH M.2.1 and N.2.1 on the same stem,
            # NEVER let the intra-Neuter V1-vs-V2 tie-breaker inflate N.2.1 above M.2.1! Penalize N.1.1 instead.
            if (
                cn["node_linga_used"] == 3
                and cn["node_linga_base"] not in (1, 2)
                and cn["node_vibhakti"] in (1, 2)
                and not (cl[0]["is_tinanta"] or (has_tin_cand and cn["krt_class_str"] in ("SHATRI", "OTHER_KRIT")))
                and not (surf.endswith("e") and has_v7_1 and has_v1_2 and verb_vacs and (2 not in verb_vacs))
            ):
                has_v1 = any(x["node_vibhakti"] == 1 for x in cl)
                has_v2 = any(x["node_vibhakti"] == 2 for x in cl)
                has_m_v2_same_stem = any(
                    x["node_linga_used"] == 1 and x["node_vibhakti"] == 2 and x["node_vacana"] == cn["node_vacana"]
                    and x["stem_slp1"] == cn["stem_slp1"]
                    for x in cl
                )
                is_tri_or_sarv = bool(
                    cn["node_linga_base"] == TRI_ID
                    or cn["stem_slp1"] in TRILINGA_ADJ_STEMS
                    or cn["node_ont_mh"][O10_ID] > 0.5
                    or cn["node_ont_mh"][ONTOLOGY_TO_ID["O14_NUMBER_MEASURE"]] > 0.5
                )
                if has_v1 and has_v2:
                    is_neut_adv = bool(
                        cn["node_ont_mh"][O10_ID] > 0.5
                        or cn["stem_slp1"] in TRILINGA_ADJ_STEMS
                        or cn["node_linga_base"] == TRI_ID
                    )
                    prefer_v2_bonus = 0.0 if (has_m_v2_same_stem and is_tri_or_sarv) else None
                    if main_bhave and not main_active and is_neut_adv:
                        sc += (prefer_v2_bonus if prefer_v2_bonus is not None else 4.5) if cn["node_vibhakti"] == 2 else -4.5
                    elif (
                        (main_passive and not main_bhave and not main_active and not has_non_neuter_v1)
                        or (not main_bhave and not has_non_neuter_v1 and (has_akarmaka_main or has_rucyartha_main) and not has_12p_active)
                        or (not main_bhave and has_akarmaka_main and not has_sakarmaka_kriya and not is_neut_adv and not has_12p_active)
                    ):
                        sc += 4.0 if cn["node_vibhakti"] == 1 else -2.0
                    elif main_passive and has_dvik_or_nic_tin and has_non_neuter_v1:
                        # WS-5A (Panini 1.4.51): Karmani passive Dvikarmaka (`rAjA yAcakena vasu yAcyate`):
                        # non-neuter V1 (`rAjA`) fills Abhihita Karma, so neuter `vasu` takes V2 Anukta Karma!
                        sc += (prefer_v2_bonus if prefer_v2_bonus is not None else 3.5) if cn["node_vibhakti"] == 2 else -3.5
                    elif main_active and (has_non_neuter_v1 or has_12p_active):
                        sc += (prefer_v2_bonus if prefer_v2_bonus is not None else 3.5) if cn["node_vibhakti"] == 2 else -3.5
                    elif main_active and not has_non_neuter_v1 and not has_12p_active and n_neuter_v12_toks == 1:
                        sc += 3.0 if cn["node_vibhakti"] == 1 else -1.5
            if sc > best_sc:
                best_sc = sc
                best_i = ci
        chosen_nd = dict(cl[best_i])
        # WS-5C 3.4.70-72 Dual-Voice Kta: flip transitive 3.4.72 Kta to passive KARMA-abhihita with overt V3 agent!
        if (
            not has_tinanta
            and chosen_nd["krt_class_str"] == "KTA"
            and is_dual_voice_3_4_72_kta(chosen_nd)
            and has_v3_agent_raw
            and not has_non_neut_v2_raw
        ):
            chosen_nd["abhihita_str"] = "KARMA"
            chosen_nd["node_abhihita_id"] = int(ABHIHITA_TO_ID["KARMA"])
        sel_idx[ti] = best_i
        sel_nodes.append(chosen_nd)
    return sel_idx, sel_nodes


def _find_v56_shadow_alternates(
    rec: dict,
    sel_idx: List[int],
    sel_nodes: List[dict],
    d_vocab,
    p_vocab,
    ont_map,
    dhatu_meta,
) -> Dict[int, Tuple[int, dict]]:
    """
    v7.4/v7.5/v7.6 Unified Shadow Syncretism Detector (position-free!):
      1. V5 <-> V6 syncretism (guroH, kaveH, rAjYaH, nadyAH, muneH, pituH, mAtuH, devyAH, asataH)
      2. WS-5C: V4 <-> V5 plural `-ByaH / -eByaH` syncretism (vfkzeByaH, SizyeByaH, grAmeByaH)
      3. WS-3C: V4 <-> V6 enclitic pronoun syncretism (te, me, naH, vaH)
      4. v7.6 Gap 1: M.2.1 <-> N.2.1 multi-gender shadow syncretism on Trilinga / Sarvanama `-am`
         modifiers (`ekam`, `sarvam`, `kevalam`, `param`, `priyam`, `uttamam`, etc.) whenever a clause
         contains BOTH a non-neuter V2.SG head (`mAm`, `tvAm`, `tam`, `naram`) AND a neuter V2.SG head
         (`SaraRam`, `mitram`, `sTAnam`)!
    Returns `{orig_tok_idx: (alt_cand_idx, alt_featurized_node)}` so Pass 1 scores BOTH readings jointly!
    """
    alt_map: Dict[int, Tuple[int, dict]] = {}
    toks = rec["tokens"]
    TRI_ID_SH = LINGA_BASE_TO_ID["TRI"]
    O10_ID_SH = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
    O14_ID_SH = ONTOLOGY_TO_ID["O14_NUMBER_MEASURE"]

    v2sg_m_heads = {
        ti for ti, sn in enumerate(sel_nodes)
        if not sn["is_tinanta"] and sn["node_pada_kind"] != 4
        and sn["node_vibhakti"] == 2 and sn["node_vacana"] == 1 and sn["node_linga_used"] == 1
    }
    v2sg_n_heads = {
        ti for ti, sn in enumerate(sel_nodes)
        if not sn["is_tinanta"] and sn["node_pada_kind"] != 4
        and sn["node_vibhakti"] == 2 and sn["node_vacana"] == 1 and sn["node_linga_used"] == 3
    }

    for ti, tok in enumerate(toks):
        sn = sel_nodes[ti]
        if sn["is_tinanta"] or sn["node_pada_kind"] == 4:
            continue
        svb = sn["node_vibhakti"]
        surf = tok.get("surface_slp1", "")
        cands = tok.get("candidates") or []
        if len(cands) < 2:
            continue

        # Rule 4 (v7.6 Gap 1): Multi-gender M.2.1 <-> N.2.1 shadow for Trilinga/Sarvanama V2.SG modifiers
        surf_m = (surf[:-1] + "m") if surf.endswith("M") else surf
        if (
            svb == 2
            and sn["node_vacana"] == 1
            and sn["node_linga_used"] in (1, 3)
            and surf_m.endswith("am")
            and (
                sn["node_linga_base"] == TRI_ID_SH
                or sn["stem_slp1"] in TRILINGA_ADJ_STEMS
                or sn["node_ont_mh"][O10_ID_SH] > 0.5
                or sn["node_ont_mh"][O14_ID_SH] > 0.5
            )
            and any(h != ti for h in v2sg_m_heads)
            and any(h != ti for h in v2sg_n_heads)
        ):
            target_lg = 3 if sn["node_linga_used"] == 1 else 1
            for ci, c in enumerate(cands):
                if ci == sel_idx[ti] or c.get("pada_kind") == "TINANTA":
                    continue
                cn = featurize_v7_node(tok, c, d_vocab, p_vocab, ont_map, dhatu_meta)
                if (
                    cn["node_vibhakti"] == 2
                    and cn["node_vacana"] == 1
                    and cn["node_linga_used"] == target_lg
                    and cn["stem_slp1"] == sn["stem_slp1"]
                ):
                    alt_map[ti] = (ci, cn)
                    break
            if ti in alt_map:
                continue

        target_vbs: Tuple[int, ...] = ()
        if svb in (5, 6):
            target_vbs = (6,) if svb == 5 else (5,)
            if svb == 5 and surf.endswith("ByaH"):
                target_vbs = (4, 6)
            elif svb == 6 and sn["stem_slp1"] in ("asmad", "yuzmad") and surf in ("te", "me", "naH", "vaH"):
                target_vbs = (4,)
        elif svb == 4:
            if surf.endswith("ByaH"):
                target_vbs = (5,)
            elif sn["stem_slp1"] in ("asmad", "yuzmad") and surf in ("te", "me", "naH", "vaH"):
                target_vbs = (6,)
        elif svb == 2 and sn["stem_slp1"] in ("asmad", "yuzmad") and surf in ("naH", "vaH"):
            target_vbs = (4, 6)
        if not target_vbs:
            continue
        best_alt = None
        for target_vb in target_vbs:
            for ci, c in enumerate(cands):
                if ci == sel_idx[ti] or c.get("pada_kind") == "TINANTA":
                    continue
                cn = featurize_v7_node(tok, c, d_vocab, p_vocab, ont_map, dhatu_meta)
                if (
                    cn["node_vibhakti"] == target_vb
                    and cn["node_vacana"] == sn["node_vacana"]
                    and cn["stem_slp1"] == sn["stem_slp1"]
                ):
                    if cn["node_linga_used"] == sn["node_linga_used"]:
                        best_alt = (ci, cn)
                        break
                    if best_alt is None:
                        best_alt = (ci, cn)
            if best_alt is not None:
                break
        if best_alt is not None:
            alt_map[ti] = best_alt
    return alt_map


class PaniniGraphV7Runner:
    """Unified PyTorch / ONNXRuntime runner for PaniniGraph v7 + Deterministic Global Solver."""
    def __init__(
        self,
        d_vocab: Dict[str, int],
        p_vocab: Dict[str, int],
        ont_map: Dict[str, List[int]],
        dhatu_meta: Dict[str, dict],
        model: Optional[PaniniGraphV7] = None,
        onnx_path: Optional[str] = None,
        device: str = "cpu",
        lambda_h3: float = 0.85,
    ):
        self.d_vocab = d_vocab
        self.p_vocab = p_vocab
        self.ont_map = ont_map
        self.dhatu_meta = dhatu_meta
        self.device = torch.device(device)
        self.lambda_h3 = float(lambda_h3)
        self.model = model
        self.sess = None
        if model is not None:
            self.model.to(self.device).eval()
        elif onnx_path is not None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        else:
            raise ValueError("Provide either model or onnx_path!")

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, d_vocab, p_vocab, ont_map, dhatu_meta, device: str = "cpu", lambda_h3: float = 0.85):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = PaniniGraphV7()
        model.load_state_dict(ck["model"])
        return cls(d_vocab, p_vocab, ont_map, dhatu_meta, model=model, device=device, lambda_h3=lambda_h3)

    @classmethod
    def from_onnx(cls, onnx_path: str, d_vocab, p_vocab, ont_map, dhatu_meta, lambda_h3: float = 0.85):
        return cls(d_vocab, p_vocab, ont_map, dhatu_meta, onnx_path=onnx_path, lambda_h3=lambda_h3)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "CodeIsAbstract/PaniniGraph-70M",
        backend: str = "onnx_int8",
        revision: str = "v7.6",
        lambda_h3: float = 0.85,
        cache_dir: Optional[str] = None,
    ):
        """Loads PaniniGraph v7 directly from Hugging Face Hub with all required vocabs & metadata."""
        from huggingface_hub import hf_hub_download

        onnx_map = {
            "onnx_int8": "paninigraph_v7_yogyata_int8.onnx",
            "onnx_web_int8": "paninigraph_v7_yogyata_web_int8.onnx",
            "onnx_fp32": "paninigraph_v7_yogyata_fp32.onnx",
        }
        if backend not in onnx_map:
            raise ValueError(f"Unsupported backend={backend!r}; choose from {sorted(onnx_map)}")

        dl = lambda fn: hf_hub_download(repo_id=repo_id, filename=fn, revision=revision, cache_dir=cache_dir)
        onnx_p = dl(onnx_map[backend])
        d_vocab = json.loads(Path(dl("dhatu_vocab.json")).read_text(encoding="utf-8"))
        p_vocab = json.loads(Path(dl("prat_vocab.json")).read_text(encoding="utf-8"))
        ont_map = json.loads(Path(dl("amarakosha_ontology.json")).read_text(encoding="utf-8"))
        try:
            dhatu_meta = json.loads(Path(dl("v7_dhatu_meta.json")).read_text(encoding="utf-8"))
        except Exception:
            dhatu_meta = {}
        try:
            register_kosha_fixed_linga(Path(dl("v7_kosha_fixed_linga.json")))
        except Exception:
            pass
        return cls.from_onnx(onnx_p, d_vocab, p_vocab, ont_map, dhatu_meta, lambda_h3=lambda_h3)

    def _run_neural(
        self,
        node_tensors: Dict[str, torch.Tensor],
        h1_k: List[int], h1_a: List[int], h1_r: List[int],
        h2_h: List[int], h2_m: List[int], h2_fl: List[np.ndarray],
        h3_k: np.ndarray, h3_a: np.ndarray, h3_r: np.ndarray, h3_sm: np.ndarray, h3_cm: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single clean invocation of PaniniGraphV7 (PyTorch or ORT ONNX)."""
        # Guarantee non-empty dynamic dimensions (>= 1)
        p1_empty = (len(h1_k) == 0)
        p2_empty = (len(h2_h) == 0)
        if p1_empty:
            h1_k, h1_a, h1_r = [0], [0], [0]
        if p2_empty:
            h2_h, h2_m, h2_fl = [0], [0], [np.zeros(8, dtype=np.float32)]

        if self.sess is not None:
            feed = {k: v.cpu().numpy() for k, v in node_tensors.items()}
            feed["h1_kriya_idx"] = np.array(h1_k, dtype=np.int64)
            feed["h1_arg_idx"] = np.array(h1_a, dtype=np.int64)
            feed["h1_role_id"] = np.array(h1_r, dtype=np.int64)
            feed["h2_head_idx"] = np.array(h2_h, dtype=np.int64)
            feed["h2_mod_idx"] = np.array(h2_m, dtype=np.int64)
            feed["h2_compat_flags"] = np.stack(h2_fl).astype(np.float32)
            feed["h3_kriya_idx"] = h3_k.astype(np.int64)
            feed["h3_arg_idx"] = h3_a.astype(np.int64)
            feed["h3_role_id"] = h3_r.astype(np.int64)
            feed["h3_slot_mask"] = h3_sm.astype(bool)
            feed["h3_clause_mask"] = h3_cm.astype(bool)
            outs = self.sess.run(V7_ONNX_OUTPUT_NAMES[:5], feed)
            return tuple(np.asarray(x, dtype=np.float32) for x in outs)

        with torch.no_grad():
            nt = {k: v.to(self.device) for k, v in node_tensors.items()}
            outs = self.model(
                nt["node_pada_kind"], nt["node_dhatu_id"], nt["node_upasarga_ids"],
                nt["node_sanadi_id"], nt["node_karmakatva_id"], nt["node_abhihita_id"],
                nt["node_krt_class_id"], nt["node_prat_id"], nt["node_compound_tail_id"],
                nt["node_char_ids"], nt["node_ont_mh"], nt["node_vritti_flags"],
                nt["node_linga_base"], nt["node_linga_used"], nt["node_vibhakti"],
                nt["node_vacana"], nt["kriya_mask"],
                torch.tensor(h1_k, dtype=torch.long, device=self.device),
                torch.tensor(h1_a, dtype=torch.long, device=self.device),
                torch.tensor(h1_r, dtype=torch.long, device=self.device),
                torch.tensor(h2_h, dtype=torch.long, device=self.device),
                torch.tensor(h2_m, dtype=torch.long, device=self.device),
                torch.tensor(np.stack(h2_fl), dtype=torch.float32, device=self.device),
                torch.tensor(h3_k, dtype=torch.long, device=self.device),
                torch.tensor(h3_a, dtype=torch.long, device=self.device),
                torch.tensor(h3_r, dtype=torch.long, device=self.device),
                torch.tensor(h3_sm, dtype=torch.bool, device=self.device),
                torch.tensor(h3_cm, dtype=torch.bool, device=self.device),
            )
            return tuple(x.float().cpu().numpy() for x in outs[:5])

    @staticmethod
    def _slice_vakya_record(rec: dict, start: int, end: int) -> dict:
        toks = rec["tokens"][start:end]
        sub_toks = []
        for idx_new, t in enumerate(toks):
            tc = dict(t)
            tc["index"] = idx_new
            sub_toks.append(tc)
        return {
            "meta": dict(rec.get("meta") or {}),
            "text_slp1": " ".join(t.get("surface_slp1", "") for t in sub_toks),
            "tokens": sub_toks,
        }

    @staticmethod
    def _merge_clause_outputs(rec: dict, parts: List[Tuple[int, dict]], emit_dag_in_edges: bool, used_h3_split: bool = False) -> dict:
        toks = rec["tokens"]
        sel_cands = [0] * len(toks)
        primary_edges: List[dict] = []
        shared_edges: List[dict] = []
        adh_list: List[dict] = []
        h1_cnt = h2_cnt = 0
        used_h3 = bool(used_h3_split)
        dag_acyclic = True
        virtual_nodes: List[dict] = []
        subclause_kriya_indices: List[int] = []

        def _remap_edge(e: dict, offset: int) -> dict:
            ec = dict(e)
            if isinstance(ec["src"], int):
                ec["src"] = ec["src"] + offset
            if isinstance(ec["dst"], int):
                ec["dst"] = ec["dst"] + offset
            return ec

        for off, out in parts:
            sc_part = out.get("selected_cand_indices") or []
            for j, cidx in enumerate(sc_part):
                if 0 <= off + j < len(sel_cands):
                    sel_cands[off + j] = cidx
            for e in out.get("primary_edges", []):
                primary_edges.append(_remap_edge(e, off))
            for e in out.get("shared_edges", []):
                shared_edges.append(_remap_edge(e, off))
            for a in out.get("adhyahara_predictions", []):
                ac = dict(a)
                if isinstance(ac.get("token_index"), int):
                    ac["token_index"] = int(ac["token_index"]) + off
                adh_list.append(ac)
            for vn in out.get("virtual_nodes", []):
                virtual_nodes.append(dict(vn))
            vm = out.get("v7_meta") or {}
            h1_cnt += int(vm.get("h1_pairs_scored", 0))
            h2_cnt += int(vm.get("h2_pairs_scored", 0))
            used_h3 = used_h3 or bool(vm.get("used_h3_reranker", False))
            dag_acyclic = dag_acyclic and bool(vm.get("dag_is_acyclic", True))
            for sk in vm.get("subclause_kriya_indices") or []:
                if isinstance(sk, int):
                    subclause_kriya_indices.append(sk + off)

        primary_edges.sort(key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))
        shared_edges.sort(key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))
        dag_edges = sorted(primary_edges + shared_edges, key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))
        edges = dag_edges if emit_dag_in_edges else primary_edges
        res = {
            "edges": edges,
            "primary_edges": primary_edges,
            "shared_edges": shared_edges,
            "dag_edges": dag_edges,
            "selected_cand_indices": sel_cands,
            "adhyahara_predictions": adh_list,
            "v7_meta": {
                "h1_pairs_scored": h1_cnt,
                "h2_pairs_scored": h2_cnt,
                "used_h3_reranker": used_h3,
                "shared_dag_edges_added": len(shared_edges),
                "dag_is_acyclic": dag_acyclic,
                "multiclause_scoped": True,
                "clause_count": len(parts),
            },
        }
        if virtual_nodes:
            res["virtual_nodes"] = virtual_nodes
        if subclause_kriya_indices:
            res["v7_meta"]["subclause_kriya_indices"] = sorted(set(subclause_kriya_indices))
        return res

    @staticmethod
    def _make_virtual_asti_token(vacana: int = 1, purusha: int = 1) -> dict:
        """Synthetic nitya_adhyahara [asti]/[staH]/[santi]/[asi]/[asmi] token for verbless clause scoring."""
        v_int = int(vacana) if vacana in (1, 2, 3) else 1
        p_int = int(purusha) if purusha in (1, 2, 3) else 1
        surf_map = {
            (1, 1): "[asti]", (1, 2): "[staH]", (1, 3): "[santi]",
            (2, 1): "[asi]", (2, 2): "[sTaH]", (2, 3): "[sTa]",
            (3, 1): "[asmi]", (3, 2): "[svaH]", (3, 3): "[smaH]",
        }
        surf = surf_map.get((p_int, v_int), "[asti]")
        return {
            "surface_slp1": surf,
            "candidates": [{
                "pada_kind": "TINANTA",
                "tinanta": {
                    "dhatu_id": "DHATU:02.0060",
                    "root_slp1": "as",
                    "lakara": "Lat",
                    "purusha": p_int,
                    "vacana": v_int,
                    "abhihita_slot": "KARTA",
                    "karmakatva": "AKARMAKA",
                    "upasargas_slp1": [],
                    "sanadi_chain": [],
                },
            }],
        }

    def _try_multiclause_scoped_parse(self, rec: dict, mode: str, emit_dag_in_edges: bool) -> Optional[dict]:
        """
        v7.4 ISSUE-0003 + v7.5 WS-3D + v7.6 Principled Multi-Clause, Verbless Copula & Anushanga Scoping.
        HARD INVARIANT: 100% INACTIVE for ANY standard single-finite-clause sentence (including 1 finite
        + N non-finite ktvA/lyap/tumun/Satf/Sati-Saptami kriyas, OR coordinated ca/vA verbs!),
        preserving exact 0.00% single-clause permutation drop!
        """
        toks = rec["tokens"]
        T = len(toks)
        if T < 2 or mode == "raw":
            return None

        _, raw_nodes = _select_best_morph_candidates(
            rec, self.d_vocab, self.p_vocab, self.ont_map, self.dhatu_meta,
        )
        tinantas_orig = [ti for ti, n in enumerate(raw_nodes) if n["is_tinanta"]]
        stems_orig = [n["stem_slp1"] for n in raw_nodes]
        has_coord_orig = any(
            (n["node_pada_kind"] == 4 or n["node_vibhakti"] == 0) and n["stem_slp1"] in COORD_PARTICLES
            for n in raw_nodes
        )
        has_iti_orig = any(
            (n["node_pada_kind"] == 4 or n["node_vibhakti"] == 0) and n["stem_slp1"] == "iti"
            for n in raw_nodes
        )
        has_nonfin_sub_orig = any(
            n["krt_class_str"] in ("KTVA_LYAP", "TUMUN")
            or (n["krt_class_str"] in ("KTA", "SHATRI", "SHANAC") and n["node_vibhakti"] == 7)
            for n in raw_nodes
        )

        # Case A: Explicit paired correlative clause markers WITH >= 2 finite TINANTA verbs
        # Strictly preserves permutation invariance (0 PermViol on Family I): only splits if
        # global single-clause parse leaves a finite verb without KARTA AND markers are canonical!
        CORREL_PAIRS = (
            ("yadi", "tarhi"), ("yadA", "tadA"), ("yatra", "tatra"),
            ("yaTA", "taTA"), ("yAvat", "tAvat"), ("yataH", "tataH"),
        )
        if len(tinantas_orig) >= 2:
            for m1, m2 in CORREL_PAIRS:
                idx1 = [i for i, s in enumerate(stems_orig) if s == m1]
                idx2 = [i for i, s in enumerate(stems_orig) if s == m2]
                if idx1 and idx2 and idx1[0] < idx2[0]:
                    # Canonical split right before m2 (idx2[0]) or, if m2 follows a fronted subject, after first finite verb
                    cand_sps = [idx2[0]]
                    v_lefts = [v for v in tinantas_orig if v < idx2[0]]
                    if v_lefts and (v_lefts[-1] + 1) < idx2[0]:
                        cand_sps.append(v_lefts[-1] + 1)
                    valid_sps = [
                        sp for sp in cand_sps
                        if sp >= 2 and (T - sp) >= 2
                        and any(v < sp for v in tinantas_orig)
                        and any(v >= sp for v in tinantas_orig)
                    ]
                    if valid_sps:
                        g_out, _ = self._parse_single_clause(rec, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                        tin_set = set(tinantas_orig)
                        kartas_found = {
                            e["src"] for e in g_out.get("primary_edges", [])
                            if e.get("src") in tin_set and e.get("label") in ("KARTA", "PRAYOJAKA_KARTA")
                        }
                        if len(kartas_found) == len(tin_set):
                            return g_out
                        best_cor = None
                        for sp in valid_sps:
                            o1, sc1 = self._parse_single_clause(self._slice_vakya_record(rec, 0, sp), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                            o2, sc2 = self._parse_single_clause(self._slice_vakya_record(rec, sp, T), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                            if best_cor is None or (sc1 + sc2) > best_cor[0]:
                                best_cor = (sc1 + sc2, sp, o1, o2)
                        if best_cor is not None:
                            _, sp, o1, o2 = best_cor
                            return self._merge_clause_outputs(rec, [(0, o1), (sp, o2)], emit_dag_in_edges=emit_dag_in_edges)

        # Case B (v7.5 WS-3D): 1-Vakya Complex Graph (`Mahavakya`) DP Scoping for K >= 2 Parallel
        # Interrogative Clauses (Valmiki Ramayana 1.1.3 & Chanakya Niti `alasasya kutaH vidyA ...`).
        # Works with or without `ca` and even on adjacent markers (`... vidvAn kaH | kaH samarTaH ca ...`),
        # while keeping Vipsa (`kaH kaH paRqitaH`) intact via the non-interrogative V1 requirement!
        INTERROG_MARKERS = {"kutaH", "kutra", "kadA", "kim", "kaH", "kA"}
        APADADI_ENCLITICS = {"ca", "vA", "tu", "hi", "nu", "eva", "api"}
        if len(tinantas_orig) == 0 and T >= 4:
            pos_by_q: Dict[Any, List[int]] = defaultdict(list)
            for i, nd in enumerate(raw_nodes):
                st = nd["stem_slp1"]
                if st in INTERROG_MARKERS:
                    q_key = ("kim", nd["node_vibhakti"]) if st == "kim" else st
                    pos_by_q[q_key].append(i)

            # Pick the repeated interrogative series with maximum count K >= 2
            q_candidates = [q_pos for q_pos in pos_by_q.values() if len(q_pos) >= 2]
            if q_candidates:
                q_pos = max(q_candidates, key=lambda lst: (len(lst), -lst[0]))
                K = len(q_pos)
                q_set = set(q_pos)

                def _slice_has_overt_pred(lo: int, hi: int) -> List[int]:
                    return [
                        j for j in range(lo, hi)
                        if raw_nodes[j]["is_tinanta"]
                        or (raw_nodes[j]["krt_class_str"] in ("KTA", "KTAVATU", "KRITYA_TAVYAT_ANIYAR_YAT") and raw_nodes[j]["node_vibhakti"] == 1)
                    ]

                def _is_valid_q_slice(lo: int, hi: int, qi: int) -> bool:
                    if not (lo <= qi < hi) or (hi - lo) < 2:
                        return False
                    # Condition (3): Apadadi Wackernagel law — never start a sub-clause with an enclitic
                    if lo > 0 and raw_nodes[lo]["stem_slp1"] in APADADI_ENCLITICS:
                        return False
                    # Condition (2): Must contain >= 1 non-interrogative V1 nominal/participle (protects Vipsa!)
                    has_non_q_v1 = any(
                        j != qi and j not in q_set and raw_nodes[j]["node_vibhakti"] == 1
                        for j in range(lo, hi)
                    )
                    return has_non_q_v1

                def _infer_slice_vacana(lo: int, hi: int) -> int:
                    v1_vacs = [
                        int(raw_nodes[j]["node_vacana"])
                        for j in range(lo, hi)
                        if raw_nodes[j]["node_vibhakti"] == 1 and raw_nodes[j]["node_vacana"] in (1, 2, 3)
                    ]
                    if not v1_vacs:
                        return 1
                    # Majority / unanimous vacana among V1 nominals in the sub-clause (respects 1.4.101!)
                    return max((1, 2, 3), key=lambda v: (v1_vacs.count(v), -v))

                slice_cache: Dict[Tuple[int, int], Tuple[dict, float, bool, Optional[int], int]] = {}

                def _eval_q_slice(lo: int, hi: int) -> Tuple[dict, float, bool, Optional[int], int]:
                    key = (lo, hi)
                    if key in slice_cache:
                        return slice_cache[key]
                    overt_preds = _slice_has_overt_pred(lo, hi)
                    sub_rec = self._slice_vakya_record(rec, lo, hi)
                    if overt_preds:
                        out_s, sc_s = self._parse_single_clause(sub_rec, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                        # Natural Sanskrit clause-end tie-break: overt verbal predicate closes its sub-clause
                        # rather than absorbing a clause-initial oblique of the following `kaH` clause
                        pred_last = max(overt_preds)
                        if pred_last == hi - 1:
                            sc_s += 1.2
                        elif hi < T and pred_last < hi - 1:
                            # Check if trailing token(s) after overt predicate are obliques (V3..V7)
                            if any(raw_nodes[j]["node_vibhakti"] in (3, 4, 5, 6, 7) for j in range(pred_last + 1, hi)):
                                sc_s -= 1.5
                        res_s = (out_s, float(sc_s), False, overt_preds[0] - lo, 1)
                    else:
                        # Verbless sub-clause -> parse with synthetic virtual [asti]/[staH]/[santi] matching V1 vacana!
                        s_vac = _infer_slice_vacana(lo, hi)
                        sub_rec_v = dict(sub_rec)
                        sub_rec_v["tokens"] = list(sub_rec["tokens"]) + [self._make_virtual_asti_token(s_vac)]
                        out_s, sc_s = self._parse_single_clause(sub_rec_v, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                        res_s = (out_s, float(sc_s), True, hi - lo, s_vac)
                    slice_cache[key] = res_s
                    return res_s

                # Exact DP over K slices: dp[m][end_pos] = (best_total_score, prev_start_pos)
                dp: List[Dict[int, Tuple[float, int]]] = [{} for _ in range(K)]
                # First slice m=0 starts at lo=0, ends at hi in [q_pos[0]+1 .. q_pos[1]]
                for hi in range(q_pos[0] + 1, q_pos[1] + 1):
                    if _is_valid_q_slice(0, hi, q_pos[0]):
                        _, sc_0, _, _, _ = _eval_q_slice(0, hi)
                        dp[0][hi] = (sc_0, 0)

                for m in range(1, K):
                    hi_lo = q_pos[m] + 1
                    hi_hi = T if m == K - 1 else q_pos[m + 1]
                    if m == K - 1:
                        hi_range = [T]
                    else:
                        hi_range = list(range(hi_lo, hi_hi + 1))
                    for lo, (prev_sc, _) in dp[m - 1].items():
                        if lo > q_pos[m]:
                            continue
                        for hi in hi_range:
                            if not _is_valid_q_slice(lo, hi, q_pos[m]):
                                continue
                            _, sc_m, _, _, _ = _eval_q_slice(lo, hi)
                            tot = prev_sc + sc_m
                            if hi not in dp[m] or tot > dp[m][hi][0]:
                                dp[m][hi] = (tot, lo)

                if T in dp[K - 1]:
                    # Backtrack optimal K-clause partition
                    bounds: List[Tuple[int, int]] = []
                    cur_hi = T
                    for m in range(K - 1, -1, -1):
                        _, cur_lo = dp[m][cur_hi]
                        bounds.append((cur_lo, cur_hi))
                        cur_hi = cur_lo
                    bounds.reverse()

                    # Assemble unified 1-vakya Mahavakya complex graph:
                    # - Overt predicates in clauses m < K become kriya.sub { clause: sub }
                    # - Verbless clauses synthesize virtual: nitya_adhyahara [asti]/[staH]/[santi]
                    #   (kriya.sub { clause: sub } for m < K, kriya.primary for m == K)
                    # - Final clause root k_K links k_K -[SAMUCCAYA]-> k_1..k_{K-1}!
                    merged_parts: List[Tuple[int, dict]] = []
                    clause_root_ids: List[Any] = []
                    virt_k_counter = 1
                    _vac_str_map = {1: "sg", 2: "du", 3: "pl"}
                    _vac_surf_map = {1: "[asti]", 2: "[staH]", 3: "[santi]"}

                    # First pass: assemble clauses with unique virtual IDs
                    for m, (lo, hi) in enumerate(bounds):
                        out_raw, _, is_virt, local_root, s_vac = _eval_q_slice(lo, hi)
                        L = hi - lo
                        out_c = dict(out_raw)
                        if is_virt:
                            vid = f"vk_asti_{m + 1}"
                            virt_k_counter += 1
                            vkind = "kriya.primary" if m == K - 1 else "kriya.sub"
                            v_surf = _vac_surf_map.get(s_vac, "[asti]")
                            vn_entry = {
                                "id": vid,
                                "kind": vkind,
                                "dhatu": "02.0060",
                                "root": "as",
                                "manifest": "tin_kartari",
                                "lakara": "Lat",
                                "purusha": "prathama",
                                "vacana": _vac_str_map.get(s_vac, "sg"),
                                "surface": v_surf,
                                "virtual": "nitya_adhyahara",
                            }
                            if vkind == "kriya.sub":
                                vn_entry["clause"] = "sub"

                            def _remap_virt_edges(elist: List[dict], v_local: int, v_id: str, vsf: str) -> List[dict]:
                                new_e = []
                                for e in elist:
                                    ec = dict(e)
                                    if ec["src"] == v_local:
                                        ec["src"] = v_id
                                        ec["src_surface_slp1"] = vsf
                                    if ec["dst"] == v_local:
                                        ec["dst"] = v_id
                                        ec["dst_surface_slp1"] = vsf
                                    new_e.append(ec)
                                return new_e

                            out_c["primary_edges"] = _remap_virt_edges(out_raw.get("primary_edges", []), L, vid, v_surf)
                            out_c["shared_edges"] = _remap_virt_edges(out_raw.get("shared_edges", []), L, vid, v_surf)
                            out_c["selected_cand_indices"] = list((out_raw.get("selected_cand_indices") or [])[:L])
                            out_c["adhyahara_predictions"] = [
                                a for a in out_raw.get("adhyahara_predictions", [])
                                if isinstance(a.get("token_index"), int) and a["token_index"] < L
                            ]
                            out_c["virtual_nodes"] = [vn_entry]
                            clause_root_ids.append(vid)
                        else:
                            global_root = lo + int(local_root or 0)
                            if m < K - 1:
                                vm_c = dict(out_raw.get("v7_meta") or {})
                                vm_c["subclause_kriya_indices"] = [int(local_root or 0)]
                                out_c["v7_meta"] = vm_c
                            clause_root_ids.append(global_root)
                        merged_parts.append((lo, out_c))

                    merged = self._merge_clause_outputs(rec, merged_parts, emit_dag_in_edges=emit_dag_in_edges)

                    # Add Mahavakya inter-clause coordination edges: k_K -[SAMUCCAYA]-> k_1..k_{K-1}
                    if len(clause_root_ids) >= 2:
                        primary_root = clause_root_ids[-1]
                        prim_surf = toks[primary_root]["surface_slp1"] if isinstance(primary_root, int) else "[asti]"
                        sam_edges = []
                        for sub_root in clause_root_ids[:-1]:
                            sub_surf = toks[sub_root]["surface_slp1"] if isinstance(sub_root, int) else "[asti]"
                            sam_edges.append({
                                "src": primary_root,
                                "dst": sub_root,
                                "label": "SAMUCCAYA",
                                "src_surface_slp1": prim_surf,
                                "dst_surface_slp1": sub_surf,
                                "rel_prob": 1.0,
                            })
                        merged["primary_edges"] = sorted(
                            merged["primary_edges"] + sam_edges,
                            key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]),
                        )
                        merged["dag_edges"] = sorted(
                            merged["primary_edges"] + merged["shared_edges"],
                            key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]),
                        )
                        merged["edges"] = merged["dag_edges"] if emit_dag_in_edges else merged["primary_edges"]
                    return merged

        # Case C: >= 2 independent uncoordinated finite TINANTA verbs (e.g. `vidyA dadAti vinayaM vinayAt yAti pAtratAm`, `rAmaH paWati sItA liKati`)
        # Strictly inactive if ca/vA, iti, correlatives (yadA/tadA/yadi/tarhi...), or any non-finite subordinate kriya is present, or T < 4!
        CORREL_ALL = {m for pair in CORREL_PAIRS for m in pair}
        has_correl_orig = any(s in CORREL_ALL for s in stems_orig)
        if (
            len(tinantas_orig) == 2
            and not has_coord_orig
            and not has_iti_orig
            and not has_correl_orig
            and not has_nonfin_sub_orig
            and T >= 4
        ):
            v0, v1 = tinantas_orig[0], tinantas_orig[1]
            if v1 - v0 >= 2:
                cand_splits: List[Tuple[float, int, dict, dict]] = []
                for sp in range(v0 + 1, v1 + 1):
                    if sp < 2 or (T - sp) < 2:
                        continue
                    o1, sc1 = self._parse_single_clause(self._slice_vakya_record(rec, 0, sp), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                    o2, sc2 = self._parse_single_clause(self._slice_vakya_record(rec, sp, T), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                    cand_splits.append((sc1 + sc2, sp, o1, o2))
                if cand_splits:
                    used_h3_sp = False
                    if len(cand_splits) >= 2 and self.lambda_h3 > 0.0:
                        # Pass 2 Head 3 Sub-Clause Reranker across candidate contiguous clause splits!
                        canon_order = sorted(range(T), key=lambda ti: canonical_node_sort_key(raw_nodes[ti]))
                        nodes_full = [dict(raw_nodes[ti]) for ti in canon_order]
                        orig_to_canon = {ti: ci for ci, ti in enumerate(canon_order)}
                        v_canon = sorted([orig_to_canon[v0], orig_to_canon[v1]])
                        v_set = set(v_canon)
                        for ci_n, nd_n in enumerate(nodes_full):
                            nd_n["is_kriya"] = (ci_n in v_set)
                        nt_full = pack_node_list_to_tensors(nodes_full)

                        c_lists = []
                        max_s = 1
                        for _, sp, o1, o2 in cand_splits:
                            merged_edges = []
                            for e in o1["primary_edges"]:
                                merged_edges.append((e["src"], e["dst"], e["label"]))
                            for e in o2["primary_edges"]:
                                merged_edges.append((e["src"] + sp, e["dst"] + sp, e["label"]))
                            c_slots = []
                            for kc in v_canon:
                                slots = sorted(
                                    [
                                        (orig_to_canon[dst_o], EDGE_LABEL_TO_ID[lb])
                                        for src_o, dst_o, lb in merged_edges
                                        if orig_to_canon[src_o] == kc and lb in EDGE_LABEL_TO_ID
                                    ],
                                    key=lambda x: (x[1], x[0]),
                                )
                                max_s = max(max_s, len(slots))
                                c_slots.append((kc, slots))
                            c_lists.append(c_slots)

                        C = len(cand_splits)
                        M = len(v_canon)
                        h3_k = np.zeros((C, M), dtype=np.int64)
                        h3_a = np.zeros((C, M, max_s), dtype=np.int64)
                        h3_r = np.zeros((C, M, max_s), dtype=np.int64)
                        h3_sm = np.zeros((C, M, max_s), dtype=bool)
                        h3_cm = np.ones((C, M), dtype=bool)
                        for ci_s, c_slots in enumerate(c_lists):
                            for mi_s, (kc, slots) in enumerate(c_slots):
                                h3_k[ci_s, mi_s] = kc
                                for si_s, (ac, rid) in enumerate(slots):
                                    h3_a[ci_s, mi_s, si_s] = ac
                                    h3_r[ci_s, mi_s, si_s] = rid
                                    h3_sm[ci_s, mi_s, si_s] = True
                        _, _, _, _, h3_coh = self._run_neural(
                            nt_full, [0], [0], [0], [0], [0], [np.zeros(8, dtype=np.float32)],
                            h3_k, h3_a, h3_r, h3_sm, h3_cm,
                        )
                        h3_norm = h3_coh - float(np.mean(h3_coh))
                        used_h3_sp = True
                        best_idx = max(range(C), key=lambda ci_s: cand_splits[ci_s][0] + self.lambda_h3 * float(h3_norm[ci_s]))
                    else:
                        best_idx = max(range(len(cand_splits)), key=lambda ci_s: cand_splits[ci_s][0])
                    _, sp, o1, o2 = cand_splits[best_idx]
                    return self._merge_clause_outputs(rec, [(0, o1), (sp, o2)], emit_dag_in_edges=emit_dag_in_edges, used_h3_split=used_h3_sp)

        # Case C2 (v7.6 Gap 6): 3 coordinated/independent finite TINANTA clauses inside 1-vakya Mahavakya
        # (e.g., 3 Lot imperatives `satyaM vada DarmaM cara svADyAyAt mA pramada` or 3 VidhiLin optatives)
        if (
            len(tinantas_orig) == 3
            and not has_iti_orig
            and not has_correl_orig
            and not has_nonfin_sub_orig
            and T >= 6
        ):
            v0, v1, v2 = tinantas_orig[0], tinantas_orig[1], tinantas_orig[2]
            if (v1 - v0) >= 2 and (v2 - v1) >= 2:
                best_3 = None
                for sp1 in range(v0 + 1, v1 + 1):
                    if sp1 < 2:
                        continue
                    o1, sc1 = self._parse_single_clause(self._slice_vakya_record(rec, 0, sp1), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                    for sp2 in range(max(sp1 + 2, v1 + 1), v2 + 1):
                        if (T - sp2) < 2:
                            continue
                        o2, sc2 = self._parse_single_clause(self._slice_vakya_record(rec, sp1, sp2), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                        o3, sc3 = self._parse_single_clause(self._slice_vakya_record(rec, sp2, T), mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                        tot3 = sc1 + sc2 + sc3
                        if best_3 is None or tot3 > best_3[0]:
                            best_3 = (tot3, sp1, sp2, o1, o2, o3)
                if best_3 is not None:
                    _, sp1, sp2, o1, o2, o3 = best_3
                    o1_c = dict(o1); o1_c["v7_meta"] = dict(o1.get("v7_meta") or {}, subclause_kriya_indices=[v0])
                    o2_c = dict(o2); o2_c["v7_meta"] = dict(o2.get("v7_meta") or {}, subclause_kriya_indices=[v1 - sp1])
                    merged3 = self._merge_clause_outputs(
                        rec, [(0, o1_c), (sp1, o2_c), (sp2, o3)], emit_dag_in_edges=emit_dag_in_edges,
                    )
                    sam3 = [
                        {
                            "src": v2, "dst": sub_v, "label": "SAMUCCAYA",
                            "src_surface_slp1": toks[v2]["surface_slp1"],
                            "dst_surface_slp1": toks[sub_v]["surface_slp1"],
                            "rel_prob": 1.0,
                        }
                        for sub_v in (v0, v1)
                    ]
                    merged3["primary_edges"] = sorted(
                        merged3["primary_edges"] + sam3,
                        key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]),
                    )
                    merged3["dag_edges"] = sorted(
                        merged3["primary_edges"] + merged3["shared_edges"],
                        key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]),
                    )
                    merged3["edges"] = merged3["dag_edges"] if emit_dag_in_edges else merged3["primary_edges"]
                    return merged3

        # Case B2 (v7.6 Gap 3): Single-clause verbless nominal predication (`kaH SucivastraH ca udAracaritraH ca dakzaH`,
        # `saH paRqitaH`, `vidyA Danam`) with ZERO overt finite/verbal-kridanta predicates and >= 2 V1 nominals!
        # Synthesizes a single `virtual: nitya_adhyahara` `[asti]/[staH]/[santi]/[asi]/[asmi]` copula.
        if len(tinantas_orig) == 0 and T >= 2:
            has_overt_krt_pred = any(
                n["krt_class_str"] in ("KTA", "KTAVATU", "KRITYA_TAVYAT_ANIYAR_YAT", "KTVA_LYAP", "TUMUN")
                or (n["krt_class_str"] in ("SHATRI", "SHANAC") and n["node_vibhakti"] == 7)
                for n in raw_nodes
            )
            v1_idxs_b2 = [
                i for i, n in enumerate(raw_nodes)
                if n["node_pada_kind"] != 4 and n["node_vibhakti"] == 1
            ]
            if (not has_overt_krt_pred) and len(v1_idxs_b2) >= 2:
                # Infer purusha & vacana from pronoun subject (if present) or majority V1 vacana
                p_b2 = 1
                v_b2 = 1
                pron_v1 = [i for i in v1_idxs_b2 if raw_nodes[i]["stem_slp1"] in ("asmad", "yuzmad", "kim", "tad", "etad", "idam", "yad")]
                if pron_v1:
                    pn0 = raw_nodes[pron_v1[0]]
                    if pn0["stem_slp1"] == "asmad":
                        p_b2 = 3
                    elif pn0["stem_slp1"] == "yuzmad":
                        p_b2 = 2
                    v_b2 = int(pn0["node_vacana"]) if pn0["node_vacana"] in (1, 2, 3) else 1
                else:
                    v1_vacs = [int(raw_nodes[i]["node_vacana"]) for i in v1_idxs_b2 if raw_nodes[i]["node_vacana"] in (1, 2, 3)]
                    v_b2 = max((1, 2, 3), key=lambda v: (v1_vacs.count(v), -v)) if v1_vacs else 1
                virt_tok = self._make_virtual_asti_token(vacana=v_b2, purusha=p_b2)
                v_surf = virt_tok["surface_slp1"]
                rec_v = dict(rec)
                rec_v["tokens"] = list(toks) + [virt_tok]
                out_v, _ = self._parse_single_clause(rec_v, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
                vid = "vk_asti_1"
                _pur_str_map = {1: "prathama", 2: "madhyama", 3: "uttama"}
                _vac_str_map = {1: "sg", 2: "du", 3: "pl"}
                vn_entry = {
                    "id": vid,
                    "kind": "kriya.primary",
                    "dhatu": "02.0060",
                    "root": "as",
                    "manifest": "tin_kartari",
                    "lakara": "Lat",
                    "purusha": _pur_str_map.get(p_b2, "prathama"),
                    "vacana": _vac_str_map.get(v_b2, "sg"),
                    "surface": v_surf,
                    "virtual": "nitya_adhyahara",
                }
                def _remap_b2(elist: List[dict]) -> List[dict]:
                    new_e = []
                    for e in elist:
                        ec = dict(e)
                        if ec["src"] == T:
                            ec["src"] = vid
                            ec["src_surface_slp1"] = v_surf
                        if ec["dst"] == T:
                            ec["dst"] = vid
                            ec["dst_surface_slp1"] = v_surf
                        new_e.append(ec)
                    return new_e
                out_b2 = dict(out_v)
                out_b2["primary_edges"] = _remap_b2(out_v.get("primary_edges", []))
                out_b2["shared_edges"] = _remap_b2(out_v.get("shared_edges", []))
                out_b2["dag_edges"] = sorted(
                    out_b2["primary_edges"] + out_b2["shared_edges"],
                    key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]),
                )
                out_b2["edges"] = out_b2["dag_edges"] if emit_dag_in_edges else out_b2["primary_edges"]
                out_b2["selected_cand_indices"] = list((out_v.get("selected_cand_indices") or [])[:T])
                out_b2["adhyahara_predictions"] = [
                    a for a in out_v.get("adhyahara_predictions", [])
                    if isinstance(a.get("token_index"), int) and a["token_index"] < T
                ]
                out_b2["virtual_nodes"] = [vn_entry]
                return out_b2

        # Case D (v7.6 Gap 6): Contrastive Negation *Anushanga* Verb Ellipsis (`X [eva] V_fin na Y`,
        # `na Y X [eva] V_fin`, `X [eva] na Y V_fin`, e.g. `DarmaH eva varDate na aDarmaH`, `saH gacCati na aham`)!
        if (
            len(tinantas_orig) == 1
            and not has_coord_orig
            and not has_iti_orig
            and not has_correl_orig
            and not has_nonfin_sub_orig
            and T >= 4
        ):
            def _is_ant_pair_mc(s1: str, s2: str) -> bool:
                if not s1 or not s2 or s1 == s2:
                    return False
                if s1 == "a" + s2 or s2 == "a" + s1 or s1 == "an" + s2 or s2 == "an" + s1:
                    return True
                return frozenset((s1, s2)) in {
                    frozenset(("satya", "anfta")), frozenset(("suKa", "duHKa")),
                    frozenset(("puRya", "pApa")), frozenset(("jaya", "parAjaya")),
                    frozenset(("mitra", "Satru")), frozenset(("Darma", "aDarma")),
                    frozenset(("vidyA", "avidyA")),
                }

            k1_i = tinantas_orig[0]
            k1_is_cop = (
                raw_nodes[k1_i]["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001")
                or raw_nodes[k1_i].get("root_slp1") in ("as", "BU")
            )
            neg_positions_all = [
                i for i, n in enumerate(raw_nodes)
                if i < T - 1
                and (n["node_pada_kind"] == 4 or n["node_vibhakti"] == 0)
                and n["stem_slp1"] in ("na", "no")
            ]
            c1_orig: Optional[List[int]] = None
            c2_orig: Optional[List[int]] = None
            y_head_orig: Optional[int] = None

            # Subcase D1 (Canonical `X [eva] V_fin na Y`): `na` strictly follows the finite verb
            for neg_i in neg_positions_all:
                if neg_i <= k1_i:
                    continue
                v1_before = [i for i in range(0, neg_i) if raw_nodes[i]["node_pada_kind"] != 4 and raw_nodes[i]["node_vibhakti"] == 1]
                v1_after = [i for i in range(neg_i + 1, T) if raw_nodes[i]["node_pada_kind"] != 4 and raw_nodes[i]["node_vibhakti"] == 1]
                if v1_before and v1_after:
                    y0 = v1_after[0]
                    y0_st = raw_nodes[y0]["stem_slp1"]
                    # Guard copula predicate negation (`rAmaH asti na paRqitaH`): require antonym or pronoun subject!
                    if k1_is_cop and y0_st not in ("asmad", "yuzmad", "tad", "etad", "idam") and not any(
                        _is_ant_pair_mc(raw_nodes[x]["stem_slp1"], y0_st) for x in v1_before
                    ):
                        continue
                    c1_orig = list(range(0, neg_i))
                    c2_orig = list(range(neg_i, T))
                    y_head_orig = y0
                    break

            # Subcase D2 (Scrambled / Verb-Final `na Y X [eva] V_fin` or `X [eva] na Y V_fin`):
            # Fires when `na` immediately precedes a V1 nominal Y that is a Paninian antonym of another V1 X!
            if c1_orig is None:
                for neg_i in neg_positions_all:
                    if neg_i >= k1_i:
                        continue
                    y0 = neg_i + 1
                    if y0 == k1_i or raw_nodes[y0]["node_pada_kind"] == 4 or raw_nodes[y0]["node_vibhakti"] != 1:
                        continue
                    y0_st = raw_nodes[y0]["stem_slp1"]
                    v1_other = [
                        i for i in range(T)
                        if i not in (neg_i, y0, k1_i)
                        and raw_nodes[i]["node_pada_kind"] != 4
                        and raw_nodes[i]["node_vibhakti"] == 1
                        and _is_ant_pair_mc(raw_nodes[i]["stem_slp1"], y0_st)
                    ]
                    if v1_other:
                        c2_orig = [neg_i, y0]
                        c1_orig = [i for i in range(T) if i not in (neg_i, y0)]
                        y_head_orig = y0
                        break

            if c1_orig is not None and c2_orig is not None and y_head_orig is not None:
                k1_loc = c1_orig.index(k1_i)
                rec1 = dict(rec)
                rec1["tokens"] = [toks[i] for i in c1_orig]
                o1_raw, _ = self._parse_single_clause(rec1, mode=mode, emit_dag_in_edges=emit_dag_in_edges)

                # In contrastive `X eva V na Y`, avadhAraRa focus particle `eva` immediately following X attaches to X!
                k1_kartas_loc = {
                    e["dst"] for e in o1_raw.get("primary_edges", [])
                    if e.get("src") == k1_loc and e.get("label") in ("KARTA", "PRAYOJAKA_KARTA")
                }
                def _remap_list_by_idx(elist: List[dict], idx_map: List[int], virt_local_idx: Optional[int] = None, virt_id: str = "", virt_surf: str = "", focus_attach: bool = False) -> List[dict]:
                    out_es = []
                    for e in elist:
                        ec = dict(e)
                        if focus_attach and ec.get("src") == k1_loc and ec.get("label") == "PARTICLE_FOCUS" and isinstance(ec.get("dst"), int):
                            d_loc = ec["dst"]
                            if raw_nodes[idx_map[d_loc]]["stem_slp1"] == "eva" and (d_loc - 1) in k1_kartas_loc:
                                ec["src"] = d_loc - 1
                                ec["src_surface_slp1"] = toks[idx_map[d_loc - 1]]["surface_slp1"]
                        for k_ep, k_sf in (("src", "src_surface_slp1"), ("dst", "dst_surface_slp1")):
                            v_ep = ec.get(k_ep)
                            if isinstance(v_ep, int):
                                if virt_local_idx is not None and v_ep == virt_local_idx:
                                    ec[k_ep] = virt_id
                                    ec[k_sf] = virt_surf
                                elif 0 <= v_ep < len(idx_map):
                                    ec[k_ep] = idx_map[v_ep]
                        out_es.append(ec)
                    return out_es

                # Build synthetic anushanga verb copying k1's exact morphology (vacana & purusha matching Y!)
                k1_sel_ci = (o1_raw.get("selected_cand_indices") or [0] * len(c1_orig))[k1_loc]
                k1_cand = json.loads(json.dumps((toks[k1_i].get("candidates") or [{}])[k1_sel_ci]))
                k1_tin = k1_cand.get("tinanta") or {}
                y_nd = raw_nodes[y_head_orig]
                y_vac = int(y_nd["node_vacana"]) if y_nd["node_vacana"] in (1, 2, 3) else int(k1_tin.get("vacana") or 1)
                y_pur = 3 if y_nd["stem_slp1"] == "asmad" else (2 if y_nd["stem_slp1"] == "yuzmad" else 1)
                k1_tin["vacana"] = y_vac
                k1_tin["purusha"] = y_pur
                k1_root = k1_tin.get("root_slp1") or (self.dhatu_meta.get(k1_tin.get("dhatu_id", "")) or {}).get("root_slp1") or raw_nodes[k1_i].get("root_slp1") or toks[k1_i]["surface_slp1"]
                k1_tin["root_slp1"] = k1_root
                k2_surf = f"[{toks[k1_i]['surface_slp1']}]"
                virt_k2_tok = {"surface_slp1": k2_surf, "candidates": [{"pada_kind": "TINANTA", "tinanta": k1_tin}]}

                L2 = len(c2_orig)
                rec2_v = dict(rec)
                rec2_v["tokens"] = [toks[i] for i in c2_orig] + [virt_k2_tok]
                o2_raw, _ = self._parse_single_clause(rec2_v, mode=mode, emit_dag_in_edges=emit_dag_in_edges)

                vid_an = "vk_anushanga_1"
                _pur_str_map = {1: "prathama", 2: "madhyama", 3: "uttama"}
                _vac_str_map = {1: "sg", 2: "du", 3: "pl"}
                abhi_k1 = str(k1_tin.get("abhihita_slot") or "KARTA").upper()
                mf_k2 = "tin_karmani" if abhi_k1 == "KARMA" else ("tin_bhave" if abhi_k1 == "BHAVA" else "tin_kartari")
                vn_k2 = {
                    "id": vid_an,
                    "kind": "kriya.primary",
                    "dhatu": str(k1_tin.get("dhatu_id") or "").replace("DHATU:", ""),
                    "root": k1_root,
                    "manifest": mf_k2,
                    "lakara": str(k1_tin.get("lakara") or "Lat"),
                    "purusha": _pur_str_map.get(y_pur, "prathama"),
                    "vacana": _vac_str_map.get(y_vac, "sg"),
                    "surface": k2_surf,
                    "virtual": "anushanga",
                }
                if k1_tin.get("upasargas_slp1"):
                    vn_k2["prefix"] = "+".join(k1_tin["upasargas_slp1"])

                pe1 = _remap_list_by_idx(o1_raw.get("primary_edges", []), c1_orig, focus_attach=True)
                se1 = _remap_list_by_idx(o1_raw.get("shared_edges", []), c1_orig)
                pe2 = _remap_list_by_idx(o2_raw.get("primary_edges", []), c2_orig, virt_local_idx=L2, virt_id=vid_an, virt_surf=k2_surf)
                se2 = _remap_list_by_idx(o2_raw.get("shared_edges", []), c2_orig, virt_local_idx=L2, virt_id=vid_an, virt_surf=k2_surf)
                sam_an = [{
                    "src": vid_an,
                    "dst": k1_i,
                    "label": "SAMUCCAYA",
                    "src_surface_slp1": k2_surf,
                    "dst_surface_slp1": toks[k1_i]["surface_slp1"],
                    "rel_prob": 1.0,
                }]
                merged_pe = sorted(pe1 + pe2 + sam_an, key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))
                merged_se = sorted(se1 + se2, key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))
                merged_dag = sorted(merged_pe + merged_se, key=lambda e: (str(e["src"]), str(e["dst"]), e["label"]))

                merged_sel = [0] * T
                for loc_i, orig_i in enumerate(c1_orig):
                    if loc_i < len(o1_raw.get("selected_cand_indices") or []):
                        merged_sel[orig_i] = o1_raw["selected_cand_indices"][loc_i]
                for loc_i, orig_i in enumerate(c2_orig):
                    if loc_i < len(o2_raw.get("selected_cand_indices") or []):
                        merged_sel[orig_i] = o2_raw["selected_cand_indices"][loc_i]

                merged_adh = []
                for a in o1_raw.get("adhyahara_predictions", []):
                    if isinstance(a.get("token_index"), int) and a["token_index"] < len(c1_orig):
                        ac = dict(a); ac["token_index"] = c1_orig[a["token_index"]]; merged_adh.append(ac)
                for a in o2_raw.get("adhyahara_predictions", []):
                    if isinstance(a.get("token_index"), int) and a["token_index"] < L2:
                        ac = dict(a); ac["token_index"] = c2_orig[a["token_index"]]; merged_adh.append(ac)

                return {
                    "vakya_id": rec.get("vakya_id", ""),
                    "selected_cand_indices": merged_sel,
                    "edges": merged_dag if emit_dag_in_edges else merged_pe,
                    "primary_edges": merged_pe,
                    "shared_edges": merged_se,
                    "dag_edges": merged_dag,
                    "adhyahara_predictions": merged_adh,
                    "virtual_nodes": [vn_k2],
                    "v7_meta": {
                        "h1_triples_scored": int((o1_raw.get("v7_meta") or {}).get("h1_triples_scored", 0)) + int((o2_raw.get("v7_meta") or {}).get("h1_triples_scored", 0)),
                        "h2_pairs_scored": int((o1_raw.get("v7_meta") or {}).get("h2_pairs_scored", 0)) + int((o2_raw.get("v7_meta") or {}).get("h2_pairs_scored", 0)),
                        "used_head3_rerank": False,
                        "multiclause_scoped": True,
                        "clause_count": 2,
                        "subclause_kriya_indices": [k1_i],
                    },
                }
        return None

    def _apply_arthapatti_pass(self, rec: dict, out: dict, emit_dag_in_edges: bool) -> dict:
        """
        Optional v7.4 ISSUE-0004 `--emit-arthapatti` Post-Pass (default OFF!).
        When a substantivized qualifier (Upapada-Kvip -vid/-jYa/-kft, -mat/-vat/-vin, or O10
        adjective without a concrete noun head) sits directly under 2.3.41 NIRDHARANA (e.g.
        canonical Valmiki 1.1.1 `vAgvidAm varam`), synthesizes a `virtual: arthapatti` concrete
        Visheshya entity (`e_jana`, `e_vastu`, `e_deSa`) and rewires:
          parent -[NIRDHARANA]-> e_virt (virtual: arthapatti) -[VISHESHANA_ATTRIBUTIVE]-> qualifier.
        """
        toks = rec.get("tokens") or []
        sel_cands = out.get("selected_cand_indices") or [0] * len(toks)
        O1_ID = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
        O6_ID = ONTOLOGY_TO_ID["O6_PLACE_SPACE"]
        O9_ID = ONTOLOGY_TO_ID["O9_SUBSTANCE_DRAVYA"]
        O10_ID = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
        LINGA_ID_TO_STR = {1: "m", 2: "f", 3: "n"}

        feat_by_idx: Dict[int, dict] = {}
        for ti, tok in enumerate(toks):
            cands = tok.get("candidates") or []
            if not cands:
                continue
            ci = sel_cands[ti] if ti < len(sel_cands) and sel_cands[ti] < len(cands) else 0
            feat_by_idx[ti] = featurize_v7_node(tok, cands[ci], self.d_vocab, self.p_vocab, self.ont_map, self.dhatu_meta)

        # Skip if child already owns a VISHESHANA_ATTRIBUTIVE child (e.g. explicit `janAnAm -> vAgvidAm`!)
        vish_srcs = {
            e["src"] for e in out.get("primary_edges", [])
            if e.get("label") in ("VISHESHANA_ATTRIBUTIVE", "APPOSITION")
        }

        virtual_nodes: List[dict] = []
        rewire_map: Dict[Tuple[int, int, str], Tuple[dict, dict]] = {}
        used_vids = set()

        for e in out.get("primary_edges", []):
            if e.get("label") not in ("NIRDHARANA", "NIRDHARANA_SHASHTHI"):
                continue
            src_i, dst_i = e.get("src"), e.get("dst")
            if not isinstance(src_i, int) or not isinstance(dst_i, int):
                continue
            if dst_i in vish_srcs or dst_i not in feat_by_idx:
                continue
            cn = feat_by_idx[dst_i]
            st = cn.get("stem_slp1") or ""
            is_subst_qual = (
                st not in CONCRETE_GROUP_NOUN_STEMS
                and (
                    is_upapada_kvip_qualifier_node(cn)
                    or is_possessive_taddhita_adj_node(cn)
                    or cn["node_ont_mh"][O10_ID] > 0.5
                )
            )
            if not is_subst_qual:
                continue
            ont = cn["node_ont_mh"]
            if ont[O1_ID] > 0.5:
                vstem = "jana"
            elif ont[O6_ID] > 0.5:
                vstem = "deSa"
            elif ont[O9_ID] > 0.5:
                vstem = "vastu"
            else:
                vstem = "jana"
            vid = f"e_{vstem}"
            k_n = 2
            while vid in used_vids:
                vid = f"e_{vstem}_{k_n}"
                k_n += 1
            used_vids.add(vid)
            vlg = LINGA_ID_TO_STR.get(cn["node_linga_used"], "m")
            vvac = int(cn["node_vacana"] or 3)
            vvib = int(cn["node_vibhakti"] or 6)
            virtual_nodes.append({
                "id": vid,
                "stem": vstem,
                "linga": vlg,
                "vacana": vvac,
                "vibhakti": vvib,
                "virtual": "arthapatti",
                "gloss": f"implied visheshya ({vstem}) via arthapatti for {st}",
            })
            e_parent_to_virt = {
                "src": src_i,
                "dst": vid,
                "label": e["label"],
                "src_surface_slp1": e.get("src_surface_slp1", ""),
                "dst_surface_slp1": f"[{vstem}]",
                "rel_prob": e.get("rel_prob", 1.0),
                "v7_score": e.get("v7_score", 0.0),
                "panini_rule": "2.3.41",
            }
            e_virt_to_qual = {
                "src": vid,
                "dst": dst_i,
                "label": "VISHESHANA_ATTRIBUTIVE",
                "src_surface_slp1": f"[{vstem}]",
                "dst_surface_slp1": e.get("dst_surface_slp1", ""),
                "rel_prob": 1.0,
            }
            rewire_map[(src_i, dst_i, e["label"])] = (e_parent_to_virt, e_virt_to_qual)

        if not virtual_nodes:
            return out

        def _rewrite_edge_list(elist: List[dict]) -> List[dict]:
            new_list = []
            for e in elist:
                key = (e.get("src"), e.get("dst"), e.get("label"))
                if key in rewire_map:
                    e1, e2 = rewire_map[key]
                    new_list.append(dict(e1))
                    new_list.append(dict(e2))
                else:
                    new_list.append(e)
            return new_list

        out = dict(out)
        out["primary_edges"] = _rewrite_edge_list(out["primary_edges"])
        out["dag_edges"] = _rewrite_edge_list(out["dag_edges"])
        out["edges"] = out["dag_edges"] if emit_dag_in_edges else out["primary_edges"]
        out["virtual_nodes"] = virtual_nodes
        return out

    def parse_record(
        self,
        rec: dict,
        mode: str = "full",
        shared_dag: bool = False,
        emit_arthapatti: bool = False,
    ) -> dict:
        """
        Parses a Vakya record using Pure Order-Invariant PaniniGraph v7.
        mode="full": Deterministic Paninian Factorizer + Global Akanksha Solver + Head 3 Rerank
                     (returns primary tree in `edges`, plus Stage 5 Shared-Akanksha DAG in `shared_edges` & `dag_edges`)
        mode="dag" (or shared_dag=True): merges Stage 5 Shared-Akanksha DAG edges directly into `edges`
        mode="raw":  Pure Head 1 + Head 2 argmax per token (zero Akanksha bonuses, zero Head 3)
        emit_arthapatti=True: opt-in ISSUE-0004 virtual: arthapatti bridge for substantivized 2.3.41 qualifiers
        """
        emit_dag_in_edges = bool(shared_dag or mode == "dag")
        mc_out = self._try_multiclause_scoped_parse(rec, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
        if mc_out is not None:
            return self._apply_arthapatti_pass(rec, mc_out, emit_dag_in_edges) if emit_arthapatti else mc_out
        out, _ = self._parse_single_clause(rec, mode=mode, emit_dag_in_edges=emit_dag_in_edges)
        return self._apply_arthapatti_pass(rec, out, emit_dag_in_edges) if emit_arthapatti else out

    def _parse_single_clause(self, rec: dict, mode: str = "full", emit_dag_in_edges: bool = False) -> Tuple[dict, float]:
        toks = rec["tokens"]
        T = len(toks)
        sel_cands, raw_nodes = _select_best_morph_candidates(
            rec, self.d_vocab, self.p_vocab, self.ont_map, self.dhatu_meta,
        )
        # v7.4 ISSUE-0002: Detect V5/V6 syncretic alternates (guroH, kaveH, rAjYaH, nadyAH, muneH, pituH, mAtuH, devyAH)
        v56_alts_orig = _find_v56_shadow_alternates(
            rec, sel_cands, raw_nodes, self.d_vocab, self.p_vocab, self.ont_map, self.dhatu_meta,
        )

        # --- STAGE 1: POSITION-FREE CANONICAL NODE ORDERING (GUARANTEES 0.00e+00 PERM DIFF!) ---
        # Sort by purely morphological/lexical key (ZERO token index!)
        canon_order = sorted(range(T), key=lambda ti: canonical_node_sort_key(raw_nodes[ti]))
        nodes = [raw_nodes[ti] for ti in canon_order]
        canon_to_orig = {ci: ti for ci, ti in enumerate(canon_order)}

        # Identify Kriyas & Roles in canonical index space (0..T-1)
        tinantas = [i for i, n in enumerate(nodes) if n["is_tinanta"]]
        ktvas = [i for i, n in enumerate(nodes) if n["krt_class_str"] == "KTVA_LYAP"]
        tumuns = [i for i, n in enumerate(nodes) if n["krt_class_str"] == "TUMUN"]
        sati_parts = [
            i for i, n in enumerate(nodes)
            if n["krt_class_str"] in ("KTA", "SHATRI", "SHANAC") and n["node_vibhakti"] == 7
        ]
        finite_krts = [
            i for i, n in enumerate(nodes)
            if n["krt_class_str"] in ("KTAVATU", "KTA", "KRITYA_TAVYAT_ANIYAR_YAT") and n["node_vibhakti"] == 1
        ]
        nonv7_shatri = [
            i for i, n in enumerate(nodes)
            if n["krt_class_str"] in ("SHATRI", "SHANAC") and n["node_vibhakti"] != 7
        ]

        # Determine main Kriya(s) & active live Kriyas
        if tinantas:
            main_kriyas = list(tinantas)
        elif finite_krts:
            # Prefer KTAVATU / KRITYA / passive KTA over bare KTA if multiple
            ktav = [i for i in finite_krts if nodes[i]["krt_class_str"] in ("KTAVATU", "KRITYA_TAVYAT_ANIYAR_YAT")]
            main_kriyas = ktav[:1] if ktav else finite_krts[:1]
        elif ktvas or tumuns or sati_parts:
            main_kriyas = (ktvas + tumuns + sati_parts)[:1]
        else:
            main_kriyas = []

        # Live Kriyas that can govern Karaka arguments (excludes TRIN_NVUL which is a V6 HeadNoun!)
        sakarmaka_nonv7_shatri = [
            i for i in nonv7_shatri if nodes[i]["karmakatva_str"] != "AKARMAKA"
        ]
        live_kriyas = sorted(set(main_kriyas + ktvas + tumuns + sati_parts + sakarmaka_nonv7_shatri))
        if not tinantas:
            live_kriyas = sorted(set(live_kriyas + finite_krts))

        # Mark kriya_mask accurately on nodes for Head 2 Bag-of-Kriyas context
        live_k_set = set(live_kriyas)
        for i, n in enumerate(nodes):
            n["is_kriya"] = (i in live_k_set)

        # Append V5/V6 shadow nodes in strictly deterministic canonical order (0.00e+00 perm diff!)
        nodes_ext = list(nodes)
        canon_shadow_info: Dict[int, Tuple[int, int, dict]] = {}  # canon_ci -> (shadow_ext_idx, alt_cand_idx, alt_node)
        for ci in range(T):
            orig_ti = canon_to_orig[ci]
            if orig_ti in v56_alts_orig:
                alt_ci, alt_nd = v56_alts_orig[orig_ti]
                alt_nd = dict(alt_nd)
                alt_nd["is_kriya"] = False
                s_ext_idx = len(nodes_ext)
                nodes_ext.append(alt_nd)
                canon_shadow_info[ci] = (s_ext_idx, alt_ci, alt_nd)

        node_tensors = pack_node_list_to_tensors(nodes_ext)

        # --- DETERMINISTIC VYAKARANA EDGES (0 Neural Params!) ---
        fixed_edges: List[Tuple[int, int, str, float]] = []  # (src_c, dst_c, label, prob)
        fixed_dsts = set(main_kriyas)

        primary_main = main_kriyas[0] if main_kriyas else None
        # Subordinate Kriyas -> Main Kriya
        if primary_main is not None:
            for k in ktvas:
                if k != primary_main:
                    fixed_edges.append((primary_main, k, "KRIYA_SUBORDINATION_PURVAKALA", 1.0))
                    fixed_dsts.add(k)
            for k in tumuns:
                if k != primary_main:
                    fixed_edges.append((primary_main, k, "KRIYA_SUBORDINATION_HETU_TUMUN", 1.0))
                    fixed_dsts.add(k)
            for k in sati_parts:
                if k != primary_main:
                    fixed_edges.append((primary_main, k, "SATI_SAPTAMI_FRAME", 1.0))
                    fixed_dsts.add(k)

        # Deterministic particles (negation, focus, coordination, quotation) & Upapada governors
        upapada_govs = []
        for i, n in enumerate(nodes):
            if i in fixed_dsts:
                continue
            if n["node_pada_kind"] != 4 and n["node_vibhakti"] > 0:
                continue
            st = n["stem_slp1"]
            if st in NEG_PARTICLES and primary_main is not None:
                fixed_edges.append((primary_main, i, "NEGATION_PRASAJYA", 1.0))
                fixed_dsts.add(i)
            elif st in FOCUS_PARTICLES and primary_main is not None:
                fixed_edges.append((primary_main, i, "PARTICLE_FOCUS", 1.0))
                fixed_dsts.add(i)
            elif st in COORD_PARTICLES and primary_main is not None:
                fixed_edges.append((primary_main, i, "COORDINATION_CA_VA", 1.0))
                fixed_dsts.add(i)
            elif st == "iti" and primary_main is not None:
                fixed_edges.append((primary_main, i, "QUOTATION_ITI", 1.0))
                fixed_dsts.add(i)
            elif st in UPAPADA_GOV_SPECS:
                upapada_govs.append(i)
                if primary_main is not None:
                    fixed_edges.append((primary_main, i, "UPAPADA_VIBHAKTI", 1.0))
                fixed_dsts.add(i)

        # Upapada governed arguments
        for u_idx in upapada_govs:
            req_vibs, u_rel = UPAPADA_GOV_SPECS[nodes[u_idx]["stem_slp1"]]
            cands_u = [i for i, n in enumerate(nodes) if i not in fixed_dsts and n["node_vibhakti"] in req_vibs]
            if len(cands_u) == 1:
                g_i = cands_u[0]
                if u_rel == "SAHAYUKTA" and primary_main is not None:
                    fixed_edges.append((primary_main, g_i, "SAHAYUKTA", 1.0))
                else:
                    fixed_edges.append((u_idx, g_i, "UPAPADA_VIBHAKTI", 1.0))
                fixed_dsts.add(g_i)

        has_coord = any(lb == "COORDINATION_CA_VA" for _, _, lb, _ in fixed_edges)
        has_neg = any(lb == "NEGATION_PRASAJYA" for _, _, lb, _ in fixed_edges)

        # Deterministic V8 Sambodhana (Panini 2.3.47 — 0 neural params, locked ONNX contract!)
        if primary_main is not None:
            v8_toks = [i for i, n in enumerate(nodes) if i not in fixed_dsts and n["node_vibhakti"] == 8]
            if len(v8_toks) == 1:
                fixed_edges.append((primary_main, v8_toks[0], "SAMBODHANA", 1.0))
                fixed_dsts.add(v8_toks[0])
            elif len(v8_toks) >= 2:
                # Attach the primary concrete V8 head to primary_main; agreeing V8 adjectives modify it via H2
                O10_ID_V8 = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
                v8_head = min(
                    v8_toks,
                    key=lambda idx_v8: (
                        1 if nodes[idx_v8]["node_ont_mh"][O10_ID_V8] > 0.5 else 0,
                        idx_v8,
                    ),
                )
                fixed_edges.append((primary_main, v8_head, "SAMBODHANA", 1.0))
                fixed_dsts.add(v8_head)

        # Remaining assignable tokens (nominals, adjectives, Shashthis, adverbs, participial modifiers)
        assignable = [i for i in range(T) if i not in fixed_dsts]

        # --- ENUMERATE ONLY PANINIAN-LEGAL HEAD 1 TRIPLES & HEAD 2 PAIRS ---
        h1_k, h1_a, h1_r = [], [], []
        h1_meta: List[Tuple[int, int, str, List[int], bool, int]] = []  # (k_idx, real_a_idx, role_str, legal_rids, is_shadow, ext_a_idx)

        VIDHEYA_KARMA_ROOTS = {
            "vraj", "gam", "yA", "i", "Ap", "prAp", "kf", "man", "jYA", "vf", "brU", "vac", "gaR", "nI",
        }
        O11_ID_H2 = ONTOLOGY_TO_ID["O11_ACTION_BHAVA"]
        n_v2_noms = sum(1 for n in nodes if n["node_vibhakti"] == 2 and n["node_pada_kind"] != 4)
        has_any_v6 = any(n["node_vibhakti"] == 6 for n in nodes) or any(
            alt_nd["node_vibhakti"] == 6 for _, _, alt_nd in canon_shadow_info.values()
        )

        def _is_antonym_pair(s1: str, s2: str) -> bool:
            if not s1 or not s2 or s1 == s2:
                return False
            if s1 == "a" + s2 or s2 == "a" + s1 or s1 == "an" + s2 or s2 == "an" + s1:
                return True
            pair = frozenset((s1, s2))
            return pair in {
                frozenset(("satya", "anfta")),
                frozenset(("suKa", "duHKa")),
                frozenset(("puRya", "pApa")),
                frozenset(("jaya", "parAjaya")),
                frozenset(("mitra", "Satru")),
                frozenset(("Darma", "aDarma")),
                frozenset(("vidyA", "avidyA")),
            }

        def _abhi_v1_agreement_ok(kn: dict, an: dict) -> bool:
            """Panini 1.4.101-108 hard Purusha, Vacana, and Kridanta Linga agreement on ABHIHITA V1."""
            if has_coord:
                return True
            kvac = int(kn.get("node_vacana", 1) or 1)
            avac = int(an.get("node_vacana", 1) or 1)
            if kn["is_tinanta"]:
                pur_k = int(kn.get("purusha", 1) or 1)
                st_a = an.get("stem_slp1", "")
                if pur_k == 3 and st_a != "asmad":
                    return False
                if pur_k == 2 and st_a != "yuzmad":
                    return False
                if pur_k == 1 and st_a in ("asmad", "yuzmad"):
                    return False
                if kvac in (1, 2, 3) and avac in (1, 2, 3) and kvac != avac:
                    return False
                return True
            if kn["krt_class_str"] in ("KTA", "KTAVATU", "KRITYA_TAVYAT_ANIYAR_YAT") and kn["node_vibhakti"] == 1:
                if kvac in (1, 2, 3) and avac in (1, 2, 3) and kvac != avac:
                    return False
                st_a = an.get("stem_slp1", "")
                if st_a not in ("asmad", "yuzmad") and not _linga_v7_compat(an["node_linga_used"], kn["node_linga_used"]):
                    return False
            return True

        def _enum_h1_for_node(real_a_i: int, ext_a_i: int, an: dict, is_shadow: bool):
            vb = an["node_vibhakti"]
            is_avy = (an["node_pada_kind"] == 4 or vb == 0)
            ont = an["node_ont_mh"]
            is_manner_adv = is_avy or (
                an["node_linga_used"] == 3
                and an["node_krt_class_id"] == 0
                and (
                    an["node_linga_base"] == LINGA_BASE_TO_ID["TRI"]
                    or ont[ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]] > 0.5
                    or an["stem_slp1"] in TRILINGA_ADJ_STEMS
                )
            )
            is_neut_or_avy = is_manner_adv

            for k_i in live_kriyas:
                kn = nodes[k_i]
                if k_i == real_a_i:
                    continue
                karm = kn["karmakatva_str"]
                abhi = kn["abhihita_str"]
                kcls = kn["krt_class_str"]
                kroot = kn.get("root_slp1", "")
                has_nic = ("nic" in kn["sanadi"])

                legal_roles: List[str] = []
                if vb == 1:
                    if (kcls in ("KTVA_LYAP", "TUMUN") or k_i in sakarmaka_nonv7_shatri) and main_kriyas:
                        legal_roles = []
                    elif k_i in sati_parts:
                        legal_roles = []
                    elif abhi == "BHAVA" or (abhi == "KARMA" and karm == "AKARMAKA"):
                        # v7.4 ISSUE-0003 Sec 3.1 (INV-11): Bhave / Akarmaka passive NEVER emits KARMA!
                        legal_roles = ["KRIYA_VISHESHANA"] if is_neut_or_avy else []
                    elif abhi == "KARMA":
                        agree_ok = _abhi_v1_agreement_ok(kn, an)
                        if agree_ok:
                            legal_roles = ["GAUNA_KARMA", "PRADHANA_KARMA", "KARMA"] if karm == "DVIKARMAKA" else ["KARMA"]
                        if kroot in ("dfS", "man", "jYA", "khyA", "BU", "as"):
                            legal_roles.append("VIDHEYA_VISHESHANA")
                    else:
                        is_cop_v = (
                            kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001")
                            or kroot in ("as", "BU", "vft", "sTA", "BAs", "rAj")
                        )
                        pur_k = int(kn.get("purusha", 1) or 1)
                        agree_ok = _abhi_v1_agreement_ok(kn, an)
                        if agree_ok:
                            legal_roles = ["PRAYOJAKA_KARTA", "KARTA"] if has_nic else ["KARTA"]
                            if is_cop_v:
                                legal_roles.append("VIDHEYA_VISHESHANA")
                        else:
                            # v7.5 WS-3A: Non-agreeing V1 (e.g. `asaktaH` with Lot 2SG `samAcara`, or `paRqitaH` with `asmi`)
                            # CANNOT fill ABHIHITA KARTA; permit VIDHEYA_VISHESHANA when vacana agrees on copula/2nd/3rd person!
                            kvac = int(kn.get("node_vacana", 1) or 1)
                            avac = int(an.get("node_vacana", 1) or 1)
                            if (is_cop_v or pur_k in (2, 3)) and kvac == avac:
                                legal_roles = ["VIDHEYA_VISHESHANA"]
                            elif is_neut_or_avy:
                                legal_roles = ["KRIYA_VISHESHANA"]
                elif vb == 2:
                    if k_i in sati_parts and karm == "AKARMAKA":
                        legal_roles = []
                    elif abhi == "BHAVA" or karm == "AKARMAKA":
                        # v7.4 ISSUE-0003 Sec 3.1 (INV-11): Akarmaka / Bhave passive NEVER emits KARMA!
                        if is_neut_or_avy:
                            legal_roles = ["KRIYA_VISHESHANA"] if abhi == "BHAVA" else ["KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA"]
                        elif abhi != "BHAVA" and (ont[ONTOLOGY_TO_ID["O7_TIME_KALA"]] > 0.5 or ont[ONTOLOGY_TO_ID["O8_PATH_ADHVA"]] > 0.5):
                            legal_roles = ["ATYANTASAMYOGA_KALA_ADHVA"]
                    elif abhi == "KARMA" and karm != "DVIKARMAKA":
                        if is_neut_or_avy:
                            legal_roles = ["KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA"]
                    elif karm == "DVIKARMAKA":
                        if has_nic:
                            legal_roles = ["PRAYOJYA_KARTA", "KARMA"]
                        else:
                            legal_roles = ["KARMA", "PRADHANA_KARMA", "GAUNA_KARMA"]
                        if abhi == "KARTA" and n_v2_noms >= 2 and k_i not in sati_parts and kroot in VIDHEYA_KARMA_ROOTS:
                            legal_roles.append("VIDHEYA_KARMA")
                        if is_neut_or_avy:
                            legal_roles.append("KRIYA_VISHESHANA")
                    else:  # SAKARMAKA
                        legal_roles = ["KARMA"]
                        if abhi == "KARTA" and n_v2_noms >= 2 and k_i not in sati_parts and kroot in VIDHEYA_KARMA_ROOTS:
                            legal_roles.append("VIDHEYA_KARMA")
                        if is_neut_or_avy:
                            legal_roles.append("KRIYA_VISHESHANA")
                        if ont[ONTOLOGY_TO_ID["O7_TIME_KALA"]] > 0.5 or ont[ONTOLOGY_TO_ID["O8_PATH_ADHVA"]] > 0.5:
                            legal_roles.append("ATYANTASAMYOGA_KALA_ADHVA")
                elif vb == 3:
                    if abhi in ("KARMA", "BHAVA"):
                        legal_roles = ["KARTA", "KARANA", "HETU", "APAVARGA", "ANGAVIKARA", "ITTHAMBHUTA_LAKSHANA"]
                    else:
                        legal_roles = ["KARANA", "HETU", "APAVARGA", "ANGAVIKARA", "ITTHAMBHUTA_LAKSHANA"]
                elif vb == 4:
                    # v7.5 WS-1C: Productive -arTAya purpose compounds (2.1.36) -> strictly TADARTHYA_PRAYOJANA
                    if is_arthaya_purpose_compound(an):
                        legal_roles = ["TADARTHYA_PRAYOJANA"]
                    else:
                        legal_roles = ["SAMPRADANA", "TADARTHYA_PRAYOJANA"]
                elif vb == 5:
                    legal_roles = ["APADANA", "HETU", "NIRDHARANA"]
                elif vb == 7:
                    if k_i in sati_parts:
                        if an["node_vacana"] == kn["node_vacana"] and _linga_v7_compat(an["node_linga_used"], kn["node_linga_used"]):
                            legal_roles = ["KARMA"] if abhi == "KARMA" else ["KARTA"]
                        else:
                            legal_roles = ["ADHIKARANA_AUPASHLESHIKA"]
                    else:
                        legal_roles = [
                            "ADHIKARANA_AUPASHLESHIKA", "ADHIKARANA_VAISHAYIKA",
                            "ADHIKARANA_ABHIVYAPAKA", "NIMITTA", "NIRDHARANA",
                        ]
                elif vb == 0 and is_avy:
                    if an["stem_slp1"] in TIME_LOC_AVYAYAS:
                        legal_roles = ["ADHIKARANA_AUPASHLESHIKA", "KRIYA_VISHESHANA"]
                    else:
                        legal_roles = ["KRIYA_VISHESHANA"]

                if (not is_shadow) and real_a_i in nonv7_shatri and k_i in main_kriyas:
                    legal_roles.append("KRIYA_SUBORDINATION_SAMAKALA")

                legal_rids = [EDGE_LABEL_TO_ID[r] for r in legal_roles if r in EDGE_LABEL_TO_ID]
                for r_str in legal_roles:
                    if r_str not in EDGE_LABEL_TO_ID:
                        continue
                    rid = EDGE_LABEL_TO_ID[r_str]
                    h1_k.append(k_i)
                    h1_a.append(ext_a_i)
                    h1_r.append(rid)
                    h1_meta.append((k_i, real_a_i, r_str, legal_rids, is_shadow, ext_a_i))

        for a_i in assignable:
            _enum_h1_for_node(a_i, a_i, nodes[a_i], False)
            if a_i in canon_shadow_info:
                s_ext, _, alt_nd = canon_shadow_info[a_i]
                if alt_nd["node_vibhakti"] in (4, 5) or (alt_nd["node_vibhakti"] == 2 and alt_nd["node_linga_used"] != nodes[a_i]["node_linga_used"]):
                    _enum_h1_for_node(a_i, s_ext, alt_nd, True)

        # Head 2 Legal Pairs (HeadNoun H, ModNoun M)
        h2_h, h2_m, h2_fl = [], [], []
        # Each h2_meta entry: (h_idx, real_m_idx, legal_mrels, is_shadow, ext_m_idx, agreeing_v6_vish_mrels_or_None)
        h2_meta: List[Tuple[int, int, List[int], bool, int, Optional[List[int]]]] = []

        nominal_heads = [i for i in range(T) if not nodes[i]["is_tinanta"] and nodes[i]["krt_class_str"] not in ("KTVA_LYAP", "TUMUN") and nodes[i]["node_pada_kind"] != 4]

        def _enum_h2_for_mod(real_m_i: int, ext_m_i: int, mn: dict, is_shadow: bool):
            mvb = mn["node_vibhakti"]
            if mvb == 0 or real_m_i in sati_parts:
                return
            # v7.5 WS-1C: -arTAya purpose compounds attach to Kriya (TADARTHYA_PRAYOJANA), never nominal H2
            if mvb == 4 and is_arthaya_purpose_compound(mn):
                return
            for h_i in nominal_heads:
                if h_i == real_m_i:
                    continue
                hn = nodes[h_i]
                if h_i in sati_parts and mvb == 7:
                    continue

                if mvb == 6:
                    # Shashthi modifier -> any non-Tinanta nominal head! (Includes 2.3.65 TRIN_NVUL/LYUT & 2.3.71 KRITYA!)
                    if hn["node_vritti_flags"][1] > 0.5 or hn["krt_class_str"] in ("TRIN_NVUL", "LYUT_GHAN_KTIN", "KRITYA_TAVYAT_ANIYAR_YAT"):
                        legal_mrels = [
                            MOD_REL_TO_ID["KARMA_2_3_65"], MOD_REL_TO_ID["KARTA_2_3_65"],
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_SVASVAMI"], MOD_REL_TO_ID["SHESHA_SHASHTHI_AVAYAVA"],
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_JANYAJANAKA"], MOD_REL_TO_ID["SHESHA_SHASHTHI_VIKARA"],
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_OTHER"],
                        ]
                    else:
                        legal_mrels = [
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_SVASVAMI"], MOD_REL_TO_ID["SHESHA_SHASHTHI_AVAYAVA"],
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_JANYAJANAKA"], MOD_REL_TO_ID["SHESHA_SHASHTHI_VIKARA"],
                            MOD_REL_TO_ID["SHESHA_SHASHTHI_OTHER"],
                        ]
                    # v7.4 ISSUE-0002 & ISSUE-0004: Agreeing V6+V6 Visheshana (suptasya siMhasya, vAgvidAm janAnAm)!
                    agree_v6_vish = None
                    if (
                        hn["node_vibhakti"] == 6
                        and hn["node_vacana"] == mn["node_vacana"]
                        and hn["node_linga_used"] == mn["node_linga_used"]
                    ):
                        agree_v6_vish = [
                            MOD_REL_TO_ID["VISHESHANA_ATTRIBUTIVE"],
                            MOD_REL_TO_ID["APPOSITION"],
                            MOD_REL_TO_ID["SAMANADHIKARANA_SHARED_ENTITY"],
                        ]
                    h2_h.append(h_i); h2_m.append(ext_m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, real_m_i, legal_mrels, is_shadow, ext_m_i, agree_v6_vish))
                elif (
                    mvb == 3
                    and has_any_v6
                    and (
                        hn["krt_class_str"] == "LYUT_GHAN_KTIN"
                        or (hn["node_ont_mh"][O11_ID_H2] > 0.5 and hn["stem_slp1"].endswith(("ana", "aRa")))
                    )
                ):
                    # v7.5 WS-5C: Panini 2.3.66 ubhayaprAptau karmaRi — LYUT action noun governs V3 KARTA alongside V6 KARMA!
                    legal_mrels = [MOD_REL_TO_ID["KARTA_2_3_65"]]
                    h2_h.append(h_i); h2_m.append(ext_m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, real_m_i, legal_mrels, is_shadow, ext_m_i, None))
                elif mvb == 7 and mn["node_vacana"] == 3 and is_superlative_adj_node(hn):
                    legal_mrels = [MOD_REL_TO_ID["SHESHA_SHASHTHI_OTHER"]]
                    h2_h.append(h_i); h2_m.append(ext_m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, real_m_i, legal_mrels, is_shadow, ext_m_i, None))
                elif hn["node_vibhakti"] == mvb and hn["node_vacana"] == mn["node_vacana"] and hn["node_linga_used"] == mn["node_linga_used"]:
                    # v7.5 WS-5C: Contrastive `na` antonymous V1 nominals (`satyam ... na anftam`) are NEVER Visheshana of each other!
                    if has_neg and mvb == 1 and _is_antonym_pair(hn["stem_slp1"], mn["stem_slp1"]):
                        continue
                    legal_mrels = [
                        MOD_REL_TO_ID["VISHESHANA_ATTRIBUTIVE"],
                        MOD_REL_TO_ID["VIDHEYA_VISHESHANA"],
                        MOD_REL_TO_ID["APPOSITION"],
                        MOD_REL_TO_ID["SAMANADHIKARANA_SHARED_ENTITY"],
                    ]
                    h2_h.append(h_i); h2_m.append(ext_m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, real_m_i, legal_mrels, is_shadow, ext_m_i, None))

        for m_i in assignable:
            _enum_h2_for_mod(m_i, m_i, nodes[m_i], False)
            if m_i in canon_shadow_info:
                s_ext, _, alt_nd = canon_shadow_info[m_i]
                if alt_nd["node_vibhakti"] == 6 or (alt_nd["node_vibhakti"] == 2 and alt_nd["node_linga_used"] != nodes[m_i]["node_linga_used"]):
                    _enum_h2_for_mod(m_i, s_ext, alt_nd, True)

        # --- PASS 1: NEURAL HEAD 1 + HEAD 2 SCORING ---
        dummy_k = np.zeros((1, 1), dtype=np.int64)
        dummy_a = np.zeros((1, 1, 1), dtype=np.int64)
        dummy_r = np.zeros((1, 1, 1), dtype=np.int64)
        dummy_sm = np.zeros((1, 1, 1), dtype=bool)
        dummy_cm = np.zeros((1, 1), dtype=bool)

        h1_yog, h1_role_l, h2_att, h2_rel_l, _ = self._run_neural(
            node_tensors, h1_k, h1_a, h1_r, h2_h, h2_m, h2_fl,
            dummy_k, dummy_a, dummy_r, dummy_sm, dummy_cm,
        )

        # Build per-token candidate option lists: (kind, parent_idx, label, raw_score, prob)
        options_per_tok: Dict[int, List[Tuple[str, int, str, float, float]]] = defaultdict(list)
        shadow_opt_map: Dict[Tuple[int, str, int, str], int] = {}  # (real_a_i, kind, parent, label) -> ext_node_idx
        h1_prob_map: Dict[Tuple[int, int, str], float] = {}

        for idx_p, (k_i, a_i, r_str, legal_rids, is_sh, ext_a_i) in enumerate(h1_meta):
            rid = EDGE_LABEL_TO_ID[r_str]
            yog_s = float(h1_yog[idx_p])
            lsm = _log_softmax_masked(h1_role_l[idx_p], legal_rids) if len(legal_rids) > 1 else {rid: 0.0}
            sc = yog_s + 0.55 * lsm[rid]
            prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, yog_s))))
            h1_prob_map[(k_i, a_i, r_str)] = prob
            options_per_tok[a_i].append(("KRIYA", k_i, r_str, sc, prob))
            if is_sh:
                shadow_opt_map[(a_i, "KRIYA", k_i, r_str)] = ext_a_i

        for idx_p, (h_i, m_i, legal_mrels, is_sh, ext_m_i, agree_v6_vish) in enumerate(h2_meta):
            att_s = float(h2_att[idx_p])
            rel_logits = h2_rel_l[idx_p]
            prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, att_s))))

            # Emit primary Shashthi / modifier option
            all_legal_for_lsm = list(legal_mrels) + (list(agree_v6_vish) if agree_v6_vish else [])
            lsm_all = _log_softmax_masked(rel_logits, [0] + all_legal_for_lsm)
            best_mrid = max(legal_mrels, key=lambda r: float(rel_logits[r]))
            sc = att_s + 0.45 * (lsm_all[best_mrid] - lsm_all[0])
            mrel_str = ID_TO_MOD_REL[best_mrid]
            mn_used = nodes_ext[ext_m_i]
            if mrel_str == "KARMA_2_3_65":
                out_label = "KARMA"
            elif mrel_str == "KARTA_2_3_65":
                out_label = "KARTA"
            elif (
                mrel_str == "SHESHA_SHASHTHI_OTHER"
                and mn_used["node_vibhakti"] in (6, 7)
                and mn_used["node_vacana"] == 3
                and is_superlative_adj_node(nodes[h_i])
            ):
                out_label = "NIRDHARANA"
            else:
                out_label = mrel_str
            options_per_tok[m_i].append(("MOD", h_i, out_label, sc, prob))
            if is_sh:
                shadow_opt_map[(m_i, "MOD", h_i, out_label)] = ext_m_i

            # v7.6 Gap 4 (Panini 2.3.65/2.3.66): Also expose KARMA_2_3_65 on LYUT action nouns so 2.3.66
            # ubhayaprAptau karmaRi (V6 KARMA + V3 KARTA) competes cleanly against generic SHESHA_SHASHTHI!
            k2365_id = MOD_REL_TO_ID["KARMA_2_3_65"]
            if (
                nodes[h_i]["krt_class_str"] == "LYUT_GHAN_KTIN"
                and k2365_id in legal_mrels
                and best_mrid != k2365_id
            ):
                sc_k = att_s + 0.45 * (lsm_all[k2365_id] - lsm_all[0])
                options_per_tok[m_i].append(("MOD", h_i, "KARMA", sc_k, prob))
                if is_sh:
                    shadow_opt_map[(m_i, "MOD", h_i, "KARMA")] = ext_m_i

            # v7.4 ISSUE-0002 & ISSUE-0004: Also emit agreeing V6+V6 Visheshana option from the SAME H2 call!
            if agree_v6_vish:
                best_vrid = max(agree_v6_vish, key=lambda r: float(rel_logits[r]))
                sc_v = att_s + 0.45 * (lsm_all[best_vrid] - lsm_all[0])
                v_label = ID_TO_MOD_REL[best_vrid]
                options_per_tok[m_i].append(("MOD", h_i, v_label, sc_v, prob))
                if is_sh:
                    shadow_opt_map[(m_i, "MOD", h_i, v_label)] = ext_m_i

        # --- RAW MODE: PURE NEURAL ARGMAX PER TOKEN (ZERO AKANKSHA / ZERO HEAD 3!) ---
        if mode == "raw":
            chosen = {}
            for a_i in assignable:
                opts = options_per_tok.get(a_i)
                if opts:
                    best = max(opts, key=lambda x: x[3])
                    chosen[a_i] = best
                    if (a_i, best[0], best[1], best[2]) in shadow_opt_map and a_i in canon_shadow_info:
                        _, alt_ci, alt_nd = canon_shadow_info[a_i]
                        sel_cands[canon_to_orig[a_i]] = alt_ci
                        nodes[a_i] = alt_nd
            out_raw = self._build_output_dict(
                rec, canon_to_orig, sel_cands, nodes, main_kriyas, fixed_edges, chosen,
                raw_h1_count=len(h1_meta), raw_h2_count=len(h2_meta), used_h3=False,
            )
            return out_raw, sum(v[3] for v in chosen.values())

        # --- STAGE 3/4: EXACT GLOBAL AKANKSHA ASSIGNMENT SOLVER (BEAM / BRANCH-AND-BOUND) ---
        assign_order = sorted(assignable)
        pruned_opts = {
            a_i: sorted(options_per_tok[a_i], key=lambda x: -x[3])[:10]
            for a_i in assign_order if options_per_tok.get(a_i)
        }
        active_assign = [a_i for a_i in assign_order if a_i in pruned_opts]

        BEAM_W = 32
        beam: List[Tuple[float, Dict[int, Tuple[str, int, str, float, float]]]] = [(0.0, {})]

        fixed_parent_map = {d_c: s_c for s_c, d_c, _, _ in fixed_edges}
        SAME_CASE_VISH_RELS = {
            "VISHESHANA_ATTRIBUTIVE", "APPOSITION", "SAMANADHIKARANA_SHARED_ENTITY",
        }
        O1_ID_S = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
        O2_ID_S = ONTOLOGY_TO_ID["O2_ANIMAL_PRANI"]
        O10_ID_S = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
        TRI_ID_S = LINGA_BASE_TO_ID["TRI"]

        def _is_same_case_vish(parent_idx: int, child_idx: int, lbl: str) -> bool:
            if lbl not in SAME_CASE_VISH_RELS or parent_idx < 0 or child_idx < 0:
                return False
            pv = nodes[parent_idx]["node_vibhakti"]
            cv = nodes[child_idx]["node_vibhakti"]
            return pv > 0 and pv == cv

        def _is_pure_superlative_adj(nd: dict) -> bool:
            return is_superlative_adj_node(nd) and nd["node_ont_mh"][O1_ID_S] < 0.5

        def _is_concrete_visheshya_noun(nd: dict) -> bool:
            if is_superlative_adj_node(nd) or nd["node_ont_mh"][O10_ID_S] > 0.5:
                return False
            ont_m = nd["node_ont_mh"]
            return bool(float(np.sum(ont_m)) > 0.5)

        def _is_qualifier_v6(nd: dict) -> bool:
            return bool(
                is_upapada_kvip_qualifier_node(nd)
                or is_possessive_taddhita_adj_node(nd)
                or bool(nd.get("is_compound_qualifier"))
                or bool(nd.get("is_structural_bahuvrihi"))
                or nd["node_ont_mh"][O10_ID_S] > 0.5
                or nd["node_linga_base"] == TRI_ID_S
            )

        def _is_concrete_group_v6(nd: dict) -> bool:
            if _is_qualifier_v6(nd):
                return False
            return bool(
                nd["stem_slp1"] in CONCRETE_GROUP_NOUN_STEMS
                or nd["stem_slp1"] in ("tad", "etad", "idam", "yad")
                or nd["node_ont_mh"][O1_ID_S] > 0.5
                or nd["node_ont_mh"][O2_ID_S] > 0.5
            )

        def _is_non_head_qualifier(nd: dict) -> bool:
            if nd["krt_class_str"] in ("KRITYA_TAVYAT_ANIYAR_YAT", "SHATRI", "SHANAC"):
                return True
            if nd["stem_slp1"] in ("Adya", "praTama", "dvitIya", "tftIya"):
                return True
            if bool(nd.get("is_structural_bahuvrihi")) or bool(nd.get("is_compound_qualifier")):
                return nd["node_ont_mh"][O1_ID_S] < 0.5
            if _is_pure_superlative_adj(nd):
                return True
            if (nd["node_linga_base"] == TRI_ID_S or nd["node_ont_mh"][O10_ID_S] > 0.5) and nd["node_ont_mh"][O1_ID_S] < 0.5:
                return True
            return False

        O6_ID_S = ONTOLOGY_TO_ID["O6_PLACE_SPACE"]
        nonv7_shatri_set = set(nonv7_shatri)

        def _creates_cycle(asgn: dict, child: int, parent: int) -> bool:
            cur = parent
            seen = {child}
            while cur >= 0:
                if cur in seen:
                    return True
                seen.add(cur)
                if cur in asgn and asgn[cur][0] != "ROOT":
                    cur = asgn[cur][1]
                elif cur in fixed_parent_map:
                    cur = fixed_parent_map[cur]
                else:
                    break
            return False

        def _violates_hard_invariant(asgn: dict, a_i: int, opt: Tuple[str, int, str, float, float]) -> bool:
            kind, parent, label, _, _ = opt
            if kind == "ROOT":
                return False
            if _creates_cycle(asgn, a_i, parent):
                return True
            if kind == "KRIYA":
                kn = nodes[parent]
                cur_roles = [v[2] for v in asgn.values() if v[0] == "KRIYA" and v[1] == parent]
                if label in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA", "VIDHEYA_KARMA") and (kn["karmakatva_str"] == "AKARMAKA" or kn["abhihita_str"] == "BHAVA"):
                    return True  # HARD INV-11: zero KARMA on AKARMAKA / BHAVE!
                is_dvik_karmani = (kn["karmakatva_str"] == "DVIKARMAKA" and kn["abhihita_str"] == "KARMA")
                if label in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA"):
                    if is_dvik_karmani:
                        # WS-5A (Panini 1.4.51): In Karmani passive of Dvikarmaka verbs (`SizyeRa guruH praSnaM pfcCyate`),
                        # allow at most ONE V1 Abhihita Karma AND at most ONE V2 Anukta Karma simultaneously!
                        a_vib = nodes[a_i]["node_vibhakti"]
                        cur_karma_items = [
                            (c_i, v[2], nodes[c_i]["node_vibhakti"])
                            for c_i, v in asgn.items()
                            if v[0] == "KRIYA" and v[1] == parent and v[2] in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")
                        ]
                        if not has_coord:
                            if any(vb_c == a_vib for _, _, vb_c in cur_karma_items):
                                return True
                            if label == "KARMA" and any(r_c in ("PRADHANA_KARMA", "GAUNA_KARMA") for _, r_c, _ in cur_karma_items):
                                return True
                            if label in ("PRADHANA_KARMA", "GAUNA_KARMA") and any(r_c == "KARMA" for _, r_c, _ in cur_karma_items):
                                return True
                            if label == "PRADHANA_KARMA" and any(r_c == "PRADHANA_KARMA" for _, r_c, _ in cur_karma_items):
                                return True
                            if label == "GAUNA_KARMA" and any(r_c == "GAUNA_KARMA" for _, r_c, _ in cur_karma_items):
                                return True
                    else:
                        if label == "KARMA":
                            if not has_coord and any(r in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA") for r in cur_roles):
                                return True
                        elif label == "PRADHANA_KARMA":
                            if "PRADHANA_KARMA" in cur_roles or "KARMA" in cur_roles:
                                return True
                        elif label == "GAUNA_KARMA":
                            if "GAUNA_KARMA" in cur_roles or "KARMA" in cur_roles:
                                return True
                elif label == "VIDHEYA_KARMA":
                    if not has_coord and "VIDHEYA_KARMA" in cur_roles:
                        return True
                elif label == "PRAYOJYA_KARTA" and "PRAYOJYA_KARTA" in cur_roles:
                    return True
                elif label in ("KARTA", "PRAYOJAKA_KARTA"):
                    if not has_coord and any(v[1] == parent and v[2] in ("KARTA", "PRAYOJAKA_KARTA") for v in asgn.values()):
                        return True  # HARD INV-02: unique KARTA unless coordinated!
                    # v7.6 Gap 3: On an active copula (`as`/`BU`) with an interrogative/personal/demonstrative
                    # pronoun subject (`kaH`, `ke`, `saH`, `ayam`, `tvam`, `aham`), `ca` coordinates descriptive
                    # VIDHEYA_VISHESHANA predicates — NEVER extra KARTA co-subjects!
                    if (
                        has_coord
                        and kn["abhihita_str"] == "KARTA"
                        and (kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001") or kn.get("root_slp1") in ("as", "BU"))
                    ):
                        _COP_PRONS = {"kim", "tad", "etad", "idam", "yad", "asmad", "yuzmad"}
                        existing_kartas = [
                            c_i for c_i, v in asgn.items()
                            if v[0] == "KRIYA" and v[1] == parent and v[2] in ("KARTA", "PRAYOJAKA_KARTA")
                        ]
                        if existing_kartas and (
                            nodes[a_i]["stem_slp1"] in _COP_PRONS
                            or any(nodes[ek]["stem_slp1"] in _COP_PRONS for ek in existing_kartas)
                        ):
                            return True
                elif label == "VIDHEYA_VISHESHANA":
                    if not has_coord and "VIDHEYA_VISHESHANA" in cur_roles:
                        return True
            elif kind == "MOD":
                if nodes[parent]["krt_class_str"] == "TRIN_NVUL" and label == "KARMA":
                    if not has_coord and any(v[0] == "MOD" and v[1] == parent and v[2] == "KARMA" for v in asgn.values()):
                        return True
                elif label == "KARTA":
                    if not has_coord and any(v[1] == parent and v[2] in ("KARTA", "PRAYOJAKA_KARTA") for v in asgn.values()):
                        return True
                elif label == "NIRDHARANA":
                    # v7.4 ISSUE-0004: HARD Unique 2.3.41 NIRDHARANA Invariant per superlative head (unless ca/vA)!
                    if not has_coord and any(v[0] == "MOD" and v[1] == parent and v[2] == "NIRDHARANA" for v in asgn.values()):
                        return True
                if _is_same_case_vish(parent, a_i, label):
                    if (
                        parent in asgn
                        and asgn[parent][0] == "MOD"
                        and _is_same_case_vish(asgn[parent][1], parent, asgn[parent][2])
                    ):
                        return True
                    if any(
                        c_opt[0] == "MOD" and c_opt[1] == a_i and _is_same_case_vish(a_i, c_i, c_opt[2])
                        for c_i, c_opt in asgn.items()
                    ):
                        return True
            return False

        for a_i in active_assign:
            next_beam = []
            opts_a = list(pruned_opts[a_i])
            if not live_kriyas and nodes[a_i]["node_vibhakti"] == 1:
                opts_a.append(("ROOT", -1, "ROOT", 0.0, 1.0))
            elif (
                has_neg
                and nodes[a_i]["node_vibhakti"] == 1
                and any(
                    o_i != a_i
                    and nodes[o_i]["node_vibhakti"] == 1
                    and _is_antonym_pair(nodes[a_i]["stem_slp1"], nodes[o_i]["stem_slp1"])
                    for o_i in range(T)
                )
            ):
                opts_a.append(("ROOT", -1, "ROOT", -4.0, 1.0))

            for base_sc, asgn in beam:
                for opt in opts_a:
                    kind, parent, label, sc, prob = opt
                    if kind == "ROOT":
                        new_asgn = dict(asgn)
                        new_asgn[a_i] = opt
                        next_beam.append((base_sc + sc, new_asgn))
                        continue
                    if _violates_hard_invariant(asgn, a_i, opt):
                        continue
                    pen = 0.0
                    if kind == "KRIYA":
                        cur_roles = [v[2] for v in asgn.values() if v[0] == "KRIYA" and v[1] == parent]
                        if label in cur_roles and label in ("KARANA", "SAMPRADANA", "APADANA", "ADHIKARANA_AUPASHLESHIKA"):
                            # WS-4B: Uncoordinated same-case O6_PLACE_SPACE V7.SG (`Darmakzetre kurukzetre`) prefers apposition!
                            if (
                                not has_coord
                                and label == "ADHIKARANA_AUPASHLESHIKA"
                                and nodes[a_i]["node_vibhakti"] == 7
                                and nodes[a_i]["node_ont_mh"][O6_ID_S] > 0.5
                                and any(
                                    v[0] == "KRIYA" and v[1] == parent and v[2] == "ADHIKARANA_AUPASHLESHIKA"
                                    and nodes[c_i]["node_vibhakti"] == 7 and nodes[c_i]["node_vacana"] == nodes[a_i]["node_vacana"]
                                    and nodes[c_i]["node_linga_used"] == nodes[a_i]["node_linga_used"]
                                    and nodes[c_i]["node_ont_mh"][O6_ID_S] > 0.5
                                    for c_i, v in asgn.items()
                                )
                            ):
                                pen -= 3.8
                            else:
                                pen -= 1.2
                    new_asgn = dict(asgn)
                    new_asgn[a_i] = opt
                    next_beam.append((base_sc + sc + pen, new_asgn))
            if not next_beam:
                # v7.4 ISSUE-0003 Sec 3.4: Duplicate-Slot Fallback Guard!
                # Enforce ALL hard Paninian invariants (INV-02 unique KARTA, unique KARMA, INV-11 AKARMAKA,
                # unique 2.3.41 NIRDHARANA, Star-on-Visheshya), routing cleanly to KRIYA_VISHESHANA/SHESHA or ROOT!
                for base_sc, asgn in beam:
                    chosen_fb = None
                    for opt in pruned_opts[a_i]:
                        if not _violates_hard_invariant(asgn, a_i, opt):
                            chosen_fb = opt
                            break
                    new_asgn = dict(asgn)
                    if chosen_fb is not None:
                        new_asgn[a_i] = chosen_fb
                        next_beam.append((base_sc + chosen_fb[3] - 4.0, new_asgn))
                    else:
                        new_asgn[a_i] = ("ROOT", -1, "ROOT", -4.0, 1.0)
                        next_beam.append((base_sc - 4.0, new_asgn))
            next_beam.sort(key=lambda x: -x[0])
            beam = next_beam[:BEAM_W]

        # Global Post-Assignment Akanksha Satisfaction Scoring & Cycle Elimination
        scored_cands = []
        trin_nvul_heads = [i for i, n in enumerate(nodes) if n["krt_class_str"] == "TRIN_NVUL"]
        kritya_heads = [i for i, n in enumerate(nodes) if n["krt_class_str"] == "KRITYA_TAVYAT_ANIYAR_YAT"]
        lyut_heads = [
            i for i, n in enumerate(nodes)
            if n["krt_class_str"] == "LYUT_GHAN_KTIN"
            or (n["node_ont_mh"][O11_ID_H2] > 0.5 and n["stem_slp1"].endswith(("ana", "aRa")))
        ]
        shatri_set = set(sakarmaka_nonv7_shatri)
        for raw_sc, asgn in beam:
            has_cycle = False
            for a_i in asgn:
                seen = {a_i}
                cur = a_i
                while cur in asgn and asgn[cur][0] == "MOD":
                    nxt = asgn[cur][1]
                    if nxt in seen:
                        has_cycle = True
                        break
                    seen.add(nxt)
                    cur = nxt
                if has_cycle:
                    break
            if has_cycle:
                continue

            ak_bonus = 0.0
            for k_i in live_kriyas:
                kn = nodes[k_i]
                k_role_list = [v[2] for v in asgn.values() if v[0] == "KRIYA" and v[1] == k_i]
                k_roles = set(k_role_list)
                k_rt_s = kn.get("root_slp1") or ""
                if kn["karmakatva_str"] == "SAKARMAKA" and ("KARMA" in k_roles or "PRADHANA_KARMA" in k_roles):
                    ak_bonus += 1.0 if k_i in shatri_set else 2.2
                # v7.6 Gap 4 (Panini 1.4.33-37): Sampradana-expecting verbs (ruc, svad, SlAG, spfh, bare kruD/druh, dA)
                if k_rt_s in SAMPRADANA_EXPECTING_ROOTS and not (k_rt_s in ("kruD", "druh") and kn.get("upasargas")):
                    if "SAMPRADANA" in k_roles:
                        ak_bonus += 3.2
                if kn["karmakatva_str"] == "DVIKARMAKA":
                    if kn["abhihita_str"] == "KARMA":
                        # WS-5A (Panini 1.4.51): Karmani passive Dvikarmaka completeness (V1 Abhihita + V2 Anukta Karma!)
                        k_karma_vibs = {
                            nodes[c_i]["node_vibhakti"]
                            for c_i, v in asgn.items()
                            if v[0] == "KRIYA" and v[1] == k_i and v[2] in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")
                        }
                        if 1 in k_karma_vibs and 2 in k_karma_vibs:
                            ak_bonus += 3.0
                        elif k_karma_vibs:
                            ak_bonus += 1.5
                    elif "PRADHANA_KARMA" in k_roles and "GAUNA_KARMA" in k_roles:
                        ak_bonus += 3.0
                    elif "PRAYOJYA_KARTA" in k_roles and "KARMA" in k_roles:
                        ak_bonus += 5.5 if "nic" in kn["sanadi"] else 3.0
                    elif "KARMA" in k_roles:
                        ak_bonus += 1.0 if k_i in shatri_set else 2.2
                    elif "PRADHANA_KARMA" in k_roles or "GAUNA_KARMA" in k_roles:
                        ak_bonus -= 2.0
                # WS-5C (position-free): Contrastive `na` + `eva` with privative antonym pair (`satyam eva jayate na anftam`):
                # prefer the positive member (`satya`) over its privative `a-/an-` counterpart (`anfta`) for KARTA!
                if has_neg and "KARTA" in k_roles and any(n["stem_slp1"] == "eva" for n in nodes):
                    for c_i, v in asgn.items():
                        if v[0] == "KRIYA" and v[1] == k_i and v[2] == "KARTA":
                            st_k = nodes[c_i]["stem_slp1"]
                            if st_k.startswith(("a", "an")) and any(
                                o_i != c_i
                                and nodes[o_i]["node_vibhakti"] == 1
                                and not nodes[o_i]["stem_slp1"].startswith(("a", "an"))
                                and _is_antonym_pair(st_k, nodes[o_i]["stem_slp1"])
                                for o_i in range(T)
                            ):
                                ak_bonus -= 6.0
                # WS-5B: VIDHEYA_KARMA requires a primary KARMA on the same Kriya (never orphaned!)
                if "VIDHEYA_KARMA" in k_roles:
                    if any(r in k_roles for r in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")):
                        ak_bonus += 1.8
                    else:
                        ak_bonus -= 12.0
                if kn["abhihita_str"] in ("KARMA", "BHAVA") and "KARTA" in k_roles:
                    ak_bonus += 2.2
                if k_i in sati_parts and ("KARTA" in k_roles or "KARMA" in k_roles):
                    ak_bonus += 2.8
                # v7.2 Gap C.2 + v7.4 ISSUE-0003 Sec 3.2 + v7.6 Gap 3: Copula as/BU KARTA + VIDHEYA_VISHESHANA completeness!
                is_active_cop = (
                    kn["abhihita_str"] == "KARTA"
                    and (kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001") or kn.get("root_slp1") in ("as", "BU"))
                )
                if is_active_cop:
                    has_loc_pred = any(
                        r.startswith("ADHIKARANA_") for r in k_roles
                    )
                    if "KARTA" in k_roles:
                        ak_bonus += 2.2
                    if "VIDHEYA_VISHESHANA" in k_roles and "KARTA" not in k_roles:
                        ak_bonus -= 18.0
                    elif "VIDHEYA_VISHESHANA" in k_roles and "KARTA" in k_roles:
                        # Non-locative copula predication completeness (devadattaH kARaH asti,
                        # kavizu kAlidAsaH SrezWaH asti) vs existential-locative (vIro rAmaH vane asti)
                        ak_bonus += 2.4 if has_loc_pred else 6.5
                        # v7.6 Gap 3: On a copula clause with an interrogative/personal pronoun (`kim/tad/etad/idam/yad`),
                        # the pronoun is KARTA and descriptive epithets/Bahuvrihis are VIDHEYA_VISHESHANA!
                        _COP_PRONS_AK = {"kim", "tad", "etad", "idam", "yad", "asmad", "yuzmad"}
                        karta_cs = [c_i for c_i, v in asgn.items() if v[0] == "KRIYA" and v[1] == k_i and v[2] == "KARTA"]
                        vid_cs = [c_i for c_i, v in asgn.items() if v[0] == "KRIYA" and v[1] == k_i and v[2] == "VIDHEYA_VISHESHANA"]
                        if any(nodes[vc]["stem_slp1"] in _COP_PRONS_AK for vc in vid_cs) and not any(nodes[kc]["stem_slp1"] in _COP_PRONS_AK for kc in karta_cs):
                            ak_bonus -= 8.0
                        if (
                            not any(nodes[kc]["stem_slp1"] in _COP_PRONS_AK for kc in karta_cs)
                            and any(
                                v[0] == "MOD" and v[1] in karta_cs
                                and nodes[c_i]["stem_slp1"] in _COP_PRONS_AK
                                and nodes[v[1]]["node_ont_mh"][O10_ID_S] > 0.5
                                and nodes[v[1]]["node_ont_mh"][O1_ID_S] < 0.5
                                for c_i, v in asgn.items()
                            )
                        ):
                            ak_bonus -= 8.0
                        if has_coord and len(vid_cs) >= 2 and len(karta_cs) == 1:
                            ak_bonus += 3.5 * len(vid_cs)
                        # WS-4B: On copula with concrete O1 + TRIN_NVUL (`kaviH kAvyasya racayitA asti`),
                        # concrete O1 is KARTA and TRIN_NVUL is VIDHEYA_VISHESHANA!
                        for c_i, v in asgn.items():
                            if v[0] == "KRIYA" and v[1] == k_i and v[2] == "KARTA" and nodes[c_i]["krt_class_str"] == "TRIN_NVUL":
                                if any(
                                    v2[0] == "KRIYA" and v2[1] == k_i and v2[2] == "VIDHEYA_VISHESHANA"
                                    and nodes[c2]["krt_class_str"] != "TRIN_NVUL" and nodes[c2]["node_ont_mh"][O1_ID_S] > 0.5
                                    for c2, v2 in asgn.items()
                                ):
                                    ak_bonus -= 4.0
                # v7.4 ISSUE-0003 Sec 3.3: Symmetric coordination (ca / vA) parallel Karaka bonus!
                if has_coord:
                    if k_role_list.count("KARTA") >= 2 and not (is_active_cop and kn.get("node_vacana", 1) == 1):
                        ak_bonus += 2.8
                    if k_role_list.count("KARMA") >= 2:
                        ak_bonus += 2.2
            for tn_i in trin_nvul_heads:
                if any(v[0] == "MOD" and v[1] == tn_i and v[2] == "KARMA" for v in asgn.values()):
                    ak_bonus += 1.5
            for kr_i in kritya_heads:
                if any(v[0] == "MOD" and v[1] == kr_i and v[2] == "KARTA" for v in asgn.values()):
                    ak_bonus += 1.5
            # WS-5C & v7.6 Gap 4: Panini 2.3.66 ubhayaprAptau karmaRi (LYUT action noun with V6 KARMA + V3 KARTA)
            for ly_i in lyut_heads:
                has_ly_karma = any(v[0] == "MOD" and v[1] == ly_i and v[2] == "KARMA" for v in asgn.values())
                has_ly_karta = any(v[0] == "MOD" and v[1] == ly_i and v[2] == "KARTA" for v in asgn.values())
                if has_ly_karma and has_ly_karta:
                    ak_bonus += 3.5
                elif has_ly_karma and nodes[ly_i]["krt_class_str"] == "LYUT_GHAN_KTIN":
                    ak_bonus += 1.5

            # Track 2.3.41 NIRDHARANA targets per superlative & WS-4A balanced coordinated modifiers
            nird_children: Dict[int, List[int]] = defaultdict(list)
            vish_mods_by_head: Dict[int, int] = defaultdict(int)
            for a_i, opt in asgn.items():
                if opt[0] == "MOD" and opt[2] == "NIRDHARANA":
                    nird_children[opt[1]].append(a_i)
                if opt[0] == "MOD" and _is_same_case_vish(opt[1], a_i, opt[2]):
                    h_i = opt[1]
                    vish_mods_by_head[h_i] += 1
                    # WS-4B + WS-3B + WS-1A: Concrete noun is ALWAYS Visheshya head over superlative / KRITYA / SHATRI / pure O10 qualifier!
                    if _is_non_head_qualifier(nodes[h_i]) and _is_concrete_visheshya_noun(nodes[a_i]) and nodes[a_i]["krt_class_str"] not in ("KRITYA_TAVYAT_ANIYAR_YAT", "SHATRI", "SHANAC"):
                        ak_bonus -= 6.0
                    if h_i in asgn and asgn[h_i][0] == "MOD" and _is_same_case_vish(asgn[h_i][1], h_i, asgn[h_i][2]):
                        ak_bonus -= 15.0
                    # v7.4 ISSUE-0004 + v7.5 WS-1B: Concrete/Pronoun V6 head -> Qualifier V6 (NEVER Qualifier -> Head!)
                    if nodes[h_i]["node_vibhakti"] == 6 and nodes[a_i]["node_vibhakti"] == 6:
                        if _is_qualifier_v6(nodes[h_i]) and _is_concrete_group_v6(nodes[a_i]):
                            ak_bonus -= 6.0
                    # v7.4 ISSUE-0003 Sec 3.3: Under ca/vA coordination, discourage concrete O1 -> O1 Visheshana
                    # (e.g. `rAmaH vA kfzRaH vA gacCati`: kfzRaH is coordinated KARTA, NOT adjective of rAmaH!)
                    if has_coord and nodes[h_i]["node_ont_mh"][O1_ID_S] > 0.5 and nodes[a_i]["node_ont_mh"][O1_ID_S] > 0.5:
                        ak_bonus -= 3.5

            # WS-4A: Balanced 1-to-1 modifier pairing across coordinated sibling nouns of identical (vib, vac, linga)!
            # Prevents greedy 2-on-1 adjective stacking when >= 2 coordinated nouns share (vib, vac, linga) (position-free!).
            if has_coord:
                coord_sib_groups: Dict[Tuple[int, str, int, int, int], List[int]] = defaultdict(list)
                for c_i, opt_c in asgn.items():
                    if opt_c[0] == "KRIYA" and _is_concrete_visheshya_noun(nodes[c_i]):
                        nd_c = nodes[c_i]
                        sig_c = (opt_c[1], opt_c[2], nd_c["node_vibhakti"], nd_c["node_vacana"], nd_c["node_linga_used"])
                        coord_sib_groups[sig_c].append(c_i)
                for sibs in coord_sib_groups.values():
                    if len(sibs) >= 2:
                        counts = [vish_mods_by_head.get(s_i, 0) for s_i in sibs]
                        if min(counts) == 0 and max(counts) >= 2:
                            ak_bonus -= 2.4 * sum(max(0, c - 1) for c in counts)

            # v7.4 ISSUE-0004: Prefer concrete group noun (janAnAm) for unique 2.3.41 NIRDHARANA slot
            # with agreeing qualifier (vAgvidAm) attached to it as VISHESHANA_ATTRIBUTIVE!
            O2_ID_S = ONTOLOGY_TO_ID["O2_ANIMAL_PRANI"]
            for sup_i, c_list in nird_children.items():
                # Panini 2.3.41 Ontological Category Consistency (samAnajAtIya):
                # If a superlative (`varizWam`) selects from an animate O1/O2 group (`dvijAnAm`, `vAgvidAm`),
                # the noun it modifies (`vasizWam` vs `praSnam`) MUST match that animate category!
                if sup_i in asgn and asgn[sup_i][0] == "MOD" and _is_same_case_vish(asgn[sup_i][1], sup_i, asgn[sup_i][2]):
                    sup_head = asgn[sup_i][1]
                    sh_anim = (
                        nodes[sup_head]["node_ont_mh"][O1_ID_S] > 0.5
                        or nodes[sup_head]["node_ont_mh"][O2_ID_S] > 0.5
                    )
                    for c_i in c_list:
                        cg_anim = (
                            nodes[c_i]["node_ont_mh"][O1_ID_S] > 0.5
                            or nodes[c_i]["node_ont_mh"][O2_ID_S] > 0.5
                        )
                        if cg_anim and not sh_anim:
                            ak_bonus -= 6.0
                for c_i in c_list:
                    cn_c = nodes[c_i]
                    if _is_concrete_group_v6(cn_c):
                        has_qual_mod = any(
                            opt_q[0] == "MOD" and opt_q[1] == c_i and opt_q[2] in SAME_CASE_VISH_RELS and _is_qualifier_v6(nodes[q_i])
                            for q_i, opt_q in asgn.items()
                        )
                        if has_qual_mod:
                            ak_bonus += 3.5
                    elif _is_qualifier_v6(cn_c):
                        # If a concrete agreeing V6/3 group noun ALSO exists in sentence, prefer it over qualifier!
                        has_other_concrete_v63 = any(
                            other_i != c_i
                            and nodes[other_i]["node_vibhakti"] == 6
                            and nodes[other_i]["node_vacana"] == cn_c["node_vacana"]
                            and nodes[other_i]["node_linga_used"] == cn_c["node_linga_used"]
                            and _is_concrete_group_v6(nodes[other_i])
                            for other_i in assignable
                        )
                        if has_other_concrete_v63:
                            ak_bonus -= 4.5

            scored_cands.append((raw_sc + ak_bonus, asgn))

        if not scored_cands:
            scored_cands = beam[:1]
        scored_cands.sort(key=lambda x: -x[0])

        # Deduplicate top-K=4 distinct assignments for Pass 2 Head 3 Sub-Clause Rerank!
        top_k = []
        seen_asgn_sigs = set()
        for sc, asgn in scored_cands:
            sig = tuple((a_i, asgn[a_i][1], asgn[a_i][2]) for a_i in sorted(asgn.keys()))
            if sig not in seen_asgn_sigs:
                seen_asgn_sigs.add(sig)
                top_k.append((sc, asgn))
            if len(top_k) >= 4:
                break

        used_h3 = False
        best_tot_sc = top_k[0][0]
        best_asgn = top_k[0][1]
        kriyas_with_legal_karma = {
            k_i for (k_i, _, r_str, _, _, _) in h1_meta
            if r_str in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")
        }
        optional_empty_kriyas = set(shatri_set) | {
            k_i for k_i in (ktvas + tumuns)
            if nodes[k_i]["karmakatva_str"] == "AKARMAKA" or k_i not in kriyas_with_legal_karma
        }
        non_opt_live = [k_i for k_i in live_kriyas if k_i not in optional_empty_kriyas]
        if len(top_k) >= 2 and len(live_kriyas) >= 2 and self.lambda_h3 > 0.0:
            clause_lists = []
            max_s = 1
            for _, asgn in top_k:
                c_slots = []
                for k_i in live_kriyas:
                    slots = sorted(
                        [
                            (
                                shadow_opt_map.get((a_i, v[0], v[1], v[2]), a_i),
                                EDGE_LABEL_TO_ID[v[2]],
                            )
                            for a_i, v in asgn.items() if v[0] == "KRIYA" and v[1] == k_i
                        ],
                        key=lambda x: (x[1], x[0]),
                    )
                    max_s = max(max_s, len(slots))
                    c_slots.append((k_i, slots))
                clause_lists.append(c_slots)

            should_run_h3 = (len(non_opt_live) >= 2) or all(
                sum(1 for _, sl in c_slots if sl) >= 2 for c_slots in clause_lists
            )
            if should_run_h3:
                C = len(top_k)
                M = len(live_kriyas)
                h3_k = np.zeros((C, M), dtype=np.int64)
                h3_a = np.zeros((C, M, max_s), dtype=np.int64)
                h3_r = np.zeros((C, M, max_s), dtype=np.int64)
                h3_sm = np.zeros((C, M, max_s), dtype=bool)
                h3_cm = np.ones((C, M), dtype=bool)
                for ci, c_slots in enumerate(clause_lists):
                    for mi, (k_i, slots) in enumerate(c_slots):
                        h3_k[ci, mi] = k_i
                        if k_i in optional_empty_kriyas and not slots:
                            h3_cm[ci, mi] = False
                        for si, (a_i, rid) in enumerate(slots):
                            h3_a[ci, mi, si] = a_i
                            h3_r[ci, mi, si] = rid
                            h3_sm[ci, mi, si] = True

                _, _, _, _, h3_coh = self._run_neural(
                    node_tensors, [0], [0], [0], [0], [0], [np.zeros(8, dtype=np.float32)],
                    h3_k, h3_a, h3_r, h3_sm, h3_cm,
                )
                used_h3 = True
                h3_norm = h3_coh - float(np.mean(h3_coh))
                best_tot = -1e9
                for ci, (sc, asgn) in enumerate(top_k):
                    tot = sc + self.lambda_h3 * float(h3_norm[ci])
                    if tot > best_tot:
                        best_tot = tot
                        best_tot_sc = tot
                        best_asgn = asgn

        # Final v7.2 Gap C.2 safety invariant: active 3rd-person as/BU NEVER emits an orphaned
        # VIDHEYA_VISHESHANA without a KARTA (even on unseen OOV stems!).
        for k_i in live_kriyas:
            kn = nodes[k_i]
            if (
                kn["abhihita_str"] == "KARTA"
                and kn.get("purusha", 1) == 1
                and (kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001") or kn.get("root_slp1") in ("as", "BU"))
            ):
                vid_args = [
                    a_i for a_i, v in best_asgn.items()
                    if v[0] == "KRIYA" and v[1] == k_i and v[2] == "VIDHEYA_VISHESHANA"
                ]
                has_karta_k = any(
                    v[0] == "KRIYA" and v[1] == k_i and v[2] in ("KARTA", "PRAYOJAKA_KARTA")
                    for v in best_asgn.values()
                )
                if vid_args and not has_karta_k:
                    best_va = max(vid_args, key=lambda a_i: (h1_prob_map.get((k_i, a_i, "KARTA"), 0.0), -a_i))
                    old = best_asgn[best_va]
                    best_asgn = dict(best_asgn)
                    best_asgn[best_va] = ("KRIYA", k_i, "KARTA", old[3], h1_prob_map.get((k_i, best_va, "KARTA"), old[4]))

        # Commit winning Shadow V5/V6 candidate reading back into sel_cands & nodes!
        for a_i, opt in best_asgn.items():
            if (a_i, opt[0], opt[1], opt[2]) in shadow_opt_map and a_i in canon_shadow_info:
                _, alt_ci, alt_nd = canon_shadow_info[a_i]
                sel_cands[canon_to_orig[a_i]] = alt_ci
                nodes[a_i] = alt_nd

        # Final v7.3 ISSUE-0001 Star-on-Visheshya Post-Pass Guarantee
        best_asgn = dict(best_asgn)
        for a_i in sorted(best_asgn.keys()):
            opt = best_asgn[a_i]
            if opt[0] == "MOD" and _is_same_case_vish(opt[1], a_i, opt[2]):
                cur = opt[1]
                seen_v = {a_i, cur}
                while (
                    cur in best_asgn
                    and best_asgn[cur][0] == "MOD"
                    and _is_same_case_vish(best_asgn[cur][1], cur, best_asgn[cur][2])
                ):
                    nxt = best_asgn[cur][1]
                    if nxt in seen_v:
                        break
                    seen_v.add(nxt)
                    cur = nxt
                if cur != opt[1]:
                    direct = next(
                        (o for o in options_per_tok.get(a_i, ()) if o[0] == "MOD" and o[1] == cur and o[2] in SAME_CASE_VISH_RELS),
                        ("MOD", cur, opt[2], opt[3], opt[4]),
                    )
                    best_asgn[a_i] = direct

        # --- STAGE 5 (v7.2 Gap B + v7.5 WS-3B): UNIFIED SHARED-AKANKSHA DAG POST-PASS (0 ONNX CHANGES, 0 CYCLES!) ---
        shared_edges_c, dag_acyclic = self._compute_stage5_shared_dag(
            nodes=nodes,
            main_kriyas=main_kriyas,
            primary_main=primary_main,
            ktvas=ktvas,
            tumuns=tumuns,
            sati_parts=sati_parts,
            has_coord=has_coord,
            fixed_edges=fixed_edges,
            best_asgn=best_asgn,
            h1_prob_map=h1_prob_map,
            nonv7_shatri=nonv7_shatri,
        )

        out_dict = self._build_output_dict(
            rec, canon_to_orig, sel_cands, nodes, main_kriyas, fixed_edges, best_asgn,
            raw_h1_count=len(h1_meta), raw_h2_count=len(h2_meta), used_h3=used_h3,
            shared_edges_c=shared_edges_c, dag_acyclic=dag_acyclic, emit_dag_in_edges=emit_dag_in_edges,
        )
        return out_dict, float(best_tot_sc)

    @staticmethod
    def _compute_stage5_shared_dag(
        nodes: List[dict],
        main_kriyas: List[int],
        primary_main: Optional[int],
        ktvas: List[int],
        tumuns: List[int],
        sati_parts: List[int],
        has_coord: bool,
        fixed_edges: List[Tuple[int, int, str, float]],
        best_asgn: Dict[int, Tuple[str, int, str, float, float]],
        h1_prob_map: Dict[Tuple[int, int, str], float],
        shared_karma_thresh: float = 0.70,
        nonv7_shatri: Optional[List[int]] = None,
    ) -> Tuple[List[Tuple[int, int, str, float, str]], bool]:
        """
        Stage 5 Shared-Akanksha DAG Layer (mirrors /vakya/paninigraph_v7_client.js, position-free!).
        Propagates shared participants across secondary/coordinated Kriyas with strict cycle prevention:
          1. samAnakartfka shared KARTA (Panini 3.4.21 ktvA/lyap, 3.3.158 tumun, coordinated ca/vA verbs).
          2. Panini 2.3.37 shared V7 Sati-Saptami subject across multi-Sati-Saptami participles.
          3. Yogyata-gated shared KARMA across chained Sakarmaka Kriyas strictly gated by Pass-1 Head 1
             P(Yogyata(K, KARMA, arg)) >= 0.70 so invalid sharing (e.g. BojanaM -> gacCati) is rejected!
        """
        T = len(nodes)
        adj: Dict[int, set] = defaultdict(set)
        existing_triples = set()
        kriya_roles: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

        for s_c, d_c, lb, _ in fixed_edges:
            adj[s_c].add(d_c)
            existing_triples.add((s_c, d_c, lb))
            kriya_roles[s_c][lb].append(d_c)

        for a_c, (kind, p_c, lb, _, _) in best_asgn.items():
            if kind == "ROOT" or p_c < 0:
                continue
            adj[p_c].add(a_c)
            existing_triples.add((p_c, a_c, lb))
            if kind == "KRIYA":
                kriya_roles[p_c][lb].append(a_c)

        def _is_reachable(start: int, target: int) -> bool:
            if start == target:
                return True
            stack = [start]
            seen = {start}
            while stack:
                u = stack.pop()
                for nxt in adj.get(u, ()):
                    if nxt == target:
                        return True
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return False

        shared_edges_c: List[Tuple[int, int, str, float, str]] = []

        def _try_add(s_c: int, d_c: int, lb: str, pr: float, rule: str) -> bool:
            if s_c == d_c or d_c in adj.get(s_c, ()) or (s_c, d_c, lb) in existing_triples:
                return False
            if _is_reachable(d_c, s_c):
                return False  # Hard guarantee: 0 cycles in DAG!
            adj[s_c].add(d_c)
            existing_triples.add((s_c, d_c, lb))
            kriya_roles[s_c][lb].append(d_c)
            shared_edges_c.append((s_c, d_c, lb, float(pr), rule))
            return True

        def _coord_kartas_compatible(mk_node: dict, karta_indices: List[int]) -> bool:
            """Panini 1.4.105-108 + vacana + V1 agreement for active coordinated COORD_SHARED_KARTA."""
            if not karta_indices:
                return False
            # Active coordinated finite verb MUST share V1 nominative Karta(s), never V3 passive Karta!
            if any(nodes[ak]["node_vibhakti"] != 1 for ak in karta_indices):
                return False
            if not mk_node.get("is_tinanta", False):
                return True
            pur = mk_node.get("purusha", 1)
            stems = [nodes[ak].get("stem_slp1", "") for ak in karta_indices]
            if pur == 3 and "asmad" not in stems:
                return False
            if pur == 2 and "yuzmad" not in stems:
                return False
            if pur == 1 and any(st in ("asmad", "yuzmad") for st in stems):
                return False
            kvac = mk_node.get("node_vacana", 1)
            if len(karta_indices) == 1:
                avac = nodes[karta_indices[0]].get("node_vacana", 1)
                if kvac in (1, 2, 3) and avac in (1, 2, 3) and kvac != avac:
                    return False
            else:
                if kvac == 1:
                    return False
            return True

        # --- Rule 1: samAnakartfka shared KARTA (3.4.21 ktvA/lyap, 3.3.158 tumun, coordinated ca/vA verbs) ---
        primary_kartas: List[int] = []
        if primary_main is not None:
            primary_kartas = sorted(set(kriya_roles[primary_main]["KARTA"] + kriya_roles[primary_main]["PRAYOJAKA_KARTA"]))
        if not primary_kartas:
            for mk in sorted(main_kriyas):
                ks = sorted(set(kriya_roles[mk]["KARTA"] + kriya_roles[mk]["PRAYOJAKA_KARTA"]))
                if ks:
                    primary_kartas = ks
                    break

        if primary_kartas:
            for k_sub in sorted(set(ktvas + tumuns)):
                if k_sub == primary_main:
                    continue
                if kriya_roles[k_sub]["KARTA"] or kriya_roles[k_sub]["PRAYOJAKA_KARTA"]:
                    continue
                rule_s = "3.4.21_SAMANAKARTFKA" if k_sub in ktvas else "3.3.158_TUMUN_KARTA"
                for a_k in primary_kartas:
                    _try_add(k_sub, a_k, "KARTA", 1.0, rule_s)

            if has_coord and len(main_kriyas) >= 2:
                for mk in sorted(main_kriyas):
                    if nodes[mk]["abhihita_str"] != "KARTA":
                        continue
                    if kriya_roles[mk]["KARTA"] or kriya_roles[mk]["PRAYOJAKA_KARTA"]:
                        continue
                    if not _coord_kartas_compatible(nodes[mk], primary_kartas):
                        continue
                    for a_k in primary_kartas:
                        p_k = h1_prob_map.get((mk, a_k, "KARTA"), 0.95)
                        _try_add(mk, a_k, "KARTA", p_k, "COORD_SHARED_KARTA")

        # --- Rule 2: Panini 2.3.37 shared V7 Sati-Saptami subject across multi-Sati-Saptami participles ---
        if len(sati_parts) >= 2:
            sati_subjs: List[Tuple[int, int]] = []
            for k_s in sorted(sati_parts):
                for a_s in sorted(set(kriya_roles[k_s]["KARTA"] + kriya_roles[k_s]["KARMA"])):
                    if nodes[a_s]["node_vibhakti"] == 7:
                        sati_subjs.append((k_s, a_s))
            sati_set = set(sati_parts)
            n_v7_nonpart = sum(
                1 for i, nd in enumerate(nodes)
                if i not in sati_set and nd["node_vibhakti"] == 7 and not nd["is_tinanta"]
            )
            for k_dst in sorted(sati_parts):
                if kriya_roles[k_dst]["KARTA"] or kriya_roles[k_dst]["KARMA"]:
                    continue
                role_dst = "KARMA" if nodes[k_dst]["abhihita_str"] == "KARMA" else "KARTA"
                best_sati = None
                for _, a_s in sati_subjs:
                    if (
                        nodes[a_s]["node_vacana"] == nodes[k_dst]["node_vacana"]
                        and _linga_v7_compat(nodes[a_s]["node_linga_used"], nodes[k_dst]["node_linga_used"])
                    ):
                        p_sati = h1_prob_map.get((k_dst, a_s, role_dst), 0.0)
                        if p_sati >= 0.35 or n_v7_nonpart == 1:
                            cand_key = (p_sati, -a_s)
                            if best_sati is None or cand_key > best_sati[0]:
                                best_sati = (cand_key, a_s, max(p_sati, 0.5) if p_sati > 0 else 1.0)
                if best_sati is not None:
                    _, a_s, p_use = best_sati
                    _try_add(k_dst, a_s, role_dst, p_use, "2.3.37_SHARED_SATI_SAPTAMI")

        # --- Rule 3: Yogyata-gated shared KARMA across chained Sakarmaka Kriyas (P >= 0.70) ---
        if has_coord and len(main_kriyas) >= 2:
            chain_kriyas = sorted(set(main_kriyas + ktvas + tumuns))
        else:
            chain_kriyas = sorted(set(([primary_main] if primary_main is not None else []) + ktvas + tumuns))

        if len(chain_kriyas) >= 2:
            owned_karmas: List[Tuple[int, int]] = []
            for k_own in chain_kriyas:
                for a_k in sorted(set(kriya_roles[k_own]["KARMA"] + kriya_roles[k_own]["PRADHANA_KARMA"])):
                    if nodes[a_k]["node_vibhakti"] == 2:
                        owned_karmas.append((k_own, a_k))
            for k_needy in chain_kriyas:
                kn = nodes[k_needy]
                if kn["karmakatva_str"] not in ("SAKARMAKA", "DVIKARMAKA") or kn["abhihita_str"] != "KARTA":
                    continue
                if kriya_roles[k_needy]["KARMA"] or kriya_roles[k_needy]["PRADHANA_KARMA"] or kriya_roles[k_needy]["GAUNA_KARMA"]:
                    continue
                best_k = None
                for k_own, a_k in owned_karmas:
                    if k_own == k_needy:
                        continue
                    p_yog = h1_prob_map.get((k_needy, a_k, "KARMA"), 0.0)
                    if p_yog >= shared_karma_thresh:
                        cand_key = (p_yog, -a_k)
                        if best_k is None or cand_key > best_k[0]:
                            best_k = (cand_key, a_k, p_yog)
                if best_k is not None:
                    _, a_k, p_yog = best_k
                    _try_add(k_needy, a_k, "KARMA", p_yog, "YOGYATA_SHARED_KARMA")

        # --- Rule 4 (v7.5 WS-3B): Non-V7 SHATRI/SHANAC (both Sakarmaka & Akarmaka!) SAMANADHIKARANA_SHARED_ENTITY ---
        if nonv7_shatri and primary_kartas:
            for s_i in sorted(nonv7_shatri):
                sn = nodes[s_i]
                for a_k in primary_kartas:
                    an = nodes[a_k]
                    if (
                        sn["node_vibhakti"] == an["node_vibhakti"]
                        and sn["node_vacana"] == an["node_vacana"]
                        and sn["node_linga_used"] == an["node_linga_used"]
                    ):
                        _try_add(s_i, a_k, "SAMANADHIKARANA_SHARED_ENTITY", 1.0, "3.2.124_SHATRI_SAMANADHIKARANA")

        # Verify DAG acyclicity via Kahn's topological sort
        indeg = [0] * T
        for u, nbrs in adj.items():
            for v in nbrs:
                if 0 <= v < T:
                    indeg[v] += 1
        q = [i for i in range(T) if indeg[i] == 0]
        visited = 0
        while q:
            u = q.pop()
            visited += 1
            for v in adj.get(u, ()):
                if 0 <= v < T:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
        dag_acyclic = (visited == T)
        return shared_edges_c, dag_acyclic

    def _build_output_dict(
        self,
        rec: dict,
        canon_to_orig: Dict[int, int],
        sel_cands: List[int],
        nodes: List[dict],
        main_kriyas: List[int],
        fixed_edges: List[Tuple[int, int, str, float]],
        chosen_asgn: Dict[int, Tuple[str, int, str, float, float]],
        raw_h1_count: int,
        raw_h2_count: int,
        used_h3: bool,
        shared_edges_c: Optional[List[Tuple[int, int, str, float, str]]] = None,
        dag_acyclic: bool = True,
        emit_dag_in_edges: bool = False,
    ) -> dict:
        toks = rec["tokens"]
        primary_edges = []
        for s_c, d_c, lb, pr in fixed_edges:
            s_o, d_o = canon_to_orig[s_c], canon_to_orig[d_c]
            primary_edges.append({
                "src": s_o, "dst": d_o, "label": lb,
                "src_surface_slp1": toks[s_o]["surface_slp1"],
                "dst_surface_slp1": toks[d_o]["surface_slp1"],
                "rel_prob": round(float(pr), 4),
            })
        for a_c, (kind, p_c, lb, sc, pr) in chosen_asgn.items():
            if kind == "ROOT" or p_c < 0:
                continue
            s_o, d_o = canon_to_orig[p_c], canon_to_orig[a_c]
            primary_edges.append({
                "src": s_o, "dst": d_o, "label": lb,
                "src_surface_slp1": toks[s_o]["surface_slp1"],
                "dst_surface_slp1": toks[d_o]["surface_slp1"],
                "rel_prob": round(float(pr), 4),
                "v7_score": round(float(sc), 4),
            })
        primary_edges.sort(key=lambda e: (e["src"], e["dst"], e["label"]))

        shared_edges = []
        for s_c, d_c, lb, pr, rule in (shared_edges_c or []):
            s_o, d_o = canon_to_orig[s_c], canon_to_orig[d_c]
            shared_edges.append({
                "src": s_o, "dst": d_o, "label": lb,
                "src_surface_slp1": toks[s_o]["surface_slp1"],
                "dst_surface_slp1": toks[d_o]["surface_slp1"],
                "rel_prob": round(float(pr), 4),
                "is_shared": True,
                "panini_rule": rule,
            })
        shared_edges.sort(key=lambda e: (e["src"], e["dst"], e["label"]))

        dag_edges = sorted(
            primary_edges + shared_edges,
            key=lambda e: (e["src"], e["dst"], e["label"]),
        )
        edges = dag_edges if emit_dag_in_edges else primary_edges

        # Deterministic Paninian Adhyahara (DROPPED_KARTA / DROPPED_KARMA)
        adh_list = []
        karta_srcs = {e["src"] for e in dag_edges if e["label"] in ("KARTA", "PRAYOJAKA_KARTA")}
        karma_srcs = {e["src"] for e in dag_edges if e["label"] in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")}
        for mk_c in main_kriyas:
            mk_o = canon_to_orig[mk_c]
            kn = nodes[mk_c]
            if kn["is_tinanta"]:
                if kn["abhihita_str"] == "KARTA" and kn["purusha"] in (2, 3) and mk_o not in karta_srcs:
                    adh_list.append({"token_index": mk_o, "slot": "DROPPED_KARTA"})
                elif kn["abhihita_str"] == "KARMA" and kn["karmakatva_str"] != "AKARMAKA" and mk_o not in karma_srcs:
                    adh_list.append({"token_index": mk_o, "slot": "DROPPED_KARMA"})

        return {
            "edges": edges,
            "primary_edges": primary_edges,
            "shared_edges": shared_edges,
            "dag_edges": dag_edges,
            "selected_cand_indices": sel_cands,
            "adhyahara_predictions": adh_list,
            "v7_meta": {
                "h1_pairs_scored": raw_h1_count,
                "h2_pairs_scored": raw_h2_count,
                "used_h3_reranker": used_h3,
                "shared_dag_edges_added": len(shared_edges),
                "dag_is_acyclic": dag_acyclic,
            },
        }
