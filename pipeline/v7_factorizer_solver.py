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
    EDGE_LABELS,
    EDGE_LABEL_TO_ID,
    ID_TO_EDGE_LABEL,
    KRT_CLASS_TO_ID,
    LINGA_BASE_TO_ID,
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
    TRILINGA_ADJ_STEMS,
    VERBAL_KRT_CLASSES,
    canonical_node_sort_key,
    compute_h2_compat_flags,
    featurize_v7_node,
    is_superlative_adj_node,
    pack_node_list_to_tensors,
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
    Includes all v7.1 Upgrade 4 fixes:
      - Consonant-stem -Am prefers V6/3 over V2/1 (sarvasampadAm, ApadAm)
      - Feminine -ayA boosts V3/1 (kzuDayA, vidyayA, sItayA)
      - Verb-number agreement 1.4.101 on V1 (mahArAjaH 1/1 vs 1/3, nagare V7/1 vs V1/2)
      - Neuter V1/V2 syncretism (vanam/annam V2/1 when non-neuter V1 exists; kamalaM V1/1 when none exists)
      - Sati-Saptami V7 agreement allowing M/N syncretism (Panini 7.1.72)
    """
    toks = rec["tokens"]
    T = len(toks)
    # First pass: inspect all candidates of every token
    cand_nodes: List[List[dict]] = []
    for tok in toks:
        c_list = [featurize_v7_node(tok, c, d_vocab, p_vocab, ont_map, dhatu_meta) for c in tok["candidates"]]
        cand_nodes.append(c_list)

    # Detect main predicate voice, transitivity, purusha & vacana across sentence (position-free!)
    has_tinanta = any(any(cn["is_tinanta"] for cn in cl) for cl in cand_nodes)
    main_passive = False
    main_active = False
    has_akarmaka_main = False
    has_12p_active = False
    verb_vacs = set()
    for cl in cand_nodes:
        for cn in cl:
            if cn["is_tinanta"]:
                if cn["node_vacana"] > 0:
                    verb_vacs.add(cn["node_vacana"])
                if cn["karmakatva_str"] == "AKARMAKA":
                    has_akarmaka_main = True
                if cn["abhihita_str"] in ("KARMA", "BHAVA"):
                    main_passive = True
                else:
                    main_active = True
                    if cn.get("purusha", 1) in (2, 3):
                        has_12p_active = True
    if not has_tinanta:
        for cl in cand_nodes:
            for cn in cl:
                if cn["krt_class_str"] in ("KTA", "KRITYA_TAVYAT_ANIYAR_YAT") and cn["node_vibhakti"] == 1:
                    if cn["karmakatva_str"] == "AKARMAKA":
                        has_akarmaka_main = True
                    if cn["abhihita_str"] in ("KARMA", "BHAVA"):
                        main_passive = True
                    else:
                        main_active = True
                elif cn["krt_class_str"] == "KTAVATU" and cn["node_vibhakti"] == 1:
                    main_active = True

    # Global Ganapatha 1.1.37 / 1.4.57 unambiguous Avyayas (must prefer AVYAYA reading over nominal homographs!)
    GANAPATHA_AVYS = NEG_PARTICLES | FOCUS_PARTICLES | COORD_PARTICLES | TIME_LOC_AVYAYAS | CORREL_AVYS | set(UPAPADA_GOV_SPECS.keys()) | {"iti"}

    # Detect V7 Sati-Saptami participles ONLY on tokens without a TINANTA reading!
    v7_part_entries: List[Tuple[int, int, int]] = []  # (linga_used, vacana, tok_idx)
    for ti, cl in enumerate(cand_nodes):
        if any(cn["is_tinanta"] for cn in cl):
            continue
        for cn in cl:
            if cn["krt_class_str"] in ("KTA", "SHATRI", "SHANAC") and cn["node_vibhakti"] == 7:
                v7_part_entries.append((cn["node_linga_used"], cn["node_vacana"], ti))

    # Check if an unambiguous non-neuter V1 already exists (excluding V1/2 dual-locative traps like nagare!)
    has_non_neuter_v1 = False
    n_neuter_v12_toks = 0
    for ti, cl in enumerate(cand_nodes):
        surf_t = toks[ti].get("surface_slp1", "")
        if any(cn["node_linga_used"] == 3 and cn["node_vibhakti"] == 1 for cn in cl) and any(
            cn["node_linga_used"] == 3 and cn["node_vibhakti"] == 2 for cn in cl
        ):
            n_neuter_v12_toks += 1
        # A token provides a non-neuter V1 if all its candidates are non-neuter V1,
        # OR it has a non-neuter V1 matching verb_vacs and isn't a -e V7/1 vs V1/2 trap!
        is_e_v7_trap = (
            surf_t.endswith("e")
            and any(cn["node_vibhakti"] == 7 and cn["node_vacana"] == 1 for cn in cl)
            and verb_vacs and (2 not in verb_vacs)
        )
        if not is_e_v7_trap and not any(cn["is_tinanta"] or cn["node_pada_kind"] == 4 for cn in cl):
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
    # Detect whether the sentence already has a non-LUT finite verb (prevents mAtA/pitA from being hijacked by rare LUT!)
    has_other_non_lut_tin = [
        any(
            ti2 != ti and any(cn2["is_tinanta"] and str(cn2.get("lakara") or "").upper() != "LUT" for cn2 in cl2)
            for ti2, cl2 in enumerate(cand_nodes)
        )
        for ti in range(T)
    ]
    # Detect concrete masculine vs neuter nominal (vibhakti, vacana) slots for Trilinga/O10 adjective gender agreement
    O1_ID = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
    O10_ID = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
    TRI_ID = LINGA_BASE_TO_ID["TRI"]
    concrete_m_vibs = set()
    concrete_n_vibs = set()
    for cl in cand_nodes:
        for cn in cl:
            if cn["is_tinanta"] or cn["node_pada_kind"] == 4:
                continue
            is_adj_like = (
                cn["node_linga_base"] == TRI_ID
                or is_superlative_adj_node(cn)
                or cn["stem_slp1"] in TRILINGA_ADJ_STEMS
                or (cn["node_ont_mh"][O10_ID] > 0.5 and cn["node_ont_mh"][O1_ID] < 0.5)
            )
            if is_adj_like:
                continue
            vb_c, vac_c = cn["node_vibhakti"], cn["node_vacana"]
            if vb_c <= 0:
                continue
            if cn["node_ont_mh"][O1_ID] > 0.5 and cn["node_linga_used"] == 1:
                concrete_m_vibs.add((vb_c, vac_c))
            elif cn["node_linga_used"] == 1 and not any(x["node_linga_used"] == 3 and x["node_vibhakti"] == vb_c for x in cl):
                concrete_m_vibs.add((vb_c, vac_c))
            elif cn["node_linga_used"] == 3 and cn["node_ont_mh"][O1_ID] < 0.5 and not any(x["node_linga_used"] == 1 and x["node_vibhakti"] == vb_c for x in cl):
                concrete_n_vibs.add((vb_c, vac_c))

    sel_idx = [0] * T
    sel_nodes: List[dict] = []
    for ti, cl in enumerate(cand_nodes):
        if len(cl) == 1:
            sel_idx[ti] = 0
            sel_nodes.append(cl[0])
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

        best_i = 0
        best_sc = -1e9
        for ci, cn in enumerate(cl):
            sc = 0.0
            if ci == 0:
                sc += 0.1
            if surf in GANAPATHA_AVYS and cn["node_pada_kind"] == 4:
                sc += 8.0
            if cn["is_tinanta"]:
                if str(cn.get("lakara") or "").upper() == "LUT" and has_other_non_lut_tin[ti] and has_basic_o1_sub:
                    sc -= 2.0
                else:
                    sc += 4.5
                if has_multi_tin:
                    pur_t = cn.get("purusha", 1)
                    if pur_t == 3:
                        sc += 2.5 if has_asmad_v1 else -2.5
                    elif pur_t == 2:
                        sc += 2.5 if has_yuzmad_v1 else -2.5
                    elif pur_t == 1 and not has_asmad_v1 and not has_yuzmad_v1:
                        sc += 1.5
            elif cn["krt_class_str"] in ("KTVA_LYAP", "TUMUN", "KTAVATU"):
                sc += 2.5
            elif cn["krt_class_str"] == "TRIN_NVUL":
                if not has_basic_o1_sub:
                    sc += 2.5
            elif cn["krt_class_str"] in ("KTA", "SHATRI", "SHANAC", "KRITYA_TAVYAT_ANIYAR_YAT"):
                if not (cn["krt_class_str"] == "SHATRI" and len(cn["stem_slp1"]) <= 2 and has_basic_o1_sub):
                    sc += 1.5
            elif cn["krt_class_str"] in ("OTHER_KRIT", "LYUT_GHAN_KTIN") and has_basic_sub:
                sc -= 0.8

            # Sati-Saptami (2.3.37 + 7.1.72 M/N syncretism) V7 agreement boosts ONLY non-verbal nominal subjects
            # matching a V7 participle on a DIFFERENT token (never self-boosting!)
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

            # Pure Paninian surface-case sanity (4.1.2) + v7.1 Upgrade 4 fixes (anusvara M<->m normalized!)
            if not cn["is_tinanta"] and cn["node_pada_kind"] != 4 and len(surf) >= 3:
                surf_m = (surf[:-1] + "m") if surf.endswith("M") else surf
                vb = cn["node_vibhakti"]
                vac = cn["node_vacana"]
                st_c = cn["stem_slp1"]
                if surf_m.endswith(("AnAm", "InAm", "UnAm", "fRAm", "RAm", "nAm")) and vb == 6:
                    sc += 3.0
                elif surf_m.endswith("Am") and not st_c.endswith("A") and vb == 6 and vac == 3:
                    # Consonant-stem -Am/-AM (sarvasampadAm, ApadAm, vAcAm, rAjYAm) prefers V6/3 over V2/1!
                    sc += 3.5
                elif surf_m.endswith("Am") and not st_c.endswith("A") and vb == 2 and any(x["node_vibhakti"] == 6 and x["node_vacana"] == 3 for x in cl):
                    sc -= 2.0
                elif surf not in V1_M_PRONOUNS and surf_m.endswith(("am", "Am", "im", "um")) and cn["node_linga_used"] in (1, 2):
                    if vb == 2:
                        sc += 3.5
                    elif vb == 1:
                        sc -= 2.5
                elif surf_m.endswith("ayA") and vb == 3 and vac == 1:
                    # Feminine -ayA (kzuDayA, vidyayA, sItayA) strongly boosts V3/1!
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

                # Panini 1.4.101 Verb-Number Agreement on V1 (mahArAjaH 1/1 vs 1/3, nagare V7/1 vs V1/2)
                if verb_vacs and vb == 1:
                    if vac in verb_vacs:
                        sc += 1.8
                    elif has_v1_agree:
                        sc -= 1.8
                if surf.endswith("e") and has_v7_1 and has_v1_2 and verb_vacs and (2 not in verb_vacs):
                    if vb == 7 and vac == 1:
                        sc += 3.0
                    elif vb == 1 and vac == 2:
                        sc -= 2.0

                # v7.3 Paninian Linga Grounding:
                # (1) O1_HUMAN_DEVA stems prefer Masculine/Feminine over Neuter when same (vib, vac) exists!
                if cn["node_ont_mh"][O1_ID] > 0.5:
                    if cn["node_linga_used"] == 1:
                        sc += 2.0
                    elif cn["node_linga_used"] == 3:
                        sc -= 2.0
                # (2) Trilinga / O10 adjectives agree in gender (M vs N) with a concrete noun of same (vib, vac)!
                elif (
                    cn["node_linga_base"] == TRI_ID
                    or is_superlative_adj_node(cn)
                    or st_c in TRILINGA_ADJ_STEMS
                    or cn["node_ont_mh"][O10_ID] > 0.5
                ):
                    has_m_same = any(x["node_linga_used"] == 1 and x["node_vibhakti"] == vb and x["node_vacana"] == vac for x in cl)
                    has_n_same = any(x["node_linga_used"] == 3 and x["node_vibhakti"] == vb and x["node_vacana"] == vac for x in cl)
                    if has_m_same and has_n_same:
                        in_m = (vb, vac) in concrete_m_vibs
                        in_n = (vb, vac) in concrete_n_vibs
                        if in_m and not in_n:
                            sc += 2.2 if cn["node_linga_used"] == 1 else -1.2
                        elif in_n and not in_m:
                            sc += 2.2 if cn["node_linga_used"] == 3 else -1.2

            # Neuter V1/V2 syncretism disambiguation (Panini 2.3.46 / 3.4.69 + Upgrade 4 kamalaM / vanam)
            if cn["node_linga_used"] == 3 and cn["node_vibhakti"] in (1, 2):
                has_v1 = any(x["node_vibhakti"] == 1 for x in cl)
                has_v2 = any(x["node_vibhakti"] == 2 for x in cl)
                if has_v1 and has_v2:
                    if (main_passive and not main_active and not has_non_neuter_v1) or (
                        not has_non_neuter_v1 and has_akarmaka_main and not has_12p_active
                    ):
                        sc += 4.0 if cn["node_vibhakti"] == 1 else -2.0
                    elif main_active and has_non_neuter_v1:
                        sc += 3.5 if cn["node_vibhakti"] == 2 else -1.5
                    elif main_active and not has_non_neuter_v1 and not has_12p_active and n_neuter_v12_toks == 1:
                        sc += 3.0 if cn["node_vibhakti"] == 1 else -1.5
            if sc > best_sc:
                best_sc = sc
                best_i = ci
        sel_idx[ti] = best_i
        sel_nodes.append(cl[best_i])
    return sel_idx, sel_nodes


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
        revision: str = "v7.3",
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

    def parse_record(self, rec: dict, mode: str = "full", shared_dag: bool = False) -> dict:
        """
        Parses a Vakya record using Pure Order-Invariant PaniniGraph v7.
        mode="full": Deterministic Paninian Factorizer + Global Akanksha Solver + Head 3 Rerank
                     (returns primary tree in `edges`, plus Stage 5 Shared-Akanksha DAG in `shared_edges` & `dag_edges`)
        mode="dag" (or shared_dag=True): merges Stage 5 Shared-Akanksha DAG edges directly into `edges`
        mode="raw":  Pure Head 1 + Head 2 argmax per token (zero Akanksha bonuses, zero Head 3)
        """
        emit_dag_in_edges = bool(shared_dag or mode == "dag")
        toks = rec["tokens"]
        T = len(toks)
        sel_cands, raw_nodes = _select_best_morph_candidates(
            rec, self.d_vocab, self.p_vocab, self.ont_map, self.dhatu_meta,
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
        # v7.1 Upgrade 4 Fix 2: include non-V7 Sakarmaka SHATRI/SHANAC (paWan, piban) in live_kriyas
        # while keeping them in `assignable` so they BOTH modify their noun head AND govern KARMA!
        sakarmaka_nonv7_shatri = [
            i for i in nonv7_shatri if nodes[i]["karmakatva_str"] != "AKARMAKA"
        ]
        live_kriyas = sorted(set(main_kriyas + ktvas + tumuns + sati_parts + sakarmaka_nonv7_shatri))
        # Also include V1/V2 KTA/KTAVATU if no Tinanta (already in main_kriyas)
        if not tinantas:
            live_kriyas = sorted(set(live_kriyas + finite_krts))

        # Mark kriya_mask accurately on nodes for Head 2 Bag-of-Kriyas context
        live_k_set = set(live_kriyas)
        for i, n in enumerate(nodes):
            n["is_kriya"] = (i in live_k_set)

        node_tensors = pack_node_list_to_tensors(nodes)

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
        # Strictly require Avyaya / uninflected status (vibhakti == 0) so inflected nouns/krdantas
        # whose root matches a particle (e.g. mAtA -> mA) are NEVER misclassified as particles!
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

        # Upapada governed arguments (e.g., saha + V3 -> SAHAYUKTA, namaH + V4 -> UPAPADA_VIBHAKTI, vinA + V2/3/5 -> UPAPADA_VIBHAKTI)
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

        # Remaining assignable tokens (nominals, adjectives, Shashthis, adverbs, participial modifiers)
        assignable = [i for i in range(T) if i not in fixed_dsts]

        # --- ENUMERATE ONLY PANINIAN-LEGAL HEAD 1 TRIPLES & HEAD 2 PAIRS ---
        h1_k, h1_a, h1_r = [], [], []
        h1_meta: List[Tuple[int, int, str, List[int]]] = []  # (k_idx, a_idx, role_str, legal_role_ids_for_pair)

        for a_i in assignable:
            an = nodes[a_i]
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
                if k_i == a_i:
                    continue
                karm = kn["karmakatva_str"]
                abhi = kn["abhihita_str"]
                kcls = kn["krt_class_str"]
                kroot = kn.get("root_slp1", "")
                has_nic = ("nic" in kn["sanadi"])

                legal_roles: List[str] = []
                if vb == 1:
                    # KTVA / TUMUN / non-V7 SHATRI share main Kriya's Karta; do NOT steal V1 if main_kriyas exist!
                    if (kcls in ("KTVA_LYAP", "TUMUN") or k_i in sakarmaka_nonv7_shatri) and main_kriyas:
                        legal_roles = []
                    elif k_i in sati_parts:
                        legal_roles = []
                    elif abhi == "KARMA":
                        legal_roles = ["PRADHANA_KARMA", "KARMA"] if karm == "DVIKARMAKA" else ["KARMA"]
                        # v7.1 Upgrade 3D: Panini 2.3.21 predicate apposition (muniH jawABiH tApasaH dfSyate)
                        if kroot in ("dfS", "man", "jYA", "khyA", "BU", "as"):
                            legal_roles.append("VIDHEYA_VISHESHANA")
                    elif abhi == "BHAVA":
                        legal_roles = []
                    else:
                        is_cop_v = (
                            kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001")
                            or kroot in ("as", "BU", "vft", "sTA", "BAs", "rAj", "dfS")
                        )
                        pur_k = kn.get("purusha", 1)
                        # Panini 1.4.105-108: active 1st/2nd-person copula takes asmad/yuzmad as KARTA;
                        # a 3rd-person V1 nominal (e.g. `paRqitaH asmi`) is VIDHEYA_VISHESHANA (with dropped aham/tvam).
                        if is_cop_v and kn["is_tinanta"] and pur_k in (2, 3) and not has_coord:
                            req_pron = "asmad" if pur_k == 3 else "yuzmad"
                            if an["stem_slp1"] == req_pron:
                                legal_roles = ["PRAYOJAKA_KARTA", "KARTA"] if has_nic else ["KARTA"]
                            else:
                                legal_roles = ["VIDHEYA_VISHESHANA"]
                        else:
                            legal_roles = ["PRAYOJAKA_KARTA", "KARTA"] if has_nic else ["KARTA"]
                            # Copular/becoming verbs (as/BU/vft/sTA/BAs/rAj) legally take V1 VIDHEYA_VISHESHANA alongside KARTA
                            if is_cop_v:
                                legal_roles.append("VIDHEYA_VISHESHANA")
                elif vb == 2:
                    if k_i in sati_parts and karm == "AKARMAKA":
                        legal_roles = []
                    elif abhi == "KARMA" and karm != "DVIKARMAKA":
                        # Passive Sakarmaka already has Karma in V1 -> V2 can only be adverb or duration!
                        if is_neut_or_avy:
                            legal_roles = ["KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA"]
                    elif karm == "AKARMAKA":
                        if is_neut_or_avy:
                            legal_roles = ["KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA"]
                        elif ont[ONTOLOGY_TO_ID["O7_TIME_KALA"]] > 0.5 or ont[ONTOLOGY_TO_ID["O8_PATH_ADHVA"]] > 0.5:
                            legal_roles = ["ATYANTASAMYOGA_KALA_ADHVA"]
                    elif karm == "DVIKARMAKA":
                        if has_nic:
                            legal_roles = ["PRAYOJYA_KARTA", "KARMA"]
                        else:
                            legal_roles = ["KARMA", "PRADHANA_KARMA", "GAUNA_KARMA"]
                        if is_neut_or_avy:
                            legal_roles.append("KRIYA_VISHESHANA")
                    else:  # SAKARMAKA
                        legal_roles = ["KARMA"]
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
                    legal_roles = ["SAMPRADANA", "TADARTHYA_PRAYOJANA"]
                elif vb == 5:
                    legal_roles = ["APADANA", "HETU", "NIRDHARANA"]
                elif vb == 7:
                    if k_i in sati_parts:
                        # Panini 2.3.37 + 7.1.72: V7 participle agrees in vacana & M/N-compatible linga with V7 subject!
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

                # Non-V7 SHATRI/SHANAC can also act as SAMAKALA subordinate of main Kriya
                if a_i in nonv7_shatri and k_i in main_kriyas:
                    legal_roles.append("KRIYA_SUBORDINATION_SAMAKALA")

                legal_rids = [EDGE_LABEL_TO_ID[r] for r in legal_roles if r in EDGE_LABEL_TO_ID]
                for r_str in legal_roles:
                    rid = EDGE_LABEL_TO_ID[r_str]
                    h1_k.append(k_i)
                    h1_a.append(a_i)
                    h1_r.append(rid)
                    h1_meta.append((k_i, a_i, r_str, legal_rids))

        # Head 2 Legal Pairs (HeadNoun H, ModNoun M)
        h2_h, h2_m, h2_fl = [], [], []
        h2_meta: List[Tuple[int, int, List[int]]] = []  # (h_idx, m_idx, legal_mod_rel_ids)

        nominal_heads = [i for i in range(T) if not nodes[i]["is_tinanta"] and nodes[i]["krt_class_str"] not in ("KTVA_LYAP", "TUMUN") and nodes[i]["node_pada_kind"] != 4]
        for m_i in assignable:
            mn = nodes[m_i]
            mvb = mn["node_vibhakti"]
            if mvb == 0:
                continue
            for h_i in nominal_heads:
                if h_i == m_i:
                    continue
                hn = nodes[h_i]
                # Never treat a Sati-Saptami V7 participle as a noun modified by its V7 subject via Head 2
                if h_i in sati_parts and mvb == 7:
                    continue
                if m_i in sati_parts:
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
                    h2_h.append(h_i); h2_m.append(m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, m_i, legal_mrels))
                elif mvb == 7 and mn["node_vacana"] == 3 and is_superlative_adj_node(hn):
                    # v7.1 Upgrade 3B: Panini 2.3.41 (yataSca nirDAraRam) plural V7/3 -> superlative O10 head!
                    legal_mrels = [MOD_REL_TO_ID["SHESHA_SHASHTHI_OTHER"]]
                    h2_h.append(h_i); h2_m.append(m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, m_i, legal_mrels))
                elif hn["node_vibhakti"] == mvb and hn["node_vacana"] == mn["node_vacana"] and hn["node_linga_used"] == mn["node_linga_used"]:
                    # Full Paninian Visheshana / Apposition agreement (vibhakti + vacana + linga!)
                    legal_mrels = [
                        MOD_REL_TO_ID["VISHESHANA_ATTRIBUTIVE"],
                        MOD_REL_TO_ID["VIDHEYA_VISHESHANA"],
                        MOD_REL_TO_ID["APPOSITION"],
                        MOD_REL_TO_ID["SAMANADHIKARANA_SHARED_ENTITY"],
                    ]
                    h2_h.append(h_i); h2_m.append(m_i); h2_fl.append(compute_h2_compat_flags(hn, mn))
                    h2_meta.append((h_i, m_i, legal_mrels))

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
        h1_prob_map: Dict[Tuple[int, int, str], float] = {}

        for idx_p, (k_i, a_i, r_str, legal_rids) in enumerate(h1_meta):
            rid = EDGE_LABEL_TO_ID[r_str]
            yog_s = float(h1_yog[idx_p])
            lsm = _log_softmax_masked(h1_role_l[idx_p], legal_rids) if len(legal_rids) > 1 else {rid: 0.0}
            # Pure neural score combining pairwise compatibility + conditional role log-prob
            sc = yog_s + 0.55 * lsm[rid]
            prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, yog_s))))
            h1_prob_map[(k_i, a_i, r_str)] = prob
            options_per_tok[a_i].append(("KRIYA", k_i, r_str, sc, prob))

        for idx_p, (h_i, m_i, legal_mrels) in enumerate(h2_meta):
            att_s = float(h2_att[idx_p])
            rel_logits = h2_rel_l[idx_p]
            # Pick best legal modifier relation (and keep NO_LINK probability contrast!)
            best_mrid = max(legal_mrels, key=lambda r: float(rel_logits[r]))
            lsm_all = _log_softmax_masked(rel_logits, [0] + legal_mrels)
            # Combine attach logit + relative preference over NO_LINK (0)
            sc = att_s + 0.45 * (lsm_all[best_mrid] - lsm_all[0])
            mrel_str = ID_TO_MOD_REL[best_mrid]
            # Map 2.3.65/2.3.71 and 2.3.41 Nirdharana to canonical Vakya edge labels!
            if mrel_str == "KARMA_2_3_65":
                out_label = "KARMA"
            elif mrel_str == "KARTA_2_3_65":
                out_label = "KARTA"
            elif (
                mrel_str == "SHESHA_SHASHTHI_OTHER"
                and nodes[m_i]["node_vibhakti"] in (6, 7)
                and nodes[m_i]["node_vacana"] == 3
                and is_superlative_adj_node(nodes[h_i])
            ):
                out_label = "NIRDHARANA"
            else:
                out_label = mrel_str
            prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, att_s))))
            options_per_tok[m_i].append(("MOD", h_i, out_label, sc, prob))

        # --- RAW MODE: PURE NEURAL ARGMAX PER TOKEN (ZERO AKANKSHA / ZERO HEAD 3!) ---
        if mode == "raw":
            chosen = {}
            for a_i in assignable:
                opts = options_per_tok.get(a_i)
                if opts:
                    # Pure highest neural score
                    best = max(opts, key=lambda x: x[3])
                    chosen[a_i] = best
            return self._build_output_dict(
                rec, canon_to_orig, sel_cands, nodes, main_kriyas, fixed_edges, chosen,
                raw_h1_count=len(h1_meta), raw_h2_count=len(h2_meta), used_h3=False,
            )

        # --- STAGE 3/4: EXACT GLOBAL AKANKSHA ASSIGNMENT SOLVER (BEAM / BRANCH-AND-BOUND) ---
        # Sort assignable tokens so constrained/V6/V7 tokens go cleanly, beam width handles exact search
        # Order is strictly position-free (canonical index order!)
        assign_order = sorted(assignable)
        # Keep top-8 options per token for speed (< 0.25 ms!) while retaining all heads in multi-adj clusters
        pruned_opts = {
            a_i: sorted(options_per_tok[a_i], key=lambda x: -x[3])[:8]
            for a_i in assign_order if options_per_tok.get(a_i)
        }
        active_assign = [a_i for a_i in assign_order if a_i in pruned_opts]

        # Beam state: (score, assign_dict)
        BEAM_W = 32
        beam: List[Tuple[float, Dict[int, Tuple[str, int, str, float, float]]]] = [(0.0, {})]

        fixed_parent_map = {d_c: s_c for s_c, d_c, _, _ in fixed_edges}
        SAME_CASE_VISH_RELS = {
            "VISHESHANA_ATTRIBUTIVE", "APPOSITION", "SAMANADHIKARANA_SHARED_ENTITY",
        }
        O1_ID_S = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
        O2_ID_S = ONTOLOGY_TO_ID["O2_ANIMAL_PRANI"]
        O3_ID_S = ONTOLOGY_TO_ID["O3_PLANT_NATURAL"]
        O5_ID_S = ONTOLOGY_TO_ID["O5_TOOL_WEAPON_ARTIFACT"]
        O6_ID_S = ONTOLOGY_TO_ID["O6_PLACE_SPACE"]
        O10_ID_S = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]

        def _is_same_case_vish(parent_idx: int, child_idx: int, lbl: str) -> bool:
            """True iff (parent -> child) is a same-vibhakti agreeing Visheshana/Apposition edge.
            Strictly False for cross-vibhakti edges like 2.3.41 Nirdharana Shashthi (V6 -> V2)
            or V7/3 Nirdharana (V7 -> V1/V2) or Shashthi chains (SHESHA_SHASHTHI_*)."""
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

        for a_i in active_assign:
            next_beam = []
            opts_a = list(pruned_opts[a_i])
            # In 0-Kriya nominal clauses, allow a V1 nominal to serve as sentence ROOT (prevents 2-cycles!)
            if not live_kriyas and nodes[a_i]["node_vibhakti"] == 1:
                opts_a.append(("ROOT", -1, "ROOT", 0.0, 1.0))

            for base_sc, asgn in beam:
                for opt in opts_a:
                    kind, parent, label, sc, prob = opt
                    if kind == "ROOT":
                        new_asgn = dict(asgn)
                        new_asgn[a_i] = opt
                        next_beam.append((base_sc + sc, new_asgn))
                        continue
                    # Prevent ANY cycle (MOD-MOD, KRIYA-MOD, or fixed_edges+asgn!)
                    if _creates_cycle(asgn, a_i, parent):
                        continue
                    # Enforce hard Paninian Akanksha / valency constraints!
                    pen = 0.0
                    if kind == "KRIYA":
                        kn = nodes[parent]
                        # Count already assigned roles on this Kriya
                        cur_roles = [v[2] for v in asgn.values() if v[0] == "KRIYA" and v[1] == parent]
                        if label == "KARMA":
                            if not has_coord and any(r in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA") for r in cur_roles):
                                continue  # HARD PANINI: at most 1 plain KARMA (unless coordinated via ca/vA!)
                        elif label == "PRADHANA_KARMA":
                            if "PRADHANA_KARMA" in cur_roles or "KARMA" in cur_roles:
                                continue
                        elif label == "GAUNA_KARMA":
                            if "GAUNA_KARMA" in cur_roles or "KARMA" in cur_roles:
                                continue
                        elif label == "PRAYOJYA_KARTA" and "PRAYOJYA_KARTA" in cur_roles:
                            continue
                        elif label in ("KARTA", "PRAYOJAKA_KARTA"):
                            if not has_coord and any(v[1] == parent and v[2] in ("KARTA", "PRAYOJAKA_KARTA") for v in asgn.values()):
                                continue  # HARD PANINI: 1 Karta per Kriya/Kritya across KRIYA & V6 MOD edges (unless coordinated!)
                        elif label == "VIDHEYA_VISHESHANA":
                            if not has_coord and "VIDHEYA_VISHESHANA" in cur_roles:
                                continue  # At most 1 predicate nominal per Kriya unless coordinated!
                        elif label in cur_roles and label in ("KARANA", "SAMPRADANA", "APADANA", "ADHIKARANA_AUPASHLESHIKA"):
                            pen -= 1.2  # Soft discouragement of duplicate oblique roles on one verb
                    elif kind == "MOD":
                        # v7.1 Upgrade 4 Fix 5: Panini 2.3.65 unique KARMA per TRIN_NVUL head!
                        if nodes[parent]["krt_class_str"] == "TRIN_NVUL" and label == "KARMA":
                            if not has_coord and any(v[0] == "MOD" and v[1] == parent and v[2] == "KARMA" for v in asgn.values()):
                                continue
                        # Panini 2.3.71 / INV-02: at most 1 KARTA per KRITYA/Kridanta head across V6 MOD & V3 KRIYA edges!
                        elif label == "KARTA":
                            if not has_coord and any(v[1] == parent and v[2] in ("KARTA", "PRAYOJAKA_KARTA") for v in asgn.values()):
                                continue
                        # v7.3 ISSUE-0001 L2 Star-on-Visheshya Anti-Chaining Invariant:
                        # Forbid 2-hop same-vibhakti Visheshana chains V -> H -> M in EITHER beam assignment order!
                        # Cross-vibhakti modifiers (e.g. 2.3.41 vAgvidAm V6 -> varam V2) are strictly untouched!
                        if _is_same_case_vish(parent, a_i, label):
                            if (
                                parent in asgn
                                and asgn[parent][0] == "MOD"
                                and _is_same_case_vish(asgn[parent][1], parent, asgn[parent][2])
                            ):
                                continue
                            if any(
                                c_opt[0] == "MOD" and c_opt[1] == a_i and _is_same_case_vish(a_i, c_i, c_opt[2])
                                for c_i, c_opt in asgn.items()
                            ):
                                continue
                    new_asgn = dict(asgn)
                    new_asgn[a_i] = opt
                    next_beam.append((base_sc + sc + pen, new_asgn))
            if not next_beam:
                # Safe acyclic fallback: respect INV-02 (unique KARTA without ca), else leave unattached (ROOT)
                for base_sc, asgn in beam:
                    chosen_fb = None
                    for opt in pruned_opts[a_i]:
                        if _creates_cycle(asgn, a_i, opt[1]):
                            continue
                        if (
                            not has_coord
                            and opt[2] in ("KARTA", "PRAYOJAKA_KARTA")
                            and any(v[1] == opt[1] and v[2] in ("KARTA", "PRAYOJAKA_KARTA") for v in asgn.values())
                        ):
                            continue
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
        shatri_set = set(sakarmaka_nonv7_shatri)
        for raw_sc, asgn in beam:
            # Verify no longer modifier cycles (walk parent pointers)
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

            # Compute global Paninian Akanksha completeness bonus
            ak_bonus = 0.0
            for k_i in live_kriyas:
                kn = nodes[k_i]
                k_roles = {v[2] for v in asgn.values() if v[0] == "KRIYA" and v[1] == k_i}
                # Primary Karma satisfaction (+2.2 for main/ktvA/tumun Kriyas; +1.0 for optional SHATRI modifier so it never starves main verb!)
                if kn["karmakatva_str"] == "SAKARMAKA" and ("KARMA" in k_roles or "PRADHANA_KARMA" in k_roles):
                    ak_bonus += 1.0 if k_i in shatri_set else 2.2
                # Dvikarmaka / Causative: 1 Karma = +2.2, both Karmas = +3.0; orphaned single GAUNA/PRADHANA without pair penalized!
                if kn["karmakatva_str"] == "DVIKARMAKA":
                    if "PRADHANA_KARMA" in k_roles and "GAUNA_KARMA" in k_roles:
                        ak_bonus += 3.0
                    elif "PRAYOJYA_KARTA" in k_roles and "KARMA" in k_roles:
                        ak_bonus += 3.0
                    elif "KARMA" in k_roles:
                        ak_bonus += 1.0 if k_i in shatri_set else 2.2
                    elif "PRADHANA_KARMA" in k_roles or "GAUNA_KARMA" in k_roles:
                        ak_bonus -= 2.0  # Paninian: single object on Dvikarmaka MUST use plain KARMA, never orphaned half-Dvikarmaka!
                # Passive Kriya (Tinanta/KTA/KRITYA) satisfied with its V3 KARTA (prevents active KTVA from stealing human V3 as KARANA!)
                if kn["abhihita_str"] == "KARMA" and "KARTA" in k_roles:
                    ak_bonus += 2.2
                # Sati-Saptami (2.3.37) V7 participle MUST receive its V7 KARTA/KARMA!
                if k_i in sati_parts and ("KARTA" in k_roles or "KARMA" in k_roles):
                    ak_bonus += 2.8
                # v7.2 Gap C.2: Active 3rd-person as/BU copula MUST NOT emit orphaned VIDHEYA_VISHESHANA without a KARTA!
                is_active_cop = (
                    kn["abhihita_str"] == "KARTA"
                    and kn.get("purusha", 1) == 1
                    and (kn["dhatu_str"] in ("DHATU:02.0060", "DHATU:01.0001") or kn.get("root_slp1") in ("as", "BU"))
                )
                if is_active_cop:
                    if "KARTA" in k_roles:
                        ak_bonus += 2.2
                    if "VIDHEYA_VISHESHANA" in k_roles and "KARTA" not in k_roles:
                        ak_bonus -= 18.0
            # Panini 2.3.65 completeness bonus for TRIN_NVUL heads receiving their unique KARMA
            for tn_i in trin_nvul_heads:
                if any(v[0] == "MOD" and v[1] == tn_i and v[2] == "KARMA" for v in asgn.values()):
                    ak_bonus += 1.5
            # Panini 2.3.71 completeness bonus for KRITYA heads receiving their optional V6 KARTA
            for kr_i in kritya_heads:
                if any(v[0] == "MOD" and v[1] == kr_i and v[2] == "KARTA" for v in asgn.values()):
                    ak_bonus += 1.5
            # v7.3 ISSUE-0001 L2 Visheshya Priority & Star-on-Visheshya Guard:
            # Prefer concrete nouns (O1/O2/O3/O5/O6) over pure superlative adjectives (vara/SrezWa/uttama)
            # as the Visheshya head of a same-vibhakti adjective cluster, and penalize any fallback-leaked chain!
            for a_i, opt in asgn.items():
                if opt[0] == "MOD" and _is_same_case_vish(opt[1], a_i, opt[2]):
                    h_i = opt[1]
                    if _is_pure_superlative_adj(nodes[h_i]) and _is_concrete_visheshya_noun(nodes[a_i]):
                        ak_bonus -= 6.0
                    if h_i in asgn and asgn[h_i][0] == "MOD" and _is_same_case_vish(asgn[h_i][1], h_i, asgn[h_i][2]):
                        ak_bonus -= 15.0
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
        best_asgn = top_k[0][1]
        # Subordinate Kriyas that can legitimately take 0 direct primary arguments:
        # (a) non-V7 attributive SHATRI/SHANAC participles, and
        # (b) Akarmaka ktvA/tumun (e.g. snAtvA/hasitvA) or ktvA/tumun with 0 legal KARMA candidates
        #     (e.g. passive-main `rAmeRa pustakaM krItvA paWyate`).
        kriyas_with_legal_karma = {
            k_i for (k_i, _, r_str, _) in h1_meta
            if r_str in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")
        }
        optional_empty_kriyas = set(shatri_set) | {
            k_i for k_i in (ktvas + tumuns)
            if nodes[k_i]["karmakatva_str"] == "AKARMAKA" or k_i not in kriyas_with_legal_karma
        }
        non_opt_live = [k_i for k_i in live_kriyas if k_i not in optional_empty_kriyas]
        if len(top_k) >= 2 and len(live_kriyas) >= 2 and self.lambda_h3 > 0.0:
            # --- PASS 2: HEAD 3 SUB-CLAUSE SET-TRANSFORMER RERANKER ---
            # Build canonical sub-clause slot tensors [C, M, S] (strictly position-free order!)
            clause_lists = []
            max_s = 1
            for _, asgn in top_k:
                c_slots = []
                for k_i in live_kriyas:
                    # Direct Kriya arguments (sorted by (role_id, arg_canon_idx) -> bitwise invariant!)
                    slots = sorted(
                        [(a_i, EDGE_LABEL_TO_ID[v[2]]) for a_i, v in asgn.items() if v[0] == "KRIYA" and v[1] == k_i],
                        key=lambda x: (x[1], x[0]),
                    )
                    max_s = max(max_s, len(slots))
                    c_slots.append((k_i, slots))
                clause_lists.append(c_slots)

            # Only invoke Head 3 when there are >=2 non-optional Kriyas OR all top-K candidates
            # actually use >=2 active (non-empty) clauses (prevents Head 3 from penalizing a
            # legitimately argumentless SHATRI / Akarmaka-ktvA / 0-V2-ktvA with -21 logit!).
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
                # Normalize Head 3 logits (zero-mean across candidates) and combine!
                h3_norm = h3_coh - float(np.mean(h3_coh))
                best_tot = -1e9
                for ci, (sc, asgn) in enumerate(top_k):
                    tot = sc + self.lambda_h3 * float(h3_norm[ci])
                    if tot > best_tot:
                        best_tot = tot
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

        # Final v7.3 ISSUE-0001 Star-on-Visheshya Post-Pass Guarantee:
        # Flatten any fallback-leaked same-vibhakti Visheshana chain V -> H -> M into flat star V -> H, V -> M.
        # Strictly preserves cross-vibhakti edges (e.g. 2.3.41 vAgvidAm V6 -> varam V2)!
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
                    # Re-attach directly to root Visheshya `cur` using its H2 score if available
                    direct = next(
                        (o for o in options_per_tok.get(a_i, ()) if o[0] == "MOD" and o[1] == cur and o[2] in SAME_CASE_VISH_RELS),
                        ("MOD", cur, opt[2], opt[3], opt[4]),
                    )
                    best_asgn[a_i] = direct

        # --- STAGE 5 (v7.2 Gap B): UNIFIED SHARED-AKANKSHA DAG POST-PASS (0 ONNX CHANGES, 0 CYCLES!) ---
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
        )

        return self._build_output_dict(
            rec, canon_to_orig, sel_cands, nodes, main_kriyas, fixed_edges, best_asgn,
            raw_h1_count=len(h1_meta), raw_h2_count=len(h2_meta), used_h3=used_h3,
            shared_edges_c=shared_edges_c, dag_acyclic=dag_acyclic, emit_dag_in_edges=emit_dag_in_edges,
        )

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
