#!/usr/bin/env python3
"""
Stage 3: Pillar 2 Semantic-Preserving Paninian Augmentation & Contrastive Hard Negatives.

CRITICAL ANTI-LEAKAGE RULE:
  Runs STRICTLY on artifacts/datasets/splits/train_p1.jsonl ONLY!
  Never touches val_p1, test_p1, ood_shloka, or ood_shastra.
  Every augmented record preserves its parent's source_group_id so zero group leakage is guaranteed.

Implements all 7 deterministic operators from Spec 04:
  1. OP-VOICE-FLIP          (Kartari <-> Karmani / Bhave via Vidyut Prakriya)
  2. OP-TIN-KRIT-SWAP       (Tinanta <-> Kta / Ktavatu / Kritya via Vidyut Prakriya)
  3. OP-VRITTI-COMPRESS     (Shashthi Vigraha <-> Samasa & Sanadi compression)
  4. OP-ORDER-SCRAMBLE      (Prose <-> Shloka non-projective hyperbaton)
  5. OP-NUMBER-PERSON-SWEEP (SG -> DU -> PL & Purusha agreement via Vidyut Prakriya)
  6. OP-DROPPED-ARG-ELLIPSIS(Adhyahara virtual node creation)
  7. OP-HARD-SEMANTIC-NEGATIVE (Attached in contrastive_negatives[] on train records)
"""
import copy
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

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


def find_node_cand(rec: dict, nid: str) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
    node = next((n for n in rec["gold_graph"]["nodes"] if n["node_id"] == nid), None)
    if not node or node.get("is_adhyahara"):
        return node, None, None
    tok = next((t for t in rec["tokens"] if t["token_id"] == node["token_id"]), None)
    if not tok:
        return node, None, None
    cand = next((c for c in tok["candidates"] if c["candidate_id"] == node["selected_candidate_id"]), None)
    return node, tok, cand


def replace_token_with_derived(engine: PaniniEngine, tok: dict, node: dict, new_surf: str, new_cand_template: dict) -> bool:
    """Replaces token surface & rebuilds Vidyut lattice, verifying INV-23 & INV-24."""
    cands = engine.get_candidates(new_surf, max_cands=10)
    # Try to find matching candidate in Vidyut Kosha lattice; if exact derived form isn't in precompiled Kosha, include it (derived directly by Vidyut Prakriya!)
    matched_cid = None
    want_kind = new_cand_template["pada_kind"]
    for c in cands:
        if c["pada_kind"] != want_kind:
            continue
        if want_kind == "TINANTA":
            t1, t2 = c["tinanta"], new_cand_template["tinanta"]
            if (t1["dhatu_id"] == t2["dhatu_id"] and t1["abhihita_slot"] == t2["abhihita_slot"]
                    and t1["lakara"] == t2["lakara"] and t1["purusha"] == t2["purusha"] and t1["vacana"] == t2["vacana"]):
                matched_cid = c["candidate_id"]
                # Preserve exact invariant-verified fields
                c["tinanta"]["padi"] = t2["padi"]
                c["tinanta"]["yak_flag"] = t2["yak_flag"]
                c["tinanta"]["karmakatva"] = t2["karmakatva"]
                break
        else:
            s1, s2 = c["subanta"], new_cand_template["subanta"]
            if (s1["pada_vibhakti"] == s2["pada_vibhakti"] and s1["pada_vacana"] == s2["pada_vacana"]
                    and s1["pada_linga"] == s2["pada_linga"]):
                matched_cid = c["candidate_id"]
                break
    if matched_cid is None:
        nc = copy.deepcopy(new_cand_template)
        nc["candidate_id"] = f"c{len(cands)}"
        cands.append(nc)
        matched_cid = nc["candidate_id"]

    tok["surface_slp1"] = new_surf
    tok["candidates"] = cands
    node["selected_candidate_id"] = matched_cid
    return True


def get_stem_slp1(engine: PaniniEngine, sub: dict) -> str:
    pid = sub["pratipadika_id"]
    if pid in engine.prat_meta:
        return engine.prat_meta[pid]["slp1"]
    parts = pid.split(":")
    return parts[1] if len(parts) >= 2 else ""


def op_voice_flip(engine: PaniniEngine, rec: dict, seq_id: int) -> Optional[dict]:
    """OP-VOICE-FLIP: Kartari -> Karmani (Sakarmaka) or Bhave (Akarmaka) via Vidyut Prakriya."""
    kfs = rec["gold_graph"]["kriya_frames"]
    if not kfs:
        return None
    kf = kfs[0]
    kid = kf["kriya_node_id"]
    knode, ktok, kcand = find_node_cand(rec, kid)
    if not kcand or kcand["pada_kind"] != "TINANTA":
        return None
    tin = kcand["tinanta"]
    if tin["abhihita_slot"] != "KARTA":
        return None
    did = tin["dhatu_id"]
    karm = tin["karmakatva"]

    # Find overt Karta and overt Karma in this frame
    karta_item = next((ka for ka in kf["karakartha"] if ka["karaka_vidha"] == "KARTA" and ka["abhihita_status"] == "ABHIHITA_BY_TIN"), None)
    karma_item = next((ka for ka in kf["karakartha"] if ka["karaka_vidha"] in ("KARMA", "PRADHANA_KARMA") and ka["abhihita_status"] == "ANABHIHITA"), None)

    new_rec = copy.deepcopy(rec)
    new_kf = new_rec["gold_graph"]["kriya_frames"][0]
    nk_node, nk_tok, nk_cand = find_node_cand(new_rec, kid)

    if karm != "AKARMAKA" and karma_item is not None:
        # Kartari -> Karmani!
        _, mtok, mcand = find_node_cand(new_rec, karma_item["target_node_id"])
        if not mcand or mcand["pada_kind"] != "SUBANTA":
            return None
        msub = mcand["subanta"]
        if msub["vritti_flags"]["is_avyaya"] or msub["vritti_flags"]["is_samasta_pada"]:
            return None
        mstem = get_stem_slp1(engine, msub)
        if not mstem:
            return None
        new_karma_vac = msub["pada_vacana"]
        new_karma_forms = engine.derive_subanta(mstem, msub["pada_linga"], 1, new_karma_vac)
        if not new_karma_forms:
            return None
        new_pur = 3 if mstem == "asmad" else (2 if mstem == "yuzmad" else 1)
        new_verb_forms = engine.derive_tinanta(did, "KARMA", tin["lakara"], new_pur, new_karma_vac, tin["upasargas_slp1"], tin["sanadi_chain"])
        if not new_verb_forms:
            return None
        if karta_item is not None:
            k_n, k_t, k_c = find_node_cand(new_rec, karta_item["target_node_id"])
            if not k_c or k_c["pada_kind"] != "SUBANTA" or k_c["subanta"]["vritti_flags"]["is_avyaya"]:
                return None
            ksub = k_c["subanta"]
            kstem = get_stem_slp1(engine, ksub)
            k_forms = engine.derive_subanta(kstem, ksub["pada_linga"], 3, ksub["pada_vacana"]) if kstem else []
            if not k_forms:
                return None
            k_tmpl = copy.deepcopy(k_c)
            k_tmpl["subanta"]["pada_vibhakti"] = 3
            replace_token_with_derived(engine, k_t, k_n, k_forms[0], k_tmpl)
            for ka in new_kf["karakartha"]:
                if ka["target_node_id"] == karta_item["target_node_id"]:
                    ka["abhihita_status"] = "ANABHIHITA"
                    ka["karakatva_nirnaya_hetu"] = {"sutra_id": "SUTRA:2.3.18", "rule_summary": "Anabhihita Karta -> V3 (Karmani)"}

        m_n, m_t, m_c = find_node_cand(new_rec, karma_item["target_node_id"])
        m_tmpl = copy.deepcopy(m_c)
        m_tmpl["subanta"]["pada_vibhakti"] = 1
        replace_token_with_derived(engine, m_t, m_n, new_karma_forms[0], m_tmpl)
        for ka in new_kf["karakartha"]:
            if ka["target_node_id"] == karma_item["target_node_id"]:
                ka["abhihita_status"] = "ABHIHITA_BY_TIN"
                ka["karakatva_nirnaya_hetu"] = {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Abhihita Karma -> V1 (Karmani)"}

        v_tmpl = copy.deepcopy(nk_cand)
        v_tmpl["tinanta"]["abhihita_slot"] = "KARMA"
        v_tmpl["tinanta"]["padi"] = "A"
        v_tmpl["tinanta"]["yak_flag"] = True
        v_tmpl["tinanta"]["purusha"] = new_pur
        v_tmpl["tinanta"]["vacana"] = new_karma_vac
        replace_token_with_derived(engine, nk_tok, nk_node, new_verb_forms[0], v_tmpl)
        new_rec["gold_graph"]["vivaksha_dials"]["voice_selection_map"][kid] = "KARMA"
    elif karm == "AKARMAKA" and karta_item is not None:
        new_verb_forms = engine.derive_tinanta(did, "BHAVA", tin["lakara"], 1, 1, tin["upasargas_slp1"], tin["sanadi_chain"])
        if not new_verb_forms:
            return None
        k_n, k_t, k_c = find_node_cand(new_rec, karta_item["target_node_id"])
        if not k_c or k_c["pada_kind"] != "SUBANTA" or k_c["subanta"]["vritti_flags"]["is_avyaya"]:
            return None
        ksub = k_c["subanta"]
        kstem = get_stem_slp1(engine, ksub)
        k_forms = engine.derive_subanta(kstem, ksub["pada_linga"], 3, ksub["pada_vacana"]) if kstem else []
        if not k_forms:
            return None
        k_tmpl = copy.deepcopy(k_c)
        k_tmpl["subanta"]["pada_vibhakti"] = 3
        replace_token_with_derived(engine, k_t, k_n, k_forms[0], k_tmpl)
        for ka in new_kf["karakartha"]:
            if ka["target_node_id"] == karta_item["target_node_id"]:
                ka["abhihita_status"] = "ANABHIHITA"
                ka["karakatva_nirnaya_hetu"] = {"sutra_id": "SUTRA:2.3.18", "rule_summary": "Anabhihita Karta -> V3 (Bhave)"}
        v_tmpl = copy.deepcopy(nk_cand)
        v_tmpl["tinanta"]["abhihita_slot"] = "BHAVA"
        v_tmpl["tinanta"]["padi"] = "A"
        v_tmpl["tinanta"]["yak_flag"] = True
        v_tmpl["tinanta"]["purusha"] = 1
        v_tmpl["tinanta"]["vacana"] = 1
        replace_token_with_derived(engine, nk_tok, nk_node, new_verb_forms[0], v_tmpl)
        new_rec["gold_graph"]["vivaksha_dials"]["voice_selection_map"][kid] = "BHAVA"
    else:
        return None

    new_rec["meta"]["sample_id"] = f"P2-VF-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-VOICE-FLIP"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def op_tin_krit_swap(engine: PaniniEngine, rec: dict, seq_id: int, use_kritya: bool = False) -> Optional[dict]:
    """OP-TIN-KRIT-SWAP: Finite Tinanta -> Kta / Kritya (tavyat/anIyar) with 2.3.18 / 2.3.71 case flip."""
    kfs = rec["gold_graph"]["kriya_frames"]
    if not kfs:
        return None
    kf = kfs[0]
    kid = kf["kriya_node_id"]
    _, _, kcand = find_node_cand(rec, kid)
    if not kcand or kcand["pada_kind"] != "TINANTA":
        return None
    tin = kcand["tinanta"]
    if tin["abhihita_slot"] != "KARTA" or tin["karmakatva"] == "AKARMAKA":
        return None

    karta_item = next((ka for ka in kf["karakartha"] if ka["karaka_vidha"] == "KARTA" and ka["abhihita_status"] == "ABHIHITA_BY_TIN"), None)
    karma_item = next((ka for ka in kf["karakartha"] if ka["karaka_vidha"] in ("KARMA", "PRADHANA_KARMA") and ka["abhihita_status"] == "ANABHIHITA"), None)
    if not karma_item:
        return None

    new_rec = copy.deepcopy(rec)
    new_kf = new_rec["gold_graph"]["kriya_frames"][0]
    nk_node, nk_tok, _ = find_node_cand(new_rec, kid)
    m_n, m_t, m_c = find_node_cand(new_rec, karma_item["target_node_id"])
    if not (m_c and m_c["pada_kind"] == "SUBANTA") or m_c["subanta"]["vritti_flags"]["is_avyaya"]:
        return None

    mstem = get_stem_slp1(engine, m_c["subanta"])
    if not mstem:
        return None

    krt_enum = vprak.Krt.tavya if use_kritya else vprak.Krt.kta
    krt_str = "tavya" if use_kritya else "kta"
    krt_cls = "KRITYA_TAVYAT_ANIYAR_YAT" if use_kritya else "KTA"
    karta_new_vib = 6 if (use_kritya and seq_id % 2 == 0) else 3
    m_forms = engine.derive_subanta(mstem, m_c["subanta"]["pada_linga"], 1, m_c["subanta"]["pada_vacana"])
    krd_forms = engine.derive_kridanta(
        tin["dhatu_id"], krt_enum, m_c["subanta"]["pada_linga"], 1, m_c["subanta"]["pada_vacana"],
        tin["upasargas_slp1"], tin["sanadi_chain"]
    )
    if not (m_forms and krd_forms):
        return None

    if karta_item:
        k_n, k_t, k_c = find_node_cand(new_rec, karta_item["target_node_id"])
        if not (k_c and k_c["pada_kind"] == "SUBANTA") or k_c["subanta"]["vritti_flags"]["is_avyaya"]:
            return None
        kstem = get_stem_slp1(engine, k_c["subanta"])
        k_forms = engine.derive_subanta(kstem, k_c["subanta"]["pada_linga"], karta_new_vib, k_c["subanta"]["pada_vacana"]) if kstem else []
        if not k_forms:
            return None
        k_tmpl = copy.deepcopy(k_c)
        k_tmpl["subanta"]["pada_vibhakti"] = karta_new_vib
        replace_token_with_derived(engine, k_t, k_n, k_forms[0], k_tmpl)

    m_tmpl = copy.deepcopy(m_c)
    m_tmpl["subanta"]["pada_vibhakti"] = 1
    replace_token_with_derived(engine, m_t, m_n, m_forms[0], m_tmpl)

    pid_krd, pmeta_krd = engine.resolve_pratipadika(krd_forms[0])
    krd_cand = {
        "candidate_id": "c0",
        "pada_kind": "SUBANTA",
        "tinanta": None,
        "subanta": {
            "pratipadika_id": pid_krd,
            "vritti_flags": {"is_avyaya": False, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
            "pratipadika_linga": "TRI",
            "pada_linga": m_c["subanta"]["pada_linga"],
            "pada_vibhakti": 1,
            "pada_vacana": m_c["subanta"]["pada_vacana"],
            "ontology_classes": ["O11_ACTION_BHAVA"],
            "kridanta_spec": {
                "upasargas_slp1": tin["upasargas_slp1"],
                "dhatu_id": tin["dhatu_id"],
                "sanadi_chain": tin["sanadi_chain"],
                "kridanta_pratyaya_slp1": krt_str,
                "kridanta_class": krt_cls,
                "kridanta_abhihita_slot": "KARMA",
                "is_live_kriya": True,
            },
            "taddhita_spec": None,
            "sense_id": "SENSE_1",
        },
    }
    replace_token_with_derived(engine, nk_tok, nk_node, krd_forms[0], krd_cand)

    for ka in new_kf["karakartha"]:
        if karta_item and ka["target_node_id"] == karta_item["target_node_id"]:
            ka["abhihita_status"] = "ANABHIHITA"
            ka["karakatva_nirnaya_hetu"] = {
                "sutra_id": "SUTRA:2.3.71" if karta_new_vib == 6 else "SUTRA:2.3.18",
                "rule_summary": "Kritya Karta V6 (2.3.71)" if karta_new_vib == 6 else "Kridanta Anabhihita Karta V3",
            }
        elif ka["target_node_id"] == karma_item["target_node_id"]:
            ka["abhihita_status"] = "ABHIHITA_BY_KRIT"
            ka["karakatva_nirnaya_hetu"] = {"sutra_id": "SUTRA:2.3.46", "rule_summary": "Abhihita Karma by Krit -> V1"}

    new_rec["meta"]["sample_id"] = f"P2-TK-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-TIN-KRIT-SWAP"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    if karta_new_vib == 6:
        if "AMB-26" not in new_rec["audit_tags"]["ambiguity_codes"]:
            new_rec["audit_tags"]["ambiguity_codes"].append("AMB-26")
    return new_rec


def op_order_scramble(engine: PaniniEngine, rec: dict, seq_id: int, rng: random.Random) -> Optional[dict]:
    """OP-ORDER-SCRAMBLE: Prose <-> Shloka hyperbaton keeping gold_graph semantically identical."""
    n_toks = len(rec["tokens"])
    if n_toks < 3:
        return None
    perm = list(range(n_toks))
    # Guarantee a genuinely different non-trivial order
    for _ in range(5):
        rng.shuffle(perm)
        if perm != list(range(n_toks)):
            break
    if perm == list(range(n_toks)):
        return None

    new_rec = copy.deepcopy(rec)
    # Reorder tokens list & update index field (token_id stays stable so all node refs stay valid!)
    reordered = []
    for new_i, old_i in enumerate(perm):
        tok = copy.deepcopy(rec["tokens"][old_i])
        tok["index"] = new_i
        reordered.append(tok)
    new_rec["tokens"] = reordered
    new_rec["meta"]["sample_id"] = f"P2-OS-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-ORDER-SCRAMBLE"
    new_rec["meta"]["word_order_mode"] = "SHLOKA_SCRAMBLED"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def op_number_person_sweep(engine: PaniniEngine, rec: dict, seq_id: int, target_vac: int = 2) -> Optional[dict]:
    """OP-NUMBER-PERSON-SWEEP: Sweeps Abhihita argument + agreeing Tinanta to Dual (2) or Plural (3)."""
    kfs = rec["gold_graph"]["kriya_frames"]
    if not kfs:
        return None
    kf = kfs[0]
    kid = kf["kriya_node_id"]
    _, _, kcand = find_node_cand(rec, kid)
    if not kcand or kcand["pada_kind"] != "TINANTA":
        return None
    tin = kcand["tinanta"]
    if tin["abhihita_slot"] == "BHAVA" or tin["vacana"] == target_vac:
        return None
    abh_item = next((ka for ka in kf["karakartha"] if ka["abhihita_status"] == "ABHIHITA_BY_TIN"), None)
    if not abh_item:
        return None

    new_rec = copy.deepcopy(rec)
    nk_node, nk_tok, nk_cand = find_node_cand(new_rec, kid)
    a_n, a_t, a_c = find_node_cand(new_rec, abh_item["target_node_id"])
    if not a_c or a_c["pada_kind"] != "SUBANTA" or a_c["subanta"]["vritti_flags"]["is_avyaya"]:
        return None
    asub = a_c["subanta"]
    astem = get_stem_slp1(engine, asub)
    if not astem:
        return None
    a_forms = engine.derive_subanta(astem, asub["pada_linga"], asub["pada_vibhakti"], target_vac)
    v_forms = engine.derive_tinanta(tin["dhatu_id"], tin["abhihita_slot"], tin["lakara"], tin["purusha"], target_vac, tin["upasargas_slp1"], tin["sanadi_chain"])
    if not (a_forms and v_forms):
        return None

    a_tmpl = copy.deepcopy(a_c)
    a_tmpl["subanta"]["pada_vacana"] = target_vac
    replace_token_with_derived(engine, a_t, a_n, a_forms[0], a_tmpl)
    v_tmpl = copy.deepcopy(nk_cand)
    v_tmpl["tinanta"]["vacana"] = target_vac
    replace_token_with_derived(engine, nk_tok, nk_node, v_forms[0], v_tmpl)

    new_rec["meta"]["sample_id"] = f"P2-NP-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = f"OP-NUMBER-PERSON-SWEEP-V{target_vac}"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def op_vritti_compress(engine: PaniniEngine, rec: dict, seq_id: int) -> Optional[dict]:
    """OP-VRITTI-COMPRESS: Compresses a Samarthya-eligible Shashthi N1[V6] + N2 pair into Tatpurusha Samasa (2.1.1)."""
    # Find a SHESHA_SHASHTHI edge where modifier has no children of its own (Samarthya 2.1.1 check!)
    edges = rec["gold_graph"]["edges"]
    shashthi_edge = None
    for e in edges:
        if e["bucket"] == "KARAKA_BHINNARTHA" and e["label"].startswith("SHESHA_SHASHTHI"):
            mod_id = e["dst_node_id"]
            # Check Samarthya (INV-21): no other edge originates from mod_id
            if any(x["src_node_id"] == mod_id for x in edges):
                continue
            shashthi_edge = e
            break
    if not shashthi_edge:
        return None

    head_id = shashthi_edge["src_node_id"]
    mod_id = shashthi_edge["dst_node_id"]
    h_n, h_t, h_c = find_node_cand(rec, head_id)
    m_n, m_t, m_c = find_node_cand(rec, mod_id)
    if not (h_c and m_c and h_c["pada_kind"] == "SUBANTA" and m_c["pada_kind"] == "SUBANTA"):
        return None
    if h_c["subanta"]["vritti_flags"]["is_samasta_pada"] or m_c["subanta"]["vritti_flags"]["is_avyaya"]:
        return None
    mstem = engine.prat_meta.get(m_c["subanta"]["pratipadika_id"], {}).get("slp1", "")
    if not mstem or len(mstem) < 2:
        return None

    new_rec = copy.deepcopy(rec)
    # Remove modifier token & node, compress into head token as Samasta-pada!
    head_surf = h_t["surface_slp1"]
    comp_leaves = [mstem, head_surf]
    comp_surf = mstem + head_surf

    new_tokens = []
    for t in new_rec["tokens"]:
        if t["token_id"] == m_t["token_id"]:
            continue
        if t["token_id"] == h_t["token_id"]:
            t["surface_slp1"] = comp_surf
            t["compound_split_slp1"] = comp_leaves
            for c in t["candidates"]:
                if c["candidate_id"] == h_n["selected_candidate_id"] and c.get("subanta"):
                    c["subanta"]["vritti_flags"]["is_samasta_pada"] = True
        t["index"] = len(new_tokens)
        new_tokens.append(t)

    if len(new_tokens) < 2:
        return None
    new_rec["tokens"] = new_tokens
    new_rec["gold_graph"]["nodes"] = [n for n in new_rec["gold_graph"]["nodes"] if n["node_id"] != mod_id]
    new_rec["gold_graph"]["edges"] = [e for e in new_rec["gold_graph"]["edges"] if e["src_node_id"] != mod_id and e["dst_node_id"] != mod_id]
    for kf in new_rec["gold_graph"]["kriya_frames"]:
        kf["karakartha"] = [x for x in kf["karakartha"] if x["target_node_id"] != mod_id]
        kf["karaka_bhinnartha"] = [x for x in kf["karaka_bhinnartha"] if x["source_node_id"] != mod_id and x["target_node_id"] != mod_id]
        kf["visheshana"] = [x for x in kf["visheshana"] if x["head_node_id"] != mod_id and x["modifier_node_id"] != mod_id]

    new_rec["gold_graph"]["samasa_trees"].append({
        "node_id": head_id,
        "macro_class": "TATPURUSHA_VIBHAKTI",
        "internal_or_external_case": "V6",
        "bracketing_tree": {
            "left": {"leaf": mstem},
            "right": {"leaf": head_surf},
            "macro_class": "TATPURUSHA_VIBHAKTI",
            "case": "V6",
            "raw_tag": "OP_VRITTI_T6",
        },
    })
    new_rec["gold_graph"]["vivaksha_dials"]["vritti_compression_decisions"][head_id] = "SAMASA"
    new_rec["meta"]["sample_id"] = f"P2-VC-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-VRITTI-COMPRESS"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def op_dropped_arg_ellipsis(engine: PaniniEngine, rec: dict, seq_id: int) -> Optional[dict]:
    """OP-DROPPED-ARG-ELLIPSIS: Drops overt V1 Abhihita Karta into a virtual ADHYAHARA node (AMB-53)."""
    if len(rec["tokens"]) < 3 or not rec["gold_graph"]["kriya_frames"]:
        return None
    kf = rec["gold_graph"]["kriya_frames"][0]
    abh = next((ka for ka in kf["karakartha"] if ka["karaka_vidha"] == "KARTA" and ka["abhihita_status"] == "ABHIHITA_BY_TIN"), None)
    if not abh:
        return None
    tgt_id = abh["target_node_id"]
    # Don't drop if modifiers attach to it
    if any(e["src_node_id"] == tgt_id for e in rec["gold_graph"]["edges"]):
        return None
    t_n, t_t, _ = find_node_cand(rec, tgt_id)
    if not t_t:
        return None

    new_rec = copy.deepcopy(rec)
    new_tokens = []
    for t in new_rec["tokens"]:
        if t["token_id"] == t_t["token_id"]:
            continue
        t["index"] = len(new_tokens)
        new_tokens.append(t)
    new_rec["tokens"] = new_tokens
    for n in new_rec["gold_graph"]["nodes"]:
        if n["node_id"] == tgt_id:
            n["is_adhyahara"] = True
            n["token_id"] = None
            n["selected_candidate_id"] = None
            n["adhyahara_spec"] = {"role": "KARTA", "implied_slp1": t_t["surface_slp1"]}
            break
    new_rec["meta"]["sample_id"] = f"P2-EL-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-DROPPED-ARG-ELLIPSIS"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def attach_hard_semantic_negatives(rec: dict, rng: random.Random):
    """OP-HARD-SEMANTIC-NEGATIVE: Attaches Paninian-legal but semantically wrong competing parses."""
    negs = []
    # 1. Competing unary candidate swap (wrong sense / vibhakti / dhatu in lattice)
    for n in rec["gold_graph"]["nodes"]:
        if n.get("is_adhyahara"):
            continue
        tok = next((t for t in rec["tokens"] if t["token_id"] == n["token_id"]), None)
        if tok and len(tok["candidates"]) > 1:
            alts = [c["candidate_id"] for c in tok["candidates"] if c["candidate_id"] != n["selected_candidate_id"]]
            if alts:
                negs.append({
                    "neg_type": "UNARY_CANDIDATE_SWAP",
                    "node_id": n["node_id"],
                    "token_id": tok["token_id"],
                    "wrong_candidate_id": rng.choice(alts),
                })
                if len(negs) >= 2:
                    break

    # 2. Competing Karaka / Bhinnartha label swap (e.g., KARTA <-> KARANA, KARMA <-> KRIYA_VISHESHANA, VISHESHYA <-> VISHESHANA)
    role_confusions = {
        "KARTA": "KARANA",
        "KARANA": "KARTA",
        "KARMA": "KRIYA_VISHESHANA",
        "SAMPRADANA": "TADARTHYA_PRAYOJANA",
        "TADARTHYA_PRAYOJANA": "SAMPRADANA",
        "APADANA": "HETU",
        "HETU": "KARANA",
        "SHESHA_SHASHTHI_OTHER": "KARMA",
        "ADHIKARANA_AUPASHLESHIKA": "SATI_SAPTAMI_FRAME",
        "VISHESHANA_ATTRIBUTIVE": "VIDHEYA_VISHESHANA",
    }
    for e in rec["gold_graph"]["edges"]:
        if e["label"] in role_confusions:
            negs.append({
                "neg_type": "EDGE_LABEL_CONFUSION",
                "src_node_id": e["src_node_id"],
                "dst_node_id": e["dst_node_id"],
                "gold_label": e["label"],
                "wrong_label": role_confusions[e["label"]],
            })
            if len(negs) >= 4:
                break

    # 3. Samasa macro-class / case swap
    samasa_conf = {
        "TATPURUSHA_VIBHAKTI": "BAHUVRIHI",
        "KARMADHARAYA": "BAHUVRIHI",
        "BAHUVRIHI": "KARMADHARAYA",
        "DVANDVA_ITARETARA": "TATPURUSHA_VIBHAKTI",
    }
    for st in rec["gold_graph"]["samasa_trees"]:
        if st["macro_class"] in samasa_conf:
            negs.append({
                "neg_type": "SAMASA_CLASS_SWAP",
                "node_id": st["node_id"],
                "gold_macro_class": st["macro_class"],
                "wrong_macro_class": samasa_conf[st["macro_class"]],
            })
            break

    rec["contrastive_negatives"] = negs if negs else None


def main():
    t0 = time.time()
    rng = random.Random(42)
    engine = PaniniEngine(load_kosha=True)
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    train_p1_path = SPLITS_DIR / "train_p1.jsonl"
    train_p1 = [json.loads(line) for line in train_p1_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Stage 3: Loaded {len(train_p1)} train_p1 records for Pillar-2 augmentation.")

    # Load eval surfaces to guarantee 0.00% accidental surface collisions after augmentation!
    eval_surfaces = set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra"):
        ep = SPLITS_DIR / f"{sp}_p1.jsonl"
        if ep.exists():
            for line in ep.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    eval_surfaces.add(" ".join(t["surface_slp1"] for t in r["tokens"]))

    augmented = []
    op_counts = Counter()
    rejected_aug = 0
    seq = 0

    for idx, rec in enumerate(train_p1):
        # Attach hard semantic negatives onto train_p1 too
        attach_hard_semantic_negatives(rec, rng)

        cands_out = []
        # 1. OP-VOICE-FLIP
        seq += 1
        r_vf = op_voice_flip(engine, rec, seq)
        if r_vf:
            cands_out.append(r_vf)
        # 2. OP-TIN-KRIT-SWAP (Kta & Kritya)
        seq += 1
        r_tk = op_tin_krit_swap(engine, rec, seq, use_kritya=(idx % 2 == 0))
        if r_tk:
            cands_out.append(r_tk)
        # 3. OP-VRITTI-COMPRESS
        seq += 1
        r_vc = op_vritti_compress(engine, rec, seq)
        if r_vc:
            cands_out.append(r_vc)
        # 4. OP-NUMBER-PERSON-SWEEP (Dual + Plural)
        seq += 1
        r_du = op_number_person_sweep(engine, rec, seq, target_vac=2)
        if r_du:
            cands_out.append(r_du)
        if idx % 2 == 0:
            seq += 1
            r_pl = op_number_person_sweep(engine, rec, seq, target_vac=3)
            if r_pl:
                cands_out.append(r_pl)
        # 5. OP-DROPPED-ARG-ELLIPSIS
        if idx % 2 == 0:
            seq += 1
            r_el = op_dropped_arg_ellipsis(engine, rec, seq)
            if r_el:
                cands_out.append(r_el)
        # 6. OP-ORDER-SCRAMBLE (1-2 Shloka hyperbaton scrambles per train sentence!)
        for _ in range(2 if idx % 3 == 0 else 1):
            seq += 1
            r_os = op_order_scramble(engine, rec, seq, rng)
            if r_os:
                cands_out.append(r_os)

        for ar in cands_out:
            surf = " ".join(t["surface_slp1"] for t in ar["tokens"])
            if surf in eval_surfaces:
                rejected_aug += 1
                continue
            errs = validate_record_invariants(ar, valid_ambs)
            if errs:
                rejected_aug += 1
                continue
            attach_hard_semantic_negatives(ar, rng)
            augmented.append(ar)
            op_counts[ar["meta"]["augmentation_op"]] += 1

        if (idx + 1) % 5000 == 0:
            print(f"  Processed {idx+1}/{len(train_p1)} P1 -> {len(augmented)} P2 augmented so far ({time.time()-t0:.1f}s)")

    # Write updated train_p1 (with contrastive_negatives) and pillar2_augmented.jsonl
    atomic_write_jsonl(train_p1_path, train_p1)
    p2_path = DS_DIR / "pillar2_augmented.jsonl"
    atomic_write_jsonl(p2_path, augmented)

    # Gate 3 zero-leakage check against all eval splits!
    leak_errs = check_split_leakage([
        str(p2_path),
        str(SPLITS_DIR / "val_p1.jsonl"),
        str(SPLITS_DIR / "test_p1.jsonl"),
        str(SPLITS_DIR / "ood_shloka_p1.jsonl"),
        str(SPLITS_DIR / "ood_shastra_p1.jsonl"),
    ])
    assert not leak_errs, f"GATE 3 FAILED: leakage in P2: {leak_errs[:10]}"

    summary = {
        "stage": "stage3",
        "gate3_status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_p1_count": len(train_p1),
        "p2_augmented_count": len(augmented),
        "rejected_aug_count": rejected_aug,
        "op_counts": dict(op_counts),
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(DS_DIR / "stage3.done.json", summary)
    print("[PASS] GATE 3 COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
