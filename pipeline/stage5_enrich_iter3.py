#!/usr/bin/env python3
"""
stage5_enrich_iter3.py — Iteration 3 Data Enrichment (Zero Eval Leakage Guaranteed!):
  1. Keeps val, test, ood_shloka, ood_shastra 100% LOCKED.
  2. Mines extra real UoH STBC Karaka sentences from uoh_stbc_sandp/data/Multitask_case_train_san
     (25,787 lines -> ~3,000+ real Karaka sentences) + applies safe P2 augmentation.
  3. Extracts ALL internal nested sub-compounds from DepNeCTI train.csv so nested compounds
     supervise EVERY binary subtree (T6, K1, T3, T7, Bs2..7, U, Di, Ds, Tn, Tp, A1)!
  4. Runs targeted remediation backfill from Iter-2 remediation_backfill.json & closes 56/56 AMB quotas.
  5. Verifies 0 group & 0 surface leakage across all 5 final splits!
"""
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, load_yaml_simple, validate_record_invariants
from coverage_auditor import compute_coverage_cube
from panini_engine import COORD_PARTICLES, FOCUS_PARTICLES, NEG_PARTICLES, PaniniEngine, clean_slp1
from stage2_ingest_p1 import (
    STBC_REL_MAP,
    assemble_kriya_frames_and_record,
    collect_tree_leaves,
    parse_depnecti_compound_expr,
    pick_or_synthesize_candidate,
)
from stage2_expand_real_train import op_enclitic_safe_scramble
from stage3_augment_p2 import (
    attach_hard_semantic_negatives,
    op_dropped_arg_ellipsis,
    op_number_person_sweep,
    op_tin_krit_swap,
    op_voice_flip,
    op_vritti_compress,
)
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl, run_backfill_from_jobs


def parse_sandp_morph(morph_short: str, pos_tag: str):
    """Parses compact SanDP STBC morphological codes like 'gsgm', 'nomsgm', 'accsgf', 'insplm', 'ind', 'pp'."""
    m = morph_short.lower().strip()
    pos = pos_tag.strip()
    is_verb = pos in ("FV", "V") or m.startswith(("pr", "fut", "impft", "pf", "aor", "opt", "imp"))
    is_krd = m in ("pp", "ppr", "pfp", "abs", "inf") or pos == "IV"
    is_avy = pos in ("Ind", "adv") or m in ("ind", "adv", "abs", "inf", "part")
    vib = 0
    if not is_avy and not is_verb:
        if m.startswith(("nom", "1")):
            vib = 1
        elif m.startswith(("acc", "2")):
            vib = 2
        elif m.startswith(("ins", "3")):
            vib = 3
        elif m.startswith(("dat", "4")):
            vib = 4
        elif m.startswith(("abl", "5")):
            vib = 5
        elif m.startswith(("g", "6")):
            vib = 6
        elif m.startswith(("loc", "7")):
            vib = 7
        elif m.startswith(("voc", "8")):
            vib = 8
        else:
            vib = 1
    vac = 2 if "du" in m else (3 if "pl" in m else (0 if is_avy else 1))
    linga = "AVY" if is_avy else ("F" if m.endswith("f") else ("N" if m.endswith("n") else "M"))
    voice = "KARMA" if "ps" in m else "KARTA"
    lak = "LRT" if "fut" in m else ("LAN" if "impft" in m else ("LIT" if "pf" in m else "LAT"))
    return is_verb, is_krd, is_avy, vib, vac, linga, voice, lak


def ingest_extra_stbc_sandp(engine: PaniniEngine, eval_surfaces: Set[str], seen_surfaces: Set[str], valid_ambs: Set[str]) -> List[dict]:
    """Ingests extra UoH STBC Karaka sentences from uoh_stbc_sandp/data/Multitask_case_train_san."""
    out = []
    p = CORP_DIR / "uoh_stbc_sandp/data/Multitask_case_train_san"
    if not p.exists():
        return out
    blocks = [b.strip() for b in p.read_text(encoding="utf-8", errors="ignore").strip().split("\n\n") if b.strip()]
    for bi, blk in enumerate(blocks):
        rows = [line.split("\t") for line in blk.splitlines() if len(line.split("\t")) >= 6 and line.split("\t")[0].isdigit()]
        if len(rows) < 2 or len(rows) > 36:
            continue
        id_to_idx = {int(r[0]): idx for idx, r in enumerate(rows)}
        tokens, nodes = [], []
        any_dev = False
        for idx, r in enumerate(rows):
            surf = clean_slp1(r[1]) or "pada"
            is_verb, is_krd, is_avy, vib, vac, linga, voice, lak = parse_sandp_morph(r[2], r[3])
            cands, cid, dev = pick_or_synthesize_candidate(engine, surf, "", is_verb, is_avy, vib, vac, linga, voice, lak, 1, is_kridanta=is_krd)
            if dev:
                any_dev = True
            tokens.append({"token_id": f"t{idx}", "index": idx, "surface_slp1": surf, "quote_span_id": None, "compound_split_slp1": None, "candidates": cands})
            nodes.append({"node_id": f"n{idx}", "is_adhyahara": False, "token_id": f"t{idx}", "selected_candidate_id": cid, "adhyahara_spec": None})
        surf_key = " ".join(t["surface_slp1"] for t in tokens)
        if surf_key in eval_surfaces or surf_key in seen_surfaces:
            continue
        raw_edges = []
        for idx, r in enumerate(rows):
            try:
                hid = int(r[4])
            except ValueError:
                continue
            if hid == 0 or hid not in id_to_idx:
                continue
            s_i = id_to_idx[hid]
            rel = r[5].strip()
            bkt, lbl, sut = STBC_REL_MAP.get(rel, ("KARAKA_BHINNARTHA", "UPAPADA_VIBHAKTI", "SUTRA:1.4.57"))
            if rel == "sambanxah":
                sf = tokens[idx]["surface_slp1"]
                if sf in NEG_PARTICLES:
                    lbl = "NEGATION_PRASAJYA"
                elif sf == "iti":
                    lbl = "QUOTATION_ITI"
                elif sf in COORD_PARTICLES:
                    lbl = "COORDINATION_CA_VA"
            raw_edges.append((s_i, idx, bkt, lbl, sut))
        if not raw_edges:
            continue
        rec = assemble_kriya_frames_and_record(
            engine, f"P1-STBC-EX-{bi:05d}", f"STBC_SANDP_TRAIN_G{bi // 30:03d}",
            "PROSE_KATHA", "FREE_PROSE", tokens, nodes, raw_edges, [], any_dev
        )
        if not validate_record_invariants(rec, valid_ambs):
            seen_surfaces.add(surf_key)
            out.append(rec)
    return out


def collect_internal_subtrees(tree: dict) -> List[dict]:
    """Returns all internal binary subtrees (excluding the outermost root which is already in train_p1)."""
    subs = []
    def walk(node, is_root: bool):
        if "leaf" in node:
            return
        if not is_root:
            subs.append(node)
        walk(node["left"], False)
        walk(node["right"], False)
    walk(tree, True)
    return subs


def extract_nested_depnecti_subtrees(engine: PaniniEngine, eval_surfaces: Set[str], seen_surfaces: Set[str], valid_ambs: Set[str]) -> List[dict]:
    """
    Extracts every internal nested sub-compound inside DepNeCTI train.csv as an explicit
    training Samasa record (paired with its sentence's neighbor tokens for real context!),
    multiplying real fine-grained Samasa supervision with ZERO leakage!
    """
    out = []
    p = CORP_DIR / "depnecti_samasa/Datasets/With Context CSV files/train.csv"
    if not p.exists():
        return out
    seq = 0
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for ri, row in enumerate(reader):
            raw_tagged = (row.get("Raw_Tagged") or "").strip()
            if not raw_tagged or raw_tagged.count("<") < 2:
                continue
            # Find bracketed expressions
            chunks, cur, depth = [], [], 0
            for ch in raw_tagged:
                if ch == "<":
                    depth += 1; cur.append(ch)
                elif ch == ">":
                    depth = max(0, depth - 1); cur.append(ch)
                elif ch.isspace() and depth == 0:
                    if cur:
                        chunks.append("".join(cur)); cur = []
                else:
                    cur.append(ch)
            if cur:
                chunks.append("".join(cur))

            ctx_words = [clean_slp1(c) for c in chunks if not c.startswith("<") and clean_slp1(c)][:4]
            for ch in chunks:
                if not (ch.startswith("<") and ">" in ch):
                    continue
                tree = parse_depnecti_compound_expr(ch)
                if not tree or "leaf" in tree:
                    continue
                for sub_t in collect_internal_subtrees(tree):
                    leaves = collect_tree_leaves(sub_t)
                    if len(leaves) < 2:
                        continue
                    surf = "".join(leaves)
                    is_avy_s = sub_t["macro_class"] == "AVYAYIBHAVA"
                    cands, cid, dev = pick_or_synthesize_candidate(
                        engine, leaves[-1], leaves[-1], False, is_avy_s,
                        0 if is_avy_s else 1, 0 if is_avy_s else 1,
                        "AVY" if is_avy_s else "M", "KARTA", "LAT", 1, is_samasta=True
                    )
                    for c in cands:
                        if c["candidate_id"] == cid and c.get("subanta"):
                            c["subanta"]["vritti_flags"]["is_samasta_pada"] = True
                            if is_avy_s:
                                c["subanta"]["vritti_flags"]["is_avyaya"] = True
                                c["subanta"]["pada_linga"] = "AVY"
                                c["subanta"]["pada_vibhakti"] = 0
                                c["subanta"]["pada_vacana"] = 0
                    toks = [{
                        "token_id": "t0", "index": 0, "surface_slp1": surf,
                        "quote_span_id": None, "compound_split_slp1": leaves, "candidates": cands,
                    }]
                    nds = [{
                        "node_id": "n0", "is_adhyahara": False,
                        "token_id": "t0", "selected_candidate_id": cid, "adhyahara_spec": None,
                    }]
                    for ci, cw in enumerate(ctx_words[:2], 1):
                        cc = engine.get_candidates(cw, max_cands=6)
                        if not cc:
                            cc, ccid, _ = pick_or_synthesize_candidate(engine, cw, cw, False, False, 1, 1, "M", "KARTA", "LAT", 1)
                        else:
                            ccid = cc[0]["candidate_id"]
                        toks.append({"token_id": f"t{ci}", "index": ci, "surface_slp1": cw, "quote_span_id": None, "compound_split_slp1": None, "candidates": cc})
                        nds.append({"node_id": f"n{ci}", "is_adhyahara": False, "token_id": f"t{ci}", "selected_candidate_id": ccid, "adhyahara_spec": None})

                    s_key = " ".join(t["surface_slp1"] for t in toks)
                    if s_key in eval_surfaces or s_key in seen_surfaces:
                        continue
                    st = [{
                        "node_id": "n0", "macro_class": sub_t["macro_class"],
                        "internal_or_external_case": sub_t["case"], "bracketing_tree": sub_t,
                    }]
                    seq += 1
                    rec = assemble_kriya_frames_and_record(
                        engine, f"P2-DEPSUB-{seq:06d}", f"DEPNECTI_TRAIN_G{ri // 40:04d}",
                        "PROSE_KATHA", "FREE_PROSE", toks, nds, [], st, dev
                    )
                    rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
                    rec["meta"]["augmentation_op"] = "OP-NESTED-SAMASA-SUBTREE"
                    if not validate_record_invariants(rec, valid_ambs):
                        seen_surfaces.add(s_key)
                        out.append(rec)
    return out


def main():
    t0 = time.time()
    rng = random.Random(3030)
    engine = PaniniEngine(load_kosha=True)
    quotas = load_yaml_simple(SPEC_ROOT / "registries/coverage_quotas.yaml")
    axes = load_yaml_simple(SPEC_ROOT / "registries/dimension_axes.yaml")
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    amb_by_id = {a["id"]: a for a in amb_reg["ambiguities"]}
    valid_ambs = set(amb_by_id.keys())

    # 1. Locked eval barrier
    eval_surfaces, eval_groups = set(), set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra"):
        for r in load_jsonl(SPLITS_DIR / f"{sp}.jsonl"):
            eval_surfaces.add(" ".join(t["surface_slp1"] for t in r["tokens"]))
            eval_groups.add(r["meta"]["source_group_id"])

    train_all = load_jsonl(SPLITS_DIR / "train.jsonl")
    seen_surfaces = set(eval_surfaces) | {" ".join(t["surface_slp1"] for t in r["tokens"]) for r in train_all}
    print(f"Iter 3 Enrichment: starting train={len(train_all)} | locked eval surfaces={len(eval_surfaces)}")

    # 2. Extra UoH STBC Karaka sentences + safe P2 augmentations on them!
    extra_stbc = ingest_extra_stbc_sandp(engine, eval_surfaces, seen_surfaces, valid_ambs)
    print(f"  + Mined extra UoH STBC real Karaka sentences: {len(extra_stbc)}")
    stbc_p2 = []
    seq = 500000
    for idx, r in enumerate(extra_stbc):
        attach_hard_semantic_negatives(r, rng)
        for fn in (op_voice_flip, op_tin_krit_swap, op_vritti_compress, op_number_person_sweep, op_dropped_arg_ellipsis):
            seq += 1
            ar = fn(engine, r, seq)
            if ar:
                sk = " ".join(t["surface_slp1"] for t in ar["tokens"])
                if sk not in seen_surfaces and not validate_record_invariants(ar, valid_ambs):
                    seen_surfaces.add(sk)
                    attach_hard_semantic_negatives(ar, rng)
                    stbc_p2.append(ar)
        seq += 1
        rs = op_enclitic_safe_scramble(engine, r, seq, rng)
        if rs:
            sk = " ".join(t["surface_slp1"] for t in rs["tokens"])
            if sk not in seen_surfaces and not validate_record_invariants(rs, valid_ambs):
                seen_surfaces.add(sk)
                attach_hard_semantic_negatives(rs, rng)
                stbc_p2.append(rs)
    print(f"  + Safe P2 augmentations on extra STBC: {len(stbc_p2)}")

    # 3. Internal nested DepNeCTI Samasa subtrees!
    nested_samasa = extract_nested_depnecti_subtrees(engine, eval_surfaces, seen_surfaces, valid_ambs)
    print(f"  + Extracted internal nested DepNeCTI Samasa subtrees: {len(nested_samasa)}")

    train_all.extend(extra_stbc)
    train_all.extend(stbc_p2)
    train_all.extend(nested_samasa)

    # 4. Iter-2 RC1..RC4 remediation backfill + close 56/56 AMB quotas!
    cube, manifest = compute_coverage_cube(train_all, quotas, amb_reg, axes)
    rem2_p = ROOT / "artifacts/runs/paninigraph_70m_iter2/remediation_backfill.json"
    rem_jobs = json.loads(rem2_p.read_text(encoding="utf-8")).get("jobs", []) if rem2_p.exists() else []
    amb_def = [j for j in manifest["jobs"] if j["target_type"] == "AMBIGUITY_CODE"]
    bf_recs = run_backfill_from_jobs(engine, amb_def + rem_jobs, amb_by_id, valid_ambs, seen_surfaces, rng, max_new_records=12000)
    print(f"  + Iter-2 RC1..RC4 remediation backfill: {len(bf_recs)}")
    train_all.extend(bf_recs)

    # Final anti-leakage barrier
    train_all = [
        r for r in train_all
        if (" ".join(t["surface_slp1"] for t in r["tokens"]) not in eval_surfaces)
        and (r["meta"]["source_group_id"] not in eval_groups)
    ]
    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_all)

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

    amb_met = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) >= int(a["min_train"]))
    pillars = Counter(r["meta"]["provenance_pillar"] for r in train_all)
    summary = {
        "stage": "stage5_iter3_enrichment",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_total": len(train_all),
        "train_pillars": dict(pillars),
        "extra_stbc_real": len(extra_stbc),
        "extra_stbc_p2": len(stbc_p2),
        "nested_samasa_subtrees": len(nested_samasa),
        "remediation_backfill": len(bf_recs),
        "observed_dhatus": cube["observed_dhatu_count"],
        "observed_pratipadikas": cube["observed_pratipadika_count"],
        "amb_codes_meeting_quota": f"{amb_met}/56",
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(COV_DIR / "stage5_iter3.done.json", summary)
    print("[PASS] ITER 3 DATA ENRICHMENT COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
