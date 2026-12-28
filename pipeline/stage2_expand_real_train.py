#!/usr/bin/env python3
"""
Stage 2-Expand & Stage 3-V2 & Stage 5-V2:
Closed-Loop Remediation Data Expansion (Iteration 2) driven by Iter-1 error_tracer.py!

1. Keeps val.jsonl, test.jsonl, ood_shloka.jsonl, ood_shastra.jsonl 100% LOCKED (zero leakage!).
2. Mines ALL remaining real dependency-annotated sentences from:
   - UD_Sanskrit-Vedic train (full 21,477 sents, up from 12,000)
   - DCS all 74 dependency-annotated works (up to 48,363 sents, strictly excluding held-out OOD works & eval surfaces!)
3. Re-runs improved Stage 3 P2 augmentation (enclitic-preserving hyperbaton scramble so iti/eva/ca/na
   stay anchored to their host word, plus rich VoiceFlip, TinKrit, NumSweep, VrittiCompress, Ellipsis).
4. Runs Stage 5 remediation backfill targeting Iter-1's RC1..RC4 jobs + closing 56/56 AMB quotas.
5. Verifies ZERO group or surface leakage across all 5 final splits!
"""
import copy
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Set

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, load_yaml_simple, validate_record_invariants
from coverage_auditor import compute_coverage_cube
from panini_engine import COORD_PARTICLES, FOCUS_PARTICLES, NEG_PARTICLES, PaniniEngine
from stage2_ingest_p1 import conllu_sent_to_record, parse_conllu_sentences
from stage3_augment_p2 import (
    attach_hard_semantic_negatives,
    op_dropped_arg_ellipsis,
    op_number_person_sweep,
    op_tin_krit_swap,
    op_voice_flip,
    op_vritti_compress,
)
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl, run_backfill_from_jobs

ENCLITICS = NEG_PARTICLES | FOCUS_PARTICLES | COORD_PARTICLES | {"iti", "iva", "yadi", "ced"}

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


def op_enclitic_safe_scramble(engine: PaniniEngine, rec: dict, seq_id: int, rng: random.Random):
    """
    Enclitic-preserving Sanskrit Shloka hyperbaton scramble:
    Keeps enclitic particles (iti, eva, ca, hi, tu, api, iva, sma) glued to their immediately
    preceding anchor word, and na/mA glued to their immediately following word, while permuting chunks!
    """
    toks = rec["tokens"]
    n = len(toks)
    if n < 4:
        return None
    chunks = []
    i = 0
    while i < n:
        surf = toks[i]["surface_slp1"]
        if surf in NEG_PARTICLES and i + 1 < n:
            chunks.append([i, i + 1])
            i += 2
        elif surf in (FOCUS_PARTICLES | COORD_PARTICLES | {"iti", "iva"}) and chunks:
            chunks[-1].append(i)
            i += 1
        else:
            chunks.append([i])
            i += 1
    if len(chunks) < 3:
        return None

    perm_chunks = list(chunks)
    for _ in range(5):
        rng.shuffle(perm_chunks)
        if perm_chunks != chunks:
            break
    if perm_chunks == chunks:
        return None

    flat_perm = [idx for ch in perm_chunks for idx in ch]
    new_rec = copy.deepcopy(rec)
    reordered = []
    for new_i, old_i in enumerate(flat_perm):
        tk = copy.deepcopy(toks[old_i])
        tk["index"] = new_i
        reordered.append(tk)
    new_rec["tokens"] = reordered
    new_rec["meta"]["sample_id"] = f"P2-OS2-{seq_id:06d}"
    new_rec["meta"]["provenance_pillar"] = "P2_AUGMENTED"
    new_rec["meta"]["parent_sample_id"] = rec["meta"]["sample_id"]
    new_rec["meta"]["augmentation_op"] = "OP-ORDER-SCRAMBLE-SAFE"
    new_rec["meta"]["word_order_mode"] = "SHLOKA_SCRAMBLED"
    new_rec["audit_tags"] = engine.compute_audit_tags(new_rec)
    return new_rec


def main():
    t0 = time.time()
    rng = random.Random(2027)
    engine = PaniniEngine(load_kosha=True)
    quotas = load_yaml_simple(SPEC_ROOT / "registries/coverage_quotas.yaml")
    axes = load_yaml_simple(SPEC_ROOT / "registries/dimension_axes.yaml")
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    amb_by_id = {a["id"]: a for a in amb_reg["ambiguities"]}
    valid_ambs = set(amb_by_id.keys())

    # 1. Load LOCKED eval splits (NEVER modified!) to enforce 0.00% leakage
    eval_surfaces: Set[str] = set()
    eval_groups: Set[str] = set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra"):
        recs = load_jsonl(SPLITS_DIR / f"{sp}.jsonl")
        for r in recs:
            eval_surfaces.add(" ".join(t["surface_slp1"] for t in r["tokens"]))
            eval_groups.add(r["meta"]["source_group_id"])
    print(f"Locked eval barrier: {len(eval_surfaces)} surfaces, {len(eval_groups)} source_group_ids")

    # 2. Load existing train_p1 + mine ALL remaining real UD Vedic & DCS dep-annotated train sentences!
    train_p1 = load_jsonl(SPLITS_DIR / "train_p1.jsonl")
    seen_surfaces = set(eval_surfaces) | {" ".join(t["surface_slp1"] for t in r["tokens"]) for r in train_p1}
    print(f"Existing train_p1: {len(train_p1)} records")

    added_ved = 0
    ved_p = CORP_DIR / "ud_vedic/sa_vedic-ud-train.conllu"
    if ved_p.exists():
        sents = parse_conllu_sentences(ved_p, max_sents=30000)
        for i, (meta, rows) in enumerate(sents):
            cite = meta.get("citation_text", "VEDIC")
            gid = f"UD_VEDIC_TRAIN_{cite}_{i // 40:03d}"
            if gid in eval_groups:
                continue
            rec = conllu_sent_to_record(engine, rows, f"P1-VED-EX-{i:05d}", gid, "ARSHA_EPIC", "FREE_PROSE", is_vedic=True)
            if not rec:
                continue
            surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
            if surf in seen_surfaces or validate_record_invariants(rec, valid_ambs):
                continue
            seen_surfaces.add(surf)
            train_p1.append(rec)
            added_ved += 1
    print(f"Mined additional UD_Vedic real train sentences: +{added_ved}")

    # Mine ALL remaining DCS dependency-annotated files (excluding OOD works & eval groups/surfaces!)
    added_dcs = 0
    dcs_root = CORP_DIR / "dcs/dcs/data/conllu/files"
    for w in sorted(os.listdir(dcs_root)):
        if w in OOD_SHLOKA_WORKS or w in OOD_SHASTRA_WORKS:
            continue
        wd = dcs_root / w
        if not wd.is_dir():
            continue
        w_low = w.lower()
        if any(k in w_low for k in ("purāṇa", "bhārata", "rāmāyaṇa", "harivaṃśa", "gītā")):
            reg, wom = "ITIHASA_PURANA", "SHLOKA_SCRAMBLED"
        elif any(k in w_low for k in ("bhāṣya", "sūtra", "śāstra", "ṭīkā", "vṛtti")):
            reg, wom = "SHASTRA_BHASHYA", "FREE_PROSE"
        else:
            reg, wom = "PROSE_KATHA", "FREE_PROSE"
        for fi, cf in enumerate(sorted(wd.glob("*.conllu"))):
            txt = cf.read_text(encoding="utf-8", errors="ignore")
            if "\tnsubj\t" not in txt and "\tobj\t" not in txt and "\tnmod\t" not in txt:
                continue
            gid = f"DCS_{re.sub(r'[^A-Za-z0-9]', '_', w)}_{fi // 3:03d}"
            if gid in eval_groups:
                continue
            sents = parse_conllu_sentences(cf, max_sents=500)
            for si, (meta, rows) in enumerate(sents):
                rec = conllu_sent_to_record(engine, rows, f"P1-DCS-EX-{added_dcs:06d}", gid, reg, wom, is_vedic=False)
                if not rec:
                    continue
                surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
                if surf in seen_surfaces or validate_record_invariants(rec, valid_ambs):
                    continue
                seen_surfaces.add(surf)
                train_p1.append(rec)
                added_dcs += 1
    print(f"Mined additional DCS real train sentences: +{added_dcs} -> total train_p1 = {len(train_p1)} ({time.time()-t0:.1f}s)")
    atomic_write_jsonl(SPLITS_DIR / "train_p1.jsonl", train_p1)

    # 3. Clean P2 Augmentation (V2): balanced enclitic-safe scramble (~25% of P1) + rich Paninian structural operators!
    print("Running upgraded Pillar-2 augmentation (enclitic-safe hyperbaton + Paninian operators)...")
    p2_recs = []
    op_counts = Counter()
    seq = 0
    for idx, rec in enumerate(train_p1):
        attach_hard_semantic_negatives(rec, rng)
        cands_out = []
        seq += 1
        r_vf = op_voice_flip(engine, rec, seq)
        if r_vf:
            cands_out.append(r_vf)
        seq += 1
        r_tk = op_tin_krit_swap(engine, rec, seq, use_kritya=(idx % 2 == 0))
        if r_tk:
            cands_out.append(r_tk)
        seq += 1
        r_vc = op_vritti_compress(engine, rec, seq)
        if r_vc:
            cands_out.append(r_vc)
        seq += 1
        r_du = op_number_person_sweep(engine, rec, seq, target_vac=2)
        if r_du:
            cands_out.append(r_du)
        if idx % 2 == 0:
            seq += 1
            r_pl = op_number_person_sweep(engine, rec, seq, target_vac=3)
            if r_pl:
                cands_out.append(r_pl)
        if idx % 2 == 0:
            seq += 1
            r_el = op_dropped_arg_ellipsis(engine, rec, seq)
            if r_el:
                cands_out.append(r_el)
        # Enclitic-safe scramble on ~25% of train_p1 (balanced prose vs Shloka!)
        if idx % 4 == 0:
            seq += 1
            r_os = op_enclitic_safe_scramble(engine, rec, seq, rng)
            if r_os:
                cands_out.append(r_os)

        for ar in cands_out:
            surf = " ".join(t["surface_slp1"] for t in ar["tokens"])
            if surf in eval_surfaces or validate_record_invariants(ar, valid_ambs):
                continue
            attach_hard_semantic_negatives(ar, rng)
            p2_recs.append(ar)
            op_counts[ar["meta"]["augmentation_op"]] += 1

    print(f"Upgraded P2 count: {len(p2_recs)} | ops={dict(op_counts)}")
    atomic_write_jsonl(DS_DIR / "pillar2_augmented.jsonl", p2_recs)

    # 4. Assemble train.jsonl = expanded train_p1 + upgraded P2 + train_p4 + Iter-1 RC1..RC4 remediation backfill!
    train_p4 = load_jsonl(SPLITS_DIR / "train_p4.jsonl")
    train_all = train_p1 + p2_recs + train_p4
    seen_all = set(eval_surfaces) | {" ".join(t["surface_slp1"] for t in r["tokens"]) for r in train_all}

    # Audit & backfill remaining AMB deficits + Iter-1 remediation_backfill.json
    cube, manifest = compute_coverage_cube(train_all, quotas, amb_reg, axes)
    rem_p = ROOT / "artifacts/runs/paninigraph_70m_iter1/remediation_backfill.json"
    rem_jobs = json.loads(rem_p.read_text(encoding="utf-8")).get("jobs", []) if rem_p.exists() else []
    combined_jobs = [j for j in manifest["jobs"] if j["target_type"] == "AMBIGUITY_CODE"] + rem_jobs
    bf_recs = run_backfill_from_jobs(engine, combined_jobs, amb_by_id, valid_ambs, seen_all, rng, max_new_records=18000)
    train_all.extend(bf_recs)
    print(f"Added {len(bf_recs)} remediation backfill records -> FINAL train.jsonl = {len(train_all)}")

    # Final safety barrier against eval groups/surfaces
    train_all = [
        r for r in train_all
        if (" ".join(t["surface_slp1"] for t in r["tokens"]) not in eval_surfaces)
        and (r["meta"]["source_group_id"] not in eval_groups)
    ]
    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_all)

    # Recompute official coverage cube & check split leakage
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
        "stage": "stage5_iter2_remediation",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_total": len(train_all),
        "train_pillars": dict(pillars),
        "real_p1_added_vedic": added_ved,
        "real_p1_added_dcs": added_dcs,
        "observed_dhatus": cube["observed_dhatu_count"],
        "observed_pratipadikas": cube["observed_pratipadika_count"],
        "amb_codes_meeting_quota": f"{amb_met}/56",
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(COV_DIR / "stage5_iter2.done.json", summary)
    print("[PASS] ITER 2 DATA REMEDIATION COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
