#!/usr/bin/env python3
"""
Stage 5: Final Split Assembly, Dimensional Coverage Audit (coverage_auditor.py),
Prioritized Backfill Loop, and Anti-Leakage Verification (Gate 5).

Also supports --remediation-manifest <path> for Stage 7 closed-loop RC1..RC4 remediation!
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"
COV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, load_yaml_simple, validate_record_invariants
from coverage_auditor import compute_coverage_cube
from panini_engine import PaniniEngine
from stage4_build_p4 import (
    AGENTS_M,
    PLACES_M,
    PLACES_N,
    SUBSTANCES_N,
    TOOLS_M,
    build_p4_record,
    generate_amb_samples,
    make_subanta_tok,
    make_tinanta_tok,
    split_pool,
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


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def synthesize_ontology_dhatu_sample(
    engine: PaniniEngine,
    dhatu_id: str,
    dim_key: str,
    dim_val: str,
    seq_id: int,
    rng: random.Random,
    seen_surfaces: Set[str],
) -> dict:
    """Ontology-constrained backfill for a rare/starved Dhatu cell (strictly obeying Amarakosha frames & INV-01..24)."""
    dmeta = engine.dhatu_meta.get(dhatu_id)
    if not dmeta:
        return None
    agents = split_pool(AGENTS_M, "train")
    subs = split_pool(SUBSTANCES_N, "train")
    places = split_pool(PLACES_M, "train")
    tools = split_pool(TOOLS_M, "train")

    karm = dmeta["base_karmakatva"]
    abh = "KARTA"
    lak = "LAT"
    pur, vac = 1, 1
    upas = []
    sans = []

    if dim_key == "D3_voice_abhihita":
        if dim_val == "KARMANI" and karm != "AKARMAKA":
            abh = "KARMA"
        elif dim_val == "BHAVE":
            abh = "BHAVA"
    elif dim_key == "D4_lakara_tense_mood" and dim_val in ("LAT", "LAN", "LRT", "LOT", "VIDHILIN", "LIT", "LUN", "LUT", "ASHIRLIN", "LRN"):
        lak = dim_val
    elif dim_key == "D6_purusha_vacana" and "_" in dim_val and dim_val[0].isdigit():
        p_s, v_s = dim_val.split("_", 1)
        pur = int(p_s)
        vac = {"SG": 1, "DU": 2, "PL": 3}.get(v_s, 1)
    elif dim_key == "D1_upasarga_chain" and dim_val == "SINGLE_UPASARGA":
        upas = [rng.choice(["pra", "A", "sam", "vi", "upa", "aDi"])]
    elif dim_key == "D2_sanadi_atidesha" and dim_val in ("NIC", "SAN"):
        sans = [dim_val.lower()]

    if abh == "BHAVA":
        pur, vac = 1, 1

    ag = rng.choice(agents)
    obj = rng.choice(subs if karm != "AKARMAKA" else places)

    p_verb = make_tinanta_tok(engine, 2 if karm != "AKARMAKA" else 1, dhatu_id, abh, lak, pur, vac, upasargas=upas, sanadi=sans)
    if not p_verb:
        # Fallback to LAT 1.1 Kartari
        p_verb = make_tinanta_tok(engine, 2 if karm != "AKARMAKA" else 1, dhatu_id, "KARTA", "LAT", 1, 1)
        if not p_verb:
            return None
        abh = "KARTA"

    karta_vib = 3 if abh in ("KARMA", "BHAVA") else 1
    karta_vac = vac if abh == "KARTA" else 1
    if pur == 3:
        ag = "asmad"
    elif pur == 2:
        ag = "yuzmad"
    p_karta = make_subanta_tok(engine, 0, ag, "M", karta_vib, karta_vac)
    if not p_karta:
        return None

    toks = [p_karta[0]]
    nds = [p_karta[1]]
    kar = [{
        "karaka_vidha": "KARTA",
        "abhihita_status": "ABHIHITA_BY_TIN" if abh == "KARTA" else "ANABHIHITA",
        "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46" if abh == "KARTA" else "SUTRA:2.3.18", "rule_summary": "Karta"},
        "target_node_id": "n0",
    }]
    k_idx = 1
    eds = []
    if karm != "AKARMAKA":
        karma_vib = 1 if abh == "KARMA" else 2
        karma_vac = vac if abh == "KARMA" else 1
        p_obj = make_subanta_tok(engine, 1, obj, "N", karma_vib, karma_vac)
        if p_obj:
            toks.append(p_obj[0])
            nds.append(p_obj[1])
            kar.append({
                "karaka_vidha": "KARMA",
                "abhihita_status": "ABHIHITA_BY_TIN" if abh == "KARMA" else "ANABHIHITA",
                "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.46" if abh == "KARMA" else "SUTRA:2.3.2", "rule_summary": "Karma"},
                "target_node_id": "n1",
            })
            k_idx = 2

    p_verb[0]["index"] = k_idx
    p_verb[0]["token_id"] = f"t{k_idx}"
    p_verb[1]["node_id"] = f"n{k_idx}"
    p_verb[1]["token_id"] = f"t{k_idx}"
    toks.append(p_verb[0])
    nds.append(p_verb[1])

    for ka in kar:
        eds.append({
            "edge_id": f"e{len(eds)}",
            "src_node_id": f"n{k_idx}",
            "dst_node_id": ka["target_node_id"],
            "bucket": "KARAKARTHA",
            "label": ka["karaka_vidha"],
            "sutra_id": ka["karakatva_nirnaya_hetu"]["sutra_id"],
        })

    sid = f"BF-DH-{seq_id:06d}"
    gid = f"BF_DH_{dhatu_id.replace(':', '_')}"
    rec = build_p4_record(engine, sid, gid, "P2_AUGMENTED", "AMB-13", toks, nds, k_idx, kar, [], [], eds, [])
    surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
    if surf in seen_surfaces:
        return None
    seen_surfaces.add(surf)
    return rec


def run_backfill_from_jobs(
    engine: PaniniEngine,
    jobs: List[dict],
    amb_by_id: Dict[str, dict],
    valid_ambs: Set[str],
    seen_surfaces: Set[str],
    rng: random.Random,
    max_new_records: int = 25000,
) -> List[dict]:
    added = []
    seq = 0
    # 1. Ambiguity code deficits first
    amb_jobs = [j for j in jobs if j.get("target_type") == "AMBIGUITY_CODE" or j.get("ambiguity_code")]
    for j in amb_jobs:
        if len(added) >= max_new_records:
            break
        aid = j.get("target_slice") if j.get("target_type") == "AMBIGUITY_CODE" else j.get("ambiguity_code")
        if aid not in amb_by_id:
            continue
        deficit = min(int(j.get("deficit_count", 50)), 400)
        if deficit <= 0:
            continue
        gen = generate_amb_samples(engine, aid, amb_by_id[aid]["class"], "train", deficit, rng, seen_surfaces)
        for r in gen:
            if not validate_record_invariants(r, valid_ambs):
                added.append(r)

    # 2. Dhatu 1-way / remediation deficits
    dh_jobs = [j for j in jobs if j.get("target_type") == "DHATU_1WAY" or str(j.get("target_slice", "")).startswith("DHATU:")]
    for j in dh_jobs[:1500]:
        if len(added) >= max_new_records:
            break
        ts = j.get("target_slice", "")
        if "|" not in ts or "=" not in ts:
            continue
        did, kv = ts.split("|", 1)
        dk, dv = kv.split("=", 1)
        need = min(int(j.get("deficit_count", 3)), 6)
        for _ in range(need):
            seq += 1
            r = synthesize_ontology_dhatu_sample(engine, did, dk, dv, seq, rng, seen_surfaces)
            if r and not validate_record_invariants(r, valid_ambs):
                added.append(r)

    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remediation-manifest", type=str, default=None, help="Optional Stage 7 remediation_backfill.json")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(108)
    engine = PaniniEngine(load_kosha=True)
    quotas = load_yaml_simple(SPEC_ROOT / "registries/coverage_quotas.yaml")
    axes = load_yaml_simple(SPEC_ROOT / "registries/dimension_axes.yaml")
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    amb_by_id = {a["id"]: a for a in amb_reg["ambiguities"]}
    valid_ambs = set(amb_by_id.keys())

    if args.remediation_manifest:
        # Stage 7 closed-loop remediation mode: append to existing train.jsonl!
        train_recs = load_jsonl(SPLITS_DIR / "train.jsonl")
        val_recs = load_jsonl(SPLITS_DIR / "val.jsonl")
        test_recs = load_jsonl(SPLITS_DIR / "test.jsonl")
        ood_shloka = load_jsonl(SPLITS_DIR / "ood_shloka.jsonl")
        ood_shastra = load_jsonl(SPLITS_DIR / "ood_shastra.jsonl")
        seen_surfaces = {
            " ".join(t["surface_slp1"] for t in r["tokens"])
            for lst in (train_recs, val_recs, test_recs, ood_shloka, ood_shastra)
            for r in lst
        }
        rem = json.loads(Path(args.remediation_manifest).read_text(encoding="utf-8"))
        jobs = rem.get("jobs", [])
        print(f"Stage 5 (Remediation Mode): Processing {len(jobs)} RC1-RC4 remediation jobs...")
        new_recs = run_backfill_from_jobs(engine, jobs, amb_by_id, valid_ambs, seen_surfaces, rng, max_new_records=12000)
        train_recs.extend(new_recs)
        atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_recs)
        print(f"  Added {len(new_recs)} remediation records -> train.jsonl now {len(train_recs)} records.")
    else:
        # Initial Stage 5 assembly from Stage 2 + Stage 3 + Stage 4
        print("Stage 5: Assembling canonical splits (train, val, test, ood_shloka, ood_shastra)...")
        val_recs = load_jsonl(SPLITS_DIR / "val_p1.jsonl") + load_jsonl(SPLITS_DIR / "val_p4.jsonl")
        test_recs = load_jsonl(SPLITS_DIR / "test_p1.jsonl") + load_jsonl(SPLITS_DIR / "test_p4.jsonl")
        ood_shloka = load_jsonl(SPLITS_DIR / "ood_shloka_p1.jsonl")
        ood_shastra = load_jsonl(SPLITS_DIR / "ood_shastra_p1.jsonl")
        train_recs = (
            load_jsonl(SPLITS_DIR / "train_p1.jsonl")
            + load_jsonl(DS_DIR / "pillar2_augmented.jsonl")
            + load_jsonl(SPLITS_DIR / "train_p4.jsonl")
        )

        # Guarantee zero surface collision across all 5 final splits
        eval_surfaces = set()
        eval_groups = set()
        for lst in (val_recs, test_recs, ood_shloka, ood_shastra):
            for r in lst:
                eval_surfaces.add(" ".join(t["surface_slp1"] for t in r["tokens"]))
                eval_groups.add(r["meta"]["source_group_id"])
        train_recs = [
            r for r in train_recs
            if (" ".join(t["surface_slp1"] for t in r["tokens"]) not in eval_surfaces)
            and (r["meta"]["source_group_id"] not in eval_groups)
        ]

        # Run Audit Pass 1
        cube, manifest = compute_coverage_cube(train_recs, quotas, amb_reg, axes)
        amb_deficits = [j for j in manifest["jobs"] if j["target_type"] == "AMBIGUITY_CODE"]
        print(f"  Audit Pass 1: train={len(train_recs)} | amb_deficits={len(amb_deficits)} | total_jobs={manifest['total_backfill_jobs']}")

        if amb_deficits or manifest["total_backfill_jobs"] > 0:
            seen_surfaces = set(eval_surfaces) | {" ".join(t["surface_slp1"] for t in r["tokens"]) for r in train_recs}
            bf_recs = run_backfill_from_jobs(engine, manifest["jobs"], amb_by_id, valid_ambs, seen_surfaces, rng, max_new_records=22000)
            train_recs.extend(bf_recs)
            print(f"  Backfill added {len(bf_recs)} records -> train now {len(train_recs)}")

        atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_recs)
        atomic_write_jsonl(SPLITS_DIR / "val.jsonl", val_recs)
        atomic_write_jsonl(SPLITS_DIR / "test.jsonl", test_recs)
        atomic_write_jsonl(SPLITS_DIR / "ood_shloka.jsonl", ood_shloka)
        atomic_write_jsonl(SPLITS_DIR / "ood_shastra.jsonl", ood_shastra)

    # Final official coverage_auditor.py pass + zero-leakage check!
    cube, manifest = compute_coverage_cube(train_recs, quotas, amb_reg, axes)
    atomic_write_json(COV_DIR / "coverage_cube_train.json", cube)
    atomic_write_json(COV_DIR / "backfill_manifest.json", manifest)

    split_files = [
        str(SPLITS_DIR / "train.jsonl"),
        str(SPLITS_DIR / "val.jsonl"),
        str(SPLITS_DIR / "test.jsonl"),
        str(SPLITS_DIR / "ood_shloka.jsonl"),
        str(SPLITS_DIR / "ood_shastra.jsonl"),
    ]
    leak_errs = check_split_leakage(split_files)
    assert not leak_errs, f"GATE 5 FAILED: split leakage: {leak_errs[:10]}"

    # Compute summary coverage statistics
    pillar_counts = Counter(r["meta"]["provenance_pillar"] for r in train_recs)
    amb_covered = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) > 0)
    amb_met_quota = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) >= int(a["min_train"]))

    summary = {
        "stage": "stage5",
        "gate5_status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
            "ood_shloka": len(ood_shloka),
            "ood_shastra": len(ood_shastra),
        },
        "train_pillar_counts": dict(pillar_counts),
        "observed_dhatus": cube["observed_dhatu_count"],
        "observed_pratipadikas": cube["observed_pratipadika_count"],
        "dhatu_1way_cells": len(cube["dhatu_1way"]),
        "dhatu_2way_cells": len(cube["dhatu_2way"]),
        "prat_1way_cells": len(cube["pratipadika_1way"]),
        "prat_2way_cells": len(cube["pratipadika_2way"]),
        "amb_codes_nonzero": f"{amb_covered}/56",
        "amb_codes_meeting_quota": f"{amb_met_quota}/56",
        "remaining_backfill_jobs": manifest["total_backfill_jobs"],
        "leakage_violations": len(leak_errs),
    }
    atomic_write_json(COV_DIR / "stage5.done.json", summary)
    print("[PASS] GATE 5 COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
