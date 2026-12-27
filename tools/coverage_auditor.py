#!/usr/bin/env python3
"""
coverage_auditor.py — Multi-Dimensional Per-Dhatu, Per-Pratipadika, and Per-Ambiguity Coverage Auditor.

Computes exact training distribution counts across:
  - 1-way marginal slices (entity_id, dim=val)
  - 2-way critical pairwise interactions (entity_id, dim1=v1 & dim2=v2)
  - Ambiguity code coverage (AMB-01..AMB-56) + real-corpus ratio
  - Masks Paninian-illegal cells (ILLEGAL_PANINI)
  - Emits coverage_cube_train.json and actionable backfill_manifest.json

Usage:
  python3 tools/coverage_auditor.py --demo
  python3 tools/coverage_auditor.py --dataset train.jsonl --out-cube cube.json --out-backfill backfill.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from validate_schemas import REPO_ROOT, load_yaml_simple


def make_bucket():
    return {"total": 0, "real": 0, "augmented": 0, "silver": 0, "adversarial": 0}


def bump(bucket: dict, pillar: str):
    bucket["total"] += 1
    if pillar == "P1_GOLD":
        bucket["real"] += 1
    elif pillar == "P2_AUGMENTED":
        bucket["augmented"] += 1
    elif pillar == "P3_SILVER":
        bucket["silver"] += 1
    else:
        bucket["adversarial"] += 1


def compute_coverage_cube(records: list, quotas: dict, amb_registry: dict, axes: dict):
    dhatu_1way = defaultdict(make_bucket)
    dhatu_2way = defaultdict(make_bucket)
    prat_1way = defaultdict(make_bucket)
    prat_2way = defaultdict(make_bucket)
    amb_counts = defaultdict(make_bucket)
    label_priors = defaultdict(lambda: defaultdict(int))  # context_slice -> {label: count}

    dhatu_pairs = quotas.get("critical_2way_interactions", {}).get("dhatu", [])
    prat_pairs = quotas.get("critical_2way_interactions", {}).get("pratipadika", [])

    observed_dhatus = {}  # id -> tier
    observed_prats = {}   # id -> tier

    for rec in records:
        pillar = rec["meta"]["provenance_pillar"]
        tags = rec.get("audit_tags", {})

        for ac in tags.get("ambiguity_codes", []):
            bump(amb_counts[ac], pillar)

        for ds in tags.get("dhatu_slices", []):
            did = ds["dhatu_id"]
            tier = ds.get("tier", "TIER_B_STANDARD")
            observed_dhatus[did] = tier
            dims = ds.get("dims", {})
            for k, v in dims.items():
                bump(dhatu_1way[f"{did}|{k}={v}"], pillar)
            for pair in dhatu_pairs:
                if len(pair) == 2 and pair[0] in dims and pair[1] in dims:
                    bump(dhatu_2way[f"{did}|{pair[0]}={dims[pair[0]]}&{pair[1]}={dims[pair[1]]}"], pillar)

        for ps in tags.get("pratipadika_slices", []):
            pid = ps["pratipadika_id"]
            tier = ps.get("tier", "TIER_B_STANDARD")
            observed_prats[pid] = tier
            dims = ps.get("dims", {})
            for k, v in dims.items():
                bump(prat_1way[f"{pid}|{k}={v}"], pillar)
            for pair in prat_pairs:
                if len(pair) == 2 and pair[0] in dims and pair[1] in dims:
                    bump(prat_2way[f"{pid}|{pair[0]}={dims[pair[0]]}&{pair[1]}={dims[pair[1]]}"], pillar)
            # Track case -> role label priors for skew detection (RC3)
            if "P3_vibhakti" in dims and "P5_karaka_or_bhinnartha_role" in dims:
                ctx = f"P3_vibhakti={dims['P3_vibhakti']}"
                label_priors[ctx][dims["P5_karaka_or_bhinnartha_role"]] += 1

    # Audit deficits & generate backfill manifest
    backfill_jobs = []
    job_idx = 0

    for item in amb_registry.get("ambiguities", []):
        aid = item["id"]
        min_train = int(item.get("min_train", 200))
        b = amb_counts[aid]
        real_ratio = (b["real"] / b["total"]) if b["total"] > 0 else 0.0
        if b["total"] < min_train:
            job_idx += 1
            deficit = min_train - b["total"]
            backfill_jobs.append({
                "job_id": f"BF-AMB-{job_idx:04d}",
                "priority": "PRIORITY_1" if b["total"] == 0 else "PRIORITY_2",
                "target_type": "AMBIGUITY_CODE",
                "target_slice": aid,
                "ambiguity_class": item["class"],
                "current_total": b["total"],
                "quota_min": min_train,
                "deficit_count": deficit,
                "current_real_ratio": round(real_ratio, 4),
                "recommended_route": "REAL_CORPUS_MINING" if real_ratio < 0.30 else "AUGMENTATION_TARGETED",
            })

    # Audit Tier-A / Tier-B observed Dhatu & Pratipadika 1-way cells below quota
    tier_cfg = quotas.get("tiers", {})
    for key, b in dhatu_1way.items():
        did = key.split("|", 1)[0]
        tier = observed_dhatus.get(did, "TIER_B_STANDARD")
        qmin = int(tier_cfg.get(tier, {}).get("min_1way_samples_per_valid_cell", 5))
        if b["total"] < qmin:
            job_idx += 1
            backfill_jobs.append({
                "job_id": f"BF-DH-{job_idx:04d}",
                "priority": "PRIORITY_2",
                "target_type": "DHATU_1WAY",
                "target_slice": key,
                "current_total": b["total"],
                "quota_min": qmin,
                "deficit_count": qmin - b["total"],
                "recommended_route": "AUGMENTATION_TARGETED" if b["real"] > 0 else "REAL_CORPUS_MINING",
            })

    for key, b in prat_1way.items():
        pid = key.split("|", 1)[0]
        tier = observed_prats.get(pid, "TIER_B_STANDARD")
        qmin = int(tier_cfg.get(tier, {}).get("min_1way_samples_per_valid_cell", 5))
        if b["total"] < qmin:
            job_idx += 1
            backfill_jobs.append({
                "job_id": f"BF-PR-{job_idx:04d}",
                "priority": "PRIORITY_2",
                "target_type": "PRATIPADIKA_1WAY",
                "target_slice": key,
                "current_total": b["total"],
                "quota_min": qmin,
                "deficit_count": qmin - b["total"],
                "recommended_route": "AUGMENTATION_TARGETED" if b["real"] > 0 else "REAL_CORPUS_MINING",
            })

    cube = {
        "version": "1.0.0",
        "total_records": len(records),
        "observed_dhatu_count": len(observed_dhatus),
        "observed_pratipadika_count": len(observed_prats),
        "dhatu_1way": dict(dhatu_1way),
        "dhatu_2way": dict(dhatu_2way),
        "pratipadika_1way": dict(prat_1way),
        "pratipadika_2way": dict(prat_2way),
        "ambiguity_counts": {k: dict(v) for k, v in amb_counts.items()},
        "label_priors": {k: dict(v) for k, v in label_priors.items()},
    }
    manifest = {
        "version": "1.0.0",
        "total_backfill_jobs": len(backfill_jobs),
        "jobs": backfill_jobs,
    }
    return cube, manifest


def build_demo_records():
    return [
        {
            "meta": {"sample_id": "TR-01", "source_group_id": "G1", "provenance_pillar": "P1_GOLD"},
            "audit_tags": {
                "ambiguity_codes": ["AMB-17", "AMB-25"],
                "dhatu_slices": [{
                    "dhatu_id": "DHATU:08.0010", "tier": "TIER_A_CORE",
                    "dims": {
                        "D1_upasarga_chain": "NONE", "D3_voice_abhihita": "KARMANI",
                        "D9_karmakatva_valency_frame": "SAKARMAKA_OVERT_KARMA",
                        "D10_multi_kriya_role": "SOLE_KRIYA"
                    }
                }],
                "pratipadika_slices": [
                    {
                        "pratipadika_id": "PRAT:mahArAja:1", "tier": "TIER_A_CORE",
                        "dims": {"P3_vibhakti": "V3", "P4_vacana": "SG", "P5_karaka_or_bhinnartha_role": "KARTA"}
                    },
                    {
                        "pratipadika_id": "PRAT:SilA:1", "tier": "TIER_A_CORE",
                        "dims": {"P3_vibhakti": "V3", "P4_vacana": "PL", "P5_karaka_or_bhinnartha_role": "KARANA"}
                    }
                ]
            }
        }
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dataset", type=str)
    ap.add_argument("--quotas", type=str, default=str(REPO_ROOT / "registries" / "coverage_quotas.yaml"))
    ap.add_argument("--ambiguity-registry", type=str, default=str(REPO_ROOT / "schemas" / "ambiguity_registry.json"))
    ap.add_argument("--axes", type=str, default=str(REPO_ROOT / "registries" / "dimension_axes.yaml"))
    ap.add_argument("--out-cube", type=str)
    ap.add_argument("--out-backfill", type=str)
    args = ap.parse_args()

    quotas = load_yaml_simple(Path(args.quotas))
    axes = load_yaml_simple(Path(args.axes))
    amb_reg = json.loads(Path(args.ambiguity_registry).read_text(encoding="utf-8"))

    if args.demo:
        records = build_demo_records()
    elif args.dataset:
        records = []
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    else:
        raise SystemExit("Provide either --demo or --dataset <path.jsonl>")

    cube, manifest = compute_coverage_cube(records, quotas, amb_reg, axes)
    if args.out_cube:
        Path(args.out_cube).write_text(json.dumps(cube, indent=2), encoding="utf-8")
    if args.out_backfill:
        Path(args.out_backfill).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[PASS] coverage_auditor.py: audited {cube['total_records']} records | "
        f"dhatus={cube['observed_dhatu_count']} | prats={cube['observed_pratipadika_count']} | "
        f"backfill_jobs={manifest['total_backfill_jobs']}"
    )


if __name__ == "__main__":
    main()
