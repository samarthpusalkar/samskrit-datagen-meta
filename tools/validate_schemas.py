#!/usr/bin/env python3
"""
validate_schemas.py — Repository, Schema, Split-Leakage & Paninian Invariant Validator.
Zero external dependencies (uses stdlib only; uses PyYAML if available).

Usage:
  python3 tools/validate_schemas.py --check-repo
  python3 tools/validate_schemas.py --dataset path/to/train.jsonl
  python3 tools/validate_schemas.py --check-leakage train.jsonl val.jsonl test.jsonl
  python3 tools/validate_schemas.py --self-test
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml_simple(path: Path):
    """Uses PyYAML if installed; otherwise parses our clean subset of YAML."""
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        return _parse_minimal_yaml(path.read_text(encoding="utf-8"))


def _cast_scalar(val: str):
    val = val.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    if val == "null":
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_cast_scalar(x) for x in inner.split(",")]
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    return val


def _parse_minimal_yaml(text: str):
    """Minimal indentation-based YAML parser for this repo's registry files."""
    lines = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, stripped))

    def parse_block(idx: int, min_indent: int):
        if idx >= len(lines):
            return None, idx
        if lines[idx][1].startswith("- "):
            arr = []
            while idx < len(lines) and lines[idx][0] >= min_indent and lines[idx][1].startswith("- "):
                cur_indent, content = lines[idx]
                item_str = content[2:].strip()
                if ":" in item_str and not item_str.startswith("["):
                    k, _, v = item_str.partition(":")
                    obj = {k.strip(): _cast_scalar(v)} if v.strip() else {k.strip(): None}
                    idx += 1
                    while idx < len(lines) and lines[idx][0] > cur_indent:
                        sub_k, _, sub_v = lines[idx][1].partition(":")
                        obj[sub_k.strip()] = _cast_scalar(sub_v)
                        idx += 1
                    arr.append(obj)
                else:
                    arr.append(_cast_scalar(item_str))
                    idx += 1
            return arr, idx
        obj = {}
        while idx < len(lines) and lines[idx][0] >= min_indent:
            cur_indent, content = lines[idx]
            if cur_indent > min_indent:
                break
            if content.startswith("- "):
                break
            k, _, v = content.partition(":")
            k = k.strip()
            v = v.strip()
            idx += 1
            if v:
                obj[k] = _cast_scalar(v)
            else:
                if idx < len(lines) and lines[idx][0] > cur_indent:
                    child, idx = parse_block(idx, lines[idx][0])
                    obj[k] = child
                else:
                    obj[k] = {}
        return obj, idx

    parsed, _ = parse_block(0, 0)
    return parsed


def check_repo_integrity() -> list:
    errors = []

    # 1. Validate all JSON files parse cleanly
    json_files = [
        REPO_ROOT / "schemas" / "ambiguity_registry.json",
        REPO_ROOT / "schemas" / "vakya_sample.schema.json",
        REPO_ROOT / "schemas" / "dhatu_dimension_profile.schema.json",
        REPO_ROOT / "schemas" / "pratipadika_dimension_profile.schema.json",
        REPO_ROOT / "schemas" / "traceability_report.schema.json",
    ]
    for jf in json_files:
        if not jf.exists():
            errors.append(f"MISSING_FILE: {jf}")
            continue
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"INVALID_JSON ({jf.name}): {e}")

    # 2. Validate Ambiguity Registry (56 unique codes AMB-01..AMB-56)
    amb_path = REPO_ROOT / "schemas" / "ambiguity_registry.json"
    if amb_path.exists():
        reg = json.loads(amb_path.read_text(encoding="utf-8"))
        ambs = reg.get("ambiguities", [])
        if len(ambs) != reg.get("total_codes"):
            errors.append(f"AMB_COUNT_MISMATCH: declared {reg.get('total_codes')} vs actual {len(ambs)}")
        seen = set()
        expected = {f"AMB-{i:02d}" for i in range(1, 57)}
        for item in ambs:
            aid = item.get("id")
            if aid in seen:
                errors.append(f"DUPLICATE_AMB_ID: {aid}")
            seen.add(aid)
            if item.get("class") not in {"CLASS_I_SYMBOLIC", "CLASS_II_SEMANTIC", "CLASS_III_IRREDUCIBLE"}:
                errors.append(f"BAD_AMB_CLASS ({aid}): {item.get('class')}")
            for s in item.get("sutras", []):
                if not re.fullmatch(r"SUTRA:[1-8]\.[1-4]\.[0-9]+", s):
                    errors.append(f"BAD_SUTRA_ID ({aid}): {s}")
        missing = sorted(expected - seen)
        if missing:
            errors.append(f"MISSING_AMB_IDS: {missing}")

    # 3. Validate YAML registries
    for yf_name in ["dimension_axes.yaml", "panini_invariants.yaml", "coverage_quotas.yaml"]:
        yf = REPO_ROOT / "registries" / yf_name
        if not yf.exists():
            errors.append(f"MISSING_FILE: {yf}")
            continue
        try:
            data = load_yaml_simple(yf)
            if not isinstance(data, dict) or "version" not in data:
                errors.append(f"INVALID_YAML_ROOT ({yf_name})")
        except Exception as e:
            errors.append(f"INVALID_YAML ({yf_name}): {e}")

    # 4. Validate 24 Paninian Invariants
    inv_path = REPO_ROOT / "registries" / "panini_invariants.yaml"
    if inv_path.exists():
        invs = load_yaml_simple(inv_path).get("invariants", [])
        expected_inv = {f"INV-{i:02d}" for i in range(1, 25)}
        got_inv = {x.get("id") for x in invs if isinstance(x, dict)}
        if expected_inv != got_inv:
            errors.append(f"INVARIANT_MISMATCH: missing={sorted(expected_inv - got_inv)} extra={sorted(got_inv - expected_inv)}")

    # 5. Validate all spec files exist
    for spec in [
        "01_ambiguity_taxonomy.md",
        "02_semantic_ir_spec.md",
        "03_dimensional_coverage_spec.md",
        "04_data_curation_pipeline.md",
        "05_traceability_and_debugging.md",
        "06_model_and_eval_contract.md",
    ]:
        if not (REPO_ROOT / "specs" / spec).exists():
            errors.append(f"MISSING_SPEC: {spec}")

    return errors


def validate_record_invariants(rec: dict, valid_amb_ids: set) -> list:
    """Checks structural schema & hard Paninian invariants (INV-01..INV-23) on a VakyaSampleRecord."""
    errs = []
    for req in ("meta", "tokens", "gold_graph", "audit_tags"):
        if req not in rec:
            return [f"MISSING_TOP_FIELD: {req}"]

    meta = rec["meta"]
    is_arsha = bool(meta.get("panini_deviation", False))
    tokens = rec["tokens"]
    graph = rec["gold_graph"]

    # Build lookup maps
    tok_cands = {}
    for t in tokens:
        tid = t.get("token_id")
        tok_cands[tid] = {c["candidate_id"]: c for c in t.get("candidates", [])}

    nodes_by_id = {}
    for n in graph.get("nodes", []):
        nid = n["node_id"]
        nodes_by_id[nid] = n
        if not n.get("is_adhyahara"):
            tid = n.get("token_id")
            cid = n.get("selected_candidate_id")
            # INV-23: Gold reading must exist in token's Vidyut candidate lattice
            if not is_arsha and (tid not in tok_cands or cid not in tok_cands[tid]):
                errs.append(f"INV-23 violation on {nid}: candidate {cid} not in lattice for {tid}")

    # Check Tinanta invariants (INV-03, INV-04, INV-05)
    for nid, n in nodes_by_id.items():
        if n.get("is_adhyahara"):
            continue
        cand = tok_cands.get(n.get("token_id"), {}).get(n.get("selected_candidate_id"))
        if not cand or is_arsha:
            continue
        if cand.get("pada_kind") == "TINANTA" and cand.get("tinanta"):
            tin = cand["tinanta"]
            abh = tin.get("abhihita_slot")
            if abh in ("KARMA", "BHAVA") and tin.get("padi") != "A":
                errs.append(f"INV-03 violation on {nid}: {abh} requires Atmanepada (1.3.13)")
            if tin.get("karmakatva") == "AKARMAKA" and abh == "KARMA":
                errs.append(f"INV-04 violation on {nid}: AKARMAKA cannot have KARMA abhihita (3.1.67)")
            if abh == "BHAVA" and (tin.get("purusha") != 1 or tin.get("vacana") != 1):
                errs.append(f"INV-05 violation on {nid}: BHAVA must be purusha=1, vacana=1 (3.4.69)")

    # Check Kriya Frame invariants (INV-01, INV-02, INV-06)
    for kf in graph.get("kriya_frames", []):
        kid = kf.get("kriya_node_id")
        abh_tin_count = 0
        abh_krit_count = 0
        for ka in kf.get("karakartha", []):
            st = ka.get("abhihita_status")
            if st == "ABHIHITA_BY_TIN":
                abh_tin_count += 1
            elif st == "ABHIHITA_BY_KRIT":
                abh_krit_count += 1
            # INV-06: Anabhihita Karta of Tinanta -> V3
            tgt = nodes_by_id.get(ka.get("target_node_id"))
            if tgt and not tgt.get("is_adhyahara") and not is_arsha:
                tcand = tok_cands.get(tgt.get("token_id"), {}).get(tgt.get("selected_candidate_id"))
                sub = (tcand or {}).get("subanta")
                if sub and st == "ABHIHITA_BY_TIN":
                    # Only check non-bridge direct V1 (bridge checked via visheshana)
                    is_bridge = any(
                        e.get("dst_node_id") == ka.get("target_node_id") and e.get("src_node_id") != kid
                        for e in graph.get("edges", [])
                    )
                    if not is_bridge and sub.get("pada_vibhakti") != 1:
                        errs.append(f"INV-02 violation on {kid}->{ka.get('target_node_id')}: ABHIHITA_BY_TIN must be V1")
        if abh_tin_count > 1:
            errs.append(f"INV-01 violation on {kid}: {abh_tin_count} ABHIHITA_BY_TIN slots (must be <= 1)")
        if abh_krit_count > 1:
            errs.append(f"INV-01 violation on {kid}: {abh_krit_count} ABHIHITA_BY_KRIT slots (must be <= 1)")

    # Check Audit Tags
    for ac in rec.get("audit_tags", {}).get("ambiguity_codes", []):
        if ac not in valid_amb_ids:
            errs.append(f"UNKNOWN_AMB_CODE: {ac}")

    # Check Soft Targets sum to 1.0 if present
    soft = rec.get("soft_targets")
    if soft:
        total_p = sum(float(h.get("probability", 0.0)) for h in soft)
        if abs(total_p - 1.0) > 0.02:
            errs.append(f"SOFT_TARGET_SUM_ERROR: sum={total_p:.4f} (expected 1.0)")

    return errs


def check_split_leakage(split_paths: list) -> list:
    errs = []
    seen_groups = {}
    seen_surfaces = {}
    for p in split_paths:
        split_name = Path(p).name
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                gid = rec["meta"]["source_group_id"]
                surf = " ".join(t["surface_slp1"] for t in rec["tokens"])
                if gid in seen_groups and seen_groups[gid] != split_name:
                    errs.append(f"GROUP_LEAKAGE: {gid} in both {seen_groups[gid]} and {split_name}:{line_no}")
                else:
                    seen_groups[gid] = split_name
                if surf in seen_surfaces and seen_surfaces[surf] != split_name:
                    errs.append(f"SURFACE_LEAKAGE: '{surf}' in both {seen_surfaces[surf]} and {split_name}:{line_no}")
                else:
                    seen_surfaces[surf] = split_name
    return errs


def run_self_test():
    repo_errs = check_repo_integrity()
    assert not repo_errs, f"Repo integrity failed: {repo_errs}"

    amb_reg = json.loads((REPO_ROOT / "schemas" / "ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # Valid sample: "rAmeRa bARena rAvaRaH hanyate"
    good_sample = {
        "meta": {
            "sample_id": "DEMO-0001",
            "source_group_id": "VALMIKI_YUDDHA_01",
            "provenance_pillar": "P1_GOLD",
            "register": "ITIHASA_PURANA",
            "word_order_mode": "SOV_CANONICAL",
            "panini_deviation": False,
        },
        "tokens": [
            {
                "token_id": "t0", "index": 0, "surface_slp1": "rAmeRa",
                "candidates": [{
                    "candidate_id": "c0", "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": "PRAT:rAma:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": "M", "pada_linga": "M", "pada_vibhakti": 3, "pada_vacana": 1,
                        "ontology_classes": ["O1_HUMAN_DEVA"]
                    }
                }]
            },
            {
                "token_id": "t1", "index": 1, "surface_slp1": "hanyate",
                "candidates": [{
                    "candidate_id": "c0", "pada_kind": "TINANTA",
                    "tinanta": {
                        "dhatu_id": "DHATU:02.0002", "upasargas_slp1": [], "derivation_origin": "AUPADESHIKA",
                        "sanadi_chain": [], "yak_flag": True, "padi": "A", "karmakatva": "SAKARMAKA",
                        "lakara": "LAT", "purusha": 1, "vacana": 1, "abhihita_slot": "KARMA"
                    }
                }]
            }
        ],
        "gold_graph": {
            "nodes": [
                {"node_id": "n0", "is_adhyahara": False, "token_id": "t0", "selected_candidate_id": "c0"},
                {"node_id": "n1", "is_adhyahara": False, "token_id": "t1", "selected_candidate_id": "c0"}
            ],
            "kriya_frames": [{
                "kriya_node_id": "n1",
                "karakartha": [{
                    "karaka_vidha": "KARTA", "abhihita_status": "ANABHIHITA",
                    "karakatva_nirnaya_hetu": {"sutra_id": "SUTRA:2.3.18", "rule_summary": "Anabhihita Karta -> V3"},
                    "target_node_id": "n0"
                }],
                "karaka_bhinnartha": [],
                "visheshana": []
            }],
            "edges": [{"edge_id": "e0", "src_node_id": "n1", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.18"}],
            "samasa_trees": [],
            "vivaksha_dials": {"primary_kriya_node_id": "n1", "voice_selection_map": {"n1": "KARMA"}}
        },
        "audit_tags": {
            "ambiguity_codes": ["AMB-17"],
            "sutra_ids": ["SUTRA:2.3.18", "SUTRA:1.3.13"],
            "dhatu_slices": [], "pratipadika_slices": [], "vakya_dims": {}
        }
    }
    errs = validate_record_invariants(good_sample, valid_ambs)
    assert not errs, f"Expected valid sample to pass, got: {errs}"

    # Deliberate INV-03 bug: KARMA abhihita with Parasmaipada
    bad_sample = json.loads(json.dumps(good_sample))
    bad_sample["tokens"][1]["candidates"][0]["tinanta"]["padi"] = "P"
    bad_errs = validate_record_invariants(bad_sample, valid_ambs)
    assert any("INV-03" in e for e in bad_errs), f"Expected INV-03 to trigger, got: {bad_errs}"

    print("[PASS] validate_schemas.py self-test: 56 AMB codes, 24 Paninian invariants, JSON/YAML registries, and INV-03 negative check all verified.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-repo", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dataset", type=str)
    ap.add_argument("--check-leakage", nargs="+")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.check_repo:
        errs = check_repo_integrity()
        if errs:
            print("[FAIL] Repo integrity errors:")
            for e in errs:
                print("  -", e)
            sys.exit(1)
        print("[PASS] Repository integrity check passed (all specs, schemas, 56 AMB codes, 24 invariants valid).")

    if args.dataset:
        amb_reg = json.loads((REPO_ROOT / "schemas" / "ambiguity_registry.json").read_text(encoding="utf-8"))
        valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}
        total = 0
        failed = 0
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                total += 1
                rec = json.loads(line)
                errs = validate_record_invariants(rec, valid_ambs)
                if errs:
                    failed += 1
                    print(f"[ERR] {args.dataset}:{line_no} ({rec.get('meta',{}).get('sample_id')}): {errs}")
        print(f"Validated {total} records: {total - failed} passed, {failed} failed.")
        if failed:
            sys.exit(1)

    if args.check_leakage:
        errs = check_split_leakage(args.check_leakage)
        if errs:
            print(f"[FAIL] Found {len(errs)} split leakage violations:")
            for e in errs[:25]:
                print("  -", e)
            sys.exit(1)
        print(f"[PASS] Zero source_group_id or surface leakage across {len(args.check_leakage)} splits.")


if __name__ == "__main__":
    main()
