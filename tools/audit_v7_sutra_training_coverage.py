#!/usr/bin/env python3
"""
tools/audit_v7_sutra_training_coverage.py — Mandatory Pre-Training Ashtadhyayi Sutra & Role Coverage Gate
=========================================================================================================
AST + Registry auditor for `pipeline/stage5_build_v7_tuples.py` against
`registries/ashtadhyayi_sutra_coverage.yaml`.

Enforces four mathematical pre-training invariants before `PaniniGraph v7.6+` training:
  1. ZERO `H1_VALID_ROLES` or `MOD_REL_LABELS` classes starved (`0` positive contrastive banks).
  2. ZERO canonical Ashtadhyayi Karaka / Vibhakti / Upasarga / Kridanta / Samasa / Enclitic sutra blocks
     omitted from `stage5_build_v7_tuples.py`.
  3. ZERO low-entropy micro-list memorization loops (`loop_iters / cartesian_unique_tuples > max_amp_ratio`,
     e.g., `4` coupled tuples in `V75_LYUT_2_3_66` repeated `1,800x` = `450x` duplicate amplification, or
     `1` literal tuple like `AtmanA+AtmAnam` or `aDikAraH+te` repeated `1,200-1,800x` identically).
  4. ZERO contradictory symmetric exclusive-modifier supervision (teaching both `(pronoun_karma, ekam)=1.0`
     and `(vidheya_karma, ekam)=1.0` simultaneously without exclusivity contrast).

Usage:
  python3 tools/audit_v7_sutra_training_coverage.py
  python3 tools/audit_v7_sutra_training_coverage.py --strict   # Exits 1 if any deficit exists (CI / Stage-6 gate)
"""
from __future__ import annotations

import argparse
import ast
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE5_PATH = REPO_ROOT / "pipeline" / "stage5_build_v7_tuples.py"
REGISTRY_PATH = REPO_ROOT / "registries" / "ashtadhyayi_sutra_coverage.yaml"

H1_VALID_ROLES = [
    "KARTA", "PRAYOJAKA_KARTA", "PRAYOJYA_KARTA", "KARMA", "PRADHANA_KARMA", "GAUNA_KARMA",
    "KARANA", "SAMPRADANA", "APADANA",
    "ADHIKARANA_AUPASHLESHIKA", "ADHIKARANA_VAISHAYIKA", "ADHIKARANA_ABHIVYAPAKA",
    "HETU", "TADARTHYA_PRAYOJANA", "KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA",
    "APAVARGA", "SAHAYUKTA", "ANGAVIKARA", "ITTHAMBHUTA_LAKSHANA", "NIRDHARANA",
    "ANADARA", "SATI_SAPTAMI_FRAME", "NIMITTA",
    "KRIYA_SUBORDINATION_PURVAKALA", "KRIYA_SUBORDINATION_HETU_TUMUN",
    "KRIYA_SUBORDINATION_SAMAKALA", "NEGATION_PRASAJYA", "PARTICLE_FOCUS",
    "VIDHEYA_VISHESHANA", "VIDHEYA_KARMA", "UPAPADA_VIBHAKTI", "QUOTATION_ITI",
]

MOD_REL_LABELS = [
    "VISHESHANA_ATTRIBUTIVE",
    "VIDHEYA_VISHESHANA",
    "APPOSITION",
    "SAMANADHIKARANA_SHARED_ENTITY",
    "SHESHA_SHASHTHI_SVASVAMI",
    "SHESHA_SHASHTHI_AVAYAVA",
    "SHESHA_SHASHTHI_JANYAJANAKA",
    "SHESHA_SHASHTHI_VIKARA",
    "SHESHA_SHASHTHI_OTHER",
    "KARMA_2_3_65",
    "KARTA_2_3_65",
]


def _extract_string_constants(node: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.add(sub.value)
    return out


def analyze_stage5_ast(src: str, max_amp_ratio: float) -> Tuple[Counter, Counter, List[dict], List[dict]]:
    """
    AST-accurate extraction of:
      - Positive `_add_h1(..., role, 1.0)` roles (including variable/tuple-unpacked role bindings)
      - Positive `_add_h2(..., 1.0, rel)` relations (including variable/tuple-unpacked rel bindings)
      - True Cartesian-product duplicate amplification ratios on every `for _ in range(N)` loop
      - Contradictory symmetric exclusive-modifier H2 supervision blocks
    """
    tree = ast.parse(src)

    # Collect all static list/tuple assignment sizes and any valid role/rel string literals inside them
    table_sizes: Dict[str, Tuple[int, int]] = {}
    var_role_bindings: Dict[str, Set[str]] = {}
    all_valid_labels = set(H1_VALID_ROLES) | set(MOD_REL_LABELS)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                name = tgt.id
                if isinstance(node.value, (ast.List, ast.Tuple)):
                    table_sizes[name] = (max(1, len(node.value.elts)), node.lineno)
                strs = _extract_string_constants(node.value) & all_valid_labels
                if strs:
                    var_role_bindings.setdefault(name, set()).update(strs)

    # Propagate tuple-unpacked `a, b, rel = rng.choice(TABLE)` role bindings
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                if node.value.func.attr == "choice" and node.value.args and isinstance(node.value.args[0], ast.Name):
                    tbl = node.value.args[0].id
                    if tbl in var_role_bindings:
                        for elt in node.targets[0].elts:
                            if isinstance(elt, ast.Name):
                                var_role_bindings.setdefault(elt.id, set()).update(var_role_bindings[tbl])

    h1_pos: Counter = Counter()
    h2_pos: Counter = Counter()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_add_h1" and len(node.args) >= 4:
                r_arg, y_arg = node.args[2], node.args[3]
                if isinstance(y_arg, ast.Constant) and isinstance(y_arg.value, (int, float)) and float(y_arg.value) > 0.5:
                    if isinstance(r_arg, ast.Constant) and isinstance(r_arg.value, str):
                        h1_pos[r_arg.value] += 1
                    elif isinstance(r_arg, ast.Name):
                        for r in var_role_bindings.get(r_arg.id, set()):
                            if r in H1_VALID_ROLES:
                                h1_pos[r] += 1
            elif node.func.id == "_add_h2" and len(node.args) >= 5:
                y_arg, r_arg = node.args[3], node.args[4]
                if isinstance(y_arg, ast.Constant) and isinstance(y_arg.value, (int, float)) and float(y_arg.value) > 0.5:
                    if isinstance(r_arg, ast.Constant) and isinstance(r_arg.value, str):
                        h2_pos[r_arg.value] += 1
                    elif isinstance(r_arg, ast.Name):
                        for r in var_role_bindings.get(r_arg.id, set()):
                            if r in MOD_REL_LABELS:
                                h2_pos[r] += 1

    # Analyze every `for _ in range(N)` loop in `build_paninian_contrastive_banks`
    micro_violations: List[dict] = []
    contradiction_violations: List[dict] = []

    for fn_node in ast.walk(tree):
        if not (isinstance(fn_node, ast.FunctionDef) and fn_node.name == "build_paninian_contrastive_banks"):
            continue
        for stmt in fn_node.body:
            if not (isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call)):
                continue
            fn = stmt.iter.func
            if not (isinstance(fn, ast.Name) and fn.id == "range" and stmt.iter.args):
                continue
            last_arg = stmt.iter.args[-1]
            if not (isinstance(last_arg, ast.Constant) and isinstance(last_arg.value, int) and last_arg.value >= 200):
                continue
            iters = last_arg.value

            # 1. Check top-level / sub-block Cartesian product of `rng.choice(...)` calls
            choice_factors: List[Tuple[str, int]] = []
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "choice":
                    if sub.args:
                        a0 = sub.args[0]
                        if isinstance(a0, ast.Name):
                            sz = table_sizes.get(a0.id, (50, 0))[0]
                            choice_factors.append((a0.id, sz))
                        elif isinstance(a0, (ast.List, ast.Tuple)):
                            choice_factors.append((f"<inline:{len(a0.elts)}>", max(1, len(a0.elts))))

            cartesian_cap = 1
            for _, sz in choice_factors:
                cartesian_cap = min(10_000_000, cartesian_cap * max(1, sz))

            if iters / max(1, cartesian_cap) > max_amp_ratio:
                micro_violations.append({
                    "kind": "LOW_ENTROPY_LOOP_CARTESIAN",
                    "loop_line": stmt.lineno,
                    "loop_iters": iters,
                    "cartesian_unique_cap": cartesian_cap,
                    "amp_ratio": round(iters / max(1, cartesian_cap), 1),
                    "factors": [f"{nm}({sz})" for nm, sz in choice_factors],
                })

            # 2. Check zero-variance literal-stem sub-tuples inside multi-purpose loops
            #    (e.g. `AtmanA/AtmAnam`, `aDikAraH/te`, `kaH/hitaH/sarvaBUtezu` hardcoded 1,200-1,800x!)
            var_is_constant_stem: Dict[str, Tuple[str, int]] = {}
            for sub in stmt.body:
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    vname = sub.targets[0].id
                    if isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Name):
                        if sub.value.func.id == "make_synth_nom_node" and sub.value.args:
                            s0 = sub.value.args[0]
                            if isinstance(s0, ast.Constant) and isinstance(s0.value, str):
                                var_is_constant_stem[vname] = (s0.value, sub.lineno)
                        elif sub.value.func.id == "make_synth_kriya_node":
                            # Constant kriya if neither root nor upasarga comes from rng.choice
                            has_rng = any(
                                isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "choice"
                                for x in ast.walk(sub.value)
                            )
                            if not has_rng:
                                var_is_constant_stem[vname] = ("<const_kriya>", sub.lineno)

            for sub in stmt.body:
                if isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Name):
                    cid = sub.value.func.id
                    if cid in ("_add_h1", "_add_h2") and len(sub.value.args) >= 2:
                        a0, a1 = sub.value.args[0], sub.value.args[1]
                        if isinstance(a0, ast.Name) and isinstance(a1, ast.Name):
                            if a0.id in var_is_constant_stem and a1.id in var_is_constant_stem:
                                s_a0, _ = var_is_constant_stem[a0.id]
                                s_a1, l_a1 = var_is_constant_stem[a1.id]
                                micro_violations.append({
                                    "kind": "ZERO_VARIANCE_LITERAL_PAIR",
                                    "call": cid,
                                    "line": sub.lineno,
                                    "loop_line": stmt.lineno,
                                    "pair": f"({s_a0}, {s_a1})",
                                    "loop_iters": iters,
                                    "amp_ratio": float(iters),
                                })

            # 3. Check contradictory symmetric positive `eka` H2 attachments in the same loop
            eka_pos_heads: List[Tuple[str, int]] = []
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_add_h2":
                    if len(sub.args) >= 5 and isinstance(sub.args[3], ast.Constant) and float(sub.args[3].value) > 0.5:
                        h_str = ast.unparse(sub.args[0])
                        m_str = ast.unparse(sub.args[1])
                        if "eka" in m_str:
                            eka_pos_heads.append((f"({h_str} -> {m_str})", sub.lineno))
            if len(eka_pos_heads) >= 2:
                contradiction_violations.append({
                    "loop_line": stmt.lineno,
                    "loop_iters": iters,
                    "attachments": eka_pos_heads,
                })

    return h1_pos, h2_pos, micro_violations, contradiction_violations


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit PaniniGraph v7 training-tuple Ashtadhyayi sutra & role coverage.")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any role/sutra deficit or micro-list violation exists.")
    args = ap.parse_args()

    src = STAGE5_PATH.read_text(encoding="utf-8")
    reg = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    max_amp = float(reg.get("global_quotas", {}).get("max_duplicate_amplification_ratio", 8.0))

    h1_pos, h2_pos, micro_violations, contradiction_violations = analyze_stage5_ast(src, max_amp)

    zero_h1 = [r for r in H1_VALID_ROLES if h1_pos.get(r, 0) == 0]
    zero_h2 = [r for r in MOD_REL_LABELS if h2_pos.get(r, 0) == 0]

    mentioned_sutras = set(re.findall(r'\b[1-8]\.[1-4]\.[0-9]{1,3}\b', src))
    missing_blocks = []
    partial_blocks = []
    covered_blocks = []
    for blk in reg.get("sutra_blocks", []):
        s_list = [str(s) for s in blk.get("sutras", [])]
        hits = [s for s in s_list if s in mentioned_sutras]
        role_ok = all((h1_pos.get(r, 0) > 0 or h2_pos.get(r, 0) > 0) for r in blk.get("roles", []))
        if not hits:
            missing_blocks.append(blk)
        elif len(hits) < len(s_list) or not role_ok:
            partial_blocks.append((blk, hits, role_ok))
        else:
            covered_blocks.append(blk)

    print("================================================================================")
    print("PANINIGRAPH V7 TRAINING-DATA ASHTADHYAYI SUTRA & ROLE COVERAGE AUDIT")
    print("================================================================================")
    print(f"  Target Script : {STAGE5_PATH.relative_to(REPO_ROOT)}")
    print(f"  Sutra Registry: {REGISTRY_PATH.relative_to(REPO_ROOT)} ({len(reg.get('sutra_blocks', []))} canonical blocks)")
    print(f"  H1 Roles w/ Positive Contrastive Banks : {len(H1_VALID_ROLES) - len(zero_h1)}/{len(H1_VALID_ROLES)} (zero-bank={len(zero_h1)})")
    print(f"  H2 Rels  w/ Positive Contrastive Banks : {len(MOD_REL_LABELS) - len(zero_h2)}/{len(MOD_REL_LABELS)} (zero-bank={len(zero_h2)})")
    print(f"  Sutra Blocks Fully Covered             : {len(covered_blocks)}/{len(reg.get('sutra_blocks', []))}")
    print(f"  Sutra Blocks Partially Covered         : {len(partial_blocks)}/{len(reg.get('sutra_blocks', []))}")
    print(f"  Sutra Blocks Completely Missing (0)    : {len(missing_blocks)}/{len(reg.get('sutra_blocks', []))}")
    print(f"  Micro-List Duplicate Loop Violations   : {len(micro_violations)} (max allowed amp ratio = {max_amp}x)")
    print(f"  Contradictory Supervision Violations   : {len(contradiction_violations)}")

    if zero_h1:
        print("\n--- [DEFICIT 1] H1_VALID_ROLES WITH ZERO POSITIVE CONTRASTIVE GENERATORS (14/33) ---")
        for r in zero_h1:
            print(f"  - {r}")

    if zero_h2:
        print("\n--- [DEFICIT 2] H2 MOD_REL_LABELS WITH ZERO POSITIVE CONTRASTIVE GENERATORS (2/11) ---")
        for r in zero_h2:
            print(f"  - {r}")

    if missing_blocks:
        print("\n--- [DEFICIT 3] ASHTADHYAYI SUTRA BLOCKS COMPLETELY ABSENT FROM stage5_build_v7_tuples.py ---")
        for blk in missing_blocks:
            print(f"  - {blk['id']} ({', '.join(blk['sutras'])}): {blk['name']}")

    if partial_blocks:
        print("\n--- [DEFICIT 4] ASHTADHYAYI SUTRA BLOCKS ONLY PARTIALLY COVERED ---")
        for blk, hits, role_ok in partial_blocks:
            miss_s = [s for s in blk["sutras"] if s not in hits]
            print(f"  - {blk['id']}: present={hits}, missing_sutras={miss_s}, all_roles_generated={role_ok}")

    if micro_violations:
        print("\n--- [DEFICIT 5] LOW-ENTROPY MICRO-LIST MEMORIZATION LOOPS (TRUE CARTESIAN DUPLICATION > 8.0x) ---")
        for v in micro_violations:
            if v["kind"] == "LOW_ENTROPY_LOOP_CARTESIAN":
                print(
                    f"  - Loop L{v['loop_line']}: {v['loop_iters']} iters over only {v['cartesian_unique_cap']} "
                    f"unique combinations ({v['amp_ratio']}x duplicate amplification; factors={', '.join(v['factors'])})"
                )
            else:
                print(
                    f"  - Line {v['line']} (in loop L{v['loop_line']}): {v['call']} on zero-variance literal pair "
                    f"{v['pair']} repeated {v['loop_iters']}x identically ({v['amp_ratio']}x > {max_amp}x)"
                )

    if contradiction_violations:
        print("\n--- [DEFICIT 6] CONTRADICTORY SYMMETRIC SUPERVISION BLOCKS ---")
        for cv in contradiction_violations:
            att_s = ", ".join(f"{pair}@L{ln}" for pair, ln in cv["attachments"])
            print(f"  - Loop L{cv['loop_line']} ({cv['loop_iters']} iters): competing exclusive attachments BOTH labeled 1.0: {att_s}")

    has_deficit = bool(zero_h1 or zero_h2 or missing_blocks or partial_blocks or micro_violations or contradiction_violations)
    if args.strict and has_deficit:
        print("\nAUDIT VERDICT: FAIL (--strict pre-training gate blocked training until deficits above are resolved)")
        return 1
    print(f"\nAUDIT VERDICT: {'DEFICITS_FOUND (run with --strict in CI / Stage-6)' if has_deficit else 'PASS'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
