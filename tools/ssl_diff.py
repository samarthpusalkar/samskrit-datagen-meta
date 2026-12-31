#!/usr/bin/env python3
"""
tools/ssl_diff.py — Sanskrit Specific Language (.ssl) Graph Diff & Layered Fault Classifier
===========================================================================================
Compares a human-verified gold `.ssl` graph against a predicted `.ssl` graph (from
PaniniGraph v7.2, v6.0, or the /vakya/ Hybrid parser), aligns nodes by Paninian identity
(surface/stem/dhatu — independent of arbitrary node IDs like e1 vs e5), computes exact
Node/Edge F1 metrics, and classifies every mismatch into one of 5 ownership layers:

  - L0_TOKENIZATION      : Missing Sandhi split or uncollapsed Samasa (extra/missing nodes)
  - L1_MORPH_ONTOLOGY    : Wrong node kind, stem, linga, vibhakti, vacana, or dhatu/manifest
  - L2_VYAKARANA_SOLVER  : Hard Paninian constraint violation (e.g. adj->adj visheshana chaining,
                           vibhakti disagreement, duplicate Karta, wrong Abhihita flag)
  - L3_NEURAL_SEMANTICS  : Paninian-legal but semantically wrong attachment / role (Yogyata H1/H2/H3)
  - L4_RECOMPILER        : Vidyut synthesis mismatch on reverse manifestation

CLI usage:
  python3 tools/ssl_diff.py gold.ssl pred.ssl
  python3 tools/ssl_diff.py gold.ssl pred.ssl --markdown
  python3 tools/ssl_diff.py gold.ssl pred.ssl --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from vakyagraph_dsl import VakyaEdge, VakyaGraphDoc, VakyaNode, validate_vkg  # noqa: E402


def _norm_surface(s: str) -> str:
    """Normalize surface form across SLP1/Devanagari anusvara (M/m) & punctuation for alignment."""
    t = re.sub(r"[\s।॥|.,!?;:\"'()\[\]]+", "", str(s or "").strip())
    if t.endswith("M"):
        t = t[:-1] + "m"
    if t.endswith("ं"):
        t = t[:-1] + "म्"
    return t


def _to_slp1_safe(s: str) -> str:
    t = str(s or "")
    if not any("\u0900" <= ch <= "\u097F" for ch in t):
        return t
    try:
        from vidyut import lipi as vlipi  # type: ignore
        return vlipi.transliterate(t, vlipi.Scheme.Devanagari, vlipi.Scheme.Slp1)
    except Exception:
        return t


def _node_key(n: VakyaNode) -> str:
    surf = n.props.get("surface") or n.props.get("stem") or n.props.get("root") or n.id
    return _norm_surface(_to_slp1_safe(str(surf)))


def _node_label(n: VakyaNode) -> str:
    surf = _to_slp1_safe(str(n.props.get("surface") or n.props.get("stem") or n.props.get("root") or n.id))
    return f"{n.id}:{surf}"


@dataclass
class FaultItem:
    layer: str          # L0_TOKENIZATION | L1_MORPH_ONTOLOGY | L2_VYAKARANA_SOLVER | L3_NEURAL_SEMANTICS | L4_RECOMPILER
    code: str
    detail: str
    gold: str = ""
    pred: str = ""


@dataclass
class DiffReport:
    vakya_idx: int
    gold_nodes: int
    pred_nodes: int
    aligned_nodes: int
    gold_edges: int
    pred_edges: int
    matched_edges_las: int
    matched_edges_uas: int
    node_f1: float
    edge_las_f1: float
    edge_uas_f1: float
    exact_match: bool
    faults: List[FaultItem] = field(default_factory=list)
    layer_counts: Dict[str, int] = field(default_factory=dict)


def _align_nodes(gold: VakyaGraphDoc, pred: VakyaGraphDoc) -> Tuple[Dict[str, str], Dict[str, str], List[VakyaNode], List[VakyaNode]]:
    """Align gold nodes to pred nodes by normalized SLP1 surface (with pure-semantic stem/dhatu fallback)."""
    g_to_p: Dict[str, str] = {}
    p_to_g: Dict[str, str] = {}
    used_p: Set[str] = set()

    # Pass 1: exact normalized surface match (when surface is present on gold, or avyaya)
    for gn in gold.nodes:
        if gn.kind != "avyaya" and not gn.props.get("surface"):
            continue
        gk = _node_key(gn)
        for pn in pred.nodes:
            if pn.id in used_p:
                continue
            if _node_key(pn) == gk and bool(gn.props.get("virtual")) == bool(pn.props.get("virtual")):
                g_to_p[gn.id] = pn.id
                p_to_g[pn.id] = gn.id
                used_p.add(pn.id)
                break

    # Pass 1b: pure-semantic alignment (gold without surface: match stem for entity or dhatu+virtual for kriya!)
    for gn in gold.nodes:
        if gn.id in g_to_p or gn.props.get("surface"):
            continue
        g_stem = _norm_surface(_to_slp1_safe(str(gn.props.get("stem") or "")))
        g_dhatu = str(gn.props.get("dhatu") or "")
        g_virt = bool(gn.props.get("virtual"))
        best_pn = None
        best_sc = -1
        for pn in pred.nodes:
            if pn.id in used_p:
                continue
            p_stem = _norm_surface(_to_slp1_safe(str(pn.props.get("stem") or "")))
            p_dhatu = str(pn.props.get("dhatu") or "")
            p_virt = bool(pn.props.get("virtual"))
            sc = -1
            if gn.kind == "entity" and g_stem and g_stem == p_stem and pn.kind == "entity":
                sc = 2000 + (100 if g_virt == p_virt else 0)
            elif gn.kind.startswith("kriya.") and g_dhatu and g_dhatu == p_dhatu:
                sc = 1500 + (500 if gn.kind == pn.kind else 0) + (300 if g_virt == p_virt else 0)
            if sc > best_sc:
                best_sc = sc
                best_pn = pn
        if best_pn is not None:
            g_to_p[gn.id] = best_pn.id
            p_to_g[best_pn.id] = gn.id
            used_p.add(best_pn.id)

    # Pass 2: stem / dhatu code / longest substring containment fallback (so svADyAyanirataM beats tapaH!)
    for gn in gold.nodes:
        if gn.id in g_to_p:
            continue
        gk = _node_key(gn)
        gd = str(gn.props.get("dhatu") or "")
        g_virt = bool(gn.props.get("virtual"))
        best_pn = None
        best_score = -1
        for pn in pred.nodes:
            if pn.id in used_p:
                continue
            pk = _node_key(pn)
            pd = str(pn.props.get("dhatu") or "")
            p_virt = bool(pn.props.get("virtual"))
            if gd and gd == pd and gn.kind == pn.kind:
                score = 1000 + (200 if g_virt == p_virt else 0)
            elif len(pk) >= 5 and (pk in gk or gk in pk):
                score = min(len(pk), len(gk))
            else:
                continue
            if score > best_score:
                best_score = score
                best_pn = pn
        if best_pn is not None:
            g_to_p[gn.id] = best_pn.id
            p_to_g[best_pn.id] = gn.id
            used_p.add(best_pn.id)

    missing_gold = [gn for gn in gold.nodes if gn.id not in g_to_p]
    extra_pred = [pn for pn in pred.nodes if pn.id not in used_p]
    return g_to_p, p_to_g, missing_gold, extra_pred


def _f1(tp: int, n_gold: int, n_pred: int) -> float:
    if n_gold == 0 and n_pred == 0:
        return 1.0
    if tp == 0:
        return 0.0
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return round(2 * p * r / (p + r), 4) if (p + r) else 0.0


def diff_docs(gold: VakyaGraphDoc, pred: VakyaGraphDoc, vakya_idx: int = 0) -> DiffReport:
    g_by_id = {n.id: n for n in gold.nodes}
    p_by_id = {n.id: n for n in pred.nodes}
    g_to_p, p_to_g, missing_gold, extra_pred = _align_nodes(gold, pred)

    faults: List[FaultItem] = []

    # ---- L0: Tokenization / Sandhi / Auto-Samasa Collapse ----
    for gn in missing_gold:
        if gn.props.get("virtual"):
            vmode = gn.props["virtual"] if isinstance(gn.props["virtual"], str) else "inferred"
            faults.append(FaultItem(
                layer="L2_VYAKARANA_SOLVER",
                code=f"MISSING_VIRTUAL_{vmode.upper()}",
                detail=f"Virtual/Adhyahara node '{_node_label(gn)}' (virtual={vmode}) not emitted by parser",
                gold=f"{_node_label(gn)} (virtual={vmode})",
                pred="(absent)",
            ))
            continue
        faults.append(FaultItem(
            layer="L0_TOKENIZATION",
            code="MISSING_NODE",
            detail=f"Gold node '{_node_label(gn)}' missing in prediction (check sandhi split / compound merge)",
            gold=_node_label(gn),
            pred="(absent)",
        ))
    for pn in extra_pred:
        # Check if extra node looks like a split prefix of an aligned compound (e.g. tapaH + svADyAyanirataM)
        pk = _node_key(pn)
        split_hint = ""
        for gn in gold.nodes:
            gk = _node_key(gn)
            if pk and len(pk) >= 3 and gk.startswith(pk) and len(gk) > len(pk) + 3:
                split_hint = f" — appears to be split prefix of compound '{_node_label(gn)}' (Auto-Samasa Collapse candidate!)"
                break
        faults.append(FaultItem(
            layer="L0_TOKENIZATION",
            code="EXTRA_NODE_SPLIT" if split_hint else "EXTRA_NODE",
            detail=f"Extra predicted node '{_node_label(pn)}'{split_hint}",
            gold="(absent)",
            pred=_node_label(pn),
        ))

    # ---- L1: Morphology / Kind / Stem / Vibhakti / Dhatu ----
    for gid, pid in g_to_p.items():
        gn, pn = g_by_id[gid], p_by_id[pid]
        if gn.props.get("surface") and _node_key(gn) != _node_key(pn):
            faults.append(FaultItem(
                layer="L0_TOKENIZATION",
                code="PARTIAL_COMPOUND_BOUNDARY",
                detail=f"Token boundary mismatch: gold '{_node_key(gn)}' vs pred '{_node_key(pn)}'",
                gold=_node_label(gn),
                pred=_node_label(pn),
            ))
        if gn.kind != pn.kind:
            faults.append(FaultItem(
                layer="L1_MORPH_ONTOLOGY",
                code="KIND_MISMATCH",
                detail=f"Node kind mismatch on '{_node_key(gn)}'",
                gold=f"{gn.kind}",
                pred=f"{pn.kind}",
            ))
        for field_name in ("dhatu", "manifest", "lakara", "linga", "vibhakti", "vacana", "purusha"):
            gv = gn.props.get(field_name)
            pv = pn.props.get(field_name)
            if gv is not None and pv is not None and str(gv) != str(pv):
                faults.append(FaultItem(
                    layer="L1_MORPH_ONTOLOGY",
                    code=f"MORPH_{field_name.upper()}_DIFF",
                    detail=f"Morph mismatch ({field_name}) on '{_node_key(gn)}'",
                    gold=f"{field_name}={gv}",
                    pred=f"{field_name}={pv}",
                ))

    # ---- L2 & L3: Edge Matching & Root-Cause Attribution ----
    gold_edge_set: Dict[Tuple[str, str, str], VakyaEdge] = {}
    gold_uas_set: Set[Tuple[str, str]] = set()
    for ge in gold.edges:
        gold_edge_set[(ge.source_id, ge.target_id, ge.relation)] = ge
        gold_uas_set.add((ge.source_id, ge.target_id))

    pred_edge_mapped: Dict[Tuple[str, str, str], VakyaEdge] = {}
    pred_uas_mapped: Set[Tuple[str, str]] = set()
    unmapped_pred_edges: List[VakyaEdge] = []
    for pe in pred.edges:
        sg = p_to_g.get(pe.source_id)
        tg = p_to_g.get(pe.target_id)
        if sg and tg:
            pred_edge_mapped[(sg, tg, pe.relation)] = pe
            pred_uas_mapped.add((sg, tg))
        else:
            unmapped_pred_edges.append(pe)

    matched_las = len(set(gold_edge_set.keys()) & set(pred_edge_mapped.keys()))
    matched_uas = len(gold_uas_set & pred_uas_mapped)

    # Check Abhihita flag mismatches on matched edges (L2)
    for key in set(gold_edge_set.keys()) & set(pred_edge_mapped.keys()):
        ge, pe = gold_edge_set[key], pred_edge_mapped[key]
        if bool(ge.props.get("abhihita")) != bool(pe.props.get("abhihita")):
            faults.append(FaultItem(
                layer="L2_VYAKARANA_SOLVER",
                code="ABHIHITA_FLAG_DIFF",
                detail=f"@abhihita mismatch on {_node_label(g_by_id[key[0]])} -[{key[2]}]-> {_node_label(g_by_id[key[1]])}",
                gold=f"abhihita={bool(ge.props.get('abhihita'))}",
                pred=f"abhihita={bool(pe.props.get('abhihita'))}",
            ))

    # Build quick incoming-edge index on pred to diagnose L2 structural bugs (e.g. adj->adj chaining!)
    pred_incoming: Dict[str, List[VakyaEdge]] = {}
    for pe in pred.edges:
        pred_incoming.setdefault(pe.target_id, []).append(pe)

    # Classify missing gold edges & wrong pred edges
    for (sg, tg, rel), ge in gold_edge_set.items():
        if (sg, tg, rel) in pred_edge_mapped:
            continue
        # Find what pred actually attached to target `tg`
        pt_id = g_to_p.get(tg)
        pred_inc = pred_incoming.get(pt_id, []) if pt_id else []
        pred_desc = ", ".join(
            f"{_node_label(p_by_id[e.source_id])} -[{e.relation}]-> {_node_label(p_by_id[e.target_id])}"
            for e in pred_inc if e.source_id in p_by_id and e.target_id in p_by_id
        ) or "(unattached / reversed)"

        # Diagnose layer!
        layer = "L3_NEURAL_SEMANTICS"
        code = "EDGE_ATTACHMENT_OR_REL_DIFF"
        reason = ""

        if rel == "visheshana" and pred_inc:
            pe0 = pred_inc[0]
            psrc_g = p_to_g.get(pe0.source_id)
            if pe0.relation == "visheshana" and psrc_g:
                # Did pred chain adj1 -> adj2 where adj1 is itself a visheshana of `sg`?!
                if any(e.source_id == sg and e.target_id == psrc_g and e.relation == "visheshana" for e in gold.edges):
                    layer = "L2_VYAKARANA_SOLVER"
                    code = "ADJ_ON_ADJ_VISHESHANA_CHAINING"
                    reason = (
                        f"Chained same-case modifier '{_node_label(g_by_id[psrc_g])}' -> '{_node_label(g_by_id[tg])}' "
                        f"instead of flat star onto visheshya '{_node_label(g_by_id[sg])}'"
                    )
        if not reason and (tg, sg) in pred_uas_mapped:
            layer = "L3_NEURAL_SEMANTICS"
            code = "HEAD_MODIFIER_INVERSION"
            reason = f"Inverted head/modifier direction between '{_node_label(g_by_id[sg])}' and '{_node_label(g_by_id[tg])}'"
        if not reason and (sg, tg) in pred_uas_mapped:
            layer = "L3_NEURAL_SEMANTICS"
            code = "WRONG_RELATION_LABEL"
            reason = f"Correct attachment {_node_label(g_by_id[sg])} -> {_node_label(g_by_id[tg])}, wrong relation label"
        if not reason:
            reason = f"Missing gold edge {_node_label(g_by_id[sg])} -[{rel}]-> {_node_label(g_by_id[tg])}"

        faults.append(FaultItem(
            layer=layer,
            code=code,
            detail=reason,
            gold=f"{_node_label(g_by_id[sg])} -[{rel}]-> {_node_label(g_by_id[tg])}",
            pred=pred_desc,
        ))

    for pe in unmapped_pred_edges:
        s_lbl = _node_label(p_by_id[pe.source_id]) if pe.source_id in p_by_id else pe.source_id
        t_lbl = _node_label(p_by_id[pe.target_id]) if pe.target_id in p_by_id else pe.target_id
        faults.append(FaultItem(
            layer="L0_TOKENIZATION",
            code="CASCADING_EDGE_FROM_EXTRA_NODE",
            detail=f"Spurious edge caused by extra/unaligned token: {s_lbl} -[{pe.relation}]-> {t_lbl}",
            gold="(none)",
            pred=f"{s_lbl} -[{pe.relation}]-> {t_lbl}",
        ))

    layer_counts: Dict[str, int] = {}
    for f in faults:
        layer_counts[f.layer] = layer_counts.get(f.layer, 0) + 1

    node_f1 = _f1(len(g_to_p), len(gold.nodes), len(pred.nodes))
    edge_las_f1 = _f1(matched_las, len(gold.edges), len(pred.edges))
    edge_uas_f1 = _f1(matched_uas, len(gold.edges), len(pred.edges))
    exact = (len(faults) == 0 and len(gold.nodes) == len(pred.nodes) and matched_las == len(gold.edges) == len(pred.edges))

    return DiffReport(
        vakya_idx=vakya_idx,
        gold_nodes=len(gold.nodes),
        pred_nodes=len(pred.nodes),
        aligned_nodes=len(g_to_p),
        gold_edges=len(gold.edges),
        pred_edges=len(pred.edges),
        matched_edges_las=matched_las,
        matched_edges_uas=matched_uas,
        node_f1=node_f1,
        edge_las_f1=edge_las_f1,
        edge_uas_f1=edge_uas_f1,
        exact_match=exact,
        faults=faults,
        layer_counts=layer_counts,
    )


def format_report_markdown(rep: DiffReport) -> str:
    lines = [
        f"### `.ssl` Diff Summary (Vakya #{rep.vakya_idx + 1})",
        f"- **Exact Match:** `{'PASS' if rep.exact_match else 'FAIL'}`",
        f"- **Nodes:** `{rep.aligned_nodes}/{rep.gold_nodes}` aligned (pred={rep.pred_nodes}, Node F1=`{rep.node_f1:.4f}`)",
        f"- **Edges (LAS):** `{rep.matched_edges_las}/{rep.gold_edges}` (pred={rep.pred_edges}, LAS F1=`{rep.edge_las_f1:.4f}`, UAS F1=`{rep.edge_uas_f1:.4f}`)",
    ]
    if rep.layer_counts:
        lc = ", ".join(f"`{k}`={v}" for k, v in sorted(rep.layer_counts.items()))
        lines.append(f"- **Fault Layers:** {lc}")
    if rep.faults:
        lines.append("")
        lines.append("| Layer | Code | Gold | Predicted | Diagnosis |")
        lines.append("|---|---|---|---|---|")
        for f in rep.faults:
            lines.append(f"| `{f.layer}` | `{f.code}` | `{f.gold}` | `{f.pred}` | {f.detail} |")
    else:
        lines.append("- **Faults:** None (100% exact graph parity!)")
    return "\n".join(lines) + "\n"


def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Diff gold.ssl vs pred.ssl with automatic L0..L4 fault classification")
    ap.add_argument("gold_ssl", type=Path)
    ap.add_argument("pred_ssl", type=Path)
    ap.add_argument("--markdown", action="store_true", help="Emit Markdown table for issues/")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    g_res = validate_vkg(args.gold_ssl.read_text(encoding="utf-8"))
    p_res = validate_vkg(args.pred_ssl.read_text(encoding="utf-8"))
    if not g_res.ok:
        print(f"Gold .ssl invalid: {[str(e) for e in g_res.errors]}", file=sys.stderr)
        return 2
    if not p_res.ok:
        print(f"Pred .ssl invalid: {[str(e) for e in p_res.errors]}", file=sys.stderr)
        return 2

    reports = [
        diff_docs(g_doc, p_doc, idx)
        for idx, (g_doc, p_doc) in enumerate(zip(g_res.docs, p_res.docs))
    ]
    if args.json:
        print(json.dumps([asdict(r) for r in reports], indent=2, ensure_ascii=False))
    elif args.markdown:
        for r in reports:
            print(format_report_markdown(r))
    else:
        for r in reports:
            print(f"[Vakya #{r.vakya_idx + 1}] exact={r.exact_match} | nodes={r.aligned_nodes}/{r.gold_nodes} (pred={r.pred_nodes}) | LAS={r.matched_edges_las}/{r.gold_edges} (F1={r.edge_las_f1:.4f}) | layers={r.layer_counts}")
            for f in r.faults:
                print(f"  [{f.layer}] {f.code}: {f.detail}")
                print(f"      gold: {f.gold}")
                print(f"      pred: {f.pred}")

    return 0 if all(r.exact_match for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
