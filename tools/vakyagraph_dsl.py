#!/usr/bin/env python3
"""
tools/vakyagraph_dsl.py — VakyaGraph DSL (vkg/1) Reference Python Implementation
================================================================================
Zero-dependency YAML + semi-proto graph language for Paninian Vakya Semantic Graphs.
100% schema-aligned with the web frontend (`SamskritLearning/vakya/dsl.js`).

Features:
  - Strict Paninian node typing & property composure validation:
      * kriya.primary | kriya.sub | kriya.visheshana | entity | avyaya
      * Enforces required/allowed/forbidden properties + conditional composure
        (e.g., non-tinanta ktva/lyap/tumun/sati krdantas cannot carry purusha/lakara;
         avyayas are strictly indeclinable; max 1 kriya.primary per vakya).
  - Strict edge endpoint grammar rules across all 17 built-in relations + extensible
    `ext:<slug>` custom grammar relations (e.g., `ext:samuccaya`, `ext:pratiyogi`).
  - Full arbitrary metadata preservation (`meta:` at document, node, and edge levels)
    and multi-vakya YAML `---` streams.
  - Direct converters for the PaniniGraph v7/v7.2 AI pipeline:
      * `from_v7_prediction(rec, pred)` -> VakyaGraphDoc / `.vkg`
      * `from_vakya_sample(sample_rec)` -> VakyaGraphDoc / `.vkg`
      * `to_v7_record(doc)` -> v7-compatible token + gold_edges record
      * `from_frontend_json(graph_dict)` / `to_frontend_json(doc)`
  - CLI (`validate`, `fmt`, `from-jsonl`, `to-jsonl`, `selftest`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

DSL_VERSION = 1

# ============================================================================
# 1. STRICT NODE & EDGE TYPE SCHEMAS (Parity with vakya/dsl.js)
# ============================================================================
VALID_LAKARAS: Set[str] = {
    "Lat", "Lit", "Lut", "Lrt", "Lot", "Lan", "VidhiLin", "AshirLin", "Lun", "Lrn", "Let",
}
LAKARA_UPPER_TO_CANON: Dict[str, str] = {k.upper(): k for k in VALID_LAKARAS}

VALID_LINGAS: Set[str] = {"m", "f", "n", "t"}
# Canonical Shastric epistemic modes for virtual/unexpressed nodes (+ backwards-compatible English aliases)
VIRTUAL_ALIAS_TO_CANON: Dict[str, str] = {
    "nitya_adhyahara": "nitya_adhyahara",
    "adhyahara": "nitya_adhyahara",
    "grammatical": "nitya_adhyahara",
    "arthapatti": "arthapatti",
    "inferred": "arthapatti",
    "anushanga": "anushanga",
    "discourse": "anushanga",
    "avivakshita": "avivakshita",
    "vivaksha": "avivakshita",
    "sandigdha": "sandigdha",
    "ambiguous": "sandigdha",
}
VALID_VIRTUAL_MODES: Set[str] = {"nitya_adhyahara", "arthapatti", "anushanga", "avivakshita", "sandigdha"}

# First-class Paninian edge sub-types restricted by parent relation
EDGE_SUB_SCHEMAS: Dict[str, Set[str]] = {
    "karta":      {"svatantra", "prayojaka"},
    "karma":      {"ipsitatama", "pradhana", "gauna", "prayojya", "vidheya", "akathita"},
    "karana":     {"sadhakatama", "angavikara", "itthambhuta_lakshana"},
    "adhikarana": {"aupashleshika", "vaishayika", "abhivyapaka", "kala_adhva", "nirdharana", "nimitta"},
    "sambandha":  {"nirdharana", "sva_svami", "janya_janaka", "avayava_avayavi", "anadara", "shesha", "karyakarana"},
    "visheshana": {"bhedaka", "vidheya", "samana_adhikarana"},
    "upapada":    {"sahayukta", "vibhakti"},
}

V7_LABEL_TO_DSL_SUB: Dict[str, str] = {
    "PRAYOJAKA_KARTA": "prayojaka",
    "PRADHANA_KARMA": "pradhana",
    "GAUNA_KARMA": "gauna",
    "PRAYOJYA_KARTA": "prayojya",
    "VIDHEYA_KARMA": "vidheya",
    "ANGAVIKARA": "angavikara",
    "ITTHAMBHUTA_LAKSHANA": "itthambhuta_lakshana",
    "ADHIKARANA_AUPASHLESHIKA": "aupashleshika",
    "ADHIKARANA_VAISHAYIKA": "vaishayika",
    "ADHIKARANA_ABHIVYAPAKA": "abhivyapaka",
    "NIMITTA": "nimitta",
    "KALA_ADHVA_ATYANTASAMYOGA": "kala_adhva",
    "ATYANTASAMYOGA_KALA_ADHVA": "kala_adhva",
    "NIRDHARANA": "nirdharana",
    "NIRDHARANA_SAPTAMI": "nirdharana",
    "NIRDHARANA_SHASHTHI": "nirdharana",
    "POSSESSION_SVASVAMI": "sva_svami",
    "SHESHA_SHASHTHI_SVASVAMI": "sva_svami",
    "KINSHIP_JANYAJANAKA": "janya_janaka",
    "SHESHA_SHASHTHI_JANYAJANAKA": "janya_janaka",
    "PART_WHOLE_AVAYAVA": "avayava_avayavi",
    "SHESHA_SHASHTHI_AVAYAVA": "avayava_avayavi",
    "SHESHA_SHASHTHI_VIKARA": "karyakarana",
    "SHESHA_SHASHTHI_OTHER": "shesha",
    "SHESHA_SHASHTHI": "shesha",
    "VISHESHANA_ATTRIBUTIVE": "bhedaka",
    "VIDHEYA_VISHESHANA": "vidheya",
    "SAMANADHIKARANA_SHARED_ENTITY": "samana_adhikarana",
    "SAHAYUKTA": "sahayukta",
}
VACANA_TO_IDX: Dict[str, int] = {
    "sg": 0, "eka": 0, "1": 0,
    "du": 1, "dvi": 1, "2": 1,
    "pl": 2, "bahu": 2, "3": 2,
}
IDX_TO_VACANA: Tuple[str, str, str] = ("sg", "du", "pl")

PURUSHA_TO_IDX: Dict[str, int] = {
    "prathama": 0, "3p": 0,
    "madhyama": 1, "2p": 1,
    "uttama": 2, "1p": 2,
}
IDX_TO_PURUSHA: Tuple[str, str, str] = ("prathama", "madhyama", "uttama")

PRIMARY_MODES: Set[str] = {
    "tin_kartari", "tin_karmani", "tin_bhave",
    "krt_ktavatu", "krt_kta", "krt_kta_kartr", "krt_tavyat", "krt_aniyar", "krt_lyut",
}
NON_TINANTA_SUB_MODES: Set[str] = {
    "sub_ktva", "sub_lyap", "sub_tumun",
    "sati_kta_kartr", "sati_kta_karma", "sati_shatr", "sati_shanach",
}
SUB_MODES: Set[str] = NON_TINANTA_SUB_MODES | PRIMARY_MODES
VISH_MODES: Set[str] = {
    "vish_shatr", "vish_shanach", "vish_trch", "vish_nvul",
    "krt_kta", "krt_kta_kartr", "krt_ktavatu", "krt_tavyat", "krt_aniyar",
}

NODE_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "kriya.primary": {
        "label": "Primary Kriya (Main Verb / Independent Krdanta)",
        "allowed": {
            "dhatu", "root", "manifest", "lakara", "prefix", "sanadi",
            "pada", "purusha", "vacana", "virtual", "surface", "norm", "pos", "meta",
        },
        "required_any": [("dhatu", "root", "virtual")],
        "allowed_manifests": PRIMARY_MODES,
    },
    "kriya.sub": {
        "label": "Subordinate Kriya (Ktva / Lyap / Tumun / Sati-Saptami / Iti-Clause)",
        "allowed": {
            "dhatu", "root", "manifest", "lakara", "prefix", "sanadi",
            "pada", "purusha", "vacana", "clause", "virtual", "surface", "norm", "pos", "meta",
        },
        "required_any": [("dhatu", "root", "virtual")],
        "allowed_manifests": SUB_MODES,
    },
    "kriya.visheshana": {
        "label": "Visheshana Krdanta (Participial Qualifier governing Karakas)",
        "allowed": {
            "dhatu", "root", "manifest", "prefix", "sanadi", "surface", "norm", "pos", "meta",
        },
        "required_any": [("dhatu", "root")],
        "allowed_manifests": VISH_MODES,
    },
    "entity": {
        "label": "Entity (Subanta Nominal / Pronoun — supports virtual Adhyahara)",
        "allowed": {
            "stem", "linga", "vacana", "vibhakti", "quoted", "override", "virtual",
            "surface", "norm", "pos", "meta",
        },
        "required_any": [("stem", "surface", "virtual")],
    },
    "avyaya": {
        "label": "Avyaya (Indeclinable Particle / Adverb)",
        "allowed": {"surface", "norm", "gloss", "pos", "meta"},
        "required_any": [("surface", "norm")],
    },
}

ALL_KRIYA_KINDS: Set[str] = {"kriya.primary", "kriya.sub", "kriya.visheshana"}
ALL_NODE_KINDS: Set[str] = set(NODE_SCHEMAS.keys())
ENTITY_OR_AVYAYA: Set[str] = {"entity", "avyaya"}
ENTITY_ONLY: Set[str] = {"entity"}

EDGE_SCHEMAS: Dict[str, Dict[str, Set[str]]] = {
    "karta":           {"src": ALL_KRIYA_KINDS, "tgt": {"entity", "avyaya", "kriya.sub"}},
    "karma":           {"src": ALL_KRIYA_KINDS, "tgt": {"entity", "avyaya", "kriya.sub"}},
    "karana":          {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "sampradana":      {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "apadana":         {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "adhikarana":      {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "hetu":            {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "kriyavisheshana": {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "sambodhana":      {"src": ALL_KRIYA_KINDS, "tgt": ENTITY_OR_AVYAYA},
    "purvakala":       {"src": {"kriya.primary", "kriya.sub"}, "tgt": {"kriya.sub"}},
    "bhavalakshana":   {"src": {"kriya.primary", "kriya.sub"}, "tgt": {"kriya.sub"}},
    "prayojana":       {"src": {"kriya.primary", "kriya.sub"}, "tgt": {"kriya.sub", "entity"}},
    "samanadhikarana": {"src": {"kriya.visheshana"}, "tgt": ENTITY_ONLY},
    "sambandha":       {"src": {"entity"} | ALL_KRIYA_KINDS, "tgt": ENTITY_ONLY},
    "visheshana":      {"src": {"entity"} | ALL_KRIYA_KINDS, "tgt": {"entity", "kriya.visheshana"}},
    "upapada":         {"src": ALL_KRIYA_KINDS | ENTITY_OR_AVYAYA, "tgt": ENTITY_OR_AVYAYA},
    "avyaya":          {"src": ALL_KRIYA_KINDS | ENTITY_ONLY, "tgt": {"avyaya"}},
}

VALID_EDGE_PROPS: Set[str] = {"src", "source", "sub", "sutra", "reason", "abhihita", "shared", "meta"}
VALID_EDGE_FLAGS: Set[str] = {"abhihita", "shared", "verified"}
VALID_EDGE_SOURCES: Set[str] = {"inferred", "override", "ai", "dsl"}
NODE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
EXT_REL_RE = re.compile(r"^ext:[a-z][a-z0-9_-]*$")
BAREWORD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]*$")
KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
ARROW_RE = re.compile(
    r"^([A-Za-z0-9_.-]+)\s*-\[\s*([^\]]+?)\s*\]->\s*([A-Za-z0-9_.-]+)(?:\s+(\{[\s\S]*\}))?$"
)
NODE_RHS_RE = re.compile(r"^([a-z][a-z0-9_.]*)(?:\s+(\{[\s\S]*\}))?$")

# Mapping between PaniniGraph v7/v7.2 AI edge labels and VakyaGraph DSL relations
V7_LABEL_TO_DSL_REL: Dict[str, str] = {
    "KARTA": "karta",
    "PRAYOJAKA_KARTA": "karta",
    "PRAYOJYA_KARTA": "karma",
    "KARTA_SHASHTHI": "karta",
    "KARMA": "karma",
    "PRADHANA_KARMA": "karma",
    "GAUNA_KARMA": "karma",
    "VIDHEYA_KARMA": "karma",
    "KARMA_SHASHTHI": "karma",
    "KARANA": "karana",
    "ANGAVIKARA": "karana",
    "ITTHAMBHUTA_LAKSHANA": "karana",
    "APAVARGA": "karana",
    "SAMPRADANA": "sampradana",
    "APADANA": "apadana",
    "ADHIKARANA": "adhikarana",
    "ADHIKARANA_AUPASHLESHIKA": "adhikarana",
    "ADHIKARANA_VAISHAYIKA": "adhikarana",
    "ADHIKARANA_ABHIVYAPAKA": "adhikarana",
    "NIMITTA": "adhikarana",
    "KALA_ADHVA_ATYANTASAMYOGA": "adhikarana",
    "ATYANTASAMYOGA_KALA_ADHVA": "adhikarana",
    "NIRDHARANA_SAPTAMI": "adhikarana",
    "PURVAKALA": "purvakala",
    "KRIYA_SUBORDINATION_PURVAKALA": "purvakala",
    "PRAYOJANA": "prayojana",
    "KRIYA_SUBORDINATION_PRAYOJANA": "prayojana",
    "KRIYA_SUBORDINATION_HETU_TUMUN": "prayojana",
    "TADARTHYA": "prayojana",
    "TADARTHYA_PRAYOJANA": "prayojana",
    "SATI_SAPTAMI": "bhavalakshana",
    "SATI_SAPTAMI_FRAME": "bhavalakshana",
    "BHAVALAKSHANA": "bhavalakshana",
    "KRIYA_SUBORDINATION_SATI_SAPTAMI": "bhavalakshana",
    "KRIYA_SUBORDINATION_BHAVALAKSHANA": "bhavalakshana",
    "KRIYA_SUBORDINATION_SAMAKALA": "bhavalakshana",
    "SAMANADHIKARANA": "samanadhikarana",
    "SAMANADHIKARANA_SHARED_ENTITY": "visheshana",
    "SAMBANDHA": "sambandha",
    "SHASHTHI_SAMBANDHA": "sambandha",
    "SHESHA_SHASHTHI_SVASVAMI": "sambandha",
    "SHESHA_SHASHTHI_AVAYAVA": "sambandha",
    "SHESHA_SHASHTHI_JANYAJANAKA": "sambandha",
    "SHESHA_SHASHTHI_VIKARA": "sambandha",
    "SHESHA_SHASHTHI_OTHER": "sambandha",
    "SHESHA_SHASHTHI": "sambandha",
    "NIRDHARANA": "sambandha",
    "NIRDHARANA_SHASHTHI": "sambandha",
    "VISHESHANA": "visheshana",
    "VISHESHANA_ATTRIBUTIVE": "visheshana",
    "VIDHEYA_VISHESHANA": "visheshana",
    "APPOSITION": "visheshana",
    "KRIYA_VISHESHANA": "kriyavisheshana",
    "KRIYAVISHESHANA": "kriyavisheshana",
    "HETU": "hetu",
    "SAMBODHANA": "sambodhana",
    "UPAPADA": "upapada",
    "UPAPADA_VIBHAKTI": "upapada",
    "SAHAYUKTA": "upapada",
    "AVYAYA": "avyaya",
    "PARTICLE": "avyaya",
    "PARTICLE_FOCUS": "avyaya",
    "NEGATION": "avyaya",
    "NEGATION_PRASAJYA": "avyaya",
    "COORDINATION_CA_VA": "avyaya",
    "QUOTATION_ITI": "avyaya",
    "SAMUCCAYA": "ext:samuccaya",
}

DSL_REL_TO_V7_LABEL: Dict[str, str] = {
    "karta": "KARTA",
    "karma": "KARMA",
    "karana": "KARANA",
    "sampradana": "SAMPRADANA",
    "apadana": "APADANA",
    "adhikarana": "ADHIKARANA",
    "purvakala": "PURVAKALA",
    "prayojana": "PRAYOJANA",
    "bhavalakshana": "SATI_SAPTAMI",
    "samanadhikarana": "SAMANADHIKARANA",
    "sambandha": "SAMBANDHA",
    "visheshana": "VISHESHANA",
    "kriyavisheshana": "KRIYA_VISHESHANA",
    "hetu": "HETU",
    "sambodhana": "SAMBODHANA",
    "upapada": "UPAPADA_VIBHAKTI",
    "avyaya": "AVYAYA",
}


# ============================================================================
# 2. DATA STRUCTURES
# ============================================================================
@dataclass
class Diagnostic:
    line: int
    message: str

    def __str__(self) -> str:
        return f"Line {self.line}: {self.message}"


@dataclass
class VakyaNode:
    id: str
    kind: str
    props: Dict[str, Any] = field(default_factory=dict)
    line_no: int = 1


@dataclass
class VakyaEdge:
    source_id: str
    target_id: str
    relation: str
    props: Dict[str, Any] = field(default_factory=dict)
    line_no: int = 1


@dataclass
class VakyaGraphDoc:
    version: Optional[int] = DSL_VERSION
    meta: Dict[str, Any] = field(default_factory=dict)
    nodes: List[VakyaNode] = field(default_factory=list)
    edges: List[VakyaEdge] = field(default_factory=list)
    line_no: int = 1


@dataclass
class ValidationResult:
    ok: bool
    docs: List[VakyaGraphDoc]
    errors: List[Diagnostic]
    warnings: List[Diagnostic]


# ============================================================================
# 3. FLOW VALUE PARSER & SERIALIZER
# ============================================================================
def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    esc = False
    for i, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_double:
            esc = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i]
    return line


def _split_top_level(s: str, delim: str = ",") -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth_brace = 0
    depth_brack = 0
    in_single = False
    in_double = False
    esc = False
    for ch in s:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            esc = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
            continue
        if not in_single and not in_double:
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack -= 1
            elif ch == delim and depth_brace == 0 and depth_brack == 0:
                out.append("".join(cur))
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur)
    if tail.strip() or out:
        out.append(tail)
    return out


def _find_top_level_colon(s: str) -> int:
    depth_brace = 0
    depth_brack = 0
    in_single = False
    in_double = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_double:
            esc = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if not in_single and not in_double:
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack -= 1
            elif ch == ":" and depth_brace == 0 and depth_brack == 0:
                return i
    return -1


def _parse_flow_value(raw: str, line_no: int, errors: List[Diagnostic]) -> Any:
    s = (raw or "").strip()
    if not s:
        return ""
    if s == "true":
        return True
    if s == "false":
        return False
    if s in ("null", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s[0] == "'":
            return s[1:-1].replace("''", "'")
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [
            _parse_flow_value(x, line_no, errors)
            for x in _split_top_level(inner, ",")
            if x.strip()
        ]
    if s.startswith("{") and s.endswith("}"):
        return _parse_inline_map(s, line_no, errors)
    return s


def _parse_inline_map(raw: str, line_no: int, errors: List[Diagnostic]) -> Dict[str, Any]:
    s = (raw or "").strip()
    if not (s.startswith("{") and s.endswith("}")):
        errors.append(Diagnostic(line_no, f"Expected '{{ ... }}' inline map, got: {s}"))
        return {}
    inner = s[1:-1].strip()
    obj: Dict[str, Any] = {}
    if not inner:
        return obj
    for part in _split_top_level(inner, ","):
        trimmed = part.strip()
        if not trimmed:
            continue
        ci = _find_top_level_colon(trimmed)
        if ci < 0:
            errors.append(Diagnostic(line_no, f"Expected 'key: value' inside inline map, got: '{trimmed}'"))
            continue
        k = trimmed[:ci].strip().strip("\"'")
        v = trimmed[ci + 1:].strip()
        if not k:
            errors.append(Diagnostic(line_no, "Empty key in inline map"))
            continue
        obj[k] = _parse_flow_value(v, line_no, errors)
    return obj


def _format_key(k: str) -> str:
    return k if KEY_RE.match(k) else json.dumps(k, ensure_ascii=False)


def _format_scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_format_scalar(x) for x in v) + "]"
    if isinstance(v, dict):
        items = [f"{_format_key(str(k))}: {_format_scalar(val)}" for k, val in v.items() if val is not None]
        return "{ " + ", ".join(items) + " }"
    s = str(v)
    if BAREWORD_RE.match(s) and s not in ("true", "false", "null"):
        return s
    return json.dumps(s, ensure_ascii=False)


# ============================================================================
# 4. DSL PARSER (Single & Multi-Doc `---` Streams)
# ============================================================================
def _parse_block_map(
    lines: List[Tuple[int, str, int]],
    start_idx: int,
    base_indent: int,
    errors: List[Diagnostic],
) -> Tuple[Dict[str, Any], int]:
    obj: Dict[str, Any] = {}
    i = start_idx
    n = len(lines)
    while i < n:
        indent, text, line_no = lines[i]
        if indent < base_indent:
            break
        if indent > base_indent:
            errors.append(Diagnostic(line_no, f"Unexpected indentation inside block (got {indent}, expected {base_indent})"))
            i += 1
            continue
        ci = _find_top_level_colon(text)
        if ci < 0:
            errors.append(Diagnostic(line_no, f"Expected 'key: value', got: '{text}'"))
            i += 1
            continue
        k = text[:ci].strip().strip("\"'")
        rest = text[ci + 1:].strip()
        if rest:
            obj[k] = _parse_flow_value(rest, line_no, errors)
            i += 1
        elif i + 1 < n and lines[i + 1][0] > indent:
            child_indent = lines[i + 1][0]
            if lines[i + 1][1].startswith("- "):
                arr: List[Any] = []
                j = i + 1
                while j < n and lines[j][0] >= child_indent:
                    if lines[j][0] == child_indent and lines[j][1].startswith("- "):
                        arr.append(_parse_flow_value(lines[j][1][2:].strip(), lines[j][2], errors))
                    else:
                        errors.append(Diagnostic(lines[j][2], f"Unexpected line in list: '{lines[j][1]}'"))
                    j += 1
                obj[k] = arr
                i = j
            else:
                nested, next_i = _parse_block_map(lines, i + 1, child_indent, errors)
                obj[k] = nested
                i = next_i
        else:
            obj[k] = None
            i += 1
    return obj, i


def _parse_edge_arrow_line(body: str, line_no: int, errors: List[Diagnostic]) -> Optional[VakyaEdge]:
    m = ARROW_RE.match(body)
    if not m:
        return None
    src_id, bracket_spec, tgt_id, props_raw = m.groups()
    tokens = [t for t in bracket_spec.strip().split() if t]
    relation = tokens[0] if tokens else ""
    flags: List[str] = []
    for tok in tokens[1:]:
        if tok.startswith("@"):
            flags.append(tok[1:])
        else:
            errors.append(Diagnostic(line_no, f"Unexpected token '{tok}' inside edge bracket (flags must start with '@')"))
    props = _parse_inline_map(props_raw, line_no, errors) if props_raw else {}
    for f in flags:
        if f not in VALID_EDGE_FLAGS:
            errors.append(Diagnostic(line_no, f"Unknown edge flag '@{f}' (allowed: @abhihita, @shared, @verified)"))
        elif f == "abhihita":
            props["abhihita"] = True
        elif f == "shared":
            props["shared"] = True
        elif f == "verified":
            props["src"] = "override"
    return VakyaEdge(source_id=src_id, target_id=tgt_id, relation=relation, props=props, line_no=line_no)


def _parse_single_doc(raw_lines: List[str], start_line_no: int) -> Tuple[VakyaGraphDoc, List[Diagnostic]]:
    errors: List[Diagnostic] = []
    lines: List[Tuple[int, str, int]] = []
    for idx, raw in enumerate(raw_lines):
        cleaned = _strip_inline_comment(raw)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip(), start_line_no + idx))

    doc = VakyaGraphDoc(version=None, meta={}, nodes=[], edges=[], line_no=lines[0][2] if lines else start_line_no)
    if not lines:
        return doc, errors

    i = 0
    n = len(lines)
    while i < n:
        indent, text, line_no = lines[i]
        if indent != 0:
            errors.append(Diagnostic(line_no, f"Unexpected top-level indentation ({indent} spaces): '{text}'"))
            i += 1
            continue
        ci = _find_top_level_colon(text)
        if ci < 0:
            errors.append(Diagnostic(line_no, f"Expected top-level section 'vkg:', 'meta:', 'nodes:', or 'edges:', got: '{text}'"))
            i += 1
            continue
        key = text[:ci].strip()
        rest = text[ci + 1:].strip()

        if key in ("ssl", "vkg"):
            doc.version = _parse_flow_value(rest, line_no, errors)
            i += 1
        elif key == "meta":
            if rest:
                val = _parse_flow_value(rest, line_no, errors)
                doc.meta = val if isinstance(val, dict) else {}
                i += 1
            elif i + 1 < n and lines[i + 1][0] > 0:
                doc.meta, i = _parse_block_map(lines, i + 1, lines[i + 1][0], errors)
            else:
                i += 1
        elif key == "nodes":
            i += 1
            if i >= n or lines[i][0] == 0:
                continue
            node_indent = lines[i][0]
            while i < n and lines[i][0] >= node_indent:
                ni, nt, nl = lines[i]
                if ni > node_indent:
                    errors.append(Diagnostic(nl, f"Orphan indented line in nodes section: '{nt}'"))
                    i += 1
                    continue
                nci = _find_top_level_colon(nt)
                if nci < 0:
                    errors.append(Diagnostic(nl, f"Expected 'node_id: kind {{ ... }}', got: '{nt}'"))
                    i += 1
                    continue
                nid = nt[:nci].strip()
                rhs = nt[nci + 1:].strip()
                kind = ""
                props: Dict[str, Any] = {}
                if rhs:
                    pm = NODE_RHS_RE.match(rhs)
                    if not pm:
                        errors.append(Diagnostic(nl, f"Invalid node declaration '{rhs}' (expected 'kind {{ prop: val }}')"))
                        i += 1
                        continue
                    kind = pm.group(1)
                    props = _parse_inline_map(pm.group(2), nl, errors) if pm.group(2) else {}
                i += 1
                if i < n and lines[i][0] > node_indent:
                    extra, i = _parse_block_map(lines, i, lines[i][0], errors)
                    if not kind and "kind" in extra:
                        kind = str(extra.pop("kind"))
                    if isinstance(extra.get("meta"), dict) and isinstance(props.get("meta"), dict):
                        props["meta"] = {**props["meta"], **extra.pop("meta")}
                    props.update(extra)
                doc.nodes.append(VakyaNode(id=nid, kind=kind, props=props, line_no=nl))
        elif key == "edges":
            i += 1
            if i >= n or lines[i][0] == 0:
                continue
            edge_indent = lines[i][0]
            while i < n and lines[i][0] >= edge_indent:
                ei, et, el = lines[i]
                if ei > edge_indent:
                    errors.append(Diagnostic(el, f"Orphan indented line in edges section: '{et}'"))
                    i += 1
                    continue
                if not et.startswith("-"):
                    errors.append(Diagnostic(el, f"Edges must be list items starting with '- ', got: '{et}'"))
                    i += 1
                    continue
                body = et[1:].strip()
                edge_obj: Optional[VakyaEdge] = None
                if body.startswith("{") and body.endswith("}"):
                    raw_map = _parse_inline_map(body, el, errors)
                    src_id = str(raw_map.pop("from", ""))
                    tgt_id = str(raw_map.pop("to", ""))
                    rel = str(raw_map.pop("rel", ""))
                    edge_obj = VakyaEdge(src_id, tgt_id, rel, raw_map, el)
                elif body:
                    edge_obj = _parse_edge_arrow_line(body, el, errors)
                    if edge_obj is None:
                        errors.append(Diagnostic(el, f"Invalid edge syntax '{body}' (expected 'src -[relation @flag]-> tgt {{ ... }}')"))
                        i += 1
                        continue
                else:
                    edge_obj = VakyaEdge("", "", "", {}, el)
                i += 1
                if i < n and lines[i][0] > edge_indent:
                    extra, i = _parse_block_map(lines, i, lines[i][0], errors)
                    if not edge_obj.source_id and "from" in extra:
                        edge_obj.source_id = str(extra.pop("from"))
                    if not edge_obj.target_id and "to" in extra:
                        edge_obj.target_id = str(extra.pop("to"))
                    if not edge_obj.relation and "rel" in extra:
                        edge_obj.relation = str(extra.pop("rel"))
                    if isinstance(extra.get("meta"), dict) and isinstance(edge_obj.props.get("meta"), dict):
                        edge_obj.props["meta"] = {**edge_obj.props["meta"], **extra.pop("meta")}
                    edge_obj.props.update(extra)
                doc.edges.append(edge_obj)
        else:
            if rest:
                doc.meta[key] = _parse_flow_value(rest, line_no, errors)
                i += 1
            elif i + 1 < n and lines[i + 1][0] > 0:
                doc.meta[key], i = _parse_block_map(lines, i + 1, lines[i + 1][0], errors)
            else:
                i += 1
    return doc, errors


def parse_vkg(dsl_text: str) -> Tuple[List[VakyaGraphDoc], List[Diagnostic]]:
    raw = (dsl_text or "").replace("\r\n", "\n")
    all_lines = raw.split("\n")
    chunks: List[Tuple[List[str], int]] = []
    cur: List[str] = []
    cur_start = 1
    for idx, line in enumerate(all_lines):
        if line.strip() == "---":
            if any(_strip_inline_comment(l).strip() for l in cur):
                chunks.append((cur, cur_start))
            cur = []
            cur_start = idx + 2
        else:
            cur.append(line)
    if any(_strip_inline_comment(l).strip() for l in cur):
        chunks.append((cur, cur_start))

    docs: List[VakyaGraphDoc] = []
    errors: List[Diagnostic] = []
    for ch_lines, start_line in chunks:
        doc, errs = _parse_single_doc(ch_lines, start_line)
        docs.append(doc)
        errors.extend(errs)
    return docs, errors


# ============================================================================
# 5. SCHEMA VALIDATOR (Enforces Node Nature, Property Composure & Edge Grammar)
# ============================================================================
def validate_doc(doc: VakyaGraphDoc) -> Tuple[List[Diagnostic], List[Diagnostic]]:
    errors: List[Diagnostic] = []
    warnings: List[Diagnostic] = []

    if doc.version is not None and doc.version != DSL_VERSION:
        errors.append(Diagnostic(doc.line_no, f"Unsupported DSL version 'vkg: {doc.version}' (supported: {DSL_VERSION})"))
    script = doc.meta.get("script")
    if script is not None and script not in ("deva", "slp1"):
        errors.append(Diagnostic(doc.line_no, f"Invalid meta.script '{script}' (allowed: deva, slp1)"))
    kkv = doc.meta.get("krtya_karta_vib")
    if kkv is not None and kkv not in (3, 6):
        errors.append(Diagnostic(doc.line_no, f"Invalid meta.krtya_karta_vib '{kkv}' (allowed: 3 or 6)"))

    node_map: Dict[str, VakyaNode] = {}
    primary_count = 0

    for n in doc.nodes:
        if not NODE_ID_RE.match(n.id):
            errors.append(Diagnostic(n.line_no, f"Invalid node id '{n.id}'"))
        if n.id in node_map:
            errors.append(Diagnostic(n.line_no, f"Duplicate node id '{n.id}'"))
            continue
        schema = NODE_SCHEMAS.get(n.kind)
        if schema is None:
            errors.append(Diagnostic(
                n.line_no,
                f"Unknown node kind '{n.kind}' on '{n.id}' (allowed: {', '.join(sorted(ALL_NODE_KINDS))})",
            ))
            continue
        node_map[n.id] = n
        if n.kind == "kriya.primary":
            primary_count += 1

        allowed: Set[str] = schema["allowed"]
        for prop_key in n.props:
            if prop_key not in allowed:
                errors.append(Diagnostic(
                    n.line_no,
                    f"Property '{prop_key}' is forbidden on node '{n.id}' of kind '{n.kind}' (allowed: {', '.join(sorted(allowed))})",
                ))

        for any_group in schema.get("required_any", []):
            ok = any(
                n.props.get(k) not in (None, "", False)
                for k in any_group
            )
            if not ok:
                errors.append(Diagnostic(
                    n.line_no,
                    f"Node '{n.id}' ({n.kind}) requires at least one of: {' | '.join(any_group)}",
                ))

        p = n.props
        allowed_manifests: Optional[Set[str]] = schema.get("allowed_manifests")
        if allowed_manifests is not None:
            default_mf = (
                "tin_kartari" if n.kind == "kriya.primary"
                else ("vish_shatr" if n.kind == "kriya.visheshana" else "sub_ktva")
            )
            mf = p.get("manifest") or default_mf
            if mf not in allowed_manifests:
                errors.append(Diagnostic(
                    n.line_no,
                    f"Invalid manifest '{mf}' for '{n.kind}' on '{n.id}' (allowed: {', '.join(sorted(allowed_manifests))})",
                ))
            if n.kind == "kriya.sub" and mf in NON_TINANTA_SUB_MODES:
                if "purusha" in p:
                    errors.append(Diagnostic(n.line_no, f"Node '{n.id}' ({mf}) is a non-tinanta krdanta and cannot have 'purusha'"))
                if "lakara" in p:
                    errors.append(Diagnostic(n.line_no, f"Node '{n.id}' ({mf}) is a non-tinanta krdanta and cannot have 'lakara'"))
            if n.kind == "kriya.primary" and mf and not str(mf).startswith("tin_") and "lakara" in p:
                warnings.append(Diagnostic(n.line_no, f"Node '{n.id}' ({mf}) is a krdanta; 'lakara: {p['lakara']}' is ignored"))

        if "lakara" in p and str(p["lakara"]) not in VALID_LAKARAS:
            errors.append(Diagnostic(n.line_no, f"Invalid lakara '{p['lakara']}' on '{n.id}'"))
        if "linga" in p and str(p["linga"]) not in VALID_LINGAS:
            errors.append(Diagnostic(n.line_no, f"Invalid linga '{p['linga']}' on '{n.id}' (allowed: m, f, n, t)"))
        if "vacana" in p and str(p["vacana"]) not in VACANA_TO_IDX:
            errors.append(Diagnostic(n.line_no, f"Invalid vacana '{p['vacana']}' on '{n.id}' (allowed: sg, du, pl)"))
        if "purusha" in p and str(p["purusha"]) not in PURUSHA_TO_IDX:
            errors.append(Diagnostic(n.line_no, f"Invalid purusha '{p['purusha']}' on '{n.id}' (allowed: prathama, madhyama, uttama, 3p, 2p, 1p)"))
        if "vibhakti" in p:
            vib = p["vibhakti"]
            if isinstance(vib, bool) or not isinstance(vib, int) or not (1 <= vib <= 8):
                errors.append(Diagnostic(n.line_no, f"Invalid vibhakti '{vib}' on '{n.id}' (must be integer 1..8)"))
        if "clause" in p and p["clause"] not in ("iti", "sub"):
            errors.append(Diagnostic(n.line_no, f"Invalid clause '{p['clause']}' on '{n.id}' (allowed: iti, sub)"))
        if "virtual" in p:
            vv = p["virtual"]
            if not isinstance(vv, bool) and str(vv) not in VIRTUAL_ALIAS_TO_CANON:
                errors.append(Diagnostic(
                    n.line_no,
                    f"Invalid virtual '{vv}' on '{n.id}' (allowed: true, false, {', '.join(sorted(VALID_VIRTUAL_MODES))})",
                ))
        if "sanadi" in p and not isinstance(p["sanadi"], list):
            errors.append(Diagnostic(n.line_no, f"Property 'sanadi' on '{n.id}' must be a list, e.g. [nic]"))
        if "pos" in p:
            pos = p["pos"]
            if (
                not isinstance(pos, list)
                or len(pos) != 2
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pos)
            ):
                errors.append(Diagnostic(n.line_no, f"Property 'pos' on '{n.id}' must be [x, y] numbers"))
        if "meta" in p and not isinstance(p["meta"], dict):
            errors.append(Diagnostic(n.line_no, f"Property 'meta' on '{n.id}' must be a key-value map"))

    if primary_count > 1:
        errors.append(Diagnostic(
            doc.line_no,
            f"A single vakya graph can have at most one 'kriya.primary' node (found {primary_count}; use '---' to separate multiple vakyas)",
        ))
    if doc.nodes and primary_count == 0:
        warnings.append(Diagnostic(doc.line_no, "Graph has no 'kriya.primary' node (verbless / fragment graph)"))

    connected: Set[str] = set()
    for e in doc.edges:
        src_node = node_map.get(e.source_id)
        tgt_node = node_map.get(e.target_id)
        if src_node is None:
            errors.append(Diagnostic(e.line_no, f"Edge references unknown source node '{e.source_id}'"))
        if tgt_node is None:
            errors.append(Diagnostic(e.line_no, f"Edge references unknown target node '{e.target_id}'"))
        if e.source_id and e.source_id == e.target_id:
            errors.append(Diagnostic(e.line_no, f"Self-loop edge '{e.source_id} -[{e.relation}]-> {e.target_id}' is forbidden"))

        is_ext = bool(EXT_REL_RE.match(e.relation))
        edge_schema = EDGE_SCHEMAS.get(e.relation)
        if edge_schema is None and not is_ext:
            errors.append(Diagnostic(
                e.line_no,
                f"Unknown edge relation '{e.relation}' (allowed built-ins: {', '.join(EDGE_SCHEMAS)}, or custom 'ext:<name>')",
            ))
        elif edge_schema is not None and src_node is not None and tgt_node is not None:
            if src_node.kind not in edge_schema["src"]:
                errors.append(Diagnostic(
                    e.line_no,
                    f"Edge '{e.relation}' forbids source '{src_node.id}' of kind '{src_node.kind}' (allowed sources: {', '.join(sorted(edge_schema['src']))})",
                ))
            if tgt_node.kind not in edge_schema["tgt"]:
                errors.append(Diagnostic(
                    e.line_no,
                    f"Edge '{e.relation}' forbids target '{tgt_node.id}' of kind '{tgt_node.kind}' (allowed targets: {', '.join(sorted(edge_schema['tgt']))})",
                ))

        for pk in e.props:
            if pk not in VALID_EDGE_PROPS:
                errors.append(Diagnostic(e.line_no, f"Unknown edge property '{pk}' (allowed: {', '.join(sorted(VALID_EDGE_PROPS))})"))
        edge_src = e.props.get("src", e.props.get("source"))
        if edge_src is not None and str(edge_src) not in VALID_EDGE_SOURCES:
            errors.append(Diagnostic(e.line_no, f"Invalid edge src '{edge_src}' (allowed: {', '.join(sorted(VALID_EDGE_SOURCES))})"))
        if "sub" in e.props and e.props["sub"] is not None:
            sub_val = str(e.props["sub"])
            allowed_subs = EDGE_SUB_SCHEMAS.get(e.relation)
            if not is_ext and allowed_subs is not None and sub_val not in allowed_subs:
                errors.append(Diagnostic(
                    e.line_no,
                    f"Invalid sub '{sub_val}' for relation '{e.relation}' (allowed: {', '.join(sorted(allowed_subs))})",
                ))
        if "meta" in e.props and not isinstance(e.props["meta"], dict):
            errors.append(Diagnostic(e.line_no, "Edge 'meta' must be a key-value map"))

        if src_node is not None and tgt_node is not None:
            connected.add(src_node.id)
            connected.add(tgt_node.id)

    if len(doc.nodes) > 1:
        for n in doc.nodes:
            if n.id not in connected:
                warnings.append(Diagnostic(n.line_no, f"Node '{n.id}' is disconnected (no edges)"))

    return errors, warnings


def validate_vkg(dsl_text: str) -> ValidationResult:
    docs, parse_errs = parse_vkg(dsl_text)
    all_errors = list(parse_errs)
    all_warnings: List[Diagnostic] = []
    if not docs and not all_errors:
        all_errors.append(Diagnostic(1, "Empty VakyaGraph DSL input"))
    for doc in docs:
        errs, warns = validate_doc(doc)
        all_errors.extend(errs)
        all_warnings.extend(warns)
    return ValidationResult(ok=len(all_errors) == 0, docs=docs, errors=all_errors, warnings=all_warnings)


# ============================================================================
# 6. SERIALIZER: VakyaGraphDoc(s) -> Canonical `.vkg` Text
# ============================================================================
def dump_doc(
    doc: VakyaGraphDoc,
    include_layout: bool = True,
    include_meta: bool = True,
    include_observed: bool = True,
) -> str:
    """Serialize a VakyaGraphDoc to `.ssl`. Set `include_observed=False` for pure semantic IR (no surface/vibhakti)."""
    lines: List[str] = [f"ssl: {doc.version if doc.version is not None else DSL_VERSION}"]

    meta_items = {k: v for k, v in (doc.meta or {}).items() if v is not None and v != ""}
    if not include_observed:
        meta_items.pop("text", None)
    if not include_meta:
        meta_items = {k: v for k, v in meta_items.items() if k in ("text", "script", "krtya_karta_vib")}
    if meta_items:
        lines.append("meta:")
        for k, v in meta_items.items():
            lines.append(f"  {_format_key(k)}: {_format_scalar(v)}")

    node_by_id = {n.id: n for n in doc.nodes}
    lines.append("nodes:")
    for n in doc.nodes:
        has_explicit_abhi = n.kind.startswith("kriya.") and any(
            e.source_id == n.id and e.props.get("abhihita") and not node_by_id.get(e.target_id, VakyaNode("", "")).props.get("virtual")
            for e in doc.edges
        )
        inline_props = {}
        node_meta = None
        for k, v in n.props.items():
            if v is None:
                continue
            if k == "meta":
                node_meta = v
                continue
            if k == "pos" and not include_layout:
                continue
            if k == "gloss" and not include_meta:
                continue
            if not include_observed:
                if k in ("surface", "norm", "vibhakti", "override") and n.kind != "avyaya":
                    continue
                if has_explicit_abhi and k in ("purusha", "vacana"):
                    continue
            inline_props[k] = v
        inline_str = ", ".join(f"{_format_key(k)}: {_format_scalar(v)}" for k, v in inline_props.items())
        lines.append(f"  {n.id}: {n.kind} {{ {inline_str} }}")
        if include_meta and isinstance(node_meta, dict) and node_meta:
            lines.append(f"    meta: {_format_scalar(node_meta)}")

    lines.append("edges:")
    for e in doc.edges:
        flags: List[str] = []
        if e.props.get("abhihita"):
            flags.append("@abhihita")
        if e.props.get("shared"):
            flags.append("@shared")
        src_val = e.props.get("src", e.props.get("source"))
        if src_val == "override":
            flags.append("@verified")

        out_props: Dict[str, Any] = {}
        if src_val and src_val != "override":
            out_props["src"] = src_val
        if e.props.get("sub"):
            out_props["sub"] = e.props["sub"]
        if include_meta:
            if e.props.get("sutra"):
                out_props["sutra"] = e.props["sutra"]
            if e.props.get("reason"):
                out_props["reason"] = e.props["reason"]
            if isinstance(e.props.get("meta"), dict) and e.props["meta"]:
                out_props["meta"] = e.props["meta"]
        flag_str = (" " + " ".join(flags)) if flags else ""
        prop_str = (
            " { " + ", ".join(f"{_format_key(k)}: {_format_scalar(v)}" for k, v in out_props.items()) + " }"
            if out_props else ""
        )
        lines.append(f"  - {e.source_id} -[{e.relation}{flag_str}]-> {e.target_id}{prop_str}")

    return "\n".join(lines) + "\n"


def dump_vkg(
    docs: Union[VakyaGraphDoc, Sequence[VakyaGraphDoc]],
    include_layout: bool = True,
    include_meta: bool = True,
    include_observed: bool = True,
) -> str:
    doc_list = [docs] if isinstance(docs, VakyaGraphDoc) else list(docs)
    return "\n---\n\n".join(
        dump_doc(d, include_layout=include_layout, include_meta=include_meta, include_observed=include_observed)
        for d in doc_list
    )


# ============================================================================
# 7. AI PIPELINE & FRONTEND ADAPTERS
# ============================================================================
def _infer_manifest_from_v7_cand(cand: dict, is_primary: bool) -> Tuple[str, str]:
    """Return (dsl_node_kind, manifest_mode) from a v7/vakya_sample candidate."""
    if cand.get("pada_kind") == "TINANTA" or cand.get("tinanta"):
        tin = cand.get("tinanta") or cand
        abhi = str(tin.get("abhihita_slot", "KARTA")).upper()
        mf = "tin_karmani" if abhi == "KARMA" else ("tin_bhave" if abhi == "BHAVA" else "tin_kartari")
        return ("kriya.primary" if is_primary else "kriya.sub"), mf

    sub = cand.get("subanta") or cand
    vritti = sub.get("vritti_flags") or {}
    krt = sub.get("kridanta_spec") or {}
    krt_raw = str(krt.get("krt_class") or krt.get("kridanta_class") or krt.get("pratyaya") or "").lower()
    krt_norm = {
        "ktva_lyap": ("lyap" if (krt.get("upasargas_slp1") or []) else "ktva"),
        "shatri": "shatr",
        "shanac": "shanach",
        "trin_nvul": "trch",
        "kritya_tavyat_aniyar_yat": "tavyat",
        "lyut_ghan_ktin": "lyut",
    }.get(krt_raw, krt_raw)

    if vritti.get("is_avyaya") or str(sub.get("pada_linga", "")).upper() == "AVY":
        if krt_norm in ("ktva", "lyap", "tumun"):
            return "kriya.sub", f"sub_{krt_norm}"
        return "avyaya", ""

    _stem_rudha = _strip_id_prefix(sub.get("pratipadika_id") or sub.get("stem_slp1") or "", "PRAT:")
    if _stem_rudha in ("hita", "ahita", "pavitra"):
        return "entity", ""

    if vritti.get("is_kridanta") or sub.get("kridanta_spec"):
        vib = int(sub.get("pada_vibhakti", 1) or 1)
        if krt_norm in ("ktva", "lyap", "tumun"):
            return "kriya.sub", f"sub_{krt_norm}"
        if vib == 7 and krt_norm in ("kta", "shatr", "shanach"):
            mf = "sati_kta_kartr" if krt_norm == "kta" else f"sati_{krt_norm}"
            return "kriya.sub", mf
        if is_primary and vib == 1:
            mf_map = {
                "ktavatu": "krt_ktavatu",
                "kta": "krt_kta",
                "tavyat": "krt_tavyat",
                "aniyar": "krt_aniyar",
                "lyut": "krt_lyut",
            }
            if krt_norm in mf_map:
                return "kriya.primary", mf_map[krt_norm]
        vish_map = {
            "shatr": "vish_shatr",
            "shanach": "vish_shanach",
            "trch": "vish_trch",
            "nvul": "vish_nvul",
            "kta": "krt_kta",
            "ktavatu": "krt_ktavatu",
        }
        if krt_norm in vish_map:
            return "kriya.visheshana", vish_map[krt_norm]

    return "entity", ""


def _strip_id_prefix(val: str, prefix: str) -> str:
    s = str(val or "")
    if s.startswith(prefix):
        s = s[len(prefix):]
    if prefix == "PRAT:" and ":" in s:
        s = s.split(":", 1)[0]
    return s


def _normalize_linga(raw: Any) -> str:
    s = str(raw or "m").lower()
    if s in ("m", "nitya_m", "masc"):
        return "m"
    if s in ("f", "nitya_f", "fem"):
        return "f"
    if s in ("n", "nitya_n", "neut"):
        return "n"
    if s in ("t", "tri"):
        return "t"
    return "m"


def from_v7_prediction(
    rec: dict,
    pred: dict,
    include_shared: bool = True,
    ai_model: str = "PaniniGraph-v7.5",
) -> VakyaGraphDoc:
    """Convert a PaniniGraphV7Runner (rec, pred) pair directly into a validated VakyaGraphDoc."""
    tokens = rec.get("tokens") or []
    sel_indices = pred.get("selected_cand_indices") or [0] * len(tokens)
    raw_edges = list(pred.get("dag_edges") if include_shared and "dag_edges" in pred else pred.get("edges", []))

    # Determine primary kriya token index (highest outgoing edges; tie-break to final finite Tinanta per Sanskrit clause order)
    out_counts: Dict[int, int] = {}
    for e in raw_edges:
        if isinstance(e["src"], int):
            out_counts[e["src"]] = out_counts.get(e["src"], 0) + 1

    virtual_nodes_raw = list(pred.get("virtual_nodes") or [])
    has_virtual_primary = any(str(vn.get("kind") or "") == "kriya.primary" for vn in virtual_nodes_raw)
    subclause_kriya_indices = set((pred.get("v7_meta") or {}).get("subclause_kriya_indices") or [])

    primary_idx: Optional[int] = None
    if not has_virtual_primary:
        for idx, tok in enumerate(tokens):
            if idx in subclause_kriya_indices:
                continue
            cands = tok.get("candidates") or []
            cand = cands[sel_indices[idx]] if idx < len(sel_indices) and sel_indices[idx] < len(cands) else (cands[0] if cands else {})
            if cand.get("pada_kind") == "TINANTA" or cand.get("tinanta"):
                if primary_idx is None or out_counts.get(idx, 0) >= out_counts.get(primary_idx, 0):
                    primary_idx = idx
        if primary_idx is None:
            for idx, tok in enumerate(tokens):
                if idx in subclause_kriya_indices:
                    continue
                cands = tok.get("candidates") or []
                cand = cands[sel_indices[idx]] if idx < len(sel_indices) and sel_indices[idx] < len(cands) else (cands[0] if cands else {})
                kind, _ = _infer_manifest_from_v7_cand(cand, is_primary=True)
                if kind == "kriya.primary":
                    primary_idx = idx
                    break

    nodes: List[VakyaNode] = []
    idx_to_nid: Dict[Any, str] = {}
    ki = vki = ei = ai = 1

    # v7.6 Gap 4 (Panini 2.3.65/2.3.66): Nominalized krt_lyut action nouns (paWanam, Bojanam, gamanam)
    # governing inner KARMA/KARTA arguments become `kriya.sub { manifest: krt_lyut, clause: sub }`!
    lyut_karaka_govs = {
        e["src"] for e in raw_edges
        if isinstance(e.get("src"), int)
        and str(e.get("label") or "").upper() in ("KARMA", "KARTA", "KARMA_2_3_65", "KARTA_2_3_65")
    }

    for idx, tok in enumerate(tokens):
        cands = tok.get("candidates") or []
        cand = cands[sel_indices[idx]] if idx < len(sel_indices) and sel_indices[idx] < len(cands) else (cands[0] if cands else {})
        kind, mf = _infer_manifest_from_v7_cand(cand, is_primary=(idx == primary_idx))
        if kind == "entity" and idx in lyut_karaka_govs:
            ks_ly = ((cand.get("subanta") or {}).get("kridanta_spec") or {})
            if ks_ly.get("kridanta_class") == "LYUT_GHAN_KTIN" and ks_ly.get("dhatu_id"):
                kind, mf = "kriya.sub", "krt_lyut"
                subclause_kriya_indices.add(idx)
        if idx in subclause_kriya_indices and kind == "kriya.visheshana":
            kind = "kriya.sub"
        if kind in ("kriya.primary", "kriya.sub"):
            nid = f"k{ki}"
            ki += 1
        elif kind == "kriya.visheshana":
            nid = f"vk{vki}"
            vki += 1
        elif kind == "avyaya":
            nid = f"a{ai}"
            ai += 1
        else:
            nid = f"e{ei}"
            ei += 1
        idx_to_nid[idx] = nid

        surf = tok.get("surface_slp1") or tok.get("surface") or nid
        props: Dict[str, Any] = {}
        if kind.startswith("kriya."):
            tin = cand.get("tinanta") or {}
            krt = (cand.get("subanta") or {}).get("kridanta_spec") or {}
            dhatu_id = _strip_id_prefix(tin.get("dhatu_id") or krt.get("dhatu_id") or "", "DHATU:")
            if dhatu_id:
                props["dhatu"] = dhatu_id
            root = tin.get("root_slp1") or krt.get("root_slp1") or surf
            if not dhatu_id or root:
                props["root"] = root
            upasargas = tin.get("upasargas_slp1") or krt.get("upasargas_slp1") or []
            if upasargas:
                norm_upas = ["ud" if u == "ut" else u for u in (upasargas if isinstance(upasargas, list) else [str(upasargas)])]
                props["prefix"] = "+".join(norm_upas)
            props["manifest"] = mf
            if kind == "kriya.sub" and idx in subclause_kriya_indices:
                props["clause"] = "sub"
            if mf.startswith("tin_") and kind != "kriya.visheshana":
                lak_raw = str(tin.get("lakara") or "Lat").upper()
                props["lakara"] = LAKARA_UPPER_TO_CANON.get(lak_raw, "Lat")
                if mf == "tin_kartari":
                    padi_raw = str(tin.get("padi") or "").upper()
                    if padi_raw in ("P", "PARASMAIPADA"):
                        props["pada"] = "Parasmaipada"
                    elif padi_raw in ("A", "ATMANEPADA"):
                        props["pada"] = "Atmanepada"
                pur = tin.get("purusha")
                if pur in (1, 2, 3):
                    # pipeline/panini_engine.py: 1=Prathama (saH), 2=Madhyama (tvam), 3=Uttama (aham)
                    pur_map = {1: "prathama", 2: "madhyama", 3: "uttama"}
                    props["purusha"] = pur_map[pur]
                vac = tin.get("vacana")
                if vac in (1, 2, 3):
                    props["vacana"] = IDX_TO_VACANA[vac - 1]
            sanadi = tin.get("sanadi_chain") or krt.get("sanadi_chain") or []
            if sanadi:
                props["sanadi"] = list(sanadi)
            props["surface"] = surf
        elif kind == "entity":
            sub = cand.get("subanta") or {}
            stem = _strip_id_prefix(sub.get("pratipadika_id") or sub.get("stem_slp1") or surf, "PRAT:")
            props["stem"] = stem or surf
            props["linga"] = _normalize_linga(sub.get("pada_linga") or sub.get("pratipadika_linga"))
            vac = sub.get("pada_vacana")
            if isinstance(vac, int) and 1 <= vac <= 3:
                props["vacana"] = IDX_TO_VACANA[vac - 1]
            vib = sub.get("pada_vibhakti")
            if isinstance(vib, int) and 1 <= vib <= 8:
                props["vibhakti"] = vib
            props["surface"] = surf
            ont = sub.get("ontology_classes")
            if ont:
                props["meta"] = {"ontology": list(ont)}
        else:
            props["surface"] = surf

        nodes.append(VakyaNode(id=nid, kind=kind, props=props))

    # Virtual nodes: v7.4 ISSUE-0004 virtual: arthapatti entities AND v7.5/v7.6 virtual kriyas (nitya_adhyahara / anushanga)!
    existing_ids = {n.id for n in nodes}
    for vn in virtual_nodes_raw:
        vkind = str(vn.get("kind") or "entity")
        if vkind in ("kriya.primary", "kriya.sub"):
            vid = str(vn.get("id") or f"k{ki}")
            if vid in existing_ids:
                vid = f"k{ki}"
            ki += 1
            while vid in existing_ids:
                vid = f"k{ki}"
                ki += 1
            existing_ids.add(vid)
            idx_to_nid[vn.get("id", vid)] = vid
            _v_vac_raw = str(vn.get("vacana") or "sg").lower()
            _v_vac_map = {"ekavacana": "sg", "dvivacana": "du", "bahuvacana": "pl", "1": "sg", "2": "du", "3": "pl"}
            vprops: Dict[str, Any] = {
                "dhatu": _strip_id_prefix(str(vn.get("dhatu") or "02.0060"), "DHATU:"),
                "root": str(vn.get("root") or "as"),
                "manifest": str(vn.get("manifest") or "tin_kartari"),
                "lakara": LAKARA_UPPER_TO_CANON.get(str(vn.get("lakara") or "Lat").upper(), "Lat"),
                "purusha": str(vn.get("purusha") or "prathama"),
                "vacana": _v_vac_map.get(_v_vac_raw, _v_vac_raw if _v_vac_raw in VACANA_TO_IDX else "sg"),
                "virtual": str(vn.get("virtual") or "nitya_adhyahara"),
            }
            if vn.get("prefix"):
                vprops["prefix"] = str(vn["prefix"])
            if vkind == "kriya.sub":
                vprops["clause"] = str(vn.get("clause") or "sub")
            if vn.get("gloss"):
                vprops["meta"] = {"gloss": str(vn["gloss"])}
            nodes.append(VakyaNode(id=vid, kind=vkind, props=vprops))
            continue

        vid = str(vn.get("id") or f"e_{vn.get('stem', 'jana')}")
        base_vid = vid
        suffix_n = 2
        while vid in existing_ids:
            vid = f"{base_vid}_{suffix_n}"
            suffix_n += 1
        existing_ids.add(vid)
        idx_to_nid[vn.get("id", vid)] = vid
        vprops = {
            "stem": str(vn.get("stem") or "jana"),
            "linga": _normalize_linga(vn.get("linga") or "m"),
            "virtual": str(vn.get("virtual") or "arthapatti"),
        }
        vac_v = vn.get("vacana")
        if isinstance(vac_v, int) and 1 <= vac_v <= 3:
            vprops["vacana"] = IDX_TO_VACANA[vac_v - 1]
        elif isinstance(vac_v, str) and vac_v:
            vprops["vacana"] = vac_v
        vib_v = vn.get("vibhakti")
        if isinstance(vib_v, int) and 1 <= vib_v <= 8:
            vprops["vibhakti"] = vib_v
        if vn.get("gloss"):
            vprops["meta"] = {"gloss": str(vn["gloss"])}
        nodes.append(VakyaNode(id=vid, kind="entity", props=vprops))

    node_by_id = {n.id: n for n in nodes}
    kind_by_id = {n.id: n.kind for n in nodes}
    edges: List[VakyaEdge] = []
    KARTARI_MODES = {"tin_kartari", "krt_ktavatu", "krt_kta_kartr", "sati_kta_kartr", "sati_shatr", "sati_shanach"}
    KARMANI_MODES = {"tin_karmani", "krt_kta", "krt_tavyat", "krt_aniyar", "sati_kta_karma"}

    for e in raw_edges:
        s_id = idx_to_nid.get(e["src"])
        t_id = idx_to_nid.get(e["dst"])
        if not s_id or not t_id or s_id == t_id:
            continue
        raw_lbl = str(e.get("label") or "").upper()
        if raw_lbl == "SAMANADHIKARANA_SHARED_ENTITY" and kind_by_id[s_id] == "kriya.visheshana" and kind_by_id[t_id] == "entity":
            rel = "samanadhikarana"
        else:
            rel = V7_LABEL_TO_DSL_REL.get(raw_lbl, f"ext:{raw_lbl.lower()}" if raw_lbl else "ext:rel")
        # Ensure emitted edge respects schema endpoint kinds (fallback to ext:<label> if v7 emits non-canonical direction)
        es = EDGE_SCHEMAS.get(rel)
        if es and (kind_by_id[s_id] not in es["src"] or kind_by_id[t_id] not in es["tgt"]):
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw_lbl.lower()).strip("_") or "rel"
            rel = f"ext:{slug}"
        eprops: Dict[str, Any] = {"src": "ai"}
        is_shared = bool(e.get("is_shared"))
        if is_shared:
            eprops["shared"] = True
        else:
            src_node = node_by_id.get(s_id)
            tgt_node = node_by_id.get(t_id)
            src_mf = str(src_node.props.get("manifest", "")) if src_node else ""
            tgt_vib = tgt_node.props.get("vibhakti") if tgt_node else None
            is_sati_src = src_mf.startswith("sati_")
            # v7.5 Paninian Fix: In Karmani passive of Dvikarmaka verbs (e.g. SizyeRa guruH praSnaM pfcCyate),
            # ONLY the V1 Karma (`guruH`) is @abhihita — NEVER the V2 Anukta Karma (`praSnam`) or VIDHEYA_KARMA!
            # Likewise in Kartari, ONLY V1 (or V7 for Sati-Saptami) Karta is @abhihita!
            abhi_vib_ok = (tgt_vib is None) or (tgt_vib == (7 if is_sati_src else 1))
            if (
                (rel == "karta" and src_mf in KARTARI_MODES and abhi_vib_ok)
                or (rel == "karma" and src_mf in KARMANI_MODES and abhi_vib_ok and raw_lbl != "VIDHEYA_KARMA")
                or rel == "samanadhikarana"
            ):
                eprops["abhihita"] = True
        if e.get("panini_rule"):
            eprops["sutra"] = str(e["panini_rule"])
        sub_auto = V7_LABEL_TO_DSL_SUB.get(raw_lbl)
        if sub_auto and sub_auto in EDGE_SUB_SCHEMAS.get(rel, set()):
            eprops["sub"] = sub_auto
        emeta: Dict[str, Any] = {}
        if raw_lbl in ("NIRDHARANA", "NIRDHARANA_SHASHTHI", "NIRDHARANA_SAPTAMI"):
            if "sutra" not in eprops:
                eprops["sutra"] = "2.3.41"
            tgt_node = node_by_id.get(t_id)
            tgt_vib = tgt_node.props.get("vibhakti") if tgt_node else None
            emeta["sub_relation"] = "nirdharana_saptami" if (raw_lbl == "NIRDHARANA_SAPTAMI" or tgt_vib == 7) else "nirdharana_shashthi"
        if e.get("rel_prob") is not None:
            emeta["prob"] = e["rel_prob"]
        if e.get("v7_score") is not None:
            emeta["v7_score"] = e["v7_score"]
        if raw_lbl and DSL_REL_TO_V7_LABEL.get(rel) != raw_lbl:
            emeta["v7_label"] = "NIRDHARANA_SHASHTHI" if (raw_lbl == "NIRDHARANA" and emeta.get("sub_relation") == "nirdharana_shashthi") else raw_lbl
        if emeta:
            eprops["meta"] = emeta
        edges.append(VakyaEdge(source_id=s_id, target_id=t_id, relation=rel, props=eprops))

    text_slp1 = rec.get("text_slp1") or " ".join(t.get("surface_slp1", "") for t in tokens).strip()
    meta: Dict[str, Any] = {"text": text_slp1, "script": "slp1"}
    if ai_model:
        meta["ai_model"] = ai_model
    if rec.get("meta", {}).get("sample_id"):
        meta["sample_id"] = rec["meta"]["sample_id"]
    if rec.get("meta", {}).get("sandhi_ops"):
        meta["sandhi_ops"] = list(rec["meta"]["sandhi_ops"])
    if pred.get("v7_meta"):
        meta["v7_meta"] = pred["v7_meta"]

    return VakyaGraphDoc(version=DSL_VERSION, meta=meta, nodes=nodes, edges=edges)


def from_vakya_sample(sample_rec: dict) -> VakyaGraphDoc:
    """Convert a `schemas/vakya_sample.schema.json` JSONL training/eval record into a VakyaGraphDoc."""
    tokens = sample_rec.get("tokens") or []
    gg = sample_rec.get("gold_graph") or {}
    tok_by_id = {t["token_id"]: (idx, t) for idx, t in enumerate(tokens)}
    gg_nodes = gg.get("nodes") or []
    primary_nid = (gg.get("vivaksha_dials") or {}).get("primary_kriya_node_id")

    # Build a synthetic prediction dict reusing from_v7_prediction's clean node/edge mapping
    sel_indices = [0] * len(tokens)
    node_id_to_tok_idx: Dict[str, int] = {}
    for gn in gg_nodes:
        tid = gn.get("token_id")
        if tid not in tok_by_id:
            continue
        tidx, tok = tok_by_id[tid]
        node_id_to_tok_idx[gn["node_id"]] = tidx
        scid = gn.get("selected_candidate_id")
        for ci, c in enumerate(tok.get("candidates") or []):
            if c.get("candidate_id") == scid:
                sel_indices[tidx] = ci
                break

    edges_v7 = []
    for ge in gg.get("edges") or []:
        s_idx = node_id_to_tok_idx.get(ge.get("src_node_id"))
        d_idx = node_id_to_tok_idx.get(ge.get("dst_node_id"))
        if s_idx is None or d_idx is None:
            continue
        edges_v7.append({
            "src": s_idx,
            "dst": d_idx,
            "label": ge.get("label", ""),
            "panini_rule": _strip_id_prefix(ge.get("sutra_id", ""), "SUTRA:"),
        })

    doc = from_v7_prediction(
        sample_rec,
        {"edges": edges_v7, "selected_cand_indices": sel_indices},
        include_shared=False,
        ai_model="",
    )
    if sample_rec.get("meta"):
        for k in ("sample_id", "source_group_id", "provenance_pillar", "register", "word_order_mode"):
            if sample_rec["meta"].get(k):
                doc.meta[k] = sample_rec["meta"][k]
    if primary_nid and primary_nid in node_id_to_tok_idx:
        doc.meta["primary_token_idx"] = node_id_to_tok_idx[primary_nid]
    return doc


def to_v7_record(doc: VakyaGraphDoc) -> dict:
    """Convert a VakyaGraphDoc into a v7-compatible dict (`tokens`, `gold_edges`, `meta`)."""
    id_to_idx = {n.id: i for i, n in enumerate(doc.nodes)}
    tokens: List[dict] = []
    for i, n in enumerate(doc.nodes):
        p = n.props
        surf = str(p.get("surface") or p.get("stem") or p.get("root") or n.id)
        if n.kind.startswith("kriya."):
            mf = str(p.get("manifest") or ("tin_kartari" if n.kind == "kriya.primary" else "sub_ktva"))
            dhatu_code = str(p.get("dhatu") or "01.0001")
            upasargas = [u for u in str(p.get("prefix") or "").split("+") if u]
            if mf.startswith("tin_"):
                abhi = "KARMA" if mf == "tin_karmani" else ("BHAVA" if mf == "tin_bhave" else "KARTA")
                pur_idx = PURUSHA_TO_IDX.get(str(p.get("purusha", "prathama")), 0)
                vac_idx = VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0)
                cand = {
                    "candidate_id": f"c_{i}_0",
                    "pada_kind": "TINANTA",
                    "tinanta": {
                        "dhatu_id": f"DHATU:{dhatu_code}",
                        "root_slp1": str(p.get("root") or surf),
                        "upasargas_slp1": upasargas,
                        "sanadi_chain": list(p.get("sanadi") or []),
                        "lakara": str(p.get("lakara") or "Lat").upper(),
                        "purusha": pur_idx + 1,  # prathama->1, madhyama->2, uttama->3 (panini_engine.py)
                        "vacana": vac_idx + 1,
                        "abhihita_slot": abhi,
                    },
                }
            else:
                krt_cls = mf.split("_", 1)[1] if "_" in mf else mf
                cand = {
                    "candidate_id": f"c_{i}_0",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": f"PRAT:{p.get('root') or surf}:1",
                        "vritti_flags": {
                            "is_avyaya": mf in ("sub_ktva", "sub_lyap", "sub_tumun"),
                            "is_kridanta": True,
                            "is_taddhitanta": False,
                            "is_samasta_pada": False,
                        },
                        "pada_linga": "AVY" if mf in ("sub_ktva", "sub_lyap", "sub_tumun") else "M",
                        "pada_vibhakti": 7 if mf.startswith("sati_") else (0 if mf.startswith("sub_") else 1),
                        "pada_vacana": 1,
                        "kridanta_spec": {
                            "dhatu_id": f"DHATU:{dhatu_code}",
                            "root_slp1": str(p.get("root") or surf),
                            "upasargas_slp1": upasargas,
                            "krt_class": krt_cls,
                        },
                    },
                }
        elif n.kind == "entity":
            stem = str(p.get("stem") or surf)
            linga = str(p.get("linga") or "m").upper()
            vac_idx = VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0)
            vib = int(p.get("vibhakti") or 1)
            ont = (p.get("meta") or {}).get("ontology", []) if isinstance(p.get("meta"), dict) else []
            cand = {
                "candidate_id": f"c_{i}_0",
                "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{stem}:1",
                    "vritti_flags": {
                        "is_avyaya": False,
                        "is_kridanta": False,
                        "is_taddhitanta": False,
                        "is_samasta_pada": False,
                    },
                    "pratipadika_linga": "TRI" if linga == "T" else linga,
                    "pada_linga": "M" if linga == "T" else linga,
                    "pada_vibhakti": vib,
                    "pada_vacana": vac_idx + 1,
                    "ontology_classes": list(ont),
                },
            }
        else:
            cand = {
                "candidate_id": f"c_{i}_0",
                "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{surf}:1",
                    "vritti_flags": {
                        "is_avyaya": True,
                        "is_kridanta": False,
                        "is_taddhitanta": False,
                        "is_samasta_pada": False,
                    },
                    "pratipadika_linga": "AVY",
                    "pada_linga": "AVY",
                    "pada_vibhakti": 0,
                    "pada_vacana": 0,
                    "ontology_classes": [],
                },
            }
        tokens.append({
            "token_id": n.id,
            "index": i,
            "surface_slp1": surf,
            "candidates": [cand],
        })

    gold_edges = []
    for e in doc.edges:
        if e.source_id not in id_to_idx or e.target_id not in id_to_idx:
            continue
        lbl = DSL_REL_TO_V7_LABEL.get(e.relation, e.relation.replace("ext:", "").upper())
        ge: Dict[str, Any] = {
            "src": id_to_idx[e.source_id],
            "dst": id_to_idx[e.target_id],
            "label": lbl,
            "is_abhihita": bool(e.props.get("abhihita")),
            "is_shared": bool(e.props.get("shared")),
        }
        if e.props.get("sutra"):
            ge["sutra"] = e.props["sutra"]
        gold_edges.append(ge)

    return {
        "meta": dict(doc.meta),
        "text_slp1": doc.meta.get("text") or " ".join(t["surface_slp1"] for t in tokens),
        "tokens": tokens,
        "gold_edges": gold_edges,
    }


def from_frontend_json(graph_dict: dict) -> VakyaGraphDoc:
    """Convert a `/vakya/` frontend graph JSON object into a VakyaGraphDoc."""
    primary_id = graph_dict.get("primaryKriyaId")
    meta: Dict[str, Any] = dict(graph_dict.get("_dslMeta") or {})
    if graph_dict.get("rawText"):
        meta["text"] = graph_dict["rawText"]
    if graph_dict.get("krtyaKartaVib") == 5:
        meta["krtya_karta_vib"] = 6

    nodes: List[VakyaNode] = []
    for n in graph_dict.get("nodes") or []:
        role = n.get("role", "entity")
        if role == "kriya":
            kr = n.get("kriyaRole", "sub")
            kind = "kriya.primary" if (n["id"] == primary_id or kr == "primary") else ("kriya.visheshana" if kr == "visheshana" else "kriya.sub")
        elif role == "avyaya":
            kind = "avyaya"
        else:
            kind = "entity"

        props: Dict[str, Any] = {}
        if kind.startswith("kriya."):
            dh = n.get("dhatu") or {}
            if dh.get("c"):
                props["dhatu"] = str(dh["c"])
            if dh.get("r"):
                props["root"] = str(dh["r"])
            if n.get("prefix"):
                props["prefix"] = str(n["prefix"])
            mf = n.get("manifestMode") or ("tin_kartari" if kind == "kriya.primary" else "sub_ktva")
            props["manifest"] = mf
            if mf.startswith("tin_") and kind != "kriya.visheshana":
                if n.get("lakara"):
                    props["lakara"] = n["lakara"]
                if n.get("padaFilter"):
                    props["pada"] = n["padaFilter"]
                if isinstance(n.get("purusha"), int) and 0 <= n["purusha"] < 3:
                    props["purusha"] = IDX_TO_PURUSHA[n["purusha"]]
                if isinstance(n.get("vacana"), int) and 0 <= n["vacana"] < 3:
                    props["vacana"] = IDX_TO_VACANA[n["vacana"]]
            if n.get("sanadiChain"):
                props["sanadi"] = list(n["sanadiChain"])
            if kind in ("kriya.primary", "kriya.sub") and n.get("isVirtual"):
                vm = VIRTUAL_ALIAS_TO_CANON.get(str(n.get("virtualMode") or ""))
                props["virtual"] = vm or "nitya_adhyahara"
            if kind == "kriya.sub":
                if n.get("isItiClause"):
                    props["clause"] = "iti"
                elif n.get("isSubClauseTinanta"):
                    props["clause"] = "sub"
            if n.get("surface"):
                props["surface"] = n["surface"]
        elif kind == "entity":
            cands = n.get("candidates") or []
            cidx = n.get("selectedCandidateIdx", 0)
            cand = cands[cidx] if 0 <= cidx < len(cands) else (cands[0] if cands else {})
            if cand.get("stem"):
                props["stem"] = cand["stem"]
            if cand.get("linga"):
                props["linga"] = cand["linga"]
            if isinstance(cand.get("vacana"), int) and 0 <= cand["vacana"] < 3:
                props["vacana"] = IDX_TO_VACANA[cand["vacana"]]
            if isinstance(cand.get("vibhakti"), int):
                props["vibhakti"] = cand["vibhakti"] + 1
            if n.get("isQuoted"):
                props["quoted"] = True
            if n.get("userOverriddenMorph"):
                props["override"] = True
            if n.get("isVirtual"):
                vm = VIRTUAL_ALIAS_TO_CANON.get(str(n.get("virtualMode") or ""))
                props["virtual"] = vm or "arthapatti"
            if n.get("surface"):
                props["surface"] = n["surface"]
        else:
            if n.get("surface"):
                props["surface"] = n["surface"]
            if n.get("avyayaGloss"):
                props["gloss"] = n["avyayaGloss"]

        if isinstance(n.get("x"), (int, float)) and isinstance(n.get("y"), (int, float)):
            props["pos"] = [round(n["x"]), round(n["y"])]
        if isinstance(n.get("_dslMeta"), dict) and n["_dslMeta"]:
            props["meta"] = dict(n["_dslMeta"])
        nodes.append(VakyaNode(id=str(n["id"]), kind=kind, props=props))

    edges: List[VakyaEdge] = []
    for e in graph_dict.get("edges") or []:
        eprops: Dict[str, Any] = {}
        if e.get("isAbhihita"):
            eprops["abhihita"] = True
        if e.get("isSecondaryDag"):
            eprops["shared"] = True
        if e.get("source"):
            eprops["src"] = e["source"]
        if e.get("subRelation"):
            eprops["sub"] = e["subRelation"]
        if e.get("sutra"):
            eprops["sutra"] = e["sutra"]
        if e.get("reason"):
            eprops["reason"] = e["reason"]
        if isinstance(e.get("_dslMeta"), dict) and e["_dslMeta"]:
            eprops["meta"] = dict(e["_dslMeta"])
        edges.append(VakyaEdge(str(e["sourceId"]), str(e["targetId"]), str(e["relation"]), eprops))

    return VakyaGraphDoc(version=DSL_VERSION, meta=meta, nodes=nodes, edges=edges)


def to_frontend_json(doc: VakyaGraphDoc) -> dict:
    """Convert a VakyaGraphDoc into a `/vakya/` frontend graph JSON dict."""
    primary_id = None
    nodes_out = []
    for n in doc.nodes:
        p = n.props
        base: Dict[str, Any] = {"id": n.id, "_dslId": n.id}
        if isinstance(p.get("meta"), dict):
            base["_dslMeta"] = dict(p["meta"])
        if isinstance(p.get("pos"), list) and len(p["pos"]) == 2:
            base["x"], base["y"] = p["pos"][0], p["pos"][1]

        if n.kind.startswith("kriya."):
            kr = "primary" if n.kind == "kriya.primary" else ("visheshana" if n.kind == "kriya.visheshana" else "sub")
            if kr == "primary":
                primary_id = n.id
            base.update({
                "role": "kriya",
                "kriyaRole": kr,
                "surface": p.get("surface") or p.get("root") or n.id,
                "norm": p.get("norm") or p.get("surface") or p.get("root") or n.id,
                "manifestMode": p.get("manifest") or ("tin_kartari" if kr == "primary" else "sub_ktva"),
                "dhatu": {"c": p.get("dhatu", ""), "r": p.get("root", "")},
                "lakara": p.get("lakara", "Lat"),
                "prefix": p.get("prefix", ""),
                "padaFilter": p.get("pada", ""),
                "purusha": PURUSHA_TO_IDX.get(str(p.get("purusha", "prathama")), 0),
                "vacana": VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0),
                "sanadiChain": list(p.get("sanadi") or []),
                "isVirtual": bool(p.get("virtual")),
                "virtualMode": VIRTUAL_ALIAS_TO_CANON.get(str(p.get("virtual")), "nitya_adhyahara") if p.get("virtual") else None,
                "isItiClause": p.get("clause") == "iti",
                "isSubClauseTinanta": p.get("clause") == "sub",
                "candidates": [],
                "selectedCandidateIdx": 0,
            })
        elif n.kind == "entity":
            surf = p.get("surface") or p.get("stem") or n.id
            cand = {
                "stem": p.get("stem") or surf,
                "linga": p.get("linga") or "m",
                "vacana": VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0),
                "vibhakti": int(p.get("vibhakti", 1)) - 1,
                "verified": True,
                "source": "dsl",
            }
            base.update({
                "role": "entity",
                "surface": surf,
                "norm": p.get("norm") or surf,
                "isQuoted": bool(p.get("quoted")),
                "isVirtual": bool(p.get("virtual")),
                "virtualMode": VIRTUAL_ALIAS_TO_CANON.get(str(p.get("virtual")), "arthapatti") if p.get("virtual") else None,
                "userOverriddenMorph": bool(p.get("override", True)),
                "candidates": [cand],
                "selectedCandidateIdx": 0,
            })
        else:
            surf = p.get("surface") or p.get("norm") or n.id
            base.update({
                "role": "avyaya",
                "surface": surf,
                "norm": p.get("norm") or surf,
                "avyayaGloss": p.get("gloss", "avyaya"),
                "candidates": [],
                "selectedCandidateIdx": 0,
            })
        nodes_out.append(base)

    edges_out = []
    for idx, e in enumerate(doc.edges):
        ep = e.props
        eo: Dict[str, Any] = {
            "id": f"e_dsl_{idx}",
            "sourceId": e.source_id,
            "targetId": e.target_id,
            "relation": e.relation,
            "isAbhihita": bool(ep.get("abhihita")),
            "isSecondaryDag": bool(ep.get("shared")),
            "source": ep.get("src", ep.get("source", "override")),
            "subRelation": ep.get("sub"),
            "reason": ep.get("reason", f"DSL: {e.relation}"),
        }
        if ep.get("sutra"):
            eo["sutra"] = ep["sutra"]
        if isinstance(ep.get("meta"), dict):
            eo["_dslMeta"] = dict(ep["meta"])
        edges_out.append(eo)

    reserved = {"text", "script", "krtya_karta_vib"}
    custom_meta = {k: v for k, v in (doc.meta or {}).items() if k not in reserved}
    out: Dict[str, Any] = {
        "rawText": doc.meta.get("text", ""),
        "primaryKriyaId": primary_id,
        "krtyaKartaVib": 5 if doc.meta.get("krtya_karta_vib") == 6 else 2,
        "nodes": nodes_out,
        "edges": edges_out,
    }
    if custom_meta:
        out["_dslMeta"] = custom_meta
    return out


# ============================================================================
# 8. CLI
# ============================================================================
def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sanskrit Specific Language (.ssl / vkg/1) validator, formatter & AI JSONL converter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate one or more .ssl (or .vkg) files")
    p_val.add_argument("files", nargs="+", type=Path)

    p_fmt = sub.add_parser("fmt", help="Canonicalize/format a .ssl file to stdout")
    p_fmt.add_argument("file", type=Path)
    p_fmt.add_argument("--semantic", action="store_true", help="Strip observed surface/vibhakti to emit pure semantic IR")
    p_fmt.add_argument("--no-layout", action="store_true")
    p_fmt.add_argument("--no-meta", action="store_true")

    p_fj = sub.add_parser("from-jsonl", help="Convert vakya_sample JSONL into a multi-doc .ssl stream")
    p_fj.add_argument("jsonl", type=Path)
    p_fj.add_argument("-o", "--output", type=Path, default=None)
    p_fj.add_argument("--limit", type=int, default=0)

    p_tj = sub.add_parser("to-jsonl", help="Convert a .ssl file into v7 JSONL records")
    p_tj.add_argument("vkg", type=Path)
    p_tj.add_argument("-o", "--output", type=Path, default=None)

    args = ap.parse_args(argv)

    if args.cmd == "validate":
        exit_code = 0
        for fp in args.files:
            res = validate_vkg(fp.read_text(encoding="utf-8"))
            if res.ok:
                n_nodes = sum(len(d.nodes) for d in res.docs)
                n_edges = sum(len(d.edges) for d in res.docs)
                print(f"OK   {fp} ({len(res.docs)} vakya, {n_nodes} nodes, {n_edges} edges, {len(res.warnings)} warnings)")
                for w in res.warnings:
                    print(f"  WARN {w}")
            else:
                exit_code = 1
                print(f"FAIL {fp} ({len(res.errors)} errors)")
                for err in res.errors:
                    print(f"  ERR  {err}")
        return exit_code

    if args.cmd == "fmt":
        res = validate_vkg(args.file.read_text(encoding="utf-8"))
        if not res.ok:
            for err in res.errors:
                print(f"ERR {err}", file=sys.stderr)
            return 1
        sys.stdout.write(dump_vkg(
            res.docs,
            include_layout=not args.no_layout,
            include_meta=not args.no_meta,
            include_observed=not args.semantic,
        ))
        return 0

    if args.cmd == "from-jsonl":
        docs: List[VakyaGraphDoc] = []
        with args.jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                docs.append(from_vakya_sample(rec) if "gold_graph" in rec else from_v7_prediction(rec, rec))
                if args.limit and len(docs) >= args.limit:
                    break
        out_txt = dump_vkg(docs)
        if args.output:
            args.output.write_text(out_txt, encoding="utf-8")
        else:
            sys.stdout.write(out_txt)
        return 0

    if args.cmd == "to-jsonl":
        res = validate_vkg(args.vkg.read_text(encoding="utf-8"))
        if not res.ok:
            for err in res.errors:
                print(f"ERR {err}", file=sys.stderr)
            return 1
        lines = [json.dumps(to_v7_record(d), ensure_ascii=False) for d in res.docs]
        out_txt = "\n".join(lines) + ("\n" if lines else "")
        if args.output:
            args.output.write_text(out_txt, encoding="utf-8")
        else:
            sys.stdout.write(out_txt)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
