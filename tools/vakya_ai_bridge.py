#!/usr/bin/env python3
"""
tools/vakya_ai_bridge.py — Bidirectional Python Vidyut + Multi-Model AI <-> VakyaGraph DSL (vkg/1) Bridge
=========================================================================================================
Full cross-team communication system uniting:
  1. Native Rust Python `vidyut` (vidyut.prakriya + vidyut.lipi + optional vidyut.kosha)
     — portable across Linux GPU servers (with full Kosha) AND dev laptops/macOS (without Kosha!)
  2. `PaniniGraphV7Runner` (v7.2 / v7.1 / v7.0 ONNX — Head 1 Yogyata, Head 2 Samarthya,
     Head 3 Sub-Clause Reranker, Stage 5 Shared-Akanksha DAG & Adhyahara)
  3. Optional `PaniniGraphPipeline` (v6.0 Main + Samasa ONNX compound analyzer)
  4. Schema-validated `VakyaGraph DSL (vkg/1)` (`tools/vakyagraph_dsl.py`)
     — 100% compatible with `/vakya/` Web Studio's Graph DSL Import/Export modal!
  5. Reverse Paninian Recompiler (`recompile_doc` / `recompile_vkg`)
     — synthesizes Sanskrit sentences from any `.vkg` via Rust `vidyut.prakriya` with sutra traceability.

Quick CLI examples:
  python3 tools/vakya_ai_bridge.py parse "रामः वनं गत्वा रावणं हत्वा सीताम् आनयति ।" --recompile
  python3 tools/vakya_ai_bridge.py parse "bAlakaH BojanaM kftvA pAWaM paWati ." --script slp1 -o out.vkg
  python3 tools/vakya_ai_bridge.py recompile out.vkg --trace
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "pipeline"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vidyut import lipi as vlipi  # type: ignore
from vidyut import prakriya as vprak  # type: ignore

from vakyagraph_dsl import (  # noqa: E402
    DSL_VERSION,
    IDX_TO_PURUSHA,
    IDX_TO_VACANA,
    PURUSHA_TO_IDX,
    VACANA_TO_IDX,
    ValidationResult,
    VakyaEdge,
    VakyaGraphDoc,
    VakyaNode,
    dump_vkg,
    from_v7_prediction,
    validate_vkg,
)

# ============================================================================
# 1. VIDYUT ENUM MAPS & SCRIPT CONVERSION
# ============================================================================
GANA_NUM_TO_ENUM = {
    1: vprak.Gana.Bhvadi,
    2: vprak.Gana.Adadi,
    3: vprak.Gana.Juhotyadi,
    4: vprak.Gana.Divadi,
    5: vprak.Gana.Svadi,
    6: vprak.Gana.Tudadi,
    7: vprak.Gana.Rudhadi,
    8: vprak.Gana.Tanadi,
    9: vprak.Gana.Kryadi,
    10: vprak.Gana.Curadi,
}

LAKARA_TO_ENUM = {
    "Lat": vprak.Lakara.Lat, "LAT": vprak.Lakara.Lat,
    "Lit": vprak.Lakara.Lit, "LIT": vprak.Lakara.Lit,
    "Lut": vprak.Lakara.Lut, "LUT": vprak.Lakara.Lut,
    "Lrt": vprak.Lakara.Lrt, "LRT": vprak.Lakara.Lrt,
    "Lot": vprak.Lakara.Lot, "LOT": vprak.Lakara.Lot,
    "Lan": vprak.Lakara.Lan, "LAN": vprak.Lakara.Lan,
    "VidhiLin": vprak.Lakara.VidhiLin, "VIDHILIN": vprak.Lakara.VidhiLin,
    "AshirLin": vprak.Lakara.AshirLin, "ASHIRLIN": vprak.Lakara.AshirLin,
    "Lun": vprak.Lakara.Lun, "LUN": vprak.Lakara.Lun,
    "Lrn": vprak.Lakara.Lrn, "LRN": vprak.Lakara.Lrn,
}

LINGA_TO_ENUM = {
    "m": vprak.Linga.Pum, "M": vprak.Linga.Pum,
    "f": vprak.Linga.Stri, "F": vprak.Linga.Stri,
    "n": vprak.Linga.Napumsaka, "N": vprak.Linga.Napumsaka,
    "t": vprak.Linga.Pum, "T": vprak.Linga.Pum,
}

VIB_INT_TO_ENUM = {
    1: vprak.Vibhakti.Prathama,
    2: vprak.Vibhakti.Dvitiya,
    3: vprak.Vibhakti.Trtiya,
    4: vprak.Vibhakti.Caturthi,
    5: vprak.Vibhakti.Panchami,
    6: vprak.Vibhakti.Sasthi,
    7: vprak.Vibhakti.Saptami,
    8: vprak.Vibhakti.Sambodhana,
}

VAC_INT_TO_ENUM = {
    1: vprak.Vacana.Eka,
    2: vprak.Vacana.Dvi,
    3: vprak.Vacana.Bahu,
}

PUR_INT_TO_ENUM = {
    1: vprak.Purusha.Prathama,
    2: vprak.Purusha.Madhyama,
    3: vprak.Purusha.Uttama,
}

SANADI_TO_ENUM = {
    "nic": vprak.Sanadi.Ric,
    "Ric": vprak.Sanadi.Ric,
    "san": vprak.Sanadi.san,
    "yan": vprak.Sanadi.yaN,
    "yaN": vprak.Sanadi.yaN,
    "yanluk": vprak.Sanadi.yaNluk,
    "kyac": vprak.Sanadi.kyac,
    "kyan": vprak.Sanadi.kyaN,
    "kyaN": vprak.Sanadi.kyaN,
    "kamyac": vprak.Sanadi.kAmyac,
    "kAmyac": vprak.Sanadi.kAmyac,
}

MANIFEST_TO_KRT_ENUM = {
    "krt_ktavatu": vprak.Krt.ktavatu,
    "krt_kta": vprak.Krt.kta,
    "krt_kta_kartr": vprak.Krt.kta,
    "krt_tavyat": vprak.Krt.tavyat,
    "krt_aniyar": vprak.Krt.anIyar,
    "krt_lyut": vprak.Krt.lyuw,
    "sub_ktva": vprak.Krt.ktvA,
    "sub_lyap": vprak.Krt.ktvA,  # 7.1.37: vidyut derives lyap automatically from ktvA + upasarga!
    "sub_tumun": vprak.Krt.tumun,
    "sati_kta_kartr": vprak.Krt.kta,
    "sati_kta_karma": vprak.Krt.kta,
    "sati_shatr": vprak.Krt.Satf,
    "sati_shanach": vprak.Krt.SAnac,
    "vish_shatr": vprak.Krt.Satf,
    "vish_shanach": vprak.Krt.SAnac,
    "vish_trch": vprak.Krt.tfc,
    "vish_nvul": vprak.Krt.Rvul,
}

COMMON_AVYAYAS: Dict[str, str] = {
    "na": "negation", "mA": "prohibition", "hi": "indeed", "ca": "and", "vA": "or",
    "aTavA": "or", "iti": "quotative", "eva": "only/indeed", "api": "also/even",
    "tu": "but", "kintu": "but", "parantu": "but", "yadi": "if", "tarhi": "then",
    "yadA": "when", "tadA": "then", "yatra": "where", "tatra": "there", "atra": "here",
    "kutra": "where?", "sarvatra": "everywhere", "kadA": "when?", "sadA": "always",
    "kadAcana": "ever/at any time", "kadAcid": "sometimes", "sarvaTA": "in every way",
    "aDunA": "now", "adya": "today", "SvaH": "tomorrow", "hyaH": "yesterday",
    "saha": "with (upapada V3)", "sArDam": "with", "sAkam": "with", "samam": "with",
    "vinA": "without", "namaH": "salutation (upapada V4)", "svasti": "blessing",
    "alam": "enough", "aBitaH": "around", "paritaH": "around", "prati": "towards",
    "BUyaH": "again", "punaH": "again", "SIram": "quickly", "SIGram": "quickly",
    "SanEH": "slowly", "uccEH": "loudly", "tUzRIm": "silently", "nIcEH": "lowly",
    "kila": "indeed", "Kalu": "indeed", "nanu": "surely", "nu": "interrogative/doubt (1.4.57)", "aho": "oh", "nUnam": "surely",
    "kutaH": "whence?", "ataH": "therefore", "tataH": "thence", "yataH": "whence",
    "sarvadA": "always", "sAmpratam": "now/at present", "evam": "thus", "samyak": "properly", "yaTA": "as", "taTA": "so",
}

# High-frequency pronouns + 8.1.20-23 enclitics (mA, me, tvA, te, naH, vaH)
PRONOUN_TABLE: Dict[str, List[Tuple[str, str, int, int]]] = {
    "aham": [("asmad", "m", 1, 1)], "mAm": [("asmad", "m", 2, 1)], "mayA": [("asmad", "m", 3, 1)],
    "mahyam": [("asmad", "m", 4, 1)], "mat": [("asmad", "m", 5, 1)], "mama": [("asmad", "m", 6, 1)],
    "mayi": [("asmad", "m", 7, 1)], "vayam": [("asmad", "m", 1, 3)], "asmAn": [("asmad", "m", 2, 3)],
    "asmABiH": [("asmad", "m", 3, 3)], "asmAkam": [("asmad", "m", 6, 3)],
    "mA": [("asmad", "m", 2, 1)],
    "me": [("asmad", "m", 4, 1), ("asmad", "m", 6, 1)],
    "naH": [("asmad", "m", 2, 3), ("asmad", "m", 4, 3), ("asmad", "m", 6, 3)],
    "tvam": [("yuzmad", "m", 1, 1)], "tvAm": [("yuzmad", "m", 2, 1)], "tvayA": [("yuzmad", "m", 3, 1)],
    "tuByam": [("yuzmad", "m", 4, 1)], "tava": [("yuzmad", "m", 6, 1)], "tvayi": [("yuzmad", "m", 7, 1)],
    "yUyam": [("yuzmad", "m", 1, 3)], "yuzmAkam": [("yuzmad", "m", 6, 3)],
    "tvA": [("yuzmad", "m", 2, 1)],
    "vaH": [("yuzmad", "m", 2, 3), ("yuzmad", "m", 4, 3), ("yuzmad", "m", 6, 3)],
    "saH": [("tad", "m", 1, 1)], "sa": [("tad", "m", 1, 1)], "tam": [("tad", "m", 2, 1)],
    "tena": [("tad", "m", 3, 1)], "tasmE": [("tad", "m", 4, 1)], "tasmAt": [("tad", "m", 5, 1)],
    "tasya": [("tad", "m", 6, 1)], "tasmin": [("tad", "m", 7, 1)],
    "sA": [("tad", "f", 1, 1)], "tAm": [("tad", "f", 2, 1)], "tayA": [("tad", "f", 3, 1)],
    "tasyAH": [("tad", "f", 6, 1)], "tat": [("tad", "n", 1, 1), ("tad", "n", 2, 1)],
    "te": [("tad", "m", 1, 3), ("yuzmad", "m", 4, 1), ("yuzmad", "m", 6, 1), ("tad", "f", 1, 2)],
    "tAn": [("tad", "m", 2, 3)], "tEH": [("tad", "m", 3, 3)],
    "tezAm": [("tad", "m", 6, 3)],
    "ayam": [("idam", "m", 1, 1)], "iyam": [("idam", "f", 1, 1)], "idam": [("idam", "n", 1, 1), ("idam", "n", 2, 1)],
    "imam": [("idam", "m", 2, 1)], "imAm": [("idam", "f", 2, 1)], "anena": [("idam", "m", 3, 1), ("idam", "n", 3, 1)],
    "anayA": [("idam", "f", 3, 1)], "asmE": [("idam", "m", 4, 1), ("idam", "n", 4, 1)],
    "asmAt": [("idam", "m", 5, 1), ("idam", "n", 5, 1)], "asya": [("idam", "m", 6, 1), ("idam", "n", 6, 1)],
    "asmin": [("idam", "m", 7, 1), ("idam", "n", 7, 1)], "asyAm": [("idam", "f", 7, 1)],
    "ezAm": [("idam", "m", 6, 3), ("idam", "n", 6, 3)], "ezu": [("idam", "m", 7, 3), ("idam", "n", 7, 3)],
    "kaH": [("kim", "m", 1, 1)], "kA": [("kim", "f", 1, 1)], "kim": [("kim", "n", 1, 1), ("kim", "n", 2, 1)],
    "kam": [("kim", "m", 2, 1)], "kena": [("kim", "m", 3, 1)], "kasya": [("kim", "m", 6, 1)],
    "yaH": [("yad", "m", 1, 1)], "yA": [("yad", "f", 1, 1)], "yat": [("yad", "n", 1, 1), ("yad", "n", 2, 1)],
}

UPASARGA_LIST_SLP1: List[str] = [
    "samA", "upA", "prati", "pari", "aBi", "aDi", "ati", "anu", "apa", "ava",
    "upa", "nir", "nis", "dur", "dus", "sam", "pra", "parA", "vi", "ni", "ud", "ut", "su", "api", "A",
]

# Common subanta endings for portable Vidyut-verified stem recovery when Kosha binary is absent
PORTABLE_SUBANTA_PATTERNS: List[Tuple[str, str, str, int, int]] = [
    # (suffix, stem_replace, linga, vibhakti, vacana)
    ("AByAm", "a", "m", 3, 2), ("AByAm", "a", "m", 4, 2), ("AByAm", "a", "m", 5, 2),
    ("eByaH", "a", "m", 4, 3), ("eByaH", "a", "m", 5, 3), ("eByaH", "a", "n", 4, 3), ("eByaH", "a", "n", 5, 3),
    ("AnAm", "a", "m", 6, 3), ("AnAm", "a", "n", 6, 3), ("ARAm", "a", "m", 6, 3), ("ARAm", "a", "n", 6, 3),
    ("InAm", "i", "m", 6, 3), ("InAm", "i", "f", 6, 3), ("IRAm", "i", "m", 6, 3),
    ("UnAm", "u", "m", 6, 3), ("UnAm", "u", "n", 6, 3), ("URAm", "u", "m", 6, 3),
    ("fRAm", "f", "m", 6, 3), ("fRAm", "f", "f", 6, 3),
    ("ezu", "a", "m", 7, 3), ("ezu", "a", "n", 7, 3),
    ("izu", "i", "m", 7, 3), ("izu", "i", "f", 7, 3), ("uzu", "u", "m", 7, 3), ("Asu", "A", "f", 7, 3),
    ("ena", "a", "m", 3, 1), ("eRa", "a", "m", 3, 1), ("ena", "a", "n", 3, 1), ("eRa", "a", "n", 3, 1),
    ("Aya", "a", "m", 4, 1), ("Aya", "a", "n", 4, 1),
    ("At", "a", "m", 5, 1), ("At", "a", "n", 5, 1),
    ("asya", "a", "m", 6, 1), ("asya", "a", "n", 6, 1),
    ("e", "a", "m", 7, 1), ("e", "a", "n", 7, 1),
    ("vAn", "vas", "m", 1, 1), ("vAn", "vat", "m", 1, 1), ("mAn", "mat", "m", 1, 1),
    ("AH", "a", "m", 1, 3), ("An", "a", "m", 2, 3), ("EH", "a", "m", 3, 3),
    ("aH", "a", "m", 1, 1), ("am", "a", "m", 2, 1), ("am", "a", "n", 1, 1), ("am", "a", "n", 2, 1),
    ("Ani", "a", "n", 1, 3), ("Ani", "a", "n", 2, 3),
    ("ayA", "A", "f", 3, 1), ("AyE", "A", "f", 4, 1), ("AyAH", "A", "f", 5, 1), ("AyAH", "A", "f", 6, 1),
    ("AyAm", "A", "f", 7, 1), ("Am", "A", "f", 2, 1), ("A", "A", "f", 1, 1), ("ABiH", "A", "f", 3, 3),
    ("In", "i", "m", 2, 3), ("iH", "i", "m", 1, 1), ("im", "i", "m", 2, 1), ("inA", "i", "m", 3, 1),
    ("aye", "i", "m", 4, 1), ("eH", "i", "m", 5, 1), ("eH", "i", "m", 6, 1), ("eH", "i", "f", 5, 1), ("eH", "i", "f", 6, 1),
    ("O", "u", "m", 7, 1), ("O", "u", "f", 7, 1), ("O", "i", "m", 7, 1),
    ("RA", "i", "n", 3, 1), ("nA", "i", "n", 3, 1), ("zRA", "zi", "n", 3, 1),
    ("uH", "u", "m", 1, 1), ("um", "u", "m", 2, 1), ("unA", "u", "m", 3, 1), ("ave", "u", "m", 4, 1),
    ("oH", "u", "m", 5, 1), ("oH", "u", "m", 6, 1),
    ("uH", "f", "m", 5, 1), ("uH", "f", "m", 6, 1), ("uH", "f", "f", 5, 1), ("uH", "f", "f", 6, 1),
    ("yAH", "I", "f", 5, 1), ("yAH", "I", "f", 6, 1), ("yAm", "I", "f", 7, 1), ("Im", "I", "f", 2, 1), ("I", "I", "f", 1, 1),
    ("I", "in", "m", 1, 1), ("inam", "in", "m", 2, 1), ("inA", "in", "m", 3, 1),
    ("jYaH", "jan", "m", 5, 1), ("jYaH", "jan", "m", 6, 1), ("jYAm", "jan", "m", 6, 3),
    ("aH", "an", "m", 5, 1), ("aH", "an", "m", 6, 1), ("A", "an", "m", 1, 1),
    ("aH", "as", "n", 1, 1), ("aH", "as", "n", 2, 1),
    ("Am", "", "m", 6, 3), ("Am", "", "f", 6, 3),
]

# Native grammatical gender grounding (Kosha-verified; used in both server & portable modes!)
PORTABLE_NATIVE_LINGA: Dict[str, str] = {
    # Neuter (N) — includes Panini 2.4.17 Samahara Dvandva yogakzema!
    "muKa": "n", "sasya": "n", "paritrARa": "n", "yuga": "n", "kAvya": "n", "vacana": "n",
    "gIta": "n", "Dana": "n", "suKa": "n", "duHKa": "n", "akzi": "n", "nagara": "n",
    "vana": "n", "gfha": "n", "pustaka": "n", "vastra": "n", "jala": "n", "Bojana": "n",
    "Pala": "n", "puzpa": "n", "patra": "n", "SAstra": "n", "vAkya": "n", "rAjya": "n",
    "tIrTa": "n", "kzetra": "n", "mitra": "n", "OzaDa": "n", "Arogya": "n", "rakzaRa": "n",
    "pAlana": "n", "dAna": "n", "kArya": "n", "satya": "n", "anfta": "n", "Baya": "n", "anna": "n",
    "utpala": "n", "kamala": "n", "padma": "n", "SarIra": "n", "SaraRa": "n", "karman": "n",
    "sADana": "n", "DarmasADana": "n", "jYAna": "n", "amfta": "n", "yogakzema": "n",
    "Darmakzetra": "n", "kurukzetra": "n", "cAritra": "n", "liNga": "n", "vayas": "n",
    "pUjAsTAna": "n", "paWana": "n", "karaRa": "n", "darSana": "n", "netra": "n",
    "nayana": "n", "locana": "n", "ambara": "n", "vrata": "n", "yaSas": "n", "bala": "n",
    "manas": "n", "cetas": "n", "asat": "n", "sat": "n", "sarvaBUta": "n", "BUta": "n",
    # Masculine (M)
    "vinaya": "m", "vinASa": "m", "meGa": "m", "sADu": "m", "duzkft": "m", "siMha": "m",
    "mfga": "m", "pAda": "m", "hasta": "m", "grAma": "m", "granTa": "m", "Darma": "m",
    "arTa": "m", "kAma": "m", "mokza": "m", "santoza": "m", "kAla": "m", "mArga": "m",
    "ASrama": "m", "vfkza": "m", "parvata": "m", "sAgara": "m", "samudra": "m", "rAjan": "m",
    "guru": "m", "kavi": "m", "muni": "m", "jana": "m", "vAgvid": "m", "SiSu": "m",
    "putra": "m", "gAyaka": "m", "Bikzuka": "m", "devadatta": "m", "kAlidAsa": "m",
    "alasa": "m", "avidya": "m", "supta": "m", "pAWa": "m", "yajYa": "m", "daRqa": "m",
    "pitf": "m", "BrAtf": "m", "jAmAtf": "m", "kartf": "m", "dAtf": "m", "netf": "m",
    "praSna": "m", "yoDa": "m", "guRa": "m", "aDikAra": "m", "deSa": "m", "sarvaDarma": "m",
    "saYjaya": "m", "saMjaya": "m", "Atman": "m", "bAhu": "m", "pARi": "m", "kaRWa": "m",
    "racayitf": "m", "bAlaka": "m", "nfpa": "m", "Sizya": "m",
    # Feminine (F)
    "vidyA": "f", "pAtratA": "f", "saBA": "f", "nadI": "f", "devI": "f", "sItA": "f",
    "kanyA": "f", "mAlA": "f", "kaTA": "f", "pUjA": "f", "sevA": "f", "dayA": "f",
    "kfpA": "f", "kzuDA": "f", "prajA": "f", "latA": "f", "gaNgA": "f", "ayoDyA": "f",
    "mAtf": "f", "duhitf": "f", "svasf": "f", "bAlikA": "f",
}

_BRIDGE_UPAPADA_KVIP_STEMS = {
    "vAgvid", "vedavid", "Darmavid", "tattvavid", "sarvavid", "SAstravid",
    "nyAyavid", "brahmavid", "Atmavid", "yogavid", "kalAvid", "kAlavid",
    "duzkft", "sukft", "pApakft", "puRyakft", "satyakft", "Darmakft",
    "sarvajYa", "DarmajYa", "vedajYa", "kftajYa", "tattvajYa", "SAstrajYa", "lokajYa",
    "vidvas",
}
_BRIDGE_UPAPADA_KVIP_EXCLUSIONS = {
    "yajYa", "mahAyajYa", "devayajYa", "pitfyajYa", "brahmayajYa", "BUtayajYa",
    "aSvameDayajYa", "vidyA", "prajYA", "saMjYA", "AjYA", "pratijYA",
}


def _is_upapada_kvip_qualifier_stem(stem: str) -> bool:
    """Delegates to v7_node_featurizer when available, with identical standalone fallback."""
    try:
        from v7_node_featurizer import is_upapada_kvip_qualifier_stem  # type: ignore
        return bool(is_upapada_kvip_qualifier_stem(stem))
    except Exception:
        st = (stem or "").strip()
        if not st or st in _BRIDGE_UPAPADA_KVIP_EXCLUSIONS:
            return False
        if st in _BRIDGE_UPAPADA_KVIP_STEMS:
            return True
        return len(st) >= 5 and st.endswith(("vid", "kft", "jYa")) and not st.endswith("yajYa")


# L0 Tokenization: Panini 8.3.36 (vA Sari) / 8.3.37 (kupvoH) Auto-Samasa Collapse tables
INTERNAL_VISARGA_SAMASA_PREFIXES = {
    "tapaH", "manaH", "yaSaH", "antaH", "punaH", "prAtaH", "bahiH", "niH", "duH",
    "tejaH", "ojaH", "vayaH", "SiraH", "uraH", "cetaH", "tamaH", "rajaH",
    "saraH", "payaH", "vacaH", "puraH", "tiraH", "SreyaH", "preyaH", "DanuH", "AyuH", "haviH", "jyotiH",
}
# Bound prefixes that virtually never stand alone as independent nominals before voiceless/sibilant nominals
BOUND_VISARGA_SAMASA_PREFIXES = {"antaH", "niH", "duH", "bahiH", "prAtaH", "puraH", "tiraH"}
# Voiceless / sibilant initials triggering internal visarga retention (8.3.36 vA Sari + 8.3.37 kupvoH)
SUTRA_8_3_36_INITIALS = set("SzskKcCwWtTpP")
# Productive Sanskrit compound-final adjectives/nouns that confirm an internal-visarga Samasa boundary
SAMASA_COMPOUND_TAIL_HINTS = (
    "nirata", "rata", "para", "parAyaRa", "yukta", "yuta", "pUrRa", "maya", "sTa", "gata",
    "SAnti", "kAya", "pura", "purI", "kAla", "samaya", "sAra", "saha", "janma", "janman",
    "dvAra", "SAlA", "svADyAya", "SiKA", "SIla", "niDi", "Bft", "Dara", "kAma", "priya",
    "hIna", "SUnya", "varjita", "rahita", "sameta", "anvita", "prada", "kara", "kAra",
    "bala", "veDa", "yoga", "tejas", "pUta", "sidDa", "vratin", "vrata",
)
# Voiced SLP1 phonemes triggering 8.2.66 (sasajuzo ruH) external visarga -> r after non-a/A vowel
VOICED_SLP1_INITIALS = set("gGjJqQdDbByrlvhmnNYRMaAiIuUfFxXeEoO")
NON_A_VOWELS_SLP1 = set("iIuUfFxXeEoO")
TRILINGA_BRIDGE_STEMS = {
    "vara", "SrezWa", "uttama", "varizWa", "pramuKa", "aDama", "agrya", "muKya",
    "nirata", "svADyAyanirata", "tapaHsvADyAyanirata", "tapasvin", "sundara",
    "mahat", "vIra", "SUra", "sADu", "SAnta", "pavitra", "nIla", "Sukla", "rakta",
    "supta", "alasa", "avidya", "KaYja", "kARa", "baDira", "anDa",
    "vAgvid", "vedavid", "Darmavid", "tattvavid", "sarvavid", "duzkft", "vidvas",
    "samarTa", "asakta", "sakta", "aBiyukta", "hita", "ahita", "Adya", "ekapriyadarSana",
    "maDura", "eka", "priya", "pIta", "svAdu", "pakva", "cAru", "sarva",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\u2060\uFEFF]+")


def strip_zero_width(text: str) -> str:
    """Strip invisible Unicode zero-width format characters (WS-3C)."""
    return _ZERO_WIDTH_RE.sub("", text or "")


def has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in (text or ""))


def to_slp1(text: str) -> str:
    s = strip_zero_width(text).strip()
    if not s:
        return ""
    if has_devanagari(s):
        return vlipi.transliterate(s, vlipi.Scheme.Devanagari, vlipi.Scheme.Slp1)
    if any(ch in s for ch in "āīūṛṝḷṃḥṅñṭḍṇśṣĀĪŪṚ"):
        return vlipi.transliterate(s, vlipi.Scheme.Iast, vlipi.Scheme.Slp1)
    return s


def to_deva(text: str) -> str:
    s = strip_zero_width(text).strip()
    if not s or has_devanagari(s):
        return s
    return vlipi.transliterate(s, vlipi.Scheme.Slp1, vlipi.Scheme.Devanagari)


def normalize_final_anusvara_slp1(tok: str) -> str:
    """Normalize final anusvara M -> m for Vidyut Kosha/Prakriya lookup (e.g. vanaM -> vanam)."""
    s = re.sub(r"[|।॥,.!?;:\"'\(\)\[\]]+", "", strip_zero_width(tok).strip())
    if s.endswith("M"):
        s = s[:-1] + "m"
    return s


def split_into_vakyas(text: str) -> List[str]:
    """
    Split prose multi-sentence input into independent vakyas while keeping
    2-hemistich shlokas (`... । ... ॥` or `... | ... ||`) together as one vakya!
    """
    raw = strip_zero_width(text).strip()
    if not raw:
        return []
    # Keep shloka half-verse `। ... ॥` or `| ... ||` intact; split on `॥`, `||`, `.`, `?`, `!`
    if ("॥" in raw or "||" in raw):
        parts = re.split(r"(?:॥|\|\|)+", raw)
        out = [re.sub(r"[।|]+", " ", p).strip() for p in parts if p.strip()]
        return [x for x in out if x]
    parts = re.split(r"[।|.?!;\n]+", raw)
    return [p.strip() for p in parts if p.strip()]


# ============================================================================
# 2. PORTABLE PYTHON VIDYUT ANALYZER & RECOMPILER
# ============================================================================
class VidyutBridgeEngine:
    """
    Portable Python Vidyut 0.4.0 analyzer + Paninian recompiler.
      - Uses full Rust `vidyut.kosha.Kosha` automatically when mounted (AI server / VIDYUT_KOSHA_DIR)
      - Falls back cleanly to Vidyut Prakriya-verified morphological analysis on laptops/CI!
      - Synthesizes Tinanta, Krdanta, and Subanta forms directly via Rust `vidyut.prakriya.Vyakarana`.
    """

    def __init__(
        self,
        dhatu_meta: Optional[Dict[str, dict]] = None,
        ont_map: Optional[Dict[str, List[Any]]] = None,
        kosha_dir: Optional[Union[str, Path]] = None,
    ):
        self.vyakarana = vprak.Vyakarana()
        self.dhatu_meta: Dict[str, dict] = dhatu_meta or {}
        self.ont_map: Dict[str, List[Any]] = ont_map or {}
        self._derive_cache: Dict[tuple, List[str]] = {}
        self._cand_cache: Dict[str, List[dict]] = {}
        self._root_to_dhatu_ids: Dict[str, List[str]] = {}
        self._rebuild_dhatu_index()

        # Optional Rust Vidyut Kosha (auto-discovered if available on disk)
        self.kosha = None
        self._server_engine = None
        self._try_mount_kosha(kosha_dir)

        # Portable reverse-form index (built lazily from common roots if no Kosha mounted)
        self._portable_verb_index: Optional[Dict[str, List[dict]]] = None

    def _rebuild_dhatu_index(self) -> None:
        self._root_to_dhatu_ids.clear()
        for did, meta in self.dhatu_meta.items():
            for key in (meta.get("root_slp1", ""), meta.get("aupadeshika_slp1", "")):
                if key:
                    self._root_to_dhatu_ids.setdefault(key, []).append(did)
                    clean = re.sub(r"[~^\\]", "", key)
                    if clean and clean != key:
                        self._root_to_dhatu_ids.setdefault(clean, []).append(did)

    def _try_mount_kosha(self, kosha_dir: Optional[Union[str, Path]]) -> None:
        candidates = []
        if kosha_dir:
            candidates.append(Path(kosha_dir))
        if os.environ.get("VIDYUT_KOSHA_DIR"):
            candidates.append(Path(os.environ["VIDYUT_KOSHA_DIR"]))
        candidates.append(Path("/home/samarth/AIExp/samskrit-ml/reference_data/vidyut-data/kosha"))
        for kp in candidates:
            if kp.exists():
                try:
                    from vidyut import kosha as vkosha  # type: ignore
                    self.kosha = vkosha.Kosha(str(kp))
                    # Also try reusing pipeline.panini_engine.PaniniEngine if server artifacts exist
                    if Path("/home/samarth/AIExp/samskrit-ml/artifacts/profiles/dhatu_meta.json").exists():
                        from panini_engine import PaniniEngine as ServerPaniniEngine  # type: ignore
                        self._server_engine = ServerPaniniEngine(load_kosha=True)
                    break
                except Exception:
                    self.kosha = None

    # ---- Vidyut Prakriya Direct Derivation ----
    def resolve_dhatu_id(self, dhatu_code_or_root: str) -> Optional[str]:
        s = (dhatu_code_or_root or "").strip()
        if not s:
            return None
        if s in self.dhatu_meta:
            return s
        if f"DHATU:{s}" in self.dhatu_meta:
            return f"DHATU:{s}"
        slp = to_slp1(s)
        hits = self._root_to_dhatu_ids.get(slp) or self._root_to_dhatu_ids.get(re.sub(r"[~^\\]", "", slp))
        if hits:
            # Prefer TIER_A_CORE
            hits_sorted = sorted(hits, key=lambda d: (0 if self.dhatu_meta[d].get("tier") == "TIER_A_CORE" else 1, d))
            return hits_sorted[0]
        return None

    def derive_tinanta(
        self,
        dhatu_id: str,
        abhihita_slot: str = "KARTA",
        lakara: str = "Lat",
        purusha: int = 1,
        vacana: int = 1,
        upasargas: Optional[List[str]] = None,
        sanadi: Optional[List[str]] = None,
        pada_pref: Optional[str] = None,
    ) -> List[str]:
        did = self.resolve_dhatu_id(dhatu_id) or dhatu_id
        meta = self.dhatu_meta.get(did)
        if not meta:
            return []
        # Panini 1.4.58 prAdayaH: canonical Upasarga is 'ud' (never 'ut'), required for 1.4.59-60 in Vidyut!
        upas = tuple("ud" if u == "ut" else u for u in (upasargas or []) if u)
        sans = tuple(s for s in (sanadi or []) if s)
        p_norm = (pada_pref or "").strip().upper()
        ckey = ("T", did, abhihita_slot, lakara, purusha, vacana, upas, sans, p_norm)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        try:
            d = vprak.Dhatu.mula(
                meta["aupadeshika_slp1"],
                GANA_NUM_TO_ENUM[meta["gana"]],
                prefixes=list(upas),
                sanadi=[SANADI_TO_ENUM[s] for s in sans if s in SANADI_TO_ENUM],
            )
            prayoga = (
                vprak.Prayoga.Kartari if abhihita_slot == "KARTA"
                else (vprak.Prayoga.Karmani if abhihita_slot == "KARMA" else vprak.Prayoga.Bhave)
            )
            dp_arg = None
            if prayoga == vprak.Prayoga.Kartari and p_norm in ("P", "PARASMAIPADA", "A", "ATMANEPADA"):
                dp_arg = vprak.DhatuPada.Parasmaipada if p_norm in ("P", "PARASMAIPADA") else vprak.DhatuPada.Atmanepada
            tin_kwargs: Dict[str, Any] = {
                "dhatu": d,
                "prayoga": prayoga,
                "lakara": LAKARA_TO_ENUM.get(lakara, vprak.Lakara.Lat),
                "purusha": PUR_INT_TO_ENUM.get(purusha, vprak.Purusha.Prathama),
                "vacana": VAC_INT_TO_ENUM.get(vacana, vprak.Vacana.Eka),
            }
            if dp_arg is not None:
                tin_kwargs["dhatu_pada"] = dp_arg
            forms = [p.text for p in self.vyakarana.derive(vprak.Pada.Tinanta(**tin_kwargs))]
            # Arsha 3.1.85 Atmanepada fallback when strict Classical Atmanepada is empty (e.g. jayate <- ji 01.0642)
            if not forms and dp_arg == vprak.DhatuPada.Atmanepada:
                tin_kwargs.pop("dhatu_pada", None)
                par_forms = [p.text for p in self.vyakarana.derive(vprak.Pada.Tinanta(**tin_kwargs))]
                forms = [(f[:-2] + "te" if f.endswith("ti") else f) for f in par_forms]
            # Panini 1.3.78 (SezAt kartari parasmaipadam): when pada is unspecified on an Ubhayapadi root in Kartari,
            # prefer Parasmaipada over Atmanepada (e.g. 03.0010 qudA\Y -> dadAti ahead of datte).
            if prayoga == vprak.Prayoga.Kartari and dp_arg is None and len(forms) > 1 and meta.get("padi") in ("U", "P"):
                par_set = {
                    p.text for p in self.vyakarana.derive(
                        vprak.Pada.Tinanta(**{**tin_kwargs, "dhatu_pada": vprak.DhatuPada.Parasmaipada})
                    )
                }
                if par_set:
                    forms.sort(key=lambda f: 0 if f in par_set else 1)
            # Panini 7.1.35 (tuhyos tAtaN ASizi anyatarasyAm) vs 6.4.105: keep standard Lot imperative ahead of optional -tAt/-tAd!
            if lakara.upper() == "LOT" and len(forms) > 1:
                forms.sort(key=lambda f: 1 if f.endswith(("tAt", "tAd")) else 0)
        except Exception:
            forms = []
        self._derive_cache[ckey] = forms
        return forms

    def derive_kridanta(
        self,
        dhatu_id: str,
        manifest: str,
        linga: Optional[str] = None,
        vibhakti: Optional[int] = None,
        vacana: Optional[int] = None,
        upasargas: Optional[List[str]] = None,
        sanadi: Optional[List[str]] = None,
    ) -> List[str]:
        did = self.resolve_dhatu_id(dhatu_id) or dhatu_id
        meta = self.dhatu_meta.get(did)
        krt_enum = MANIFEST_TO_KRT_ENUM.get(manifest)
        if not meta or krt_enum is None:
            return []
        upas = tuple(u for u in (upasargas or []) if u)
        sans = tuple(s for s in (sanadi or []) if s)
        ckey = ("K", did, manifest, linga, vibhakti, vacana, upas, sans)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        try:
            d = vprak.Dhatu.mula(
                meta["aupadeshika_slp1"],
                GANA_NUM_TO_ENUM[meta["gana"]],
                prefixes=list(upas),
                sanadi=[SANADI_TO_ENUM[s] for s in sans if s in SANADI_TO_ENUM],
            )
            pr = vprak.Pratipadika.krdanta(dhatu=d, krt=krt_enum)
            if manifest in ("sub_ktva", "sub_lyap", "sub_tumun") or linga is None or vibhakti == 0:
                pada = vprak.Pada.make_avyaya(pratipadika=pr)
            else:
                pada = vprak.Pada.Subanta(
                    pratipadika=pr,
                    linga=LINGA_TO_ENUM.get(linga, vprak.Linga.Pum),
                    vibhakti=VIB_INT_TO_ENUM.get(vibhakti or 1, vprak.Vibhakti.Prathama),
                    vacana=VAC_INT_TO_ENUM.get(vacana or 1, vprak.Vacana.Eka),
                )
            forms = [p.text for p in self.vyakarana.derive(pada)]
        except Exception:
            forms = []
        self._derive_cache[ckey] = forms
        return forms

    def derive_subanta(self, stem_slp1: str, linga: str = "m", vibhakti: int = 1, vacana: int = 1) -> List[str]:
        if not stem_slp1 or linga.upper() == "AVY" or vibhakti == 0:
            return [stem_slp1] if stem_slp1 else []
        ckey = ("S", stem_slp1, linga, vibhakti, vacana)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        try:
            use_nyap = (linga.lower() == "f" and stem_slp1.endswith(("A", "I")) and hasattr(vprak.Pratipadika, "nyap"))
            pr = vprak.Pratipadika.nyap(stem_slp1) if use_nyap else vprak.Pratipadika.basic(stem_slp1)
            pada = vprak.Pada.Subanta(
                pratipadika=pr,
                linga=LINGA_TO_ENUM.get(linga, vprak.Linga.Pum),
                vibhakti=VIB_INT_TO_ENUM.get(vibhakti, vprak.Vibhakti.Prathama),
                vacana=VAC_INT_TO_ENUM.get(vacana, vprak.Vacana.Eka),
            )
            forms = [p.text for p in self.vyakarana.derive(pada)]
            if not forms and use_nyap:
                pr2 = vprak.Pratipadika.basic(stem_slp1)
                pada2 = vprak.Pada.Subanta(
                    pratipadika=pr2,
                    linga=LINGA_TO_ENUM.get(linga, vprak.Linga.Pum),
                    vibhakti=VIB_INT_TO_ENUM.get(vibhakti, vprak.Vibhakti.Prathama),
                    vacana=VAC_INT_TO_ENUM.get(vacana, vprak.Vacana.Eka),
                )
                forms = [p.text for p in self.vyakarana.derive(pada2)]
        except Exception:
            forms = []
        self._derive_cache[ckey] = forms
        return forms

    # ---- Portable Reverse Verb Index (when full Kosha binary is not mounted) ----
    def _ensure_portable_verb_index(self) -> Dict[str, List[dict]]:
        if self._portable_verb_index is not None:
            return self._portable_verb_index
        idx: Dict[str, List[dict]] = {}
        tier_a = [
            (did, m) for did, m in self.dhatu_meta.items()
            if m.get("tier") == "TIER_A_CORE"
        ]
        # Index common TIER_A verbs across Lat/Lan/Lot/Lrt/Lit (3p sg/pl + 1p sg) & ktva/tumun/kta/ktavatu
        for did, meta in tier_a:
            base_karm = meta.get("base_karmakatva", "SAKARMAKA")
            padi = meta.get("padi", "P")
            for lak in ("Lat", "Lan", "Lot", "Lrt", "Lit", "VidhiLin", "Lun"):
                for abhi in ("KARTA", "KARMA"):
                    if abhi == "KARMA" and (lak != "Lat" or base_karm == "AKARMAKA"):
                        continue
                    for pur, vac in ((1, 1), (1, 3), (2, 1), (3, 1)):
                        if lak == "Lot" and (pur, vac) not in ((1, 1), (2, 1)):
                            continue
                        if lak == "Lun" and (pur, vac) not in ((1, 1), (1, 3)):
                            continue
                        if lak not in ("Lat", "Lit", "Lot", "Lun") and (pur, vac) != (1, 1):
                            continue
                        for form in self.derive_tinanta(did, abhi, lak, pur, vac):
                            idx.setdefault(form, []).append({
                                "pada_kind": "TINANTA",
                                "tinanta": {
                                    "dhatu_id": did,
                                    "root_slp1": meta.get("root_slp1", ""),
                                    "upasargas_slp1": [],
                                    "derivation_origin": "AUPADESHIKA",
                                    "sanadi_chain": [],
                                    "yak_flag": abhi != "KARTA",
                                    "padi": "A" if padi == "A" or abhi != "KARTA" else "P",
                                    "karmakatva": base_karm,
                                    "lakara": lak.upper(),
                                    "purusha": pur,
                                    "vacana": vac,
                                    "abhihita_slot": abhi,
                                },
                            })
            for mf, krt_cls, v7_krt_cls in (("sub_ktva", "ktva", "KTVA_LYAP"), ("sub_tumun", "tumun", "TUMUN")):
                for form in self.derive_kridanta(did, mf):
                    idx.setdefault(form, []).append({
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{meta.get('root_slp1', form)}:1",
                            "vritti_flags": {"is_avyaya": True, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pratipadika_linga": "AVY",
                            "pada_linga": "AVY",
                            "pada_vibhakti": 0,
                            "pada_vacana": 0,
                            "ontology_classes": [],
                            "kridanta_spec": {
                                "dhatu_id": did,
                                "root_slp1": meta.get("root_slp1", ""),
                                "upasargas_slp1": [],
                                "krt_class": krt_cls,
                                "kridanta_class": v7_krt_cls,
                            },
                        },
                    })
            for mf, krt_cls in (("krt_kta", "kta"), ("krt_ktavatu", "ktavatu")):
                for lg, vib in (("m", 1), ("n", 1), ("f", 1), ("m", 7)):
                    if mf == "krt_ktavatu" and vib == 7:
                        continue
                    for form in self.derive_kridanta(did, mf, lg, vib, 1):
                        idx.setdefault(form, []).append({
                            "pada_kind": "SUBANTA",
                            "subanta": {
                                "pratipadika_id": f"PRAT:{meta.get('root_slp1', form)}:1",
                                "vritti_flags": {"is_avyaya": False, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                                "pratipadika_linga": "TRI",
                                "pada_linga": lg.upper(),
                                "pada_vibhakti": vib,
                                "pada_vacana": 1,
                                "ontology_classes": [],
                                "kridanta_spec": {
                                    "dhatu_id": did,
                                    "root_slp1": meta.get("root_slp1", ""),
                                    "upasargas_slp1": [],
                                    "krt_class": krt_cls,
                                    "kridanta_class": krt_cls.upper(),
                                },
                            },
                        })
        self._portable_verb_index = idx
        return idx

    def _lookup_prefixed_verb(self, form: str, vidx: Dict[str, List[dict]]) -> List[dict]:
        """Try stripping common Upasargas (e.g. Anayati -> A + nayati, prApya -> pra + Apya)."""
        out: List[dict] = []
        for upa in UPASARGA_LIST_SLP1:
            if not form.startswith(upa) or len(form) <= len(upa) + 2:
                continue
            rem = form[len(upa):]
            hits = vidx.get(rem, [])
            for h in hits:
                cand = json.loads(json.dumps(h))
                norm_upa = "ud" if upa == "ut" else upa
                if cand["pada_kind"] == "TINANTA":
                    cand["tinanta"]["upasargas_slp1"] = [norm_upa]
                elif cand.get("subanta", {}).get("kridanta_spec"):
                    cand["subanta"]["kridanta_spec"]["upasargas_slp1"] = [norm_upa]
                out.append(cand)
            # Also try lyap (`-ya`) directly for prefixed TIER_A roots
            if form.endswith("ya") and not hits:
                for did, meta in self.dhatu_meta.items():
                    if meta.get("tier") != "TIER_A_CORE":
                        continue
                    r = meta.get("root_slp1", "")
                    if r and (rem.startswith(r[:2]) or rem.startswith(r[0])):
                        lyap_forms = self.derive_kridanta(did, "sub_lyap", upasargas=[upa])
                        if form in lyap_forms:
                            out.append({
                                "pada_kind": "SUBANTA",
                                "subanta": {
                                    "pratipadika_id": f"PRAT:{r}:1",
                                    "vritti_flags": {"is_avyaya": True, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                                    "pratipadika_linga": "AVY",
                                    "pada_linga": "AVY",
                                    "pada_vibhakti": 0,
                                    "pada_vacana": 0,
                                    "ontology_classes": [],
                                    "kridanta_spec": {
                                        "dhatu_id": did,
                                        "root_slp1": r,
                                        "upasargas_slp1": [upa],
                                        "krt_class": "lyap",
                                        "kridanta_class": "KTVA_LYAP",
                                    },
                                },
                            })
                            break
        return out

    _ONTOLOGY_NAMES = [
        "O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O3_PLANT_NATURAL", "O4_BODY_PART",
        "O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O7_TIME_KALA", "O8_PATH_ADHVA",
        "O9_SUBSTANCE_DRAVYA", "O10_QUALITY_GUNA", "O11_ACTION_BHAVA", "O12_KNOWLEDGE_SPEECH",
        "O13_ABSTRACT_VALUE_GOAL", "O14_NUMBER_MEASURE",
    ]

    def _ont_names_for_stem(self, stem: str) -> List[str]:
        raw = self.ont_map.get(stem) or []
        if not raw and len(stem) >= 7:
            for cut in range(2, len(stem) - 3):
                tail = stem[cut:]
                if tail in self.ont_map:
                    raw = self.ont_map[tail]
                    break
        out: List[str] = []
        for t in raw:
            if isinstance(t, int) and 0 <= t < len(self._ONTOLOGY_NAMES):
                out.append(self._ONTOLOGY_NAMES[t])
            elif isinstance(t, str) and t:
                out.append(t)
        return out

    def _normalize_kosha_candidates(self, key: str, raw_cands: List[dict], max_cands: int) -> List[dict]:
        """Rank clean Amarakosha-grounded basic stems ahead of obscure OTHER_KRIT/TRIN_NVUL/LUT homographs."""
        _CLAUSE_KRTS = {"KTVA_LYAP", "TUMUN", "KTAVATU", "KTA", "SHATRI", "SHANAC", "KRITYA_TAVYAT_ANIYAR_YAT"}

        # First pass: normalize spelling, ontology, Upapada-Kvip, and Kosha inflected-AVY quirk
        normed: List[dict] = []
        has_basic_in_ont = False
        has_basic_o1 = False
        has_basic_o10 = False
        for c_raw in raw_cands:
            c = json.loads(json.dumps(c_raw))
            if c.get("pada_kind") == "SUBANTA" and c.get("subanta"):
                sub = c["subanta"]
                pid = str(sub.get("pratipadika_id") or "")
                stem = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else ""
                if stem and "Mg" in stem and "Ng" in key and stem.replace("Mg", "Ng") in key:
                    stem = stem.replace("Mg", "Ng")
                    sub["pratipadika_id"] = f"PRAT:{stem}:1"
                # v7.4: Normalize Upapada-Kvip tuk-augment stems in Kosha (e.g. duzkf:OTHER_KRIT on duzkftAm -> duzkft)
                ks = sub.get("kridanta_spec") or {}
                krt_cls = ks.get("kridanta_class") if ks else None
                if krt_cls == "OTHER_KRIT" and stem.endswith("kf") and key.startswith(stem + "t"):
                    stem = stem + "t"
                    sub["pratipadika_id"] = f"PRAT:{stem}:1"
                    sub.pop("kridanta_spec", None)
                    ks = {}
                    krt_cls = None
                # Fix Kosha quirk: inflected Subanta (pada_linga in M/F/N and vibhakti > 0) is NOT an Avyaya
                pl_used = str(sub.get("pada_linga") or "").upper()
                vib_used = int(sub.get("pada_vibhakti") or 0)
                if pl_used in ("M", "F", "N") and vib_used > 0:
                    if sub.get("pratipadika_linga") == "AVY":
                        sub["pratipadika_linga"] = pl_used
                    vf = sub.get("vritti_flags")
                    if isinstance(vf, dict) and vf.get("is_avyaya"):
                        vf["is_avyaya"] = False
                # Feminine -tA abstracts (e.g. pAtratA) are natively Feminine even if Kosha marks M
                if stem.endswith("tA") and len(stem) >= 4:
                    sub["pratipadika_linga"] = "F"
                elif stem in PORTABLE_NATIVE_LINGA:
                    sub["pratipadika_linga"] = PORTABLE_NATIVE_LINGA[stem].upper()
                elif not krt_cls:
                    try:
                        from v7_node_featurizer import get_kosha_fixed_linga  # type: ignore
                        k_fl = get_kosha_fixed_linga(stem)
                        if k_fl in ("N", "F"):
                            sub["pratipadika_linga"] = k_fl
                    except Exception:
                        pass
                ont_names = self._ont_names_for_stem(stem)
                if ont_names:
                    sub["ontology_classes"] = ont_names
                # v7.4 ISSUE-0004: Upapada-Kvip qualifier grounding (O10 + is_kridanta + is_samasta_pada)
                if _is_upapada_kvip_qualifier_stem(stem):
                    ont_list = list(sub.get("ontology_classes") or [])
                    if "O10_QUALITY_GUNA" not in ont_list:
                        ont_list.append("O10_QUALITY_GUNA")
                    sub["ontology_classes"] = ont_list
                    vf = sub.setdefault("vritti_flags", {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False})
                    vf["is_kridanta"] = True
                    if stem != "vidvas":
                        vf["is_samasta_pada"] = True
                is_basic = not krt_cls or krt_cls in ("<NA>", "NONE_TINANTA")
                if is_basic and stem and stem in self.ont_map and len(stem) >= 3:
                    has_basic_in_ont = True
                    if "O1_HUMAN_DEVA" in (sub.get("ontology_classes") or []):
                        has_basic_o1 = True
                    if "O10_QUALITY_GUNA" in (sub.get("ontology_classes") or []):
                        has_basic_o10 = True
            normed.append(c)

        # Synthesize basic Amarakosha noun when Kosha only exposes KTA/KRITYA/OTHER_KRIT
        # (e.g. gItam -> gIta, kAvyam -> kAvya, vinASAya -> vinASa)
        if key.endswith("am") and len(key) >= 4:
            cand_stem = key[:-1]
            if cand_stem in self.ont_map and PORTABLE_NATIVE_LINGA.get(cand_stem) == "n":
                has_exact_basic = any(
                    c.get("pada_kind") == "SUBANTA"
                    and not ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class")
                    and str((c.get("subanta") or {}).get("pratipadika_id") or "").startswith(f"PRAT:{cand_stem}:")
                    for c in normed
                )
                if not has_exact_basic:
                    ont_s = self._ont_names_for_stem(cand_stem)
                    for vb_s in (2, 1):
                        normed.append({
                            "candidate_id": "c_synth",
                            "pada_kind": "SUBANTA",
                            "subanta": {
                                "pratipadika_id": f"PRAT:{cand_stem}:1",
                                "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                                "pratipadika_linga": "N",
                                "pada_linga": "N",
                                "pada_vibhakti": vb_s,
                                "pada_vacana": 1,
                                "ontology_classes": ont_s,
                            },
                        })
                    has_basic_in_ont = True
        elif key.endswith("Aya") and len(key) >= 5:
            cand_stem = key[:-3] + "a"
            if cand_stem in self.ont_map:
                has_exact_basic = any(
                    c.get("pada_kind") == "SUBANTA"
                    and not ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class")
                    and str((c.get("subanta") or {}).get("pratipadika_id") or "").startswith(f"PRAT:{cand_stem}:")
                    for c in normed
                )
                if not has_exact_basic:
                    nat_lg_s = PORTABLE_NATIVE_LINGA.get(cand_stem, "m").upper()
                    normed.append({
                        "candidate_id": "c_synth",
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{cand_stem}:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pratipadika_linga": nat_lg_s,
                            "pada_linga": nat_lg_s,
                            "pada_vibhakti": 4,
                            "pada_vacana": 1,
                            "ontology_classes": self._ont_names_for_stem(cand_stem),
                        },
                    })
                    has_basic_in_ont = True
        elif key.endswith("uH") and len(key) >= 4:
            # Panini 6.1.111 (ft ut): f-stem V5/1 & V6/1 syncretic forms (pituH -> pitf, mAtuH -> mAtf, BrAtuH -> BrAtf)
            cand_stem = key[:-2] + "f"
            if cand_stem in self.ont_map:
                has_exact_v56 = any(
                    c.get("pada_kind") == "SUBANTA"
                    and str((c.get("subanta") or {}).get("pratipadika_id") or "").startswith(f"PRAT:{cand_stem}:")
                    and int((c.get("subanta") or {}).get("pada_vibhakti") or 0) in (5, 6)
                    for c in normed
                )
                if not has_exact_v56:
                    nat_lg_l = PORTABLE_NATIVE_LINGA.get(cand_stem, "m").lower()
                    if key in self.derive_subanta(cand_stem, nat_lg_l, 6, 1):
                        ont_s = self._ont_names_for_stem(cand_stem)
                        for vb_s in (6, 5):
                            normed.append({
                                "candidate_id": "c_synth",
                                "pada_kind": "SUBANTA",
                                "subanta": {
                                    "pratipadika_id": f"PRAT:{cand_stem}:1",
                                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                                    "pratipadika_linga": nat_lg_l.upper(),
                                    "pada_linga": nat_lg_l.upper(),
                                    "pada_vibhakti": vb_s,
                                    "pada_vacana": 1,
                                    "ontology_classes": ont_s,
                                },
                            })
                        has_basic_in_ont = True
        elif key.endswith("aH") and len(key) >= 4:
            # Basic Amarakosha -a stem (e.g. KaYjaH -> KaYja O10) when Kosha only exposes OTHER_KRIT/LYUT homographs
            cand_stem = key[:-1]
            if cand_stem in self.ont_map:
                has_exact_basic = any(
                    c.get("pada_kind") == "SUBANTA"
                    and not ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class")
                    and str((c.get("subanta") or {}).get("pratipadika_id") or "").startswith(f"PRAT:{cand_stem}:")
                    for c in normed
                )
                if not has_exact_basic and key in self.derive_subanta(cand_stem, "m", 1, 1):
                    ont_s = self._ont_names_for_stem(cand_stem)
                    normed.append({
                        "candidate_id": "c_synth",
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{cand_stem}:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pratipadika_linga": "TRI" if ("O10_QUALITY_GUNA" in ont_s and "O1_HUMAN_DEVA" not in ont_s) else "M",
                            "pada_linga": "M",
                            "pada_vibhakti": 1,
                            "pada_vacana": 1,
                            "ontology_classes": ont_s,
                        },
                    })
                    has_basic_in_ont = True

        # v7.5 WS-3D (AMB-30): On `yukta*`, prefer Sakarmaka 07.0007 (yujir yoge) over Akarmaka 04.0074 (yujA samADO)
        # Also backfill canonical root_slp1 on kridanta_spec from dhatu_meta (e.g. vidvAn -> root: vid, not vidvAn!)
        for c in normed:
            if c.get("pada_kind") == "TINANTA" and c.get("tinanta"):
                tin_c = c["tinanta"]
                did_t = tin_c.get("dhatu_id", "")
                if did_t and not tin_c.get("root_slp1") and did_t in self.dhatu_meta:
                    rt_t = self.dhatu_meta[did_t].get("root_slp1")
                    if rt_t:
                        tin_c["root_slp1"] = rt_t
            ks = ((c.get("subanta") or {}).get("kridanta_spec") or {})
            if ks:
                if key.startswith("yukta") and ks.get("dhatu_id") == "DHATU:04.0074" and "DHATU:07.0007" in self.dhatu_meta:
                    ks["dhatu_id"] = "DHATU:07.0007"
                    ks["karmakatva"] = "SAKARMAKA"
                did_k = ks.get("dhatu_id", "")
                if did_k and not ks.get("root_slp1") and did_k in self.dhatu_meta:
                    rt_k = self.dhatu_meta[did_k].get("root_slp1")
                    if rt_k:
                        ks["root_slp1"] = rt_k

        # v7.5 WS-5B: Upgrade bare AVYAYA prefixed -ya forms (e.g. parityajya) to Vidyut-verified KTVA_LYAP!
        if (
            key.endswith("ya")
            and len(key) >= 6
            and not any(
                c.get("pada_kind") == "TINANTA"
                or ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class") == "KTVA_LYAP"
                for c in normed
            )
            and all(((c.get("subanta") or {}).get("vritti_flags") or {}).get("is_avyaya") for c in normed)
        ):
            lyap_found = False
            for upa in UPASARGA_LIST_SLP1:
                if not key.startswith(upa) or len(key) <= len(upa) + 2:
                    continue
                rem = key[len(upa):]
                for did, meta in self.dhatu_meta.items():
                    if meta.get("tier") != "TIER_A_CORE":
                        continue
                    r = meta.get("root_slp1", "")
                    if r and (rem.startswith(r[:2]) or rem.startswith(r[0])):
                        if key in self.derive_kridanta(did, "sub_lyap", upasargas=[upa]):
                            normed = [{
                                "candidate_id": "c_lyap",
                                "pada_kind": "SUBANTA",
                                "subanta": {
                                    "pratipadika_id": f"PRAT:{r}:1",
                                    "vritti_flags": {"is_avyaya": True, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                                    "pratipadika_linga": "AVY",
                                    "pada_linga": "AVY",
                                    "pada_vibhakti": 0,
                                    "pada_vacana": 0,
                                    "ontology_classes": [],
                                    "kridanta_spec": {
                                        "dhatu_id": did,
                                        "root_slp1": r,
                                        "upasargas_slp1": [upa],
                                        "krt_class": "lyap",
                                        "kridanta_class": "KTVA_LYAP",
                                    },
                                },
                            }]
                            lyap_found = True
                            break
                if lyap_found:
                    break

        # v7.5 WS-3B: Synthesize Vidyut-verified SHATRI M/N.7.1 candidates on Class-1/4/6/10 -ti Lat 3SG verbs
        if key.endswith("ti") and len(key) >= 4:
            has_shatri_v7 = any(
                c.get("pada_kind") == "SUBANTA"
                and ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class") == "SHATRI"
                and int((c.get("subanta") or {}).get("pada_vibhakti") or 0) == 7
                and int((c.get("subanta") or {}).get("pada_vacana") or 0) == 1
                for c in normed
            )
            if not has_shatri_v7:
                for c in list(normed):
                    if c.get("pada_kind") != "TINANTA":
                        continue
                    tin = c.get("tinanta") or {}
                    if str(tin.get("lakara") or "").upper() == "LAT" and int(tin.get("purusha") or 1) == 1 and int(tin.get("vacana") or 1) == 1:
                        did = tin.get("dhatu_id", "")
                        upas = [u if u != "AN" else "A" for u in (tin.get("upasargas_slp1") or [])]
                        if did and key in self.derive_kridanta(did, "sati_shatr", "m", 7, 1, upasargas=upas):
                            root_s = tin.get("root_slp1") or (self.dhatu_meta.get(did) or {}).get("root_slp1", "")
                            for lg_s in ("M", "N"):
                                normed.append({
                                    "candidate_id": "c_shatri_v7",
                                    "pada_kind": "SUBANTA",
                                    "subanta": {
                                        "pratipadika_id": f"PRAT:{''.join(upas)}{root_s}:1",
                                        "vritti_flags": {"is_avyaya": False, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                                        "pratipadika_linga": "TRI",
                                        "pada_linga": lg_s,
                                        "pada_vibhakti": 7,
                                        "pada_vacana": 1,
                                        "ontology_classes": [],
                                        "kridanta_spec": {
                                            "dhatu_id": did,
                                            "root_slp1": root_s,
                                            "upasargas_slp1": upas,
                                            "krt_class": "shatr",
                                            "kridanta_class": "SHATRI",
                                        },
                                    },
                                })
                            break

        # v7.5 WS-5C: Classical Atmanepada -ate (e.g. jayate <- ji 01.0642) when Kosha only lists Parasmaipada
        if (
            key.endswith("ate")
            and len(key) >= 5
            and not any(c.get("pada_kind") == "TINANTA" for c in normed)
            and self._server_engine is not None
        ):
            par_key = key[:-2] + "ti"
            par_cands = self._server_engine.get_candidates(par_key, max_cands=8)
            lat_tins = []
            for pc in par_cands:
                if pc.get("pada_kind") == "TINANTA":
                    pt = pc.get("tinanta") or {}
                    if str(pt.get("lakara") or "").upper() == "LAT" and int(pt.get("purusha") or 1) == 1 and int(pt.get("vacana") or 1) == 1:
                        did_p = pt.get("dhatu_id", "")
                        meta_p = self.dhatu_meta.get(did_p) or {}
                        gana_p = int(meta_p.get("gana") or 99)
                        tier_p = 0 if meta_p.get("tier") == "TIER_A_CORE" else 1
                        lat_tins.append(((tier_p, gana_p, did_p), pc))
            if lat_tins:
                lat_tins.sort(key=lambda x: x[0])
                pc_a = json.loads(json.dumps(lat_tins[0][1]))
                did_a = pc_a["tinanta"].get("dhatu_id", "")
                rt_a = (self.dhatu_meta.get(did_a) or {}).get("root_slp1", "")
                if rt_a:
                    pc_a["tinanta"]["root_slp1"] = rt_a
                pc_a["tinanta"]["padi"] = "A"
                pc_a["tinanta"]["abhihita_slot"] = "KARTA"
                pc_a["tinanta"]["yak_flag"] = False
                normed.append(pc_a)

        # v7.5 WS-3C: Expose basic nominal asat V5/V6 on asataH & neuter vayas V1/V2 on vayaH
        if key == "asataH":
            ont_as = self._ont_names_for_stem("asat")
            for lg_s in ("N", "M"):
                for vb_s in (5, 6):
                    normed.append({
                        "candidate_id": "c_asat",
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": "PRAT:asat:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pratipadika_linga": "N",
                            "pada_linga": lg_s,
                            "pada_vibhakti": vb_s,
                            "pada_vacana": 1,
                            "ontology_classes": ont_as,
                        },
                    })
            has_basic_in_ont = True
        elif key == "vayaH":
            ont_vy = self._ont_names_for_stem("vayas")
            for vb_s in (1, 2):
                normed.append({
                    "candidate_id": "c_vayas",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": "PRAT:vayas:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": "N",
                        "pada_linga": "N",
                        "pada_vibhakti": vb_s,
                        "pada_vacana": 1,
                        "ontology_classes": ont_vy,
                    },
                })
            has_basic_in_ont = True

        # Detect consonant-stem -aH with both V2/3 plural and V5/6 singular (e.g. rAjYaH: rAjan m.2.3 vs m.5.1/6.1)
        has_cons_v56_sg = key.endswith("H") and any(
            c.get("pada_kind") == "SUBANTA"
            and int((c.get("subanta") or {}).get("pada_vibhakti") or 0) in (5, 6)
            and int((c.get("subanta") or {}).get("pada_vacana") or 0) == 1
            for c in normed
        )

        ranked: List[Tuple[tuple, dict]] = []
        for idx_c, c in enumerate(normed):
            if c.get("pada_kind") == "SUBANTA" and c.get("subanta"):
                sub = c["subanta"]
                pid = str(sub.get("pratipadika_id") or "")
                stem = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else ""
                ks = sub.get("kridanta_spec") or {}
                krt_cls = ks.get("kridanta_class") if ks else None
                vib_c = int(sub.get("pada_vibhakti") or 0)
                vac_c = int(sub.get("pada_vacana") or 0)
                is_clause_krt = krt_cls in _CLAUSE_KRTS
                is_trin_nvul = krt_cls == "TRIN_NVUL"
                pr_ly = str(ks.get("kridanta_pratyaya_slp1") or "").lower().replace("~", "")
                is_lyut = (krt_cls == "LYUT_GHAN_KTIN" and pr_ly in ("lyuw", "lyut", "lyu"))
                is_other_krit = bool(krt_cls and not is_clause_krt and not is_trin_nvul and not is_lyut and krt_cls not in ("<NA>", "NONE_TINANTA"))
                is_o1 = "O1_HUMAN_DEVA" in (sub.get("ontology_classes") or [])
                is_tri_adj = (stem in TRILINGA_BRIDGE_STEMS) or (
                    stem in ("kim", "tad", "etad", "idam", "yad")
                ) or (
                    "O10_QUALITY_GUNA" in (sub.get("ontology_classes") or []) and not is_o1
                )
                orig_plg = str(sub.get("pratipadika_linga") or "").upper()
                lg = str(sub.get("pada_linga") or "M").upper()
                if is_lyut and lg == "N":
                    sub["pratipadika_linga"] = "N"
                    orig_plg = "N"
                elif is_tri_adj and not is_clause_krt and not is_trin_nvul:
                    sub["pratipadika_linga"] = "TRI"
                    if stem in ("kim", "tad", "etad", "idam", "yad"):
                        orig_plg = "TRI"
                in_ont = bool(stem and stem in self.ont_map)
                plg = orig_plg or str(sub.get("pratipadika_linga") or lg).upper()
                lyut_dhatu_rank = 0
                if is_clause_krt:
                    if krt_cls == "SHATRI" and len(stem) <= 2 and has_basic_o1:
                        krt_tier = 3
                    elif krt_cls == "KRITYA_TAVYAT_ANIYAR_YAT" and has_basic_in_ont:
                        krt_tier = 3
                    elif krt_cls == "KTA" and vib_c != 7 and (has_basic_in_ont or has_basic_o10):
                        krt_tier = 3
                    else:
                        krt_tier = 1
                elif is_lyut and key.endswith(("anam", "anaM", "aRam", "aRaM")) and lg == "N":
                    # v7.6 Gap 4: Keep nominalized krt_lyut (paWanam, SravaRam, Bojanam, gamanam) alongside basic noun,
                    # ranking TIER_A_CORE non-Curadi roots (paW 01.0381, Sru 01.1092) ahead of Curadi/sanadi homonyms!
                    did_ly = ks.get("dhatu_id", "")
                    dm_ly = self.dhatu_meta.get(did_ly) or {}
                    is_ta_ly = (dm_ly.get("tier") == "TIER_A_CORE") and int(dm_ly.get("gana") or 1) != 10 and not ks.get("sanadi_chain")
                    krt_tier = 2 if is_ta_ly else 3
                    lyut_dhatu_rank = 0 if is_ta_ly else 1
                elif is_trin_nvul:
                    krt_tier = 3 if has_basic_in_ont else 2
                elif is_other_krit or is_lyut:
                    krt_tier = 4
                else:
                    krt_tier = 2
                # Gender preference: ALWAYS honor pratipadika's native gender (muKa->N, vidyA->F, vinaya->M, mAtf->F)!
                if plg in ("M", "F", "N") and lg == plg:
                    lg_rank = 0
                elif is_o1 and lg == "M":
                    lg_rank = 1
                elif lg == "M":
                    lg_rank = 2
                elif lg == "F":
                    lg_rank = 3
                else:
                    lg_rank = 4
                # v7.5 WS-3C: Never prefer V8 Sambodhana over V1/V2/other cases on same stem!
                v8_rank = 1 if vib_c == 8 else 0
                # Consonant-stem -aH (rAjYaH, AtmanaH, mahataH): prefer singular V6/V5 ahead of plural V2!
                v56_rank = 0
                if has_cons_v56_sg:
                    if vib_c == 6 and vac_c == 1:
                        v56_rank = 0
                    elif vib_c == 5 and vac_c == 1:
                        v56_rank = 1
                    else:
                        v56_rank = 2
                rank = (
                    krt_tier,
                    0 if (is_clause_krt or in_ont or (is_lyut and lyut_dhatu_rank == 0)) else 1,
                    v8_rank,
                    lg_rank,
                    v56_rank,
                    idx_c,
                )
                ranked.append((rank, c))
            else:
                tin = c.get("tinanta") or {}
                lak = str(tin.get("lakara") or "").upper()
                pur = int(tin.get("purusha") or 1)
                did_t = tin.get("dhatu_id", "")
                tier_rank = 0 if (self.dhatu_meta.get(did_t) or {}).get("tier") == "TIER_A_CORE" else 1
                # v7.5 WS-3C & v7.6 Gap 1/6: Keep LOT 2SG/2PL imperatives (vraja, gacCata, paWata) and non-colliding
                # LAT/VIDHILIN verbs (manye, jAne, asmi, paWet, boDayet) at tier 0/1; demote rare homophonous
                # TINANTAs (rA LAT 1PL on rAmaH, sur LAN 1SG on asuram, SAs VIDHILIN 2SG on SizyAH, LUT/ASHIRLIN/LRN)
                # whenever a grounded basic noun exists in ont_map!
                is_rare_homograph_tin = (lak in ("LUT", "ASHIRLIN", "LRN") or (lak != "LOT" and pur in (2, 3)))
                if has_basic_in_ont and (
                    (lak == "LOT" and pur == 2)
                    or (lak == "LAT" and pur in (2, 3) and tier_rank == 0 and not has_basic_o1)
                ):
                    tin_tier = 1
                elif has_basic_in_ont and is_rare_homograph_tin:
                    tin_tier = 3
                else:
                    tin_tier = 0
                ranked.append(((tin_tier, tier_rank, 0, 0, 0, idx_c), c))

        ranked.sort(key=lambda x: x[0])
        # Cap redundant TINANTA entries when basic in-ont Subantas exist so they never evict nouns
        out: List[dict] = []
        tin_kept = 0
        max_tin = 4 if has_basic_in_ont else max_cands
        for _, c in ranked:
            if c.get("pada_kind") == "TINANTA":
                if tin_kept >= max_tin:
                    continue
                tin_kept += 1
            out.append(c)
            if len(out) >= max_cands:
                break
        for ci, c in enumerate(out):
            c["candidate_id"] = f"c_{ci}"
        return out

    _PURE_AVYAYA_PARTICLES = {
        "na", "hi", "ca", "vA", "iti", "yadi", "tarhi",
        "yadA", "tadA", "yatra", "tatra", "yaTA", "taTA", "yAvat", "tAvat",
        "kutaH", "kutra", "kadA", "kadAcana", "kadAcid", "uccEH", "nIcEH", "SanEH",
        "eva", "api", "tu", "aTa", "punaH", "sadA", "sarvadA", "sarvaTA",
        "adya", "SvaH", "hyaH", "saha", "vinA", "namas", "svasti",
        "Kalu", "kila", "evam", "nUnam", "samyak",
    }

    _CANONICAL_PRONOUN_FASTPATH = {
        "kaH", "kA", "kam", "kena", "kasya",
        "te", "me", "tvA", "naH", "vaH",
        "aham", "mAm", "mayA", "mahyam", "mama", "mayi", "vayam", "asmAn", "asmABiH", "asmAkam",
        "tvam", "tvAm", "tvayA", "tuByam", "tava", "tvayi", "yUyam", "yuzmAkam",
        "saH", "tam", "tena", "tasmE", "tasmAt", "tasya", "tasmin",
        "sA", "tAm", "tayA", "tasyAH", "tat", "tAn", "tEH", "tezAm",
        "ayam", "iyam", "idam", "yaH", "yA", "yat",
    }

    def get_candidates(self, surface_slp1: str, max_cands: int = 12) -> List[dict]:
        """Return CandidateReading dicts for a token (full Rust Kosha if mounted, else portable Vidyut)."""
        key = normalize_final_anusvara_slp1(surface_slp1)
        if not key:
            return []
        if key in self._cand_cache:
            return json.loads(json.dumps(self._cand_cache[key][:max_cands]))

        # Fast path 0a: Enclitic/Prohibitive `mA` (WS-3C 8.1.23): expose BOTH prohibitive AVYAYA and enclitic asmad M.2.1!
        if key == "mA":
            ma_c = [
                {
                    "candidate_id": "c_0",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": "PRAT:mA:1",
                        "vritti_flags": {"is_avyaya": True, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": "AVY",
                        "pada_linga": "AVY",
                        "pada_vibhakti": 0,
                        "pada_vacana": 0,
                        "ontology_classes": [],
                    },
                },
                {
                    "candidate_id": "c_1",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": "PRAT:asmad:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": "M",
                        "pada_linga": "M",
                        "pada_vibhakti": 2,
                        "pada_vacana": 1,
                        "ontology_classes": ["O1_HUMAN_DEVA"],
                    },
                },
            ]
            self._cand_cache[key] = ma_c
            return json.loads(json.dumps(ma_c))

        # Fast path 0b: Canonical Ganapatha Avyaya particles & productive 5.4.43 -SaH Taddhita-Avyayas
        is_shah = False
        try:
            from v7_node_featurizer import is_shah_taddhita_avyaya  # type: ignore
            is_shah = bool(is_shah_taddhita_avyaya(key, key, self.ont_map))
        except Exception:
            is_shah = key in ("ekaSaH", "dviSaH", "kramaSaH", "sarvaSaH", "SataSaH", "sahasraSaH", "BAgaSaH")
        if key in self._PURE_AVYAYA_PARTICLES or is_shah:
            avy_c = [{
                "candidate_id": "c_0",
                "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{key}:1",
                    "vritti_flags": {"is_avyaya": True, "is_kridanta": False, "is_taddhitanta": bool(is_shah), "is_samasta_pada": False},
                    "pratipadika_linga": "AVY",
                    "pada_linga": "AVY",
                    "pada_vibhakti": 0,
                    "pada_vacana": 0,
                    "ontology_classes": [],
                },
            }]
            self._cand_cache[key] = avy_c
            return json.loads(json.dumps(avy_c))

        # Fast path 0c: Canonical pronouns & 8.1.20-23 enclitics (fixes kaH -> kim M.1.1, te -> tad/yuzmad, mAm -> asmad!)
        if key in self._CANONICAL_PRONOUN_FASTPATH and key in PRONOUN_TABLE:
            pron_c = []
            for ci, (stem, lg, vib, vac) in enumerate(PRONOUN_TABLE[key]):
                ont_p = self._ont_names_for_stem(stem)
                if not ont_p and stem in ("asmad", "yuzmad"):
                    ont_p = ["O1_HUMAN_DEVA"]
                pron_c.append({
                    "candidate_id": f"c_{ci}",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": f"PRAT:{stem}:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": lg.upper(),
                        "pada_linga": lg.upper(),
                        "pada_vibhakti": vib,
                        "pada_vacana": vac,
                        "ontology_classes": ont_p,
                    },
                })
            self._cand_cache[key] = pron_c
            return json.loads(json.dumps(pron_c[:max_cands]))

        # Fast path 1: full server PaniniEngine with Rust Vidyut Kosha
        cache_cap = max(max_cands, 12)
        if self._server_engine is not None:
            raw_cands = self._server_engine.get_candidates(key, max_cands=max(cache_cap, 96))
            if not raw_cands and key.endswith("H"):
                raw_cands = self._server_engine.get_candidates(key[:-1] + "s", max_cands=max(cache_cap, 96))
            if raw_cands:
                cands = self._normalize_kosha_candidates(key, raw_cands, max_cands=cache_cap)
                self._cand_cache[key] = cands
                return json.loads(json.dumps(cands[:max_cands]))
            # Prefixed verb lookup via server Kosha (e.g. paripapracCa -> pari + papracCa -> DHATU:06.0149!)
            pref_hits: List[dict] = []
            for upa in UPASARGA_LIST_SLP1:
                if not key.startswith(upa) or len(key) <= len(upa) + 3:
                    continue
                rem = key[len(upa):]
                rem_cands = self._server_engine.get_candidates(rem, max_cands=16)
                for rc in rem_cands:
                    if rc.get("pada_kind") == "TINANTA" and rc.get("tinanta"):
                        rc_copy = json.loads(json.dumps(rc))
                        tin = rc_copy["tinanta"]
                        tin["upasargas_slp1"] = [upa] + list(tin.get("upasargas_slp1") or [])
                        did = tin.get("dhatu_id", "")
                        if did and did in self.dhatu_meta and not tin.get("root_slp1"):
                            tin["root_slp1"] = self.dhatu_meta[did].get("root_slp1", "")
                        pref_hits.append(rc_copy)
                if pref_hits:
                    break
            if pref_hits:
                pref_hits = self._normalize_kosha_candidates(key, pref_hits, max_cands=cache_cap)
                self._cand_cache[key] = pref_hits[:max_cands]
                return json.loads(json.dumps(pref_hits[:max_cands]))

        # Portable Vidyut Prakriya path
        cands: List[dict] = []
        seen = set()

        def push(c: dict) -> None:
            sig = json.dumps(c, sort_keys=True)
            if sig not in seen and len(cands) < max_cands:
                seen.add(sig)
                c = dict(c)
                c["candidate_id"] = f"c_{len(cands)}"
                cands.append(c)

        # 1. Avyayas
        if key in COMMON_AVYAYAS:
            push({
                "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": f"PRAT:{key}:1",
                    "vritti_flags": {"is_avyaya": True, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                    "pratipadika_linga": "AVY",
                    "pada_linga": "AVY",
                    "pada_vibhakti": 0,
                    "pada_vacana": 0,
                    "ontology_classes": [],
                },
            })

        # 2. Pronouns
        if key in PRONOUN_TABLE:
            for stem, lg, vib, vac in PRONOUN_TABLE[key]:
                push({
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": f"PRAT:{stem}:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                        "pratipadika_linga": lg.upper(),
                        "pada_linga": lg.upper(),
                        "pada_vibhakti": vib,
                        "pada_vacana": vac,
                        "ontology_classes": self._ont_names_for_stem(stem),
                    },
                })

        # 3. Verbs & Krdantas via Vidyut-verified portable index
        vidx = self._ensure_portable_verb_index()
        verb_hits = list(vidx.get(key, []))
        if not verb_hits:
            verb_hits = list(self._lookup_prefixed_verb(key, vidx))
        for h in verb_hits:
            push(h)
        # v7.5 WS-3B: Also inject Vidyut-verified SHATRI M/N.7.1 on -ti Lat 3SG verbs in portable mode
        if key.endswith("ti") and verb_hits:
            for h in verb_hits:
                if h.get("pada_kind") == "TINANTA":
                    tin = h.get("tinanta") or {}
                    if str(tin.get("lakara") or "").upper() == "LAT" and int(tin.get("purusha") or 1) == 1 and int(tin.get("vacana") or 1) == 1:
                        did = tin.get("dhatu_id", "")
                        upas = list(tin.get("upasargas_slp1") or [])
                        if did and key in self.derive_kridanta(did, "sati_shatr", "m", 7, 1, upasargas=upas):
                            root_s = tin.get("root_slp1") or (self.dhatu_meta.get(did) or {}).get("root_slp1", "")
                            for lg_s in ("M", "N"):
                                push({
                                    "pada_kind": "SUBANTA",
                                    "subanta": {
                                        "pratipadika_id": f"PRAT:{''.join(upas)}{root_s}:1",
                                        "vritti_flags": {"is_avyaya": False, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                                        "pratipadika_linga": "TRI",
                                        "pada_linga": lg_s,
                                        "pada_vibhakti": 7,
                                        "pada_vacana": 1,
                                        "ontology_classes": [],
                                        "kridanta_spec": {
                                            "dhatu_id": did,
                                            "root_slp1": root_s,
                                            "upasargas_slp1": upas,
                                            "krt_class": "shatr",
                                            "kridanta_class": "SHATRI",
                                        },
                                    },
                                })
                            break

        # 4. Subantas via Vidyut-verified stem recovery (prefer Amarakosha-grounded stems & longer suffixes!)
        sub_hits: List[Tuple[tuple, dict]] = []
        is_gen_pl_nam = key.endswith(("AnAm", "ARAm", "InAm", "IRAm", "UnAm", "URAm", "fRAm"))
        for suf, rep, lg, vib, vac in PORTABLE_SUBANTA_PATTERNS:
            if not key.endswith(suf) or len(key) <= len(suf):
                continue
            # v7.5 WS-1B: NEVER strip -Am as bogus f.2.1 on -AnAm/-ARAm/-InAm/-UnAm genitive plurals!
            if is_gen_pl_nam and suf == "Am":
                continue
            stem = key[:-len(suf)] + rep
            if not stem:
                continue
            in_ont = stem in self.ont_map
            # Guard empty-replacement consonant-stem V6.3 (sItAm -> sItA, NOT sIt) and bogus -as stems (parvataH -> parvata, NOT parvatas!)
            if rep in ("", "as") and not in_ont:
                continue
            if not in_ont and len(sub_hits) >= 4:
                continue
            derived = self.derive_subanta(stem, lg, vib, vac)
            if key in derived or (key.endswith("m") and (key[:-1] + "M") in derived):
                ont_tags = self._ont_names_for_stem(stem)
                is_kvip = _is_upapada_kvip_qualifier_stem(stem)
                if is_kvip and "O10_QUALITY_GUNA" not in ont_tags:
                    ont_tags = list(ont_tags) + ["O10_QUALITY_GUNA"]
                is_anim = any(t in ("O1_HUMAN_DEVA", "O2_ANIMAL_PRANI") for t in ont_tags)
                is_tri_adj = (stem in TRILINGA_BRIDGE_STEMS) or (
                    "O10_QUALITY_GUNA" in ont_tags and not is_anim
                )
                nat_lg = PORTABLE_NATIVE_LINGA.get(stem)
                if nat_lg is None and stem.endswith(("tA", "ikA", "itA")):
                    nat_lg = "f"
                if nat_lg is not None:
                    lg_pref = 0 if lg == nat_lg else 2
                elif (is_anim and lg == "m") or (is_tri_adj and lg == "m") or (not is_anim and not is_tri_adj and lg == "n"):
                    lg_pref = 0
                else:
                    lg_pref = 1
                rank = (0 if in_ont else 1, -len(suf), lg_pref, vib)
                sub_hits.append((rank, {
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": f"PRAT:{stem}:1",
                        "vritti_flags": {
                            "is_avyaya": False,
                            "is_kridanta": bool(is_kvip),
                            "is_taddhitanta": False,
                            "is_samasta_pada": ("H" in stem[:-1] or len(stem) >= 10 or (is_kvip and stem != "vidvas")),
                        },
                        "pratipadika_linga": (
                            "TRI" if (is_tri_adj or (not in_ont and nat_lg is None and key.endswith("am")))
                            else (nat_lg.upper() if nat_lg else lg.upper())
                        ),
                        "pada_linga": lg.upper(),
                        "pada_vibhakti": vib,
                        "pada_vacana": vac,
                        "ontology_classes": ont_tags,
                    },
                }))
        sub_hits.sort(key=lambda x: x[0])
        for _, cand_obj in sub_hits:
            push(cand_obj)

        # 5. Graceful OOV fallback (v7.5 WS-1B: explicit -AnAm/-ARAm -> m/n.6.3 & -Ani/-ARi -> n.1/2.3!)
        if not cands:
            if len(key) >= 6 and key.endswith(("AnAm", "ARAm")):
                stem = key[:-4] + "a"
                ont_tags = self._ont_names_for_stem(stem)
                for lg_s in ("M", "N"):
                    push({
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{stem}:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": (len(stem) >= 8)},
                            "pratipadika_linga": "TRI" if "O10_QUALITY_GUNA" in ont_tags else lg_s,
                            "pada_linga": lg_s,
                            "pada_vibhakti": 6,
                            "pada_vacana": 3,
                            "ontology_classes": ont_tags,
                        },
                    })
            elif len(key) >= 6 and key.endswith(("Ani", "ARi")):
                stem = key[:-3] + "a"
                ont_tags = self._ont_names_for_stem(stem)
                for vb_s in (1, 2):
                    push({
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{stem}:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": (len(stem) >= 8)},
                            "pratipadika_linga": "N",
                            "pada_linga": "N",
                            "pada_vibhakti": vb_s,
                            "pada_vacana": 3,
                            "ontology_classes": ont_tags,
                        },
                    })
            elif len(key) >= 4 and key.endswith("am"):
                # v7.6 Gap 6 OOV `-am` Dual-Gender Contract: guarantee any unseen/OOV `-am` token emits
                # BOTH M.2.1 AND N.1.1 / N.2.1 candidates so OOV `-am` nouns/adverbs never become 0-edge orphans!
                stem = key[:-1]
                ont_tags = self._ont_names_for_stem(stem)
                is_tri_adj = (stem in TRILINGA_BRIDGE_STEMS) or ("O10_QUALITY_GUNA" in ont_tags and "O1_HUMAN_DEVA" not in ont_tags)
                is_sam = ("H" in stem[:-1] or len(stem) >= 10)
                for lg_s, vb_s in (("N", 1), ("N", 2), ("M", 2)):
                    push({
                        "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": f"PRAT:{stem}:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": is_sam},
                            "pratipadika_linga": "TRI",
                            "pada_linga": lg_s,
                            "pada_vibhakti": vb_s,
                            "pada_vacana": 1,
                            "ontology_classes": ont_tags,
                        },
                    })
            else:
                stem = re.sub(r"(H|am|ena|Aya|At|asya|e|m)$", "a", key) if len(key) > 3 else key
                vib = 2 if key.endswith("m") else (1 if key.endswith("H") else 1)
                ont_tags = self._ont_names_for_stem(stem)
                is_tri_adj = (stem in TRILINGA_BRIDGE_STEMS) or ("O10_QUALITY_GUNA" in ont_tags and "O1_HUMAN_DEVA" not in ont_tags)
                push({
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": f"PRAT:{stem}:1",
                        "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": ("H" in stem[:-1] or len(stem) >= 10)},
                        "pratipadika_linga": "TRI" if is_tri_adj else "M",
                        "pada_linga": "M",
                        "pada_vibhakti": vib,
                        "pada_vacana": 1,
                        "ontology_classes": ont_tags,
                    },
                })

        self._cand_cache[key] = cands
        return json.loads(json.dumps(cands))

    def _has_grounded_analysis(self, tok: str) -> bool:
        """True if `tok` has a direct Kosha, pronoun, avyaya, verb, or Amarakosha-grounded subanta analysis."""
        key = normalize_final_anusvara_slp1(tok)
        if not key:
            return False
        if key in COMMON_AVYAYAS or key in PRONOUN_TABLE:
            return True
        if self._server_engine is not None and self._server_engine.get_candidates(key, max_cands=96):
            return True
        for suf, rep, lg, vib, vac in PORTABLE_SUBANTA_PATTERNS:
            if not key.endswith(suf) or len(key) <= len(suf):
                continue
            stem = key[:-len(suf)] + rep
            if stem in self.ont_map or stem in PORTABLE_NATIVE_LINGA or stem in TRILINGA_BRIDGE_STEMS:
                derived = self.derive_subanta(stem, lg, vib, vac)
                if key in derived or (key.endswith("m") and (key[:-1] + "M") in derived):
                    return True
        return False

    def _try_sandhi_split_8_2_66(self, tok: str) -> Optional[Tuple[str, str]]:
        """
        L0 External Visarga-to-`r` Sandhi Split (Panini 8.2.66 sasajuzo ruH):
        Splits `[non-a/A vowel] + r + [voiced]` (e.g. vAlmIkirmunipuNgavam -> vAlmIkiH + munipuNgavam)
        ONLY when the whole token has no grounded analysis and BOTH split halves are grounded!
        """
        key = normalize_final_anusvara_slp1(tok)
        if len(key) < 8 or self._has_grounded_analysis(key):
            return None
        for idx in range(3, len(key) - 3):
            if key[idx] != "r":
                continue
            if key[idx - 1] not in NON_A_VOWELS_SLP1:
                continue
            if key[idx + 1] not in VOICED_SLP1_INITIALS:
                continue
            left = key[:idx] + "H"
            right = key[idx + 1:]
            if self._has_grounded_analysis(left) and self._has_grounded_analysis(right):
                return left, right
        return None

    def _try_sandhi_split_8_3_34_ca(self, tok: str) -> Optional[List[str]]:
        """
        v7.5 WS-3D L0 External Visarga+ca Sandhi Split (Panini 8.3.34 + 8.4.40 + 6.1.88):
          - `samarTaSca` -> `['samarTaH', 'ca']`
          - `kaScEkapriyadarSanaH` -> `['kaH', 'ca', 'ekapriyadarSanaH']`
        Strictly fires ONLY when the whole token has no grounded analysis!
        """
        key = normalize_final_anusvara_slp1(tok)
        if len(key) < 5 or self._has_grounded_analysis(key):
            return None
        if key.endswith("Sca"):
            left = key[:-3] + "H"
            if self._has_grounded_analysis(left):
                return [left, "ca"]
        m = re.match(r"^([a-zA-Z]{1,16})ScE([a-zA-Z]{3,})$", key)
        if m:
            left = m.group(1) + "H"
            right = "e" + m.group(2)
            if self._has_grounded_analysis(left) and (self._has_grounded_analysis(right) or len(right) >= 6):
                return [left, "ca", right]
        return None

    def _is_verbal_or_avyaya_tok(self, tok: str) -> bool:
        key = normalize_final_anusvara_slp1(tok)
        if not key:
            return True
        if key in COMMON_AVYAYAS:
            return True
        cands = self.get_candidates(key, max_cands=6)
        if not cands:
            return False
        for c in cands:
            if c.get("pada_kind") == "TINANTA":
                return True
            sub = c.get("subanta") or {}
            vf = sub.get("vritti_flags") or {}
            ks = sub.get("kridanta_spec") or {}
            if vf.get("is_avyaya") or ks.get("kridanta_class") in ("KTVA_LYAP", "TUMUN"):
                return True
        return False

    def _try_auto_samasa_collapse_8_3_36(self, toks: List[str]) -> Tuple[List[str], List[dict]]:
        """
        L0 Auto-Samasa Collapse (Panini 8.3.36 vA Sari / 8.3.37 kupvoH):
        Safely collapses spaced internal-visarga `s`-stem Samasas (e.g. `tapaH + svADyAyanirataM`
        -> `tapaHsvADyAyaniratam`, `manaH + SAntiH` -> `manaHSAntiH`, `antaH + puram` -> `antaHpuram`)
        WITHOUT merging genuine standalone nouns/adverbs before finite verbs (`tapaH karoti`, `punaH paWati`)!
        """
        if len(toks) < 2:
            return list(toks), []

        out: List[str] = []
        ops: List[dict] = []
        i = 0
        while i < len(toks):
            t1 = toks[i]
            if i + 1 < len(toks) and t1 in INTERNAL_VISARGA_SAMASA_PREFIXES:
                t2 = toks[i + 1]
                if t2 and t2[0] in SUTRA_8_3_36_INITIALS and not self._is_verbal_or_avyaya_tok(t2):
                    t2_norm = normalize_final_anusvara_slp1(t2)
                    # Determine whether t2 is a compound-tail / adjectival pattern or bound prefix target
                    is_bound = t1 in BOUND_VISARGA_SAMASA_PREFIXES
                    t2_stem_guess = re.sub(r"(am|Am|ena|eRa|Aya|At|asya|AnAm|ezu|aH|iH|uH|AH|e|m|H)$", "", t2_norm)
                    has_tail_hint = any(
                        t2_stem_guess.endswith(h) or t2_norm.startswith(h)
                        for h in SAMASA_COMPOUND_TAIL_HINTS
                    )
                    merged_norm = t1 + t2_norm
                    merged_stem_guess = t1 + (t2_stem_guess + "a" if t2_norm.endswith(("am", "aH", "ena", "eRa", "Aya", "At", "asya", "e")) else t2_stem_guess)
                    is_known_merged = (merged_stem_guess in self.ont_map) or (
                        self._server_engine is not None and bool(self._server_engine.get_candidates(merged_norm, max_cands=96))
                    )
                    # Check gender/karaka-inconsistent orphan heuristic for free s-stem prefixes (tapaH, manaH, yaSaH...)
                    t2_cands = self.get_candidates(t2_norm, max_cands=4)
                    t2_is_non_neuter_mod = any(
                        c.get("pada_kind") == "SUBANTA"
                        and (c.get("subanta") or {}).get("pada_linga") in ("M", "F")
                        and (
                            len(t2_norm) >= 10
                            or (c.get("subanta") or {}).get("pratipadika_linga") == "TRI"
                            or "O10_QUALITY_GUNA" in ((c.get("subanta") or {}).get("ontology_classes") or [])
                        )
                        for c in t2_cands
                    )
                    if is_bound or is_known_merged or has_tail_hint or (t1 != "punaH" and t2_is_non_neuter_mod):
                        out.append(merged_norm)
                        ops.append({
                            "op": "auto_samasa_collapse",
                            "sutra": "8.3.36",
                            "from": [t1, t2],
                            "to": merged_norm,
                        })
                        i += 2
                        continue
            out.append(t1)
            i += 1
        return out, ops

    def build_vakya_record(self, text: str, disable_auto_samasa_collapse: Optional[bool] = None) -> dict:
        """Tokenize raw Devanagari/SLP1/IAST sentence into a v7/v6-compatible Vakya record with L0 Sandhi & Auto-Samasa."""
        text_slp1 = to_slp1(text)
        raw_toks = [normalize_final_anusvara_slp1(t) for t in re.split(r"\s+", text_slp1.strip()) if t]
        raw_toks = [t for t in raw_toks if t]

        sandhi_ops: List[dict] = []
        # Step 1: L0 External Visarga Sandhi Splits (8.2.66 r-split + 8.3.34 Sca / ScE split)
        split_toks: List[str] = []
        for tok in raw_toks:
            sp_ca = self._try_sandhi_split_8_3_34_ca(tok)
            if sp_ca is not None:
                split_toks.extend(sp_ca)
                sandhi_ops.append({
                    "op": "sandhi_split",
                    "sutra": "8.3.34",
                    "from": tok,
                    "to": sp_ca,
                })
                continue
            sp = self._try_sandhi_split_8_2_66(tok)
            if sp is not None:
                left, right = sp
                split_toks.extend([left, right])
                sandhi_ops.append({
                    "op": "sandhi_split",
                    "sutra": "8.2.66",
                    "from": tok,
                    "to": [left, right],
                })
            else:
                split_toks.append(tok)

        # Step 2: L0 Auto-Samasa Collapse (Panini 8.3.36 vA Sari), toggleable for ablation testing
        if disable_auto_samasa_collapse is None:
            disable_collapse = os.environ.get("PANINIGRAPH_DISABLE_AUTO_SAMASA_COLLAPSE", "").strip().lower() in ("1", "true", "yes")
        else:
            disable_collapse = bool(disable_auto_samasa_collapse)

        if not disable_collapse:
            final_toks, collapse_ops = self._try_auto_samasa_collapse_8_3_36(split_toks)
            sandhi_ops.extend(collapse_ops)
        else:
            final_toks = split_toks

        # Step 3: L0 External Voicing & Visarga-o Sandhi Normalization (8.2.39 -Ad -> -At; 6.1.114 ko/so/yo -> kaH/saH/yaH)
        _VOICED_INITIALS = set("aAiIuUfFxXeEoOgGjJqQdDbBnmyrlvh")
        _O_TO_H_PRONS = {"ko": "kaH", "so": "saH", "yo": "yaH"}
        norm_toks: List[str] = []
        for idx_t, tok in enumerate(final_toks):
            if (
                tok in _O_TO_H_PRONS
                and idx_t + 1 < len(final_toks)
                and final_toks[idx_t + 1]
                and final_toks[idx_t + 1][0] in _VOICED_INITIALS
            ):
                cand_h = _O_TO_H_PRONS[tok]
                norm_toks.append(cand_h)
                sandhi_ops.append({
                    "op": "sandhi_normalize",
                    "sutra": "6.1.114",
                    "from": tok,
                    "to": cand_h,
                })
                continue
            if (
                tok.endswith("Ad")
                and len(tok) >= 4
                and idx_t + 1 < len(final_toks)
                and final_toks[idx_t + 1]
                and final_toks[idx_t + 1][0] in _VOICED_INITIALS
            ):
                cand_t = tok[:-1] + "t"
                c_t = self.get_candidates(cand_t, max_cands=4)
                if any(c.get("pada_kind") == "SUBANTA" and int((c.get("subanta") or {}).get("pada_vibhakti") or 0) == 5 for c in c_t):
                    norm_toks.append(cand_t)
                    sandhi_ops.append({
                        "op": "sandhi_normalize",
                        "sutra": "8.2.39",
                        "from": tok,
                        "to": cand_t,
                    })
                    continue
            norm_toks.append(tok)
        final_toks = norm_toks

        tokens: List[dict] = []
        for clean in final_toks:
            if not clean:
                continue
            cands = self.get_candidates(clean)
            tokens.append({
                "token_id": f"t{len(tokens)}",
                "index": len(tokens),
                "surface_slp1": clean,
                "candidates": cands,
            })
        meta: Dict[str, Any] = {"sample_id": "bridge_live"}
        if sandhi_ops:
            meta["sandhi_ops"] = sandhi_ops
        return {
            "meta": meta,
            "text_slp1": " ".join(t["surface_slp1"] for t in tokens),
            "tokens": tokens,
        }

    # ---- Reverse Path: VakyaGraphDoc (vkg/1) -> Python Vidyut Recompiler ----
    def _select_entity_vibhakti(
        self,
        node: VakyaNode,
        doc: VakyaGraphDoc,
        node_by_id: Dict[str, VakyaNode],
        resolved_vibs: Dict[str, Tuple[int, str]],
    ) -> Tuple[int, str]:
        if node.id in resolved_vibs:
            return resolved_vibs[node.id]
        incoming = [e for e in doc.edges if e.target_id == node.id and not e.props.get("shared")]
        if not incoming:
            incoming = [e for e in doc.edges if e.target_id == node.id]
        if not incoming:
            vib = int(node.props.get("vibhakti") or 1)
            return vib, "2.3.46 (unattached default)"

        e = incoming[0]
        src = node_by_id.get(e.source_id)
        rel = e.relation
        src_mf = str(src.props.get("manifest", "")) if src else ""

        if e.props.get("abhihita"):
            if src and src_mf.startswith("sati_"):
                return 7, "2.3.37 (Sati-Saptami)"
            return 1, "2.3.46 (Abhihita Prathama)"

        if rel == "karta":
            if src_mf in ("krt_tavyat", "krt_aniyar") and doc.meta.get("krtya_karta_vib") == 6:
                return 6, "2.3.71 (Krtya Shashthi Karta)"
            if src_mf == "krt_lyut":
                has_lyut_karma = bool(src and any(e2.source_id == src.id and e2.relation == "karma" for e2 in doc.edges))
                if has_lyut_karma:
                    return 3, "2.3.18 / 2.3.66 (Ubhayapraptau Karmani -> Anukta Karta Tritiya)"
                return 6, "2.3.65 (Krdanta Shashthi Karta)"
            if src_mf.startswith("sati_"):
                return 7, "2.3.37 (Sati-Saptami Karta)"
            return 3, "2.3.18 (Anukta Karta Tritiya)"
        if rel == "karma":
            if src_mf in ("vish_trch", "vish_nvul", "krt_lyut"):
                return 6, "2.3.65 (Krdanta Shashthi Karma)"
            return 2, "2.3.2 (Anukta Karma Dvitiya)"
        if rel == "karana":
            return 3, "2.3.18 / 1.4.42 (Karana Tritiya)"
        if rel == "sampradana":
            return 4, "2.3.13 (Sampradana Chaturthi)"
        if rel == "prayojana":
            return 4, "2.3.15 (Tadarthya Chaturthi)"
        if rel == "apadana":
            return 5, "2.3.28 (Apadana Panchami)"
        if rel == "sambandha":
            if e.props.get("sub") == "nirdharana":
                meta_sub = str((e.props.get("meta") or {}).get("sub_relation") or "")
                if "saptami" in meta_sub or int(node.props.get("vibhakti") or 0) == 7:
                    return 7, "2.3.41 (Nirdharana Saptami)"
                return 6, "2.3.41 (Nirdharana Shashthi)"
            return 6, "2.3.50 (Shashthi Sambandha)"
        if rel == "adhikarana":
            return 7, "2.3.36 (Adhikarana Saptami)"
        if rel == "hetu":
            return 3, "2.3.23 (Hetu Tritiya)"
        if rel == "sambodhana":
            return 8, "2.3.47 (Sambodhana)"
        if rel == "kriyavisheshana":
            return 2, "Kriyavisheshana (Napumsaka Dvitiya)"
        if rel == "visheshana" and src and src.kind == "entity":
            hv, _ = self._select_entity_vibhakti(src, doc, node_by_id, resolved_vibs)
            return hv, "Visheshana Agreement"
        vib = int(node.props.get("vibhakti") or 1)
        return vib, f"preserved ({rel})"

    def recompile_doc(self, doc: VakyaGraphDoc, script: str = "deva") -> dict:
        """Synthesize Sanskrit forms for every node in a VakyaGraphDoc via Rust vidyut.prakriya."""
        doc_script = doc.meta.get("script", "deva")
        node_by_id = {n.id: n for n in doc.nodes}
        resolved_vibs: Dict[str, Tuple[int, str]] = {}
        trace: List[dict] = []
        manifested_slp1_words: List[str] = []
        matched = 0
        total = 0

        # Precompute entity vibhaktis
        for n in doc.nodes:
            if n.kind == "entity":
                resolved_vibs[n.id] = self._select_entity_vibhakti(n, doc, node_by_id, resolved_vibs)

        for n in doc.nodes:
            p = n.props
            orig_surf = str(p.get("surface") or "")
            orig_slp1 = normalize_final_anusvara_slp1(to_slp1(orig_surf)) if orig_surf else ""
            derived_slp1 = orig_slp1
            sutra = ""

            if n.kind == "avyaya":
                derived_slp1 = normalize_final_anusvara_slp1(to_slp1(str(p.get("surface") or p.get("norm") or n.id)))
                sutra = "1.1.37 (Avyaya)"
            elif n.kind == "entity":
                if p.get("virtual"):
                    vmode = p["virtual"] if isinstance(p.get("virtual"), str) else "inferred"
                    derived_slp1 = orig_slp1 or f"[{to_slp1(str(p.get('stem') or n.id))}]"
                    sutra = f"Adhyahara Entity (virtual={vmode})"
                else:
                    stem_slp1 = to_slp1(str(p.get("stem") or orig_surf or n.id))
                    linga = str(p.get("linga") or "m")
                    vac_int = VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0) + 1
                    vib_int, sutra = resolved_vibs[n.id]
                    forms = self.derive_subanta(stem_slp1, linga, vib_int, vac_int)
                    if orig_slp1 and orig_slp1 in forms:
                        derived_slp1 = orig_slp1
                    elif forms:
                        derived_slp1 = forms[0]
            else:
                # kriya.primary | kriya.sub | kriya.visheshana
                if p.get("virtual"):
                    derived_slp1 = "[asti]"
                    sutra = "Adhyahara (Implied Copula)"
                else:
                    did = self.resolve_dhatu_id(str(p.get("dhatu") or p.get("root") or ""))
                    mf = str(p.get("manifest") or ("tin_kartari" if n.kind == "kriya.primary" else "sub_ktva"))
                    upas = [to_slp1(u) for u in str(p.get("prefix") or "").split("+") if u]
                    sanadi = list(p.get("sanadi") or [])
                    if mf.startswith("tin_") and did:
                        abhi = "KARMA" if mf == "tin_karmani" else ("BHAVA" if mf == "tin_bhave" else "KARTA")
                        lak = str(p.get("lakara") or "Lat")
                        pur = PURUSHA_TO_IDX.get(str(p.get("purusha", "prathama")), 0) + 1
                        vac = VACANA_TO_IDX.get(str(p.get("vacana", "sg")), 0) + 1
                        # Agreement with abhihita entity if present
                        abhi_edge = next((e for e in doc.edges if e.source_id == n.id and e.props.get("abhihita")), None)
                        if abhi_edge and abhi_edge.target_id in node_by_id:
                            ae = node_by_id[abhi_edge.target_id]
                            if ae.kind == "entity":
                                vac = VACANA_TO_IDX.get(str(ae.props.get("vacana", "sg")), vac - 1) + 1
                                st_slp = to_slp1(str(ae.props.get("stem") or ""))
                                if st_slp == "asmad":
                                    pur = 3
                                elif st_slp == "yuzmad":
                                    pur = 2
                        forms = self.derive_tinanta(did, abhi, lak, pur, vac, upas, sanadi, pada_pref=str(p.get("pada") or ""))
                        sutra = f"3.4.69 / {lak} ({mf})"
                        if orig_slp1 and orig_slp1 in forms:
                            derived_slp1 = orig_slp1
                        elif forms:
                            derived_slp1 = forms[0]
                    elif did:
                        # Krdanta (sub / sati / visheshana / primary krdanta)
                        lg, vib, vac = None, None, None
                        if mf.startswith("sati_"):
                            sati_edge = next((e for e in doc.edges if e.source_id == n.id and e.relation in ("karta", "karma")), None)
                            he = node_by_id.get(sati_edge.target_id) if sati_edge else None
                            lg = str(he.props.get("linga", "m")) if he else "m"
                            vac = VACANA_TO_IDX.get(str(he.props.get("vacana", "sg")), 0) + 1 if he else 1
                            vib = 7
                            sutra = f"2.3.37 ({mf})"
                        elif n.kind == "kriya.visheshana":
                            sam_edge = next((e for e in doc.edges if e.source_id == n.id and e.relation == "samanadhikarana"), None)
                            he = node_by_id.get(sam_edge.target_id) if sam_edge else None
                            lg = str(he.props.get("linga", "m")) if he else "m"
                            vac = VACANA_TO_IDX.get(str(he.props.get("vacana", "sg")), 0) + 1 if he else 1
                            vib = resolved_vibs.get(he.id, (1, ""))[0] if he else 1
                            sutra = f"Samanadhikarana ({mf})"
                        elif mf.startswith("krt_"):
                            abhi_edge = next((e for e in doc.edges if e.source_id == n.id and e.props.get("abhihita")), None)
                            he = node_by_id.get(abhi_edge.target_id) if abhi_edge else None
                            lg = "n" if mf == "krt_lyut" else (str(he.props.get("linga", "m")) if he else "m")
                            vac = 1 if mf == "krt_lyut" else (VACANA_TO_IDX.get(str(he.props.get("vacana", "sg")), 0) + 1 if he else 1)
                            vib = 1
                            sutra = f"Krdanta Primary ({mf})"
                        else:
                            sutra = "3.4.21 / 7.1.37 / 3.3.10 (Avyaya Krdanta)"
                        forms = self.derive_kridanta(did, mf, lg, vib, vac, upas, sanadi)
                        if orig_slp1 and orig_slp1 in forms:
                            derived_slp1 = orig_slp1
                        elif forms:
                            derived_slp1 = forms[0]

            is_virt = bool(p.get("virtual"))
            if derived_slp1 and not is_virt:
                manifested_slp1_words.append(derived_slp1)
            is_match = is_virt or (not orig_slp1) or (derived_slp1 == orig_slp1)
            if orig_slp1 and not is_virt:
                total += 1
                if is_match:
                    matched += 1

            disp_out = to_deva(derived_slp1) if script == "deva" else derived_slp1
            trace.append({
                "node_id": n.id,
                "kind": n.kind,
                "input_surface": orig_surf,
                "manifested_slp1": derived_slp1,
                "manifested": disp_out,
                "matches_input": is_match,
                "sutra": sutra,
            })

        sent_slp1 = " ".join(manifested_slp1_words)
        sent_deva = to_deva(sent_slp1)
        return {
            "sentence_slp1": sent_slp1,
            "sentence_deva": sent_deva,
            "sentence": sent_deva if script == "deva" else sent_slp1,
            "trace": trace,
            "validation": {
                "matched": matched,
                "total": total,
                "is_exact": matched == total,
                "diffs": [t for t in trace if not t["matches_input"]],
            },
        }


# ============================================================================
# 3. UNIFIED MULTI-MODEL AI <-> VAKYAGRAPH DSL BRIDGE
# ============================================================================
@dataclass
class BridgeResult:
    docs: List[VakyaGraphDoc]
    vkg_text: str
    predictions: List[dict]
    recompiled: List[dict] = field(default_factory=list)
    validation: Optional[ValidationResult] = None


def _convert_doc_script(doc: VakyaGraphDoc, target_script: str) -> VakyaGraphDoc:
    """Convert text fields in a VakyaGraphDoc between 'slp1' and 'deva' cleanly."""
    conv = to_deva if target_script == "deva" else to_slp1
    meta = dict(doc.meta)
    if meta.get("text"):
        meta["text"] = conv(str(meta["text"]))
    if target_script == "deva":
        meta.pop("script", None)
    else:
        meta["script"] = "slp1"

    new_nodes: List[VakyaNode] = []
    for n in doc.nodes:
        p = dict(n.props)
        for fk in ("root", "prefix", "stem", "surface", "norm"):
            if p.get(fk):
                p[fk] = conv(str(p[fk]))
        new_nodes.append(VakyaNode(id=n.id, kind=n.kind, props=p, line_no=n.line_no))

    return VakyaGraphDoc(
        version=doc.version,
        meta=meta,
        nodes=new_nodes,
        edges=[VakyaEdge(e.source_id, e.target_id, e.relation, dict(e.props), e.line_no) for e in doc.edges],
        line_no=doc.line_no,
    )


class VakyaAIBridge:
    """
    Full Python communication bridge uniting:
      - PaniniGraphV7Runner (v7.2 / v7.1 / v7.0 ONNX)
      - Optional PaniniGraphPipeline (v6.0 Main + Samasa ONNX)
      - VidyutBridgeEngine (Rust Vidyut Prakriya + Lipi + optional Kosha)
      - VakyaGraph DSL (vkg/1) serializer, validator & Vidyut recompiler
    """

    def __init__(
        self,
        v7_runner: Any = None,
        v6_pipeline: Any = None,
        vidyut_engine: Optional[VidyutBridgeEngine] = None,
        v7_revision: str = "v7.6",
    ):
        self.v7_runner = v7_runner
        self.v6_pipeline = v6_pipeline
        self.v7_revision = v7_revision
        if vidyut_engine is not None:
            self.vidyut = vidyut_engine
        else:
            dm = getattr(v7_runner, "dhatu_meta", None) or {}
            om = getattr(v7_runner, "ont_map", None) or getattr(v6_pipeline, "ontology_map", None) or {}
            self.vidyut = VidyutBridgeEngine(dhatu_meta=dm, ont_map=om)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "CodeIsAbstract/PaniniGraph-70M",
        v7_revision: str = "v7.6",
        backend: str = "onnx_int8",
        enable_v6_samasa: bool = False,
        kosha_dir: Optional[Union[str, Path]] = None,
    ) -> "VakyaAIBridge":
        from v7_factorizer_solver import PaniniGraphV7Runner  # type: ignore

        v7 = PaniniGraphV7Runner.from_pretrained(repo_id=repo_id, backend=backend, revision=v7_revision)
        v6 = None
        if enable_v6_samasa:
            from inference import PaniniGraphPipeline  # type: ignore
            v6 = PaniniGraphPipeline.from_pretrained(repo_id=repo_id, backend=backend, revision="v6.0")
        vidyut = VidyutBridgeEngine(dhatu_meta=v7.dhatu_meta, ont_map=v7.ont_map, kosha_dir=kosha_dir)
        return cls(v7_runner=v7, v6_pipeline=v6, vidyut_engine=vidyut, v7_revision=v7_revision)

    def prediction_to_doc(
        self,
        rec: dict,
        pred: dict,
        script: str = "deva",
        include_shared: bool = True,
        samasa_preds: Optional[Dict[int, dict]] = None,
        ai_model: Optional[str] = None,
    ) -> VakyaGraphDoc:
        """Convert any (rec, pred) from v7 or v6 (+ optional Samasa predictions) into a validated VakyaGraphDoc."""
        model_tag = ai_model if ai_model is not None else f"PaniniGraph-{self.v7_revision}"
        doc = from_v7_prediction(rec, pred, include_shared=include_shared, ai_model=model_tag)

        # Attach Adhyahara predictions cleanly into doc.meta
        if pred.get("adhyahara_predictions"):
            doc.meta["adhyahara"] = pred["adhyahara_predictions"]

        # Attach Samasa ONNX compound metadata onto matching entity nodes
        if samasa_preds:
            for tidx, sm_info in samasa_preds.items():
                if 0 <= tidx < len(doc.nodes):
                    n = doc.nodes[tidx]
                    n_meta = dict(n.props.get("meta") or {})
                    n_meta["samasa"] = sm_info
                    n.props["meta"] = n_meta

        if script == "deva":
            doc = _convert_doc_script(doc, "deva")
        return doc

    def prediction_to_vkg(
        self,
        rec: dict,
        pred: dict,
        script: str = "deva",
        include_shared: bool = True,
        include_meta: bool = True,
        samasa_preds: Optional[Dict[int, dict]] = None,
        ai_model: Optional[str] = None,
    ) -> str:
        doc = self.prediction_to_doc(
            rec, pred, script=script, include_shared=include_shared,
            samasa_preds=samasa_preds, ai_model=ai_model,
        )
        return dump_vkg(doc, include_layout=False, include_meta=include_meta)

    def parse_record(
        self,
        rec: dict,
        mode: str = "dag",
        engine: str = "v7",
        script: str = "deva",
        include_meta: bool = True,
        recompile_check: bool = False,
        emit_arthapatti: bool = False,
    ) -> BridgeResult:
        """Run AI model(s) on a pre-built Vakya record and emit validated VakyaGraph DSL."""
        samasa_preds: Optional[Dict[int, dict]] = None
        if engine == "v6":
            if self.v6_pipeline is None:
                raise RuntimeError("v6_pipeline is not loaded (pass enable_v6_samasa=True)")
            pred = self.v6_pipeline.parse_record(rec)
            samasa_preds = pred.get("samasa_predictions")
            model_tag = "PaniniGraph-v6.0"
        else:
            if self.v7_runner is None:
                raise RuntimeError("v7_runner is not loaded")
            pred = self.v7_runner.parse_record(rec, mode=mode, emit_arthapatti=emit_arthapatti)
            model_tag = f"PaniniGraph-{self.v7_revision}"
            if self.v6_pipeline is not None:
                try:
                    v6_out = self.v6_pipeline.parse_record(rec)
                    if v6_out.get("samasa_predictions"):
                        samasa_preds = v6_out["samasa_predictions"]
                except Exception:
                    pass

        doc = self.prediction_to_doc(
            rec, pred,
            script=script,
            include_shared=(mode == "dag"),
            samasa_preds=samasa_preds,
            ai_model=model_tag,
        )
        recompiled: List[dict] = []
        if recompile_check:
            rc = self.vidyut.recompile_doc(doc, script=script)
            recompiled.append(rc)
            doc.meta["vidyut_recompiled"] = rc["sentence"]
            doc.meta["vidyut_exact"] = rc["validation"]["is_exact"]

        vkg_text = dump_vkg(doc, include_layout=False, include_meta=include_meta)
        val = validate_vkg(vkg_text)
        return BridgeResult(docs=[doc], vkg_text=vkg_text, predictions=[pred], recompiled=recompiled, validation=val)

    def parse_text(
        self,
        text: str,
        mode: str = "dag",
        engine: str = "v7",
        script: str = "deva",
        include_meta: bool = True,
        recompile_check: bool = False,
        disable_auto_samasa_collapse: Optional[bool] = None,
        emit_arthapatti: bool = False,
    ) -> BridgeResult:
        """End-to-end: Raw Sanskrit text (single or multi-sentence) -> Vidyut -> AI -> validated vkg/1."""
        sentences = split_into_vakyas(text)
        docs: List[VakyaGraphDoc] = []
        preds: List[dict] = []
        recompiled: List[dict] = []
        for s in sentences:
            rec = self.vidyut.build_vakya_record(s, disable_auto_samasa_collapse=disable_auto_samasa_collapse)
            res = self.parse_record(
                rec, mode=mode, engine=engine, script=script,
                include_meta=include_meta, recompile_check=recompile_check,
                emit_arthapatti=emit_arthapatti,
            )
            docs.extend(res.docs)
            preds.extend(res.predictions)
            recompiled.extend(res.recompiled)
        vkg_text = dump_vkg(docs, include_layout=False, include_meta=include_meta)
        val = validate_vkg(vkg_text)
        return BridgeResult(docs=docs, vkg_text=vkg_text, predictions=preds, recompiled=recompiled, validation=val)

    def recompile_vkg(self, vkg_text: str, script: str = "deva") -> Tuple[ValidationResult, List[dict]]:
        """Reverse path: validate `.vkg` and synthesize Sanskrit sentence(s) via Python Vidyut."""
        val = validate_vkg(vkg_text)
        if not val.ok:
            return val, []
        out = [self.vidyut.recompile_doc(doc, script=script) for doc in val.docs]
        return val, out


# ============================================================================
# 4. CLI
# ============================================================================
def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Python Vidyut + PaniniGraph AI <-> VakyaGraph DSL (vkg/1) Bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="Parse Sanskrit text via Vidyut + PaniniGraph AI -> .vkg")
    p_parse.add_argument("text", help="Sanskrit text (Devanagari, SLP1, or IAST)")
    p_parse.add_argument("--revision", default="v7.6", help="HF tag/revision (default: v7.6)")
    p_parse.add_argument("--backend", default="onnx_int8", choices=["onnx_int8", "onnx_web_int8", "onnx_fp32"])
    p_parse.add_argument("--engine", default="v7", choices=["v7", "v6"])
    p_parse.add_argument("--mode", default="dag", choices=["dag", "full", "raw"])
    p_parse.add_argument("--script", default="deva", choices=["deva", "slp1"])
    p_parse.add_argument("--samasa", action="store_true", help="Also run v6.0 Samasa ONNX compound analyzer")
    p_parse.add_argument("--recompile", action="store_true", help="Verify via Python Vidyut recompiler")
    p_parse.add_argument("--emit-arthapatti", action="store_true", help="Emit virtual: arthapatti intermediate Visheshya nodes for substantivized 2.3.41 qualifiers (ISSUE-0004)")
    p_parse.add_argument("--no-auto-samasa-collapse", action="store_true", help="Disable L0 8.3.36 Auto-Samasa Collapse (ablation mode)")
    p_parse.add_argument("--no-meta", action="store_true")
    p_parse.add_argument("-o", "--output", type=Path, default=None)

    p_rec = sub.add_parser("recompile", help="Synthesize Sanskrit sentence(s) from a .vkg file via Python Vidyut")
    p_rec.add_argument("vkg_file", type=Path)
    p_rec.add_argument("--revision", default="v7.6")
    p_rec.add_argument("--script", default="deva", choices=["deva", "slp1"])
    p_rec.add_argument("--trace", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "parse":
        bridge = VakyaAIBridge.from_pretrained(
            v7_revision=args.revision,
            backend=args.backend,
            enable_v6_samasa=(args.samasa or args.engine == "v6"),
        )
        res = bridge.parse_text(
            args.text,
            mode=args.mode,
            engine=args.engine,
            script=args.script,
            include_meta=not args.no_meta,
            recompile_check=args.recompile,
            disable_auto_samasa_collapse=True if args.no_auto_samasa_collapse else None,
            emit_arthapatti=bool(args.emit_arthapatti),
        )
        if not res.validation or not res.validation.ok:
            for err in (res.validation.errors if res.validation else []):
                print(f"ERR {err}", file=sys.stderr)
            return 1
        if args.output:
            args.output.write_text(res.vkg_text, encoding="utf-8")
            print(f"Wrote {args.output} ({len(res.docs)} vakya)", file=sys.stderr)
        else:
            sys.stdout.write(res.vkg_text)
        return 0

    if args.cmd == "recompile":
        from huggingface_hub import hf_hub_download

        dm = json.loads(Path(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "v7_dhatu_meta.json", revision=args.revision)).read_text(encoding="utf-8"))
        om = json.loads(Path(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "amarakosha_ontology.json", revision=args.revision)).read_text(encoding="utf-8"))
        bridge = VakyaAIBridge(vidyut_engine=VidyutBridgeEngine(dhatu_meta=dm, ont_map=om))
        val, results = bridge.recompile_vkg(args.vkg_file.read_text(encoding="utf-8"), script=args.script)
        if not val.ok:
            for err in val.errors:
                print(f"ERR {err}", file=sys.stderr)
            return 1
        for idx, rc in enumerate(results, 1):
            v = rc["validation"]
            print(f"[Vakya #{idx}] {rc['sentence']}  (match: {v['matched']}/{v['total']}, exact={v['is_exact']})")
            if args.trace:
                for t in rc["trace"]:
                    mark = "OK" if t["matches_input"] else "DIFF"
                    print(f"  {mark:4s} {t['node_id']:4s} ({t['kind']:16s}): {t['manifested']}  <- {t['sutra']}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
