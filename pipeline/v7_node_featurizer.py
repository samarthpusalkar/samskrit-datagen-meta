#!/usr/bin/env python3
"""
v7_node_featurizer.py — Unified Pure Order-Invariant Node Featurizer for PaniniGraph v7.

Shared across:
  - stage5_build_v7_tuples.py (dataset mining)
  - stage6_train_v7.py (training)
  - v7_factorizer_solver.py (deterministic Stage 1/2/4 Paninian Factorizer & Global Solver)
  - verify_v7_13family.py (13-family stress audit & 204-permutation regression suite)

Key v7 Guarantees:
  1. ZERO position features (no token index, no distance, no left/right bias).
  2. Full Kridanta voice & transitivity parity (Gate V7-2):
     `node_karmakatva_id` & `node_abhihita_id` populated for ALL Kridantas (including
     Panini 3.4.72 Akarmaka/gatyartha active `kta` like `gataH`, `udite`, `sidDe`!).
  3. Compound Uttarapada tail grounding (Panini 2.4.26):
     `node_compound_tail_id` + ontology fallback for OOV Samasas (`rAjaputra->putra`,
     `sarvasampad->sampad`, `rAtriBojana->Bojana`).
  4. Upasarga 1.4.48 (`upa/anu/aDi/A+vas`, `aDi+SI/sTA/As`) and 1.4.52 (`nic` causative)
     effective karmakatva calculation.
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from inference import MAX_CHARS, canonicalize_slp1_surface, encode_chars
from paninigraph_model import (
    ABHIHITA_TO_ID,
    KARMAKATVA_TO_ID,
    KRT_CLASS_TO_ID,
    LINGA_BASE_TO_ID,
    LINGA_USED_TO_ID,
    ONTOLOGY_LIST,
    ONTOLOGY_TO_ID,
    SANADI_TO_ID,
    UPASARGA_TO_ID,
)

# Panini 3.4.72: gatyarthAkarmakaSlizazINsTAsavasajanaruhajIryatiByaSca
# Kta participle on these roots is ACTIVE (abhihita = KARTA), NOT passive!
PANINI_3_4_72_ROOTS = {
    "gam", "gamlx", "gaml", "yA", "i", "iR", "iN", "ik", "cal", "car", "vraj", "pad",
    "sTA", "As", "SI", "SIN", "vas", "jan", "janI", "ruh", "Sliz", "jF", "jf",
    "pat", "patlx", "BU", "as", "vft", "vfD", "siD", "sidD", "viS", "sf", "plu",
    "dru", "DAv", "kram", "tF", "tf", "svap", "mf", "jIv", "has", "rud", "krIq",
    "tuz", "kup", "BI", "lajj", "rAj", "SuB", "dIp", "BAs", "naS", "ram", "sAd",
    "sad", "Sram", "klam", "mfz", "kzuB", "sru", "syand", "prAp", "Ap", "nam",
    "kas", "vi+kas", "Bram", "ud+i", "A+gam", "pra+viS", "ni+vas", "upa+viS", "prati+sTA",
}

# Panini 1.4.48 (upAnvaDyANvasaH) & 1.4.46 (aDiSINsTAsAM karma)
UPASARGA_1_4_48_SET = {"upa", "anu", "aDi", "A", "AN"}
UPASARGA_1_4_46_ROOTS = {"SI", "SIN", "sTA", "As"}

# Verbal Kridanta classes that act as live Kriyas taking Karaka arguments
VERBAL_KRT_CLASSES = {
    "KTA", "KTAVATU", "SHATRI", "SHANAC", "KTVA_LYAP", "TUMUN",
    "KRITYA_TAVYAT_ANIYAR_YAT", "TRIN_NVUL",
}

# Panini 2.3.41 (yataSca nirDAraRam): superlative / comparative / selectional O10 adjective heads
SUPERLATIVE_ADJ_STEMS = {
    "vara", "pravara", "sattama", "SrezWa", "uttama", "varizWa", "pramuKa", "aDama", "jyezWa", "kanizWa",
    "garizWa", "laGizWa", "balizWa", "pavitratama", "unnatatama", "mahattama",
    "priyatama", "SrezWatama", "uttamatama", "prADAnyA", "pramuKatama", "agrya",
    "muKya", "viSizwa", "nikfzwa", "praveka", "uttara", "para", "parama",
}

# Concrete non-adjective nouns / pronouns ending in -in/-min/-mat/-vat that must NOT trigger possessive Taddhita flag
POSSESSIVE_TADDHITA_NOUN_EXCLUSIONS = {
    "pakzin", "hastin", "karin", "mantrin", "svAmin", "Silpin", "paTin",
    "grAmin", "hanumat", "marut", "parvata", "padmin", "saKin", "aSvin",
    "Bavat", "himavat", "sarasvat", "sAraTin",
}

# v7.4 ISSUE-0004: Upapada-Kvip (3.2.61) & Trilinga qualifier stems (visheshya-nighna)
# Carry O10_QUALITY_GUNA + is_kridanta=1 (+ is_samasta_pada=1 for compounds) so Head 2 & the solver
# recognize them as attributive qualifiers rather than pure concrete group nouns!
UPAPADA_KVIP_QUALIFIER_STEMS = {
    "vAgvid", "vedavid", "Darmavid", "tattvavid", "sarvavid", "SAstravid",
    "nyAyavid", "brahmavid", "Atmavid", "yogavid", "kalAvid", "kAlavid",
    "duzkft", "sukft", "pApakft", "puRyakft", "satyakft", "Darmakft",
    "sarvajYa", "DarmajYa", "vedajYa", "kftajYa", "tattvajYa", "SAstrajYa", "lokajYa",
    "vidvas",
}

# Pure concrete group nouns that serve as canonical Visheshya heads under 2.3.41 Nirdharana
CONCRETE_GROUP_NOUN_STEMS = {
    "jana", "nara", "muni", "fzi", "deva", "kavi", "dvija", "brAhmaRa",
    "kzatriya", "rAjan", "nfpa", "CAtra", "Sizya", "bAla", "bAlaka",
    "vIra", "SUra", "sEnika", "sajjana", "durjana", "prajA",
    "mfga", "paSu", "Kaga", "pakzin", "gaja", "aSva", "siMha", "vfkza",
    "nadI", "parvata", "nagara", "grAma", "SAstra", "veda", "granTa",
}

UPAPADA_KVIP_EXCLUSIONS = {
    "yajYa", "mahAyajYa", "devayajYa", "pitfyajYa", "brahmayajYa", "BUtayajYa",
    "aSvameDayajYa", "vidyA", "prajYA", "saMjYA", "AjYA", "pratijYA",
}


def is_upapada_kvip_qualifier_stem(stem: str) -> bool:
    """Detects Upapada-Kvip (-vid/-kft/-jYa, Panini 3.2.61) & vidvas Trilinga qualifier stems."""
    st = (stem or "").strip()
    if not st or st in CONCRETE_GROUP_NOUN_STEMS or st in UPAPADA_KVIP_EXCLUSIONS:
        return False
    if st in UPAPADA_KVIP_QUALIFIER_STEMS:
        return True
    if len(st) >= 5 and st.endswith(("vid", "kft", "jYa")) and not st.endswith("yajYa"):
        return True
    return False


def is_upapada_kvip_qualifier_node(node: dict) -> bool:
    return is_upapada_kvip_qualifier_stem(node.get("stem_slp1") or "")


def is_superlative_adj_node(node: dict) -> bool:
    """Detects Panini 2.3.41 superlative/selectional O10 adjective heads."""
    st = node.get("stem_slp1") or ""
    if st in SUPERLATIVE_ADJ_STEMS:
        return True
    if len(st) >= 6 and (st.endswith("tama") or st.endswith("izWa") or st.endswith("Iyas")):
        return True
    return False


def is_possessive_taddhita_adj_node(node: dict) -> bool:
    """
    Detects productive Paninian possessive Taddhita adjectives (5.2.94 matup, 5.2.102 vini, 5.2.115 ini):
    -vin (tapasvin, yaSasvin, tejasvin, meDAvin), -min, -mat (budDimat, SrImat),
    -vat (guRavat, balavat, Danavat), and non-animal/non-noun -in (yogin, jYAnin, vratin, Danin).
    """
    st = node.get("stem_slp1") or ""
    if len(st) < 5 or st in POSSESSIVE_TADDHITA_NOUN_EXCLUSIONS:
        return False
    ont = node.get("node_ont_mh")
    if ont is not None and (
        ont[ONTOLOGY_TO_ID["O2_ANIMAL_PRANI"]] > 0.5
        or ont[ONTOLOGY_TO_ID["O6_PLACE_SPACE"]] > 0.5
        or ont[ONTOLOGY_TO_ID["O8_PATH_ADHVA"]] > 0.5
    ):
        return False
    if st.endswith(("vin", "min", "mat", "vat")):
        return True
    if st.endswith("in") and not st.endswith(("din", "pin")):
        return True
    return False


# High-frequency Trilinga / quality / Bahuvrihi adjective stems for compat flag 3
TRILINGA_ADJ_STEMS = {
    "vara", "pravara", "sattama", "nIla", "sundara", "maDura", "satya", "priya", "uttama", "SrezWa", "varizWa", "pramuKa", "aDama",
    "agrya", "muKya", "jyezWa", "kanizWa", "nirata", "rata", "yukta", "parAyaRa", "tatpara", "Asakta", "asakta", "sakta",
    "aBiyukta", "saMyukta", "niyukta", "anvita", "upeta", "sampanna", "tapasvin", "rahita", "hIna", "sahita", "sameta",
    "samarTa", "Adya", "ekapriyadarSana", "priyadarSana",
    "mahat", "mahAn", "vIra", "SUra", "sADu", "dIrGa", "hrasva", "kfzRa", "Sukla", "rakta", "pIta",
    "harita", "navIna", "purARa", "nUtana", "uttara", "pUrva", "dakziRa", "paScima",
    "sarva", "viSva", "anya", "eka", "dvi", "tri", "catur", "bahu", "alpa",
    "SIGra", "manda", "tIvra", "mfdu", "kaWina", "sTUla", "sUkzma", "SuBa", "aSuBa",
    "pApa", "puRya", "hita", "ahita", "yogyA", "yogya", "kuSala", "nipuRa", "vidvas",
    "paRqita", "mUrKa", "Dfzwa", "SAnta", "krudDa", "prIta", "duHKita", "suKita",
    "kARa", "KaYja", "baDira", "anDa", "pavitra", "pavitratama", "unnatatama",
    "supta", "alasa", "avidya", "vAgvid", "vedavid", "Darmavid", "tattvavid", "sarvavid", "duzkft", "DarmajYa", "sarvajYa",
    "pItAmbara", "caturBuja", "nIlakaRWa", "mahAbAhu", "daSAnana", "jitendriya",
    "kftakftya", "prAptakAla", "rAjaputra", "DarmAtman", "mahAtman",
}

# Known Bahuvrihi / exocentric compound markers (supplemented by structural 2.2.24 vs 2.4.26 gender-divergence detector!)
BAHUVRIHI_STEMS = {
    "pItAmbara", "caturBuja", "nIlakaRWa", "mahAbAhu", "daSAnana", "jitendriya",
    "kftakftya", "DarmAtman", "mahAtman", "cakrapARi", "SUlapARi", "vIRApARi",
    "padmanABa", "kamalanayana", "candramuKa", "rAjIvalocana", "saPala", "niHsva",
    "aputra", "sapatnIka", "sabAnDava", "vItaBaya", "gataprARa", "labDakAma",
    "ekapriyadarSana", "priyadarSana",
}

# Panini 1.4.33 (rucyarthAnAM prIyamARaH) & 1.4.34-37 Sampradana-expecting roots
RUCYARTHA_1_4_33_ROOTS = {"ruc", "svad", "hary", "svAd"}
SAMPRADANA_EXPECTING_ROOTS = {
    "ruc", "svad", "hary", "SlAG", "hnu", "Sap", "spfh", "kruD", "druh", "Irzy", "asUy", "dA",
}

# v7.6 Universal Kosha Fixed-Gender Table (replaces static 30-word Bahuvrihi whitelist!)
# Loaded dynamically from `v7_kosha_fixed_linga.json` (~76,507 single-gender Kosha Basic stems:
# 36,719 N-only, 31,816 F-only, 7,972 M-only). By contrapositive of Panini 2.4.26, ANY compound
# whose Uttarapada is N-only or F-only in Kosha, when inflected in a divergent gender (m.1.1 -aH,
# f.1.1 -A/-I), is deterministically an exocentric 2.2.24 Bahuvrihi qualifier (O10_QUALITY_GUNA)!
_KOSHA_FIXED_LINGA_CACHE: Optional[Dict[str, str]] = None


def load_kosha_fixed_linga(explicit_path: Optional[Path] = None) -> Dict[str, str]:
    global _KOSHA_FIXED_LINGA_CACHE
    if explicit_path is None and _KOSHA_FIXED_LINGA_CACHE is not None:
        return _KOSHA_FIXED_LINGA_CACHE
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend([
        Path("/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m/v7_kosha_fixed_linga.json"),
        Path(__file__).resolve().parent / "v7_kosha_fixed_linga.json",
        Path(__file__).resolve().parent.parent / "exports/paninigraph-70m/v7_kosha_fixed_linga.json",
        Path.cwd() / "v7_kosha_fixed_linga.json",
    ])
    table: Dict[str, str] = {}
    for p in candidates:
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if "N" in raw and isinstance(raw["N"], list):
                        for lg_k in ("N", "F", "M"):
                            for st in raw.get(lg_k, ()):
                                table[st] = lg_k
                    else:
                        table = {str(k): str(v) for k, v in raw.items()}
                break
            except Exception:
                pass
    if explicit_path is None:
        _KOSHA_FIXED_LINGA_CACHE = table
    else:
        _KOSHA_FIXED_LINGA_CACHE = table
    return table


def register_kosha_fixed_linga(table_or_path) -> Dict[str, str]:
    global _KOSHA_FIXED_LINGA_CACHE
    if isinstance(table_or_path, (str, Path)):
        return load_kosha_fixed_linga(Path(table_or_path))
    if isinstance(table_or_path, dict):
        if "N" in table_or_path and isinstance(table_or_path["N"], list):
            flat: Dict[str, str] = {}
            for lg_k in ("N", "F", "M"):
                for st in table_or_path.get(lg_k, ()):
                    flat[st] = lg_k
            _KOSHA_FIXED_LINGA_CACHE = flat
        else:
            _KOSHA_FIXED_LINGA_CACHE = dict(table_or_path)
        return _KOSHA_FIXED_LINGA_CACHE
    return load_kosha_fixed_linga()


def get_kosha_fixed_linga(stem: str) -> str:
    if not stem:
        return ""
    return load_kosha_fixed_linga().get(stem, "")


class _KoshaFixedLingaProxy:
    """Dict-like dynamic proxy backed by universal v7_kosha_fixed_linga.json (zero static whitelist!)."""
    def get(self, key: str, default: str = "") -> str:
        return load_kosha_fixed_linga().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in load_kosha_fixed_linga())

    def __len__(self) -> int:
        return len(load_kosha_fixed_linga())


FIXED_GENDER_BAHUVRIHI_TAILS = _KoshaFixedLingaProxy()

# v7.5 WS-1B: Productive Uttarapada qualifier / Kta participle tails that confer O10 Trilinga qualifier status
COMPOUND_QUALIFIER_TAILS = {
    "yukta", "aBiyukta", "saMyukta", "prayukta", "niyukta",
    "nirata", "rata", "anvita", "samanvita", "sampanna", "upeta", "samupeta",
    "viSizwa", "parAyaRa", "tatpara", "Asakta", "sakta", "asakta",
    "rahita", "hIna", "vihIna", "sahita", "sameta", "varjita", "SUnya",
    "priya", "kuSala", "nipuRa", "samarTa", "yogya", "pUrRa",
    "Bfta", "Dara", "SIla", "pUta", "sidDa", "vratin", "priyadarSana",
    "jita", "mukta", "tyakta", "labDa", "tuzwa", "prIta", "supta", "krudDa",
    "ADya", "prada",
}

# v7.5 WS-3D (AMB-30): Lexicalized Rudha O10 adjectives (never literal DA+kta verbal predicates!)
RUDHA_O10_ADJECTIVES = {"hita", "ahita", "pavitra"}

# v7.5 WS-1C (Panini 5.4.43 / 5.4.42): Productive -SaH Taddhita-Avyayas (always AVYAYA, never V1.SG masc!)
KNOWN_SHAH_AVYAYAS = {
    "ekaSaH", "dviSaH", "triSaH", "caturSaH", "kramaSaH", "sarvaSaH",
    "SataSaH", "sahasraSaH", "BAgaSaH", "gaRaSaH", "pAdaSaH", "padaSaH",
    "akzaraSaH", "alpaSaH", "bahuSaH", "prAyaSaH", "varRaSaH", "koWiSaH",
    "nAmaSaH", "janaSaH", "grAmaSaH", "mAsaSaH", "varzaSaH", "dinaSaH",
    "kaRaSaH", "binduSaH", "vargaSaH", "mAtraSaH", "aMSaSaH",
    "ekaSas", "dviSas", "kramaSas", "sarvaSas", "SataSas", "sahasraSas", "BAgaSas",
}
NON_SHAH_NOUN_SUFFIXES = (
    "deSaH", "veSaH", "keSaH", "leSaH", "kleSaH", "koSaH", "pASaH",
    "nASaH", "kASaH", "vaSaH", "daSaH", "ISaH", "eSaH", "aMSaH",
    "vaMSaH", "daMSaH", "rASaH", "mASaH", "cASaH", "tASaH", "mESaH",
)


def is_shah_taddhita_avyaya(surf: str, stem: str = "", ont_map: Optional[Dict[str, List[int]]] = None) -> bool:
    """Detects productive Panini 5.4.43 / 5.4.42 -SaH Taddhita-Avyayas (ekaSaH, kramaSaH, sarvaSaH, etc.)."""
    sf = (surf or "").strip()
    st = (stem or "").strip()
    if sf in KNOWN_SHAH_AVYAYAS or st in KNOWN_SHAH_AVYAYAS:
        return True
    if len(sf) >= 6 and sf.endswith(("SaH", "Sas")):
        sf_h = sf[:-1] + "H" if sf.endswith("s") else sf
        if any(sf_h.endswith(bad) for bad in NON_SHAH_NOUN_SUFFIXES):
            return False
        base = sf[:-3]
        if len(base) >= 3 and ont_map and base in ont_map:
            return True
    return False


def is_arthaya_purpose_compound(node: dict) -> bool:
    """Detects Panini 2.1.36 grammaticalized -arTAya purpose compounds (DarmasaMsTApanArTAya, etc.)."""
    if node.get("node_vibhakti") != 4 or node.get("node_vacana") != 1:
        return False
    sf = (node.get("surface_slp1") or "").strip()
    st = (node.get("stem_slp1") or "").strip()
    return bool(
        (len(sf) >= 8 and (sf.endswith("ArTAya") or sf.endswith("arTAya")))
        or (len(st) >= 6 and (st.endswith("ArTa") or st.endswith("arTa")))
    )


def is_dual_voice_3_4_72_kta(node: dict) -> bool:
    """True for transitive 3.4.72 Kta participles (prAp/Ap, gam, viS, etc.) admitting passive KARMA-abhihita under 3.4.70."""
    if node.get("krt_class_str") != "KTA":
        return False
    if node.get("karmakatva_str") == "AKARMAKA":
        return False
    rt = node.get("root_slp1") or ""
    return rt in PANINI_3_4_72_ROOTS


def compute_effective_karmakatva(
    dhatu_id: str,
    upasargas: List[str],
    sanadi: List[str],
    dhatu_meta: Dict[str, dict],
) -> str:
    """Computes effective Paninian karmakatva for BOTH Tinanta AND Kridanta."""
    meta = dhatu_meta.get(dhatu_id) or {}
    root = meta.get("root_slp1", "")
    aup = re.sub(r"[\\~^`]", "", meta.get("aupadeshika_slp1", ""))
    base_k = meta.get("base_karmakatva", "SAKARMAKA")

    # Apply explicit upasarga overrides from dhatu_meta
    for ov in meta.get("upasarga_overrides", []):
        if ov.get("upasargas_slp1") == upasargas:
            base_k = ov["karmakatva_override"]
            break

    # Classical Sakarmaka overrides where Dhatupatha metadata marked AKARMAKA (e.g. gE "sing a song")
    if root in ("gE", "raca", "rac"):
        base_k = "SAKARMAKA"

    # v7.1/v7.4 Upgrade 1: Akarmaka root audit (kas / vi+kas vikasati = "blooms", sru, Sram, Bram, vfz = "rains")
    if (root == "kas" or aup == "kasa") and (not upasargas or "vi" in upasargas):
        base_k = "AKARMAKA"
    if root in ("sru", "Sram", "Bram", "vfz") and not upasargas:
        base_k = "AKARMAKA"

    # Explicit Panini 1.4.37 vs 1.4.38 (krudhadruhor upasfzwayoH karma):
    # Bare kruD (04.0086) & druh (04.0094) are AKARMAKA (1.4.37 V4 Sampradana);
    # ANY Upasarga-prefixed kruD / druh (saM+kruD, aBi+kruD, prati+kruD, aBi+druh, etc.) is SAKARMAKA (V2 Karma)!
    if root in ("kruD", "druh") or aup in ("kruD", "kruDa", "druh", "druha"):
        base_k = "SAKARMAKA" if upasargas else "AKARMAKA"

    # Panini 1.4.37: Irzy / asUy take V4 Sampradana (bare AKARMAKA)
    if (root in ("Irzy", "asUy") or aup in ("Irzya", "asUy")) and not upasargas:
        base_k = "AKARMAKA"

    # Panini 1.4.40 (pratyANByAM SruvaH pUrvasya kartA) & 1.4.41 (anupratigfRaSca)
    if (root == "Sru" or aup == "Sru") and any(u in ("prati", "A", "AN") for u in upasargas):
        base_k = "SAKARMAKA"
    if (root == "gf" or aup in ("gf", "gF")) and any(u in ("anu", "prati") for u in upasargas):
        base_k = "SAKARMAKA"

    # Panini 1.4.43 (divaH karma ca): div (04.0001) admits dual V2 Karma / V3 Karana
    if (root == "div" or aup == "divu") and dhatu_id in ("DHATU:04.0001", ""):
        base_k = "SAKARMAKA"

    # Explicit Panini 1.4.48: upa/anu/aDi/A + vas -> SAKARMAKA (bare vas is AKARMAKA!)
    if root == "vas" or aup in ("vas", "vasa"):
        if any(u in UPASARGA_1_4_48_SET for u in upasargas):
            base_k = "SAKARMAKA"
        else:
            base_k = "AKARMAKA"

    # Explicit Panini 1.4.46: aDi + SI/sTA/As -> SAKARMAKA (bare SI/sTA/As -> AKARMAKA)
    if root in UPASARGA_1_4_46_ROOTS or aup in UPASARGA_1_4_46_ROOTS:
        if "aDi" in upasargas:
            base_k = "SAKARMAKA"
        elif not upasargas:
            base_k = "AKARMAKA"

    # Explicit Panini 1.4.47 (aBiniviSaSca): aBi + ni + viS -> SAKARMAKA
    if (root == "viS" or aup in ("viS", "viSa")) and ("aBi" in upasargas and "ni" in upasargas):
        base_k = "SAKARMAKA"

    # Classical upasarga transitivity promotion: A/aDi + ruh ("mount/ascend") -> SAKARMAKA
    if (root == "ruh" or aup in ("ruh", "ruha")) and any(u in ("A", "AN", "aDi") for u in upasargas):
        base_k = "SAKARMAKA"

    # Explicit Panini 1.4.52-53: nic causative promotes AKARMAKA->SAKARMAKA, SAKARMAKA->DVIKARMAKA
    if "nic" in sanadi:
        if base_k == "AKARMAKA":
            return "SAKARMAKA"
        if base_k == "SAKARMAKA":
            return "DVIKARMAKA"
    return base_k


def compute_kridanta_abhihita(
    krt_class: str,
    dhatu_id: str,
    karmakatva: str,
    raw_abhihita: Optional[str],
    dhatu_meta: Dict[str, dict],
) -> str:
    """
    Computes exact Paninian abhihita_slot (KARTA / KARMA / BHAVA) for EVERY Kridanta!
    Eliminates Root Cause 1 (Kridanta voice blindness) from V7_ARCHITECTURE_SPEC.txt.
    """
    meta = dhatu_meta.get(dhatu_id) or {}
    root = meta.get("root_slp1", "")
    aup = re.sub(r"[\\~^`]", "", meta.get("aupadeshika_slp1", ""))

    if krt_class == "KTA":
        # Panini 3.4.72: Akarmaka & motion/gatyartha roots take active KARTA-abhihita kta!
        if karmakatva == "AKARMAKA" or root in PANINI_3_4_72_ROOTS or aup in PANINI_3_4_72_ROOTS:
            return "KARTA"
        return "KARMA"
    if krt_class == "KRITYA_TAVYAT_ANIYAR_YAT":
        return "BHAVA" if karmakatva == "AKARMAKA" else "KARMA"
    if krt_class in ("KTAVATU", "SHATRI", "SHANAC", "KTVA_LYAP", "TUMUN", "TRIN_NVUL"):
        return "KARTA"
    if krt_class == "LYUT_GHAN_KTIN":
        return "BHAVA"
    if raw_abhihita in ("KARTA", "KARMA", "BHAVA"):
        return raw_abhihita
    return "KARTA"


def resolve_compound_tail_full(
    stem: str,
    compound_split_slp1: Optional[List[str]],
    p_vocab: Dict[str, int],
    ont_map: Optional[Dict[str, List[int]]] = None,
    is_kridanta: bool = False,
) -> Tuple[int, List[int], str]:
    """
    Extracts Uttarapada (final head component) `(prat_id, ontology_indices, tail_str)` for Samasas
    so OOV compounds (`rAjaputra->putra`, `viSAlanetra->netra`, `nityABiyukta->aBiyukta`,
    `sarvasampad->sampad`, `putralABa->lABa`, `rAtriBojana->Bojana`) ground cleanly (Panini 2.4.26 / 2.2.24).

    v7.5 WS-1A / WS-1B upgrades:
      - Recognizes qualifier/participle Uttarapadas (`COMPOUND_QUALIFIER_TAILS`, `TRILINGA_ADJ_STEMS`,
        `SUPERLATIVE_ADJ_STEMS`) and fixed-gender Bahuvrihi tails (`FIXED_GENDER_BAHUVRIHI_TAILS`).
      - Recovers internal Savarna-Dirgha (`A->a`: `nityABiyukta->aBiyukta`, `DarmasaMsTApanArTa->arTa`)
        and Guna (`o->u`: `SradDopeta->upeta`, `e->i`) sandhi at compound boundaries.
      - NEVER splits atomic known nouns (in `ont_map`, like `putra`) or verbal Kridantas (`dAtAra`).
    """
    tail_str = ""
    if compound_split_slp1 and len(compound_split_slp1) >= 2:
        tail_str = canonicalize_slp1_surface(compound_split_slp1[-1])
    elif stem and not is_kridanta:
        st_c = canonicalize_slp1_surface(stem)
        in_ont = bool(ont_map and (stem in ont_map or st_c in ont_map))
        if not in_ont and len(st_c) >= 6:
            ont_only_tail = ""
            qual_fallback_tail = ""
            kosha_nf_tail = ""
            for cut in range(2, len(st_c) - 2):
                raw_tail = st_c[cut:]
                if len(raw_tail) < 3:
                    break
                # Check direct tail AND Savarna-Dirgha / Guna sandhi-recovered vowel-initial Uttarapadas
                cand_variants = [raw_tail]
                if raw_tail.startswith("A") and len(raw_tail) >= 4:
                    cand_variants.append("a" + raw_tail[1:])
                elif raw_tail.startswith("o") and len(raw_tail) >= 4:
                    cand_variants.append("u" + raw_tail[1:])
                elif raw_tail.startswith("e") and len(raw_tail) >= 4:
                    cand_variants.append("i" + raw_tail[1:])
                matched_t = ""
                for cand_tail in cand_variants:
                    pid_t = f"PRAT:{cand_tail}:1"
                    if pid_t in p_vocab and (not ont_map or cand_tail in ont_map):
                        matched_t = cand_tail
                        break
                    is_known_qual = (
                        cand_tail in COMPOUND_QUALIFIER_TAILS
                        or cand_tail in SUPERLATIVE_ADJ_STEMS
                    )
                    if not qual_fallback_tail and is_known_qual and len(cand_tail) >= 3:
                        qual_fallback_tail = cand_tail
                    if not kosha_nf_tail and len(cand_tail) >= 4:
                        k_fl = get_kosha_fixed_linga(cand_tail)
                        if k_fl in ("N", "F"):
                            kosha_nf_tail = cand_tail
                    if not ont_only_tail and ont_map and cand_tail in ont_map and len(cand_tail) >= 4:
                        ont_only_tail = cand_tail
                if matched_t:
                    tail_str = matched_t
                    break
            if not tail_str and qual_fallback_tail:
                tail_str = qual_fallback_tail
            elif not tail_str and kosha_nf_tail:
                tail_str = kosha_nf_tail
            elif not tail_str and ont_only_tail:
                tail_str = ont_only_tail

    if not tail_str:
        return 0, [], ""
    tail_pid = p_vocab.get(f"PRAT:{tail_str}:1", 0)
    if tail_pid == 0:
        for alt in (tail_str + "a", tail_str[:-1] + "a" if tail_str.endswith(("A", "I")) else ""):
            if alt and f"PRAT:{alt}:1" in p_vocab:
                tail_pid = p_vocab[f"PRAT:{alt}:1"]
                tail_str = alt
                break
    tail_ont = list(ont_map.get(tail_str, [])) if ont_map else []
    if not tail_ont and (
        tail_str in COMPOUND_QUALIFIER_TAILS
        or tail_str in TRILINGA_ADJ_STEMS
        or tail_str in SUPERLATIVE_ADJ_STEMS
    ):
        tail_ont = [ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]]
    return tail_pid, tail_ont, tail_str


def resolve_compound_tail(
    stem: str,
    compound_split_slp1: Optional[List[str]],
    p_vocab: Dict[str, int],
    ont_map: Optional[Dict[str, List[int]]] = None,
    is_kridanta: bool = False,
) -> Tuple[int, List[int]]:
    """Backward-compatible wrapper returning `(tail_pid, tail_ont)`."""
    tail_pid, tail_ont, _ = resolve_compound_tail_full(stem, compound_split_slp1, p_vocab, ont_map, is_kridanta=is_kridanta)
    return tail_pid, tail_ont


def backfill_ontology_vec(
    ont_cls: List[str],
    stem: str,
    surface_slp1: str,
    tail_ont: List[int],
    ont_map: Optional[Dict[str, List[int]]] = None,
    force_fixed_ont: bool = False,
) -> np.ndarray:
    """
    Builds 14-dim Primary-Sense Amarakosha multi-hot vector.
    When `force_fixed_ont=True` (v7.1 Upgrade 2 training & fixed-ontology evaluation),
    ALWAYS uses the exact fixed `amarakosha_ontology.json` vector (zero context-dependent
    oracle ontology swapping!), falling back to `tail_ont` only for OOV compounds.
    """
    vec = np.zeros(len(ONTOLOGY_LIST), dtype=np.float32)
    if not force_fixed_ont:
        for o in ont_cls:
            if o in ONTOLOGY_TO_ID:
                vec[ONTOLOGY_TO_ID[o]] = 1.0

    is_generic = force_fixed_ont or (not ont_cls) or (
        len(ont_cls) == 1 and ont_cls[0] in ("O13_ABSTRACT_VALUE_GOAL", "O9_SUBSTANCE_DRAVYA")
    )
    if is_generic:
        mapped = ()
        if ont_map:
            st_c = canonicalize_slp1_surface(stem)
            mapped = ont_map.get(stem) or ont_map.get(st_c) or ()
            if not mapped:
                surf_c = canonicalize_slp1_surface(surface_slp1 or "")
                for suf, add_ch in (
                    ("ena", "a"), ("eRa", "a"), ("asya", "a"), ("AnAm", "a"), ("eByaH", "a"),
                    ("ezu", "a"), ("Aya", "a"), ("At", "a"), ("Am", "a"), ("An", "a"),
                    ("AH", "a"), ("aH", "a"), ("am", "a"), ("aM", "a"), ("e", "a"), ("O", "a"),
                    ("iH", "i"), ("im", "i"), ("uH", "u"), ("um", "u"), ("H", ""), ("m", ""), ("M", ""),
                ):
                    if len(surf_c) > len(suf) + 2 and surf_c.endswith(suf):
                        m_try = ont_map.get(surf_c[:-len(suf)] + add_ch)
                        if m_try:
                            mapped = m_try
                            break
        if not mapped and tail_ont:
            mapped = tail_ont
        if mapped:
            vec[:] = 0.0
            for idx in mapped:
                if 0 <= idx < len(ONTOLOGY_LIST):
                    vec[idx] = 1.0
    return vec


def featurize_v7_node(
    tok: dict,
    cand: dict,
    d_vocab: Dict[str, int],
    p_vocab: Dict[str, int],
    ont_map: Optional[Dict[str, List[int]]] = None,
    dhatu_meta: Optional[Dict[str, dict]] = None,
    force_fixed_ont: bool = False,
) -> dict:
    """
    Converts a single (token, candidate) pair into the exact 16 position-free v7 node features
    defined in V7_DESIGN_CONFIRMATION.md.
    """
    dhatu_meta = dhatu_meta or {}
    surf = tok.get("surface_slp1", "")
    chars = np.array(encode_chars(surf, MAX_CHARS), dtype=np.int64)

    if cand["pada_kind"] == "TINANTA" and cand.get("tinanta"):
        tin = cand["tinanta"]
        did_str = tin.get("dhatu_id", "")
        upas_list = list((tin.get("upasargas_slp1") or [])[:3])
        san_list = list(tin.get("sanadi_chain") or [])
        upas_ids = [UPASARGA_TO_ID.get(u, 0) for u in upas_list]
        upas_ids += [0] * (3 - len(upas_ids))
        san_id = SANADI_TO_ID.get(san_list[0], 0) if san_list else 0
        karm_str = compute_effective_karmakatva(did_str, upas_list, san_list, dhatu_meta) if dhatu_meta else tin.get("karmakatva", "SAKARMAKA")
        # Preserve explicit DVIKARMAKA / AKARMAKA if provided and dhatu_meta absent
        if not dhatu_meta and tin.get("karmakatva"):
            karm_str = tin["karmakatva"]
        abh_str = tin.get("abhihita_slot", "KARTA")
        if tin.get("yak_flag") and abh_str == "KARTA":
            abh_str = "BHAVA" if karm_str == "AKARMAKA" else "KARMA"
        root_s = (dhatu_meta.get(did_str) or {}).get("root_slp1", "")
        return {
            "node_pada_kind": 1,  # TINANTA
            "node_dhatu_id": int(d_vocab.get(did_str, 1)),
            "node_upasarga_ids": np.array(upas_ids, dtype=np.int64),
            "node_sanadi_id": int(san_id),
            "node_karmakatva_id": int(KARMAKATVA_TO_ID.get(karm_str, 2)),
            "node_abhihita_id": int(ABHIHITA_TO_ID.get(abh_str, 1)),
            "node_krt_class_id": int(KRT_CLASS_TO_ID["NONE_TINANTA"]),
            "node_prat_id": 0,
            "node_compound_tail_id": 0,
            "node_char_ids": chars,
            "node_ont_mh": np.zeros(len(ONTOLOGY_LIST), dtype=np.float32),
            "node_vritti_flags": np.zeros(4, dtype=np.float32),
            "node_linga_base": 0,
            "node_linga_used": 0,
            "node_vibhakti": 0,
            "node_vacana": int(min(3, max(0, int(tin.get("vacana", 1))))),
            # Metadata for deterministic solver (never passed as position!)
            "is_kriya": True,
            "is_tinanta": True,
            "is_verbal_kridanta": False,
            "dhatu_str": did_str,
            "root_slp1": root_s,
            "upasargas": upas_list,
            "sanadi": san_list,
            "karmakatva_str": karm_str,
            "abhihita_str": abh_str,
            "krt_class_str": "NONE_TINANTA",
            "stem_slp1": "",
            "surface_slp1": surf,
            "purusha": int(tin.get("purusha", 1)),
            "lakara": tin.get("lakara", "LAT"),
            "compound_tail_str": "",
            "tail_fixed_linga": "",
            "is_structural_bahuvrihi": False,
            "is_compound_qualifier": False,
        }

    # SUBANTA / KRIDANTA / AVYAYA
    sub = cand.get("subanta") or {}
    vf = sub.get("vritti_flags") or {}
    ks = sub.get("kridanta_spec") or {}
    pid = sub.get("pratipadika_id", "")
    stem = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else (sub.get("pratipadika_slp1") or surf)
    stem_c = canonicalize_slp1_surface(stem)
    prat_id = int(p_vocab.get(pid) or p_vocab.get(f"PRAT:{stem}:1") or p_vocab.get(f"PRAT:{stem_c}:1", 1))

    is_avy = bool(vf.get("is_avyaya", False)) or sub.get("pada_linga") == "AVY"
    is_krd = bool(vf.get("is_kridanta", False)) or bool(ks)
    is_tad = bool(vf.get("is_taddhitanta", False))
    is_sam = bool(vf.get("is_samasta_pada", False)) or bool(tok.get("compound_split_slp1") and len(tok.get("compound_split_slp1") or []) >= 2)

    # v7.5 WS-1C (Panini 5.4.43): Productive -SaH Taddhita-Avyayas (ekaSaH, kramaSaH, sarvaSaH, BAgaSaH, etc.)
    if not is_krd and is_shah_taddhita_avyaya(surf, stem_c, ont_map):
        is_avy = True
        is_tad = True
        stem_c = canonicalize_slp1_surface(surf)

    # Compound Uttarapada tail grounding (v7.5 WS-1A/1B: Savarna-Dirgha/Guna + qualifier & Bahuvrihi tails!)
    tail_pid, tail_ont, tail_str = resolve_compound_tail_full(
        stem, tok.get("compound_split_slp1"), p_vocab, ont_map, is_kridanta=is_krd,
    )
    if tail_pid > 0 or tail_str:
        is_sam = True

    ont_vec = backfill_ontology_vec(
        sub.get("ontology_classes") or [], stem, surf, tail_ont, ont_map, force_fixed_ont=force_fixed_ont,
    )

    # v7.4 ISSUE-0004: Upapada-Kvip & Trilinga qualifier grounding (vAgvid, vedavid, Darmavid, duzkft, vidvas, etc.)
    if not is_avy and is_upapada_kvip_qualifier_stem(stem_c):
        ont_vec[ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]] = 1.0
        if float(np.sum(ont_vec)) < 1.5 and ont_vec[ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]] < 0.5:
            ont_vec[ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]] = 1.0
        is_krd = True
        if stem_c != "vidvas":
            is_sam = True

    # v7.5 WS-1B: Compound Uttarapada qualifier inheritance (`-aBiyukta`, `-yukta`, `-nirata`, `-samarTa`, etc.)
    O10_ID = ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]
    O1_ID = ONTOLOGY_TO_ID["O1_HUMAN_DEVA"]
    is_compound_qualifier = False
    if not is_avy and tail_str and (
        tail_str in COMPOUND_QUALIFIER_TAILS
        or tail_str in TRILINGA_ADJ_STEMS
        or tail_str in SUPERLATIVE_ADJ_STEMS
        or (O10_ID in tail_ont and O1_ID not in tail_ont)
    ):
        ont_vec[O10_ID] = 1.0
        is_compound_qualifier = True

    # Full Kridanta voice & transitivity enrichment (Gate V7-2!)
    did_str = ks.get("dhatu_id", "") if ks else ""
    d_id = int(d_vocab.get(did_str, 0)) if did_str else 0
    root_s = (dhatu_meta.get(did_str) or {}).get("root_slp1", "") if did_str else ""
    upas_list = list((ks.get("upasargas_slp1") or [])[:3]) if ks else []
    san_list = list(ks.get("sanadi_chain") or []) if ks else []
    upas_ids = [UPASARGA_TO_ID.get(u, 0) for u in upas_list]
    upas_ids += [0] * (3 - len(upas_ids))
    san_id = SANADI_TO_ID.get(san_list[0], 0) if san_list else 0
    krt_cls_str = ks.get("kridanta_class", "<NA>") if ks else "<NA>"
    krt_cls_id = int(KRT_CLASS_TO_ID.get(krt_cls_str, 0))

    # v7.5 WS-3D (AMB-30): Lexicalized Rudha adjectives (hita, ahita, pavitra) -> O10 predicate adj, NEVER live DA+kta!
    surf_c_norm = canonicalize_slp1_surface(surf)
    is_rudha_adj = (
        stem_c in RUDHA_O10_ADJECTIVES
        or (krt_cls_str == "KTA" and any(surf_c_norm.startswith(r) and len(surf_c_norm) <= len(r) + 4 for r in ("hita", "ahita")))
    )
    if is_rudha_adj and not is_avy:
        is_krd = False
        krt_cls_str = "<NA>"
        krt_cls_id = 0
        did_str = ""
        d_id = 0
        root_s = ""
        ont_vec[O10_ID] = 1.0

    is_verbal_krd = is_krd and (krt_cls_str in VERBAL_KRT_CLASSES)
    if is_krd and (did_str or krt_cls_str != "<NA>"):
        karm_str = ks.get("karmakatva") or compute_effective_karmakatva(did_str, upas_list, san_list, dhatu_meta)
        abh_str = compute_kridanta_abhihita(krt_cls_str, did_str, karm_str, ks.get("kridanta_abhihita_slot"), dhatu_meta)
        karm_id = int(KARMAKATVA_TO_ID.get(karm_str, 2))
        abh_id = int(ABHIHITA_TO_ID.get(abh_str, 1))
    else:
        karm_str = "<NA>"
        abh_str = "<NA>"
        karm_id = 0
        abh_id = 0

    if is_verbal_krd:
        pk = 3  # KRIDANTA_KRIYA
    elif is_avy:
        pk = 4  # AVYAYA
    else:
        pk = 2  # SUBANTA_NOMINAL

    vib = 0 if is_avy else int(min(8, max(0, int(sub.get("pada_vibhakti", 1)))))
    vac = 0 if is_avy else int(min(3, max(0, int(sub.get("pada_vacana", 1)))))
    l_base = int(LINGA_BASE_TO_ID["AVY"]) if is_avy else int(LINGA_BASE_TO_ID.get(sub.get("pratipadika_linga", "M"), 1))
    l_used = int(LINGA_USED_TO_ID["AVY"]) if is_avy else int(LINGA_USED_TO_ID.get(sub.get("pada_linga", "M"), 1))
    if is_rudha_adj and not is_avy:
        l_base = int(LINGA_BASE_TO_ID["TRI"])
    # Panini 3.3.115 (bhAve lyuw): Neuter lyut action nouns (paWanam, SravaRam, gamanam) are Nitya-Napumsaka!
    if (
        not is_avy
        and krt_cls_str == "LYUT_GHAN_KTIN"
        and l_used == int(LINGA_USED_TO_ID["N"])
        and str(ks.get("kridanta_pratyaya_slp1") or "").lower().replace("~", "") in ("lyuw", "lyut", "lyu")
    ):
        l_base = int(LINGA_BASE_TO_ID["N"])

    # v7.6 Universal Panini 2.2.24 vs 2.4.26 Bahuvrihi Theorem (zero static whitelist!):
    # By contrapositive of 2.4.26 (paravalliNgaM dvandvatatpuruzayoH), ANY compound whose Uttarapada
    # is Nitya-Napumsaka (N) or Nitya-Strilinga (F) in Kosha (across all ~68k N/F Kosha Basic stems),
    # when inflected in a divergent gender (m.1.1 -aH, f.1.1 -A/-I), is deterministically an exocentric
    # 2.2.24 Bahuvrihi qualifier (O10_QUALITY_GUNA, Trilinga)!
    tail_fixed_lg = get_kosha_fixed_linga(tail_str) if tail_str else ""
    if (
        not tail_fixed_lg
        and tail_str
        and tail_str.endswith("a")
        and len(tail_str) >= 4
        and (not ont_map or tail_str not in ont_map)
    ):
        # Shortened feminine Uttarapada in masc Bahuvrihi (e.g. CAyA -> -CAya in SItalacCAyaH)
        if get_kosha_fixed_linga(tail_str[:-1] + "A") == "F":
            tail_fixed_lg = "F"
    is_comp_stem = bool(is_sam or (tail_str and len(stem_c) >= len(tail_str) + 2))
    divergent_gender_bahu = bool(
        is_comp_stem
        and tail_fixed_lg
        and l_used > 0
        and (
            (tail_fixed_lg in ("N", "F") and l_used != LINGA_USED_TO_ID[tail_fixed_lg])
            or (tail_fixed_lg == "M" and l_used == LINGA_USED_TO_ID["F"])
        )
    )
    is_struct_bahu = False
    if not is_avy and (stem_c in BAHUVRIHI_STEMS or divergent_gender_bahu):
        is_struct_bahu = True
        is_sam = True
        l_base = int(LINGA_BASE_TO_ID["TRI"])
        if divergent_gender_bahu and ont_vec[O1_ID] < 0.5:
            # Exocentric Bahuvrihi denotes a quality-bearer (O10), NOT the raw Uttarapada object (vastra=O5, caritra=O4)!
            ont_vec[:] = 0.0
        ont_vec[O10_ID] = 1.0

    return {
        "node_pada_kind": pk,
        "node_dhatu_id": d_id,
        "node_upasarga_ids": np.array(upas_ids, dtype=np.int64),
        "node_sanadi_id": int(san_id),
        "node_karmakatva_id": karm_id,
        "node_abhihita_id": abh_id,
        "node_krt_class_id": krt_cls_id,
        "node_prat_id": prat_id,
        "node_compound_tail_id": int(tail_pid),
        "node_char_ids": chars,
        "node_ont_mh": ont_vec,
        "node_vritti_flags": np.array([float(is_avy), float(is_krd), float(is_tad), float(is_sam)], dtype=np.float32),
        "node_linga_base": l_base,
        "node_linga_used": l_used,
        "node_vibhakti": vib,
        "node_vacana": vac,
        # Metadata for deterministic solver
        "is_kriya": bool(is_verbal_krd),
        "is_tinanta": False,
        "is_verbal_kridanta": bool(is_verbal_krd),
        "dhatu_str": did_str,
        "root_slp1": root_s,
        "upasargas": upas_list,
        "sanadi": san_list,
        "karmakatva_str": karm_str,
        "abhihita_str": abh_str,
        "krt_class_str": krt_cls_str,
        "stem_slp1": stem_c,
        "surface_slp1": surf,
        "purusha": 1,
        "lakara": "",
        "compound_tail_str": tail_str,
        "tail_fixed_linga": tail_fixed_lg,
        "is_structural_bahuvrihi": is_struct_bahu,
        "is_compound_qualifier": is_compound_qualifier,
    }


def compute_h2_compat_flags(head_node: dict, mod_node: dict) -> np.ndarray:
    """
    Computes the locked 8-dim Paninian compatibility vector for Head 2 (samarthya_mod_pair):
      [same_vibhakti, same_vacana, same_linga, mod_is_trilinga_or_O10,
       head_is_kridanta, mod_is_v6, head_is_samasa_bahuvrihi, mod_is_samasa_bahuvrihi]
    """
    same_vib = float(head_node["node_vibhakti"] > 0 and head_node["node_vibhakti"] == mod_node["node_vibhakti"])
    same_vac = float(head_node["node_vacana"] > 0 and head_node["node_vacana"] == mod_node["node_vacana"])
    same_lin = float(head_node["node_linga_used"] > 0 and head_node["node_linga_used"] == mod_node["node_linga_used"])
    mod_ont = mod_node["node_ont_mh"]
    mod_is_tri_o10 = float(
        mod_node["node_linga_base"] == LINGA_BASE_TO_ID["TRI"]
        or mod_ont[ONTOLOGY_TO_ID["O10_QUALITY_GUNA"]] > 0.5
        or mod_node["stem_slp1"] in TRILINGA_ADJ_STEMS
        or bool(mod_node.get("is_structural_bahuvrihi", False))
        or bool(mod_node.get("is_compound_qualifier", False))
        or is_superlative_adj_node(mod_node)
        or is_possessive_taddhita_adj_node(mod_node)
        or is_upapada_kvip_qualifier_node(mod_node)
        or mod_node["node_krt_class_id"] in (
            KRT_CLASS_TO_ID["KTA"], KRT_CLASS_TO_ID["KTAVATU"],
            KRT_CLASS_TO_ID["SHATRI"], KRT_CLASS_TO_ID["SHANAC"],
            KRT_CLASS_TO_ID["KRITYA_TAVYAT_ANIYAR_YAT"],
        )
    )
    head_is_krd = float(head_node["node_vritti_flags"][1] > 0.5 or head_node["node_krt_class_id"] >= 2)
    mod_is_v6 = float(mod_node["node_vibhakti"] == 6)
    head_is_bahu = float(
        head_node["stem_slp1"] in BAHUVRIHI_STEMS
        or bool(head_node.get("is_structural_bahuvrihi", False))
    )
    mod_is_bahu = float(
        mod_node["stem_slp1"] in BAHUVRIHI_STEMS
        or bool(mod_node.get("is_structural_bahuvrihi", False))
        or (mod_node["node_vritti_flags"][3] > 0.5 and mod_node["node_linga_base"] == LINGA_BASE_TO_ID["TRI"])
    )
    return np.array([
        same_vib, same_vac, same_lin, mod_is_tri_o10,
        head_is_krd, mod_is_v6, head_is_bahu, mod_is_bahu,
    ], dtype=np.float32)


def pack_node_list_to_tensors(nodes: List[dict], device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
    """Stacks a list of N node dicts into the exact 17 node input tensors for PaniniGraphV7."""
    t = {
        "node_pada_kind": torch.tensor([n["node_pada_kind"] for n in nodes], dtype=torch.long),
        "node_dhatu_id": torch.tensor([n["node_dhatu_id"] for n in nodes], dtype=torch.long),
        "node_upasarga_ids": torch.tensor(np.stack([n["node_upasarga_ids"] for n in nodes]), dtype=torch.long),
        "node_sanadi_id": torch.tensor([n["node_sanadi_id"] for n in nodes], dtype=torch.long),
        "node_karmakatva_id": torch.tensor([n["node_karmakatva_id"] for n in nodes], dtype=torch.long),
        "node_abhihita_id": torch.tensor([n["node_abhihita_id"] for n in nodes], dtype=torch.long),
        "node_krt_class_id": torch.tensor([n["node_krt_class_id"] for n in nodes], dtype=torch.long),
        "node_prat_id": torch.tensor([n["node_prat_id"] for n in nodes], dtype=torch.long),
        "node_compound_tail_id": torch.tensor([n["node_compound_tail_id"] for n in nodes], dtype=torch.long),
        "node_char_ids": torch.tensor(np.stack([n["node_char_ids"] for n in nodes]), dtype=torch.long),
        "node_ont_mh": torch.tensor(np.stack([n["node_ont_mh"] for n in nodes]), dtype=torch.float32),
        "node_vritti_flags": torch.tensor(np.stack([n["node_vritti_flags"] for n in nodes]), dtype=torch.float32),
        "node_linga_base": torch.tensor([n["node_linga_base"] for n in nodes], dtype=torch.long),
        "node_linga_used": torch.tensor([n["node_linga_used"] for n in nodes], dtype=torch.long),
        "node_vibhakti": torch.tensor([n["node_vibhakti"] for n in nodes], dtype=torch.long),
        "node_vacana": torch.tensor([n["node_vacana"] for n in nodes], dtype=torch.long),
        "kriya_mask": torch.tensor([bool(n["is_kriya"]) for n in nodes], dtype=torch.bool),
    }
    if device is not None:
        t = {k: v.to(device) for k, v in t.items()}
    return t


def canonical_node_sort_key(node: dict) -> tuple:
    """Strictly position-free canonical sort key over ALL 16 node features (0.00% perm drift)."""
    return (
        node["node_pada_kind"],
        canonicalize_slp1_surface(node["surface_slp1"]),
        node["node_dhatu_id"],
        node["node_prat_id"],
        node["node_compound_tail_id"],
        node["node_sanadi_id"],
        node["node_karmakatva_id"],
        node["node_abhihita_id"],
        node["node_krt_class_id"],
        node["node_linga_base"],
        node["node_linga_used"],
        node["node_vibhakti"],
        node["node_vacana"],
        tuple(int(x) for x in node["node_upasarga_ids"]),
        tuple(int(x > 0.5) for x in node["node_vritti_flags"]),
        tuple(int(x > 0.5) for x in node["node_ont_mh"]),
    )
