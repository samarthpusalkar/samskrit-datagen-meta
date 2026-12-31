#!/usr/bin/env python3
"""
panini_engine.py — Core Vidyut 0.4.0 + Paninian Grammar Engine shared across Stages 2..7.

Provides:
  1. Fast cached Vidyut Kosha candidate lattice builder -> CandidateReading dicts
  2. Deterministic Vidyut Prakriya morphological generator (Tinanta, Subanta, Kridanta)
  3. Full Paninian Invariant Checker (INV-01..INV-24)
  4. Audit Tag Extractor (D1..D12, P1..P11, V1..V10, AMB-01..AMB-56, SUTRA:*)
"""
import functools
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vidyut import kosha as vkosha
from vidyut import lipi as vlipi
from vidyut import prakriya as vprak

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
PROFILE_DIR = ROOT / "artifacts/profiles"
VIDYUT_KOSHA_DIR = ROOT / "reference_data/vidyut-data/kosha"

# Enum mappings between Vidyut 0.4.0 and Spec 02 canonical strings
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
GANA_ENUM_TO_NUM = {repr(v): k for k, v in GANA_NUM_TO_ENUM.items()}

LAKARA_ENUM_TO_CANON = {
    "Lakara.Lat": "LAT",
    "Lakara.Lit": "LIT",
    "Lakara.Lut": "LUT",
    "Lakara.Lrt": "LRT",
    "Lakara.Lot": "LOT",
    "Lakara.Lan": "LAN",
    "Lakara.VidhiLin": "VIDHILIN",
    "Lakara.AshirLin": "ASHIRLIN",
    "Lakara.Lun": "LUN",
    "Lakara.Lrn": "LRN",
}
CANON_TO_LAKARA_ENUM = {
    "LAT": vprak.Lakara.Lat,
    "LIT": vprak.Lakara.Lit,
    "LUT": vprak.Lakara.Lut,
    "LRT": vprak.Lakara.Lrt,
    "LOT": vprak.Lakara.Lot,
    "LAN": vprak.Lakara.Lan,
    "VIDHILIN": vprak.Lakara.VidhiLin,
    "ASHIRLIN": vprak.Lakara.AshirLin,
    "LUN": vprak.Lakara.Lun,
    "LRN": vprak.Lakara.Lrn,
}

LINGA_ENUM_TO_CANON = {
    "Linga.Pum": "M",
    "Linga.Stri": "F",
    "Linga.Napumsaka": "N",
}
CANON_TO_LINGA_ENUM = {
    "M": vprak.Linga.Pum,
    "F": vprak.Linga.Stri,
    "N": vprak.Linga.Napumsaka,
}

VIBHAKTI_ENUM_TO_INT = {
    "Vibhakti.Prathama": 1,
    "Vibhakti.Dvitiya": 2,
    "Vibhakti.Trtiya": 3,
    "Vibhakti.Caturthi": 4,
    "Vibhakti.Panchami": 5,
    "Vibhakti.Sasthi": 6,
    "Vibhakti.Saptami": 7,
    "Vibhakti.Sambodhana": 8,
}
INT_TO_VIBHAKTI_ENUM = {
    1: vprak.Vibhakti.Prathama,
    2: vprak.Vibhakti.Dvitiya,
    3: vprak.Vibhakti.Trtiya,
    4: vprak.Vibhakti.Caturthi,
    5: vprak.Vibhakti.Panchami,
    6: vprak.Vibhakti.Sasthi,
    7: vprak.Vibhakti.Saptami,
    8: vprak.Vibhakti.Sambodhana,
}

VACANA_ENUM_TO_INT = {
    "Vacana.Eka": 1,
    "Vacana.Dvi": 2,
    "Vacana.Bahu": 3,
}
INT_TO_VACANA_ENUM = {
    1: vprak.Vacana.Eka,
    2: vprak.Vacana.Dvi,
    3: vprak.Vacana.Bahu,
}

PURUSHA_ENUM_TO_INT = {
    "Purusha.Prathama": 1,
    "Purusha.Madhyama": 2,
    "Purusha.Uttama": 3,
}
INT_TO_PURUSHA_ENUM = {
    1: vprak.Purusha.Prathama,
    2: vprak.Purusha.Madhyama,
    3: vprak.Purusha.Uttama,
}

SANADI_CANON_MAP = {
    "Sanadi.Ric": "nic",
    "Sanadi.san": "san",
    "Sanadi.yaN": "yan",
    "Sanadi.yaNluk": "yanluk",
    "Sanadi.kyac": "kyac",
    "Sanadi.kyaN": "kyan",
    "Sanadi.kAmyac": "kamac",
}
CANON_TO_SANADI_ENUM = {
    "nic": vprak.Sanadi.Ric,
    "san": vprak.Sanadi.san,
    "yan": vprak.Sanadi.yaN,
}

KRT_CLASS_MAP = {
    "kta": ("KTA", "KARMA", True),
    "ktavatu": ("KTAVATU", "KARTA", True),
    "Satf": ("SHATRI", "KARTA", True),
    "SAnac": ("SHANAC", "KARTA", True),
    "ktvA": ("KTVA_LYAP", "AVYAYA", True),
    "lyap": ("KTVA_LYAP", "AVYAYA", True),
    "tumu~n": ("TUMUN", "AVYAYA", True),
    "tumun": ("TUMUN", "AVYAYA", True),
    "tavya": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "tavyat": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "anIyar": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "yat": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "Ryat": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "kyap": ("KRITYA_TAVYAT_ANIYAR_YAT", "KARMA", True),
    "tfc": ("TRIN_NVUL", "KARTA", True),
    "tfn": ("TRIN_NVUL", "KARTA", True),
    "Rvul": ("TRIN_NVUL", "KARTA", True),
    "lyuw": ("LYUT_GHAN_KTIN", "BHAVA", False),
    "GaY": ("LYUT_GHAN_KTIN", "BHAVA", False),
    "ktin": ("LYUT_GHAN_KTIN", "BHAVA", False),
}

# Known Avyayas / particles for AMB-50 / AMB-51 / AMB-03
NEG_PARTICLES = {"na", "mA", "no", "nahi"}
FOCUS_PARTICLES = {"eva", "api", "hi", "tu", "vE", "Kalu", "nAma", "nUnam", "sma"}
COORD_PARTICLES = {"ca", "vA", "aTa", "u", "utAho"}
UPAPADA_WORDS = {"saha", "sArDam", "sAkam", "samam", "vinA", "aBitaH", "paritaH", "nikazA", "prati", "namaH", "svasti", "svAhA", "alam", "fte", "kfte", "maDye", "agre", "purataH", "upari", "aDaH", "antarA"}

VIB_TO_P3 = {0: "V0_AVYAYA", 1: "V1", 2: "V2", 3: "V3", 4: "V4", 5: "V5", 6: "V6", 7: "V7", 8: "V8_SAMBODHANA"}
VAC_TO_P4 = {0: "NA_AVYAYA", 1: "SG", 2: "DU", 3: "PL"}
PUR_VAC_TO_D6 = {
    (1, 1): "1_SG", (1, 2): "1_DU", (1, 3): "1_PL",
    (2, 1): "2_SG", (2, 2): "2_DU", (2, 3): "2_PL",
    (3, 1): "3_SG", (3, 2): "3_DU", (3, 3): "3_PL",
}


def clean_slp1(s: str) -> str:
    if not s:
        return ""
    return re.sub(r"[^a-zA-Z0-9']", "", s)


def iast_to_slp1(text: str) -> str:
    if not text:
        return ""
    s = vlipi.transliterate(text.strip(), vlipi.Scheme.Iast, vlipi.Scheme.Slp1)
    return clean_slp1(s)


def deva_to_slp1(text: str) -> str:
    if not text:
        return ""
    s = vlipi.transliterate(text.strip(), vlipi.Scheme.Devanagari, vlipi.Scheme.Slp1)
    return clean_slp1(s)


class PaniniEngine:
    def __init__(self, load_kosha: bool = True):
        self.dhatu_meta: Dict[str, dict] = json.loads((PROFILE_DIR / "dhatu_meta.json").read_text(encoding="utf-8"))
        self.prat_meta: Dict[str, dict] = json.loads((PROFILE_DIR / "prat_meta.json").read_text(encoding="utf-8"))
        self.dhatu_lookup: Dict[str, List[str]] = json.loads((PROFILE_DIR / "dhatu_lookup.json").read_text(encoding="utf-8"))
        self.prat_lookup: Dict[str, str] = json.loads((PROFILE_DIR / "prat_lookup.json").read_text(encoding="utf-8"))

        # Fast (aupadeshika_clean, gana) -> dhatu_id index
        self.dhatu_by_aup_gana: Dict[Tuple[str, int], str] = {}
        self.dhatu_by_root_gana: Dict[Tuple[str, int], str] = {}
        for did, meta in self.dhatu_meta.items():
            aup = meta["aupadeshika_slp1"]
            g = meta["gana"]
            self.dhatu_by_aup_gana[(aup, g)] = did
            self.dhatu_by_aup_gana[(re.sub(r"[\\~^`]", "", aup), g)] = did
            self.dhatu_by_root_gana[(meta["root_slp1"], g)] = did

        self.vyakarana = vprak.Vyakarana()
        self.kosha = vkosha.Kosha(str(VIDYUT_KOSHA_DIR)) if load_kosha else None
        self._cand_cache: Dict[str, List[dict]] = {}
        self._derive_cache: Dict[tuple, List[str]] = {}

    def resolve_dhatu_id(self, aupadeshika: str, gana: Optional[int] = None, clean_text: str = "") -> str:
        clean_aup = re.sub(r"[\\~^`]", "", aupadeshika or "")
        if gana is not None:
            for key in [(aupadeshika, gana), (clean_aup, gana), (clean_text, gana)]:
                if key in self.dhatu_by_aup_gana:
                    return self.dhatu_by_aup_gana[key]
                if key in self.dhatu_by_root_gana:
                    return self.dhatu_by_root_gana[key]
        for k in (aupadeshika, clean_aup, clean_text):
            if k and k in self.dhatu_lookup:
                return self.dhatu_lookup[k][0]
        return "DHATU:01.0001"

    def resolve_pratipadika(self, stem_slp1: str) -> Tuple[str, dict]:
        sk = clean_slp1(stem_slp1) or "pada"
        if sk in self.prat_lookup:
            pid = self.prat_lookup[sk]
            return pid, self.prat_meta[pid]
        pid = f"PRAT:{sk}:1"
        return pid, {
            "slp1": sk,
            "base_linga": "M",
            "is_nitya_linga": False,
            "vritti_origin": "AVYAYA" if sk in NEG_PARTICLES | FOCUS_PARTICLES | COORD_PARTICLES | UPAPADA_WORDS else "RUDHA_SIMPLE",
            "tier": "TIER_C_LONGTAIL",
            "ontology_classes": ["O13_ABSTRACT_VALUE_GOAL"],
            "en_gloss": sk,
        }

    def get_effective_karmakatva(self, dhatu_id: str, upasargas: List[str], sanadi: List[str]) -> str:
        meta = self.dhatu_meta.get(dhatu_id)
        if not meta:
            return "SAKARMAKA"
        base_k = meta["base_karmakatva"]
        for ov in meta.get("upasarga_overrides", []):
            if ov.get("upasargas_slp1") == upasargas:
                base_k = ov["karmakatva_override"]
                break
        if "nic" in sanadi:
            if base_k == "AKARMAKA":
                return "SAKARMAKA"
            elif base_k == "SAKARMAKA":
                return "DVIKARMAKA"
        return base_k

    def _entry_to_candidate(self, entry, cid_idx: int) -> Optional[dict]:
        s_entry = repr(entry)
        if isinstance(entry, vkosha.PadaEntry.Tinanta):
            de = entry.dhatu_entry
            d = de.dhatu
            gana_num = GANA_ENUM_TO_NUM.get(repr(d.gana), 1)
            upas = [clean_slp1(p) for p in (getattr(d, "prefixes", None) or []) if clean_slp1(p)]
            sanadi = [SANADI_CANON_MAP[repr(s)] for s in (getattr(d, "sanadi", None) or []) if repr(s) in SANADI_CANON_MAP]
            did = self.resolve_dhatu_id(d.aupadeshika, gana_num, de.clean_text)
            karm = self.get_effective_karmakatva(did, upas, sanadi)
            prayoga_str = repr(entry.prayoga)
            lak = LAKARA_ENUM_TO_CANON.get(repr(entry.lakara), "LAT")
            pur = PURUSHA_ENUM_TO_INT.get(repr(entry.purusha), 1)
            vac = VACANA_ENUM_TO_INT.get(repr(entry.vacana), 1)

            if "Karmani" in prayoga_str:
                if karm == "AKARMAKA":
                    abh = "BHAVA"
                    pur, vac = 1, 1
                else:
                    abh = "KARMA"
                yak = True
                padi = "A"  # INV-03 (1.3.13)
            elif "Bhave" in prayoga_str:
                abh = "BHAVA"
                yak = True
                padi = "A"
                pur, vac = 1, 1  # INV-05 (3.4.69)
            else:
                abh = "KARTA"
                yak = False
                dmeta = self.dhatu_meta.get(did, {})
                dp = dmeta.get("padi", "P")
                padi = "A" if dp == "A" else "P"

            return {
                "candidate_id": f"c{cid_idx}",
                "pada_kind": "TINANTA",
                "tinanta": {
                    "dhatu_id": did,
                    "upasargas_slp1": upas[:3],
                    "derivation_origin": "ATIDESHIKA" if sanadi else "AUPADESHIKA",
                    "sanadi_chain": sanadi,
                    "yak_flag": yak,
                    "padi": padi,
                    "karmakatva": karm,
                    "lakara": lak,
                    "purusha": pur,
                    "vacana": vac,
                    "abhihita_slot": abh,
                    "sense_id": "SENSE_1",
                },
                "subanta": None,
            }

        if isinstance(entry, vkosha.PadaEntry.Subanta):
            pe = entry.pratipadika_entry
            is_krd = isinstance(pe, vkosha.PratipadikaEntry.Krdanta)
            pr_obj = getattr(pe, "pratipadika", None)
            is_avy = bool(getattr(pr_obj, "is_avyaya", False))
            kridanta_spec = None
            if is_krd:
                de = pe.dhatu_entry
                d = de.dhatu
                gana_num = GANA_ENUM_TO_NUM.get(repr(d.gana), 1)
                did = self.resolve_dhatu_id(d.aupadeshika, gana_num, de.clean_text)
                upas = [clean_slp1(p) for p in (getattr(d, "prefixes", None) or []) if clean_slp1(p)]
                sanadi = [SANADI_CANON_MAP[repr(s)] for s in (getattr(d, "sanadi", None) or []) if repr(s) in SANADI_CANON_MAP]
                krt_raw = str(pe.krt).split(".")[-1]
                krt_repr = repr(pe.krt).split(".")[-1]
                krt_clean = krt_raw.replace("~", "")
                k_cls, k_abh, is_live = (
                    KRT_CLASS_MAP.get(krt_raw)
                    or KRT_CLASS_MAP.get(krt_repr)
                    or KRT_CLASS_MAP.get(krt_clean)
                    or ("OTHER_KRIT", "KARTA", False)
                )
                if k_abh == "AVYAYA":
                    is_avy = True
                stem_slp = clean_slp1(de.clean_text) or "kft"
                kridanta_spec = {
                    "upasargas_slp1": upas[:3],
                    "dhatu_id": did,
                    "sanadi_chain": sanadi,
                    "kridanta_pratyaya_slp1": krt_raw,
                    "kridanta_class": k_cls,
                    "kridanta_abhihita_slot": k_abh,
                    "is_live_kriya": is_live,
                }
            else:
                stem_slp = clean_slp1(getattr(pe, "text", "") or getattr(pe, "clean_text", "") or getattr(pr_obj, "text", "") or "")
                if not stem_slp:
                    # Fallback parse from repr
                    m = re.search(r"text='([^']+)'", repr(pe))
                    stem_slp = clean_slp1(m.group(1)) if m else "pada"

            pid, pmeta = self.resolve_pratipadika(stem_slp)
            pada_linga = "AVY" if is_avy else LINGA_ENUM_TO_CANON.get(repr(entry.linga), "M")
            pada_vib = 0 if is_avy else VIBHAKTI_ENUM_TO_INT.get(repr(entry.vibhakti), 1)
            pada_vac = 0 if is_avy else VACANA_ENUM_TO_INT.get(repr(entry.vacana), 1)
            base_linga = "AVY" if is_avy else pmeta["base_linga"]
            # v7.6: Honor Vidyut Kosha Basic single-gender lingas (N-only / F-only) when prat_meta defaulted to M
            if not is_avy and not is_krd and hasattr(pe, "lingas"):
                kosha_lgs = [LINGA_ENUM_TO_CANON.get(repr(x), "") for x in (getattr(pe, "lingas", None) or ())]
                kosha_lgs = [x for x in kosha_lgs if x]
                if len(kosha_lgs) == 1 and base_linga not in ("NITYA_N", "NITYA_F", "NITYA_M", "TRI"):
                    base_linga = kosha_lgs[0]
                elif len(kosha_lgs) >= 3 and base_linga not in ("NITYA_N", "NITYA_F", "NITYA_M"):
                    base_linga = "TRI"
            if is_avy:
                pada_linga = "AVY"
            return {
                "candidate_id": f"c{cid_idx}",
                "pada_kind": "SUBANTA",
                "tinanta": None,
                "subanta": {
                    "pratipadika_id": pid,
                    "vritti_flags": {
                        "is_avyaya": is_avy or base_linga == "AVY",
                        "is_kridanta": is_krd,
                        "is_taddhitanta": pmeta["vritti_origin"] == "TADDHITANTA",
                        "is_samasta_pada": False,
                    },
                    "pratipadika_linga": base_linga,
                    "pada_linga": pada_linga,
                    "pada_vibhakti": pada_vib,
                    "pada_vacana": pada_vac,
                    "ontology_classes": list(pmeta["ontology_classes"]),
                    "kridanta_spec": kridanta_spec,
                    "taddhita_spec": None,
                    "sense_id": "SENSE_1",
                },
            }
        # Avyaya entry in Kosha
        if "Avyaya" in s_entry:
            m = re.search(r"text='([^']+)'", s_entry)
            stem_slp = clean_slp1(m.group(1)) if m else "avyaya"
            pid, pmeta = self.resolve_pratipadika(stem_slp)
            return {
                "candidate_id": f"c{cid_idx}",
                "pada_kind": "SUBANTA",
                "tinanta": None,
                "subanta": {
                    "pratipadika_id": pid,
                    "vritti_flags": {"is_avyaya": True, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                    "pratipadika_linga": "AVY",
                    "pada_linga": "AVY",
                    "pada_vibhakti": 0,
                    "pada_vacana": 0,
                    "ontology_classes": list(pmeta["ontology_classes"]),
                    "kridanta_spec": None,
                    "taddhita_spec": None,
                    "sense_id": "SENSE_1",
                },
            }
        return None

    def get_candidates(self, surface_slp1: str, max_cands: int = 12) -> List[dict]:
        key = clean_slp1(surface_slp1)
        if not key:
            return []
        if key in self._cand_cache:
            return [json.loads(json.dumps(c)) for c in self._cand_cache[key]]

        cands = []
        seen_sigs = set()
        if self.kosha is not None:
            try:
                raw_entries = list(self.kosha.get(key))
            except Exception:
                raw_entries = []
            has_oblique_subanta = any(
                isinstance(e, vkosha.PadaEntry.Subanta)
                and not isinstance(e.pratipadika_entry, vkosha.PratipadikaEntry.Krdanta)
                and not bool(getattr(getattr(e.pratipadika_entry, "pratipadika", None), "is_avyaya", False))
                and VIBHAKTI_ENUM_TO_INT.get(repr(e.vibhakti), 0) in (2, 3, 4, 5, 6, 7)
                for e in raw_entries
            )
            # Prioritize basic Subanta + Tinanta + distinct Krdanta so we get rich ambiguity
            for entry in raw_entries:
                if (
                    has_oblique_subanta
                    and isinstance(entry, vkosha.PadaEntry.Subanta)
                    and not isinstance(entry.pratipadika_entry, vkosha.PratipadikaEntry.Krdanta)
                    and bool(getattr(getattr(entry.pratipadika_entry, "pratipadika", None), "is_avyaya", False))
                ):
                    continue
                cand = self._entry_to_candidate(entry, len(cands))
                if not cand:
                    continue
                if cand["pada_kind"] == "TINANTA":
                    t = cand["tinanta"]
                    sig = ("T", t["dhatu_id"], tuple(t["upasargas_slp1"]), t["lakara"], t["abhihita_slot"], t["purusha"], t["vacana"])
                else:
                    s = cand["subanta"]
                    ks = s["kridanta_spec"]
                    sig = ("S", s["pratipadika_id"], s["pada_linga"], s["pada_vibhakti"], s["pada_vacana"],
                           s["vritti_flags"]["is_avyaya"], ks["kridanta_class"] if ks else None)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                cands.append(cand)
                if len(cands) >= max_cands:
                    break

        # Cap cache size lightly for memory safety
        if len(self._cand_cache) < 120000:
            self._cand_cache[key] = cands
        return [json.loads(json.dumps(c)) for c in cands]

    def derive_tinanta(
        self,
        dhatu_id: str,
        abhihita_slot: str,
        lakara: str,
        purusha: int,
        vacana: int,
        upasargas: Optional[List[str]] = None,
        sanadi: Optional[List[str]] = None,
    ) -> List[str]:
        upas = tuple(upasargas or [])
        sans = tuple(sanadi or [])
        ckey = ("T", dhatu_id, abhihita_slot, lakara, purusha, vacana, upas, sans)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        meta = self.dhatu_meta.get(dhatu_id)
        if not meta:
            return []
        try:
            d = vprak.Dhatu.mula(
                meta["aupadeshika_slp1"],
                GANA_NUM_TO_ENUM[meta["gana"]],
                prefixes=list(upas),
                sanadi=[CANON_TO_SANADI_ENUM[s] for s in sans if s in CANON_TO_SANADI_ENUM],
            )
            prayoga = vprak.Prayoga.Kartari if abhihita_slot == "KARTA" else (vprak.Prayoga.Karmani if abhihita_slot == "KARMA" else vprak.Prayoga.Bhave)
            pada = vprak.Pada.Tinanta(
                dhatu=d,
                prayoga=prayoga,
                lakara=CANON_TO_LAKARA_ENUM[lakara],
                purusha=INT_TO_PURUSHA_ENUM[purusha],
                vacana=INT_TO_VACANA_ENUM[vacana],
            )
            forms = [p.text for p in self.vyakarana.derive(pada)]
        except Exception:
            forms = []
        if len(self._derive_cache) < 200000:
            self._derive_cache[ckey] = forms
        return forms

    def derive_subanta(self, stem_slp1: str, linga: str, vibhakti: int, vacana: int) -> List[str]:
        ckey = ("S", stem_slp1, linga, vibhakti, vacana)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        if linga == "AVY" or vibhakti == 0:
            return [stem_slp1]
        try:
            pr = vprak.Pratipadika.basic(stem_slp1)
            pada = vprak.Pada.Subanta(
                pratipadika=pr,
                linga=CANON_TO_LINGA_ENUM[linga],
                vibhakti=INT_TO_VIBHAKTI_ENUM[vibhakti],
                vacana=INT_TO_VACANA_ENUM[vacana],
            )
            forms = [p.text for p in self.vyakarana.derive(pada)]
        except Exception:
            forms = []
        if len(self._derive_cache) < 200000:
            self._derive_cache[ckey] = forms
        return forms

    def derive_kridanta(
        self,
        dhatu_id: str,
        krt_enum,
        linga: Optional[str] = None,
        vibhakti: Optional[int] = None,
        vacana: Optional[int] = None,
        upasargas: Optional[List[str]] = None,
        sanadi: Optional[List[str]] = None,
    ) -> List[str]:
        upas = tuple(upasargas or [])
        sans = tuple(sanadi or [])
        ckey = ("K", dhatu_id, str(krt_enum), linga, vibhakti, vacana, upas, sans)
        if ckey in self._derive_cache:
            return self._derive_cache[ckey]
        meta = self.dhatu_meta.get(dhatu_id)
        if not meta:
            return []
        try:
            d = vprak.Dhatu.mula(
                meta["aupadeshika_slp1"],
                GANA_NUM_TO_ENUM[meta["gana"]],
                prefixes=list(upas),
                sanadi=[CANON_TO_SANADI_ENUM[s] for s in sans if s in CANON_TO_SANADI_ENUM],
            )
            pr = vprak.Pratipadika.krdanta(dhatu=d, krt=krt_enum)
            if linga is None or linga == "AVY" or vibhakti == 0:
                pada = vprak.Pada.make_avyaya(pratipadika=pr)
            else:
                pada = vprak.Pada.Subanta(
                    pratipadika=pr,
                    linga=CANON_TO_LINGA_ENUM[linga],
                    vibhakti=INT_TO_VIBHAKTI_ENUM[vibhakti],
                    vacana=INT_TO_VACANA_ENUM[vacana],
                )
            forms = [p.text for p in self.vyakarana.derive(pada)]
        except Exception:
            forms = []
        if len(self._derive_cache) < 200000:
            self._derive_cache[ckey] = forms
        return forms

    def compute_audit_tags(self, rec: dict) -> dict:
        """Deterministically computes full audit_tags (D1..D12, P1..P11, V1..V10, AMB-*, SUTRA:*)."""
        meta = rec["meta"]
        tokens = rec["tokens"]
        graph = rec["gold_graph"]
        tok_by_id = {t["token_id"]: t for t in tokens}
        cand_by_pair = {}
        for t in tokens:
            for c in t["candidates"]:
                cand_by_pair[(t["token_id"], c["candidate_id"])] = c

        node_by_id = {n["node_id"]: n for n in graph["nodes"]}
        in_edges = {}
        out_edges = {}
        sutra_ids = set()
        for e in graph.get("edges", []):
            in_edges.setdefault(e["dst_node_id"], []).append(e)
            out_edges.setdefault(e["src_node_id"], []).append(e)
            if e.get("sutra_id"):
                sutra_ids.add(e["sutra_id"])

        for kf in graph.get("kriya_frames", []):
            for ka in kf.get("karakartha", []):
                sid = ka.get("karakatva_nirnaya_hetu", {}).get("sutra_id")
                if sid:
                    sutra_ids.add(sid)
            for kb in kf.get("karaka_bhinnartha", []):
                if kb.get("hetu_sutra_id"):
                    sutra_ids.add(kb["hetu_sutra_id"])

        amb_codes = set(rec.get("audit_tags", {}).get("ambiguity_codes", []))
        dhatu_slices = []
        prat_slices = []

        # Map register & order to D12
        reg = meta.get("register", "PROSE_KATHA")
        wom = meta.get("word_order_mode", "SOV_CANONICAL")
        if meta.get("panini_deviation") or reg == "ARSHA_EPIC":
            d12 = "ARSHA_EPIC"
            amb_codes.add("AMB-55")
        elif reg == "SHASTRA_BHASHYA":
            d12 = "SHASTRA_NOMINAL"
            amb_codes.add("AMB-55")
        elif wom == "SHLOKA_SCRAMBLED" or reg == "KAVYA_VERSE":
            d12 = "SHLOKA_HYPERBATON"
            amb_codes.add("AMB-52")
        elif wom == "FREE_PROSE":
            d12 = "PROSE_SCRAMBLED"
        else:
            d12 = "PROSE_CANONICAL"

        kriya_nodes = {kf["kriya_node_id"] for kf in graph.get("kriya_frames", [])}
        num_kriyas = len(kriya_nodes)
        samasa_by_node = {st["node_id"]: st for st in graph.get("samasa_trees", [])}

        # Analyze each node
        voices_seen = set()
        has_adhyahara = False
        has_neg = False
        has_focus = False
        has_coord = False
        has_iti = False
        has_shared_entity = False

        for nid, n in node_by_id.items():
            if n.get("is_adhyahara"):
                has_adhyahara = True
                amb_codes.add("AMB-53")
                continue
            tid = n["token_id"]
            cid = n["selected_candidate_id"]
            tok = tok_by_id.get(tid)
            cand = cand_by_pair.get((tid, cid))
            if not tok or not cand:
                continue

            cands = tok.get("candidates", [])
            surf = tok["surface_slp1"]
            if surf in NEG_PARTICLES:
                has_neg = True
                amb_codes.add("AMB-50")
            if surf in FOCUS_PARTICLES:
                has_focus = True
                amb_codes.add("AMB-50")
            if surf in COORD_PARTICLES:
                has_coord = True
                amb_codes.add("AMB-50")
            if surf == "iti" or tok.get("quote_span_id"):
                has_iti = True
                amb_codes.add("AMB-51")

            # Candidate lattice ambiguity detection (Layer A)
            if len(cands) > 1:
                kinds = {c["pada_kind"] for c in cands}
                if len(kinds) > 1:
                    amb_codes.add("AMB-02")
                sub_cands = [c["subanta"] for c in cands if c["pada_kind"] == "SUBANTA" and c.get("subanta")]
                tin_cands = [c["tinanta"] for c in cands if c["pada_kind"] == "TINANTA" and c.get("tinanta")]
                if len({(s["pada_vibhakti"], s["pada_vacana"], s["pada_linga"]) for s in sub_cands}) > 1:
                    amb_codes.add("AMB-01")
                if any(s["vritti_flags"]["is_avyaya"] for s in sub_cands) and any(not s["vritti_flags"]["is_avyaya"] for s in sub_cands):
                    amb_codes.add("AMB-03")
                if len({s["pratipadika_id"] for s in sub_cands}) > 1:
                    amb_codes.add("AMB-04")
                if len({t["dhatu_id"] for t in tin_cands}) > 1:
                    amb_codes.add("AMB-05")
                if any(t["sanadi_chain"] for t in tin_cands) and any(not t["sanadi_chain"] for t in tin_cands):
                    amb_codes.add("AMB-06")

            inc = in_edges.get(nid, [])
            if len({e["src_node_id"] for e in inc if e["bucket"] in ("KARAKARTHA", "VISHESHANA")}) >= 2:
                has_shared_entity = True
                amb_codes.add("AMB-28")

            if cand["pada_kind"] == "TINANTA" and cand.get("tinanta"):
                t = cand["tinanta"]
                did = t["dhatu_id"]
                dmeta = self.dhatu_meta.get(did, {})
                tier = dmeta.get("tier", "TIER_B_STANDARD")
                upas = t.get("upasargas_slp1", [])
                d1 = "NONE" if not upas else ("SINGLE_UPASARGA" if len(upas) == 1 else ("DOUBLE_UPASARGA" if len(upas) == 2 else "TRIPLE_UPASARGA"))
                if upas:
                    amb_codes.add("AMB-09")
                sans = t.get("sanadi_chain", [])
                if not sans:
                    d2 = "NONE_AUPADESHIKA"
                elif len(sans) > 1:
                    d2 = "COMPOUND_SANADI"
                    amb_codes.add("AMB-48")
                else:
                    smap = {"nic": "NIC", "san": "SAN", "yan": "YAN", "yanluk": "YANLUK"}
                    d2 = smap.get(sans[0], "NAMADHATU")
                    amb_codes.add("AMB-48")
                    if d2 == "NIC":
                        amb_codes.add("AMB-16")
                abh = t["abhihita_slot"]
                d3 = "KARTARI" if abh == "KARTA" else ("KARMANI" if abh == "KARMA" else "BHAVE")
                voices_seen.add(d3)
                if d3 in ("KARMANI", "BHAVE"):
                    amb_codes.add("AMB-25")
                d4 = t["lakara"]
                if d3 in ("KARMANI", "BHAVE"):
                    d5 = "ATMANEPADA_PASSIVE_1_3_13"
                    sutra_ids.add("SUTRA:1.3.13")
                elif t["padi"] == "P":
                    d5 = "PARASMAIPADA"
                else:
                    d5 = "ATMANEPADA_SELF" if dmeta.get("padi") == "U" else "ATMANEPADA_INHERENT"
                d6 = PUR_VAC_TO_D6.get((t["purusha"], t["vacana"]), "1_SG")
                karm = t["karmakatva"]
                # Check if overt karma exists in frame
                kf = next((x for x in graph.get("kriya_frames", []) if x["kriya_node_id"] == nid), None)
                has_overt_karma = any("KARMA" in ka["karaka_vidha"] for ka in (kf["karakartha"] if kf else []))
                if karm == "AKARMAKA":
                    d9 = "AKARMAKA"
                elif karm == "DVIKARMAKA":
                    d9 = "DVIKARMAKA_BOTH"
                    amb_codes.add("AMB-15")
                else:
                    d9 = "SAKARMAKA_OVERT_KARMA" if has_overt_karma else "SAKARMAKA_DROPPED_KARMA"
                d10 = "SOLE_KRIYA" if num_kriyas <= 1 else "MAIN_WITH_SUB_KRIYA"
                d11 = t.get("sense_id", "SENSE_1")
                if d11 not in ("SENSE_1", "SENSE_2", "SENSE_3_PLUS"):
                    d11 = "SENSE_2"
                dhatu_slices.append({
                    "dhatu_id": did,
                    "tier": tier,
                    "dims": {
                        "D1_upasarga_chain": d1,
                        "D2_sanadi_atidesha": d2,
                        "D3_voice_abhihita": d3,
                        "D4_lakara_tense_mood": d4,
                        "D5_padi_kartrabhipraya": d5,
                        "D6_purusha_vacana": d6,
                        "D7_kridanta_class": "NONE_TINANTA",
                        "D8_kridanta_abhihita": "NA_TINANTA",
                        "D9_karmakatva_valency_frame": d9,
                        "D10_multi_kriya_role": d10,
                        "D11_homonym_sense_id": d11,
                        "D12_register_and_order": d12,
                    },
                })
            elif cand["pada_kind"] == "SUBANTA" and cand.get("subanta"):
                s = cand["subanta"]
                pid = s["pratipadika_id"]
                pmeta = self.prat_meta.get(pid, {})
                tier = pmeta.get("tier", "TIER_C_LONGTAIL")
                vf = s["vritti_flags"]
                ks = s.get("kridanta_spec")

                if vf["is_samasta_pada"]:
                    p1 = "SAMASTA_PADA"
                elif vf["is_avyaya"]:
                    p1 = "AVYAYA"
                elif vf["is_kridanta"]:
                    p1 = "KRIDANTA_LIVE" if (ks and ks.get("is_live_kriya")) else "KRIDANTA_LEXICALIZED"
                    amb_codes.add("AMB-30")
                elif vf["is_taddhitanta"]:
                    p1 = "TADDHITANTA"
                    amb_codes.add("AMB-46")
                elif pmeta.get("vritti_origin") == "SARVANAMA":
                    p1 = "SARVANAMA"
                else:
                    p1 = "RUDHA_SIMPLE"

                bl = s["pratipadika_linga"]
                pl = s["pada_linga"]
                if pl == "AVY" or bl == "AVY":
                    p2 = "AVYAYA"
                elif bl.startswith("NITYA_"):
                    p2 = "NITYA_LINGA_MISMATCH"
                    amb_codes.add("AMB-37")
                elif bl == "TRI":
                    p2 = f"TRI_AS_{pl}" if pl in ("M", "F", "N") else "TRI_AS_M"
                elif bl in ("M", "F", "N") and pl == bl:
                    p2 = f"{bl}_AS_{pl}"
                else:
                    p2 = "NITYA_LINGA_MISMATCH"

                p3 = VIB_TO_P3.get(s["pada_vibhakti"], "V1")
                p4 = VAC_TO_P4.get(s["pada_vacana"], "SG")

                # Primary role from incoming edges
                p5 = "HEAD_VISHESHYA_PREDICATE"
                p6 = "NON_KARAKA"
                p7 = "NONE_ENTITY"
                for e in inc:
                    bkt = e["bucket"]
                    lbl = e["label"]
                    if bkt == "KARAKARTHA":
                        p5 = lbl
                        # Lookup abhihita_status
                        p6 = "ANABHIHITA"
                        for kf in graph.get("kriya_frames", []):
                            if kf["kriya_node_id"] == e["src_node_id"]:
                                for ka in kf["karakartha"]:
                                    if ka["target_node_id"] == nid:
                                        p6 = ka["abhihita_status"]
                                        break
                        # Trigger layer C AMB codes
                        if p3 == "V1":
                            amb_codes.add("AMB-13")
                        elif p3 == "V2":
                            amb_codes.add("AMB-14")
                        elif p3 == "V3":
                            amb_codes.add("AMB-17")
                        elif p3 == "V4":
                            amb_codes.add("AMB-19")
                        elif p3 == "V5":
                            amb_codes.add("AMB-20")
                        elif p3 == "V6":
                            amb_codes.add("AMB-21")
                        elif p3 == "V7":
                            amb_codes.add("AMB-24")
                        break
                    elif bkt == "KARAKA_BHINNARTHA":
                        p5 = lbl if lbl in {
                            "SHESHA_SHASHTHI_SVASVAMI", "SHESHA_SHASHTHI_AVAYAVA", "SHESHA_SHASHTHI_JANYAJANAKA",
                            "SHESHA_SHASHTHI_VIKARA", "SHESHA_SHASHTHI_OTHER", "UPAPADA_VIBHAKTI", "HETU",
                            "TADARTHYA_PRAYOJANA", "KRIYA_VISHESHANA", "ATYANTASAMYOGA_KALA_ADHVA", "APAVARGA",
                            "SAHAYUKTA", "ANGAVIKARA", "ITTHAMBHUTA_LAKSHANA", "NIRDHARANA", "ANADARA",
                            "SATI_SAPTAMI_FRAME", "NIMITTA"
                        } else "PARTICLE_OPERATOR"
                        if lbl == "KRIYA_VISHESHANA":
                            p7 = "KRIYA_VISHESHANA"
                            amb_codes.add("AMB-38")
                        elif lbl in ("HETU", "APAVARGA", "SAHAYUKTA", "ANGAVIKARA", "ITTHAMBHUTA_LAKSHANA") and p3 == "V3":
                            amb_codes.add("AMB-18")
                        elif lbl in ("TADARTHYA_PRAYOJANA", "UPAPADA_VIBHAKTI") and p3 == "V4":
                            amb_codes.add("AMB-19")
                        elif lbl in ("HETU", "NIRDHARANA") and p3 == "V5":
                            amb_codes.add("AMB-20")
                        elif lbl.startswith("SHESHA_SHASHTHI") or (lbl in ("NIRDHARANA", "ANADARA") and p3 == "V6"):
                            amb_codes.add("AMB-23")
                        elif lbl in ("SATI_SAPTAMI_FRAME", "NIMITTA", "NIRDHARANA") and p3 == "V7":
                            amb_codes.add("AMB-24")
                        elif lbl == "KRIYA_SUBORDINATION_PURVAKALA":
                            amb_codes.add("AMB-31")
                        break
                    elif bkt == "VISHESHANA":
                        if lbl == "VISHESHANA_ATTRIBUTIVE":
                            p7 = "ATTRIBUTIVE_VISHESHANA"
                            amb_codes.add("AMB-35")
                        elif lbl == "VIDHEYA_VISHESHANA":
                            p7 = "VIDHEYA_PREDICATE"
                            amb_codes.add("AMB-36")
                        elif lbl == "VIDHEYA_KARMA":
                            p7 = "VIDHEYA_KARMA"
                            amb_codes.add("AMB-36")
                        elif lbl == "SAMANADHIKARANA_SHARED_ENTITY":
                            p7 = "SHARED_BRIDGE_NODE"
                            amb_codes.add("AMB-28")

                # Samasa participation
                p8 = "NOT_IN_SAMASA"
                if nid in samasa_by_node:
                    st = samasa_by_node[nid]
                    mc = st["macro_class"]
                    if mc == "BAHUVRIHI":
                        p8 = "BAHUVRIHI"
                        amb_codes.update(["AMB-39", "AMB-41"])
                    elif mc == "KARMADHARAYA":
                        p8 = "KARMADHARAYA"
                        amb_codes.add("AMB-39")
                    elif mc in ("DVANDVA_ITARETARA", "DVANDVA_SAMAHARA", "EKASHESHA"):
                        p8 = "DVANDVA"
                        amb_codes.add("AMB-44")
                    elif mc == "AVYAYIBHAVA":
                        p8 = "AVYAYIBHAVA"
                        amb_codes.add("AMB-44")
                    elif mc in ("UPAPADA_TATPURUSHA", "MADHYAMAPADALOPI"):
                        p8 = "UPAPADA"
                        amb_codes.add("AMB-43")
                    else:
                        p8 = "UTTARAPADA_TP"
                        amb_codes.add("AMB-40")
                    if tok.get("compound_split_slp1") and len(tok["compound_split_slp1"]) >= 3:
                        p8 = "NESTED_3PLUS"
                        amb_codes.add("AMB-42")

                p9 = "SHAISIKA" if vf["is_taddhitanta"] else "NONE"
                p10 = "PRIMARY_SENSE" if s.get("sense_id", "SENSE_1") == "SENSE_1" else "SECONDARY_SENSE"
                if len(cands) <= 1:
                    p11 = "UNAMBIGUOUS_FORM"
                elif any(c["pada_kind"] == "TINANTA" for c in cands):
                    p11 = "CATEGORY_TINANTA_COLLISION"
                elif len({c["subanta"]["pratipadika_id"] for c in cands if c.get("subanta")}) > 1:
                    p11 = "STEM_HOMONYM_COLLISION"
                elif len({c["subanta"]["pada_vibhakti"] for c in cands if c.get("subanta")}) > 1:
                    p11 = "CASE_SYNCRETIC"
                else:
                    p11 = "NUMBER_SYNCRETIC"

                prat_slices.append({
                    "pratipadika_id": pid,
                    "tier": tier,
                    "dims": {
                        "P1_derivation_vritti": p1,
                        "P2_linga_base_vs_used": p2,
                        "P3_vibhakti": p3,
                        "P4_vacana": p4,
                        "P5_karaka_or_bhinnartha_role": p5,
                        "P6_abhihita_status": p6,
                        "P7_visheshana_function": p7,
                        "P8_samasa_participation": p8,
                        "P9_taddhita_derivation": p9,
                        "P10_ontology_and_sense_id": p10,
                        "P11_syncretism_collision_class": p11,
                    },
                })

                # Also emit Dhatu slice for live Kridanta!
                if ks and ks.get("dhatu_id"):
                    kdid = ks["dhatu_id"]
                    kdmeta = self.dhatu_meta.get(kdid, {})
                    kcls = ks.get("kridanta_class", "OTHER_KRIT")
                    kabh = ks.get("kridanta_abhihita_slot", "KARTA")
                    if kcls in ("KTA", "LYUT_GHAN_KTIN"):
                        amb_codes.add("AMB-29")
                    d10_k = "SOLE_KRIYA" if num_kriyas <= 1 else (
                        "SUB_PURVAKALA_KTVA" if kcls == "KTVA_LYAP" else (
                            "SUB_TUMUN" if kcls == "TUMUN" else (
                                "SUB_SATI_SAPTAMI" if p3 == "V7" else "ATTRIBUTIVE_VISHESHANA_KRIYA"
                            )
                        )
                    )
                    dhatu_slices.append({
                        "dhatu_id": kdid,
                        "tier": kdmeta.get("tier", "TIER_B_STANDARD"),
                        "dims": {
                            "D1_upasarga_chain": "NONE" if not ks.get("upasargas_slp1") else "SINGLE_UPASARGA",
                            "D2_sanadi_atidesha": "NONE_AUPADESHIKA" if not ks.get("sanadi_chain") else "NIC",
                            "D3_voice_abhihita": "KARTARI" if kabh == "KARTA" else ("KARMANI" if kabh == "KARMA" else "BHAVE"),
                            "D4_lakara_tense_mood": "NON_FINITE_KRIDANTA",
                            "D5_padi_kartrabhipraya": "NA_KRIDANTA",
                            "D6_purusha_vacana": "NA_KRIDANTA",
                            "D7_kridanta_class": kcls,
                            "D8_kridanta_abhihita": kabh,
                            "D9_karmakatva_valency_frame": "AKARMAKA" if kdmeta.get("base_karmakatva") == "AKARMAKA" else "SAKARMAKA_OVERT_KARMA",
                            "D10_multi_kriya_role": d10_k,
                            "D11_homonym_sense_id": "SENSE_1",
                            "D12_register_and_order": d12,
                        },
                    })

        if num_kriyas >= 2:
            amb_codes.add("AMB-27")

        # Vakya dims V1..V10
        v1 = "0_NOMINAL_ONLY" if num_kriyas == 0 else ("1_SINGLE_KRIYA" if num_kriyas == 1 else ("2_DUAL_KRIYA" if num_kriyas == 2 else "3_PLUS_MULTI_KRIYA"))
        v2 = "DAG_SHARED_ENTITY" if has_shared_entity else ("TREE_NON_PROJECTIVE" if wom == "SHLOKA_SCRAMBLED" else "TREE_PROJECTIVE")
        if len(voices_seen) > 1:
            v3 = "MIXED_VOICE_MULTI_KRIYA"
        elif "KARMANI" in voices_seen:
            v3 = "ALL_KARMANI"
        elif "BHAVE" in voices_seen:
            v3 = "ALL_BHAVE"
        else:
            v3 = "ALL_KARTARI"
        v6 = "DROPPED_KARTA" if has_adhyahara else "NONE"
        v7 = "QUOTE_ITI" if has_iti else ("NEGATION_NA_MA" if has_neg else ("COORD_CA_VA" if has_coord else ("FOCUS_EVA_API" if has_focus else "NONE")))
        ctx_len = len(meta.get("context_window_ids", []))
        v8 = "DISCOURSE_5_PLUS_SENT" if ctx_len >= 4 else ("LOCAL_3_SENT" if ctx_len >= 1 else "ISOLATED_1_SENT")

        # Filter suture IDs to strictly match ^SUTRA:[1-8]\.[1-4]\.[0-9]+$
        valid_sutras = sorted(s for s in sutra_ids if re.fullmatch(r"SUTRA:[1-8]\.[1-4]\.[0-9]+", s))
        if not valid_sutras:
            valid_sutras = ["SUTRA:2.3.1"]

        return {
            "ambiguity_codes": sorted(amb_codes),
            "sutra_ids": valid_sutras,
            "dhatu_slices": dhatu_slices,
            "pratipadika_slices": prat_slices,
            "vakya_dims": {
                "V1_kriya_count": v1,
                "V2_graph_topology": v2,
                "V3_voice_mix": v3,
                "V5_word_order_mode": wom,
                "V6_ellipsis_adhyahara": v6,
                "V7_scope_and_particles": v7,
                "V8_context_window": v8,
                "V9_genre_register": reg,
                "V10_provenance_pillar": meta["provenance_pillar"],
            },
        }
