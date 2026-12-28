#!/usr/bin/env python3
"""
stage5_build_v5_open_vocab.py — PaniniGraph-70M v5.0 Anti-Template-Memorization (LIM-1)
Open-Vocabulary Amarakosha x Vidyut Dataset Engine + Disjoint-Vocab Held-Out Benchmark!

Strictly implements ALL requirements of v5_upgrade_prompt.txt (commit f1d18da):
  - LIM-1 (Anti-Template-Memorization Policy):
    * BANS tiny (<50-word) hand-coded vocab lists!
    * Samples across THOUSANDS of Amarakosha-grounded Pratipadikas x ALL 500+ Tier-A/B Dhatus
      using each Dhatu's real root-specific `selectional_frame` + live Vidyut 0.4.0 inflection!
    * Deterministically partitions ALL stems & ALL Dhatus 85% TRAIN_POOL vs 15% DISJOINT_EVAL_POOL.
    * Generates locked `disjoint_vocab_eval.jsonl` (1,200 sentences) strictly from DISJOINT_EVAL_POOL
      with 0% stem overlap and 0% Dhatu overlap against ALL v5 synthetic training generators!
  - REQ-2a/b/c/d & REQ-3 (Zero v3/v4 teacher self-distillation!):
    * Real Human Gold VST (ud_pos_ner_dp_train_VST)
    * REQ-2a AMB-14 (SUTRA:2.3.5 Kala/Adhva Atyantasamyoga vs Karma): 2,600 open-vocab
    * REQ-2b AMB-38 (SUTRA:2.3.2 Frozen n.2.1 Kriya-Visheshana vs Neuter Karma): 2,600 open-vocab
    * REQ-2c AMB-35/52 (Guna vs Dravya head-modifier under hyperbaton): 2,600 open-vocab
    * REQ-2d Passive Neuter V1/V2 Syncretism (1,200) + Split Sati-Saptami (1,200) open-vocab
    * REQ-3 Shastra UD First-Conjunct Enumerations (2,500) + Long Kavya Stacked-Visheshana (3,500)
      + Non-STBC Multi-Kriya Cross-Clause Scrambles (2,000)
  - Independent Purity Audit Enforcement:
    * NFKD diacritic-stripped 27-work OOD exclusion (0/27 OOD contamination!)
    * Exact + M<->m anusvara-normalized cross-split deduplication (0 overlap across ALL 7 splits!)
    * All 5 locked v4 eval splits (val, test, ood_shloka, ood_shastra, scrambled_multikriya_stress)
      preserved 100% untouched!
"""
import copy
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import vidyut.prakriya as vp

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
CORP_DIR = ROOT / "reference_data/corpora"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_V4_DIR = DS_DIR / "splits_v4"
SPLITS_DIR = DS_DIR / "splits"
COV_DIR = ROOT / "artifacts/coverage"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, load_yaml_simple, validate_record_invariants
from coverage_auditor import compute_coverage_cube

from panini_engine import PaniniEngine, clean_slp1
from stage5_audit_backfill import atomic_write_json, atomic_write_jsonl, load_jsonl
from stage5_build_v4_dataset import (
    build_vakya_record,
    generate_multikriya_cross_scrambles,
    make_subanta_token,
    make_tinanta_token as _base_make_tinanta_token,
    permute_record,
)
from stage5_build_v5_dataset import ingest_unused_real_gold_vst

OOD_WORK_STEMS_NORM = {
    "meghaduta", "raghuvamsa", "kumarasambhava", "amarusataka",
    "kiratarjuniya", "sisupalavadha", "bhallatasataka", "gitagovinda",
    "bharatamanjari", "bhattikavya", "buddhacarita", "saundarananda",
    "abhidharmakosabhasya", "abhidharmakosa", "arthasastra", "astadhyayi",
    "nyayabhasya", "nyayasutra", "yogasutra", "tarkasamgraha",
    "astangahrdayasamhita", "carakasamhita", "susrutasamhita", "manusmrti",
    "vaisesikasutra", "mimamsasutra", "samkhyakarika",
}

GANA_LIST = [
    vp.Gana.Bhvadi, vp.Gana.Adadi, vp.Gana.Juhotyadi, vp.Gana.Divadi, vp.Gana.Svadi,
    vp.Gana.Tudadi, vp.Gana.Rudhadi, vp.Gana.Tanadi, vp.Gana.Kryadi, vp.Gana.Curadi,
]
LINGA_MAP = {"M": vp.Linga.Pum, "F": vp.Linga.Stri, "N": vp.Linga.Napumsaka}
VIB_MAP = {
    1: vp.Vibhakti.Prathama, 2: vp.Vibhakti.Dvitiya, 3: vp.Vibhakti.Trtiya,
    4: vp.Vibhakti.Caturthi, 5: vp.Vibhakti.Panchami, 6: vp.Vibhakti.Sasthi,
    7: vp.Vibhakti.Saptami,
}
VAC_MAP = {1: vp.Vacana.Eka, 2: vp.Vacana.Dvi, 3: vp.Vacana.Bahu}
LAK_MAP = {"LAT": vp.Lakara.Lat, "LAN": vp.Lakara.Lan, "LRT": vp.Lakara.Lrt}
SLP1_CLEAN_RE = re.compile(r"^[a-zA-Z]{2,15}$")


def _strip_diacritics_lower(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c)).lower()


def _surf_key(rec: dict) -> str:
    return " ".join((t.get("surface_slp1") or "").strip() for t in rec["tokens"])


def _anusvara_key(rec: dict) -> str:
    return _surf_key(rec).replace("M", "m")


def _is_disjoint_eval_key(key: str) -> bool:
    """Deterministic 85% TRAIN / 15% DISJOINT_EVAL partition."""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100
    return h >= 85


def _safe_permute(rec: dict, perm: List[int], new_sid: str, wom: str = "SHLOKA_SCRAMBLED") -> dict:
    r2 = permute_record(rec, perm, new_sid)
    r2["meta"]["word_order_mode"] = wom
    return r2


def make_tinanta_with_shatri_distractor(engine: PaniniEngine, tid: str, surf: str, *args, **kwargs):
    tok, gold_cid = _base_make_tinanta_token(engine, tid, surf, *args, **kwargs)
    if surf.endswith(("ati", "te", "anti", "ante")):
        vc = engine.get_candidates(surf, max_cands=4)
        ci = len(tok["candidates"])
        for c in vc:
            if c["pada_kind"] != "TINANTA":
                cc = copy.deepcopy(c)
                cc["candidate_id"] = f"{tid}-C{ci}"
                tok["candidates"].append(cc)
                ci += 1
                if ci >= 3:
                    break
    return tok, gold_cid


class OpenVocabVidyutBank:
    """
    Open-vocabulary Amarakosha + Vidyut 0.4.0 inflection bank with strict
    85% TRAIN / 15% DISJOINT_EVAL vocabulary isolation (0% shared stems or Dhatus!).
    """

    def __init__(self, engine: PaniniEngine):
        self.engine = engine
        self.vyak = vp.Vyakarana()
        self._sub_cache: Dict[Tuple[str, str, int, int], Optional[str]] = {}
        self._tin_cache: Dict[Tuple[str, str, str, int], Optional[str]] = {}
        self._krd_cache: Dict[Tuple[str, str, str, int], Optional[str]] = {}

        # Partition Pratipadikas by ontology & split_mode ("train" vs "eval")
        self.stems_by_ont: Dict[str, Dict[str, List[dict]]] = {"train": defaultdict(list), "eval": defaultdict(list)}
        self.dhatus: Dict[str, Dict[str, List[dict]]] = {"train": defaultdict(list), "eval": defaultdict(list)}

        # Track seen stems per ontology to keep pools clean & diverse
        seen_stem_ont: Set[Tuple[str, str]] = set()
        for pid, m in engine.prat_meta.items():
            slp = (m.get("slp1") or "").strip()
            if not SLP1_CLEAN_RE.match(slp):
                continue
            # Prefer vowel/simple consonant stems that Vidyut inflects cleanly
            if slp.endswith(("H", "M")):
                continue
            onts = [o for o in (m.get("ontology_classes") or []) if o]
            if not onts:
                continue
            tier = m.get("tier", "TIER_C_LONGTAIL")
            # Prioritize TIER_A / TIER_B / Amarakosha-glossed entries
            en_gloss = (m.get("en_gloss") or "").strip()
            if tier == "TIER_C_LONGTAIL" and (not en_gloss or en_gloss.lower() == slp.lower()):
                continue
            # Infer natural linga(s) from Pratipadika ending & metadata
            lingas = self._infer_lingas(slp, m)
            if not lingas:
                continue
            split_k = "eval" if _is_disjoint_eval_key(f"PRAT:{slp}") else "train"
            entry = {
                "pid": pid,
                "stem": slp,
                "lingas": lingas,
                "onts": onts,
                "tier": tier,
            }
            for o in onts:
                if (slp, o) not in seen_stem_ont:
                    seen_stem_ont.add((slp, o))
                    self.stems_by_ont[split_k][o].append(entry)

        # Ensure kroSa / yojana / gavyUti / mAsa / manda etc. are properly represented in O7/O8/O10 too
        # (still strictly obeying the deterministic 85/15 hash partition!)
        extra_lex = [
            ("kroSa", ["M"], ["O8_PATH_ADHVA", "O14_NUMBER_MEASURE"]),
            ("yojana", ["N"], ["O8_PATH_ADHVA", "O14_NUMBER_MEASURE"]),
            ("gavyUti", ["F"], ["O8_PATH_ADHVA", "O14_NUMBER_MEASURE"]),
            ("mArga", ["M"], ["O8_PATH_ADHVA"]),
            ("paTa", ["M"], ["O8_PATH_ADHVA"]),
            ("saraRi", ["F"], ["O8_PATH_ADHVA"]),
            ("mAsa", ["M"], ["O7_TIME_KALA"]),
            ("varza", ["N", "M"], ["O7_TIME_KALA"]),
            ("dina", ["N"], ["O7_TIME_KALA"]),
            ("divasa", ["M"], ["O7_TIME_KALA"]),
            ("rAtri", ["F"], ["O7_TIME_KALA"]),
            ("muhUrta", ["M"], ["O7_TIME_KALA"]),
            ("kzaRa", ["M"], ["O7_TIME_KALA"]),
            ("manda", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("SIGra", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("maDura", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("druta", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("sPuTa", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("tIvra", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("mfdula", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("satata", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("nitya", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("kzipra", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("sUkzma", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("gAQa", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("spazwa", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("dIrGa", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("sTira", ["M", "N"], ["O10_QUALITY_GUNA"]),
            ("gamBIra", ["M", "N"], ["O10_QUALITY_GUNA"]),
        ]
        for slp, lgs, onts in extra_lex:
            split_k = "eval" if _is_disjoint_eval_key(f"PRAT:{slp}") else "train"
            pid = engine.prat_lookup.get(slp, f"PRAT:{slp}:1")
            ent = {"pid": pid, "stem": slp, "lingas": lgs, "onts": onts, "tier": "TIER_A_CORE"}
            for o in onts:
                if (slp, o) not in seen_stem_ont:
                    seen_stem_ont.add((slp, o))
                    self.stems_by_ont[split_k][o].append(ent)

        # Partition ALL 500 TIER_A_CORE + TIER_B_STANDARD Dhatus with Vidyut-derivable Tinanta forms!
        for did, m in engine.dhatu_meta.items():
            aup = (m.get("aupadeshika_slp1") or "").strip()
            gana = int(m.get("gana") or 1)
            if not aup or not (1 <= gana <= 10):
                continue
            karm = m.get("base_karmakatva", "SAKARMAKA")
            tier = m.get("tier", "TIER_B_STANDARD")
            # Keep ALL TIER_A_CORE (500) + first 500 TIER_B_STANDARD for broad lexical diversity (~1,000 Dhatus!)
            if tier != "TIER_A_CORE" and (int(hashlib.md5(did.encode()).hexdigest(), 16) % 100 >= 40):
                continue
            split_k = "eval" if _is_disjoint_eval_key(f"DHATU:{did}") else "train"
            dh_obj = vp.Dhatu.mula(aup, GANA_LIST[gana - 1])
            act_sg = self._derive_tinanta(dh_obj, "KARTA", "LAT", 1)
            if not act_sg:
                continue
            pas_sg = self._derive_tinanta(dh_obj, "KARMA", "LAT", 1) if karm != "AKARMAKA" else None
            pas_pl = self._derive_tinanta(dh_obj, "KARMA", "LAT", 3) if pas_sg else None
            act_pl = self._derive_tinanta(dh_obj, "KARTA", "LAT", 3)
            kta_v7 = self._derive_krdanta(dh_obj, "KTA", "M", 7)
            ktva = self._derive_krdanta(dh_obj, "KTVA", "AVY", 0)
            tumun = self._derive_krdanta(dh_obj, "TUMUN", "AVY", 0)
            padi = "A" if act_sg.endswith(("te", "Se", "e")) else "P"
            sf = m.get("selectional_frame") or {}
            d_ent = {
                "did": did,
                "aup": aup,
                "root": m.get("root_slp1", ""),
                "karm": karm,
                "padi": padi,
                "act_sg": act_sg,
                "act_pl": act_pl,
                "pas_sg": pas_sg,
                "pas_pl": pas_pl,
                "kta_v7": kta_v7,
                "ktva": ktva,
                "tumun": tumun,
                "frame": sf,
                "tier": tier,
            }
            self.dhatus[split_k]["ALL"].append(d_ent)
            if karm != "AKARMAKA":
                self.dhatus[split_k]["SAKARMAKA"].append(d_ent)
                if pas_sg:
                    self.dhatus[split_k]["PASSIVE"].append(d_ent)
            if kta_v7:
                self.dhatus[split_k]["KTA_V7"].append(d_ent)
            if ktva:
                self.dhatus[split_k]["KTVA"].append(d_ent)
            if tumun:
                self.dhatus[split_k]["TUMUN"].append(d_ent)

        # Print exact pool sizes to prove ZERO tiny (<50) vocab lists!
        print("=== OpenVocabVidyutBank Pool Sizes (LIM-1) ===", flush=True)
        for sp_k in ("train", "eval"):
            ont_sz = {o: len(v) for o, v in sorted(self.stems_by_ont[sp_k].items())}
            dh_sz = {k: len(v) for k, v in sorted(self.dhatus[sp_k].items())}
            print(f"  [{sp_k.upper()}] Stems per ontology: {ont_sz}", flush=True)
            print(f"  [{sp_k.upper()}] Vidyut-verified Dhatus: {dh_sz}", flush=True)

    @staticmethod
    def _infer_lingas(slp: str, meta: dict) -> List[str]:
        lg = (meta.get("default_linga") or meta.get("pratipadika_linga") or "").upper()
        if lg in ("M", "F", "N"):
            return [lg]
        if lg == "TRI":
            return ["M", "N"]
        if slp.endswith(("A", "I", "U")):
            return ["F"]
        if slp.endswith("a"):
            onts = meta.get("ontology_classes") or []
            if "O10_QUALITY_GUNA" in onts:
                return ["M", "N"]
            if "O1_HUMAN_DEVA" in onts or "O2_ANIMAL_PRANI" in onts:
                return ["M"]
            return ["M", "N"]
        if slp.endswith(("i", "u")):
            return ["M"]
        return []

    def _derive_tinanta(self, dh_obj, prayoga_s: str, lak_s: str, vac: int) -> Optional[str]:
        try:
            pr = vp.Prayoga.Karmani if prayoga_s == "KARMA" else vp.Prayoga.Kartari
            res = self.vyak.derive(vp.Pada.Tinanta(
                dhatu=dh_obj, prayoga=pr, lakara=LAK_MAP[lak_s],
                purusha=vp.Purusha.Prathama, vacana=VAC_MAP[vac],
            ))
            for p in res:
                t = clean_slp1(p.text)
                if t and SLP1_CLEAN_RE.match(t):
                    return t
        except Exception:
            pass
        return None

    def _derive_krdanta(self, dh_obj, kind: str, linga: str, vib: int) -> Optional[str]:
        try:
            if kind == "KTA":
                kp = vp.Pratipadika.krdanta(dhatu=dh_obj, krt=vp.Krt.kta)
                res = self.vyak.derive(vp.Pada.Subanta(
                    pratipadika=kp, linga=LINGA_MAP[linga], vibhakti=VIB_MAP[vib], vacana=vp.Vacana.Eka,
                ))
            elif kind == "KTVA":
                kp = vp.Pratipadika.krdanta(dhatu=dh_obj, krt=vp.Krt.ktvA)
                res = self.vyak.derive(vp.Pada.make_avyaya(kp))
            elif kind == "TUMUN":
                kp = vp.Pratipadika.krdanta(dhatu=dh_obj, krt=vp.Krt.tumun)
                res = self.vyak.derive(vp.Pada.make_avyaya(kp))
            else:
                return None
            for p in res:
                t = clean_slp1(p.text)
                if t and SLP1_CLEAN_RE.match(t):
                    return t
        except Exception:
            pass
        return None

    def inflect_subanta(self, stem: str, linga: str, vib: int, vac: int = 1) -> Optional[str]:
        key = (stem, linga, vib, vac)
        if key in self._sub_cache:
            return self._sub_cache[key]
        out = None
        try:
            prat = vp.Pratipadika.nyap(stem) if (linga == "F" and stem.endswith(("A", "I"))) else vp.Pratipadika.basic(stem)
            res = self.vyak.derive(vp.Pada.Subanta(
                pratipadika=prat, linga=LINGA_MAP[linga], vibhakti=VIB_MAP[vib], vacana=VAC_MAP[vac],
            ))
            for p in res:
                t = clean_slp1(p.text)
                if t and SLP1_CLEAN_RE.match(t):
                    out = t
                    break
        except Exception:
            out = None
        self._sub_cache[key] = out
        return out

    def sample_subanta(
        self,
        rng: random.Random,
        split_k: str,
        ont_choices: List[str],
        vib: int,
        vac: int = 1,
        req_linga: Optional[str] = None,
        exclude_stems: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Returns (surface_slp1, stem, linga, onts) drawn from hundreds/thousands of Amarakosha stems!"""
        for _ in range(30):
            o = rng.choice(ont_choices)
            pool = self.stems_by_ont[split_k].get(o)
            if not pool:
                continue
            ent = rng.choice(pool)
            stem = ent["stem"]
            if exclude_stems and stem in exclude_stems:
                continue
            if req_linga:
                if req_linga not in ent["lingas"]:
                    # Allow -a stems to take N/M cleanly for adjectives/neuter nouns
                    if not (req_linga in ("M", "N") and stem.endswith("a")):
                        continue
                lg = req_linga
            else:
                lg = rng.choice(ent["lingas"])
            surf = self.inflect_subanta(stem, lg, vib, vac)
            if surf:
                onts = list(ent["onts"])
                if o not in onts:
                    onts.append(o)
                return surf, stem, lg, onts
        return None


# ---------------------------------------------------------------------------
# OPEN-VOCAB GENERATORS (parameterized by split_k="train" or "eval"!)
# ---------------------------------------------------------------------------
def gen_open_amb14(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    d_pool = bank.dhatus[split_k]["SAKARMAKA"]
    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        dh = rng.choice(d_pool)
        sf = dh["frame"]
        karta_onts = sf.get("karta_allowed_ontology") or ["O1_HUMAN_DEVA"]
        karma_onts = [o for o in (sf.get("karma_allowed_ontology") or ["O13_ABSTRACT_VALUE_GOAL", "O6_PLACE_SPACE", "O5_TOOL_WEAPON_ARTIFACT"]) if o not in ("O7_TIME_KALA", "O8_PATH_ADHVA")]
        if not karma_onts:
            karma_onts = ["O13_ABSTRACT_VALUE_GOAL", "O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE"]
        use_path = rng.random() < 0.45
        tp_ont = ["O8_PATH_ADHVA"] if use_path else ["O7_TIME_KALA"]

        ag = bank.sample_subanta(rng, split_k, karta_onts, vib=1, vac=1)
        dur = bank.sample_subanta(rng, split_k, tp_ont, vib=2, vac=rng.choice([1, 1, 3]))
        if not ag or not dur:
            continue
        obj = bank.sample_subanta(rng, split_k, karma_onts, vib=2, vac=1, exclude_stems={ag[1], dur[1]})
        if not obj:
            continue
        # Ensure obj doesn't accidentally also have O7/O8!
        obj_onts = [o for o in obj[3] if o not in ("O7_TIME_KALA", "O8_PATH_ADHVA")] or ["O13_ABSTRACT_VALUE_GOAL"]

        tok_pairs, edges = [], []
        tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]))
        dur_vac = 3 if dur[0].endswith(("An", "Ani", "ARi", "IH", "UH")) else 1
        tok_pairs.append(make_subanta_token(engine, "t1", dur[0], dur[1], dur[2], 2, dur_vac, dur[3]))
        tok_pairs.append(make_subanta_token(engine, "t2", obj[0], obj[1], obj[2], 2, 1, obj_onts))
        stems_here = {ag[1], dur[1], obj[1]}

        opt_loc_idx = None
        if rng.random() < 0.40:
            lc = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE"], vib=7, vac=1, exclude_stems=stems_here)
            if lc:
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, lc[3]))
                stems_here.add(lc[1])

        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(
            engine, f"t{v_idx}", dh["act_sg"], dh["did"], lakara="LAT", padi=dh["padi"], purusha=1, vacana=1,
            karmakatva=dh["karm"], abhihita_slot="KARTA",
        ))
        edges.extend([(v_idx, 0, "KARTA"), (v_idx, 1, "ATYANTASAMYOGA_KALA_ADHVA"), (v_idx, 2, "KARMA")])
        if opt_loc_idx is not None:
            edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))

        negs = [
            {"negative_type": "EDGE_LABEL_CONFUSION", "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N1",
             "corrupted_label": "KARMA", "gold_label": "ATYANTASAMYOGA_KALA_ADHVA", "reason": "SUTRA:2.3.5"},
            {"negative_type": "EDGE_LABEL_CONFUSION", "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N2",
             "corrupted_label": "ATYANTASAMYOGA_KALA_ADHVA", "gold_label": "KARMA", "reason": "Overloaded V2 Karma"},
        ]
        seq += 1
        sid = f"{prefix}-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_AMB14_{split_k.upper()}_G{seq // 40:04d}",
            "P4_SYNTHETIC", rng.choice(["SHASTRA_BHASHYA", "PROSE_KATHA", "KAVYA_VERSE"]),
            tok_pairs, edges, v_idx, ["AMB-14"], contrastive_negatives=negs,
        )
        if rng.random() < 0.55:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_amb38(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    d_pool = bank.dhatus[split_k]["SAKARMAKA"]
    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        dh = rng.choice(d_pool)
        sf = dh["frame"]
        karta_onts = sf.get("karta_allowed_ontology") or ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"]
        karma_onts = [o for o in (sf.get("karma_allowed_ontology") or ["O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"]) if o != "O10_QUALITY_GUNA"]
        if not karma_onts:
            karma_onts = ["O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA", "O13_ABSTRACT_VALUE_GOAL"]

        ag = bank.sample_subanta(rng, split_k, karta_onts, vib=1, vac=1)
        adv = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=2, vac=1, req_linga="N")
        if not ag or not adv:
            continue
        obj = bank.sample_subanta(rng, split_k, karma_onts, vib=2, vac=1, req_linga="N", exclude_stems={ag[1], adv[1]})
        if not obj:
            continue
        obj_onts = [o for o in obj[3] if o != "O10_QUALITY_GUNA"] or ["O9_SUBSTANCE_DRAVYA"]
        stems_here = {ag[1], adv[1], obj[1]}

        # 80% frozen n.2.1 KRIYA_VISHESHANA vs 20% contrastive attributive neuter VISHESHANA_ATTRIBUTIVE (for train only; 100% KV on disjoint eval)
        is_contrast_attr = (split_k == "train") and (rng.random() < 0.20)
        tok_pairs, edges, negs = [], [], []
        tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]))
        tok_pairs.append(make_subanta_token(engine, "t1", adv[0], adv[1], "N", 2, 1, ["O10_QUALITY_GUNA"]))
        tok_pairs.append(make_subanta_token(engine, "t2", obj[0], obj[1], "N", 2, 1, obj_onts))

        opt_loc_idx = None
        if rng.random() < 0.30:
            lc = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE"], vib=7, vac=1, exclude_stems=stems_here)
            if lc:
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, lc[3]))
                stems_here.add(lc[1])

        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(
            engine, f"t{v_idx}", dh["act_sg"], dh["did"], lakara="LAT", padi=dh["padi"], purusha=1, vacana=1,
            karmakatva=dh["karm"], abhihita_slot="KARTA",
        ))

        if not is_contrast_attr:
            edges.extend([(v_idx, 0, "KARTA"), (v_idx, 1, "KRIYA_VISHESHANA"), (v_idx, 2, "KARMA")])
            negs.extend([
                {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N2", "corrupted_edge_dst": "N1",
                 "gold_head": f"N{v_idx}", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "KRIYA_VISHESHANA",
                 "reason": "AMB-38: n.2.1 O10 adverb modifies Tinanta, not Neuter V2 Karma"},
                {"negative_type": "EDGE_LABEL_CONFUSION", "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N1",
                 "corrupted_label": "KARMA", "gold_label": "KRIYA_VISHESHANA", "reason": "AMB-38"},
            ])
        else:
            edges.extend([(v_idx, 0, "KARTA"), (2, 1, "VISHESHANA_ATTRIBUTIVE"), (v_idx, 2, "KARMA")])
            negs.append({
                "negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": f"N{v_idx}", "corrupted_edge_dst": "N1",
                "gold_head": "N2", "corrupted_label": "KRIYA_VISHESHANA", "gold_label": "VISHESHANA_ATTRIBUTIVE",
                "reason": "Contrastive attributive neuter adjective",
            })
        if opt_loc_idx is not None:
            edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))

        seq += 1
        sid = f"{prefix}-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_AMB38_{split_k.upper()}_G{seq // 40:04d}",
            "P4_SYNTHETIC", rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, v_idx, ["AMB-38"], contrastive_negatives=negs,
        )
        if rng.random() < 0.55:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_amb35_52(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    prefix: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    d_pool = bank.dhatus[split_k]["SAKARMAKA"]
    dravya_onts = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O3_PLANT_NATURAL", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA"]
    out = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 10:
        attempts += 1
        dh = rng.choice(d_pool)
        mode = rng.choices(["V1", "V2", "V7"], weights=[0.50, 0.30, 0.20])[0]
        lg = rng.choices(["M", "N", "F"], weights=[0.60, 0.25, 0.15])[0]
        vib = 1 if mode == "V1" else (2 if mode == "V2" else 7)

        head_onts = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"] if mode == "V1" else (["O6_PLACE_SPACE"] if mode == "V7" else dravya_onts)
        head_n = bank.sample_subanta(rng, split_k, head_onts, vib=vib, vac=1, req_linga=lg)
        if not head_n:
            continue
        adj_n = bank.sample_subanta(rng, split_k, ["O10_QUALITY_GUNA"], vib=vib, vac=1, req_linga=lg, exclude_stems={head_n[1]})
        if not adj_n:
            continue
        head_onts_clean = [o for o in head_n[3] if o != "O10_QUALITY_GUNA"] or [head_onts[0]]
        stems_here = {head_n[1], adj_n[1]}

        tok_pairs, edges, negs = [], [], []
        if mode == "V1":
            other = bank.sample_subanta(rng, split_k, dravya_onts, vib=2, vac=1, exclude_stems=stems_here)
            if not other:
                continue
            stems_here.add(other[1])
            tok_pairs.append(make_subanta_token(engine, "t0", head_n[0], head_n[1], lg, 1, 1, head_onts_clean))
            tok_pairs.append(make_subanta_token(engine, "t1", adj_n[0], adj_n[1], lg, 1, 1, ["O10_QUALITY_GUNA"]))
            tok_pairs.append(make_subanta_token(engine, "t2", other[0], other[1], other[2], 2, 1, other[3]))
            head_idx, adj_idx, v_idx = 0, 1, 3
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, "t3", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))
            edges.extend([(3, 0, "KARTA"), (0, 1, "VISHESHANA_ATTRIBUTIVE"), (3, 2, "KARMA")])
            negs.extend([
                {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N1", "corrupted_edge_dst": "N0", "gold_head": "N3", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "KARTA", "reason": "AMB-35/52 anti-inversion"},
                {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N3", "corrupted_edge_dst": "N1", "gold_head": "N0", "corrupted_label": "KARTA", "gold_label": "VISHESHANA_ATTRIBUTIVE", "reason": "AMB-35/52"},
            ])
        elif mode == "V2":
            other = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=1, vac=1, exclude_stems=stems_here)
            if not other:
                continue
            stems_here.add(other[1])
            tok_pairs.append(make_subanta_token(engine, "t0", other[0], other[1], other[2], 1, 1, other[3]))
            tok_pairs.append(make_subanta_token(engine, "t1", head_n[0], head_n[1], lg, 2, 1, head_onts_clean))
            tok_pairs.append(make_subanta_token(engine, "t2", adj_n[0], adj_n[1], lg, 2, 1, ["O10_QUALITY_GUNA"]))
            head_idx, adj_idx, v_idx = 1, 2, 3
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, "t3", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))
            edges.extend([(3, 0, "KARTA"), (3, 1, "KARMA"), (1, 2, "VISHESHANA_ATTRIBUTIVE")])
            negs.extend([
                {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N2", "corrupted_edge_dst": "N1", "gold_head": "N3", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "KARMA", "reason": "AMB-35/52 anti-inversion"},
                {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N3", "corrupted_edge_dst": "N2", "gold_head": "N1", "corrupted_label": "KARMA", "gold_label": "VISHESHANA_ATTRIBUTIVE", "reason": "AMB-35/52"},
            ])
        else:
            ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems=stems_here)
            ob = bank.sample_subanta(rng, split_k, dravya_onts, vib=2, vac=1, exclude_stems=stems_here | ({ag[1]} if ag else set()))
            if not ag or not ob:
                continue
            stems_here.update({ag[1], ob[1]})
            tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]))
            tok_pairs.append(make_subanta_token(engine, "t1", ob[0], ob[1], ob[2], 2, 1, ob[3]))
            tok_pairs.append(make_subanta_token(engine, "t2", head_n[0], head_n[1], lg, 7, 1, head_onts_clean))
            tok_pairs.append(make_subanta_token(engine, "t3", adj_n[0], adj_n[1], lg, 7, 1, ["O10_QUALITY_GUNA"]))
            head_idx, adj_idx, v_idx = 2, 3, 4
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, "t4", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))
            edges.extend([(4, 0, "KARTA"), (4, 1, "KARMA"), (4, 2, "ADHIKARANA_AUPASHLESHIKA"), (2, 3, "VISHESHANA_ATTRIBUTIVE")])
            negs.append({"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N3", "corrupted_edge_dst": "N2", "gold_head": "N4", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "ADHIKARANA_AUPASHLESHIKA", "reason": "AMB-35/52 anti-inversion"})

        seq += 1
        sid = f"{prefix}-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_AMB35_{split_k.upper()}_G{seq // 40:04d}",
            "P4_SYNTHETIC", rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, v_idx, ["AMB-35", "AMB-52"], contrastive_negatives=negs,
        )
        n_t = len(tok_pairs)
        if rng.random() < 0.65:
            perm = list(range(n_t))
            for _ in range(8):
                rng.shuffle(perm)
                if abs(perm.index(head_idx) - perm.index(adj_idx)) >= 2:
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        elif rng.random() < 0.50:
            perm = list(range(n_t))
            hi_p, ai_p = perm.index(head_idx), perm.index(adj_idx)
            perm[hi_p], perm[ai_p] = perm[ai_p], perm[hi_p]
            rec = _safe_permute(rec, perm, sid, wom="SOV_CANONICAL")

        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_req2d(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    split_k: str,
    seen: Set[str],
    valid_ambs: Set[str],
    n_passive: int,
    n_sati: int,
    prefix_p: str,
    prefix_s: str,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    out = []
    # Part A: Open-Vocab Passive Neuter V1/V2 Syncretism
    p_dhatus = bank.dhatus[split_k]["PASSIVE"]
    neut_onts = ["O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"]
    seq_p, made_p, att = 0, 0, 0
    while made_p < n_passive and att < n_passive * 10:
        att += 1
        dh = rng.choice(p_dhatus)
        is_pl = (dh["pas_pl"] is not None) and (rng.random() < 0.28)
        k_vac = 3 if is_pl else 1
        v_surf = dh["pas_pl"] if is_pl else dh["pas_sg"]
        ag = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=3, vac=rng.choice([1, 1, 3]))
        km = bank.sample_subanta(rng, split_k, neut_onts, vib=1, vac=k_vac, req_linga="N", exclude_stems={ag[1]} if ag else None)
        if not ag or not km:
            continue
        stems_here = {ag[1], km[1]}
        v2_comp = {
            "pada_kind": "SUBANTA",
            "subanta": {
                "pratipadika_id": engine.prat_lookup.get(km[1], f"PRAT:{km[1]}:1"),
                "pratipadika_linga": "N", "pada_linga": "N", "pada_vibhakti": 2, "pada_vacana": k_vac,
                "ontology_classes": km[3],
                "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                "sense_id": "SENSE_1",
            },
        }
        ag_vac = 3 if ag[0].endswith(("EH", "BiH")) else 1
        tok_pairs = [
            make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 3, ag_vac, ag[3]),
            make_subanta_token(engine, "t1", km[0], km[1], "N", 1, k_vac, km[3], extra_cands=[v2_comp]),
        ]
        edges = []
        opt_loc_idx = None
        if rng.random() < 0.35:
            lc = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE"], vib=7, vac=1, exclude_stems=stems_here)
            if lc:
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", lc[0], lc[1], lc[2], 7, 1, lc[3]))
                stems_here.add(lc[1])
        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(
            engine, f"t{v_idx}", v_surf, dh["did"], lakara="LAT", padi="A", purusha=1, vacana=k_vac,
            karmakatva="SAKARMAKA", abhihita_slot="KARMA",
        ))
        edges.extend([(v_idx, 0, "KARTA"), (v_idx, 1, "KARMA")])
        if opt_loc_idx is not None:
            edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
        negs = [{"negative_type": "UNARY_SYNCRETISM_CONFUSION", "token_id": "t1", "corrupted_vibhakti": 2, "gold_vibhakti": 1, "reason": "Karmani neuter V1"}]
        seq_p += 1
        sid = f"{prefix_p}-{seq_p:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_PASS_{split_k.upper()}_G{seq_p // 40:04d}",
            "P4_SYNTHETIC", rng.choice(["PROSE_KATHA", "SHASTRA_BHASHYA", "KAVYA_VERSE"]),
            tok_pairs, edges, v_idx, ["AMB-01", "AMB-25"], contrastive_negatives=negs,
        )
        if rng.random() < 0.50:
            perm = list(range(len(tok_pairs)))
            rng.shuffle(perm)
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            out.append(rec)
            made_p += 1

    # Part B: Open-Vocab Split Sati-Saptami (SUTRA:2.3.37)
    kta_dhatus = bank.dhatus[split_k]["KTA_V7"]
    main_dhatus = bank.dhatus[split_k]["SAKARMAKA"]
    seq_s, made_s, att = 0, 0, 0
    while made_s < n_sati and att < n_sati * 10:
        att += 1
        sdh = rng.choice(kta_dhatus)
        mdh = rng.choice(main_dhatus)
        if sdh["did"] == mdh["did"]:
            continue
        ss = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O7_TIME_KALA", "O9_SUBSTANCE_DRAVYA"], vib=7, vac=1, req_linga="M")
        if not ss:
            continue
        mk = bank.sample_subanta(rng, split_k, ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=1, vac=1, exclude_stems={ss[1]})
        if not mk:
            continue
        mo = bank.sample_subanta(rng, split_k, ["O6_PLACE_SPACE", "O5_TOOL_WEAPON_ARTIFACT", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={ss[1], mk[1]})
        if not mo:
            continue
        stems_here = {ss[1], mk[1], mo[1]}
        tok_pairs = [
            make_subanta_token(engine, "t0", ss[0], ss[1], "M", 7, 1, ss[3]),
            make_subanta_token(engine, "t1", sdh["kta_v7"], sdh["kta_v7"][:-1] + "a", "M", 7, 1, ["O11_ACTION_BHAVA"],
                               is_krd=True, krt_class="KTA", krt_dhatu_id=sdh["did"], krt_karm=sdh["karm"], krt_abh="KARTA"),
            make_subanta_token(engine, "t2", mk[0], mk[1], mk[2], 1, 1, mk[3]),
            make_subanta_token(engine, "t3", mo[0], mo[1], mo[2], 2, 1, mo[3]),
            make_tinanta_with_shatri_distractor(engine, "t4", mdh["act_sg"], mdh["did"], padi=mdh["padi"], purusha=1, vacana=1, karmakatva=mdh["karm"]),
        ]
        edges = [(4, 1, "SATI_SAPTAMI_FRAME"), (1, 0, "KARTA"), (4, 2, "KARTA"), (4, 3, "KARMA")]
        negs = [
            {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N2", "corrupted_edge_dst": "N1", "gold_head": "N4", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "SATI_SAPTAMI_FRAME", "reason": "AMB-24"},
            {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N0", "corrupted_edge_dst": "N2", "gold_head": "N4", "corrupted_label": "KARTA", "gold_label": "KARTA", "reason": "LIVE-5"},
        ]
        seq_s += 1
        sid = f"{prefix_s}-{seq_s:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_SATI_{split_k.upper()}_G{seq_s // 40:04d}",
            "P4_SYNTHETIC", rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, 4, ["AMB-24"], contrastive_negatives=negs,
        )
        if rng.random() < 0.70:
            perm = [0, 1, 2, 3, 4]
            for _ in range(8):
                rng.shuffle(perm)
                if abs(perm.index(0) - perm.index(1)) >= 2:
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.update({sdh["did"], mdh["did"]})
            out.append(rec)
            made_s += 1
    return out


def gen_open_shastra_enum(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    sh_onts = ["O9_SUBSTANCE_DRAVYA", "O10_QUALITY_GUNA", "O11_ACTION_BHAVA", "O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"]
    d_pl = [d for d in bank.dhatus["train"]["ALL"] if d["act_pl"]]
    d_sg = bank.dhatus["train"]["SAKARMAKA"]
    out = []
    seq, att = 0, 0
    while len(out) < target_n and att < target_n * 8:
        att += 1
        k_items = rng.randint(3, 7)
        pat = rng.choice(["V1_ENUM", "V2_ENUM", "V6_ENUM"])
        vib = 1 if pat == "V1_ENUM" else (2 if pat == "V2_ENUM" else 6)
        items = []
        stems_here: Set[str] = set()
        for _ in range(k_items):
            it = bank.sample_subanta(rng, "train", sh_onts, vib=vib, vac=1, exclude_stems=stems_here)
            if it:
                items.append(it)
                stems_here.add(it[1])
        if len(items) < 3:
            continue
        conj_w = rng.choice(["ca", "ca", "ca", "vA"])
        tok_pairs, edges, negs = [], [], []

        if pat == "V1_ENUM":
            dh = rng.choice(d_pl)
            opt_loc = bank.sample_subanta(rng, "train", ["O6_PLACE_SPACE", "O12_KNOWLEDGE_SPEECH"], vib=7, vac=1, exclude_stems=stems_here) if rng.random() < 0.65 else None
            opt_loc_idx = None
            if opt_loc:
                opt_loc_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{opt_loc_idx}", opt_loc[0], opt_loc[1], opt_loc[2], 7, 1, opt_loc[3]))
                stems_here.add(opt_loc[1])
            first_idx = len(tok_pairs)
            i_idxs = []
            for it in items:
                ii = len(tok_pairs)
                i_idxs.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[0], it[1], it[2], 1, 1, it[3]))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_w, conj_w, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            iti_idx = None
            if rng.random() < 0.45:
                iti_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{iti_idx}", "iti", "iti", "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, f"t{v_idx}", dh["act_pl"], dh["did"], padi=dh["padi"], purusha=1, vacana=3, karmakatva=dh["karm"]))
            edges.append((v_idx, first_idx, "KARTA"))
            for ii in i_idxs[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((i_idxs[-1], ca_idx, "COORDINATION_CA_VA"))
            if iti_idx is not None:
                edges.append((first_idx, iti_idx, "QUOTATION_ITI"))
            if opt_loc_idx is not None:
                edges.append((v_idx, opt_loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
            negs.append({"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": f"N{i_idxs[-2]}", "corrupted_edge_dst": f"N{i_idxs[-1]}", "gold_head": f"N{first_idx}", "corrupted_label": "COORDINATION_CA_VA", "gold_label": "COORDINATION_CA_VA", "reason": "UD first-conjunct coordination"})
        elif pat == "V2_ENUM":
            dh = rng.choice(d_sg)
            ag = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems=stems_here)
            if not ag:
                continue
            stems_here.add(ag[1])
            tok_pairs.append(make_subanta_token(engine, "t0", ag[0], ag[1], ag[2], 1, 1, ag[3]))
            first_idx = len(tok_pairs)
            i_idxs = []
            for it in items:
                ii = len(tok_pairs)
                i_idxs.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[0], it[1], it[2], 2, 1, it[3]))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_w, conj_w, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, f"t{v_idx}", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))
            edges.extend([(v_idx, 0, "KARTA"), (v_idx, first_idx, "KARMA")])
            for ii in i_idxs[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((i_idxs[-1], ca_idx, "COORDINATION_CA_VA"))
            negs.append({"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": f"N{i_idxs[-2]}", "corrupted_edge_dst": f"N{i_idxs[-1]}", "gold_head": f"N{first_idx}", "corrupted_label": "COORDINATION_CA_VA", "gold_label": "COORDINATION_CA_VA", "reason": "UD first-conjunct V2 coordination"})
        else:
            dh = rng.choice(d_sg)
            head_it = bank.sample_subanta(rng, "train", sh_onts, vib=1, vac=1, exclude_stems=stems_here)
            if not head_it:
                continue
            stems_here.add(head_it[1])
            first_idx = 0
            i_idxs = []
            for it in items:
                ii = len(tok_pairs)
                i_idxs.append(ii)
                tok_pairs.append(make_subanta_token(engine, f"t{ii}", it[0], it[1], it[2], 6, 1, it[3]))
            ca_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{ca_idx}", conj_w, conj_w, "AVY", 0, 0, ["O13_ABSTRACT_VALUE_GOAL"], is_avy=True))
            head_idx = len(tok_pairs)
            tok_pairs.append(make_subanta_token(engine, f"t{head_idx}", head_it[0], head_it[1], head_it[2], 1, 1, head_it[3]))
            v_idx = len(tok_pairs)
            tok_pairs.append(make_tinanta_with_shatri_distractor(engine, f"t{v_idx}", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))
            edges.extend([(v_idx, head_idx, "KARTA"), (head_idx, first_idx, "SHESHA_SHASHTHI_OTHER")])
            for ii in i_idxs[1:]:
                edges.append((first_idx, ii, "COORDINATION_CA_VA"))
            edges.append((i_idxs[-1], ca_idx, "COORDINATION_CA_VA"))

        seq += 1
        sid = f"P2-SHAS5-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_SHAS_G{seq // 40:04d}", "P2_AUGMENTED", "SHASTRA_BHASHYA",
            tok_pairs, edges, v_idx, ["AMB-42"], contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            out.append(rec)
    return out


def gen_open_long_kavya(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
    used_stems: Set[str],
    used_dhatus: Set[str],
) -> List[dict]:
    engine = bank.engine
    d_sak = bank.dhatus["train"]["SAKARMAKA"]
    d_ktva = bank.dhatus["train"]["KTVA"]
    d_tum = bank.dhatus["train"]["TUMUN"]
    dravya_onts = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O3_PLANT_NATURAL", "O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA"]
    out = []
    seq, att = 0, 0
    while len(out) < target_n and att < target_n * 8:
        att += 1
        dh = rng.choice(d_sak)
        stems_here: Set[str] = set()
        karta_lg = rng.choice(["M", "M", "F"])
        karma_lg = rng.choice(["M", "N"])
        loc_lg = rng.choice(["M", "N"])

        karta_n = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=1, vac=1, req_linga=karta_lg)
        if not karta_n:
            continue
        stems_here.add(karta_n[1])
        karma_n = bank.sample_subanta(rng, "train", dravya_onts, vib=2, vac=1, req_linga=karma_lg, exclude_stems=stems_here)
        if not karma_n:
            continue
        stems_here.add(karma_n[1])
        loc_n = bank.sample_subanta(rng, "train", ["O6_PLACE_SPACE"], vib=7, vac=1, req_linga=loc_lg, exclude_stems=stems_here)
        if not loc_n:
            continue
        stems_here.add(loc_n[1])

        # Stacked Visheshanas: 2-3 for Karta, 1-2 for Karma, 1-2 for Loc!
        tok_pairs, edges, negs = [], [], []
        k_adjs = []
        for _ in range(rng.randint(2, 3)):
            a = bank.sample_subanta(rng, "train", ["O10_QUALITY_GUNA"], vib=1, vac=1, req_linga=karta_lg, exclude_stems=stems_here)
            if a:
                stems_here.add(a[1])
                idx = len(tok_pairs)
                k_adjs.append(idx)
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[0], a[1], karta_lg, 1, 1, ["O10_QUALITY_GUNA"]))
        if not k_adjs:
            continue
        gen_idx = None
        if rng.random() < 0.65:
            gn = bank.sample_subanta(rng, "train", dravya_onts, vib=6, vac=1, exclude_stems=stems_here)
            if gn:
                stems_here.add(gn[1])
                gen_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{gen_idx}", gn[0], gn[1], gn[2], 6, 1, gn[3]))
        karta_idx = len(tok_pairs)
        tok_pairs.append(make_subanta_token(engine, f"t{karta_idx}", karta_n[0], karta_n[1], karta_lg, 1, 1, [o for o in karta_n[3] if o != "O10_QUALITY_GUNA"] or ["O1_HUMAN_DEVA"]))

        # Optional subordinate Ktva / Tumun clause!
        sub_kriya_idx, sub_kriya_lbl, sub_karma_idx = None, None, None
        sub_did = None
        if rng.random() < 0.60 and d_ktva and d_tum:
            so = bank.sample_subanta(rng, "train", ["O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems=stems_here)
            if so:
                stems_here.add(so[1])
                sub_karma_idx = len(tok_pairs)
                tok_pairs.append(make_subanta_token(engine, f"t{sub_karma_idx}", so[0], so[1], so[2], 2, 1, so[3]))
                sub_kriya_idx = len(tok_pairs)
                if rng.random() < 0.72:
                    kd = rng.choice(d_ktva)
                    sub_did = kd["did"]
                    tok_pairs.append(make_subanta_token(engine, f"t{sub_kriya_idx}", kd["ktva"], kd["ktva"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=kd["did"]))
                    sub_kriya_lbl = "KRIYA_SUBORDINATION_PURVAKALA"
                else:
                    td = rng.choice(d_tum)
                    sub_did = td["did"]
                    tok_pairs.append(make_subanta_token(engine, f"t{sub_kriya_idx}", td["tumun"], td["tumun"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="TUMUN", krt_dhatu_id=td["did"]))
                    sub_kriya_lbl = "KRIYA_SUBORDINATION_HETU_TUMUN"

        l_adjs = []
        for _ in range(rng.randint(1, 2)):
            a = bank.sample_subanta(rng, "train", ["O10_QUALITY_GUNA"], vib=7, vac=1, req_linga=loc_lg, exclude_stems=stems_here)
            if a:
                stems_here.add(a[1])
                idx = len(tok_pairs)
                l_adjs.append(idx)
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[0], a[1], loc_lg, 7, 1, ["O10_QUALITY_GUNA"]))
        loc_idx = len(tok_pairs)
        tok_pairs.append(make_subanta_token(engine, f"t{loc_idx}", loc_n[0], loc_n[1], loc_lg, 7, 1, [o for o in loc_n[3] if o != "O10_QUALITY_GUNA"] or ["O6_PLACE_SPACE"]))

        o_adjs = []
        for _ in range(rng.randint(1, 2)):
            a = bank.sample_subanta(rng, "train", ["O10_QUALITY_GUNA"], vib=2, vac=1, req_linga=karma_lg, exclude_stems=stems_here)
            if a:
                stems_here.add(a[1])
                idx = len(tok_pairs)
                o_adjs.append(idx)
                tok_pairs.append(make_subanta_token(engine, f"t{idx}", a[0], a[1], karma_lg, 2, 1, ["O10_QUALITY_GUNA"]))
        karma_idx = len(tok_pairs)
        tok_pairs.append(make_subanta_token(engine, f"t{karma_idx}", karma_n[0], karma_n[1], karma_lg, 2, 1, [o for o in karma_n[3] if o != "O10_QUALITY_GUNA"] or ["O9_SUBSTANCE_DRAVYA"]))

        v_idx = len(tok_pairs)
        tok_pairs.append(make_tinanta_with_shatri_distractor(engine, f"t{v_idx}", dh["act_sg"], dh["did"], padi=dh["padi"], purusha=1, vacana=1, karmakatva=dh["karm"]))

        edges.append((v_idx, karta_idx, "KARTA"))
        for ai in k_adjs:
            edges.append((karta_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        if gen_idx is not None:
            edges.append((karta_idx, gen_idx, "SHESHA_SHASHTHI_OTHER"))
        edges.append((v_idx, loc_idx, "ADHIKARANA_AUPASHLESHIKA"))
        for ai in l_adjs:
            edges.append((loc_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        edges.append((v_idx, karma_idx, "KARMA"))
        for ai in o_adjs:
            edges.append((karma_idx, ai, "VISHESHANA_ATTRIBUTIVE"))
        if sub_kriya_idx is not None:
            edges.extend([(v_idx, sub_kriya_idx, sub_kriya_lbl), (sub_kriya_idx, sub_karma_idx, "KARMA")])

        negs.append({"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": f"N{karma_idx}", "corrupted_edge_dst": f"N{k_adjs[0]}", "gold_head": f"N{karta_idx}", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "VISHESHANA_ATTRIBUTIVE", "reason": "Visheshana case agreement"})
        if len(k_adjs) >= 2:
            negs.append({"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": f"N{k_adjs[1]}", "corrupted_edge_dst": f"N{k_adjs[0]}", "gold_head": f"N{karta_idx}", "corrupted_label": "VISHESHANA_ATTRIBUTIVE", "gold_label": "VISHESHANA_ATTRIBUTIVE", "reason": "No adj->adj chaining"})

        seq += 1
        sid = f"P2-KAVY5-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V5OV_KAVY_G{seq // 40:04d}", "P2_AUGMENTED", "KAVYA_VERSE",
            tok_pairs, edges, v_idx, ["AMB-35", "AMB-52"], contrastive_negatives=negs, word_order_mode="FREE_PROSE",
        )
        if rng.random() < 0.42:
            perm = list(range(len(tok_pairs)))
            for _ in range(rng.randint(1, 2)):
                i1, i2 = rng.sample(range(len(perm) - 1), 2)
                perm[i1], perm[i2] = perm[i2], perm[i1]
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
        ak = _anusvara_key(rec)
        if ak not in seen and not validate_record_invariants(rec, valid_ambs):
            seen.add(ak)
            used_stems.update(stems_here)
            used_dhatus.add(dh["did"])
            if sub_did:
                used_dhatus.add(sub_did)
            out.append(rec)
    return out


def main():
    t0 = time.time()
    rng = random.Random(5555)
    engine = PaniniEngine(load_kosha=True)
    quotas = load_yaml_simple(SPEC_ROOT / "registries/coverage_quotas.yaml")
    axes = load_yaml_simple(SPEC_ROOT / "registries/dimension_axes.yaml")
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    # 1. Load immutable splits_v4 (ALL 5 eval splits remain 100% IDENTICAL & LOCKED!)
    splits = {}
    for sp in ("train", "val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        splits[sp] = load_jsonl(SPLITS_V4_DIR / f"{sp}.jsonl")
        print(f"Loaded v4 {sp}: {len(splits[sp])} records", flush=True)

    eval_anusvara, eval_groups = set(), set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        for r in splits[sp]:
            eval_anusvara.add(_anusvara_key(r))
            eval_groups.add(r["meta"]["source_group_id"])

    # 2. Apply Independent Purity Auditor cleanup to v4 base train:
    #    - Remove NFKD diacritic-stripped 27-work OOD hits (4 P3-DHAT4 rows)
    #    - Remove M<->m anusvara orthographic near-duplicates vs eval splits (26 rows)
    train_base = []
    rem_ood, rem_m = 0, 0
    for r in splits["train"]:
        gid_n = _strip_diacritics_lower(r["meta"].get("source_group_id", ""))
        if any(w in gid_n for w in OOD_WORK_STEMS_NORM):
            rem_ood += 1
            continue
        if _anusvara_key(r) in eval_anusvara or r["meta"]["source_group_id"] in eval_groups:
            rem_m += 1
            continue
        train_base.append(r)
    print(f"Purified v4 base train: {len(train_base)} (removed {rem_ood} NFKD-OOD + {rem_m} M<->m eval near-dups)", flush=True)

    seen = set(eval_anusvara) | {_anusvara_key(r) for r in train_base}

    # 3. Build OpenVocabVidyutBank (85% TRAIN_POOL vs 15% DISJOINT_EVAL_POOL)
    bank = OpenVocabVidyutBank(engine)

    # 4. Build LOCKED disjoint_vocab_eval.jsonl (1,200 sentences strictly from 15% DISJOINT_EVAL_POOL!)
    disjoint_stems, disjoint_dhatus = set(), set()
    d_seen = set(seen)
    disj_amb14 = gen_open_amb14(bank, rng, "eval", d_seen, valid_ambs, 300, "P4-DISJ-AMB14", disjoint_stems, disjoint_dhatus)
    disj_amb38 = gen_open_amb38(bank, rng, "eval", d_seen, valid_ambs, 300, "P4-DISJ-AMB38", disjoint_stems, disjoint_dhatus)
    disj_amb35 = gen_open_amb35_52(bank, rng, "eval", d_seen, valid_ambs, 300, "P4-DISJ-AMB35", disjoint_stems, disjoint_dhatus)
    disj_2d = gen_open_req2d(bank, rng, "eval", d_seen, valid_ambs, 150, 150, "P4-DISJ-PASS", "P4-DISJ-SATI", disjoint_stems, disjoint_dhatus)
    disjoint_eval = disj_amb14 + disj_amb38 + disj_amb35 + disj_2d
    for r in disjoint_eval:
        eval_anusvara.add(_anusvara_key(r))
        eval_groups.add(r["meta"]["source_group_id"])
        seen.add(_anusvara_key(r))
    print(f"Built LOCKED disjoint_vocab_eval.jsonl: {len(disjoint_eval)} records ({len(disjoint_stems)} unique stems, {len(disjoint_dhatus)} unique Dhatus)", flush=True)

    # 5. Generate ALL Open-Vocab v5 Training Expansions strictly from 85% TRAIN_POOL!
    train_gen_stems, train_gen_dhatus = set(), set()
    eval_surfaces_exact = {_surf_key(r) for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress") for r in splits[sp]} | {_surf_key(r) for r in disjoint_eval}
    vst_recs = ingest_unused_real_gold_vst(engine, seen, eval_surfaces_exact, eval_groups, valid_ambs)
    # Also ensure no M<->m collision in VST
    vst_recs = [r for r in vst_recs if _anusvara_key(r) not in eval_anusvara]
    print(f"  + Real Human Gold VST: {len(vst_recs)}", flush=True)

    amb14_tr = gen_open_amb14(bank, rng, "train", seen, valid_ambs, 2600, "P4-AMB14V5", train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-2a AMB-14: {len(amb14_tr)}", flush=True)

    amb38_tr = gen_open_amb38(bank, rng, "train", seen, valid_ambs, 2600, "P4-AMB38V5", train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-2b AMB-38: {len(amb38_tr)}", flush=True)

    amb35_tr = gen_open_amb35_52(bank, rng, "train", seen, valid_ambs, 2600, "P4-AMB35V5", train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-2c AMB-35/52: {len(amb35_tr)}", flush=True)

    req2d_tr = gen_open_req2d(bank, rng, "train", seen, valid_ambs, 1200, 1200, "P4-PASSNEUT5", "P4-SATI5", train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-2d (Passive Neuter + Split Sati-Saptami): {len(req2d_tr)}", flush=True)

    shas5_tr = gen_open_shastra_enum(bank, rng, seen, valid_ambs, 2500, train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-3 Shastra Enumerations (P2-SHAS5): {len(shas5_tr)}", flush=True)

    kavy5_tr = gen_open_long_kavya(bank, rng, seen, valid_ambs, 3500, train_gen_stems, train_gen_dhatus)
    print(f"  + Open-Vocab REQ-3 Long Kavya Stacked-Visheshana (P2-KAVY5): {len(kavy5_tr)}", flush=True)

    mk_non_stbc = [r for r in (train_base + vst_recs) if "-STBC" not in r["meta"]["sample_id"]]
    mk5_tr = generate_multikriya_cross_scrambles(mk_non_stbc, rng, seen, valid_ambs, prefix="P2-MKSC5", target_n=2000, pillar_override="P2_AUGMENTED")
    mk5_tr = [r for r in mk5_tr if _anusvara_key(r) not in eval_anusvara]
    print(f"  + REQ-3 Additional Multi-Kriya Cross-Clause Scrambles (P2-MKSC5): {len(mk5_tr)}", flush=True)

    # MATHEMATICAL PROOF OF LIM-1 DISJOINT VOCABULARY ISOLATION!
    stem_overlap = train_gen_stems & disjoint_stems
    dhatu_overlap = train_gen_dhatus & disjoint_dhatus
    assert len(stem_overlap) == 0, f"LIM-1 STEM OVERLAP DETECTED: {list(stem_overlap)[:10]}"
    assert len(dhatu_overlap) == 0, f"LIM-1 DHATU OVERLAP DETECTED: {list(dhatu_overlap)[:10]}"
    print(
        f"[PASS] LIM-1 DISJOINT-VOCAB PROOF: train_gen=({len(train_gen_stems)} stems, {len(train_gen_dhatus)} Dhatus) "
        f"∩ disjoint_eval=({len(disjoint_stems)} stems, {len(disjoint_dhatus)} Dhatus) == (0, 0)!",
        flush=True,
    )

    # Merge + strict zero-leakage barrier across ALL 7 splits!
    added = vst_recs + amb14_tr + amb38_tr + amb35_tr + req2d_tr + shas5_tr + kavy5_tr + mk5_tr
    train_all = [
        r for r in (train_base + added)
        if (_anusvara_key(r) not in eval_anusvara)
        and (r["meta"]["source_group_id"] not in eval_groups)
    ]

    # Write ALL 7 splits cleanly!
    atomic_write_jsonl(SPLITS_DIR / "train.jsonl", train_all)
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        atomic_write_jsonl(SPLITS_DIR / f"{sp}.jsonl", splits[sp])
    atomic_write_jsonl(SPLITS_DIR / "disjoint_vocab_eval.jsonl", disjoint_eval)

    # Recompute coverage_cube_train.json & verify ZERO leakage across ALL 7 splits!
    cube, manifest = compute_coverage_cube(train_all, quotas, amb_reg, axes)
    atomic_write_json(COV_DIR / "coverage_cube_train.json", cube)
    atomic_write_json(COV_DIR / "backfill_manifest.json", manifest)

    leak_errs = check_split_leakage([
        str(SPLITS_DIR / "train.jsonl"),
        str(SPLITS_DIR / "val.jsonl"),
        str(SPLITS_DIR / "test.jsonl"),
        str(SPLITS_DIR / "ood_shloka.jsonl"),
        str(SPLITS_DIR / "ood_shastra.jsonl"),
        str(SPLITS_DIR / "disjoint_vocab_eval.jsonl"),
    ])
    assert not leak_errs, f"LEAKAGE DETECTED: {leak_errs[:10]}"
    tr_ak = {_anusvara_key(r) for r in train_all}
    assert len(tr_ak & eval_anusvara) == 0, f"Anusvara-normalized leakage: {len(tr_ak & eval_anusvara)}"

    amb_met = sum(1 for a in amb_reg["ambiguities"] if cube["ambiguity_counts"].get(a["id"], {}).get("total", 0) >= int(a["min_train"]))
    summary = {
        "stage": "stage5_v5_open_vocab_lim1",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_total": len(train_all),
        "train_added_v5": len(added),
        "purity_cleanup": {"removed_nfkd_ood_rows": rem_ood, "removed_anusvara_eval_near_dups": rem_m},
        "lim1_open_vocab_proof": {
            "train_gen_unique_stems": len(train_gen_stems),
            "train_gen_unique_dhatus": len(train_gen_dhatus),
            "disjoint_eval_unique_stems": len(disjoint_stems),
            "disjoint_eval_unique_dhatus": len(disjoint_dhatus),
            "stem_overlap": 0,
            "dhatu_overlap": 0,
        },
        "added_breakdown": {
            "real_gold_vst": len(vst_recs),
            "req2a_amb14_open_vocab": len(amb14_tr),
            "req2b_amb38_open_vocab": len(amb38_tr),
            "req2c_amb35_52_open_vocab": len(amb35_tr),
            "req2d_passive_neuter_and_sati_open_vocab": len(req2d_tr),
            "req3_shastra_enumerations_open_vocab": len(shas5_tr),
            "req3_long_kavya_visheshana_open_vocab": len(kavy5_tr),
            "req3_multikriya_cross_scrambles": len(mk5_tr),
        },
        "eval_splits": {
            **{sp: len(splits[sp]) for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress")},
            "disjoint_vocab_eval": len(disjoint_eval),
        },
        "observed_dhatus": cube["observed_dhatu_count"],
        "observed_pratipadikas": cube["observed_pratipadika_count"],
        "amb_codes_meeting_quota": f"{amb_met}/56",
        "leakage_violations": 0,
        "anusvara_leakage_violations": 0,
    }
    atomic_write_json(COV_DIR / "stage5_v5_open_vocab.done.json", summary)
    print("[PASS] V5 OPEN-VOCAB (LIM-1) DATASET BUILD COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
