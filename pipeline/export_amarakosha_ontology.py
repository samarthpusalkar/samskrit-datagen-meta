#!/usr/bin/env python3
"""
export_amarakosha_ontology.py — Exports compact `amarakosha_ontology.json` (REQ-1)
mapping Stage-1 Amarakosha-grounded SLP1 Pratipadikas -> list of O1..O14 integer indices
(aligned 1-to-1 with paninigraph_model.ONTOLOGY_LIST) for 100% browser/client parity!
"""
import argparse
import json
from pathlib import Path

from paninigraph_model import ONTOLOGY_TO_ID

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
PRAT_META = ROOT / "artifacts/profiles/prat_meta.json"
DEFAULT_OUT = ROOT / "exports/paninigraph-70m/amarakosha_ontology.json"


def export_ontology(out_path: Path, include_all_nondefault: bool = True) -> dict:
    pm = json.loads(PRAT_META.read_text(encoding="utf-8"))
    # Merge homonyms per canonical SLP1 stem preserving priority order
    stem_to_ids = {}
    for pid, meta in pm.items():
        slp1 = (meta.get("slp1") or "").strip()
        if not slp1:
            continue
        onts = [ONTOLOGY_TO_ID[o] for o in (meta.get("ontology_classes") or []) if o in ONTOLOGY_TO_ID]
        if not onts:
            continue
        tier = meta.get("tier", "TIER_C_LONGTAIL")
        en_gloss = (meta.get("en_gloss") or "").strip()
        # Include all TIER_A / TIER_B entries, all entries with real Amarakosha glosses,
        # and all entries whose ontology differs from generic fallback [12] (O13_ABSTRACT_VALUE_GOAL)
        is_grounded = (
            tier in ("TIER_A_CORE", "TIER_B_STANDARD")
            or (en_gloss and en_gloss.lower() != slp1.lower())
            or (include_all_nondefault and onts != [12])
        )
        if not is_grounded:
            continue
        if slp1 not in stem_to_ids:
            stem_to_ids[slp1] = list(onts)
        else:
            for oi in onts:
                if oi not in stem_to_ids[slp1]:
                    stem_to_ids[slp1].append(oi)

    # Canonical Paninian lexical grounding overrides (fixes gloss substring artifacts such as
    # kroSa "ear-shot" -> O4_BODY_PART instead of O8_PATH_ADHVA, and ensures core AMB-14/38/35 stems
    # carry their exact O7_TIME_KALA(6), O8_PATH_ADHVA(7), O10_QUALITY_GUNA(9) indices).
    canonical_overrides = {
        # O8_PATH_ADHVA (7) + O14_NUMBER_MEASURE (13)
        "kroSa": [7, 13], "yojana": [7, 13], "gavyUti": [7, 13],
        "aDvan": [7], "paTin": [7], "mArga": [7], "paTa": [7], "saraRi": [7],
        # O7_TIME_KALA (6)
        "mAsa": [6], "varza": [6], "dina": [6], "divasa": [6], "rAtri": [6],
        "ahorAtra": [6], "saMvatsara": [6], "pakza": [6], "muhUrta": [6],
        "kzaRa": [6], "ftu": [6], "kAla": [6], "zaRmAsa": [6], "pradoza": [6], "vasanta": [6],
    }
    for k, vals in canonical_overrides.items():
        stem_to_ids[k] = list(vals)

    canonical_guna_ensure = (
        "manda", "SIGra", "maDura", "druta", "sPuTa", "tIvra", "mfdula", "satata",
        "nitya", "kzipra", "sUkzma", "gAQa", "spazwa", "dIrGa", "sTira", "nirantara",
        "laGu", "gamBIra", "suKa", "sADu", "vispazwa", "cAru", "cira", "sundara",
        "vIra", "DArmika", "mahat", "vidvas", "prAjYa", "SuBra", "uttama", "SrezWa",
        "vfdDa", "taruRa", "SUra", "DIra", "SAnta", "krUra", "prabala", "kuSala",
        "pavitra", "balavat", "dayAlu", "nIla", "Sveta", "rakta", "tIkzRa", "divya",
    )
    for k in canonical_guna_ensure:
        if k not in stem_to_ids:
            stem_to_ids[k] = [9]
        elif 9 not in stem_to_ids[k]:
            stem_to_ids[k].insert(0, 9)

    # Sort deterministically by SLP1 key and serialize compactly
    ordered = {k: stem_to_ids[k] for k in sorted(stem_to_ids.keys())}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(text, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[PASS] Exported {len(ordered):,} Amarakosha-grounded SLP1 Pratipadikas -> {out_path} ({size_kb:.1f} KB)")
    for sample_k in ("rAma", "SilA", "bARa", "mAsa", "kroSa", "SIGHram", "vIra", "nfpA", "nfpa", "gfha", "SAstra", "putralABa"):
        if sample_k in ordered:
            print(f"  sample '{sample_k}': {ordered[sample_k]}")
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    export_ontology(Path(args.out))


if __name__ == "__main__":
    main()
