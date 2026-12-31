#!/usr/bin/env python3
"""
export_kosha_fixed_linga.py — Build Universal Kosha Fixed-Gender Table (`v7_kosha_fixed_linga.json`)
====================================================================================================
Extracts every fixed-gender (N-only, F-only, M-only) Pratipadika directly from Vidyut Kosha's
`PratipadikaEntry.Basic` entries (reconciled with `prat_meta.json` NITYA_N / N / F entries where
Kosha lists a rare homonym) — ZERO manual 30-word stem whitelists!

This powers the universal Paninian 2.2.24 vs 2.4.26 Bahuvrihi theorem across all ~19,000+
fixed-gender Kosha nouns (`vastra`, `caritra`, `vAkya`, `vrata`, `netra`, `cetas`, `CAyA`, etc.):
by contrapositive of 2.4.26 (*paravalliNgaM dvandvatatpuruzayoH*), ANY compound whose Uttarapada
is Nitya-Napumsaka (`N`) or Nitya-Strilinga (`F`), when inflected in a divergent gender
(`m.1.1 -aH`, `f.1.1 -A/-I`), is deterministically an exocentric 2.2.24 Bahuvrihi (`O10_QUALITY_GUNA`).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Set

from vidyut import kosha as vkosha  # type: ignore

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
KOSHA_DIR = ROOT / "reference_data/vidyut-data/kosha"
PROF_DIR = ROOT / "artifacts/profiles"
EXPORT_DIR = ROOT / "exports/paninigraph-70m"
OUT_PATH = EXPORT_DIR / "v7_kosha_fixed_linga.json"


def build_kosha_fixed_linga() -> Dict[str, str]:
    k = vkosha.Kosha(str(KOSHA_DIR))
    ont_map = json.loads((EXPORT_DIR / "amarakosha_ontology.json").read_text(encoding="utf-8"))
    prat_vocab = json.loads((EXPORT_DIR / "prat_vocab.json").read_text(encoding="utf-8"))
    prat_meta = json.loads((PROF_DIR / "prat_meta.json").read_text(encoding="utf-8"))

    # Stems known in our ontology, prat_vocab, or prat_meta (plus all Kosha Basic N/F stems)
    vocab_stems: Set[str] = set(ont_map.keys())
    for k_pid in prat_vocab.keys():
        if k_pid.startswith("PRAT:"):
            parts = k_pid.split(":")
            if len(parts) >= 2 and parts[1]:
                vocab_stems.add(parts[1])

    # 1. Collect exact Vidyut Kosha Basic linga sets across all 168k+ Basic pratipadikas
    basic_lingas: Dict[str, Set[str]] = {}
    for p in k.pratipadikas():
        if not isinstance(p, vkosha.PratipadikaEntry.Basic):
            continue
        lemma = str(p.lemma or "").strip()
        if not lemma or len(lemma) < 2:
            continue
        lgs = {str(x) for x in (p.lingas or ())}
        if lgs:
            basic_lingas.setdefault(lemma, set()).update(lgs)

    # Map Vidyut linga enum strings -> canonical N / F / M
    # Keep ALL Kosha Basic N-only & F-only nouns (universal 2.2.24 Bahuvrihi coverage, ~58k total,
    # filtered to clean alphabetic SLP1 stems of len >= 3 without spaces/hyphens),
    # PLUS M-only stems present in ont_map/prat_vocab so the file stays ultra-compact (~600 KB)!
    fixed: Dict[str, str] = {}
    for lemma, lgs in basic_lingas.items():
        if len(lgs) != 1:
            continue
        if len(lemma) < 3 or not lemma.isalpha():
            continue
        lg = next(iter(lgs))
        if lg == "napuMsaka":
            fixed[lemma] = "N"
        elif lg == "strI":
            fixed[lemma] = "F"
        elif lg == "puM" and lemma in vocab_stems:
            fixed[lemma] = "M"

    # 2. Reconcile classical NITYA_N / fixed-N / fixed-F from prat_meta.json
    # (handles classical N nouns like `netra`='eye', `mitra`='friend', `SaraRa`='refuge' where MW had a rare M homonym)
    for pid, meta in prat_meta.items():
        st = str(meta.get("slp1") or "").strip()
        if not st or len(st) < 3 or not st.isalpha():
            continue
        bl = str(meta.get("base_linga") or "").upper()
        if bl == "NITYA_N":
            fixed[st] = "N"
        elif bl == "NITYA_F":
            fixed[st] = "F"
        elif bl == "N" and st not in fixed:
            fixed[st] = "N"
        elif bl == "N" and fixed.get(st) == "M":
            # prat_meta explicitly marked N (e.g. netra = eye, nayana, locana, SaraRa, hfdaya)
            # Only override M -> N if Kosha did NOT say Trilinga (3 genders)!
            if len(basic_lingas.get(st, set())) <= 1:
                fixed[st] = "N"
        elif bl == "F" and st not in fixed:
            fixed[st] = "F"

    # Remove any stem that is known to be Trilinga in Kosha Basic (3 genders) unless NITYA_N/NITYA_F,
    # and remove pure O10_QUALITY_GUNA adjectives from M-only fixed set so adjectives (nIla, dakza, etc.) stay Trilinga.
    O10_IDX = 9  # O10_QUALITY_GUNA in ONTOLOGY_LIST
    for st in list(fixed.keys()):
        if len(basic_lingas.get(st, set())) >= 3:
            pm_e = prat_meta.get(f"PRAT:{st}:1") or {}
            if str(pm_e.get("base_linga") or "").upper() not in ("NITYA_N", "NITYA_F"):
                del fixed[st]
                continue
        if fixed.get(st) == "M":
            ont_ids = ont_map.get(st) or []
            if ont_ids == [O10_IDX]:
                del fixed[st]

    return dict(sorted(fixed.items()))


def main():
    fixed = build_kosha_fixed_linga()
    # Store compactly as {"N": [...], "F": [...], "M": [...]} for ~35% smaller JSON footprint
    grouped = {
        "N": sorted(k for k, v in fixed.items() if v == "N"),
        "F": sorted(k for k, v in fixed.items() if v == "F"),
        "M": sorted(k for k, v in fixed.items() if v == "M"),
    }
    OUT_PATH.write_text(json.dumps(grouped, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    sz_kb = OUT_PATH.stat().st_size / 1024.0
    print(
        f"[PASS] Exported {OUT_PATH} ({sz_kb:.1f} KB): "
        f"N={len(grouped['N'])}, F={len(grouped['F'])}, M={len(grouped['M'])}, total={len(fixed)}",
        flush=True,
    )
    # Sanity probe across diverse classical stems
    for w in ["vastra", "caritra", "vAkya", "vrata", "netra", "cetas", "CAyA", "mitra", "vizARa", "SaraRa", "hfdaya", "bAhu", "putra", "nIla", "sundara", "dakza"]:
        print(f"  probe {w:10s} -> {fixed.get(w, 'TRI/NONE')}")


if __name__ == "__main__":
    main()
