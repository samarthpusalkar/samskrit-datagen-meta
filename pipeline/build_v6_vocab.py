#!/usr/bin/env python3
"""
build_v6_vocab.py — Build strictly leakage-free, frequency-ranked prat_vocab.json (32,000 stems)
for PaniniGraph-70M v6.0.

Fixes the v1..v5 alphabetical truncation bug (which cut off TIER_C_LONGTAIL at 'PRAT:haqi:1',
turning the entire i..z half of Sanskrit — na, iva, tu, vA, yat, taTA, saH, karman, yoga, etc. —
into <UNK>, causing 54%-79% token <UNK> and 50%-55% Samasa component <UNK>!).

Strictly excludes ALL 27 held-out OOD works (NFKD stem match) and NEVER reads val/test/ood splits
when constructing the vocabulary.
"""
import json
import os
import re
import shutil
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
CORP_DIR = ROOT / "reference_data/corpora"
PROFILE_DIR = ROOT / "artifacts/profiles"
SPLITS_V5_DIR = ROOT / "artifacts/datasets/splits_v5"
CACHE_DIR = ROOT / "artifacts/datasets/tensor_cache"
EXPORT_ONT_PATH = ROOT / "exports/paninigraph-70m/amarakosha_ontology.json"

from panini_engine import PaniniEngine, clean_slp1, iast_to_slp1
from stage5_build_v5_open_vocab import OOD_WORK_STEMS_NORM, _strip_diacritics_lower

TARGET_VOCAB_SIZE = 32000


def main():
    t0 = time.time()
    print(f"=== Building Frequency-Ranked v6 prat_vocab.json (V={TARGET_VOCAB_SIZE:,}, 0/27 OOD works) ===", flush=True)

    # 1. Preserve v5 prat_vocab backup if not yet saved
    cur_pv = CACHE_DIR / "prat_vocab.json"
    bk_pv = CACHE_DIR / "prat_vocab_v5.json"
    if cur_pv.exists() and not bk_pv.exists():
        shutil.copy2(cur_pv, bk_pv)
        print(f"  Backed up legacy v5 prat_vocab.json -> {bk_pv.name}", flush=True)

    engine = PaniniEngine(load_kosha=False)
    pm = json.loads((PROFILE_DIR / "prat_meta.json").read_text(encoding="utf-8"))
    freq = Counter()

    # 2. Seed all TIER_A_CORE, TIER_B_STANDARD, and Primary-Sense Amarakosha stems with base weight
    for pid, meta in pm.items():
        tier = meta.get("tier", "TIER_C_LONGTAIL")
        if tier == "TIER_A_CORE":
            freq[pid] += 500
        elif tier == "TIER_B_STANDARD":
            freq[pid] += 100
    if EXPORT_ONT_PATH.exists():
        ont = json.loads(EXPORT_ONT_PATH.read_text(encoding="utf-8"))
        for stem in ont.keys():
            pid = engine.prat_lookup.get(stem, f"PRAT:{stem}:1")
            freq[pid] += 5

    # 3. Count frequencies in splits_v5/train.jsonl (candidates + Samasa compound components!)
    tr_p = SPLITS_V5_DIR / "train.jsonl"
    if tr_p.exists():
        with open(tr_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                for tok in r["tokens"]:
                    for c in tok["candidates"]:
                        if c["pada_kind"] == "SUBANTA" and c.get("subanta"):
                            pid = c["subanta"].get("pratipadika_id", "")
                            if pid:
                                freq[pid] += 3
                    for lf in (tok.get("compound_split_slp1") or []):
                        if lf:
                            pid = engine.prat_lookup.get(lf, f"PRAT:{lf}:1")
                            freq[pid] += 6
        print(f"  After train.jsonl: {len(freq):,} unique prat IDs ({time.time()-t0:.1f}s)", flush=True)

    # 4. Count frequencies in ALL non-OOD DCS .conllu files (lemmas + compound stems!)
    dcs_root = CORP_DIR / "dcs/dcs/data/conllu/files"
    iast_cache = {}
    dcs_works_used = 0
    dcs_works_skipped = 0
    dcs_toks = 0
    if dcs_root.exists():
        for wd in sorted(dcs_root.iterdir()):
            if not wd.is_dir():
                continue
            wn = _strip_diacritics_lower(wd.name)
            if any(ow in wn or wn in ow for ow in OOD_WORK_STEMS_NORM):
                dcs_works_skipped += 1
                continue
            dcs_works_used += 1
            for cf in wd.glob("*.conllu"):
                try:
                    lines = cf.read_text(encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    continue
                for line in lines:
                    if not line or line.startswith("#") or "\t" not in line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 6 or not parts[0].isdigit():
                        continue
                    upos = parts[3]
                    if upos in ("VERB", "AUX") and "VerbForm=Part" not in parts[5] and "VerbForm=Conv" not in parts[5] and "VerbForm=Inf" not in parts[5] and "VerbForm=Gdv" not in parts[5]:
                        continue
                    raw_lem = parts[2]
                    if not raw_lem or raw_lem == "_":
                        continue
                    lem = iast_cache.get(raw_lem)
                    if lem is None:
                        lem = clean_slp1(iast_to_slp1(raw_lem))
                        if len(iast_cache) < 500000:
                            iast_cache[raw_lem] = lem
                    if lem:
                        pid = engine.prat_lookup.get(lem, f"PRAT:{lem}:1")
                        freq[pid] += 1
                        dcs_toks += 1
        print(f"  After non-OOD DCS ({dcs_works_used} works, skipped {dcs_works_skipped} OOD works, {dcs_toks:,} tokens): {len(freq):,} unique prat IDs ({time.time()-t0:.1f}s)", flush=True)

    # 5. Count frequencies in ud_ufal Panchatantra combined.conllu (non-OOD!)
    ufal_p = CORP_DIR / "ud_ufal/not-to-release/combined.conllu"
    if ufal_p.exists():
        for line in ufal_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line or line.startswith("#") or "\t" not in line:
                continue
            parts = line.split("\t")
            if len(parts) >= 10 and parts[0].isdigit():
                for kv in parts[9].split("|"):
                    if kv.startswith("LTranslit="):
                        lem = clean_slp1(iast_to_slp1(kv[10:]))
                        if lem:
                            pid = engine.prat_lookup.get(lem, f"PRAT:{lem}:1")
                            freq[pid] += 2
                        break

    # 6. Build exact TARGET_VOCAB_SIZE dictionary (<PAD>=0, <UNK>=1)
    p_vocab = {"<PAD>": 0, "<UNK>": 1}
    for pid, _ in freq.most_common():
        if len(p_vocab) >= TARGET_VOCAB_SIZE:
            break
        if pid not in p_vocab and pid not in ("", "PRAT::1"):
            p_vocab[pid] = len(p_vocab)

    # Atomic save to both prat_vocab_v6.json and prat_vocab.json
    for out_p in (CACHE_DIR / "prat_vocab_v6.json", CACHE_DIR / "prat_vocab.json"):
        tmp = out_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(p_vocab, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, out_p)

    # 7. Diagnostic hit-rate readout on val/ood_shloka/ood_shastra/stress (read-only check!)
    print(f"[PASS] Saved frequency-ranked prat_vocab.json ({len(p_vocab):,} entries) in {time.time()-t0:.1f}s!", flush=True)
    for sp in ("val", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress"):
        sp_p = SPLITS_V5_DIR / f"{sp}.jsonl"
        if not sp_p.exists():
            continue
        hit, tot, shit, stot = 0, 0, 0, 0
        with open(sp_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                for t in r["tokens"]:
                    for c in t["candidates"][:1]:
                        if c["pada_kind"] == "SUBANTA" and c.get("subanta"):
                            tot += 1
                            pid = c["subanta"].get("pratipadika_id", "")
                            st = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else ""
                            if pid in p_vocab or (st and f"PRAT:{st}:1" in p_vocab):
                                hit += 1
                    for lf in (t.get("compound_split_slp1") or []):
                        stot += 1
                        pid = engine.prat_lookup.get(lf, f"PRAT:{lf}:1")
                        if pid in p_vocab or f"PRAT:{lf}:1" in p_vocab:
                            shit += 1
        print(f"  Coverage [{sp:28s}]: tok_hit={100*hit/max(1,tot):5.1f}% ({hit}/{tot}) | samasa_comp_hit={100*shit/max(1,stot):5.1f}% ({shit}/{stot})", flush=True)


if __name__ == "__main__":
    main()
