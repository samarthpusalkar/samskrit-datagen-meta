#!/usr/bin/env python3
"""
stage5_append_v6_delta2.py — Surgical Delta-2 Open-Vocab Scrambled Multi-Kriya & Passive/Sati+Hetu Appender.

Implements DELTA 2 of `v6_final_delta_prompt.txt` (commit eff373e) strictly from TRAIN_POOL
(0% stem & Dhatu overlap with DISJOINT_EVAL_POOL, 0 eval surface/M<->m leakage, 0/27 OOD, 0 INV viol):
  1. P4-PASSV3G (2,000): Passive V3 KARTA (O1/O2 animate) + V3 KARANA (O5/O9 tool/substance) +
     V1 KARMA + V7 ADHIKARANA under full scrambling (75%) & canonical (25%), with KARAKA_SWAP
     contrastive negatives penalizing tool->KARTA and agent->KARANA!
  2. P4-SATIHETUG (2,000): Split Sati-Saptami (2.3.37: [N:V7] + [Kta:V7]) + V3 HETU (O13/O11
     abstract cause) attached to the main finite verb (NOT the Sati-Saptami participle!), 75%
     scrambled placing the V3 HETU right beside the Sati-Saptami participle with WRONG_HEAD_CONFUSION!
  3. P4-MK3G (3,000): 2-Kriya & 3-Kriya Open-Vocab Scrambled compositions combining Tumun +
     Ktva/Lyap + Sati-Saptami + active/passive main verbs with distinct Yogyata V2 objects &
     WRONG_HEAD_CONFUSION contrastive negatives!
"""
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
DS_DIR = ROOT / "artifacts/datasets"
SPLITS_DIR = DS_DIR / "splits"

sys.path.insert(0, str(SPEC_ROOT / "tools"))
from validate_schemas import check_split_leakage, validate_record_invariants

from panini_engine import PaniniEngine
from stage5_build_v4_dataset import build_vakya_record, make_subanta_token
from stage5_build_v5_open_vocab import (
    OpenVocabVidyutBank,
    _anusvara_key,
    _safe_permute,
    _surf_key,
    make_tinanta_with_shatri_distractor,
)
from stage5_build_v5_1_dataset import LOCKED_EVAL_SPLITS


def _clip_gt2(rec: dict):
    for t in rec["tokens"]:
        for c in t["candidates"]:
            if c.get("subanta"):
                onts = c["subanta"].get("ontology_classes") or ["O13_ABSTRACT_VALUE_GOAL"]
                if len(onts) > 2:
                    c["subanta"]["ontology_classes"] = onts[:2]


def gen_pass_v3_karta_karana(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
) -> List[dict]:
    """DELTA 2.1: Passive V3 animate KARTA + V3 inanimate KARANA + V1 KARMA + V7 ADHIKARANA."""
    engine = bank.engine
    d_pool = bank.dhatus["train"]["PASSIVE"]
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        dh = rng.choice(d_pool)
        agent = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"], vib=3, vac=1)
        if not agent:
            continue
        tool = bank.sample_subanta(rng, "train", ["O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA"], vib=3, vac=1, exclude_stems={agent[1]})
        if not tool:
            continue
        obj = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O3_PLANT_NATURAL", "O9_SUBSTANCE_DRAVYA"], vib=1, vac=1, exclude_stems={agent[1], tool[1]})
        if not obj:
            continue
        loc = bank.sample_subanta(rng, "train", ["O6_PLACE_SPACE"], vib=7, vac=1, exclude_stems={agent[1], tool[1], obj[1]})
        if not loc:
            continue

        # Ensure clean disjoint animacy ontologies (agent strictly animate, tool strictly inanimate!)
        ag_ont = [o for o in agent[3] if o in ("O1_HUMAN_DEVA", "O2_ANIMAL_PRANI")] or ["O1_HUMAN_DEVA"]
        tl_ont = [o for o in tool[3] if o in ("O5_TOOL_WEAPON_ARTIFACT", "O9_SUBSTANCE_DRAVYA")] or ["O5_TOOL_WEAPON_ARTIFACT"]

        tok_pairs = [
            make_subanta_token(engine, "t0", agent[0], agent[1], agent[2], 3, 1, ag_ont[:2]),
            make_subanta_token(engine, "t1", tool[0], tool[1], tool[2], 3, 1, tl_ont[:2]),
            make_subanta_token(engine, "t2", loc[0], loc[1], loc[2], 7, 1, loc[3][:2]),
            make_subanta_token(engine, "t3", obj[0], obj[1], obj[2], 1, 1, obj[3][:2]),
            make_tinanta_with_shatri_distractor(
                engine, "t4", dh["pas_sg"], dh["did"],
                padi="A", purusha=1, vacana=1, karmakatva="SAKARMAKA", abhihita_slot="KARMA",
            ),
        ]
        edges = [
            (4, 0, "KARTA"),
            (4, 1, "KARANA"),
            (4, 2, "ADHIKARANA_AUPASHLESHIKA"),
            (4, 3, "KARMA"),
        ]
        negs = [
            {"negative_type": "KARAKA_SWAP", "corrupted_edge_src": "N4", "corrupted_edge_dst": "N1", "corrupted_label": "KARTA", "gold_label": "KARANA", "reason": "DELTA-2.1 tool cannot be passive KARTA"},
            {"negative_type": "KARAKA_SWAP", "corrupted_edge_src": "N4", "corrupted_edge_dst": "N0", "corrupted_label": "KARANA", "gold_label": "KARTA", "reason": "DELTA-2.1 animate agent is passive KARTA"},
        ]
        seq += 1
        sid = f"P4-PASSV3G-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V6GA_PASSV3_G{seq // 50:04d}",
            "P4_SYNTHETIC", rng.choice(["PROSE_KATHA", "KAVYA_VERSE", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, 4, ["AMB-17", "AMB-01"], contrastive_negatives=negs,
        )
        if rng.random() < 0.78:
            perm = list(range(5))
            for _ in range(8):
                rng.shuffle(perm)
                if perm != list(range(5)):
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
            rec["meta"]["provenance_pillar"] = "P4_SYNTHETIC"
        _clip_gt2(rec)
        sk, ak = _surf_key(rec), _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if validate_record_invariants(rec, valid_ambs):
            continue
        seen.add(sk); seen.add(ak)
        out.append(rec)
    return out


def gen_sati_plus_v3_hetu(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
) -> List[dict]:
    """DELTA 2.2: Split Sati-Saptami (2.3.37) + V3 HETU (O13/O11) attaching to main verb (NOT Sati participle!)."""
    engine = bank.engine
    d_main = bank.dhatus["train"]["SAKARMAKA"]
    d_sati = bank.dhatus["train"]["KTA_V7"]
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        dm = rng.choice(d_main)
        ds = rng.choice(d_sati)
        if ds["did"] == dm["did"]:
            continue
        sati_subj = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O7_TIME_KALA", "O9_SUBSTANCE_DRAVYA"], vib=7, vac=1, req_linga="M")
        if not sati_subj:
            continue
        karta = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA"], vib=1, vac=1, exclude_stems={sati_subj[1]})
        if not karta:
            continue
        karma = bank.sample_subanta(rng, "train", ["O6_PLACE_SPACE", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH", "O5_TOOL_WEAPON_ARTIFACT"], vib=2, vac=1, exclude_stems={sati_subj[1], karta[1]})
        if not karma:
            continue
        hetu = bank.sample_subanta(rng, "train", ["O13_ABSTRACT_VALUE_GOAL", "O11_ACTION_BHAVA"], vib=3, vac=1, exclude_stems={sati_subj[1], karta[1], karma[1]})
        if not hetu:
            continue

        hetu_ont = [o for o in hetu[3] if o in ("O13_ABSTRACT_VALUE_GOAL", "O11_ACTION_BHAVA")] or ["O13_ABSTRACT_VALUE_GOAL"]
        kta_stem = (ds["kta_v7"][:-1] + "a") if ds["kta_v7"].endswith("e") else ds["kta_v7"]
        tok_pairs = [
            make_subanta_token(engine, "t0", sati_subj[0], sati_subj[1], "M", 7, 1, sati_subj[3][:2]),
            make_subanta_token(engine, "t1", ds["kta_v7"], kta_stem, "M", 7, 1, ["O11_ACTION_BHAVA"], is_krd=True, krt_class="KTA", krt_dhatu_id=ds["did"], krt_karm=ds["karm"], krt_abh="KARTA"),
            make_subanta_token(engine, "t2", hetu[0], hetu[1], hetu[2], 3, 1, hetu_ont[:2]),
            make_subanta_token(engine, "t3", karta[0], karta[1], karta[2], 1, 1, karta[3][:2]),
            make_subanta_token(engine, "t4", karma[0], karma[1], karma[2], 2, 1, karma[3][:2]),
            make_tinanta_with_shatri_distractor(engine, "t5", dm["act_sg"], dm["did"], padi=dm["padi"], purusha=1, vacana=1, karmakatva=dm["karm"]),
        ]
        edges = [
            (1, 0, "KARTA"),
            (5, 1, "SATI_SAPTAMI_FRAME"),
            (5, 2, "HETU"),
            (5, 3, "KARTA"),
            (5, 4, "KARMA"),
        ]
        negs = [
            {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N1", "corrupted_edge_dst": "N2", "gold_head": "N5", "corrupted_label": "KARANA", "gold_label": "HETU", "reason": "DELTA-2.2 V3 HETU attaches to main verb, not Sati participle"},
            {"negative_type": "KARAKA_SWAP", "corrupted_edge_src": "N5", "corrupted_edge_dst": "N2", "corrupted_label": "KARANA", "gold_label": "HETU", "reason": "DELTA-2.2 O13/O11 V3 is HETU (2.3.23)"},
        ]
        seq += 1
        sid = f"P4-SATIHETUG-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V6GA_SATIHETU_G{seq // 50:04d}",
            "P4_SYNTHETIC", rng.choice(["KAVYA_VERSE", "SHASTRA_BHASHYA", "PROSE_KATHA"]),
            tok_pairs, edges, 5, ["AMB-24", "AMB-23", "AMB-27"], contrastive_negatives=negs,
        )
        if rng.random() < 0.80:
            # 50% adversarial: explicitly split t0 & t1 and place t2 (V3 HETU) adjacent to t1 (Sati Kta)!
            if rng.random() < 0.50:
                perm = [3, 1, 2, 4, 0, 5] if rng.random() < 0.5 else [0, 4, 2, 1, 5, 3]
            else:
                perm = list(range(6))
                for _ in range(8):
                    rng.shuffle(perm)
                    if perm != list(range(6)):
                        break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
            rec["meta"]["provenance_pillar"] = "P4_SYNTHETIC"
        _clip_gt2(rec)
        sk, ak = _surf_key(rec), _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if validate_record_invariants(rec, valid_ambs):
            continue
        seen.add(sk); seen.add(ak)
        out.append(rec)
    return out


def gen_multikriya_3verb_scrambled(
    bank: OpenVocabVidyutBank,
    rng: random.Random,
    seen: Set[str],
    valid_ambs: Set[str],
    target_n: int,
) -> List[dict]:
    """DELTA 2.3: 3-Kriya Open-Vocab Scrambled (Ktva + Tumun + Active/Passive Tinanta with distinct V2 objects)."""
    engine = bank.engine
    d_sak = bank.dhatus["train"]["SAKARMAKA"]
    d_ktva = bank.dhatus["train"]["KTVA"]
    d_tum = bank.dhatus["train"]["TUMUN"]
    out: List[dict] = []
    seq = 0
    attempts = 0
    while len(out) < target_n and attempts < target_n * 12:
        attempts += 1
        d1 = rng.choice(d_ktva)
        d2 = rng.choice(d_tum)
        d3 = rng.choice(d_sak)
        if len({d1["did"], d2["did"], d3["did"]}) < 3:
            continue
        karta = bank.sample_subanta(rng, "train", ["O1_HUMAN_DEVA"], vib=1, vac=1)
        if not karta:
            continue
        obj1 = bank.sample_subanta(rng, "train", ["O9_SUBSTANCE_DRAVYA", "O3_PLANT_NATURAL", "O5_TOOL_WEAPON_ARTIFACT"], vib=2, vac=1, exclude_stems={karta[1]})
        if not obj1:
            continue
        obj2 = bank.sample_subanta(rng, "train", ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"], vib=2, vac=1, exclude_stems={karta[1], obj1[1]})
        if not obj2:
            continue
        loc = bank.sample_subanta(rng, "train", ["O6_PLACE_SPACE"], vib=7, vac=1, exclude_stems={karta[1], obj1[1], obj2[1]})
        if not loc:
            continue

        tok_pairs = [
            make_subanta_token(engine, "t0", karta[0], karta[1], karta[2], 1, 1, karta[3][:2]),
            make_subanta_token(engine, "t1", obj1[0], obj1[1], obj1[2], 2, 1, obj1[3][:2]),
            make_subanta_token(engine, "t2", d1["ktva"], d1["ktva"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="KTVA_LYAP", krt_dhatu_id=d1["did"]),
            make_subanta_token(engine, "t3", obj2[0], obj2[1], obj2[2], 2, 1, obj2[3][:2]),
            make_subanta_token(engine, "t4", d2["tumun"], d2["tumun"], "AVY", 0, 0, ["O11_ACTION_BHAVA"], is_avy=True, is_krd=True, krt_class="TUMUN", krt_dhatu_id=d2["did"]),
            make_subanta_token(engine, "t5", loc[0], loc[1], loc[2], 7, 1, loc[3][:2]),
            make_tinanta_with_shatri_distractor(engine, "t6", d3["act_sg"], d3["did"], padi=d3["padi"], purusha=1, vacana=1, karmakatva=d3["karm"]),
        ]
        edges = [
            (6, 0, "KARTA"),
            (2, 1, "KARMA"),
            (6, 2, "KRIYA_SUBORDINATION_PURVAKALA"),
            (4, 3, "KARMA"),
            (6, 4, "KRIYA_SUBORDINATION_HETU_TUMUN"),
            (6, 5, "ADHIKARANA_AUPASHLESHIKA"),
        ]
        negs = [
            {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N4", "corrupted_edge_dst": "N0", "gold_head": "N6", "corrupted_label": "KARTA", "gold_label": "KARTA", "reason": "V1 KARTA attaches to finite Tinanta, not Tumun"},
            {"negative_type": "WRONG_HEAD_CONFUSION", "corrupted_edge_src": "N2", "corrupted_edge_dst": "N0", "gold_head": "N6", "corrupted_label": "KARTA", "gold_label": "KARTA", "reason": "V1 KARTA attaches to finite Tinanta"},
        ]
        seq += 1
        sid = f"P4-MK3G-{seq:05d}"
        rec = build_vakya_record(
            engine, sid, f"V6GA_MK3G_G{seq // 50:04d}",
            "P4_SYNTHETIC", rng.choice(["KAVYA_VERSE", "PROSE_KATHA", "SHASTRA_BHASHYA"]),
            tok_pairs, edges, 6, ["AMB-27", "AMB-31"], contrastive_negatives=negs,
        )
        if rng.random() < 0.85:
            perm = list(range(7))
            for _ in range(8):
                rng.shuffle(perm)
                if perm != list(range(7)):
                    break
            rec = _safe_permute(rec, perm, sid, wom="SHLOKA_SCRAMBLED")
            rec["meta"]["provenance_pillar"] = "P4_SYNTHETIC"
        _clip_gt2(rec)
        sk, ak = _surf_key(rec), _anusvara_key(rec)
        if sk in seen or ak in seen:
            continue
        if validate_record_invariants(rec, valid_ambs):
            continue
        seen.add(sk); seen.add(ak)
        out.append(rec)
    return out


def main():
    t0 = time.time()
    print("=== APPENDING DELTA-2 OPEN-VOCAB SCRAMBLED FAMILIES TO train.jsonl ===", flush=True)
    amb_reg = json.loads((SPEC_ROOT / "schemas/ambiguity_registry.json").read_text(encoding="utf-8"))
    valid_ambs = {a["id"] for a in amb_reg["ambiguities"]}

    seen: Set[str] = set()
    for sp in list(LOCKED_EVAL_SPLITS) + ["disjoint_vocab_eval", "disjoint_vocab_eval_scrambled", "train"]:
        p = SPLITS_DIR / f"{sp}.jsonl"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                seen.add(_surf_key(r))
                seen.add(_anusvara_key(r))
    print(f"Loaded {len(seen):,} existing surface/anusvara keys across all splits.", flush=True)

    engine = PaniniEngine(load_kosha=True)
    bank = OpenVocabVidyutBank(engine)
    rng = random.Random(20261229)

    r_pass = gen_pass_v3_karta_karana(bank, rng, seen, valid_ambs, 2000)
    print(f"  +P4-PASSV3G   (Passive V3 KARTA vs KARANA + V7, 78% scrambled): {len(r_pass):,}", flush=True)
    r_sati = gen_sati_plus_v3_hetu(bank, rng, seen, valid_ambs, 2000)
    print(f"  +P4-SATIHETUG (Split Sati-Saptami + V3 HETU, 80% scrambled):    {len(r_sati):,}", flush=True)
    r_mk3 = gen_multikriya_3verb_scrambled(bank, rng, seen, valid_ambs, 3000)
    print(f"  +P4-MK3G      (3-Kriya Ktva+Tumun+Tinanta, 85% scrambled):      {len(r_mk3):,}", flush=True)

    # Also stream remaining unused non-OOD Shastra/Upanishad/Brahmana/Sutra .conllu_parsed trees (+up to 35,000!)
    from stage2_ingest_p1 import conllu_sent_to_record, parse_conllu_sentences
    from stage5_build_v5_open_vocab import OOD_WORK_STEMS_NORM, _strip_diacritics_lower
    from stage5_build_v5_1_dataset import build_clean_ont_lookup, reground_record_ontologies
    from panini_engine import clean_slp1, iast_to_slp1
    import re
    clean_ont = build_clean_ont_lookup(engine)
    eval_groups = set()
    for sp in list(LOCKED_EVAL_SPLITS) + ["disjoint_vocab_eval", "disjoint_vocab_eval_scrambled"]:
        p = SPLITS_DIR / f"{sp}.jsonl"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        eval_groups.add(json.loads(line)["meta"]["source_group_id"])
    dcs_root = ROOT / "reference_data/corpora/dcs/dcs/data/conllu/files"
    vedic_hints = ("rgveda", "atharvaveda", "maitrayani", "taittiriyasamhita", "kathakasamhita", "vajasaneyisamhita")
    shas_extra: List[dict] = []
    shas_files = []
    for w_dir in sorted(dcs_root.iterdir()):
        if not w_dir.is_dir():
            continue
        wn = _strip_diacritics_lower(w_dir.name)
        if any(ow in wn or wn in ow for ow in OOD_WORK_STEMS_NORM):
            continue
        if "mahabharata" in wn or any(h in wn for h in vedic_hints):
            continue
        shas_files.extend(sorted(w_dir.glob("*.conllu_parsed")))
    rng.shuffle(shas_files)
    for fi, cf in enumerate(shas_files):
        if len(shas_extra) >= 35000:
            break
        wn = _strip_diacritics_lower(cf.parent.name)
        w_slug = re.sub(r"[^a-zA-Z0-9]+", "_", wn).strip("_")[:32] or "dcs"
        gid = f"DCSP6X_{w_slug}_{cf.stem[:36]}"
        if gid in eval_groups:
            continue
        for si, (meta, rows) in enumerate(parse_conllu_sentences(cf, max_sents=800)):
            if len(shas_extra) >= 35000:
                break
            if not (4 <= len(rows) <= 50):
                continue
            n_deps = sum(1 for row in rows if len(row) >= 8 and row[0].isdigit() and row[6] not in ("_", "", "0") and row[7] not in ("_", "", "root", "punct"))
            if n_deps < 3:
                continue
            ff = [clean_slp1(iast_to_slp1(row[1])) for row in rows if len(row) >= 8 and row[0].isdigit() and row[3] != "PUNCT"]
            if len(ff) < 4:
                continue
            fsk = " ".join(ff)
            fak = fsk.replace("M", "m")
            if fsk in seen or fak in seen:
                continue
            reg = "SHASTRA_BHASHYA" if (si % 3 != 0) else "ARSHA_EPIC"
            rec = conllu_sent_to_record(engine, rows, f"P3-DCSP6-X-{fi:05d}-{si:04d}", gid, reg, "FREE_PROSE", is_vedic=False)
            if not rec or len(rec["gold_graph"].get("edges") or []) < 3:
                continue
            rec["gold_graph"]["samasa_trees"] = []
            rec["meta"]["provenance_pillar"] = "P3_SILVER"
            rec["meta"]["teacher_agreement"] = 0.90
            reground_record_ontologies(rec, clean_ont, engine)
            _clip_gt2(rec)
            sk, ak = _surf_key(rec), _anusvara_key(rec)
            if sk in seen or ak in seen:
                continue
            if validate_record_invariants(rec, valid_ambs):
                continue
            seen.add(sk); seen.add(ak)
            shas_extra.append(rec)
    print(f"  +P3-DCSP6-X   (Extra unused non-OOD Shastra/Sutra/Brahmana):    {len(shas_extra):,}", flush=True)

    all_new = r_pass + r_sati + r_mk3 + shas_extra
    # Append cleanly to splits/train.jsonl (filter out any prior P4-PASSV3G/SATIHETUG/MK3G/DCSP6-X if re-run)
    tr_p = SPLITS_DIR / "train.jsonl"
    tmp_p = SPLITS_DIR / "train.jsonl.d2tmp"
    n_kept = 0
    with open(tmp_p, "w", encoding="utf-8") as out_f:
        with open(tr_p, "r", encoding="utf-8") as in_f:
            for line in in_f:
                if not line.strip():
                    continue
                if '"P4-PASSV3G-' in line or '"P4-SATIHETUG-' in line or '"P4-MK3G-' in line or '"P3-DCSP6-X-' in line:
                    continue
                out_f.write(line)
                n_kept += 1
        for r in all_new:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_p, tr_p)
    print(f"Updated train.jsonl: {n_kept:,} base + {len(all_new):,} Delta-2 = {n_kept + len(all_new):,} total in {time.time()-t0:.1f}s!", flush=True)

    disjoint_6 = [SPLITS_DIR / f"{k}.jsonl" for k in ("train", "val", "test", "ood_shloka", "ood_shastra", "disjoint_vocab_eval")]
    leak = check_split_leakage(disjoint_6)
    leak_s = check_split_leakage([SPLITS_DIR / "train.jsonl", SPLITS_DIR / "scrambled_multikriya_stress.jsonl"])
    leak_d = check_split_leakage([SPLITS_DIR / "train.jsonl", SPLITS_DIR / "disjoint_vocab_eval_scrambled.jsonl"])
    assert not leak and not leak_s and not leak_d, f"LEAKAGE: {leak} {leak_s} {leak_d}"
    print("[PASS] Delta-2 appended & Gate G12 zero-leakage verified!", flush=True)


if __name__ == "__main__":
    main()
