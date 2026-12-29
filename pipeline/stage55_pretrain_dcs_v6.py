#!/usr/bin/env python3
"""
stage55_pretrain_dcs_v6.py — Self-Supervised Sanskrit Pretraining of PaniniGraph-70M v6.0
over ~600,000+ Real Classical Sanskrit Sentences from non-OOD DCS (~6M tokens; 0/27 OOD works, 0% eval leakage!).

Key v6.0 Upgrades over legacy v3 pretraining:
  1. Uses NEW frequency-ranked 32,000-stem prat_vocab.json (fixing the v1..v5 i..z alphabetical truncation bug!).
  2. Uses NEW Primary-Sense amarakosha_ontology.json + prat_meta.json (100% Gate G2 purity!).
  3. Uses NFKD stem-normalized 27-work OOD exclusion (0/27 OOD works, 0 exact & M<->m eval overlap!).
  4. Longer context (MAX_PT_LEN=48, max_rel_pos=32) + 35% random word-order shuffling during pretraining
     so the 12-layer Candidate Backbone + 3-layer Token-Graph Layers are natively order-invariant!
  5. 5 MLM objectives: Weight-tied Pratipadika (32k, factored 192-d), Weight-tied Dhatu (2.5k),
     Vibhakti (10-way), Linga+Vacana (5-way), and Primary-Sense Ontology (14-dim BCE).
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
CORP_DIR = ROOT / "reference_data/corpora"
SPLITS_V5_DIR = ROOT / "artifacts/datasets/splits_v5"
CACHE_DIR = ROOT / "artifacts/datasets/tensor_cache"
PRETRAIN_DIR = ROOT / "artifacts/runs/paninigraph_70m_v6_dcs_pretrain"
BACKUP_DIR = ROOT / "backups"
PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

from panini_engine import PaniniEngine, clean_slp1, iast_to_slp1
from paninigraph_model import (
    ABHIHITA_TO_ID,
    KARMAKATVA_TO_ID,
    KRT_CLASS_TO_ID,
    LAKARA_TO_ID,
    LINGA_BASE_TO_ID,
    LINGA_USED_TO_ID,
    ONTOLOGY_LIST,
    ONTOLOGY_TO_ID,
    PaniniGraph70M,
)
from stage2_ingest_p1 import CASE_UD_TO_INT, GEN_UD_TO_CANON, NUM_UD_TO_INT, TENSE_MOOD_TO_LAKARA
from stage5_build_v5_open_vocab import OOD_WORK_STEMS_NORM, _strip_diacritics_lower
from stage6_train_paninigraph import MAX_CHARS, atomic_torch_save, build_or_load_vocabs, encode_chars

MAX_PT_LEN = 48


def _norm_m(s: str) -> str:
    return " ".join(w[:-1] + "m" if w.endswith("M") else w for w in s.split())


def build_or_load_dcs_pretrain_cache_v6(max_sents: int = 600000):
    cache_p = CACHE_DIR / f"dcs_pretrain_v6_{max_sents // 1000}k.pt"
    if cache_p.exists():
        data = torch.load(cache_p, weights_only=False)
        print(f"Loaded cached v6 DCS pretrain corpus: {len(data):,} sentences from {cache_p.name}", flush=True)
        return data

    t0 = time.time()
    d_vocab, p_vocab = build_or_load_vocabs()
    assert len(p_vocab) == 32000, f"Expected 32,000-entry v6 prat_vocab, got {len(p_vocab)}! Run build_v6_vocab.py first."
    engine = PaniniEngine(load_kosha=False)

    # Strict anti-leakage barrier against ALL locked eval splits (exact + M<->m!)
    eval_surfaces: Set[str] = set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress", "disjoint_vocab_eval"):
        p = SPLITS_V5_DIR / f"{sp}.jsonl"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        s = " ".join(t["surface_slp1"] for t in r["tokens"])
                        eval_surfaces.add(s)
                        eval_surfaces.add(_norm_m(s))
    print(f"DCS v6 Pretrain anti-leakage barrier: {len(eval_surfaces):,} eval surface keys + 27 NFKD-normalized OOD works excluded", flush=True)

    dcs_root = CORP_DIR / "dcs/dcs/data/conllu/files"
    works = []
    skipped_ood = 0
    for w in sorted(os.listdir(dcs_root)):
        if not (dcs_root / w).is_dir():
            continue
        wn = _strip_diacritics_lower(w)
        if any(ow in wn or wn in ow for ow in OOD_WORK_STEMS_NORM):
            skipped_ood += 1
            continue
        works.append(w)
    print(f"  Non-OOD DCS works: {len(works)} (strictly skipped {skipped_ood} OOD works)", flush=True)

    sentences = []
    iast_cache: Dict[str, str] = {}

    def fast_slp(s: str) -> str:
        v = iast_cache.get(s)
        if v is not None:
            return v
        v = clean_slp1(iast_to_slp1(s))
        if len(iast_cache) < 500000:
            iast_cache[s] = v
        return v

    for wi, w in enumerate(works):
        if len(sentences) >= max_sents:
            break
        wd = dcs_root / w
        for cf in sorted(wd.glob("*.conllu")):
            if len(sentences) >= max_sents:
                break
            cur_rows = []
            try:
                lines = cf.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:
                continue
            for line in lines:
                line = line.strip()
                if not line:
                    if 3 <= len(cur_rows) <= MAX_PT_LEN:
                        T = len(cur_rows)
                        surfs = []
                        dhatus = np.zeros(T, dtype=np.uint16)
                        prats = np.zeros(T, dtype=np.uint16)
                        onts = np.zeros((T, len(ONTOLOGY_LIST)), dtype=np.uint8)
                        chars = np.zeros((T, MAX_CHARS), dtype=np.uint8)
                        gram = np.zeros((T, 14), dtype=np.uint8)
                        ok_sent = True
                        for ti, parts in enumerate(cur_rows):
                            misc = parts[9]
                            uns = parts[1]
                            if "Unsandhied=" in misc:
                                for kv in misc.split("|"):
                                    if kv.startswith("Unsandhied="):
                                        uns = kv[11:]
                                        break
                            surf = fast_slp(uns) or fast_slp(parts[1])
                            if not surf:
                                ok_sent = False
                                break
                            surfs.append(surf)
                            lem = fast_slp(parts[2]) or surf
                            upos = parts[3]
                            f_str = parts[5]
                            feats = dict(kv.split("=", 1) for kv in f_str.split("|") if "=" in kv) if f_str != "_" else {}
                            is_cpd = 1 if feats.get("Case") == "Cpd" else 0
                            is_part = feats.get("VerbForm") in ("Part", "Conv", "Inf", "Gdv")
                            is_verb = (upos in ("VERB", "AUX") and not is_part)
                            is_avy = 1 if (upos in ("ADV", "PART", "CCONJ", "SCONJ", "ADP", "INTJ") or feats.get("VerbForm") in ("Conv", "Inf")) else 0

                            chars[ti] = encode_chars(surf, MAX_CHARS)
                            if is_verb:
                                did_str = engine.resolve_dhatu_id(lem, None, lem)
                                dhatus[ti] = d_vocab.get(did_str, 1)
                                dmeta = engine.dhatu_meta.get(did_str, {})
                                voice = "KARMA" if feats.get("Voice") == "Pass" else "KARTA"
                                lak = TENSE_MOOD_TO_LAKARA.get((feats.get("Tense", "Pres"), feats.get("Mood", "Ind")), "LAT")
                                p_ud = feats.get("Person", "3")
                                pur = 3 if p_ud == "1" else (2 if p_ud == "2" else 1)
                                vac = NUM_UD_TO_INT.get(feats.get("Number", ""), 1)
                                gram[ti] = [
                                    1, 0, 0, 0, vac,
                                    LAKARA_TO_ID.get(lak, 1),
                                    2 if voice == "KARMA" or dmeta.get("padi") == "A" else 1,
                                    pur,
                                    KARMAKATVA_TO_ID.get(dmeta.get("base_karmakatva", "SAKARMAKA"), 2),
                                    ABHIHITA_TO_ID.get(voice, 1),
                                    1, 0, 0, is_cpd,
                                ]
                            else:
                                pid_str, pm = engine.resolve_pratipadika(lem)
                                pid_id = p_vocab.get(pid_str)
                                if pid_id is None:
                                    pid_id = p_vocab.get(f"PRAT:{lem}:1", 1)
                                prats[ti] = pid_id
                                for o in pm["ontology_classes"]:
                                    if o in ONTOLOGY_TO_ID:
                                        onts[ti, ONTOLOGY_TO_ID[o]] = 1
                                vib = 0 if is_avy else (0 if is_cpd else CASE_UD_TO_INT.get(feats.get("Case", ""), 1))
                                vac = 0 if (is_avy or is_cpd) else NUM_UD_TO_INT.get(feats.get("Number", ""), 1)
                                lg = "AVY" if is_avy else GEN_UD_TO_CANON.get(feats.get("Gender", ""), "M")
                                gram[ti] = [
                                    2,
                                    LINGA_BASE_TO_ID.get("AVY" if is_avy else pm["base_linga"], 1),
                                    LINGA_USED_TO_ID.get(lg, 1),
                                    vib, vac, 0, 0, 0, 0, 0,
                                    KRT_CLASS_TO_ID.get("KTA", 2) if is_part else 0,
                                    is_avy, 1 if is_part else 0, is_cpd,
                                ]
                        if ok_sent:
                            s_join = " ".join(surfs)
                            if s_join not in eval_surfaces and _norm_m(s_join) not in eval_surfaces:
                                sentences.append((dhatus, prats, onts, chars, gram))
                    cur_rows = []
                    continue
                if line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 10 and parts[0].isdigit():
                    cur_rows.append(parts)
        if (wi + 1) % 40 == 0:
            print(f"  Scanned {wi+1}/{len(works)} DCS works -> {len(sentences):,} sentences ({time.time()-t0:.1f}s)", flush=True)

    print(f"Built v6 DCS pretrain corpus: {len(sentences):,} sentences in {time.time()-t0:.1f}s. Saving cache...", flush=True)
    atomic_torch_save(sentences, cache_p)
    return sentences


class DCSPretrainDatasetV6(Dataset):
    def __init__(self, sents, p_shuffle: float = 0.45):
        self.sents = sents
        self.p_shuffle = p_shuffle

    def __len__(self):
        return len(self.sents)

    def __getitem__(self, idx):
        dh, pr, ont, ch, gr = self.sents[idx]
        T = dh.shape[0]
        # Extract real Case=Cpd compound spans BEFORE any permutation so component order stays intact!
        compounds = []
        i = 0
        while i < T:
            if gr[i, 13] == 1:
                j = i
                while j < T and gr[j, 13] == 1:
                    j += 1
                end = j if j < T else (j - 1)
                span_len = end - i + 1
                if 2 <= span_len <= 8:
                    compounds.append((end, list(range(i, end + 1)), pr[i:end + 1].copy(), ont[i:end + 1].copy(), ch[i:end + 1].copy(), gr[i:end + 1].copy()))
                i = end + 1
            else:
                i += 1

        is_shuf = False
        if self.p_shuffle > 0.0 and T >= 4 and random.random() < self.p_shuffle:
            perm = np.random.permutation(T)
            inv_perm = np.empty(T, dtype=np.int64)
            inv_perm[perm] = np.arange(T)
            dh, pr, ont, ch, gr = dh[perm], pr[perm], ont[perm], ch[perm], gr[perm]
            compounds = [
                (int(inv_perm[t_idx]), [int(inv_perm[p]) for p in pos_list], cp, co, cc, cg)
                for (t_idx, pos_list, cp, co, cc, cg) in compounds
            ]
            is_shuf = True
        return dh, pr, ont, ch, gr, is_shuf, compounds


def collate_pretrain(batch_items):
    B = len(batch_items)
    T = max(x[0].shape[0] for x in batch_items)
    K = 1

    dhatu_id = torch.zeros((B, T, K), dtype=torch.long)
    prat_id = torch.zeros((B, T, K), dtype=torch.long)
    ontology_mh = torch.zeros((B, T, K, len(ONTOLOGY_LIST)), dtype=torch.float32)
    upasarga_ids = torch.zeros((B, T, K, 3), dtype=torch.long)
    tok_chars = torch.zeros((B, T, MAX_CHARS), dtype=torch.long)
    pada_kind = torch.zeros((B, T, K), dtype=torch.long)
    vritti_flags = torch.zeros((B, T, K, 4), dtype=torch.float32)
    linga_base = torch.zeros((B, T, K), dtype=torch.long)
    linga_used = torch.zeros((B, T, K), dtype=torch.long)
    vibhakti = torch.zeros((B, T, K), dtype=torch.long)
    vacana = torch.zeros((B, T, K), dtype=torch.long)
    lakara = torch.zeros((B, T, K), dtype=torch.long)
    padi = torch.zeros((B, T, K), dtype=torch.long)
    purusha = torch.zeros((B, T, K), dtype=torch.long)
    karmakatva = torch.zeros((B, T, K), dtype=torch.long)
    abhihita = torch.zeros((B, T, K), dtype=torch.long)
    sanadi = torch.zeros((B, T, K), dtype=torch.long)
    krt_class = torch.zeros((B, T, K), dtype=torch.long)
    cand_mask = torch.zeros((B, T, K), dtype=torch.bool)
    tok_mask = torch.zeros((B, T), dtype=torch.bool)
    is_scrambled = torch.zeros((B,), dtype=torch.bool)

    sam_b, sam_t, sam_pos, sam_prats, sam_onts, sam_chars, sam_flags = [], [], [], [], [], [], []

    for bi, (dh, pr, ont, ch, gr, is_shuf, compounds) in enumerate(batch_items):
        Ti = dh.shape[0]
        tok_mask[bi, :Ti] = True
        cand_mask[bi, :Ti, 0] = True
        is_scrambled[bi] = bool(is_shuf)
        dhatu_id[bi, :Ti, 0] = torch.from_numpy(dh.astype(np.int64))
        prat_id[bi, :Ti, 0] = torch.from_numpy(pr.astype(np.int64))
        ontology_mh[bi, :Ti, 0] = torch.from_numpy(ont.astype(np.float32))
        tok_chars[bi, :Ti] = torch.from_numpy(ch.astype(np.int64))
        g = torch.from_numpy(gr.astype(np.int64))
        pada_kind[bi, :Ti, 0] = g[:, 0]
        linga_base[bi, :Ti, 0] = g[:, 1]
        linga_used[bi, :Ti, 0] = g[:, 2]
        vibhakti[bi, :Ti, 0] = g[:, 3]
        vacana[bi, :Ti, 0] = g[:, 4]
        lakara[bi, :Ti, 0] = g[:, 5]
        padi[bi, :Ti, 0] = g[:, 6]
        purusha[bi, :Ti, 0] = g[:, 7]
        karmakatva[bi, :Ti, 0] = g[:, 8]
        abhihita[bi, :Ti, 0] = g[:, 9]
        krt_class[bi, :Ti, 0] = g[:, 10]
        vritti_flags[bi, :Ti, 0, 0] = g[:, 11].float()
        vritti_flags[bi, :Ti, 0, 1] = g[:, 12].float()
        vritti_flags[bi, :Ti, 0, 3] = g[:, 13].float()

        for (t_idx, pos_list, cp, co, cc, cg) in compounds:
            M = cp.shape[0]
            fl = np.zeros((M, 6), dtype=np.float32)
            fl[:, 0] = cg[:, 11].astype(np.float32)  # is_avy
            fl[:, 2] = (co[:, 13] > 0).astype(np.float32)  # is_num
            fl[:, 3] = (co[:, 9] > 0).astype(np.float32)   # is_guna
            fl[:, 5] = (cg[:, 12] > 0).astype(np.float32)  # is_krd
            sam_b.append(bi)
            sam_t.append(min(t_idx, Ti - 1))
            sam_pos.append(np.array([min(p, Ti - 1) for p in pos_list], dtype=np.int64))
            sam_prats.append(cp.astype(np.int64))
            sam_onts.append(co.astype(np.float32))
            sam_chars.append(cc.astype(np.int64))
            sam_flags.append(fl)

    out = {
        "dhatu_id": dhatu_id, "prat_id": prat_id, "ontology_mh": ontology_mh,
        "upasarga_ids": upasarga_ids, "tok_chars": tok_chars,
        "pada_kind": pada_kind, "vritti_flags": vritti_flags,
        "linga_base": linga_base, "linga_used": linga_used,
        "vibhakti": vibhakti, "vacana": vacana, "lakara": lakara,
        "padi": padi, "purusha": purusha, "karmakatva": karmakatva,
        "abhihita": abhihita, "sanadi": sanadi, "krt_class": krt_class,
        "cand_mask": cand_mask, "tok_mask": tok_mask,
        "is_scrambled": is_scrambled,
    }
    if sam_b:
        S = len(sam_b)
        M_max = max(len(x) for x in sam_prats)
        cp_t = torch.zeros((S, M_max), dtype=torch.long)
        cpos_t = torch.zeros((S, M_max), dtype=torch.long)
        co_t = torch.zeros((S, M_max, len(ONTOLOGY_LIST)), dtype=torch.float32)
        cf_t = torch.zeros((S, M_max, 6), dtype=torch.float32)
        cc_t = torch.zeros((S, M_max, MAX_CHARS), dtype=torch.long)
        cm_t = torch.zeros((S, M_max), dtype=torch.bool)
        for si in range(S):
            m = len(sam_prats[si])
            cp_t[si, :m] = torch.from_numpy(sam_prats[si])
            cpos_t[si, :m] = torch.from_numpy(sam_pos[si])
            co_t[si, :m] = torch.from_numpy(sam_onts[si])
            cf_t[si, :m] = torch.from_numpy(sam_flags[si])
            cc_t[si, :m] = torch.from_numpy(sam_chars[si])
            cm_t[si, :m] = True
        out["samasa_batch_idx"] = torch.tensor(sam_b, dtype=torch.long)
        out["samasa_tok_idx"] = torch.tensor(sam_t, dtype=torch.long)
        out["samasa_comp_sent_pos"] = cpos_t
        out["samasa_comp_prat"] = cp_t
        out["samasa_comp_ont"] = co_t
        out["samasa_comp_flags"] = cf_t
        out["samasa_comp_chars"] = cc_t
        out["samasa_comp_mask"] = cm_t
    else:
        out["samasa_comp_prat"] = torch.zeros((0, 2), dtype=torch.long)
    return out


class PretrainLengthSampler:
    def __init__(self, sents, batch_size: int = 256, seed: int = 42):
        self.lengths = np.array([x[0].shape[0] for x in sents], dtype=np.int32)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        n = len(self.lengths)
        order = np.argsort(self.lengths + rng.uniform(0, 3.0, size=n))
        batches = []
        i = 0
        while i < n:
            max_l = int(self.lengths[order[min(n - 1, i + self.batch_size - 1)]])
            bs = self.batch_size if max_l <= 24 else max(64, self.batch_size // 2)
            batches.append(order[i:i + bs].tolist())
            i += bs
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class MLMPretrainHeadsV6(nn.Module):
    def __init__(self, d_model: int = 512, prat_emb_dim: int = 192):
        super().__init__()
        self.stem_proj = nn.Sequential(nn.Linear(d_model, prat_emb_dim), nn.SiLU(), nn.LayerNorm(prat_emb_dim))
        self.dhatu_proj = nn.Sequential(nn.Linear(d_model, 512), nn.SiLU(), nn.LayerNorm(512))
        self.vib_head = nn.Linear(d_model, 10)
        self.lin_head = nn.Linear(d_model, 5)
        self.ont_head = nn.Linear(d_model, len(ONTOLOGY_LIST))
        self.sam_stem_proj = nn.Sequential(nn.Linear(d_model, prat_emb_dim), nn.SiLU(), nn.LayerNorm(prat_emb_dim))
        self.sam_ont_head = nn.Linear(d_model, len(ONTOLOGY_LIST))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sents", type=int, default=600000)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--mask-prob", type=float, default=0.22)
    ap.add_argument("--p-shuffle", type=float, default=0.45)
    ap.add_argument("--init-from", type=str, default="")
    ap.add_argument("--out-name", type=str, default="dcs_pretrained_paninigraph_70m_v6_2.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    sents = build_or_load_dcs_pretrain_cache_v6(max_sents=args.max_sents)
    sampler = PretrainLengthSampler(sents, batch_size=args.batch_size, seed=42)
    loader = DataLoader(
        DCSPretrainDatasetV6(sents, p_shuffle=args.p_shuffle),
        batch_sampler=sampler, collate_fn=collate_pretrain, num_workers=4, pin_memory=True,
    )

    model = PaniniGraph70M(
        num_dhatus=2500, num_prats=32000, dropout=0.10, p_drop_pos=0.15, arch_version="v6", max_rel_pos=32,
    ).to(device)
    mlm_heads = MLMPretrainHeadsV6(d_model=512, prat_emb_dim=192).to(device)
    print(f"DCS v6.2 Deep Multi-Task + Compound + Order-Gate Pretraining ({model.count_parameters():,} params) on {len(sents):,} real Sanskrit sentences x {args.epochs} epochs (p_shuffle={args.p_shuffle})", flush=True)

    ckpt_p = PRETRAIN_DIR / f"{Path(args.out_name).stem}_latest.pt"
    out_p = PRETRAIN_DIR / args.out_name
    start_ep = 0

    if not ckpt_p.exists() and args.init_from and Path(args.init_from).exists():
        ck_init = torch.load(args.init_from, map_location=device, weights_only=False)
        src_sd = ck_init.get("model", ck_init)
        cur_sd = model.state_dict()
        compat = {k: v for k, v in src_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, _ = model.load_state_dict(compat, strict=False)
        print(f"[WARM-START PRETRAIN] Loaded {len(compat)}/{len(cur_sd)} tensors from {args.init_from} (newly init={len(missing)})", flush=True)

    all_params = list(model.parameters()) + list(mlm_heads.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    est_steps = sum(1 for _ in sampler)
    total_steps = est_steps * args.epochs
    warmup = max(1, int(total_steps * 0.04))

    def lr_fn(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        mlm_heads.load_state_dict(ck["mlm_heads"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_ep = ck["epoch"] + 1
        print(f"[RESUME] DCS v6.2 pretraining from epoch {start_ep}", flush=True)

    t_start = time.time()
    for ep in range(start_ep, args.epochs):
        sampler.set_epoch(ep)
        model.train()
        mlm_heads.train()
        ep_t0 = time.time()
        tot_l, p_l, d_l, v_l, o_l, ord_l, sam_l = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_b = 0

        for step_i, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            tok_mask = batch["tok_mask"]
            B, T = tok_mask.shape

            gold_prat = batch["prat_id"].squeeze(-1).clone()
            gold_dhatu = batch["dhatu_id"].squeeze(-1).clone()
            gold_vib = batch["vibhakti"].squeeze(-1).clone()
            gold_lin = batch["linga_used"].squeeze(-1).clone()
            gold_ont = batch["ontology_mh"].squeeze(2).clone()

            m_pos = (torch.rand((B, T), device=device) < args.mask_prob) & tok_mask
            # Prepare Compound-Component MLM targets AND mask the corresponding sentence token too (prevents copy-cheating!)
            has_sam = batch["samasa_comp_prat"].size(0) > 0
            if has_sam:
                S_c, M_c = batch["samasa_comp_prat"].shape
                c_lens = batch["samasa_comp_mask"].long().sum(dim=-1).clamp(min=2)
                c_idx = (torch.rand((S_c,), device=device) * c_lens.float()).long().clamp(max=M_c - 1)
                ar_s = torch.arange(S_c, device=device)
                gold_c_prat = batch["samasa_comp_prat"][ar_s, c_idx].clone()
                gold_c_ont = batch["samasa_comp_ont"][ar_s, c_idx].clone()
                c_sent_b = batch["samasa_batch_idx"]
                c_sent_t = batch["samasa_comp_sent_pos"][ar_s, c_idx].clamp(max=T - 1)
                m_pos[c_sent_b, c_sent_t] = True
                batch["samasa_comp_prat"][ar_s, c_idx] = 0
                batch["samasa_comp_chars"][ar_s, c_idx] = 0
                batch["samasa_comp_ont"][ar_s, c_idx] = 0.0

            if not m_pos.any():
                continue

            m_full = m_pos & (torch.rand((B, T), device=device) < 0.80)
            batch["prat_id"] = batch["prat_id"].masked_fill(m_pos.unsqueeze(-1), 0)
            batch["dhatu_id"] = batch["dhatu_id"].masked_fill(m_pos.unsqueeze(-1), 0)
            batch["tok_chars"] = batch["tok_chars"].masked_fill(m_pos.unsqueeze(-1), 0)
            batch["ontology_mh"] = batch["ontology_mh"].masked_fill(m_pos.unsqueeze(-1).unsqueeze(-1), 0.0)
            batch["vibhakti"] = batch["vibhakti"].masked_fill(m_full.unsqueeze(-1), 0)
            batch["linga_base"] = batch["linga_base"].masked_fill(m_full.unsqueeze(-1), 0)
            batch["linga_used"] = batch["linga_used"].masked_fill(m_full.unsqueeze(-1), 0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Forward through exact 12-layer backbone (with Layer-3 order_gate!) + Token-Graph Layers + Samasa Enc!
                z_in, drop_s, u_log = model.forward_backbone(batch)
                out_h = model.forward_heads(z_in, drop_s, u_log, batch)
                z = out_h["token_states"]  # (B, T, D)

                # 1. Cosine-scaled Weight-tied Masked Pratipadika Loss (all 32,000 stems!)
                wp = F.normalize(model.e_prat.weight, dim=-1)
                pmask = m_pos & (gold_prat > 1)
                if pmask.any():
                    hp = F.normalize(mlm_heads.stem_proj(z[pmask]), dim=-1)
                    p_logits = 16.0 * F.linear(hp, wp)
                    loss_p = F.cross_entropy(p_logits, gold_prat[pmask])
                else:
                    loss_p = z.sum() * 0.0

                # 2. Cosine-scaled Weight-tied Masked Dhatu Loss (all 2,500 Dhatus!)
                dmask = m_pos & (gold_dhatu > 1)
                if dmask.any():
                    hd = F.normalize(mlm_heads.dhatu_proj(z[dmask]), dim=-1)
                    wd = F.normalize(model.e_dhatu.weight, dim=-1)
                    d_logits = 14.0 * F.linear(hd, wd)
                    loss_d = F.cross_entropy(d_logits, gold_dhatu[dmask])
                else:
                    loss_d = z.sum() * 0.0

                # 3. Masked Vibhakti + Linga Loss (case government & gender agreement!)
                vmask = m_full & (gold_vib > 0)
                if vmask.any():
                    loss_v = F.cross_entropy(mlm_heads.vib_head(z[vmask]), gold_vib[vmask]) + 0.3 * F.cross_entropy(mlm_heads.lin_head(z[vmask]), gold_lin[vmask])
                else:
                    loss_v = z.sum() * 0.0

                # 4. Masked Primary-Sense Ontology Loss (Yogyata O1..O14!)
                omask = m_pos & (gold_ont.sum(dim=-1) > 0)
                if omask.any():
                    loss_o = F.binary_cross_entropy_with_logits(mlm_heads.ont_head(z[omask]), gold_ont[omask])
                else:
                    loss_o = z.sum() * 0.0

                # 5. Mid-Backbone Word-Order Linearity Gate Pretraining (0.0 on shuffled, 1.0 on canonical!)
                if "order_logit" in out_h:
                    ord_t = (~batch["is_scrambled"]).float()
                    loss_ord = F.binary_cross_entropy_with_logits(out_h["order_logit"].float(), ord_t)
                else:
                    loss_ord = z.sum() * 0.0

                # 6. Self-Supervised Compound-Component MLM (pretrains samasa_enc + samasa_sent_q/kv/out on 250k+ real DCS compounds!)
                if has_sam and "samasa_comp_states" in out_h:
                    ch_m = out_h["samasa_comp_states"][ar_s, c_idx]  # (S_c, D)
                    cm_valid = gold_c_prat > 1
                    loss_sam = z.sum() * 0.0
                    if cm_valid.any():
                        hs = F.normalize(mlm_heads.sam_stem_proj(ch_m[cm_valid]), dim=-1)
                        loss_sam = loss_sam + F.cross_entropy(16.0 * F.linear(hs, wp), gold_c_prat[cm_valid])
                    co_valid = gold_c_ont.sum(dim=-1) > 0
                    if co_valid.any():
                        loss_sam = loss_sam + 0.8 * F.binary_cross_entropy_with_logits(mlm_heads.sam_ont_head(ch_m[co_valid]), gold_c_ont[co_valid])
                else:
                    loss_sam = z.sum() * 0.0

                loss = 1.0 * loss_p + 1.0 * loss_d + 0.65 * loss_v + 0.85 * loss_o + 0.35 * loss_ord + 0.55 * loss_sam

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()
            scheduler.step()

            tot_l += float(loss.item()); p_l += float(loss_p.item()); d_l += float(loss_d.item())
            v_l += float(loss_v.item()); o_l += float(loss_o.item()); ord_l += float(loss_ord.item()); sam_l += float(loss_sam.item())
            n_b += 1

            if (step_i + 1) % 600 == 0 or (step_i + 1) == est_steps:
                print(
                    f"  [Pretrain-v6.2 Ep {ep+1:02d}/{args.epochs} | Step {step_i+1}/{est_steps}] "
                    f"loss={tot_l/n_b:.3f} (prat={p_l/n_b:.3f} dhatu={d_l/n_b:.3f} vib={v_l/n_b:.3f} ont={o_l/n_b:.3f} ord={ord_l/n_b:.3f} sam={sam_l/n_b:.3f}) "
                    f"lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-ep_t0:.0f}s)",
                    flush=True,
                )

        if (ep + 1) % 3 == 0 or (ep + 1) == args.epochs:
            atomic_torch_save({
                "epoch": ep, "arch_version": "v6", "num_prats": 32000,
                "model": model.state_dict(), "mlm_heads": mlm_heads.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            }, ckpt_p)
            atomic_torch_save({
                "model": model.state_dict(), "arch_version": "v6", "num_prats": 32000,
                "epoch": ep + 1, "sents": len(sents),
            }, out_p)

    shutil.copy2(out_p, BACKUP_DIR / args.out_name)
    print(f"[PASS] DCS v6.2 DEEP MULTI-TASK + COMPOUND PRETRAINING COMPLETE in {(time.time()-t_start)/60.0:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
