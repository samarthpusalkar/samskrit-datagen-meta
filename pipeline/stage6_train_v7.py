#!/usr/bin/env python3
"""
stage6_train_v7.py — Multi-Task Joint Trainer for PaniniGraph v7 (RTX 5080 BF16).

Trains E_lex + Head 1 (yogyata_kriya_arg) + Head 2 (samarthya_mod_pair) +
Head 3 (subclause_reranker) jointly with:
  - SVD warm-start from 600k-DCS pretrained v6 lexical embeddings (e_prat, e_dhatu)
  - BF16 mixed precision + AdamW + cosine schedule with warmup + grad clipping
  - Exponential Moving Average (EMA) weights for smooth calibration & OOD generalization
  - Power-cut safe atomic checkpointing every epoch (+ automatic backup snapshot)
  - Post-training temperature calibration on locked val split
"""
import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from paninigraph_v7_model import MOD_REL_LABELS, PaniniGraphV7, count_parameters

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
V7_DATA_DIR = ROOT / "artifacts/datasets/v7_tuples"
RUNS_DIR = ROOT / "artifacts/runs"
BACKUP_DIR = ROOT / "backups"
V6_DCS_CKPT = ROOT / "artifacts/runs/paninigraph_70m_v6_dcs_pretrain/checkpoint_best.pt"


def atomic_torch_save(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def apply_unk_word_dropout(
    il: torch.Tensor,
    fv: torch.Tensor,
    p_simple: float = 0.22,
    p_comp_stem: float = 0.35,
    p_comp_both: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    v7.5 WS-2A Stochastic <UNK> Word-Dropout on SUBANTA nominals (node_pada_kind == 2):
      - Simple nominals (is_sam == 0, prat_id > 1): drop prat_id -> 1 (<UNK>) with prob p_simple (0.22).
      - Compounds (is_sam == 1, prat_id > 1):
          - with prob p_comp_both (0.10): drop BOTH prat_id -> 1 AND compound_tail_id -> 1 (pure CharCNN + morph/ont).
          - with prob p_comp_stem (0.35): drop prat_id -> 1 while keeping compound_tail_id intact (unseen Samasa, known Uttarapada).
    """
    prat = il[:, 9]
    tail = il[:, 10]
    if p_simple <= 0.0 and p_comp_stem <= 0.0 and p_comp_both <= 0.0:
        return prat, tail
    is_sub = (il[:, 0] == 2) & (prat > 1)
    if not is_sub.any():
        return prat, tail
    is_sam = fv[:, 17] > 0.5
    u = torch.rand(il.shape[0], device=il.device)

    drop_simple = is_sub & (~is_sam) & (u < p_simple)
    drop_comp_both = is_sub & is_sam & (u < p_comp_both)
    drop_comp_stem = is_sub & is_sam & (u >= p_comp_both) & (u < (p_comp_both + p_comp_stem))

    new_prat = torch.where(drop_simple | drop_comp_both | drop_comp_stem, torch.ones_like(prat), prat)
    new_tail = torch.where(drop_comp_both & (tail > 0), torch.ones_like(tail), tail)
    return new_prat, new_tail


def unpack_nodes_to_enc(model: PaniniGraphV7, iv: torch.Tensor, fv: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Unpacks compact [B, 36] int32 + [B, 18] float32 node tensors directly into model.encode_nodes()."""
    il = iv.long()
    prat_id = il[:, 9]
    tail_id = il[:, 10]
    if model.training and getattr(model, "_unk_dropout_enabled", False):
        prat_id, tail_id = apply_unk_word_dropout(
            il,
            fv,
            p_simple=float(getattr(model, "_unk_drop_simple", 0.22)),
            p_comp_stem=float(getattr(model, "_unk_drop_comp", 0.35)),
            p_comp_both=float(getattr(model, "_unk_drop_both", 0.10)),
        )
    return model.encode_nodes(
        node_pada_kind=il[:, 0],
        node_dhatu_id=il[:, 1],
        node_upasarga_ids=il[:, 2:5],
        node_sanadi_id=il[:, 5],
        node_karmakatva_id=il[:, 6],
        node_abhihita_id=il[:, 7],
        node_krt_class_id=il[:, 8],
        node_prat_id=prat_id,
        node_compound_tail_id=tail_id,
        node_char_ids=il[:, 16:36],
        node_ont_mh=fv[:, 0:14],
        node_vritti_flags=fv[:, 14:18],
        node_linga_base=il[:, 11],
        node_linga_used=il[:, 12],
        node_vibhakti=il[:, 13],
        node_vacana=il[:, 14],
    )


def forward_h1_batch(model: PaniniGraphV7, k_i, k_f, a_i, a_f, role_id):
    """Exact Head 1 forward on a flat batch of B (Kriya, Role, Arg) pairs."""
    B = k_i.shape[0]
    all_i = torch.cat([k_i, a_i], dim=0)
    all_f = torch.cat([k_f, a_f], dim=0)
    enc = unpack_nodes_to_enc(model, all_i, all_f)
    k_idx = torch.arange(B, device=k_i.device, dtype=torch.long)
    a_idx = torch.arange(B, 2 * B, device=k_i.device, dtype=torch.long)
    return model.score_head1(enc, k_idx, a_idx, role_id)


def forward_h2_batch(model: PaniniGraphV7, h_i, h_f, m_i, m_f, flags, bok_i, bok_f):
    """Exact Head 2 forward on a flat batch of B (HeadNoun, ModNoun, BagOfKriyas) pairs."""
    B = h_i.shape[0]
    # Encode H, M, and up to 4 Kriyas per pair in ONE encode_nodes call!
    bok_valid = (bok_i[:, :, 15] == 1)  # [B, 4]
    all_i = torch.cat([h_i, m_i, bok_i.reshape(B * 4, -1)], dim=0)
    all_f = torch.cat([h_f, m_f, bok_f.reshape(B * 4, -1)], dim=0)
    enc = unpack_nodes_to_enc(model, all_i, all_f)

    hh = enc["h_arg"][:B]
    hm = enc["h_arg"][B:2 * B]
    hk_bok = enc["h_kriya"][2 * B:].view(B, 4, model.d_node)  # [B, 4, D]

    # Exact bitwise-commutative max + min Bag-of-Kriyas pool matching PaniniGraphV7.score_head2!
    has_k = bok_valid.any(dim=1, keepdim=True).to(hk_bok.dtype)  # [B, 1]
    k_max = torch.where(bok_valid.unsqueeze(-1), hk_bok, torch.full_like(hk_bok, -1e4)).amax(dim=1) * has_k
    k_min = torch.where(bok_valid.unsqueeze(-1), hk_bok, torch.full_like(hk_bok, 1e4)).amin(dim=1) * has_k
    bok = model.h2_bok_proj(torch.cat([k_max, k_min, has_k], dim=-1))  # [B, 128]

    m_in = torch.cat([
        hh, hm, hh * hm, hh - hm,
        flags,
        bok,
        enc["ont_mh"][:B],
        enc["ont_mh"][B:2 * B],
        enc["vib_e"][:B],
        enc["vib_e"][B:2 * B],
        enc["krt_e"][:B],
        enc["krt_e"][B:2 * B],
    ], dim=-1)
    x = model.h2_in_proj(m_in)
    for blk in model.h2_blocks:
        x = blk(x)
    x = model.h2_norm(x)
    att_logit = model.h2_attach_head(x).squeeze(-1) / model.temp_h2_att
    mod_rel_logits = model.h2_mod_rel_head(x) / model.temp_h2_rel
    return att_logit, mod_rel_logits


def collate_h3_batch(samples: List[dict], device: torch.device, shuffle_cands: bool = True):
    """Packs a batch of Head 3 multi-Kriya partition reranking examples into flat GPU tensors."""
    all_nodes_i = []
    all_nodes_f = []
    max_m = 1
    max_s = 1
    cand_counts = []
    gold_indices = []
    flat_cands = []  # list of (node_offset, partition)

    node_offset = 0
    for ex in samples:
        ni = ex["nodes_i"]
        nf = ex["nodes_f"]
        all_nodes_i.append(ni)
        all_nodes_f.append(nf)
        parts = list(ex["partitions"])
        g_idx = int(ex["gold_idx"])
        order = list(range(len(parts)))
        if shuffle_cands:
            random.shuffle(order)
        new_gold = order.index(g_idx)
        gold_indices.append(new_gold)
        cand_counts.append(len(parts))
        for oi in order:
            p = parts[oi]
            max_m = max(max_m, len(p))
            for _, args in p:
                max_s = max(max_s, max(1, len(args)))
            flat_cands.append((node_offset, p))
        node_offset += ni.shape[0]

    C_tot = len(flat_cands)
    h3_k = np.zeros((C_tot, max_m), dtype=np.int64)
    h3_a = np.zeros((C_tot, max_m, max_s), dtype=np.int64)
    h3_r = np.zeros((C_tot, max_m, max_s), dtype=np.int64)
    h3_sm = np.zeros((C_tot, max_m, max_s), dtype=bool)
    h3_cm = np.zeros((C_tot, max_m), dtype=bool)

    for ci, (off, part) in enumerate(flat_cands):
        # Shuffle clause order & slot order during training to enforce set-invariance!
        p_use = list(part)
        if shuffle_cands:
            random.shuffle(p_use)
        for mi, (k_idx, args) in enumerate(p_use):
            h3_k[ci, mi] = off + k_idx
            h3_cm[ci, mi] = True
            a_use = list(args)
            if shuffle_cands:
                random.shuffle(a_use)
            for si, (a_idx, r_id) in enumerate(a_use):
                h3_a[ci, mi, si] = off + a_idx
                h3_r[ci, mi, si] = r_id
                h3_sm[ci, mi, si] = True

    return (
        torch.from_numpy(np.concatenate(all_nodes_i, axis=0)).to(device),
        torch.from_numpy(np.concatenate(all_nodes_f, axis=0)).to(device),
        torch.from_numpy(h3_k).to(device),
        torch.from_numpy(h3_a).to(device),
        torch.from_numpy(h3_r).to(device),
        torch.from_numpy(h3_sm).to(device),
        torch.from_numpy(h3_cm).to(device),
        cand_counts,
        gold_indices,
    )


def compute_h3_loss(coh_logits: torch.Tensor, cand_counts: List[int], gold_indices: List[int], margin: float = 1.0):
    """Listwise CE + Pairwise Margin Ranking Loss across all examples in the batch."""
    losses = []
    correct = 0
    cursor = 0
    for c_cnt, g_idx in zip(cand_counts, gold_indices):
        sc = coh_logits[cursor:cursor + c_cnt]
        cursor += c_cnt
        if c_cnt < 2:
            continue
        ce = F.cross_entropy(sc.unsqueeze(0), torch.tensor([g_idx], device=sc.device))
        s_gold = sc[g_idx]
        mask_w = torch.ones(c_cnt, dtype=torch.bool, device=sc.device)
        mask_w[g_idx] = False
        s_wrong = sc[mask_w]
        mr = F.relu(margin - (s_gold - s_wrong)).mean()
        losses.append(ce + 0.5 * mr)
        if int(sc.argmax().item()) == g_idx:
            correct += 1
    loss = torch.stack(losses).mean() if losses else coh_logits.sum() * 0.0
    return loss, correct, len(cand_counts)


@torch.no_grad()
def evaluate_val(
    model: PaniniGraphV7,
    h1_val: dict,
    h2_val: dict,
    h3_val: List[dict],
    device: torch.device,
    batch_size: int = 1024,
) -> Dict[str, float]:
    model.eval()
    # --- Head 1 Val ---
    n1 = len(h1_val["y"])
    h1_corr, h1_tot = 0, 0
    h1_r_corr, h1_r_tot = 0, 0
    h1_probs, h1_ys = [], []
    for st in range(0, n1, batch_size):
        ed = min(n1, st + batch_size)
        ki = h1_val["k_i"][st:ed].to(device)
        kf = h1_val["k_f"][st:ed].to(device)
        ai = h1_val["a_i"][st:ed].to(device)
        af = h1_val["a_f"][st:ed].to(device)
        rl = h1_val["role"][st:ed].to(device)
        yv = h1_val["y"][st:ed].to(device)
        gr = h1_val["gold_role"][st:ed].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            yog, rlog = forward_h1_batch(model, ki, kf, ai, af, rl)
        h1_corr += int(((yog > 0) == (yv > 0.5)).sum().item())
        h1_tot += ed - st
        h1_probs.append(torch.sigmoid(yog.float()).cpu().numpy())
        h1_ys.append(yv.cpu().numpy())
        pos_m = (gr > 0)
        if pos_m.any():
            h1_r_corr += int((rlog[pos_m].argmax(dim=-1) == gr[pos_m]).sum().item())
            h1_r_tot += int(pos_m.sum().item())

    # Fast ROC-AUC via rank statistic
    p_all = np.concatenate(h1_probs)
    y_all = np.concatenate(h1_ys)
    pos_mask = y_all > 0.5
    n_pos = int(pos_mask.sum())
    n_neg = len(y_all) - n_pos
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(p_all)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(p_all) + 1)
        h1_auc = float((ranks[pos_mask].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        h1_auc = 0.0

    # --- Head 2 Val ---
    n2 = len(h2_val["att"])
    h2_att_corr, h2_rel_corr, h2_pos_rel_corr, h2_pos_tot = 0, 0, 0, 0
    for st in range(0, n2, batch_size):
        ed = min(n2, st + batch_size)
        hi = h2_val["h_i"][st:ed].to(device)
        hf = h2_val["h_f"][st:ed].to(device)
        mi = h2_val["m_i"][st:ed].to(device)
        mf = h2_val["m_f"][st:ed].to(device)
        fl = h2_val["flags"][st:ed].to(device)
        bi = h2_val["bok_i"][st:ed].to(device)
        bf = h2_val["bok_f"][st:ed].to(device)
        at = h2_val["att"][st:ed].to(device)
        rl = h2_val["rel"][st:ed].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            att_l, rel_l = forward_h2_batch(model, hi, hf, mi, mf, fl, bi, bf)
        h2_att_corr += int(((att_l > 0) == (at > 0.5)).sum().item())
        h2_rel_corr += int((rel_l.argmax(dim=-1) == rl).sum().item())
        pm = (rl > 0)
        if pm.any():
            h2_pos_rel_corr += int((rel_l[pm].argmax(dim=-1) == rl[pm]).sum().item())
            h2_pos_tot += int(pm.sum().item())

    # --- Head 3 Val ---
    h3_corr, h3_tot = 0, 0
    for st in range(0, len(h3_val), 64):
        sub = h3_val[st:st + 64]
        ni, nf, hk, ha, hr, hsm, hcm, ccnts, gidxs = collate_h3_batch(sub, device, shuffle_cands=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            enc = unpack_nodes_to_enc(model, ni, nf)
            coh = model.score_head3(enc, hk, ha, hr, hsm, hcm)
        _, cc, ct = compute_h3_loss(coh.float(), ccnts, gidxs)
        h3_corr += cc
        h3_tot += ct

    m = {
        "h1_yog_acc": 100.0 * h1_corr / max(1, h1_tot),
        "h1_yog_auc": 100.0 * h1_auc,
        "h1_role_acc": 100.0 * h1_r_corr / max(1, h1_r_tot),
        "h2_att_acc": 100.0 * h2_att_corr / max(1, n2),
        "h2_rel_acc": 100.0 * h2_rel_corr / max(1, n2),
        "h2_pos_rel_acc": 100.0 * h2_pos_rel_corr / max(1, h2_pos_tot),
        "h3_top1_acc": 100.0 * h3_corr / max(1, h3_tot),
    }
    m["composite_score"] = (
        0.35 * m["h1_yog_acc"]
        + 0.15 * m["h1_role_acc"]
        + 0.25 * m["h2_rel_acc"]
        + 0.25 * m["h3_top1_acc"]
    )
    return m


def _mask_node_int_oov(iv: torch.Tensor, mask_rate: float, rng: np.random.Generator) -> torch.Tensor:
    out = iv.clone()
    flat = out.reshape(-1, out.shape[-1])
    is_sub = (flat[:, 0] == 2) & (flat[:, 9] > 1)
    idx_sub = torch.nonzero(is_sub, as_tuple=False).squeeze(-1).cpu().numpy()
    if len(idx_sub) > 0:
        drop = rng.random(len(idx_sub)) < mask_rate
        drop_idx = idx_sub[drop]
        if len(drop_idx) > 0:
            flat[torch.from_numpy(drop_idx).long(), 9] = 1
    return out


def make_oov_masked_val(h1_val: dict, h2_val: dict, h3_val: List[dict], mask_rate: float = 0.30, seed: int = 75):
    """Deterministically masks `mask_rate` (30%) of SUBANTA node_prat_id > 1 to 1 (<UNK>) for Gate V7.5-OOV."""
    rng = np.random.default_rng(seed)
    h1_m = dict(h1_val)
    h1_m["k_i"] = _mask_node_int_oov(h1_val["k_i"], mask_rate, rng)
    h1_m["a_i"] = _mask_node_int_oov(h1_val["a_i"], mask_rate, rng)

    h2_m = dict(h2_val)
    h2_m["h_i"] = _mask_node_int_oov(h2_val["h_i"], mask_rate, rng)
    h2_m["m_i"] = _mask_node_int_oov(h2_val["m_i"], mask_rate, rng)

    h3_m = []
    for ex in h3_val:
        ni = ex["nodes_i"].copy()
        is_sub = (ni[:, 0] == 2) & (ni[:, 9] > 1)
        sub_idx = np.where(is_sub)[0]
        if len(sub_idx) > 0:
            drop = rng.random(len(sub_idx)) < mask_rate
            ni[sub_idx[drop], 9] = 1
        ex_c = dict(ex)
        ex_c["nodes_i"] = ni
        h3_m.append(ex_c)
    return h1_m, h2_m, h3_m


@torch.no_grad()
def evaluate_val_oov_gate(
    model: PaniniGraphV7,
    h1_val: dict,
    h2_val: dict,
    h3_val: List[dict],
    device: torch.device,
    base_metrics: Dict[str, float] = None,
    mask_rate: float = 0.30,
    seed: int = 75,
) -> Dict[str, object]:
    """Gate V7.5-OOV: measures H1/H2/H3 drop under 30% <UNK> stem masking (must be < 1.5%)."""
    if base_metrics is None:
        base_metrics = evaluate_val(model, h1_val, h2_val, h3_val, device)
    h1_m, h2_m, h3_m = make_oov_masked_val(h1_val, h2_val, h3_val, mask_rate=mask_rate, seed=seed)
    oov_metrics = evaluate_val(model, h1_m, h2_m, h3_m, device)
    keys = ["h1_yog_acc", "h1_role_acc", "h2_att_acc", "h2_rel_acc", "h3_top1_acc"]
    drops = {k: round(float(base_metrics[k] - oov_metrics[k]), 3) for k in keys}
    max_drop = round(max(drops.values()), 3)
    return {
        "mask_rate": mask_rate,
        "seed": seed,
        "base": {k: round(float(base_metrics[k]), 3) for k in keys},
        "oov_masked": {k: round(float(oov_metrics[k]), 3) for k in keys},
        "drops_pct": drops,
        "max_drop_pct": max_drop,
        "gate_v75_oov_pass": bool(max_drop < 1.5),
    }


def calibrate_temperatures(model: PaniniGraphV7, h1_val: dict, h2_val: dict, device: torch.device):
    """Tunes post-hoc scalar temperatures on locked val split for crisp calibrated probabilities."""
    model.eval()
    model.temp_h1_yog.fill_(1.0)
    model.temp_h1_role.fill_(1.0)
    model.temp_h2_att.fill_(1.0)
    model.temp_h2_rel.fill_(1.0)

    # Collect raw val logits (sample up to 25k pairs for fast LBFGS/grid search)
    n1 = min(len(h1_val["y"]), 25000)
    y1_l, r1_l, y1_t, r1_t = [], [], [], []
    with torch.no_grad():
        for st in range(0, n1, 1024):
            ed = min(n1, st + 1024)
            yl, rl = forward_h1_batch(
                model,
                h1_val["k_i"][st:ed].to(device), h1_val["k_f"][st:ed].to(device),
                h1_val["a_i"][st:ed].to(device), h1_val["a_f"][st:ed].to(device),
                h1_val["role"][st:ed].to(device),
            )
            y1_l.append(yl.float().cpu()); r1_l.append(rl.float().cpu())
            y1_t.append(h1_val["y"][st:ed]); r1_t.append(h1_val["gold_role"][st:ed])
    y1_l = torch.cat(y1_l); r1_l = torch.cat(r1_l)
    y1_t = torch.cat(y1_t); r1_t = torch.cat(r1_t)

    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.6, 2.2, 33):
        nll = F.binary_cross_entropy_with_logits(y1_l / t, y1_t).item()
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    model.temp_h1_yog.fill_(best_t)

    pm = r1_t > 0
    if pm.any():
        best_tr, best_nll = 1.0, 1e9
        for t in np.linspace(0.6, 2.2, 33):
            nll = F.cross_entropy(r1_l[pm] / t, r1_t[pm]).item()
            if nll < best_nll:
                best_nll, best_tr = nll, float(t)
        model.temp_h1_role.fill_(best_tr)

    n2 = min(len(h2_val["att"]), 25000)
    a2_l, r2_l, a2_t, r2_t = [], [], [], []
    with torch.no_grad():
        for st in range(0, n2, 1024):
            ed = min(n2, st + 1024)
            al, rl = forward_h2_batch(
                model,
                h2_val["h_i"][st:ed].to(device), h2_val["h_f"][st:ed].to(device),
                h2_val["m_i"][st:ed].to(device), h2_val["m_f"][st:ed].to(device),
                h2_val["flags"][st:ed].to(device),
                h2_val["bok_i"][st:ed].to(device), h2_val["bok_f"][st:ed].to(device),
            )
            a2_l.append(al.float().cpu()); r2_l.append(rl.float().cpu())
            a2_t.append(h2_val["att"][st:ed]); r2_t.append(h2_val["rel"][st:ed])
    a2_l = torch.cat(a2_l); r2_l = torch.cat(r2_l)
    a2_t = torch.cat(a2_t); r2_t = torch.cat(r2_t)

    best_ta, best_nll = 1.0, 1e9
    for t in np.linspace(0.6, 2.2, 33):
        nll = F.binary_cross_entropy_with_logits(a2_l / t, a2_t).item()
        if nll < best_nll:
            best_nll, best_ta = nll, float(t)
    model.temp_h2_att.fill_(best_ta)

    best_t2r, best_nll = 1.0, 1e9
    for t in np.linspace(0.6, 2.2, 33):
        nll = F.cross_entropy(r2_l / t, r2_t).item()
        if nll < best_nll:
            best_nll, best_t2r = nll, float(t)
    model.temp_h2_rel.fill_(best_t2r)

    print(
        f"  Calibrated temps: h1_yog={model.temp_h1_yog.item():.2f}, h1_role={model.temp_h1_role.item():.2f}, "
        f"h2_att={model.temp_h2_att.item():.2f}, h2_rel={model.temp_h2_rel.item():.2f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="paninigraph_v7_s1")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--steps-per-epoch", type=int, default=900)
    ap.add_argument("--h1-batch", type=int, default=1024)
    ap.add_argument("--h2-batch", type=int, default=768)
    ap.add_argument("--h3-batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=1.5e-2)
    ap.add_argument("--dropout", type=float, default=0.18)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--bank-ratio", type=float, default=0.22)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--unk-drop-simple", type=float, default=0.22)
    ap.add_argument("--unk-drop-comp", type=float, default=0.35)
    ap.add_argument("--unk-drop-both", type=float, default=0.10)
    # v7.5.1: <UNK> dropout annealing over the final N epochs (linear per-step decay of all three
    # probabilities so that p_simple reaches --unk-anneal-final-simple; ratios between the three are kept).
    ap.add_argument("--unk-anneal-epochs", type=int, default=0)
    ap.add_argument("--unk-anneal-final-simple", type=float, default=0.05)
    # v7.5.1: frozen-teacher logit distillation (teacher sees CLEAN, un-dropped inputs in eval mode).
    ap.add_argument("--distill-ckpt", type=str, default="")
    ap.add_argument("--distill-w-h1", type=float, default=0.0)
    ap.add_argument("--distill-w-h2", type=float, default=0.0)
    ap.add_argument("--distill-w-h3", type=float, default=0.0)
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--save-every-epoch", action="store_true", help="Also save checkpoint_ep{N}.pt (model + ema_model) every epoch")
    args = ap.parse_args()


    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Training PaniniGraph v7 [{args.run_name}] on {device} "
        f"(seed={args.seed}, bank_ratio={args.bank_ratio}, unk_drop={args.unk_drop_simple}/{args.unk_drop_comp}/{args.unk_drop_both}) ===",
        flush=True,
    )
    t0 = time.time()

    h1_tr = torch.load(V7_DATA_DIR / "h1_train.pt", weights_only=False)
    h1_va = torch.load(V7_DATA_DIR / "h1_val.pt", weights_only=False)
    h2_tr = torch.load(V7_DATA_DIR / "h2_train.pt", weights_only=False)
    h2_va = torch.load(V7_DATA_DIR / "h2_val.pt", weights_only=False)
    h3_tr = torch.load(V7_DATA_DIR / "h3_train.pt", weights_only=False)
    h3_va = torch.load(V7_DATA_DIR / "h3_val.pt", weights_only=False)

    h1_bk = torch.load(V7_DATA_DIR / "h1_bank.pt", weights_only=False) if (V7_DATA_DIR / "h1_bank.pt").exists() else None
    h2_bk = torch.load(V7_DATA_DIR / "h2_bank.pt", weights_only=False) if (V7_DATA_DIR / "h2_bank.pt").exists() else None
    h3_bk = torch.load(V7_DATA_DIR / "h3_bank.pt", weights_only=False) if (V7_DATA_DIR / "h3_bank.pt").exists() else None

    n1_tr = len(h1_tr["y"])
    n2_tr = len(h2_tr["att"])
    n3_tr = len(h3_tr)
    n1_bk = len(h1_bk["y"]) if h1_bk is not None else 0
    n2_bk = len(h2_bk["att"]) if h2_bk is not None else 0
    n3_bk = len(h3_bk) if h3_bk is not None else 0
    print(
        f"Loaded v7 datasets in {time.time()-t0:.1f}s: H1={n1_tr:,} (+bank {n1_bk:,}, val {len(h1_va['y']):,}) | "
        f"H2={n2_tr:,} (+bank {n2_bk:,}, val {len(h2_va['att']):,}) | H3={n3_tr:,} (+bank {n3_bk:,}, val {len(h3_va):,})",
        flush=True,
    )

    model = PaniniGraphV7(dropout=args.dropout).to(device)
    model._unk_dropout_enabled = (args.unk_drop_simple > 0.0 or args.unk_drop_comp > 0.0 or args.unk_drop_both > 0.0)
    model._unk_drop_simple = float(args.unk_drop_simple)
    model._unk_drop_comp = float(args.unk_drop_comp)
    model._unk_drop_both = float(args.unk_drop_both)
    pstats = count_parameters(model)
    print(f"Model params: total={pstats['total']:,} (emb={pstats['embeddings']:,}, non-emb={pstats['non_embeddings']:,})", flush=True)

    if args.init_ckpt:
        ic = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ic["model"])
        # Reset post-hoc val calibration temperatures to 1.0 before fine-tuning to prevent logit-scale drift!
        with torch.no_grad():
            model.temp_h1_yog.fill_(1.0)
            model.temp_h1_role.fill_(1.0)
            model.temp_h2_att.fill_(1.0)
            model.temp_h2_rel.fill_(1.0)
        print(f"Initialized weights from {args.init_ckpt} (reset temp buffers -> 1.0)", flush=True)
    elif not args.no_warm_start and V6_DCS_CKPT.exists():
        ws = model.warm_start_from_v6_dcs(str(V6_DCS_CKPT))
        print(f"Warm-started from v6 DCS pretrain: {ws}", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model._unk_dropout_enabled = False
    for p in ema_model.parameters():
        p.requires_grad_(False)

    teacher = None
    if args.distill_ckpt and (args.distill_w_h1 > 0 or args.distill_w_h2 > 0 or args.distill_w_h3 > 0):
        tck = torch.load(args.distill_ckpt, map_location=device, weights_only=False)
        teacher = PaniniGraphV7(dropout=0.0).to(device)
        teacher.load_state_dict(tck["model"])
        with torch.no_grad():
            for tb in ("temp_h1_yog", "temp_h1_role", "temp_h2_att", "temp_h2_rel", "temp_h3_coh"):
                getattr(teacher, tb).fill_(1.0)
        teacher._unk_dropout_enabled = False
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(
            f"Distillation teacher: {args.distill_ckpt} (w_h1={args.distill_w_h1}, w_h2={args.distill_w_h2}, "
            f"w_h3={args.distill_w_h3}, T={args.distill_temp})",
            flush=True,
        )
    base_unk = (float(args.unk_drop_simple), float(args.unk_drop_comp), float(args.unk_drop_both))
    anneal_scale_final = (
        min(1.0, float(args.unk_anneal_final_simple) / base_unk[0]) if (args.unk_anneal_epochs > 0 and base_unk[0] > 0) else 1.0
    )

    # Separate embedding weight decay (0.0) from linear weight decay
    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "e_" in n or "norm" in n or "bias" in n:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-8,
    )

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(200, int(0.06 * total_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    start_epoch = 1
    global_step = 0
    best_score = -1.0
    history = []

    latest_p = run_dir / "checkpoint_latest.pt"
    if args.resume and latest_p.exists():
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck.get("ema_model", ck["model"]))
        opt.load_state_dict(ck["opt"])
        start_epoch = int(ck["epoch"]) + 1
        global_step = int(ck["global_step"])
        best_score = float(ck.get("best_score", -1.0))
        history = ck.get("history", [])
        print(f"Resumed from epoch {start_epoch - 1} (best_score={best_score:.3f})", flush=True)

    # Pre-build shuffled index arrays for corpus + contrastive banks
    idx1 = np.random.permutation(n1_tr); p1 = 0
    idx2 = np.random.permutation(n2_tr); p2 = 0
    idx3 = np.random.permutation(n3_tr); p3 = 0
    idx1b = np.random.permutation(n1_bk) if n1_bk else None; p1b = 0
    idx2b = np.random.permutation(n2_bk) if n2_bk else None; p2b = 0
    idx3b = np.random.permutation(n3_bk) if n3_bk else None; p3b = 0

    b1_bk_sz = int(args.h1_batch * args.bank_ratio) if n1_bk else 0
    b1_cr_sz = args.h1_batch - b1_bk_sz
    b2_bk_sz = int(args.h2_batch * args.bank_ratio) if n2_bk else 0
    b2_cr_sz = args.h2_batch - b2_bk_sz
    b3_bk_sz = max(4, int(args.h3_batch * 0.14)) if n3_bk else 0
    b3_cr_sz = args.h3_batch - b3_bk_sz

    for ep in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sums = {"h1_yog": 0.0, "h1_role": 0.0, "h2_att": 0.0, "h2_rel": 0.0, "h3": 0.0}

        for st in range(1, args.steps_per_epoch + 1):
            lr_now = get_lr(global_step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            if args.unk_anneal_epochs > 0:
                anneal_start = (args.epochs - args.unk_anneal_epochs) * args.steps_per_epoch
                anneal_len = max(1, args.unk_anneal_epochs * args.steps_per_epoch - 1)
                prog_a = min(1.0, max(0.0, (global_step - anneal_start) / anneal_len))
                sc_a = 1.0 + (anneal_scale_final - 1.0) * prog_a
                model._unk_drop_simple = base_unk[0] * sc_a
                model._unk_drop_comp = base_unk[1] * sc_a
                model._unk_drop_both = base_unk[2] * sc_a

            # Slice Head 1 corpus + bank batch
            if p1 + b1_cr_sz > n1_tr:
                idx1 = np.random.permutation(n1_tr); p1 = 0
            b1 = idx1[p1:p1 + b1_cr_sz]; p1 += b1_cr_sz
            if b1_bk_sz > 0:
                if p1b + b1_bk_sz > n1_bk:
                    idx1b = np.random.permutation(n1_bk); p1b = 0
                b1b = idx1b[p1b:p1b + b1_bk_sz]; p1b += b1_bk_sz

            # Slice Head 2 corpus + bank batch
            if p2 + b2_cr_sz > n2_tr:
                idx2 = np.random.permutation(n2_tr); p2 = 0
            b2 = idx2[p2:p2 + b2_cr_sz]; p2 += b2_cr_sz
            if b2_bk_sz > 0:
                if p2b + b2_bk_sz > n2_bk:
                    idx2b = np.random.permutation(n2_bk); p2b = 0
                b2b = idx2b[p2b:p2b + b2_bk_sz]; p2b += b2_bk_sz

            # Slice Head 3 corpus + bank batch
            if p3 + b3_cr_sz > n3_tr:
                idx3 = np.random.permutation(n3_tr); p3 = 0
            b3 = idx3[p3:p3 + b3_cr_sz]; p3 += b3_cr_sz
            if b3_bk_sz > 0:
                if p3b + b3_bk_sz > n3_bk:
                    idx3b = np.random.permutation(n3_bk); p3b = 0
                b3b = idx3b[p3b:p3b + b3_bk_sz]; p3b += b3_bk_sz

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # --- Head 1 Forward & Loss ---
                if b1_bk_sz > 0:
                    k_i = torch.cat([h1_tr["k_i"][b1], h1_bk["k_i"][b1b]], dim=0).to(device, non_blocking=True)
                    k_f = torch.cat([h1_tr["k_f"][b1], h1_bk["k_f"][b1b]], dim=0).to(device, non_blocking=True)
                    a_i = torch.cat([h1_tr["a_i"][b1], h1_bk["a_i"][b1b]], dim=0).to(device, non_blocking=True)
                    a_f = torch.cat([h1_tr["a_f"][b1], h1_bk["a_f"][b1b]], dim=0).to(device, non_blocking=True)
                    rl1 = torch.cat([h1_tr["role"][b1], h1_bk["role"][b1b]], dim=0).to(device, non_blocking=True)
                    y1 = torch.cat([h1_tr["y"][b1], h1_bk["y"][b1b]], dim=0).to(device, non_blocking=True)
                    gr1 = torch.cat([h1_tr["gold_role"][b1], h1_bk["gold_role"][b1b]], dim=0).to(device, non_blocking=True)
                    w1 = torch.cat([h1_tr["wt"][b1], h1_bk["wt"][b1b]], dim=0).to(device, non_blocking=True)
                else:
                    k_i = h1_tr["k_i"][b1].to(device, non_blocking=True)
                    k_f = h1_tr["k_f"][b1].to(device, non_blocking=True)
                    a_i = h1_tr["a_i"][b1].to(device, non_blocking=True)
                    a_f = h1_tr["a_f"][b1].to(device, non_blocking=True)
                    rl1 = h1_tr["role"][b1].to(device, non_blocking=True)
                    y1 = h1_tr["y"][b1].to(device, non_blocking=True)
                    gr1 = h1_tr["gold_role"][b1].to(device, non_blocking=True)
                    w1 = h1_tr["wt"][b1].to(device, non_blocking=True)

                yog1, rlog1 = forward_h1_batch(model, k_i, k_f, a_i, a_f, rl1)
                l_h1_yog = (F.binary_cross_entropy_with_logits(yog1, y1, reduction="none") * w1).mean()
                pm1 = gr1 > 0
                l_h1_role = (
                    (F.cross_entropy(rlog1[pm1], gr1[pm1], reduction="none", label_smoothing=0.03) * w1[pm1]).mean()
                    if pm1.any() else yog1.sum() * 0.0
                )

                # --- Head 2 Forward & Loss ---
                if b2_bk_sz > 0:
                    h_i = torch.cat([h2_tr["h_i"][b2], h2_bk["h_i"][b2b]], dim=0).to(device, non_blocking=True)
                    h_f = torch.cat([h2_tr["h_f"][b2], h2_bk["h_f"][b2b]], dim=0).to(device, non_blocking=True)
                    m_i = torch.cat([h2_tr["m_i"][b2], h2_bk["m_i"][b2b]], dim=0).to(device, non_blocking=True)
                    m_f = torch.cat([h2_tr["m_f"][b2], h2_bk["m_f"][b2b]], dim=0).to(device, non_blocking=True)
                    fl2 = torch.cat([h2_tr["flags"][b2], h2_bk["flags"][b2b]], dim=0).to(device, non_blocking=True)
                    bi2 = torch.cat([h2_tr["bok_i"][b2], h2_bk["bok_i"][b2b]], dim=0).to(device, non_blocking=True)
                    bf2 = torch.cat([h2_tr["bok_f"][b2], h2_bk["bok_f"][b2b]], dim=0).to(device, non_blocking=True)
                    at2 = torch.cat([h2_tr["att"][b2], h2_bk["att"][b2b]], dim=0).to(device, non_blocking=True)
                    rl2 = torch.cat([h2_tr["rel"][b2], h2_bk["rel"][b2b]], dim=0).to(device, non_blocking=True)
                    w2 = torch.cat([h2_tr["wt"][b2], h2_bk["wt"][b2b]], dim=0).to(device, non_blocking=True)
                else:
                    h_i = h2_tr["h_i"][b2].to(device, non_blocking=True)
                    h_f = h2_tr["h_f"][b2].to(device, non_blocking=True)
                    m_i = h2_tr["m_i"][b2].to(device, non_blocking=True)
                    m_f = h2_tr["m_f"][b2].to(device, non_blocking=True)
                    fl2 = h2_tr["flags"][b2].to(device, non_blocking=True)
                    bi2 = h2_tr["bok_i"][b2].to(device, non_blocking=True)
                    bf2 = h2_tr["bok_f"][b2].to(device, non_blocking=True)
                    at2 = h2_tr["att"][b2].to(device, non_blocking=True)
                    rl2 = h2_tr["rel"][b2].to(device, non_blocking=True)
                    w2 = h2_tr["wt"][b2].to(device, non_blocking=True)

                att_l2, rel_l2 = forward_h2_batch(model, h_i, h_f, m_i, m_f, fl2, bi2, bf2)
                l_h2_att = (F.binary_cross_entropy_with_logits(att_l2, at2, reduction="none") * w2).mean()
                l_h2_rel = (F.cross_entropy(rel_l2, rl2, reduction="none", label_smoothing=0.03) * w2).mean()

                # --- Head 3 Forward & Loss ---
                sub3 = [h3_tr[int(ii)] for ii in b3]
                if b3_bk_sz > 0:
                    sub3 = sub3 + [h3_bk[int(ii)] for ii in b3b]
                ni3, nf3, hk3, ha3, hr3, hsm3, hcm3, ccnts3, gidxs3 = collate_h3_batch(sub3, device, shuffle_cands=True)
                enc3 = unpack_nodes_to_enc(model, ni3, nf3)
                coh3 = model.score_head3(enc3, hk3, ha3, hr3, hsm3, hcm3)
                l_h3, _, _ = compute_h3_loss(coh3, ccnts3, gidxs3, margin=1.0)

                loss = 1.2 * l_h1_yog + 0.55 * l_h1_role + 1.0 * l_h2_att + 0.85 * l_h2_rel + 0.90 * l_h3

                # v7.5.1: Optional frozen-teacher logit distillation (teacher sees CLEAN un-dropped inputs)
                if teacher is not None:
                    T_kd = float(args.distill_temp)
                    with torch.no_grad():
                        t_yog1, t_rlog1 = forward_h1_batch(teacher, k_i, k_f, a_i, a_f, rl1) if args.distill_w_h1 > 0 else (None, None)
                        t_att2, t_rel2 = forward_h2_batch(teacher, h_i, h_f, m_i, m_f, fl2, bi2, bf2) if args.distill_w_h2 > 0 else (None, None)
                        if args.distill_w_h3 > 0:
                            t_enc3 = unpack_nodes_to_enc(teacher, ni3, nf3)
                            t_coh3 = teacher.score_head3(t_enc3, hk3, ha3, hr3, hsm3, hcm3)
                        else:
                            t_coh3 = None
                    if args.distill_w_h1 > 0:
                        t_py1 = torch.sigmoid(t_yog1 / T_kd)
                        kd_y1 = F.binary_cross_entropy_with_logits(yog1 / T_kd, t_py1) * (T_kd * T_kd)
                        kd_r1 = (
                            F.kl_div(F.log_softmax(rlog1[pm1] / T_kd, dim=-1), F.softmax(t_rlog1[pm1] / T_kd, dim=-1), reduction="batchmean") * (T_kd * T_kd)
                            if pm1.any() else yog1.sum() * 0.0
                        )
                        loss = loss + float(args.distill_w_h1) * (kd_y1 + 0.45 * kd_r1)
                    if args.distill_w_h2 > 0:
                        t_pa2 = torch.sigmoid(t_att2 / T_kd)
                        kd_a2 = F.binary_cross_entropy_with_logits(att_l2 / T_kd, t_pa2) * (T_kd * T_kd)
                        kd_r2 = F.kl_div(F.log_softmax(rel_l2 / T_kd, dim=-1), F.softmax(t_rel2 / T_kd, dim=-1), reduction="batchmean") * (T_kd * T_kd)
                        loss = loss + float(args.distill_w_h2) * (kd_a2 + 0.50 * kd_r2)
                    if args.distill_w_h3 > 0:
                        kd_h3_terms = []
                        off_kd = 0
                        for cnt_kd in ccnts3:
                            s_sc = coh3[off_kd:off_kd + cnt_kd]
                            t_sc = t_coh3[off_kd:off_kd + cnt_kd]
                            off_kd += cnt_kd
                            if cnt_kd >= 2:
                                kd_h3_terms.append(
                                    F.kl_div(F.log_softmax(s_sc / T_kd, dim=0), F.softmax(t_sc / T_kd, dim=0), reduction="sum") * (T_kd * T_kd)
                                )
                        if kd_h3_terms:
                            loss = loss + float(args.distill_w_h3) * torch.stack(kd_h3_terms).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()

            # EMA update
            with torch.no_grad():
                d_ema = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                    ep_p.mul_(d_ema).add_(p, alpha=1.0 - d_ema)

            global_step += 1
            loss_sums["h1_yog"] += float(l_h1_yog.item())
            loss_sums["h1_role"] += float(l_h1_role.item())
            loss_sums["h2_att"] += float(l_h2_att.item())
            loss_sums["h2_rel"] += float(l_h2_rel.item())
            loss_sums["h3"] += float(l_h3.item())

        avg_l = {k: round(v / args.steps_per_epoch, 4) for k, v in loss_sums.items()}
        val_raw = evaluate_val(model, h1_va, h2_va, h3_va, device)
        val_ema = evaluate_val(ema_model, h1_va, h2_va, h3_va, device)
        use_ema = val_ema["composite_score"] >= val_raw["composite_score"]
        val_best_ep = val_ema if use_ema else val_raw

        row = {
            "epoch": ep,
            "elapsed_sec": round(time.time() - ep_t0, 1),
            "lr": round(lr_now, 6),
            "train_loss": avg_l,
            "val_raw": {k: round(v, 3) for k, v in val_raw.items()},
            "val_ema": {k: round(v, 3) for k, v in val_ema.items()},
            "selected": "ema" if use_ema else "raw",
        }
        history.append(row)
        print(
            f"[Ep {ep:02d}/{args.epochs:02d} | {row['elapsed_sec']:5.1f}s | lr={lr_now:.5f}] "
            f"loss(h1={avg_l['h1_yog']:.3f}/{avg_l['h1_role']:.3f}, h2={avg_l['h2_att']:.3f}/{avg_l['h2_rel']:.3f}, h3={avg_l['h3']:.3f}) | "
            f"VAL({row['selected']}): H1_acc={val_best_ep['h1_yog_acc']:.2f}% AUC={val_best_ep['h1_yog_auc']:.2f}% role={val_best_ep['h1_role_acc']:.2f}% | "
            f"H2_att={val_best_ep['h2_att_acc']:.2f}% rel={val_best_ep['h2_rel_acc']:.2f}% (pos={val_best_ep['h2_pos_rel_acc']:.2f}%) | "
            f"H3_top1={val_best_ep['h3_top1_acc']:.2f}% | COMP={val_best_ep['composite_score']:.2f}",
            flush=True,
        )

        # Atomic checkpoint save (power-cut safe!)
        ck_latest = {
            "arch_version": "v7",
            "epoch": ep,
            "global_step": global_step,
            "best_score": max(best_score, val_best_ep["composite_score"]),
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "opt": opt.state_dict(),
            "history": history,
            "args": vars(args),
        }
        atomic_torch_save(ck_latest, latest_p)
        (run_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if args.save_every_epoch:
            ep_m = copy.deepcopy(ema_model if use_ema else model)
            calibrate_temperatures(ep_m, h1_va, h2_va, device)
            atomic_torch_save(
                {
                    "arch_version": "v7",
                    "epoch": ep,
                    "global_step": global_step,
                    "best_score": val_best_ep["composite_score"],
                    "selected": "ema" if use_ema else "raw",
                    "model": ep_m.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "val_metrics": val_best_ep,
                    "args": vars(args),
                },
                run_dir / f"checkpoint_ep{ep}.pt",
            )

        if val_best_ep["composite_score"] > best_score:
            best_score = val_best_ep["composite_score"]
            best_m = copy.deepcopy(ema_model if use_ema else model)
            calibrate_temperatures(best_m, h1_va, h2_va, device)
            ck_best = {
                "arch_version": "v7",
                "epoch": ep,
                "global_step": global_step,
                "best_score": best_score,
                "selected": "ema" if use_ema else "raw",
                "model": best_m.state_dict(),
                "val_metrics": val_best_ep,
                "args": vars(args),
            }
            atomic_torch_save(ck_best, run_dir / "checkpoint_best.pt")
            shutil.copy2(run_dir / "checkpoint_best.pt", BACKUP_DIR / f"{args.run_name}_checkpoint_best.pt")
            (run_dir / "best_val_metrics.json").write_text(json.dumps(val_best_ep, indent=2), encoding="utf-8")
            print(f"  >>> NEW BEST SAVED (COMP={best_score:.3f}, backed up!)", flush=True)

    if (run_dir / "checkpoint_best.pt").exists():
        ck_b = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
        eval_m = PaniniGraphV7(dropout=0.0).to(device)
        eval_m.load_state_dict(ck_b["model"])
        oov_res = evaluate_val_oov_gate(eval_m, h1_va, h2_va, h3_va, device, base_metrics=ck_b.get("val_metrics"), mask_rate=0.30, seed=75)
        (run_dir / "oov_gate_val.json").write_text(json.dumps(oov_res, indent=2), encoding="utf-8")
        print(
            f"  [GATE V7.5-OOV] 30% <UNK> mask drops={oov_res['drops_pct']} | max_drop={oov_res['max_drop_pct']:.3f}% "
            f"-> {'PASS' if oov_res['gate_v75_oov_pass'] else 'FAIL'}",
            flush=True,
        )

    print(f"[PASS] Finished {args.run_name} in {(time.time()-t0)/60:.1f} min! Best COMP={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
