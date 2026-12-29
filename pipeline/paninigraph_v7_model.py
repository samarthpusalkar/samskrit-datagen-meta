#!/usr/bin/env python3
"""
paninigraph_v7_model.py — PaniniGraph v7: Pure Order-Invariant Semantic Yogyata Scorer
(~26.0M params, <= 35 MB INT8, <= 45 MB Web-INT8, < 3 ms/sentence CPU/WASM).

Architecture (V7_DESIGN_CONFIRMATION.md — ZERO positional features anywhere!):
  - Shared per-node encoder E_lex:
      * Factored 128-d Pratipadika embedding (32,000 stems) shared by node_prat_id AND
        node_compound_tail_id (Uttarapada grounding for OOV Samasas!)
      * 128-d Dhatu embedding (2,500 dhatus) + 3-slot Upasarga embedding + explicit
        has_upasarga / 1.4.48 gating (populated for BOTH Tinanta AND Kridanta!)
      * Full Kridanta & Tinanta voice/transitivity embeddings (karmakatva, abhihita,
        sanadi, krt_class) — ZERO blind spots on Kridantas!
      * Multi-scale SLP1 CharCNN (k=2,3,5) + Primary-Sense Amarakosha O1..O14 + Vritti + Morph
      * Dual per-node SwiGLU residual encoders -> h_kriya [N, 384], h_arg [N, 384], node_embs [N, 384]
  - Head 1 (yogyata_kriya_arg):
      * Pairwise (Kriya, Role, Arg) semantic compatibility logit + 44-way role distribution
  - Head 2 (samarthya_mod_pair):
      * Order-invariant (HeadNoun, ModNoun) attachment logit + 12-way modifier/Shashthi distribution
      * Conditioned on order-invariant bag-of-Kriyas (max + mean pool over kriya_mask)
  - Head 3 (subclause_reranker):
      * Pure Set-Transformer (ZERO positional encodings!) over decomposed 1-Kriya sub-clauses
        and cross-clause narrative coherence -> scalar coherence score per candidate partition.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from paninigraph_model import (
    ABHIHITA_LIST,
    EDGE_LABELS,
    EDGE_LABEL_TO_ID,
    KARMAKATVA_LIST,
    KRT_CLASS_LIST,
    LINGA_BASE_LIST,
    LINGA_USED_LIST,
    ONTOLOGY_LIST,
    RMSNorm,
    SANADI_LIST,
    SwiGLU,
    UPASARGA_LIST,
)

# Locked 12-class Head 2 modifier / Shashthi taxonomy (V7_DESIGN_CONFIRMATION.md)
MOD_REL_LABELS = [
    "NO_LINK",
    "VISHESHANA_ATTRIBUTIVE",
    "VIDHEYA_VISHESHANA",
    "APPOSITION",
    "SAMANADHIKARANA_SHARED_ENTITY",
    "SHESHA_SHASHTHI_SVASVAMI",
    "SHESHA_SHASHTHI_AVAYAVA",
    "SHESHA_SHASHTHI_JANYAJANAKA",
    "SHESHA_SHASHTHI_VIKARA",
    "SHESHA_SHASHTHI_OTHER",
    "KARMA_2_3_65",
    "KARTA_2_3_65",
]
MOD_REL_TO_ID = {k: i for i, k in enumerate(MOD_REL_LABELS)}
ID_TO_MOD_REL = {i: k for i, k in enumerate(MOD_REL_LABELS)}

# Canonical ONNX contract tensor names (V7_DESIGN_CONFIRMATION.md)
V7_ONNX_INPUT_NAMES = [
    "node_pada_kind",
    "node_dhatu_id",
    "node_upasarga_ids",
    "node_sanadi_id",
    "node_karmakatva_id",
    "node_abhihita_id",
    "node_krt_class_id",
    "node_prat_id",
    "node_compound_tail_id",
    "node_char_ids",
    "node_ont_mh",
    "node_vritti_flags",
    "node_linga_base",
    "node_linga_used",
    "node_vibhakti",
    "node_vacana",
    "kriya_mask",
    "h1_kriya_idx",
    "h1_arg_idx",
    "h1_role_id",
    "h2_head_idx",
    "h2_mod_idx",
    "h2_compat_flags",
    "h3_kriya_idx",
    "h3_arg_idx",
    "h3_role_id",
    "h3_slot_mask",
    "h3_clause_mask",
]

V7_ONNX_OUTPUT_NAMES = [
    "h1_yogyata_logit",
    "h1_role_logits",
    "h2_attach_logit",
    "h2_mod_rel_logits",
    "h3_coherence_logits",
    "node_embs",
]


class SwiGLUResBlock(nn.Module):
    """Pre-Norm SwiGLU residual MLP block (purely per-item, zero positional ops)."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.12):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.ffn(self.norm(x)))


class CompactCharCNN(nn.Module):
    """Compact multi-scale SLP1 character CNN (k=2,3,5) for OOV stems, compounds & verbs."""
    def __init__(self, vocab_size: int = 128, char_dim: int = 48, out_dim: int = 192):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, char_dim, padding_idx=0)
        self.conv2 = nn.Conv1d(char_dim, 64, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(char_dim, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(char_dim, 64, kernel_size=5, padding=2)
        assert 64 + 64 + 64 == out_dim

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        # char_ids: [N, C]
        x = self.emb(char_ids).transpose(1, 2)  # [N, char_dim, C]
        c2 = F.silu(self.conv2(x)).amax(dim=-1)
        c3 = F.silu(self.conv3(x)).amax(dim=-1)
        c5 = F.silu(self.conv5(x)).amax(dim=-1)
        return torch.cat([c2, c3, c5], dim=-1)  # [N, 192]


class SetAttentionBlock(nn.Module):
    """Pure Pre-Norm Multi-Head Self-Attention block with ZERO positional encodings."""
    def __init__(self, d_model: int = 384, n_heads: int = 6, d_ff: int = 1024, dropout: float = 0.12):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], valid_mask: [B, L] bool (True = valid token)
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        # Explicit ONNX-clean scaled dot-product attention (no flash/SDPA op issues in ORT WASM)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]
        # Mask invalid keys; ensure at least key 0 is unmasked if entire row is masked to prevent NaN
        any_valid = valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
        safe_mask = valid_mask | (~any_valid)
        key_mask = safe_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        scores = scores.masked_fill(~key_mask, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.out_proj(y))
        x = x + self.drop(self.ffn(self.norm2(x)))
        # Zero out padded positions cleanly
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class PaniniGraphV7(nn.Module):
    """
    Pure Order-Invariant Paninian Semantic Scorer (~26.0M params).
    Strictly ZERO positional embeddings, token index features, or distance biases.
    """
    def __init__(
        self,
        num_dhatus: int = 2500,
        num_prats: int = 32000,
        d_lex: int = 128,
        d_node: int = 384,
        d_trunk: int = 448,
        d_ff_trunk: int = 1024,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.num_dhatus = num_dhatus
        self.num_prats = num_prats
        self.d_lex = d_lex
        self.d_node = d_node
        self.d_trunk = d_trunk

        # --- Shared Lexical + CharCNN + Ontology + Morph Embeddings ---
        # Shared 32k pratipadika table for BOTH node_prat_id and node_compound_tail_id!
        self.e_prat = nn.Embedding(num_prats, d_lex, padding_idx=0)
        self.e_dhatu = nn.Embedding(num_dhatus, d_lex, padding_idx=0)
        self.char_cnn = CompactCharCNN(vocab_size=128, char_dim=48, out_dim=192)

        self.e_pada_kind = nn.Embedding(5, 32, padding_idx=0)
        self.e_upasarga = nn.Embedding(len(UPASARGA_LIST), 40, padding_idx=0)
        self.e_sanadi = nn.Embedding(len(SANADI_LIST), 32, padding_idx=0)
        self.e_karmakatva = nn.Embedding(len(KARMAKATVA_LIST), 32, padding_idx=0)
        self.e_abhihita = nn.Embedding(len(ABHIHITA_LIST), 32, padding_idx=0)
        self.e_krt_class = nn.Embedding(len(KRT_CLASS_LIST), 48, padding_idx=0)

        self.e_linga_base = nn.Embedding(len(LINGA_BASE_LIST), 24, padding_idx=0)
        self.e_linga_used = nn.Embedding(len(LINGA_USED_LIST), 24, padding_idx=0)
        self.e_vibhakti = nn.Embedding(9, 48, padding_idx=0)
        self.e_vacana = nn.Embedding(4, 24, padding_idx=0)

        self.ont_proj = nn.Linear(len(ONTOLOGY_LIST), 96)
        self.vritti_proj = nn.Linear(4, 32)

        # Gated compound tail grounding: fuses whole-stem prat emb with Uttarapada tail emb
        self.tail_gate = nn.Sequential(
            nn.Linear(d_lex * 2 + 1, d_lex),
            nn.Sigmoid(),
        )

        # Shared Role embedding (44 EDGE_LABELS) used by Head 1 & Head 3
        self.e_role = nn.Embedding(len(EDGE_LABELS), 128, padding_idx=0)

        # --- Per-Node Kriya Encoder (Tinanta + Kridanta parity!) ---
        # Inputs: dhatu(128) + upas(3*40=120) + upas_flags(2) + sanadi(32) + karm(32) + abhi(32)
        #         + krt_cls(48) + pada_kind(32) + char(192) + prat_fused(128) + vib(48) + ont(96) = 890
        kriya_in_dim = d_lex + 120 + 2 + 32 + 32 + 32 + 48 + 32 + 192 + d_lex + 48 + 96
        self.kriya_in_proj = nn.Sequential(
            nn.Linear(kriya_in_dim, d_trunk),
            RMSNorm(d_trunk),
            nn.SiLU(),
        )
        self.kriya_blocks = nn.ModuleList([
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
        ])
        self.kriya_out = nn.Sequential(
            RMSNorm(d_trunk),
            nn.Linear(d_trunk, d_node),
        )

        # --- Per-Node Argument/Nominal Encoder ---
        # Inputs: prat_fused(128) + tail_emb(128) + char(192) + ont(96) + vritti(32) + pada_kind(32)
        #         + l_base(24) + l_used(24) + vib(48) + vac(24) + krt_cls(48) + dhatu(128) + abhi(32) = 936
        arg_in_dim = d_lex + d_lex + 192 + 96 + 32 + 32 + 24 + 24 + 48 + 24 + 48 + d_lex + 32
        self.arg_in_proj = nn.Sequential(
            nn.Linear(arg_in_dim, d_trunk),
            RMSNorm(d_trunk),
            nn.SiLU(),
        )
        self.arg_blocks = nn.ModuleList([
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
        ])
        self.arg_out = nn.Sequential(
            RMSNorm(d_trunk),
            nn.Linear(d_trunk, d_node),
        )

        self.node_fuse = nn.Sequential(
            nn.Linear(d_node * 2, d_node),
            RMSNorm(d_node),
        )

        # --- HEAD 1: yogyata_kriya_arg (Pairwise Verb-Argument Semantic Scorer) ---
        # Inputs: h_k(384) + h_a(384) + h_k*h_a(384) + |h_k-h_a|(384)
        #         + upas_sum(40) + upas_flags(2) + karm(32) + abhi(32) + krt(48) + sanadi(32)
        #         + vib_a(48) + ont_a(14) + vritti_a(4) = 1790
        h1_in_dim = d_node * 4 + 40 + 2 + 32 + 32 + 48 + 32 + 48 + len(ONTOLOGY_LIST) + 4
        self.h1_in_proj = nn.Sequential(
            nn.Linear(h1_in_dim, d_trunk),
            RMSNorm(d_trunk),
            nn.SiLU(),
        )
        self.h1_blocks = nn.ModuleList([
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
        ])
        self.h1_norm = RMSNorm(d_trunk)
        # Sensitive final scoring heads (kept FP32 during INT8 quantization for <= 0.30% parity!)
        self.h1_role_head = nn.Linear(d_trunk, len(EDGE_LABELS))
        self.h1_pair_to_role = nn.Linear(d_trunk, 128)
        self.h1_yog_mlp = nn.Sequential(
            nn.Linear(d_trunk + 128 + 128 + 1, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        # --- HEAD 2: samarthya_mod_pair (Order-Invariant Noun-Modifier & Shashthi Scorer) ---
        self.h2_bok_proj = nn.Sequential(
            nn.Linear(d_node * 2 + 1, 128),
            RMSNorm(128),
            nn.SiLU(),
        )
        # Inputs: h_h(384) + h_m(384) + h_h*h_m(384) + (h_h-h_m)(384) + compat(8) + bok(128)
        #         + ont_h(14) + ont_m(14) + vib_h(48) + vib_m(48) + krt_h(48) + krt_m(48) = 1892
        h2_in_dim = d_node * 4 + 8 + 128 + len(ONTOLOGY_LIST) * 2 + 48 * 2 + 48 * 2
        self.h2_in_proj = nn.Sequential(
            nn.Linear(h2_in_dim, d_trunk),
            RMSNorm(d_trunk),
            nn.SiLU(),
        )
        self.h2_blocks = nn.ModuleList([
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
            SwiGLUResBlock(d_trunk, d_ff_trunk, dropout=dropout),
        ])
        self.h2_norm = RMSNorm(d_trunk)
        self.h2_attach_head = nn.Linear(d_trunk, 1)
        self.h2_mod_rel_head = nn.Linear(d_trunk, len(MOD_REL_LABELS))

        # --- HEAD 3: subclause_reranker (Pure Set-Transformer over Decomposed 1-Kriya Clauses) ---
        self.h3_kriya_tok_proj = nn.Linear(d_node, d_node)
        self.h3_slot_proj = nn.Sequential(
            nn.Linear(d_node * 2 + 128, d_node),
            RMSNorm(d_node),
            nn.SiLU(),
        )
        self.h3_clause_layers = nn.ModuleList([
            SetAttentionBlock(d_model=d_node, n_heads=6, d_ff=1024, dropout=dropout),
            SetAttentionBlock(d_model=d_node, n_heads=6, d_ff=1024, dropout=dropout),
        ])
        self.h3_clause_pool_proj = nn.Sequential(
            nn.Linear(d_node * 3, d_node),
            RMSNorm(d_node),
            nn.SiLU(),
        )
        self.h3_cross_layers = nn.ModuleList([
            SetAttentionBlock(d_model=d_node, n_heads=6, d_ff=1024, dropout=dropout),
            SetAttentionBlock(d_model=d_node, n_heads=6, d_ff=1024, dropout=dropout),
        ])
        self.h3_score_head = nn.Sequential(
            RMSNorm(d_node * 2),
            nn.Linear(d_node * 2, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )

        # Calibration temperature buffers (tuned post-training on val)
        self.register_buffer("temp_h1_yog", torch.tensor(1.0))
        self.register_buffer("temp_h1_role", torch.tensor(1.0))
        self.register_buffer("temp_h2_att", torch.tensor(1.0))
        self.register_buffer("temp_h2_rel", torch.tensor(1.0))
        self.register_buffer("temp_h3_coh", torch.tensor(1.0))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def warm_start_from_v6_dcs(self, v6_ckpt_path: str) -> Dict[str, str]:
        """
        Warm-starts e_prat [32000, 128] and e_dhatu [2500, 128] via truncated SVD of the
        600k-sentence non-OOD DCS pretrained v6 checkpoint (preserving classical lexical geometry).
        """
        ck = torch.load(v6_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        info = {}
        with torch.no_grad():
            if "e_prat.weight" in sd:
                w = sd["e_prat.weight"].float()  # [32000, 192]
                if w.shape[0] == self.e_prat.weight.shape[0]:
                    if w.shape[1] == self.d_lex:
                        self.e_prat.weight.copy_(w)
                    else:
                        # Truncated SVD preserving top-d_lex principal semantic axes
                        u, s, _ = torch.linalg.svd(w, full_matrices=False)
                        proj = u[:, :self.d_lex] * s[:self.d_lex].unsqueeze(0)
                        # Scale to gentle std (~0.05) for stable AdamW training
                        proj = proj * (0.05 / (proj.std().clamp(min=1e-6)))
                        proj[0].zero_()
                        self.e_prat.weight.copy_(proj)
                    info["e_prat"] = f"SVD {tuple(w.shape)} -> {tuple(self.e_prat.weight.shape)}"
            if "e_dhatu.weight" in sd:
                w = sd["e_dhatu.weight"].float()  # [2500, 256]
                if w.shape[0] == self.e_dhatu.weight.shape[0]:
                    if w.shape[1] == self.d_lex:
                        self.e_dhatu.weight.copy_(w)
                    else:
                        u, s, _ = torch.linalg.svd(w, full_matrices=False)
                        proj = u[:, :self.d_lex] * s[:self.d_lex].unsqueeze(0)
                        proj = proj * (0.05 / (proj.std().clamp(min=1e-6)))
                        proj[0].zero_()
                        self.e_dhatu.weight.copy_(proj)
                    info["e_dhatu"] = f"SVD {tuple(w.shape)} -> {tuple(self.e_dhatu.weight.shape)}"
        return info

    def encode_nodes(
        self,
        node_pada_kind: torch.Tensor,
        node_dhatu_id: torch.Tensor,
        node_upasarga_ids: torch.Tensor,
        node_sanadi_id: torch.Tensor,
        node_karmakatva_id: torch.Tensor,
        node_abhihita_id: torch.Tensor,
        node_krt_class_id: torch.Tensor,
        node_prat_id: torch.Tensor,
        node_compound_tail_id: torch.Tensor,
        node_char_ids: torch.Tensor,
        node_ont_mh: torch.Tensor,
        node_vritti_flags: torch.Tensor,
        node_linga_base: torch.Tensor,
        node_linga_used: torch.Tensor,
        node_vibhakti: torch.Tensor,
        node_vacana: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Pure per-node encoder E_lex. ZERO cross-node or positional dependencies."""
        # Lexical + compound tail grounding
        prat_e = self.e_prat(node_prat_id.clamp(0, self.num_prats - 1))            # [N, 128]
        tail_e = self.e_prat(node_compound_tail_id.clamp(0, self.num_prats - 1))   # [N, 128]
        has_tail = (node_compound_tail_id > 0).to(prat_e.dtype).unsqueeze(-1)      # [N, 1]
        is_unk_prat = (node_prat_id <= 1).to(prat_e.dtype).unsqueeze(-1)           # [N, 1]
        t_gate = self.tail_gate(torch.cat([prat_e, tail_e, is_unk_prat], dim=-1)) * has_tail
        prat_fused = prat_e * (1.0 - t_gate) + tail_e * t_gate                     # [N, 128]

        dhatu_e = self.e_dhatu(node_dhatu_id.clamp(0, self.num_dhatus - 1))        # [N, 128]
        char_e = self.char_cnn(node_char_ids.clamp(0, 127))                        # [N, 192]

        # Upasarga features with explicit has_upasarga & 1.4.48 (upa/anu/aDi/A) gate indicators!
        # UPASARGA_LIST indices: anu=5, A=12, AN=13, aDi=15, upa=24
        u_clamped = node_upasarga_ids.clamp(0, len(UPASARGA_LIST) - 1)             # [N, 3]
        upas_e3 = self.e_upasarga(u_clamped)                                       # [N, 3, 40]
        upas_flat = upas_e3.reshape(u_clamped.shape[0], 120)                       # [N, 120]
        upas_sum = upas_e3.sum(dim=1)                                              # [N, 40]
        has_upas = (u_clamped > 0).any(dim=-1, keepdim=True).to(prat_e.dtype)      # [N, 1]
        is_1_4_48_upas = (
            (u_clamped == 5) | (u_clamped == 12) | (u_clamped == 13) | (u_clamped == 15) | (u_clamped == 24)
        ).any(dim=-1, keepdim=True).to(prat_e.dtype)                               # [N, 1]
        upas_flags = torch.cat([has_upas, is_1_4_48_upas], dim=-1)                 # [N, 2]

        sanadi_e = self.e_sanadi(node_sanadi_id.clamp(0, len(SANADI_LIST) - 1))
        karm_e = self.e_karmakatva(node_karmakatva_id.clamp(0, len(KARMAKATVA_LIST) - 1))
        abhi_e = self.e_abhihita(node_abhihita_id.clamp(0, len(ABHIHITA_LIST) - 1))
        krt_e = self.e_krt_class(node_krt_class_id.clamp(0, len(KRT_CLASS_LIST) - 1))
        pk_e = self.e_pada_kind(node_pada_kind.clamp(0, 4))

        lbase_e = self.e_linga_base(node_linga_base.clamp(0, len(LINGA_BASE_LIST) - 1))
        lused_e = self.e_linga_used(node_linga_used.clamp(0, len(LINGA_USED_LIST) - 1))
        vib_e = self.e_vibhakti(node_vibhakti.clamp(0, 8))
        vac_e = self.e_vacana(node_vacana.clamp(0, 3))

        ont_e = F.silu(self.ont_proj(node_ont_mh))                                 # [N, 96]
        vritti_e = F.silu(self.vritti_proj(node_vritti_flags))                     # [N, 32]

        # Kriya representation
        k_in = torch.cat([
            dhatu_e, upas_flat, upas_flags, sanadi_e, karm_e, abhi_e,
            krt_e, pk_e, char_e, prat_fused, vib_e, ont_e,
        ], dim=-1)
        hk = self.kriya_in_proj(k_in)
        for blk in self.kriya_blocks:
            hk = blk(hk)
        h_kriya = self.kriya_out(hk)                                               # [N, 384]

        # Argument / Nominal representation
        a_in = torch.cat([
            prat_fused, tail_e, char_e, ont_e, vritti_e, pk_e,
            lbase_e, lused_e, vib_e, vac_e, krt_e, dhatu_e, abhi_e,
        ], dim=-1)
        ha = self.arg_in_proj(a_in)
        for blk in self.arg_blocks:
            ha = blk(ha)
        h_arg = self.arg_out(ha)                                                   # [N, 384]

        node_embs = self.node_fuse(torch.cat([h_kriya, h_arg], dim=-1))            # [N, 384]

        return {
            "h_kriya": h_kriya,
            "h_arg": h_arg,
            "node_embs": node_embs,
            "upas_sum": upas_sum,
            "upas_flags": upas_flags,
            "karm_e": karm_e,
            "abhi_e": abhi_e,
            "krt_e": krt_e,
            "sanadi_e": sanadi_e,
            "vib_e": vib_e,
            "ont_mh": node_ont_mh,
            "vritti_flags": node_vritti_flags,
        }

    def score_head1(
        self,
        enc: Dict[str, torch.Tensor],
        h1_kriya_idx: torch.Tensor,
        h1_arg_idx: torch.Tensor,
        h1_role_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Head 1: pairwise (Kriya, Role, Arg) semantic compatibility + 44-way role distribution."""
        hk = enc["h_kriya"][h1_kriya_idx]                # [P1, 384]
        ha = enc["h_arg"][h1_arg_idx]                    # [P1, 384]
        pair_in = torch.cat([
            hk, ha, hk * ha, torch.abs(hk - ha),
            enc["upas_sum"][h1_kriya_idx],
            enc["upas_flags"][h1_kriya_idx],
            enc["karm_e"][h1_kriya_idx],
            enc["abhi_e"][h1_kriya_idx],
            enc["krt_e"][h1_kriya_idx],
            enc["sanadi_e"][h1_kriya_idx],
            enc["vib_e"][h1_arg_idx],
            enc["ont_mh"][h1_arg_idx],
            enc["vritti_flags"][h1_arg_idx],
        ], dim=-1)
        x = self.h1_in_proj(pair_in)
        for blk in self.h1_blocks:
            x = blk(x)
        x = self.h1_norm(x)                              # [P1, 512]

        role_logits = self.h1_role_head(x)               # [P1, 44]
        r_idx = h1_role_id.clamp(0, len(EDGE_LABELS) - 1)
        r_emb = self.e_role(r_idx)                       # [P1, 128]
        p_proj = self.h1_pair_to_role(x)                 # [P1, 128]
        # Gather role's own auxiliary logit as residual signal
        r_aux = role_logits.gather(1, r_idx.unsqueeze(-1))  # [P1, 1]
        yog_in = torch.cat([x, r_emb, p_proj * r_emb, r_aux], dim=-1)
        yog_logit = self.h1_yog_mlp(yog_in).squeeze(-1)  # [P1]
        return yog_logit / self.temp_h1_yog, role_logits / self.temp_h1_role

    def score_head2(
        self,
        enc: Dict[str, torch.Tensor],
        kriya_mask: torch.Tensor,
        h2_head_idx: torch.Tensor,
        h2_mod_idx: torch.Tensor,
        h2_compat_flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Head 2: order-invariant (HeadNoun, ModNoun) attachment + 12-way modifier/Shashthi rel."""
        # IEEE-754 bitwise-commutative Bag-of-Kriyas summary (max + min pool over kriya_mask -> 0.00e+00 perm diff!)
        km_f = kriya_mask.to(enc["h_kriya"].dtype).unsqueeze(-1)     # [N, 1]
        has_k = (km_f.sum(dim=0) > 0).to(enc["h_kriya"].dtype)        # [1]
        k_max = torch.where(kriya_mask.unsqueeze(-1), enc["h_kriya"], torch.full_like(enc["h_kriya"], -1e4)).amax(dim=0) * has_k
        k_min = torch.where(kriya_mask.unsqueeze(-1), enc["h_kriya"], torch.full_like(enc["h_kriya"], 1e4)).amin(dim=0) * has_k
        bok = self.h2_bok_proj(torch.cat([k_max, k_min, has_k], dim=-1))  # [128]
        bok_exp = bok.unsqueeze(0).expand(h2_head_idx.shape[0], -1)        # [P2, 128]

        hh = enc["h_arg"][h2_head_idx]
        hm = enc["h_arg"][h2_mod_idx]
        m_in = torch.cat([
            hh, hm, hh * hm, hh - hm,
            h2_compat_flags,
            bok_exp,
            enc["ont_mh"][h2_head_idx],
            enc["ont_mh"][h2_mod_idx],
            enc["vib_e"][h2_head_idx],
            enc["vib_e"][h2_mod_idx],
            enc["krt_e"][h2_head_idx],
            enc["krt_e"][h2_mod_idx],
        ], dim=-1)
        x = self.h2_in_proj(m_in)
        for blk in self.h2_blocks:
            x = blk(x)
        x = self.h2_norm(x)
        att_logit = self.h2_attach_head(x).squeeze(-1)        # [P2]
        mod_rel_logits = self.h2_mod_rel_head(x)              # [P2, 12]
        return att_logit / self.temp_h2_att, mod_rel_logits / self.temp_h2_rel

    def score_head3(
        self,
        enc: Dict[str, torch.Tensor],
        h3_kriya_idx: torch.Tensor,
        h3_arg_idx: torch.Tensor,
        h3_role_id: torch.Tensor,
        h3_slot_mask: torch.Tensor,
        h3_clause_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Head 3: Pure Set-Transformer over decomposed 1-Kriya sub-clauses -> coherence score [C]."""
        C, M, S = h3_arg_idx.shape
        D = self.d_node

        # Gather kriya & argument representations
        hk = enc["h_kriya"][h3_kriya_idx]                                # [C, M, D]
        ha = enc["h_arg"][h3_arg_idx]                                    # [C, M, S, D]
        er = self.e_role(h3_role_id.clamp(0, len(EDGE_LABELS) - 1))      # [C, M, S, 128]
        hk_exp = hk.unsqueeze(2).expand(C, M, S, D)

        slot_vecs = self.h3_slot_proj(torch.cat([ha, hk_exp * ha, er], dim=-1))  # [C, M, S, D]
        kriya_tok = self.h3_kriya_tok_proj(hk).unsqueeze(2)                      # [C, M, 1, D]

        # Flatten [C*M, 1+S, D] for within-clause Set-Attention (ZERO positional embeddings!)
        seq = torch.cat([kriya_tok, slot_vecs], dim=2).reshape(C * M, 1 + S, D)
        k_valid = h3_clause_mask.reshape(C * M, 1)
        s_valid = (h3_slot_mask & h3_clause_mask.unsqueeze(-1)).reshape(C * M, S)
        tok_mask = torch.cat([k_valid, s_valid], dim=1)                          # [C*M, 1+S]

        for layer in self.h3_clause_layers:
            seq = layer(seq, tok_mask)

        # Pool within each sub-clause: [kriya_out, masked_mean_slots, masked_max_slots]
        k_out = seq[:, 0, :]                                                     # [C*M, D]
        s_out = seq[:, 1:, :]                                                    # [C*M, S, D]
        sm_f = s_valid.to(s_out.dtype).unsqueeze(-1)
        s_cnt = sm_f.sum(dim=1).clamp(min=1.0)
        s_mean = (s_out * sm_f).sum(dim=1) / s_cnt
        has_s = (sm_f.sum(dim=1) > 0).to(s_out.dtype)
        s_max = torch.where(s_valid.unsqueeze(-1), s_out, torch.full_like(s_out, -1e4)).amax(dim=1) * has_s
        clause_vecs = self.h3_clause_pool_proj(torch.cat([k_out, s_mean, s_max], dim=-1))  # [C*M, D]
        clause_vecs = clause_vecs.view(C, M, D) * h3_clause_mask.unsqueeze(-1).to(seq.dtype)

        # Cross-clause Set-Attention over {c_1, ..., c_M} (ZERO positional embeddings!)
        for layer in self.h3_cross_layers:
            clause_vecs = layer(clause_vecs, h3_clause_mask)

        cm_f = h3_clause_mask.to(clause_vecs.dtype).unsqueeze(-1)                # [C, M, 1]
        c_cnt = cm_f.sum(dim=1).clamp(min=1.0)
        c_mean = (clause_vecs * cm_f).sum(dim=1) / c_cnt
        has_c = (cm_f.sum(dim=1) > 0).to(clause_vecs.dtype)
        c_max = torch.where(
            h3_clause_mask.unsqueeze(-1), clause_vecs, torch.full_like(clause_vecs, -1e4)
        ).amax(dim=1) * has_c

        coh_logits = self.h3_score_head(torch.cat([c_mean, c_max], dim=-1)).squeeze(-1)  # [C]
        return coh_logits / self.temp_h3_coh

    def forward(
        self,
        node_pada_kind: torch.Tensor,
        node_dhatu_id: torch.Tensor,
        node_upasarga_ids: torch.Tensor,
        node_sanadi_id: torch.Tensor,
        node_karmakatva_id: torch.Tensor,
        node_abhihita_id: torch.Tensor,
        node_krt_class_id: torch.Tensor,
        node_prat_id: torch.Tensor,
        node_compound_tail_id: torch.Tensor,
        node_char_ids: torch.Tensor,
        node_ont_mh: torch.Tensor,
        node_vritti_flags: torch.Tensor,
        node_linga_base: torch.Tensor,
        node_linga_used: torch.Tensor,
        node_vibhakti: torch.Tensor,
        node_vacana: torch.Tensor,
        kriya_mask: torch.Tensor,
        h1_kriya_idx: torch.Tensor,
        h1_arg_idx: torch.Tensor,
        h1_role_id: torch.Tensor,
        h2_head_idx: torch.Tensor,
        h2_mod_idx: torch.Tensor,
        h2_compat_flags: torch.Tensor,
        h3_kriya_idx: torch.Tensor,
        h3_arg_idx: torch.Tensor,
        h3_role_id: torch.Tensor,
        h3_slot_mask: torch.Tensor,
        h3_clause_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.encode_nodes(
            node_pada_kind, node_dhatu_id, node_upasarga_ids, node_sanadi_id,
            node_karmakatva_id, node_abhihita_id, node_krt_class_id,
            node_prat_id, node_compound_tail_id, node_char_ids,
            node_ont_mh, node_vritti_flags, node_linga_base, node_linga_used,
            node_vibhakti, node_vacana,
        )
        h1_yog, h1_role = self.score_head1(enc, h1_kriya_idx, h1_arg_idx, h1_role_id)
        h2_att, h2_rel = self.score_head2(enc, kriya_mask, h2_head_idx, h2_mod_idx, h2_compat_flags)
        h3_coh = self.score_head3(enc, h3_kriya_idx, h3_arg_idx, h3_role_id, h3_slot_mask, h3_clause_mask)
        return h1_yog, h1_role, h2_att, h2_rel, h3_coh, enc["node_embs"]


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if "e_prat" in n or "e_dhatu" in n or ".emb." in n)
    return {"total": total, "embeddings": emb, "non_embeddings": total - emb}
