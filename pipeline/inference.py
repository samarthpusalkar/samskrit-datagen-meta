#!/usr/bin/env python3
"""
inference.py — Standalone Inference Pipeline for PaniniGraph-70M v3.

Supports both PyTorch (FP32 / FP16) and ONNXRuntime (INT8 83 MB / FP32) backends,
with deterministic Chu-Liu-Edmonds MST + Paninian Constraint Decoding (INV-01..INV-24).

Quickstart:
    from inference import PaniniGraphPipeline

    # Load quantized 83 MB INT8 ONNX model directly from Hugging Face Hub (~4.15 ms/sent CPU):
    pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8")
    parsed = pipe.parse_record(vakya_record)
    print(parsed["edges"])

    # Or load PyTorch FP16 weights (includes full Samasa CKY v3 decoding):
    pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="pytorch_fp16", device="cuda")
    parsed = pipe.parse_record(vakya_record)
    print(parsed["edges"], parsed["samasa"])
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from paninigraph_model import (
    ABHIHITA_TO_ID,
    ADHYAHARA_LIST,
    KARMAKATVA_TO_ID,
    KRT_CLASS_TO_ID,
    LAKARA_TO_ID,
    LINGA_BASE_TO_ID,
    LINGA_USED_TO_ID,
    ONTOLOGY_LIST,
    ONTOLOGY_TO_ID,
    PaniniGraph70M,
    PaninianConstraintDecoder,
    REGISTER_TO_ID,
    SANADI_TO_ID,
    UPASARGA_TO_ID,
)

MAX_TOKS = 64
MAX_CANDS = 8
MAX_CHARS = 20
MAX_COMPS = 8

ONNX_INPUT_NAMES = [
    "dhatu_id", "prat_id", "ontology_mh", "upasarga_ids", "tok_chars",
    "pada_kind", "vritti_flags", "linga_base", "linga_used", "vibhakti",
    "vacana", "lakara", "padi", "purusha", "karmakatva", "abhihita",
    "sanadi", "krt_class", "cand_mask", "register_id",
]
ONNX_OUTPUT_NAMES = ["unary_logits", "arc_head_logits", "arc_logits", "rel_logits", "adhyahara_logits", "z_tokens"]
ONNX_OUTPUT_NAMES_V3 = ["unary_logits", "arc_head_logits", "arc_logits", "rel_logits", "adhyahara_logits"]
SAMASA_ONNX_INPUT_NAMES = [
    "z_tokens", "tok_mask", "samasa_batch_idx", "samasa_tok_idx",
    "samasa_comp_prat", "samasa_comp_ont", "samasa_comp_flags", "samasa_comp_chars", "samasa_comp_mask",
]
SAMASA_ONNX_OUTPUT_NAMES = ["samasa_macro_logits", "samasa_case_logits", "samasa_split_logits"]


def canonicalize_slp1_surface(s: str) -> str:
    """LIM-2 Input Canonicalization: normalize word-final SLP1 anusvara M$ -> m and AN -> A."""
    t = (s or "").strip()
    if not t:
        return t
    if t.endswith("M"):
        t = t[:-1] + "m"
    if t == "AN":
        t = "A"
    return t


def encode_chars(s: str, max_len: int = MAX_CHARS) -> List[int]:
    cs = canonicalize_slp1_surface(s)
    ids = [min(127, ord(ch)) if 0 < ord(ch) < 128 else 1 for ch in cs[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def featurize_vakya_record(
    rec: dict,
    d_vocab: Dict[str, int],
    p_vocab: Dict[str, int],
    ontology_map: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, torch.Tensor]:
    """Converts a canonical Vakya JSON record (schema: vakya_sample.schema.json) into model tensors."""
    tokens = rec["tokens"][:MAX_TOKS]
    T = len(tokens)
    K = max(1, min(MAX_CANDS, max(len(t["candidates"]) for t in tokens)))

    dhatu_id = torch.zeros((1, T, K), dtype=torch.long)
    prat_id = torch.zeros((1, T, K), dtype=torch.long)
    ontology_mh = torch.zeros((1, T, K, len(ONTOLOGY_LIST)), dtype=torch.float32)
    upasarga_ids = torch.zeros((1, T, K, 3), dtype=torch.long)
    tok_chars = torch.zeros((1, T, MAX_CHARS), dtype=torch.long)
    pada_kind = torch.zeros((1, T, K), dtype=torch.long)
    vritti_flags = torch.zeros((1, T, K, 4), dtype=torch.float32)
    linga_base = torch.zeros((1, T, K), dtype=torch.long)
    linga_used = torch.zeros((1, T, K), dtype=torch.long)
    vibhakti = torch.zeros((1, T, K), dtype=torch.long)
    vacana = torch.zeros((1, T, K), dtype=torch.long)
    lakara = torch.zeros((1, T, K), dtype=torch.long)
    padi = torch.zeros((1, T, K), dtype=torch.long)
    purusha = torch.zeros((1, T, K), dtype=torch.long)
    karmakatva = torch.zeros((1, T, K), dtype=torch.long)
    abhihita = torch.zeros((1, T, K), dtype=torch.long)
    sanadi = torch.zeros((1, T, K), dtype=torch.long)
    krt_class = torch.zeros((1, T, K), dtype=torch.long)
    cand_mask = torch.zeros((1, T, K), dtype=torch.bool)
    tok_mask = torch.ones((1, T), dtype=torch.bool)
    reg_id = REGISTER_TO_ID.get(rec.get("meta", {}).get("register", ""), 0)
    register_id = torch.tensor([reg_id], dtype=torch.long)

    sam_b, sam_t, sam_prats, sam_onts, sam_flags, sam_chars = [], [], [], [], [], []

    for ti, tok in enumerate(tokens):
        tok_chars[0, ti] = torch.tensor(encode_chars(tok["surface_slp1"]), dtype=torch.long)
        for ki, c in enumerate(tok["candidates"][:K]):
            cand_mask[0, ti, ki] = True
            if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
                tin = c["tinanta"]
                dhatu_id[0, ti, ki] = d_vocab.get(tin.get("dhatu_id", ""), 1)
                upas = [UPASARGA_TO_ID.get(u, 0) for u in (tin.get("upasargas_slp1") or [])[:3]]
                upas += [0] * (3 - len(upas))
                upasarga_ids[0, ti, ki] = torch.tensor(upas, dtype=torch.long)
                pada_kind[0, ti, ki] = 1
                vacana[0, ti, ki] = min(4, max(0, int(tin.get("vacana", 1))))
                lakara[0, ti, ki] = LAKARA_TO_ID.get(tin.get("lakara", "LAT"), 1)
                padi[0, ti, ki] = 1 if tin.get("padi", "P") == "P" else 2
                purusha[0, ti, ki] = min(4, max(0, int(tin.get("purusha", 1))))
                karmakatva[0, ti, ki] = KARMAKATVA_TO_ID.get(tin.get("karmakatva", "SAKARMAKA"), 2)
                abhihita[0, ti, ki] = ABHIHITA_TO_ID.get(tin.get("abhihita_slot", "KARTA"), 1)
                san = SANADI_TO_ID.get(tin["sanadi_chain"][0], 0) if tin.get("sanadi_chain") else 0
                sanadi[0, ti, ki] = san
                krt_class[0, ti, ki] = 1
            else:
                sub = c.get("subanta") or {}
                vf = sub.get("vritti_flags") or {}
                ks = sub.get("kridanta_spec") or {}
                dhatu_id[0, ti, ki] = d_vocab.get(ks.get("dhatu_id", ""), 0) if ks else 0
                pid = sub.get("pratipadika_id", "")
                stem = pid.split(":")[1] if pid.startswith("PRAT:") and len(pid.split(":")) >= 2 else (sub.get("pratipadika_slp1") or "")
                prat_id[0, ti, ki] = p_vocab.get(pid) or p_vocab.get(f"PRAT:{stem}:1", 1)
                ont_cls = sub.get("ontology_classes") or []
                for o in ont_cls:
                    if o in ONTOLOGY_TO_ID:
                        ontology_mh[0, ti, ki, ONTOLOGY_TO_ID[o]] = 1.0
                # v5.1/v6 Pillar 1 Rule 3: NEVER overwrite a caller-supplied specific ontology!
                # Only backfill from Primary-Sense amarakosha_ontology.json when caller ontology
                # is empty or a generic default (O9_SUBSTANCE_DRAVYA / O13_ABSTRACT_VALUE_GOAL).
                is_generic_default = (not ont_cls) or (
                    len(ont_cls) == 1 and ont_cls[0] in ("O13_ABSTRACT_VALUE_GOAL", "O9_SUBSTANCE_DRAVYA")
                )
                if ontology_map and is_generic_default:
                    mapped = ontology_map.get(stem) or ontology_map.get(canonicalize_slp1_surface(stem)) or ()
                    if not mapped:
                        # General Paninian case-ending stem fallback for inflected surfaces / Vidyut stem variants (e.g. rAmaH->rAma, mAsam->mAsa, vIraH->vIra, kroSam->kroSa)
                        surf_c = canonicalize_slp1_surface(tok.get("surface_slp1") or "")
                        for suf, add_ch in (
                            ("ena", "a"), ("eRa", "a"), ("asya", "a"), ("AnAm", "a"), ("eByaH", "a"),
                            ("ezu", "a"), ("Aya", "a"), ("At", "a"), ("Am", "a"), ("An", "a"),
                            ("AH", "a"), ("aH", "a"), ("am", "a"), ("aM", "a"), ("e", "a"), ("O", "a"),
                            ("iH", "i"), ("im", "i"), ("uH", "u"), ("um", "u"), ("H", ""), ("m", ""), ("M", ""),
                        ):
                            if len(surf_c) > len(suf) + 2 and surf_c.endswith(suf):
                                cand_st = surf_c[:-len(suf)] + add_ch
                                m_try = ontology_map.get(cand_st)
                                if m_try:
                                    mapped = m_try
                                    break
                    if mapped:
                        ontology_mh[0, ti, ki, :] = 0.0
                        resolved_names = []
                        for oidx in mapped:
                            if 0 <= oidx < len(ONTOLOGY_LIST):
                                ontology_mh[0, ti, ki, oidx] = 1.0
                                resolved_names.append(ONTOLOGY_LIST[oidx])
                        if resolved_names:
                            sub["ontology_classes"] = resolved_names
                upas = [UPASARGA_TO_ID.get(u, 0) for u in (ks.get("upasargas_slp1") or [])[:3]] if ks else []
                upas += [0] * (3 - len(upas))
                upasarga_ids[0, ti, ki] = torch.tensor(upas, dtype=torch.long)
                pada_kind[0, ti, ki] = 2
                vritti_flags[0, ti, ki] = torch.tensor([
                    float(vf.get("is_avyaya", False)),
                    float(vf.get("is_kridanta", False)),
                    float(vf.get("is_taddhitanta", False)),
                    float(vf.get("is_samasta_pada", False)),
                ], dtype=torch.float32)
                linga_base[0, ti, ki] = LINGA_BASE_TO_ID.get(sub.get("pratipadika_linga", "M"), 1)
                linga_used[0, ti, ki] = LINGA_USED_TO_ID.get(sub.get("pada_linga", "M"), 1)
                vibhakti[0, ti, ki] = min(9, max(0, int(sub.get("pada_vibhakti", 1))))
                vacana[0, ti, ki] = min(4, max(0, int(sub.get("pada_vacana", 1))))
                krt_class[0, ti, ki] = KRT_CLASS_TO_ID.get(ks.get("kridanta_class", "<NA>"), 0) if ks else 0

        # Optional pre-split compound components for Samasa CKY v3/v6 decoding
        leaves = tok.get("compound_split_slp1") or []
        if len(leaves) >= 2:
            leaves = leaves[:MAX_COMPS]
            sam_b.append(0)
            sam_t.append(ti)
            c_prats, c_onts, c_flags = [], [], []
            tok_sub0 = (tok["candidates"][0].get("subanta") or {}) if tok.get("candidates") else {}
            tok_linga = tok_sub0.get("pada_linga", "")
            tok_vacana = int(tok_sub0.get("pada_vacana", 0) or 0)
            for li, lf in enumerate(leaves):
                is_final = (li == len(leaves) - 1)
                is_first = (li == 0)
                c_prats.append(p_vocab.get(f"PRAT:{lf}:1", 1))
                c_ont_ids = list(ontology_map.get(lf, []))[:2] if ontology_map else []
                c_onts.append(c_ont_ids)
                is_avy = 1.0 if lf in ("a", "an", "na", "sa", "su", "dus", "dur", "niH", "nir", "upa", "prati", "yaTA", "anu", "aDi", "ati", "ku") else 0.0
                is_krd = 1.0 if (
                    lf in ("sTa", "ga", "gata", "kAra", "kara", "ja", "da", "jYa", "vid", "pAla", "Dara", "hara", "BAj", "BUta", "kfta", "hata", "pa", "ha", "han", "BU", "kft", "Bft", "vit", "dfS", "yuj", "sAd", "mAtra")
                    or (len(lf) >= 4 and lf.endswith(("kAra", "kara", "pAla", "Dara", "hara", "hAra", "gata", "BUta", "kfta", "jYa", "sTa", "dAyin", "kArin", "cAra", "cara", "vAda", "vAha", "nASa", "prada", "Bft", "kft", "Gna", "BAj", "vida", "vit")))
                ) else 0.0
                if is_final:
                    flag4 = 0.5
                elif is_first:
                    flag4 = 1.0 if tok_vacana == 2 else (0.5 if tok_vacana == 3 else 0.0)
                else:
                    flag4 = 0.0
                lin_v = LINGA_USED_TO_ID.get(tok_linga, 1) / 4.0 if (is_final and tok_linga) else 0.25
                c_flags.append([is_avy, is_krd, 0.0, 1.0 if is_final else 0.0, flag4, lin_v])
            sam_prats.append(c_prats)
            sam_onts.append(c_onts)
            sam_flags.append(c_flags)
            sam_chars.append([encode_chars(lf) for lf in leaves])

    batch = {
        "dhatu_id": dhatu_id, "prat_id": prat_id, "ontology_mh": ontology_mh,
        "upasarga_ids": upasarga_ids, "tok_chars": tok_chars,
        "pada_kind": pada_kind, "vritti_flags": vritti_flags,
        "linga_base": linga_base, "linga_used": linga_used,
        "vibhakti": vibhakti, "vacana": vacana, "lakara": lakara,
        "padi": padi, "purusha": purusha, "karmakatva": karmakatva,
        "abhihita": abhihita, "sanadi": sanadi, "krt_class": krt_class,
        "cand_mask": cand_mask, "tok_mask": tok_mask, "register_id": register_id,
    }

    if sam_b:
        M = max(len(x) for x in sam_prats)
        S = len(sam_b)
        cp_t = torch.zeros((S, M), dtype=torch.long)
        co_t = torch.zeros((S, M, len(ONTOLOGY_LIST)), dtype=torch.float32)
        cf_t = torch.zeros((S, M, 6), dtype=torch.float32)
        cc_t = torch.zeros((S, M, MAX_CHARS), dtype=torch.long)
        cm_t = torch.zeros((S, M), dtype=torch.bool)
        for si in range(S):
            ml = len(sam_prats[si])
            cp_t[si, :ml] = torch.tensor(sam_prats[si], dtype=torch.long)
            for mi in range(ml):
                for oi in sam_onts[si][mi]:
                    if 0 <= oi < len(ONTOLOGY_LIST):
                        co_t[si, mi, oi] = 1.0
                cf_t[si, mi] = torch.tensor(sam_flags[si][mi], dtype=torch.float32)
            cc_t[si, :ml] = torch.tensor(sam_chars[si], dtype=torch.long)
            cm_t[si, :ml] = True
        batch.update({
            "samasa_batch_idx": torch.tensor(sam_b, dtype=torch.long),
            "samasa_tok_idx": torch.tensor(sam_t, dtype=torch.long),
            "samasa_comp_prat": cp_t,
            "samasa_comp_ont": co_t,
            "samasa_comp_flags": cf_t,
            "samasa_comp_chars": cc_t,
            "samasa_comp_mask": cm_t,
        })
    return batch


class PaniniGraphPipeline:
    """Unified inference pipeline supporting ONNXRuntime (INT8/FP32) and PyTorch (FP16/FP32)."""

    def __init__(
        self,
        bundle_dir: Path,
        backend: str = "onnx_int8",
        device: str = "cpu",
        use_cle: bool = True,
    ):
        self.bundle_dir = Path(bundle_dir)
        self.backend = backend
        self.device = torch.device(device)
        self.d_vocab = json.loads((self.bundle_dir / "dhatu_vocab.json").read_text(encoding="utf-8"))
        self.p_vocab = json.loads((self.bundle_dir / "prat_vocab.json").read_text(encoding="utf-8"))
        ont_p = self.bundle_dir / "amarakosha_ontology.json"
        self.ontology_map = json.loads(ont_p.read_text(encoding="utf-8")) if ont_p.exists() else {}
        manifest_p = self.bundle_dir / "export_manifest.json"
        self.manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
        temps = self.manifest.get("temperatures", {"unary": 1.0, "c3": 0.08, "rel": 1.05, "samasa": 1.05})

        self.model = None
        self.ort_session = None
        self.ort_samasa_session = None
        self._onnx_out_names = ONNX_OUTPUT_NAMES

        if backend in ("onnx_int8", "onnx_web_int8", "onnx_fp32"):
            import onnxruntime as ort
            fname_map = {
                "onnx_int8": ("paninigraph_70m_int8.onnx", "paninigraph_70m_samasa_int8.onnx"),
                "onnx_web_int8": ("paninigraph_70m_web_int8.onnx", "paninigraph_70m_samasa_web_int8.onnx"),
                "onnx_fp32": ("paninigraph_70m_fp32.onnx", "paninigraph_70m_samasa_fp32.onnx"),
            }
            fname, sam_fname = fname_map[backend]
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"]
            self.ort_session = ort.InferenceSession(str(self.bundle_dir / fname), providers=providers)
            sess_outs = {o.name for o in self.ort_session.get_outputs()}
            self._onnx_out_names = ONNX_OUTPUT_NAMES if "z_tokens" in sess_outs else ONNX_OUTPUT_NAMES_V3
            sam_path = self.bundle_dir / sam_fname
            if sam_path.exists() and "z_tokens" in sess_outs:
                self.ort_samasa_session = ort.InferenceSession(str(sam_path), providers=providers)
            # Note: ONNX wrapper already divides unary_logits by temp_unary and rel_logits by temp_rel
            self.decoder = PaninianConstraintDecoder(
                temp_unary=1.0,
                temp_c3=temps.get("c3", 0.08) / max(0.05, temps.get("unary", 1.0)),
                temp_rel=1.0,
                temp_samasa=temps.get("samasa", 1.05),
                use_cle=use_cle,
            )
        elif backend in ("pytorch_fp16", "pytorch_fp32"):
            if backend == "pytorch_fp16":
                ck = torch.load(self.bundle_dir / "paninigraph_70m_fp16.pt", map_location="cpu", weights_only=False)
                sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model_fp16"].items()}
            else:
                p32 = self.bundle_dir / "paninigraph_70m_fp32.pt"
                if not p32.exists():
                    p32 = self.bundle_dir / "checkpoint_best.pt"
                ck = torch.load(p32, map_location="cpu", weights_only=False)
                sd = ck["model"]
            if "arch_version" in ck:
                arch_v = ck["arch_version"]
            elif "e_prat_proj.weight" in sd:
                arch_v = "v6"
            elif "pair_arc_bias.weight" in sd:
                arch_v = "v5" if sd["pair_arc_bias.weight"].shape[-1] >= 16 else "v4"
            elif "token_norm.weight" in sd:
                arch_v = "v3"
            else:
                arch_v = "v2"
            mrp = (sd["rel_pos_bias.weight"].shape[0] - 1) // 2 if "rel_pos_bias.weight" in sd else (32 if arch_v in ("v5", "v6") else 24)
            np_v = int(sd["e_prat.weight"].shape[0]) if "e_prat.weight" in sd else len(self.p_vocab)
            self.model = PaniniGraph70M(num_dhatus=2500, num_prats=np_v, arch_version=arch_v, max_rel_pos=mrp)
            self.model.load_state_dict(sd)
            self.model.to(self.device).eval()
            self.decoder = PaninianConstraintDecoder(
                temp_unary=float(self.model.temp_unary.item()),
                temp_c3=float(self.model.temp_c3.item()),
                temp_rel=float(self.model.temp_rel.item()),
                temp_samasa=float(self.model.temp_samasa.item()),
                use_cle=use_cle,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    @classmethod
    def from_local(cls, bundle_dir: str, backend: str = "onnx_int8", device: str = "cpu", use_cle: bool = True):
        return cls(Path(bundle_dir), backend=backend, device=device, use_cle=use_cle)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "CodeIsAbstract/PaniniGraph-70M",
        backend: str = "onnx_int8",
        device: str = "cpu",
        use_cle: bool = True,
        revision: Optional[str] = None,
    ):
        from huggingface_hub import hf_hub_download

        weight_map = {
            "onnx_int8": ["paninigraph_70m_int8.onnx", "paninigraph_70m_samasa_int8.onnx"],
            "onnx_web_int8": ["paninigraph_70m_web_int8.onnx", "paninigraph_70m_samasa_web_int8.onnx"],
            "onnx_fp32": ["paninigraph_70m_fp32.onnx", "paninigraph_70m_samasa_fp32.onnx"],
            "pytorch_fp16": ["paninigraph_70m_fp16.pt"],
            "pytorch_fp32": ["paninigraph_70m_fp32.pt"],
        }
        if backend not in weight_map:
            raise ValueError(f"Unsupported backend: {backend}")
        files = weight_map[backend] + ["dhatu_vocab.json", "prat_vocab.json", "export_manifest.json", "amarakosha_ontology.json"]
        local_paths = []
        for fn in files:
            try:
                local_paths.append(Path(hf_hub_download(repo_id=repo_id, filename=fn, revision=revision)))
            except Exception:
                if "samasa" not in fn and "amarakosha_ontology" not in fn:
                    raise
        return cls(local_paths[0].parent, backend=backend, device=device, use_cle=use_cle)

    def parse_record(self, rec: dict) -> dict:
        """Runs neural scoring + deterministic Paninian Constraint Decoding on a Vakya JSON record."""
        batch = featurize_vakya_record(rec, self.d_vocab, self.p_vocab, self.ontology_map)

        if self.ort_session is not None:
            feed = {name: batch[name].numpy() for name in ONNX_INPUT_NAMES}
            outs = self.ort_session.run(self._onnx_out_names, feed)
            u_np, ah_np, ad_np, r_np, adh_np = outs[:5]
            u_log = torch.from_numpy(u_np[0])
            ah_log = torch.from_numpy(ah_np[0])
            ad_log = torch.from_numpy(ad_np[0])
            r_log = torch.from_numpy(r_np[0])
            adh_log = torch.from_numpy(adh_np[0])
            sm_map, sc_map = {}, {}
            if self.ort_samasa_session is not None and len(outs) >= 6 and "samasa_comp_prat" in batch and batch["samasa_comp_prat"].size(0) > 0:
                z_np = outs[5]
                s_feed = {
                    "z_tokens": z_np,
                    "tok_mask": batch["tok_mask"].numpy(),
                    "samasa_batch_idx": batch["samasa_batch_idx"].numpy(),
                    "samasa_tok_idx": batch["samasa_tok_idx"].numpy(),
                    "samasa_comp_prat": batch["samasa_comp_prat"].numpy(),
                    "samasa_comp_ont": batch["samasa_comp_ont"].numpy(),
                    "samasa_comp_flags": batch["samasa_comp_flags"].numpy(),
                    "samasa_comp_chars": batch["samasa_comp_chars"].numpy(),
                    "samasa_comp_mask": batch["samasa_comp_mask"].numpy(),
                }
                sm_np, sc_np, _ = self.ort_samasa_session.run(SAMASA_ONNX_OUTPUT_NAMES, s_feed)
                for si, ti in enumerate(batch["samasa_tok_idx"].tolist()):
                    sm_map[ti] = torch.from_numpy(sm_np[si])
                    sc_map[ti] = torch.from_numpy(sc_np[si])
        else:
            bd = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                out = self.model(bd)
            u_log = out["unary_logits"][0].cpu()
            ah_log = out["arc_head_logits"][0].cpu()
            ad_log = out["arc_logits"][0].cpu()
            r_log = out["rel_logits"][0].cpu()
            adh_log = out["adhyahara_logits"][0].cpu()
            sm_map, sc_map = {}, {}
            if "samasa_macro_logits" in out and out["samasa_macro_logits"].size(0) > 0:
                st = batch["samasa_tok_idx"].tolist()
                sml = out["samasa_macro_logits"].cpu()
                scl = out["samasa_case_logits"].cpu()
                for si, ti in enumerate(st):
                    sm_map[ti] = sml[si]
                    sc_map[ti] = scl[si]

        dec = self.decoder.decode_sentence(rec, u_log, ah_log, ad_log, r_log, sm_map, sc_map)
        adh_ids = adh_log.argmax(dim=-1).tolist()
        adh_list = [
            {"token_index": i, "surface_slp1": rec["tokens"][i]["surface_slp1"], "slot": ADHYAHARA_LIST[aid]}
            for i, aid in enumerate(adh_ids[:len(rec["tokens"])]) if aid > 0
        ]
        # Deterministic Paninian Adhyahara (SUTRA:1.4.105 DROPPED_KARTA & GAP-V5-B Karmani DROPPED_KARMA)
        adh_seen = {(a["token_index"], a["slot"]) for a in adh_list}
        karta_srcs = {e["src"] for e in dec["edges"] if e["label"] in ("KARTA", "PRAYOJAKA_KARTA")}
        karma_srcs = {e["src"] for e in dec["edges"] if e["label"] in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")}
        for i, tok in enumerate(rec["tokens"]):
            c = tok["candidates"][dec["selected_cand_indices"][i]]
            if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
                tin = c["tinanta"]
                if tin["abhihita_slot"] == "KARTA" and tin["purusha"] in (2, 3) and i not in karta_srcs:
                    if (i, "DROPPED_KARTA") not in adh_seen:
                        pron = {
                            (3, 1): "aham", (3, 2): "AvAm", (3, 3): "vayam",
                            (2, 1): "tvam", (2, 2): "yuvAm", (2, 3): "yUyam",
                        }.get((tin["purusha"], tin["vacana"]), "aham/tvam")
                        adh_list.append({
                            "token_index": i,
                            "surface_slp1": tok["surface_slp1"],
                            "slot": "DROPPED_KARTA",
                            "implied_slp1": pron,
                            "sutra_id": "SUTRA:1.4.105",
                        })
                elif tin["abhihita_slot"] == "KARMA" and tin.get("karmakatva") != "AKARMAKA" and i not in karma_srcs:
                    if (i, "DROPPED_KARMA") not in adh_seen:
                        pron = {1: "tat", 2: "te", 3: "tAni"}.get(int(tin.get("vacana", 1)), "tat")
                        adh_list.append({
                            "token_index": i,
                            "surface_slp1": tok["surface_slp1"],
                            "slot": "DROPPED_KARMA",
                            "implied_slp1": pron,
                            "sutra_id": "SUTRA:2.3.1",
                        })
        dec["adhyahara_predictions"] = adh_list
        # Attach human-readable SLP1 surfaces to predicted edges
        toks = rec["tokens"]
        for e in dec["edges"]:
            e["src_surface_slp1"] = toks[e["src"]]["surface_slp1"]
            e["dst_surface_slp1"] = toks[e["dst"]]["surface_slp1"]
        return dec


def main():
    ap = argparse.ArgumentParser(description="Run PaniniGraph-70M v3 inference on Vakya JSONL records.")
    ap.add_argument("--bundle-dir", type=str, required=True, help="Local export directory containing ONNX/PT + vocabs")
    ap.add_argument("--input-jsonl", type=str, required=True, help="Input Vakya JSONL file")
    ap.add_argument("--backend", type=str, default="onnx_int8", choices=["onnx_int8", "onnx_web_int8", "onnx_fp32", "pytorch_fp16", "pytorch_fp32"])
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    pipe = PaniniGraphPipeline.from_local(args.bundle_dir, backend=args.backend, device=args.device)
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= args.limit:
                break
            rec = json.loads(line)
            res = pipe.parse_record(rec)
            sent = " ".join(t["surface_slp1"] for t in rec["tokens"])
            print(f"\n[{idx+1}] {rec['meta']['sample_id']}: {sent}")
            print(f"    INV_VIOL={res['panini_invariant_violated']} | selected_cands={res['selected_cand_indices']}")
            for e in res["edges"]:
                print(f"    EDGE: {e['src_surface_slp1']} --[{e['label']}]--> {e['dst_surface_slp1']} (arc={e['arc_prob']}, rel={e['rel_prob']})")
            if res["samasa"]:
                print(f"    SAMASA: {res['samasa']}")
            if res["ambiguity_chips"]:
                print(f"    AMBIGUITY_CHIPS (Class-III/close): {res['ambiguity_chips']}")


if __name__ == "__main__":
    main()
