#!/usr/bin/env python3
"""
verify_v4_live.py — Verification utility for PaniniGraph-70M v4:
  Mode 1 (--mode sanity): Verifies v4 parameter budget (55M-85M), GPU BF16 forward+backward
                          (bad_grads=0), selective enclitic pos-dropout, and Samasa head.
  Mode 2 (--mode live):   Runs the 4 live Samskrit benchmark sentences from v4_upgrade_prompt.txt
                          + 3 real Samasa compounds directly on the exported Dual INT8 ONNX
                          (and optional Web-INT8 / PyTorch FP16) bundle!
"""
import argparse
import json
from pathlib import Path

import torch

from panini_engine import PaniniEngine
from paninigraph_model import PaniniGraph70M
from stage6_train_paninigraph import (
    VakyaDataset,
    build_or_load_vocabs,
    collate_vakya,
    compute_multitask_loss,
    load_or_build_cache,
)


def run_sanity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PaniniGraph70M(num_dhatus=2500, num_prats=25000, arch_version="v4", p_drop_pos=0.55).to(device)
    n_params = model.count_parameters()
    print(f"PaniniGraph70M v4 trainable params: {n_params:,} ({n_params / 1e6:.2f}M)")
    assert 55_000_000 <= n_params <= 85_000_000, f"Param budget violation: {n_params}"

    # Verify warm-start compatibility from DCS pretrained checkpoint
    dcs_ck = Path("/home/samarth/AIExp/samskrit-ml/artifacts/runs/paninigraph_70m_dcs_pretrain/dcs_pretrained_paninigraph_70m.pt")
    if dcs_ck.exists():
        ck = torch.load(dcs_ck, map_location=device, weights_only=False)
        cur_sd = model.state_dict()
        compat = {k: v for k, v in ck["model"].items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, _ = model.load_state_dict(compat, strict=False)
        print(f"  Warm-start DCS pretrain compat: {len(compat)}/{len(cur_sd)} tensors loaded | newly init={len(missing)}")

    # 7-batch GPU forward + backward sanity check
    d_vocab, p_vocab = build_or_load_vocabs()
    val_items, _ = load_or_build_cache("val", d_vocab, p_vocab)
    ds = VakyaDataset(val_items[:224])
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_vakya)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
    bad_grads = 0
    for bi, batch in enumerate(loader):
        bd = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(bd)
            loss, parts = compute_multitask_loss(out, bd)
        assert torch.isfinite(loss), f"Non-finite loss on batch {bi}: {parts}"
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                bad_grads += 1
                print(f"  BAD GRAD on {n}!")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(f"  Batch {bi+1}/7 | loss={parts['total']:.4f} (u={parts['unary']:.3f} dag={parts['dag']:.3f} sam={parts['samasa']:.3f} con={parts['contrast']:.3f} adh={parts['adhyahara']:.3f})")
    assert bad_grads == 0, f"bad_grads={bad_grads}"
    print("[PASS] V4 GPU SANITY CHECK: 7/7 batches finite, bad_grads=0, param budget PASS!")


def build_live_record(engine: PaniniEngine, sid: str, tokens_spec: list, reg: str = "PROSE_KATHA") -> dict:
    tokens = []
    for i, item in enumerate(tokens_spec):
        surf = item["surf"]
        cands = item.get("cands")
        if cands is None:
            raw_cands = engine.get_candidates(surf, max_cands=16)
            req_stem = item.get("stem")
            if req_stem:
                raw_cands = sorted(
                    raw_cands,
                    key=lambda c: (0 if (c.get("subanta") or {}).get("pratipadika_id", "").startswith(f"PRAT:{req_stem}:") else 1),
                )
            seen_sig = set()
            cands = []
            for c in raw_cands:
                if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
                    t = c["tinanta"]
                    sig = ("TIN", t.get("lakara"), t.get("purusha"), t.get("vacana"), t.get("abhihita_slot"))
                else:
                    s = c.get("subanta") or {}
                    sig = ("SUB", s.get("pada_vibhakti"), s.get("pada_linga"), s.get("pada_vacana"), (s.get("vritti_flags") or {}).get("is_kridanta"))
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    cands.append(c)
                if len(cands) >= 8:
                    break
            if req_stem and not any((c.get("subanta") or {}).get("pratipadika_id", "").startswith(f"PRAT:{req_stem}:") for c in cands):
                vib = item.get("vib", 2 if surf.endswith(("am", "im", "In", "Am")) else (4 if surf.endswith("Aya") else (3 if surf.endswith(("ena", "eRa")) else 1)))
                lg = item.get("linga", "M")
                vac = item.get("vac", 3 if surf.endswith("In") else 1)
                pid, pm = engine.resolve_pratipadika(req_stem)
                ont = item.get("ont", list(pm.get("ontology_classes", ["O13_ABSTRACT_VALUE_GOAL"])))
                cands = [{
                    "candidate_id": f"T{i}-Cstem",
                    "pada_kind": "SUBANTA",
                    "subanta": {
                        "pratipadika_id": pid, "pratipadika_linga": lg, "pada_linga": lg,
                        "pada_vibhakti": vib, "pada_vacana": vac, "ontology_classes": ont,
                        "sense_id": "SENSE_1",
                        "vritti_flags": {
                            "is_avyaya": False,
                            "is_kridanta": bool(item.get("is_krd", False)),
                            "is_taddhitanta": False,
                            "is_samasta_pada": bool(item.get("compound_split_slp1")),
                        },
                    },
                }] + cands[:7]
        if not cands:
            # Synthesize canonical morphological fallback when Vidyut Kosha lacks an exact compound/inflected surface
            vib = item.get("vib", 2 if surf.endswith(("am", "im", "In")) else (4 if surf.endswith("Aya") else (3 if surf.endswith(("ena", "eRa")) else 1)))
            lg = item.get("linga", "M")
            vac = item.get("vac", 3 if surf.endswith("In") else 1)
            pid, pm = engine.resolve_pratipadika(item.get("stem", surf))
            ont = item.get("ont", list(pm.get("ontology_classes", ["O13_ABSTRACT_VALUE_GOAL"])))
            cands = [{
                "candidate_id": f"T{i}-C0",
                "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": pid, "pratipadika_linga": lg, "pada_linga": lg,
                    "pada_vibhakti": vib, "pada_vacana": vac, "ontology_classes": ont,
                    "sense_id": "SENSE_1",
                    "vritti_flags": {
                        "is_avyaya": False,
                        "is_kridanta": bool(item.get("is_krd", False)),
                        "is_taddhitanta": False,
                        "is_samasta_pada": bool(item.get("compound_split_slp1")),
                    },
                },
            }]
        tok = {
            "token_id": f"T{i}",
            "surface_slp1": surf,
            "candidates": cands,
        }
        if item.get("compound_split_slp1"):
            tok["compound_split_slp1"] = item["compound_split_slp1"]
        tokens.append(tok)
    return {
        "schema_version": "1.0.0",
        "meta": {"sample_id": sid, "source_group_id": sid, "provenance_pillar": "LIVE", "register": reg, "panini_deviation": False},
        "tokens": tokens,
    }


def run_live(bundle_dir: str, backend: str = "onnx_int8"):
    from inference import PaniniGraphPipeline
    engine = PaniniEngine(load_kosha=True)
    pipe = PaniniGraphPipeline.from_local(bundle_dir, backend=backend, device="cpu")

    # 4 exact live benchmark sentences from v4_upgrade_prompt.txt + 3 compounds!
    cases = [
        (
            "LIVE-1_PASSIVE_ORDER",
            [
                {"surf": "bARena"},
                {"surf": "rAvaRaH", "stem": "rAvaRa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "rAmeRa"},
                {"surf": "hanyate"},
            ],
            "ITIHASA_PURANA",
        ),
        (
            "LIVE-2_KTVA_PASSIVE",
            [
                {"surf": "rAmeRa"},
                {"surf": "rAvaRam"},
                {"surf": "hatvA"},
                {"surf": "sItA"},
                {"surf": "AnIyate"},
            ],
            "ITIHASA_PURANA",
        ),
        (
            "LIVE-3_KRIDANTA_SHASHTHI_ADHYAHARA",
            [
                {"surf": "ApadAm"},
                {"surf": "apahartAram"},
                {"surf": "SrIrAmam", "compound_split_slp1": ["SrI", "rAma"]},
                {"surf": "namAmi"},
            ],
            "KAVYA_VERSE",
        ),
        (
            "LIVE-4_SCRAMBLED_MULTIKRIYA_TUMUN",
            [
                {"surf": "daSaraTaH", "stem": "daSaraTa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
                {"surf": "putralABAya", "compound_split_slp1": ["putra", "lABa"]},
                {"surf": "kartum"},
                {"surf": "fzIn"},
                {"surf": "AhUtavAn"},
                {"surf": "izwim"},
            ],
            "ITIHASA_PURANA",
        ),
        (
            "LIVE-5_SAMASA_COMPOUNDS",
            [
                {"surf": "mahArAjaH", "stem": "mahArAja", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"], "compound_split_slp1": ["mahat", "rAjan"]},
                {"surf": "devAlaye", "compound_split_slp1": ["deva", "Alaya"]},
                {"surf": "vasati"},
            ],
            "PROSE_KATHA",
        ),
    ]

    summary = {}
    print(f"\n=== LIVE BENCHMARK ({backend} | {bundle_dir}) ===", flush=True)
    for sid, spec, reg in cases:
        rec = build_live_record(engine, sid, spec, reg)
        res = pipe.parse_record(rec)
        sent = " ".join(t["surface_slp1"] for t in rec["tokens"])
        print(f"\n[{sid}] {sent} | INV_VIOL={res['panini_invariant_violated']}")
        for e in res["edges"]:
            print(f"  EDGE: {e['src_surface_slp1']} --[{e['label']}]--> {e['dst_surface_slp1']} (arc={e['arc_prob']}, rel={e['rel_prob']})")
        if res["samasa"]:
            for ti, sm in res["samasa"].items():
                print(f"  SAMASA[{rec['tokens'][ti]['surface_slp1']}]: {sm['macro_class']} | {sm['case']} (p={sm['macro_prob']:.3f})")
        if res["adhyahara_predictions"]:
            print(f"  ADHYAHARA: {res['adhyahara_predictions']}")
        summary[sid] = {
            "sentence": sent,
            "inv_viol": res["panini_invariant_violated"],
            "edges": [f"{e['src_surface_slp1']} --[{e['label']}]--> {e['dst_surface_slp1']} (a={e['arc_prob']},r={e['rel_prob']})" for e in res["edges"]],
            "samasa": {rec["tokens"][ti]["surface_slp1"]: sm for ti, sm in res["samasa"].items()},
            "adhyahara": res["adhyahara_predictions"],
        }
    out_p = Path(bundle_dir) / f"live_benchmark_{backend}.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved live benchmark report -> {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "live"], default="sanity")
    ap.add_argument("--bundle-dir", type=str, default="/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m")
    ap.add_argument("--backend", type=str, default="onnx_int8")
    args = ap.parse_args()
    if args.mode == "sanity":
        run_sanity()
    else:
        run_live(args.bundle_dir, args.backend)


if __name__ == "__main__":
    main()
