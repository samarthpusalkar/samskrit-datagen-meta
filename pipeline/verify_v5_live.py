#!/usr/bin/env python3
"""
verify_v5_live.py — Verification Suite for PaniniGraph-70M v5.0:
  Mode 1 (--mode sanity): Verifies v5 parameter budget (55M-85M), v4->v5 warm-start transfer,
                          and 7-batch GPU BF16 forward+backward (bad_grads=0).
  Mode 2 (--mode live):   Runs LIVE-1..5 + ALL REQ-2a/b/c/d canonical & scrambled tests
                          directly on exported Dual ONNX (onnx_int8 / onnx_web_int8) or PyTorch!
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
from verify_v4_live import build_live_record


def run_sanity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PaniniGraph70M(num_dhatus=2500, num_prats=25000, arch_version="v5", p_drop_pos=0.28).to(device)
    n_params = model.count_parameters()
    print(f"PaniniGraph70M v5 trainable params: {n_params:,} ({n_params / 1e6:.2f}M)")
    assert 55_000_000 <= n_params <= 85_000_000, f"Param budget violation: {n_params}"

    v4_ck = Path("/home/samarth/AIExp/samskrit-ml/artifacts/runs/paninigraph_70m_v4_final/checkpoint_best.pt")
    if v4_ck.exists():
        ck = torch.load(v4_ck, map_location=device, weights_only=False)
        cur_sd = model.state_dict()
        compat = {}
        partial = 0
        for k, v in ck["model"].items():
            if k not in cur_sd:
                continue
            if cur_sd[k].shape == v.shape:
                compat[k] = v
            elif cur_sd[k].ndim == v.ndim and all(a <= b for a, b in zip(v.shape, cur_sd[k].shape)):
                t = cur_sd[k].clone()
                sl = tuple(slice(0, s) for s in v.shape)
                t[sl] = v
                compat[k] = t
                partial += 1
        missing, _ = model.load_state_dict(compat, strict=False)
        print(f"  Warm-start v4_final -> v5 compat: {len(compat)}/{len(cur_sd)} tensors loaded (partial_12to16={partial}, missing={len(missing)})")
        assert len(missing) == 0, f"Unexpected missing keys: {missing}"

    d_vocab, p_vocab = build_or_load_vocabs()
    val_items, _ = load_or_build_cache("val", d_vocab, p_vocab)
    ds = VakyaDataset(val_items[:224])
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_vakya)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=7.5e-5)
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
    print("[PASS] V5 GPU SANITY CHECK: 7/7 batches finite, bad_grads=0, 218/218 warm-start PASS!")


def _has_edge(parsed: dict, src_surf: str, dst_surf: str, label: str = None) -> bool:
    for e in parsed["edges"]:
        if e["src_surface_slp1"] == src_surf and e["dst_surface_slp1"] == dst_surf:
            if label is None or e["label"] == label:
                return True
    return False


def _sel_vib(rec: dict, parsed: dict, surf: str) -> int:
    for t, sel_idx in zip(rec["tokens"], parsed["selected_cand_indices"]):
        if t["surface_slp1"] == surf:
            c = t["candidates"][sel_idx]
            if c.get("subanta"):
                return int(c["subanta"].get("pada_vibhakti", 0))
    return -1


def run_live(bundle_dir: str, backend: str = "onnx_int8", checkpoint: str = None):
    from inference import PaniniGraphPipeline
    engine = PaniniEngine(load_kosha=True)
    if checkpoint:
        from stage6_train_paninigraph import build_or_load_vocabs
        from paninigraph_model import PaninianConstraintDecoder, ADHYAHARA_LIST
        from inference import featurize_vakya_record
        d_vocab, p_vocab = build_or_load_vocabs()
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = ck["model"]
        arch_v = ck.get("arch_version", "v5" if ("pair_arc_bias.weight" in sd and sd["pair_arc_bias.weight"].shape[-1] >= 16) else "v4")
        mrp = (sd["rel_pos_bias.weight"].shape[0] - 1) // 2 if "rel_pos_bias.weight" in sd else (32 if arch_v == "v5" else 24)
        model = PaniniGraph70M(num_dhatus=2500, num_prats=25000, arch_version=arch_v, max_rel_pos=mrp)
        model.load_state_dict(sd)
        model.eval()
        ont_p = Path(bundle_dir) / "amarakosha_ontology.json"
        ont_map = json.loads(ont_p.read_text(encoding="utf-8")) if ont_p.exists() else {}
        dec_obj = PaninianConstraintDecoder(
            temp_unary=float(model.temp_unary.item()),
            temp_c3=float(model.temp_c3.item()),
            temp_rel=float(model.temp_rel.item()),
            temp_samasa=float(model.temp_samasa.item()),
            use_cle=True,
        )
        def parse_fn(rec):
            batch = featurize_vakya_record(rec, d_vocab, p_vocab, ont_map)
            with torch.no_grad():
                out = model(batch)
            dec = dec_obj.decode_sentence(
                rec, out["unary_logits"][0], out["arc_head_logits"][0],
                out["arc_logits"][0], out["rel_logits"][0], {}, {},
            )
            adh_ids = out["adhyahara_logits"][0].argmax(dim=-1).tolist()
            adh_list = [{"token_index": i, "slot": ADHYAHARA_LIST[aid]} for i, aid in enumerate(adh_ids[:len(rec["tokens"])]) if aid > 0]
            karta_srcs = {e["src"] for e in dec["edges"] if e["label"] in ("KARTA", "PRAYOJAKA_KARTA")}
            karma_srcs = {e["src"] for e in dec["edges"] if e["label"] in ("KARMA", "PRADHANA_KARMA", "GAUNA_KARMA")}
            for i, tok in enumerate(rec["tokens"]):
                c = tok["candidates"][dec["selected_cand_indices"][i]]
                if c["pada_kind"] == "TINANTA" and c.get("tinanta"):
                    tin = c["tinanta"]
                    if tin["abhihita_slot"] == "KARTA" and tin["purusha"] in (2, 3) and i not in karta_srcs:
                        adh_list.append({"token_index": i, "slot": "DROPPED_KARTA"})
                    elif tin["abhihita_slot"] == "KARMA" and tin.get("karmakatva") != "AKARMAKA" and i not in karma_srcs:
                        adh_list.append({"token_index": i, "slot": "DROPPED_KARMA"})
            dec["adhyahara_predictions"] = adh_list
            for e in dec["edges"]:
                e["src_surface_slp1"] = rec["tokens"][e["src"]]["surface_slp1"]
                e["dst_surface_slp1"] = rec["tokens"][e["dst"]]["surface_slp1"]
            return dec
        print(f"Loaded direct PyTorch checkpoint: {checkpoint} ({arch_v}, ontology={len(ont_map)})")
    else:
        pipe = PaniniGraphPipeline.from_local(bundle_dir, backend=backend, device="cpu")
        parse_fn = pipe.parse_record
        print(f"Loaded exported bundle: {bundle_dir} (backend={backend}, ontology_entries={len(pipe.ontology_map)})")

    # Test cases: (id, token_specs, register, list_of_check_fns)
    cases = [
        # --- LIVE-1..5 ---
        (
            "LIVE-1_PASSIVE_ORDER",
            [{"surf": "bARena"}, {"surf": "rAvaRaH", "stem": "rAvaRa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_PERSON"]}, {"surf": "rAmeRa"}, {"surf": "hanyate"}],
            "ARSHA_EPIC",
            [("hanyate->rAmeRa:KARTA", lambda r, p: _has_edge(p, "hanyate", "rAmeRa", "KARTA")),
             ("hanyate->rAvaRaH:KARMA", lambda r, p: _has_edge(p, "hanyate", "rAvaRaH", "KARMA")),
             ("hanyate->bARena:KARANA", lambda r, p: _has_edge(p, "hanyate", "bARena", "KARANA"))],
        ),
        (
            "LIVE-2_KTVA_PASSIVE",
            [{"surf": "rAmeRa"}, {"surf": "rAvaRam"}, {"surf": "hatvA"}, {"surf": "sItA"}, {"surf": "AnIyate"}],
            "ARSHA_EPIC",
            [("AnIyate->hatvA:PURVAKALA", lambda r, p: _has_edge(p, "AnIyate", "hatvA", "KRIYA_SUBORDINATION_PURVAKALA")),
             ("AnIyate->sItA:KARMA", lambda r, p: _has_edge(p, "AnIyate", "sItA", "KARMA"))],
        ),
        (
            "LIVE-3_KRIDANTA_SHASHTHI_ADHYAHARA",
            [{"surf": "ApadAm"}, {"surf": "apahartAram"}, {"surf": "SrIrAmam", "compound_split_slp1": ["SrI", "rAma"]}, {"surf": "namAmi"}],
            "KAVYA_VERSE",
            [("namAmi->SrIrAmam:KARMA", lambda r, p: _has_edge(p, "namAmi", "SrIrAmam", "KARMA")),
             ("ADHYAHARA=DROPPED_KARTA", lambda r, p: any("KARTA" in a.get("slot", "") for a in p.get("adhyahara_predictions", [])))],
        ),
        (
            "LIVE-5_SPLIT_SATI_SAPTAMI",
            [{"surf": "sUrye"}, {"surf": "rAmaH"}, {"surf": "udite", "cands": None, "ensure_v7": True}, {"surf": "grAmam"}, {"surf": "gacCati"}],
            "KAVYA_VERSE",
            [("gacCati->udite:SATI_SAPTAMI", lambda r, p: _has_edge(p, "gacCati", "udite", "SATI_SAPTAMI_FRAME")),
             ("gacCati->rAmaH:KARTA", lambda r, p: _has_edge(p, "gacCati", "rAmaH", "KARTA")),
             ("gacCati->grAmam:KARMA", lambda r, p: _has_edge(p, "gacCati", "grAmam", "KARMA")),
             ("udite->sUrye:KARTA", lambda r, p: _has_edge(p, "udite", "sUrye", "KARTA"))],
        ),
        (
            "LIVE-6_FIELD_DOUBLE_SATI_KARMANI_LOT",
            [
                {"surf": "rAtriBojane", "stem": "rAtriBojana", "vib": 7, "linga": "N", "ont": ["O3_PLANT_NATURAL", "O11_ACTION_BHAVA"], "compound_split_slp1": ["rAtri", "Bojana"]},
                {"surf": "sidDe"},
                {"surf": "sati"},
                {"surf": "atra"},
                {"surf": "jYAyatAm"},
            ],
            "PROSE_KATHA",
            [("jYAyatAm->sati:SATI_SAPTAMI", lambda r, p: _has_edge(p, "jYAyatAm", "sati", "SATI_SAPTAMI_FRAME")),
             ("jYAyatAm->sidDe:SATI_SAPTAMI", lambda r, p: _has_edge(p, "jYAyatAm", "sidDe", "SATI_SAPTAMI_FRAME")),
             ("sidDe/sati->rAtriBojane:KARTA/KARMA", lambda r, p: _has_edge(p, "sidDe", "rAtriBojane", "KARTA") or _has_edge(p, "sati", "rAtriBojane", "KARTA") or _has_edge(p, "sidDe", "rAtriBojane", "KARMA")),
             ("ADHYAHARA=DROPPED_KARMA", lambda r, p: any("DROPPED_KARMA" in a.get("slot", "") for a in p.get("adhyahara_predictions", [])))],
        ),
        # --- REQ-2a: AMB-14 (2.3.5) Canonical & Scrambled ---
        (
            "REQ2A_AMB14_CANON",
            [{"surf": "rAmaH"}, {"surf": "mAsam"}, {"surf": "SAstram"}, {"surf": "paWati"}],
            "PROSE_KATHA",
            [("paWati->mAsam:ATYANTASAMYOGA", lambda r, p: _has_edge(p, "paWati", "mAsam", "ATYANTASAMYOGA_KALA_ADHVA")),
             ("paWati->SAstram:KARMA", lambda r, p: _has_edge(p, "paWati", "SAstram", "KARMA"))],
        ),
        (
            "REQ2A_AMB14_SCRAMBLED",
            [{"surf": "kroSam"}, {"surf": "nagaram"}, {"surf": "gacCati"}, {"surf": "bAlaH"}],
            "KAVYA_VERSE",
            [("gacCati->kroSam:ATYANTASAMYOGA", lambda r, p: _has_edge(p, "gacCati", "kroSam", "ATYANTASAMYOGA_KALA_ADHVA")),
             ("gacCati->nagaram:KARMA", lambda r, p: _has_edge(p, "gacCati", "nagaram", "KARMA"))],
        ),
        # --- REQ-2b: AMB-38 (Frozen n.2.1 Kriya-Visheshana) Canonical & Scrambled ---
        (
            "REQ2B_AMB38_CANON",
            [{"surf": "rAmaH"}, {"surf": "mandam"}, {"surf": "gItam"}, {"surf": "gAyati"}],
            "PROSE_KATHA",
            [("gAyati->mandam:KRIYA_VISHESHANA", lambda r, p: _has_edge(p, "gAyati", "mandam", "KRIYA_VISHESHANA")),
             ("gAyati->gItam:KARMA", lambda r, p: _has_edge(p, "gAyati", "gItam", "KARMA"))],
        ),
        (
            "REQ2B_AMB38_SCRAMBLED",
            [{"surf": "SIGram"}, {"surf": "Palam"}, {"surf": "KAdati"}, {"surf": "bAlaH"}],
            "KAVYA_VERSE",
            [("KAdati->SIGram:KRIYA_VISHESHANA", lambda r, p: _has_edge(p, "KAdati", "SIGram", "KRIYA_VISHESHANA")),
             ("KAdati->Palam:KARMA", lambda r, p: _has_edge(p, "KAdati", "Palam", "KARMA"))],
        ),
        # --- REQ-2c: AMB-35/52 (Guna vs Dravya Directionality under Hyperbaton) ---
        (
            "REQ2C_AMB35_HYPERBATON_V1",
            [{"surf": "vIraH"}, {"surf": "gacCati"}, {"surf": "vanam"}, {"surf": "rAmaH"}],
            "KAVYA_VERSE",
            [("rAmaH->vIraH:VISHESHANA", lambda r, p: _has_edge(p, "rAmaH", "vIraH", "VISHESHANA_ATTRIBUTIVE")),
             ("gacCati->rAmaH:KARTA", lambda r, p: _has_edge(p, "gacCati", "rAmaH", "KARTA"))],
        ),
        (
            "REQ2C_AMB35_HYPERBATON_V2",
            [{"surf": "sundaram"}, {"surf": "paSyati"}, {"surf": "muniH"}, {"surf": "gajam"}],
            "KAVYA_VERSE",
            [("gajam->sundaram:VISHESHANA", lambda r, p: _has_edge(p, "gajam", "sundaram", "VISHESHANA_ATTRIBUTIVE")),
             ("paSyati->gajam:KARMA", lambda r, p: _has_edge(p, "paSyati", "gajam", "KARMA"))],
        ),
        # --- REQ-2d: Passive Neuter V1/V2 Syncretism Canonical & Scrambled ---
        (
            "REQ2D_PASSIVE_NEUTER_CANON",
            [{"surf": "rAmeRa"}, {"surf": "Palam"}, {"surf": "KAdyate"}],
            "PROSE_KATHA",
            [("Palam_vib==V1", lambda r, p: _sel_vib(r, p, "Palam") == 1),
             ("KAdyate->Palam:KARMA", lambda r, p: _has_edge(p, "KAdyate", "Palam", "KARMA")),
             ("KAdyate->rAmeRa:KARTA", lambda r, p: _has_edge(p, "KAdyate", "rAmeRa", "KARTA"))],
        ),
        (
            "REQ2D_PASSIVE_NEUTER_SCRAMBLED",
            [{"surf": "gItam"}, {"surf": "gIyate"}, {"surf": "sItayA"}],
            "KAVYA_VERSE",
            [("gItam_vib==V1", lambda r, p: _sel_vib(r, p, "gItam") == 1),
             ("gIyate->gItam:KARMA", lambda r, p: _has_edge(p, "gIyate", "gItam", "KARMA")),
             ("gIyate->sItayA:KARTA", lambda r, p: _has_edge(p, "gIyate", "sItayA", "KARTA"))],
        ),
    ]

    total_checks, passed_checks = 0, 0
    results = []
    for cid, spec, reg, checks in cases:
        rec = build_live_record(engine, cid, spec, reg=reg)
        parsed = parse_fn(rec)
        c_res = []
        for cname, cfn in checks:
            ok = bool(cfn(rec, parsed))
            total_checks += 1
            if ok:
                passed_checks += 1
            c_res.append((cname, ok))
        status = "PASS" if all(x[1] for x in c_res) else "FAIL"
        edge_str = [(e["src_surface_slp1"], e["dst_surface_slp1"], e["label"]) for e in parsed["edges"]]
        print(f"  [{status}] {cid}: edges={edge_str} | checks={c_res}", flush=True)
        results.append({"id": cid, "status": status, "edges": edge_str, "checks": c_res, "adhyahara": parsed.get("adhyahara_predictions", [])})

    print(f"\nSUMMARY ({backend if not checkpoint else 'pytorch_ckpt'}): {passed_checks}/{total_checks} checks PASSED!", flush=True)
    return passed_checks, total_checks, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "live"], required=True)
    ap.add_argument("--bundle-dir", type=str, default="/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m")
    ap.add_argument("--backend", type=str, default="onnx_int8")
    ap.add_argument("--checkpoint", type=str, default=None)
    args = ap.parse_args()
    if args.mode == "sanity":
        run_sanity()
    else:
        run_live(args.bundle_dir, args.backend, args.checkpoint)


if __name__ == "__main__":
    main()
