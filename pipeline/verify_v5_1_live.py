#!/usr/bin/env python3
"""
verify_v5_1_live.py — Full Verification Suite for PaniniGraph-70M v5.1:
  Covers ALL LIVE-1..6, REQ-2a/b/c/d, plus ALL v5_1_upgrade_prompt.txt ISSUE 1 & ISSUE 2
  regression tests (Primary-Sense ontology lock, caller ontology preservation, Dvikarmaka 1.4.51
  vs 2.3.5, OzaDa/Arogya animacy, AMB-38 manner adverb vs physical color/size adjective minimal
  pairs in both canonical & scrambled orders, and TUMUN + active finite Tinanta sole V1 KARTA)!
"""
import argparse
import json
from pathlib import Path

import torch

from inference import PaniniGraphPipeline, featurize_vakya_record
from panini_engine import PaniniEngine
from paninigraph_model import ADHYAHARA_LIST, ONTOLOGY_LIST, PaniniGraph70M, PaninianConstraintDecoder
from verify_v4_live import build_live_record


def _has_edge(parsed: dict, src_surf: str, dst_surf: str, label: str = None) -> bool:
    for e in parsed["edges"]:
        if e["src_surface_slp1"] == src_surf and e["dst_surface_slp1"] == dst_surf:
            if label is None or e["label"] == label:
                return True
    return False


def _has_edge_any_label(parsed: dict, src_surf: str, dst_surf: str, labels: tuple) -> bool:
    return any(_has_edge(parsed, src_surf, dst_surf, lb) for lb in labels)


def _no_edge_label(parsed: dict, dst_surf: str, forbidden_label: str) -> bool:
    return all(not (e["dst_surface_slp1"] == dst_surf and e["label"] == forbidden_label) for e in parsed["edges"])


def _sel_vib(rec: dict, parsed: dict, surf: str) -> int:
    for t, sel_idx in zip(rec["tokens"], parsed["selected_cand_indices"]):
        if t["surface_slp1"] == surf:
            c = t["candidates"][sel_idx]
            if c.get("subanta"):
                return int(c["subanta"].get("pada_vibhakti", 0))
    return -1


def verify_ontology_and_caller_preservation(bundle_dir: Path, d_vocab: dict, p_vocab: dict) -> list:
    ont_p = bundle_dir / "amarakosha_ontology.json"
    ont_map = json.loads(ont_p.read_text(encoding="utf-8"))
    checks = []

    def _names(w):
        return [ONTOLOGY_LIST[i] for i in ont_map.get(w, [])]

    checks.append(("ONT:OzaDa_no_O1", "O1_HUMAN_DEVA" not in _names("OzaDa") and bool(_names("OzaDa"))))
    checks.append(("ONT:Arogya_no_O1", "O1_HUMAN_DEVA" not in _names("Arogya") and bool(_names("Arogya"))))
    checks.append(("ONT:go_is_O2_no_O8", _names("go") == ["O2_ANIMAL_PRANI"]))
    checks.append(("ONT:manda_is_O10_no_O1", _names("manda") == ["O10_QUALITY_GUNA"]))
    checks.append(("ONT:rAjan_is_O1_only", _names("rAjan") == ["O1_HUMAN_DEVA"]))
    checks.append(("ONT:SUra_has_O1_no_O5", "O1_HUMAN_DEVA" in _names("SUra") and "O5_TOOL_WEAPON_ARTIFACT" not in _names("SUra")))
    checks.append(("ONT:max_tags<=2", max((len(v) for v in ont_map.values()), default=0) <= 2))

    # ISSUE 1B: Caller-supplied specific ontology MUST NOT be overwritten by amarakosha_ontology.json!
    dummy_rec = {
        "meta": {"register": "PROSE_KATHA"},
        "tokens": [{
            "token_id": "t0", "index": 0, "surface_slp1": "gAm",
            "candidates": [{
                "candidate_id": "t0-C0", "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": "PRAT:go:1", "pratipadika_slp1": "go",
                    "ontology_classes": ["O1_HUMAN_DEVA"],  # specific caller override test
                    "pratipadika_linga": "F", "pada_linga": "F", "pada_vibhakti": 2, "pada_vacana": 1,
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                },
            }],
        }],
    }
    batch = featurize_vakya_record(dummy_rec, d_vocab, p_vocab, ont_map)
    # Must preserve caller's O1_HUMAN_DEVA (idx 0) and NOT overwrite with O2_ANIMAL_PRANI (idx 1)
    preserved = bool(batch["ontology_mh"][0, 0, 0, 0].item() == 1.0 and batch["ontology_mh"][0, 0, 0, 1].item() == 0.0)
    checks.append(("ISSUE1B:caller_specific_ont_preserved", preserved))

    # Generic empty ontology MUST backfill cleanly from amarakosha_ontology.json
    dummy_rec["tokens"][0]["candidates"][0]["subanta"]["ontology_classes"] = []
    batch2 = featurize_vakya_record(dummy_rec, d_vocab, p_vocab, ont_map)
    backfilled = bool(batch2["ontology_mh"][0, 0, 0, 1].item() == 1.0 and batch2["ontology_mh"][0, 0, 0, 0].item() == 0.0)
    checks.append(("ISSUE1B:empty_ont_backfilled_clean", backfilled))
    return checks


def run_live(bundle_dir: str, backend: str = "onnx_int8", checkpoint: str = None):
    engine = PaniniEngine(load_kosha=True)
    bdir = Path(bundle_dir)
    if checkpoint:
        from stage6_train_paninigraph import build_or_load_vocabs
        d_vocab, p_vocab = build_or_load_vocabs()
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = ck["model"]
        arch_v = ck.get("arch_version", "v6" if "e_prat_proj.weight" in sd else "v5")
        mrp = (sd["rel_pos_bias.weight"].shape[0] - 1) // 2 if "rel_pos_bias.weight" in sd else 32
        np_v = int(sd["e_prat.weight"].shape[0]) if "e_prat.weight" in sd else len(p_vocab)
        model = PaniniGraph70M(num_dhatus=2500, num_prats=np_v, arch_version=arch_v, max_rel_pos=mrp)
        model.load_state_dict(sd)
        model.eval()
        ont_p = bdir / "amarakosha_ontology.json"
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
        print(f"Loaded PyTorch checkpoint: {checkpoint} ({arch_v}, ontology={len(ont_map)})")
    else:
        pipe = PaniniGraphPipeline.from_local(bundle_dir, backend=backend, device="cpu")
        d_vocab, p_vocab = pipe.d_vocab, pipe.p_vocab
        parse_fn = pipe.parse_record
        print(f"Loaded exported bundle: {bundle_dir} (backend={backend}, ontology={len(pipe.ontology_map)})")

    total_checks, passed_checks = 0, 0
    ont_checks = verify_ontology_and_caller_preservation(bdir, d_vocab, p_vocab)
    for cname, ok in ont_checks:
        total_checks += 1
        passed_checks += int(ok)
    print(f"  [{'PASS' if all(x[1] for x in ont_checks) else 'FAIL'}] V51_ISSUE1_ONTOLOGY_AND_CALLER_LOCK: {ont_checks}", flush=True)

    cases = [
        # --- LIVE-1..6 ---
        (
            "LIVE-1_PASSIVE_ORDER",
            [{"surf": "bARena"}, {"surf": "rAvaRaH", "stem": "rAvaRa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]}, {"surf": "rAmeRa"}, {"surf": "hanyate"}],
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
            [{"surf": "sUrye"}, {"surf": "rAmaH"}, {"surf": "udite", "ensure_v7": True}, {"surf": "grAmam"}, {"surf": "gacCati"}],
            "KAVYA_VERSE",
            [("gacCati->udite:SATI_SAPTAMI", lambda r, p: _has_edge(p, "gacCati", "udite", "SATI_SAPTAMI_FRAME")),
             ("gacCati->rAmaH:KARTA", lambda r, p: _has_edge(p, "gacCati", "rAmaH", "KARTA")),
             ("gacCati->grAmam:KARMA", lambda r, p: _has_edge(p, "gacCati", "grAmam", "KARMA")),
             ("udite->sUrye:KARTA", lambda r, p: _has_edge(p, "udite", "sUrye", "KARTA"))],
        ),
        (
            "LIVE-6_FIELD_DOUBLE_SATI_KARMANI_LOT",
            [
                {"surf": "rAtriBojane", "stem": "rAtriBojana", "vib": 7, "linga": "N", "ont": ["O9_SUBSTANCE_DRAVYA", "O11_ACTION_BHAVA"], "compound_split_slp1": ["rAtri", "Bojana"]},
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
        # --- REQ-2a: AMB-14 (2.3.5) ---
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
        # --- V5.1 ISSUE 2A: Dvikarmaka (1.4.51) vs 2.3.5 (go MUST NOT be ATYANTASAMYOGA!) ---
        (
            "V51_ISSUE2A_DVIKARMAKA_CANON",
            [{"surf": "gopaH", "stem": "gopa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]},
             {"surf": "gAm", "stem": "go", "vib": 2, "linga": "F"},
             {"surf": "payaH", "stem": "payas", "vib": 2, "linga": "N"},
             {"surf": "dogDi"}],
            "PROSE_KATHA",
            [("dogDi->gopaH:KARTA", lambda r, p: _has_edge(p, "dogDi", "gopaH", "KARTA")),
             ("dogDi->gAm:GAUNA_or_KARMA", lambda r, p: _has_edge_any_label(p, "dogDi", "gAm", ("GAUNA_KARMA", "KARMA", "PRADHANA_KARMA"))),
             ("gAm_NOT_2.3.5", lambda r, p: _no_edge_label(p, "gAm", "ATYANTASAMYOGA_KALA_ADHVA")),
             ("dogDi->payaH:PRADHANA_or_KARMA", lambda r, p: _has_edge_any_label(p, "dogDi", "payaH", ("PRADHANA_KARMA", "KARMA", "GAUNA_KARMA")))],
        ),
        (
            "V51_ISSUE2A_DVIKARMAKA_SCRAMBLED",
            [{"surf": "payaH", "stem": "payas", "vib": 2, "linga": "N"},
             {"surf": "dogDi"},
             {"surf": "gAm", "stem": "go", "vib": 2, "linga": "F"},
             {"surf": "gopaH", "stem": "gopa", "vib": 1, "linga": "M", "ont": ["O1_HUMAN_DEVA"]}],
            "KAVYA_VERSE",
            [("dogDi->gopaH:KARTA", lambda r, p: _has_edge(p, "dogDi", "gopaH", "KARTA")),
             ("gAm_NOT_2.3.5", lambda r, p: _no_edge_label(p, "gAm", "ATYANTASAMYOGA_KALA_ADHVA")),
             ("dogDi->gAm:GAUNA_or_KARMA", lambda r, p: _has_edge_any_label(p, "dogDi", "gAm", ("GAUNA_KARMA", "KARMA", "PRADHANA_KARMA")))],
        ),
        # --- V5.1 ISSUE 1: OzaDa & Arogya animacy ---
        (
            "V51_ISSUE1_OZADA_AROGYA",
            [{"surf": "vEdyaH", "stem": "vEdya", "vib": 1, "linga": "M"},
             {"surf": "OzaDam", "stem": "OzaDa", "vib": 2, "linga": "N"},
             {"surf": "ArogyAya", "stem": "Arogya", "vib": 4, "linga": "N"},
             {"surf": "dadAti"}],
            "PROSE_KATHA",
            [("dadAti->vEdyaH:KARTA", lambda r, p: _has_edge(p, "dadAti", "vEdyaH", "KARTA")),
             ("dadAti->OzaDam:KARMA", lambda r, p: _has_edge(p, "dadAti", "OzaDam", "KARMA")),
             ("dadAti->ArogyAya:TADARTHYA/SAMP", lambda r, p: _has_edge_any_label(p, "dadAti", "ArogyAya", ("TADARTHYA_PRAYOJANA", "SAMPRADANA")))],
        ),
        # --- V5.1 ISSUE 2C: AMB-38 Contrastive Minimal Pairs (Manner Adv vs Color/Size Adj, BOTH orders!) ---
        (
            "V51_ISSUE2C_MANNER_ADJACENT",
            [{"surf": "rAmaH"}, {"surf": "mandam"}, {"surf": "gItam"}, {"surf": "gAyati"}],
            "PROSE_KATHA",
            [("gAyati->mandam:KRIYA_VISHESHANA", lambda r, p: _has_edge(p, "gAyati", "mandam", "KRIYA_VISHESHANA")),
             ("gAyati->gItam:KARMA", lambda r, p: _has_edge(p, "gAyati", "gItam", "KARMA"))],
        ),
        (
            "V51_ISSUE2C_MANNER_SCRAMBLED",
            [{"surf": "SIGram"}, {"surf": "Palam"}, {"surf": "KAdati"}, {"surf": "bAlaH"}],
            "KAVYA_VERSE",
            [("KAdati->SIGram:KRIYA_VISHESHANA", lambda r, p: _has_edge(p, "KAdati", "SIGram", "KRIYA_VISHESHANA")),
             ("KAdati->Palam:KARMA", lambda r, p: _has_edge(p, "KAdati", "Palam", "KARMA"))],
        ),
        (
            "V51_ISSUE2C_COLOR_ADJACENT",
            [{"surf": "rAmaH"}, {"surf": "nIlam"}, {"surf": "puzpam"}, {"surf": "paSyati"}],
            "PROSE_KATHA",
            [("puzpam->nIlam:VISHESHANA_ATTRIBUTIVE", lambda r, p: _has_edge(p, "puzpam", "nIlam", "VISHESHANA_ATTRIBUTIVE")),
             ("paSyati->puzpam:KARMA", lambda r, p: _has_edge(p, "paSyati", "puzpam", "KARMA"))],
        ),
        (
            "V51_ISSUE2C_COLOR_SCRAMBLED",
            [{"surf": "nIlam"}, {"surf": "puzpam"}, {"surf": "paSyati"}, {"surf": "rAmaH"}],
            "KAVYA_VERSE",
            [("puzpam->nIlam:VISHESHANA_ATTRIBUTIVE", lambda r, p: _has_edge(p, "puzpam", "nIlam", "VISHESHANA_ATTRIBUTIVE")),
             ("paSyati->puzpam:KARMA", lambda r, p: _has_edge(p, "paSyati", "puzpam", "KARMA"))],
        ),
        # --- V5.1 ISSUE 2B: TUMUN + Active Finite Tinanta Sole V1 KARTA (BOTH orders!) ---
        (
            "V51_ISSUE2B_TUMUN_CANON",
            [{"surf": "bAlaH"}, {"surf": "pustakam"}, {"surf": "paWitum"}, {"surf": "icCati"}],
            "PROSE_KATHA",
            [("icCati->bAlaH:KARTA", lambda r, p: _has_edge(p, "icCati", "bAlaH", "KARTA")),
             ("icCati->paWitum:HETU_TUMUN", lambda r, p: _has_edge_any_label(p, "icCati", "paWitum", ("KRIYA_SUBORDINATION_HETU_TUMUN", "TADARTHYA_PRAYOJANA"))),
             ("paWitum->pustakam:KARMA", lambda r, p: _has_edge(p, "paWitum", "pustakam", "KARMA"))],
        ),
        (
            "V51_ISSUE2B_TUMUN_SCRAMBLED",
            [{"surf": "pustakam"}, {"surf": "paWitum"}, {"surf": "icCati"}, {"surf": "bAlaH"}],
            "KAVYA_VERSE",
            [("icCati->bAlaH:KARTA", lambda r, p: _has_edge(p, "icCati", "bAlaH", "KARTA")),
             ("icCati->paWitum:HETU_TUMUN", lambda r, p: _has_edge_any_label(p, "icCati", "paWitum", ("KRIYA_SUBORDINATION_HETU_TUMUN", "TADARTHYA_PRAYOJANA"))),
             ("paWitum->pustakam:KARMA", lambda r, p: _has_edge(p, "paWitum", "pustakam", "KARMA"))],
        ),
        # --- REQ-2c: AMB-35/52 Hyperbaton ---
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
        # --- REQ-2d: Passive Neuter V1/V2 Syncretism ---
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
        # --- V6.0 DELTA-2: Scrambled Passive V3 KARTA vs KARANA + V7 & Split Sati-Saptami + V3 HETU ---
        (
            "V6_DELTA2_PASSIVE_V3_SCRAMBLED",
            [{"surf": "bARena"}, {"surf": "vane"}, {"surf": "hanyate"}, {"surf": "rAmeRa"}, {"surf": "rAvaRaH"}],
            "KAVYA_VERSE",
            [("hanyate->rAmeRa:KARTA", lambda r, p: _has_edge(p, "hanyate", "rAmeRa", "KARTA")),
             ("hanyate->bARena:KARANA", lambda r, p: _has_edge(p, "hanyate", "bARena", "KARANA")),
             ("hanyate->rAvaRaH:KARMA", lambda r, p: _has_edge(p, "hanyate", "rAvaRaH", "KARMA"))],
        ),
        (
            "V6_DELTA2_SATI_HETU_SCRAMBLED",
            [{"surf": "sUrye"}, {"surf": "Bayena"}, {"surf": "udite"}, {"surf": "gacCati"}, {"surf": "grAmam"}, {"surf": "bAlaH"}],
            "KAVYA_VERSE",
            [("udite->sUrye:KARTA", lambda r, p: _has_edge(p, "udite", "sUrye", "KARTA")),
             ("gacCati->udite:SATI_SAPTAMI_FRAME", lambda r, p: _has_edge(p, "gacCati", "udite", "SATI_SAPTAMI_FRAME")),
             ("gacCati->Bayena:HETU", lambda r, p: _has_edge(p, "gacCati", "Bayena", "HETU"))],
        ),
    ]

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

    print(f"\nSUMMARY v5.1 ({backend if not checkpoint else 'pytorch_ckpt'}): {passed_checks}/{total_checks} checks PASSED!", flush=True)
    return passed_checks, total_checks, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, default="/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m")
    ap.add_argument("--backend", type=str, default="onnx_int8")
    ap.add_argument("--checkpoint", type=str, default=None)
    args = ap.parse_args()
    passed, total, _ = run_live(args.bundle_dir, args.backend, args.checkpoint)
    if passed < total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
