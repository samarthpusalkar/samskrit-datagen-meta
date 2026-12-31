#!/usr/bin/env python3
"""Unit & parity tests for tools/vakyagraph_dsl.py (VakyaGraph DSL vkg/1)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from vakyagraph_dsl import (  # noqa: E402
    DSL_VERSION,
    dump_vkg,
    from_frontend_json,
    from_v7_prediction,
    from_vakya_sample,
    to_frontend_json,
    to_v7_record,
    validate_vkg,
)


class TestVakyaGraphDSL(unittest.TestCase):
    def test_multi_vakya_custom_meta_and_ext_edge_roundtrip(self) -> None:
        dsl = """
# Multi-vakya SLP1 stream with custom metadata & ext:samuccaya
vkg: 1
meta:
  text: "rAmaH lakzmaRaH ca vanaM gacCati ."
  script: slp1
  shloka_ref: "custom.1"
  tags: [epic, coord]
nodes:
  k1: kriya.primary { dhatu: "01.1137", root: "gam", manifest: tin_kartari, lakara: Lat, purusha: prathama, vacana: sg, surface: "gacCati", pos: [580, 82] }
  e1: entity { stem: "rAma", linga: m, vacana: sg, vibhakti: 1, surface: "rAmaH" }
    meta:
      gloss: "Rama"
      ontology: [HUMAN]
  e2: entity { stem: "lakzmaRa", linga: m, vacana: sg, vibhakti: 1, surface: "lakzmaRaH" }
  e3: entity { stem: "vana", linga: n, vacana: sg, vibhakti: 2, surface: "vanam" }
edges:
  - k1 -[karta @abhihita @verified]-> e1 { sutra: "2.3.46" }
  - k1 -[karma]-> e3 { src: ai, sutra: "2.3.2" }
  - e1 -[ext:samuccaya]-> e2 { meta: { particle: "ca" } }
---
vkg: 1
meta:
  text: "sItA hasati ."
  script: slp1
nodes:
  k1: kriya.primary { root: "has", manifest: tin_kartari, lakara: Lat, purusha: prathama, vacana: sg, surface: "hasati" }
  e1: entity { stem: "sItA", linga: f, vacana: sg, vibhakti: 1, surface: "sItA" }
edges:
  - k1 -[karta @abhihita]-> e1
"""
        res = validate_vkg(dsl)
        self.assertTrue(res.ok, f"Unexpected errors: {[str(e) for e in res.errors]}")
        self.assertEqual(len(res.docs), 2)
        self.assertEqual(res.docs[0].meta["shloka_ref"], "custom.1")
        self.assertEqual(res.docs[0].nodes[1].props["meta"]["gloss"], "Rama")
        self.assertEqual(res.docs[0].edges[2].relation, "ext:samuccaya")

        # Re-serialize and re-parse -> exact preservation
        dumped = dump_vkg(res.docs, include_layout=True, include_meta=True)
        res2 = validate_vkg(dumped)
        self.assertTrue(res2.ok, f"Re-parse failed: {[str(e) for e in res2.errors]}")
        self.assertEqual(len(res2.docs), 2)
        self.assertEqual(res2.docs[0].nodes[0].props["pos"], [580, 82])
        self.assertEqual(res2.docs[0].nodes[1].props["meta"]["ontology"], ["HUMAN"])
        self.assertEqual(res2.docs[0].edges[2].props["meta"]["particle"], "ca")

    def test_strict_schema_rejections(self) -> None:
        negatives = [
            ("avyaya_forbids_vibhakti", 'vkg: 1\nnodes:\n  a1: avyaya { surface: "na", vibhakti: 2 }\nedges:\n'),
            ("entity_forbids_dhatu", 'vkg: 1\nnodes:\n  e1: entity { stem: "rAma", dhatu: "01.0001" }\nedges:\n'),
            ("primary_forbids_sub_manifest", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: sub_ktva }\nedges:\n'),
            ("ktva_forbids_purusha", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: tin_kartari }\n  k2: kriya.sub { dhatu: "08.0010", manifest: sub_ktva, purusha: prathama }\nedges:\n  - k1 -[purvakala]-> k2\n'),
            ("vish_forbids_lakara", 'vkg: 1\nnodes:\n  vk1: kriya.visheshana { dhatu: "01.0381", manifest: vish_shatr, lakara: Lat }\nedges:\n'),
            ("dup_primary_forbidden", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: tin_kartari }\n  k2: kriya.primary { dhatu: "01.0381", manifest: tin_kartari }\nedges:\n'),
            ("samanadhikarana_src_must_be_vish", 'vkg: 1\nnodes:\n  e1: entity { stem: "rAma" }\n  e2: entity { stem: "vIra" }\nedges:\n  - e1 -[samanadhikarana]-> e2\n'),
            ("purvakala_tgt_must_be_sub", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: tin_kartari }\n  e1: entity { stem: "rAma" }\nedges:\n  - k1 -[purvakala]-> e1\n'),
            ("karta_src_must_be_kriya", 'vkg: 1\nnodes:\n  e1: entity { stem: "rAma" }\n  e2: entity { stem: "vana" }\nedges:\n  - e1 -[karta]-> e2\n'),
            ("avyaya_edge_tgt_must_be_avyaya", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: tin_kartari }\n  e1: entity { stem: "rAma" }\nedges:\n  - k1 -[avyaya]-> e1\n'),
            ("unknown_relation_rejected", 'vkg: 1\nnodes:\n  k1: kriya.primary { dhatu: "01.1137", manifest: tin_kartari }\n  e1: entity { stem: "rAma" }\nedges:\n  - k1 -[bogus_rel]-> e1\n'),
            ("self_loop_rejected", 'vkg: 1\nnodes:\n  e1: entity { stem: "rAma" }\nedges:\n  - e1 -[sambandha]-> e1\n'),
        ]
        for name, bad in negatives:
            with self.subTest(name=name):
                res = validate_vkg(bad)
                self.assertFalse(res.ok, f"Case {name} should have failed validation")
                self.assertGreater(len(res.errors), 0)

    def test_v7_prediction_and_vakya_sample_adapters(self) -> None:
        rec = {
            "meta": {"sample_id": "v7_demo_01"},
            "text_slp1": "bAlakaH BojanaM kftvA pAWaM paWati",
            "tokens": [
                {
                    "token_id": "t0", "index": 0, "surface_slp1": "bAlakaH",
                    "candidates": [{
                        "candidate_id": "c0", "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": "PRAT:bAlaka:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1,
                            "ontology_classes": ["HUMAN"],
                        },
                    }],
                },
                {
                    "token_id": "t1", "index": 1, "surface_slp1": "Bojanam",
                    "candidates": [{
                        "candidate_id": "c1", "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": "PRAT:Bojana:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pada_linga": "N", "pada_vibhakti": 2, "pada_vacana": 1,
                            "ontology_classes": ["FOOD"],
                        },
                    }],
                },
                {
                    "token_id": "t2", "index": 2, "surface_slp1": "kftvA",
                    "candidates": [{
                        "candidate_id": "c2", "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": "PRAT:kf:1",
                            "vritti_flags": {"is_avyaya": True, "is_kridanta": True, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pada_linga": "AVY", "pada_vibhakti": 0, "pada_vacana": 0,
                            "kridanta_spec": {"dhatu_id": "DHATU:08.0010", "root_slp1": "kf", "krt_class": "ktva"},
                        },
                    }],
                },
                {
                    "token_id": "t3", "index": 3, "surface_slp1": "pAWam",
                    "candidates": [{
                        "candidate_id": "c3", "pada_kind": "SUBANTA",
                        "subanta": {
                            "pratipadika_id": "PRAT:pAWa:1",
                            "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False},
                            "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1,
                            "ontology_classes": ["TEXT"],
                        },
                    }],
                },
                {
                    "token_id": "t4", "index": 4, "surface_slp1": "paWati",
                    "candidates": [{
                        "candidate_id": "c4", "pada_kind": "TINANTA",
                        "tinanta": {
                            "dhatu_id": "DHATU:01.0381", "root_slp1": "paW",
                            "upasargas_slp1": [], "sanadi_chain": [],
                            "lakara": "LAT", "purusha": 1, "vacana": 1, "abhihita_slot": "KARTA",
                        },
                    }],
                },
            ],
        }
        pred = {
            "selected_cand_indices": [0, 0, 0, 0, 0],
            "dag_edges": [
                {"src": 4, "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": 4, "dst": 3, "label": "KARMA", "rel_prob": 0.98},
                {"src": 4, "dst": 2, "label": "PURVAKALA", "rel_prob": 1.0},
                {"src": 2, "dst": 0, "label": "KARTA", "rel_prob": 1.0, "is_shared": True, "panini_rule": "3.4.21"},
                {"src": 2, "dst": 1, "label": "KARMA", "rel_prob": 0.97},
            ],
            "v7_meta": {"shared_dag_edges_added": 1, "dag_is_acyclic": True},
        }
        doc = from_v7_prediction(rec, pred)
        vkg = dump_vkg(doc)
        res = validate_vkg(vkg)
        self.assertTrue(res.ok, f"v7 adapter produced invalid vkg: {[str(e) for e in res.errors]}\n{vkg}")
        self.assertEqual(len(res.docs[0].nodes), 5)
        self.assertEqual(len(res.docs[0].edges), 5)

        # Round-trip back to v7 record and frontend JSON
        v7_back = to_v7_record(res.docs[0])
        self.assertEqual(len(v7_back["tokens"]), 5)
        self.assertEqual(len(v7_back["gold_edges"]), 5)
        self.assertTrue(any(e["is_shared"] and e["label"] == "KARTA" for e in v7_back["gold_edges"]))

        fe_json = to_frontend_json(res.docs[0])
        doc_from_fe = from_frontend_json(fe_json)
        self.assertTrue(validate_vkg(dump_vkg(doc_from_fe)).ok)

        # Also verify from_vakya_sample
        sample_rec = {
            **rec,
            "gold_graph": {
                "nodes": [
                    {"node_id": f"n{i}", "is_adhyahara": False, "token_id": f"t{i}", "selected_candidate_id": f"c{i}"}
                    for i in range(5)
                ],
                "edges": [
                    {"edge_id": "ge0", "src_node_id": "n4", "dst_node_id": "n0", "bucket": "KARAKARTHA", "label": "KARTA", "sutra_id": "SUTRA:2.3.46"},
                    {"edge_id": "ge1", "src_node_id": "n4", "dst_node_id": "n3", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                    {"edge_id": "ge2", "src_node_id": "n4", "dst_node_id": "n2", "bucket": "KARAKA_BHINNARTHA", "label": "PURVAKALA", "sutra_id": "SUTRA:3.4.21"},
                    {"edge_id": "ge3", "src_node_id": "n2", "dst_node_id": "n1", "bucket": "KARAKARTHA", "label": "KARMA", "sutra_id": "SUTRA:2.3.2"},
                ],
                "vivaksha_dials": {"primary_kriya_node_id": "n4"},
            },
        }
        sdoc = from_vakya_sample(sample_rec)
        sres = validate_vkg(dump_vkg(sdoc))
        self.assertTrue(sres.ok, f"vakya_sample adapter invalid: {[str(e) for e in sres.errors]}")

    def test_cli_validate_fmt_and_jsonl(self) -> None:
        cli_path = REPO_ROOT / "tools" / "vakyagraph_dsl.py"
        sample_vkg = (
            "vkg: 1\n"
            "meta:\n  text: \"rAmaH grAmaM gacCati .\"\n  script: slp1\n"
            "nodes:\n"
            "  k1: kriya.primary { dhatu: \"01.1137\", root: \"gam\", manifest: tin_kartari, lakara: Lat, purusha: prathama, vacana: sg, surface: \"gacCati\" }\n"
            "  e1: entity { stem: \"rAma\", linga: m, vacana: sg, vibhakti: 1, surface: \"rAmaH\" }\n"
            "  e2: entity { stem: \"grAma\", linga: m, vacana: sg, vibhakti: 2, surface: \"grAmam\" }\n"
            "edges:\n"
            "  - k1 -[karta @abhihita]-> e1 { sutra: \"2.3.46\" }\n"
            "  - k1 -[karma]-> e2 { sutra: \"2.3.2\" }\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p_vkg = Path(td) / "test.vkg"
            p_jsonl = Path(td) / "test.jsonl"
            p_vkg.write_text(sample_vkg, encoding="utf-8")

            r_val = subprocess.run([sys.executable, str(cli_path), "validate", str(p_vkg)], capture_output=True, text=True)
            self.assertEqual(r_val.returncode, 0, r_val.stdout + r_val.stderr)

            r_tj = subprocess.run([sys.executable, str(cli_path), "to-jsonl", str(p_vkg), "-o", str(p_jsonl)], capture_output=True, text=True)
            self.assertEqual(r_tj.returncode, 0, r_tj.stderr)
            rec = json.loads(p_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(len(rec["tokens"]), 3)
            self.assertEqual(len(rec["gold_edges"]), 2)

    def test_vidyut_bridge_engine_and_recompiler(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine, VakyaAIBridge

        mini_dhatus = {
            "DHATU:01.0381": {"aupadeshika_slp1": "paWa~", "root_slp1": "paW", "gana": 1, "padi": "P", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
            "DHATU:08.0010": {"aupadeshika_slp1": "qukf\\Y", "root_slp1": "kf", "gana": 8, "padi": "U", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
        }
        mini_ont = {"bAlaka": [0], "Bojana": [6], "pAWa": [11]}
        ve = VidyutBridgeEngine(dhatu_meta=mini_dhatus, ont_map=mini_ont)
        rec = ve.build_vakya_record("bAlakaH BojanaM kftvA pAWaM paWati")
        self.assertEqual(len(rec["tokens"]), 5)
        self.assertEqual(rec["tokens"][2]["candidates"][0]["subanta"]["kridanta_spec"]["kridanta_class"], "KTVA_LYAP")
        self.assertEqual(rec["tokens"][4]["candidates"][0]["pada_kind"], "TINANTA")

        pred = {
            "selected_cand_indices": [0, 0, 0, 0, 0],
            "dag_edges": [
                {"src": 4, "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": 4, "dst": 3, "label": "KARMA", "rel_prob": 0.98},
                {"src": 4, "dst": 2, "label": "KRIYA_SUBORDINATION_PURVAKALA", "rel_prob": 1.0},
                {"src": 2, "dst": 0, "label": "KARTA", "rel_prob": 1.0, "is_shared": True, "panini_rule": "3.4.21"},
                {"src": 2, "dst": 1, "label": "KARMA", "rel_prob": 0.97},
            ],
        }
        bridge = VakyaAIBridge(vidyut_engine=ve)
        vkg = bridge.prediction_to_vkg(rec, pred, script="slp1")
        val, rcs = bridge.recompile_vkg(vkg, script="slp1")
        self.assertTrue(val.ok, [str(e) for e in val.errors])
        self.assertTrue(rcs[0]["validation"]["is_exact"], rcs[0])
        self.assertEqual(rcs[0]["sentence_slp1"], "bAlakaH Bojanam kftvA pAWam paWati")
        self.assertIn("-[purvakala]->", vkg)
        self.assertIn("@abhihita", vkg)
        self.assertIn("@shared", vkg)

    def test_ssl_diff_layered_fault_attribution(self) -> None:
        from ssl_diff import diff_docs, format_report_markdown

        gold_ssl = """
ssl: 1
meta: { script: slp1 }
nodes:
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
  e1: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
  e3: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradam }
  e4: entity { stem: tapaHsvADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: tapaHsvADyAyaniratam }
  e5: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
edges:
  - k1 -[karta @abhihita]-> e1
  - k1 -[karma]-> e3
  - e3 -[visheshana]-> e4
  - e3 -[visheshana]-> e5
"""
        pred_chained = """
ssl: 1
meta: { script: slp1 }
nodes:
  k1: kriya.primary { dhatu: "06.0149", root: pracC, prefix: pari, manifest: tin_kartari, lakara: Lit, purusha: prathama, vacana: sg, surface: paripapracCa }
  n1: entity { stem: vAlmIki, linga: m, vacana: sg, vibhakti: 1, surface: vAlmIkiH }
  n2: entity { stem: nArada, linga: m, vacana: sg, vibhakti: 2, surface: nAradaM }
  n3: entity { stem: tapaHsvADyAyanirata, linga: m, vacana: sg, vibhakti: 2, surface: tapaHsvADyAyanirataM }
  n4: entity { stem: vara, linga: m, vacana: sg, vibhakti: 2, surface: varam }
edges:
  - k1 -[karta @abhihita]-> n1
  - k1 -[karma]-> n2
  - n2 -[visheshana]-> n3
  - n3 -[visheshana]-> n4
"""
        g = validate_vkg(gold_ssl).docs[0]
        p = validate_vkg(pred_chained).docs[0]
        rep = diff_docs(g, p)
        self.assertFalse(rep.exact_match)
        self.assertEqual(rep.matched_edges_las, 3)
        self.assertEqual(rep.layer_counts.get("L2_VYAKARANA_SOLVER"), 1)
        self.assertEqual(rep.faults[0].code, "ADJ_ON_ADJ_VISHESHANA_CHAINING")
        self.assertIn("ADJ_ON_ADJ_VISHESHANA_CHAINING", format_report_markdown(rep))

    def test_typed_virtual_entities_and_rejection(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine, VakyaAIBridge

        virt_ssl = """
ssl: 1
meta: { script: slp1 }
nodes:
  k1: kriya.primary { dhatu: "01.0381", root: paW, manifest: tin_karmani, lakara: Lat, purusha: prathama, vacana: sg, surface: paWyate }
  e_ag: entity { stem: jana, linga: m, vacana: sg, vibhakti: 3, virtual: avivakshita, surface: "[janena]" }
  e1: entity { stem: granTa, linga: m, vacana: sg, vibhakti: 1, surface: granTaH }
  e_imp: entity { stem: jana, linga: m, vacana: pl, vibhakti: 6, virtual: arthapatti, surface: "[janAnAm]" }
  e2: entity { stem: vara, linga: m, vacana: sg, vibhakti: 1, surface: varaH }
  e3: entity { stem: vAgvid, linga: m, vacana: pl, vibhakti: 6, surface: vAgvidAm }
edges:
  - k1 -[karta]-> e_ag
  - k1 -[karma @abhihita]-> e1
  - e1 -[visheshana]-> e2 { sub: bhedaka }
  - e2 -[sambandha]-> e_imp { sub: nirdharana, sutra: "2.3.41" }
  - e_imp -[visheshana]-> e3 { sub: bhedaka }
"""
        res = validate_vkg(virt_ssl)
        self.assertTrue(res.ok, [str(e) for e in res.errors])
        dumped = dump_vkg(res.docs[0])
        self.assertIn("virtual: avivakshita", dumped)
        self.assertIn("virtual: arthapatti", dumped)
        self.assertIn("sub: nirdharana", dumped)

        # Invalid virtual mode & invalid sub-relation must be rejected
        bad_virt = 'ssl: 1\nnodes:\n  e1: entity { stem: jana, virtual: bogus_mode }\nedges:\n'
        self.assertFalse(validate_vkg(bad_virt).ok)
        bad_sub = 'ssl: 1\nnodes:\n  e1: entity { stem: vara }\n  e2: entity { stem: jana }\nedges:\n  - e1 -[sambandha]-> e2 { sub: angavikara }\n'
        self.assertFalse(validate_vkg(bad_sub).ok)

        # Recompile skips virtual entities while keeping surface words exact
        mini_dhatus = {
            "DHATU:01.0381": {"aupadeshika_slp1": "paWa~", "root_slp1": "paW", "gana": 1, "padi": "P", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
        }
        bridge = VakyaAIBridge(vidyut_engine=VidyutBridgeEngine(dhatu_meta=mini_dhatus))
        val, rcs = bridge.recompile_vkg(virt_ssl, script="slp1")
        self.assertTrue(val.ok)
        self.assertTrue(rcs[0]["validation"]["is_exact"], rcs[0])
        self.assertNotIn("janena", rcs[0]["sentence_slp1"])
        self.assertNotIn("janAnAm", rcs[0]["sentence_slp1"])

    def test_l0_auto_samasa_collapse_and_sandhi_split(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine

        mini_dhatus = {
            "DHATU:06.0149": {"aupadeshika_slp1": "pra\\Ca~", "root_slp1": "pracC", "gana": 6, "padi": "P", "base_karmakatva": "DVIKARMAKA", "tier": "TIER_A_CORE"},
            "DHATU:08.0010": {"aupadeshika_slp1": "qukf\\Y", "root_slp1": "kf", "gana": 8, "padi": "U", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
            "DHATU:01.0381": {"aupadeshika_slp1": "paWa~", "root_slp1": "paW", "gana": 1, "padi": "P", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
        }
        mini_ont = {
            "vAlmIki": [0], "nArada": [0], "munipuNgava": [0, 9], "tapasvin": [0, 9],
            "vAgvid": [0, 11], "vara": [9], "nirata": [9], "tapaHsvADyAyanirata": [9],
            "tapas": [10, 12], "muni": [0], "rAma": [0], "pustaka": [4, 11],
        }
        ve = VidyutBridgeEngine(dhatu_meta=mini_dhatus, ont_map=mini_ont)

        # Case A (spaced): collapses tapaH + svADyAyanirataM (8.3.36) AND splits vAlmIkirmunipuNgavam (8.2.66)
        rec_a = ve.build_vakya_record("tapaH svADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||")
        surfs_a = [t["surface_slp1"] for t in rec_a["tokens"]]
        self.assertEqual(len(surfs_a), 8, surfs_a)
        self.assertIn("tapaHsvADyAyaniratam", surfs_a)
        self.assertIn("vAlmIkiH", surfs_a)
        self.assertIn("munipuNgavam", surfs_a)
        sutras = {op["sutra"] for op in rec_a["meta"].get("sandhi_ops", [])}
        self.assertIn("8.3.36", sutras)
        self.assertIn("8.2.66", sutras)

        # Ablation toggle disables 8.3.36 collapse while keeping 8.2.66 split
        rec_ab = ve.build_vakya_record("tapaH svADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||", disable_auto_samasa_collapse=True)
        surfs_ab = [t["surface_slp1"] for t in rec_ab["tokens"]]
        self.assertEqual(len(surfs_ab), 9, surfs_ab)
        self.assertIn("tapaH", surfs_ab)
        self.assertIn("svADyAyaniratam", surfs_ab)
        self.assertNotIn("8.3.36", {op["sutra"] for op in rec_ab["meta"].get("sandhi_ops", [])})

        # Safety: NEVER merge standalone tapaH before finite verb karoti, or punaH before pustakaM paWati!
        rec_safe1 = ve.build_vakya_record("muniH tapaH karoti")
        self.assertEqual([t["surface_slp1"] for t in rec_safe1["tokens"]], ["muniH", "tapaH", "karoti"])
        rec_safe2 = ve.build_vakya_record("rAmaH punaH pustakaM paWati")
        self.assertEqual([t["surface_slp1"] for t in rec_safe2["tokens"]], ["rAmaH", "punaH", "pustakam", "paWati"])

    def test_kosha_normalization_and_portable_as_guard(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine

        mini_ont = {"bAlaka": [0], "mAtf": [0], "granTa": [11, 4], "parvata": [5], "tapas": [10, 12]}
        ve = VidyutBridgeEngine(dhatu_meta={}, ont_map=mini_ont)
        ve._server_engine = None
        ve.kosha = None
        ve._cand_cache.clear()

        # 1. Portable -as recovery must NOT hallucinate bogus `parvatas` when `parvata` is grounded,
        #    while real -as stem `tapas` (in ont_map) continues to resolve!
        parv_stems = [c["subanta"]["pratipadika_id"] for c in ve.get_candidates("parvataH") if c.get("subanta")]
        self.assertIn("PRAT:parvata:1", parv_stems)
        self.assertNotIn("PRAT:parvatas:1", parv_stems)
        tapa_stems = [c["subanta"]["pratipadika_id"] for c in ve.get_candidates("tapaH") if c.get("subanta")]
        self.assertIn("PRAT:tapas:1", tapa_stems)

        # 2. _normalize_kosha_candidates must keep basic O1 nouns (bAlaka, mAtf) ahead of TRIN_NVUL/LUT/2-char SHATRI
        raw_balaka = [
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:bal:1", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1, "kridanta_spec": {"kridanta_class": "TRIN_NVUL"}}},
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:bAlaka:1", "pratipadika_linga": "M", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1}},
        ]
        norm_b = ve._normalize_kosha_candidates("bAlakam", raw_balaka, max_cands=6)
        self.assertEqual(norm_b[0]["subanta"]["pratipadika_id"], "PRAT:bAlaka:1")

        raw_mata = [
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:mA:1", "pada_linga": "M", "pada_vibhakti": 3, "pada_vacana": 1, "kridanta_spec": {"kridanta_class": "SHATRI"}}},
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:mA:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "kridanta_spec": {"kridanta_class": "TRIN_NVUL"}}},
        ] + [
            {"pada_kind": "TINANTA", "tinanta": {"dhatu_id": f"DHATU:0{i}.0001", "lakara": "LUT"}}
            for i in range(1, 11)
        ] + [
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:mAtf:1", "pratipadika_linga": "F", "pada_linga": "F", "pada_vibhakti": 1, "pada_vacana": 1}},
        ]
        norm_m = ve._normalize_kosha_candidates("mAtA", raw_mata, max_cands=12)
        self.assertEqual(norm_m[0]["subanta"]["pratipadika_id"], "PRAT:mAtf:1")

        # 3. Inflected Subanta with Kosha pratipadika_linga=AVY must be normalized to its inflected linga
        raw_grantha = [
            {"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:granTa:1", "pratipadika_linga": "AVY", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1, "vritti_flags": {"is_avyaya": True}}},
        ]
        norm_g = ve._normalize_kosha_candidates("granTam", raw_grantha, max_cands=4)
        self.assertEqual(norm_g[0]["subanta"]["pratipadika_linga"], "M")
        self.assertFalse(norm_g[0]["subanta"]["vritti_flags"]["is_avyaya"])

    def test_v74_issue_0002_0003_0004_morph_and_dsl(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine

        mini_ont = {
            "muKa": [3], "vidyA": [11], "vinaya": [12], "pAtratA": [12],
            "sADu": [9, 0], "duzkft": [0, 9], "vAgvid": [0, 9], "jana": [0],
            "supta": [9], "siMha": [1], "guru": [0, 9], "kavi": [0], "rAjan": [0],
            "pitf": [0], "mAtf": [0], "KaYja": [9],
        }
        ve = VidyutBridgeEngine(dhatu_meta={}, ont_map=mini_ont)
        ve._server_engine = None
        ve.kosha = None
        ve._cand_cache.clear()

        # Portable morph grounding fixes for ISSUE-0002 / ISSUE-0003 / ISSUE-0004
        c_mukhe = ve.get_candidates("muKe")[0]["subanta"]
        self.assertEqual(c_mukhe["pratipadika_id"], "PRAT:muKa:1")
        self.assertEqual(c_mukhe["pada_linga"], "N")
        self.assertEqual(c_mukhe["pada_vibhakti"], 7)

        c_vidya = ve.get_candidates("vidyA")[0]["subanta"]
        self.assertEqual(c_vidya["pratipadika_id"], "PRAT:vidyA:1")
        self.assertEqual(c_vidya["pada_linga"], "F")
        self.assertEqual(c_vidya["pada_vibhakti"], 1)

        c_vinayam = ve.get_candidates("vinayam")[0]["subanta"]
        self.assertEqual(c_vinayam["pratipadika_id"], "PRAT:vinaya:1")
        self.assertEqual(c_vinayam["pada_linga"], "M")
        self.assertEqual(c_vinayam["pada_vibhakti"], 2)

        c_sadhunam = ve.get_candidates("sADUnAm")[0]["subanta"]
        self.assertEqual(c_sadhunam["pratipadika_id"], "PRAT:sADu:1")
        self.assertEqual(c_sadhunam["pada_linga"], "M")
        self.assertEqual((c_sadhunam["pada_vibhakti"], c_sadhunam["pada_vacana"]), (6, 3))

        c_duzkrtam = ve.get_candidates("duzkftAm")[0]["subanta"]
        self.assertEqual(c_duzkrtam["pratipadika_id"], "PRAT:duzkft:1")
        self.assertEqual(c_duzkrtam["pada_linga"], "M")
        self.assertEqual((c_duzkrtam["pada_vibhakti"], c_duzkrtam["pada_vacana"]), (6, 3))
        self.assertIn("O10_QUALITY_GUNA", c_duzkrtam["ontology_classes"])
        self.assertTrue(c_duzkrtam["vritti_flags"]["is_kridanta"])

        # V5/V6 syncretic stems emit BOTH V5 and V6 candidates (including -f stems pituH/mAtuH!)
        guroh_vibs = {c["subanta"]["pada_vibhakti"] for c in ve.get_candidates("guroH") if c.get("subanta")}
        self.assertTrue({5, 6}.issubset(guroh_vibs), guroh_vibs)
        kaveh_vibs = {c["subanta"]["pada_vibhakti"] for c in ve.get_candidates("kaveH") if c.get("subanta")}
        self.assertTrue({5, 6}.issubset(kaveh_vibs), kaveh_vibs)
        c_pituh = ve.get_candidates("pituH")
        pitf_vibs = {c["subanta"]["pada_vibhakti"] for c in c_pituh if c.get("subanta") and c["subanta"].get("pratipadika_id") == "PRAT:pitf:1"}
        self.assertTrue({5, 6}.issubset(pitf_vibs), c_pituh[:4])
        c_matuh = ve.get_candidates("mAtuH")
        matf_vibs = {c["subanta"]["pada_vibhakti"] for c in c_matuh if c.get("subanta") and c["subanta"].get("pratipadika_id") == "PRAT:mAtf:1"}
        self.assertTrue({5, 6}.issubset(matf_vibs), c_matuh[:4])
        c_khanjah = ve.get_candidates("KaYjaH")[0]["subanta"]
        self.assertEqual(c_khanjah["pratipadika_id"], "PRAT:KaYja:1")
        self.assertIn("O10_QUALITY_GUNA", c_khanjah["ontology_classes"])

        # Canonical v7 fine-grained avyaya/adhikarana DSL mapping (zero ext:* diffs on ISSUE-0002!)
        rec_i2 = {
            "text_slp1": "na hi muKe praviSanti",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "na", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:na:1", "pada_linga": "AVY", "pada_vibhakti": 0, "pada_vacana": 0, "vritti_flags": {"is_avyaya": True}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "hi", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:hi:1", "pada_linga": "AVY", "pada_vibhakti": 0, "pada_vacana": 0, "vritti_flags": {"is_avyaya": True}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "muKe", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:muKa:1", "pada_linga": "N", "pada_vibhakti": 7, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "praviSanti", "candidates": [{"pada_kind": "TINANTA", "tinanta": {"dhatu_id": "DHATU:06.0160", "root_slp1": "viS", "upasargas_slp1": ["pra"], "lakara": "LAT", "purusha": 1, "vacana": 3, "abhihita_slot": "KARTA"}}]},
            ],
        }
        pred_i2 = {
            "selected_cand_indices": [0, 0, 0, 0],
            "dag_edges": [
                {"src": 3, "dst": 0, "label": "NEGATION_PRASAJYA", "rel_prob": 1.0},
                {"src": 3, "dst": 1, "label": "PARTICLE_FOCUS", "rel_prob": 1.0},
                {"src": 3, "dst": 2, "label": "ADHIKARANA_AUPASHLESHIKA", "rel_prob": 0.99},
            ],
        }
        doc_i2 = from_v7_prediction(rec_i2, pred_i2)
        rels_i2 = {e.relation for e in doc_i2.edges}
        self.assertEqual(rels_i2, {"avyaya", "adhikarana"})
        self.assertTrue(validate_vkg(dump_vkg(doc_i2)).ok)

    def test_v74_emit_arthapatti_bridge(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine, VakyaAIBridge

        rec = {
            "text_slp1": "vAgvidAm varam nAradam paripapracCa vAlmIkiH",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "vAgvidAm", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:vAgvid:1", "pada_linga": "M", "pada_vibhakti": 6, "pada_vacana": 3, "ontology_classes": ["O1_HUMAN_DEVA", "O10_QUALITY_GUNA"], "vritti_flags": {"is_avyaya": False, "is_kridanta": True, "is_samasta_pada": True}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "varam", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:vara:1", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1, "ontology_classes": ["O10_QUALITY_GUNA"], "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "nAradam", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:nArada:1", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1, "ontology_classes": ["O1_HUMAN_DEVA"], "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "paripapracCa", "candidates": [{"pada_kind": "TINANTA", "tinanta": {"dhatu_id": "DHATU:06.0149", "root_slp1": "pracC", "upasargas_slp1": ["pari"], "lakara": "LIT", "purusha": 1, "vacana": 1, "abhihita_slot": "KARTA"}}]},
                {"token_id": "t4", "index": 4, "surface_slp1": "vAlmIkiH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:vAlmIki:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "ontology_classes": ["O1_HUMAN_DEVA"], "vritti_flags": {"is_avyaya": False}}}]},
            ],
        }
        pred_art = {
            "selected_cand_indices": [0, 0, 0, 0, 0],
            "virtual_nodes": [
                {"id": "e_jana", "stem": "jana", "linga": "m", "vacana": 3, "vibhakti": 6, "virtual": "arthapatti", "gloss": "implied visheshya via arthapatti"},
            ],
            "dag_edges": [
                {"src": 3, "dst": 4, "label": "KARTA", "rel_prob": 0.99},
                {"src": 3, "dst": 2, "label": "KARMA", "rel_prob": 0.98},
                {"src": 2, "dst": 1, "label": "VISHESHANA_ATTRIBUTIVE", "rel_prob": 0.95},
                {"src": 1, "dst": "e_jana", "label": "NIRDHARANA", "rel_prob": 0.92, "panini_rule": "2.3.41"},
                {"src": "e_jana", "dst": 0, "label": "VISHESHANA_ATTRIBUTIVE", "rel_prob": 1.0},
            ],
        }
        mini_dhatus = {
            "DHATU:06.0149": {"aupadeshika_slp1": "pra\\Ca~", "root_slp1": "pracC", "gana": 6, "padi": "P", "base_karmakatva": "DVIKARMAKA", "tier": "TIER_A_CORE"},
        }
        bridge = VakyaAIBridge(vidyut_engine=VidyutBridgeEngine(dhatu_meta=mini_dhatus))
        vkg = bridge.prediction_to_vkg(rec, pred_art, script="slp1")
        val, rcs = bridge.recompile_vkg(vkg, script="slp1")
        self.assertTrue(val.ok, [str(e) for e in val.errors])
        self.assertIn("virtual: arthapatti", vkg)
        self.assertIn("e2 -[sambandha]-> e_jana", vkg)
        self.assertIn("e_jana -[visheshana]-> e1", vkg)
        self.assertTrue(rcs[0]["validation"]["is_exact"], rcs[0])
        self.assertEqual(rcs[0]["validation"]["total"], 5)

    def test_v75_issue_0005_dsl_and_bridge_guarantees(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine, PORTABLE_NATIVE_LINGA

        ve = VidyutBridgeEngine(dhatu_meta={
            "DHATU:01.1137": {"aupadeshika_slp1": "ga\\mx~", "root_slp1": "gam", "gana": 1, "padi": "P", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
            "DHATU:06.0149": {"aupadeshika_slp1": "pra\\Ca~", "root_slp1": "pracC", "gana": 6, "padi": "P", "base_karmakatva": "DVIKARMAKA", "tier": "TIER_A_CORE"},
        })

        # 1. Panini 2.4.17 yogakzema stays neuter (N)
        self.assertEqual(PORTABLE_NATIVE_LINGA.get("yogakzema"), "n")

        # 2. WS-3C bridge hygiene: kaH -> kim M.1.1, mA -> AVY + asmad V2.1, te -> tad + yuzmad V4/V6, gurO -> guru M.7.1, -AnAm -> 6.3, -SaH -> AVY
        c_kah = ve.get_candidates("kaH")
        self.assertEqual(c_kah[0]["subanta"]["pratipadika_id"], "PRAT:kim:1")
        self.assertEqual((c_kah[0]["subanta"]["pada_linga"], c_kah[0]["subanta"]["pada_vibhakti"], c_kah[0]["subanta"]["pada_vacana"]), ("M", 1, 1))

        c_ma = ve.get_candidates("mA")
        self.assertTrue(any(c["subanta"]["vritti_flags"]["is_avyaya"] for c in c_ma))
        self.assertTrue(any(c["subanta"]["pratipadika_id"] == "PRAT:asmad:1" and c["subanta"]["pada_vibhakti"] == 2 for c in c_ma))

        c_te = ve.get_candidates("te")
        self.assertTrue(any(c["subanta"]["pratipadika_id"] == "PRAT:yuzmad:1" and c["subanta"]["pada_vibhakti"] == 6 for c in c_te))

        c_guro = ve.get_candidates("gurO")
        self.assertTrue(any(c["subanta"]["pratipadika_id"] == "PRAT:guru:1" and c["subanta"]["pada_vibhakti"] == 7 for c in c_guro))

        c_nitya = ve.get_candidates("nityABiyuktAnAm")
        self.assertTrue(all(c["subanta"]["pada_vibhakti"] == 6 and c["subanta"]["pada_vacana"] == 3 for c in c_nitya), c_nitya)

        c_ekashah = ve.get_candidates("ekaSaH")
        self.assertTrue(c_ekashah[0]["subanta"]["vritti_flags"]["is_avyaya"], c_ekashah)

        # Zero-width strip & WS-3D sandhi splits (8.3.34 + 6.1.114)
        rec_r113 = ve.build_vakya_record("cAritreRa\u200b ca ko yuktaH sarvaBUtezu ko hitaH | vidvAn kaH kaH samarTaSca kaScEkapriyadarSanaH ||")
        surfs = [t["surface_slp1"] for t in rec_r113["tokens"]]
        self.assertIn("kaH", surfs)
        self.assertIn("samarTaH", surfs)
        self.assertIn("ekapriyadarSanaH", surfs)

        # 3. tin_karmani @abhihita guard: ONLY V1 Karma gets @abhihita (NEVER V2 Anukta Karma or VIDHEYA_KARMA!)
        rec_dvik = {
            "text_slp1": "SizyeRa guruH praSnam pfcCyate",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "SizyeRa", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:Sizya:1", "pada_linga": "M", "pada_vibhakti": 3, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "guruH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:guru:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "praSnam", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:praSna:1", "pada_linga": "M", "pada_vibhakti": 2, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "pfcCyate", "candidates": [{"pada_kind": "TINANTA", "tinanta": {"dhatu_id": "DHATU:06.0149", "root_slp1": "pracC", "lakara": "LAT", "purusha": 1, "vacana": 1, "abhihita_slot": "KARMA"}}]},
            ],
        }
        pred_dvik = {
            "selected_cand_indices": [0, 0, 0, 0],
            "dag_edges": [
                {"src": 3, "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": 3, "dst": 1, "label": "GAUNA_KARMA", "rel_prob": 0.99},
                {"src": 3, "dst": 2, "label": "PRADHANA_KARMA", "rel_prob": 0.99},
            ],
        }
        doc_dvik = from_v7_prediction(rec_dvik, pred_dvik)
        self.assertTrue(validate_vkg(dump_vkg(doc_dvik)).ok)
        edge_by_tgt = {e.target_id: e for e in doc_dvik.edges}
        self.assertTrue(edge_by_tgt["e2"].props.get("abhihita"), "V1 karma guruH MUST be @abhihita")
        self.assertFalse(edge_by_tgt["e3"].props.get("abhihita"), "V2 anukta karma praSnam MUST NOT be @abhihita")

        # 4. Panini 3.4.67 sati_shatr keeps @abhihita on V7 karta
        rec_sati = {
            "text_slp1": "gurO AgacCati SizyAH uttizWanti",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "gurO", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:guru:1", "pada_linga": "M", "pada_vibhakti": 7, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "AgacCati", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:Agam:1", "pada_linga": "M", "pada_vibhakti": 7, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False, "is_kridanta": True}, "kridanta_spec": {"dhatu_id": "DHATU:01.1137", "root_slp1": "gam", "upasargas_slp1": ["A"], "krt_class": "shatr", "kridanta_class": "SHATRI"}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "SizyAH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:Sizya:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 3, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "uttizWanti", "candidates": [{"pada_kind": "TINANTA", "tinanta": {"dhatu_id": "DHATU:01.1077", "root_slp1": "sTA", "upasargas_slp1": ["ud"], "lakara": "LAT", "purusha": 1, "vacana": 3, "abhihita_slot": "KARTA"}}]},
            ],
        }
        pred_sati = {
            "selected_cand_indices": [0, 0, 0, 0],
            "dag_edges": [
                {"src": 3, "dst": 2, "label": "KARTA", "rel_prob": 0.99},
                {"src": 3, "dst": 1, "label": "SATI_SAPTAMI_FRAME", "rel_prob": 0.99},
                {"src": 1, "dst": 0, "label": "KARTA", "rel_prob": 0.99},
            ],
        }
        doc_sati = from_v7_prediction(rec_sati, pred_sati)
        self.assertTrue(validate_vkg(dump_vkg(doc_sati)).ok)
        sati_karta = [e for e in doc_sati.edges if e.source_id == "k1" and e.target_id == "e1"][0]
        self.assertTrue(sati_karta.props.get("abhihita"), "3.4.67 sati_shatr karta MUST carry @abhihita")

        # 5. WS-3D Single-Vakya Mahavakya virtual [asti] + ext:samuccaya + Rudha hita
        rec_maha = {
            "text_slp1": "kaH hitaH kaH samarTaH",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "kaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:kim:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "hitaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:hita:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False, "is_kridanta": True}, "kridanta_spec": {"dhatu_id": "DHATU:03.0011", "root_slp1": "DA", "krt_class": "kta", "kridanta_class": "KTA"}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "kaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:kim:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "samarTaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:samarTa:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
            ],
        }
        pred_maha = {
            "selected_cand_indices": [0, 0, 0, 0],
            "virtual_nodes": [
                {"id": "vk_asti_1", "kind": "kriya.sub", "clause": "sub", "dhatu": "02.0060", "root": "as", "manifest": "tin_kartari", "lakara": "Lat", "purusha": "prathama", "vacana": "sg", "virtual": "nitya_adhyahara"},
                {"id": "vk_asti_2", "kind": "kriya.primary", "dhatu": "02.0060", "root": "as", "manifest": "tin_kartari", "lakara": "Lat", "purusha": "prathama", "vacana": "sg", "virtual": "nitya_adhyahara"},
            ],
            "dag_edges": [
                {"src": "vk_asti_1", "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": "vk_asti_1", "dst": 1, "label": "VIDHEYA_VISHESHANA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": 2, "label": "KARTA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": 3, "label": "VIDHEYA_VISHESHANA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": "vk_asti_1", "label": "SAMUCCAYA", "rel_prob": 1.0},
            ],
        }
        doc_maha = from_v7_prediction(rec_maha, pred_maha)
        vkg_maha = dump_vkg(doc_maha)
        val_maha = validate_vkg(vkg_maha)
        self.assertTrue(val_maha.ok, [str(e) for e in val_maha.errors])
        self.assertEqual(sum(1 for n in doc_maha.nodes if n.kind == "kriya.primary"), 1)
        self.assertTrue(any(n.props.get("stem") == "hita" and n.kind == "entity" for n in doc_maha.nodes), "AMB-30 Rudha hita must be entity")
        self.assertTrue(any(e.relation == "ext:samuccaya" for e in doc_maha.edges), vkg_maha)

    def test_v75_review_edge_case_regressions(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine
        from vakyagraph_dsl import _infer_manifest_from_v7_cand

        ve = VidyutBridgeEngine(dhatu_meta={
            "DHATU:02.0059": {"aupadeshika_slp1": "vida~", "root_slp1": "vid", "gana": 2, "padi": "P", "base_karmakatva": "SAKARMAKA", "tier": "TIER_A_CORE"},
        })

        # 1. Neuter plural -Ani/-ARi OOV fallback (patrARi -> patra N.1/2.3)
        c_patrani = ve.get_candidates("patrARi")
        self.assertTrue(
            any(
                c["subanta"]["pratipadika_id"] == "PRAT:patra:1"
                and c["subanta"]["pada_linga"] == "N"
                and c["subanta"]["pada_vibhakti"] == 1
                and c["subanta"]["pada_vacana"] == 3
                for c in c_patrani
            ),
            c_patrani,
        )

        # 2. _infer_manifest_from_v7_cand: OTHER_KRIT and non-V1 KTA must NEVER default to kriya.primary krt_kta;
        # LYUT_GHAN_KTIN V1 maps to krt_lyut (not krt_kta)
        cand_other_krit = {
            "pada_kind": "SUBANTA",
            "subanta": {
                "pratipadika_id": "PRAT:Dan:1",
                "pada_linga": "M",
                "pada_vibhakti": 2,
                "pada_vacana": 1,
                "vritti_flags": {"is_avyaya": False, "is_kridanta": True},
                "kridanta_spec": {"dhatu_id": "DHATU:03.0024", "kridanta_class": "OTHER_KRIT"},
            },
        }
        self.assertEqual(_infer_manifest_from_v7_cand(cand_other_krit, is_primary=True), ("entity", ""))

        cand_lyut_v1 = {
            "pada_kind": "SUBANTA",
            "subanta": {
                "pratipadika_id": "PRAT:paW:1",
                "pada_linga": "N",
                "pada_vibhakti": 1,
                "pada_vacana": 1,
                "vritti_flags": {"is_avyaya": False, "is_kridanta": True},
                "kridanta_spec": {"dhatu_id": "DHATU:01.0381", "kridanta_class": "LYUT_GHAN_KTIN"},
            },
        }
        self.assertEqual(_infer_manifest_from_v7_cand(cand_lyut_v1, is_primary=True), ("kriya.primary", "krt_lyut"))

        cand_kta_v2 = {
            "pada_kind": "SUBANTA",
            "subanta": {
                "pratipadika_id": "PRAT:paW:1",
                "pada_linga": "N",
                "pada_vibhakti": 2,
                "pada_vacana": 1,
                "vritti_flags": {"is_avyaya": False, "is_kridanta": True},
                "kridanta_spec": {"dhatu_id": "DHATU:01.0381", "kridanta_class": "KTA"},
            },
        }
        self.assertEqual(_infer_manifest_from_v7_cand(cand_kta_v2, is_primary=True), ("kriya.visheshana", "krt_kta"))

        # 3. Plural Mahavakya virtual [santi] preserves vacana: pl and validates cleanly
        rec_pl = {
            "text_slp1": "ke vIrAH ke paRqitAH",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "ke", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:kim:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 3, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "vIrAH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:vIra:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 3, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "ke", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:kim:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 3, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "paRqitAH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:paRqita:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 3, "vritti_flags": {"is_avyaya": False}}}]},
            ],
        }
        pred_pl = {
            "selected_cand_indices": [0, 0, 0, 0],
            "virtual_nodes": [
                {"id": "vk_asti_1", "kind": "kriya.sub", "clause": "sub", "dhatu": "02.0060", "root": "as", "manifest": "tin_kartari", "lakara": "Lat", "purusha": "prathama", "vacana": "pl", "virtual": "nitya_adhyahara"},
                {"id": "vk_asti_2", "kind": "kriya.primary", "dhatu": "02.0060", "root": "as", "manifest": "tin_kartari", "lakara": "Lat", "purusha": "prathama", "vacana": "pl", "virtual": "nitya_adhyahara"},
            ],
            "dag_edges": [
                {"src": "vk_asti_1", "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": "vk_asti_1", "dst": 1, "label": "VIDHEYA_VISHESHANA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": 2, "label": "KARTA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": 3, "label": "VIDHEYA_VISHESHANA", "rel_prob": 0.99},
                {"src": "vk_asti_2", "dst": "vk_asti_1", "label": "SAMUCCAYA", "rel_prob": 1.0},
            ],
        }
        doc_pl = from_v7_prediction(rec_pl, pred_pl)
        vkg_pl = dump_vkg(doc_pl)
        val_pl = validate_vkg(vkg_pl)
        self.assertTrue(val_pl.ok, [str(e) for e in val_pl.errors])
        self.assertEqual([n.props.get("vacana") for n in doc_pl.nodes if n.kind.startswith("kriya.")], ["pl", "pl"])
        self.assertEqual(doc_pl.meta.get("ai_model"), "PaniniGraph-v7.5")

    def test_v76_paninian_generalization_and_pure_semantic_recompile(self) -> None:
        from vakya_ai_bridge import VidyutBridgeEngine, to_slp1, normalize_final_anusvara_slp1
        from vakyagraph_dsl import validate_vkg, dump_vkg, from_v7_prediction

        # 1. Pure-semantic .ssl validation & Vidyut forward recompilation on ALL 16 gold fixtures (ISSUE-0001..0006)
        dm_path = Path("/home/samarth/AIExp/samskrit-ml/artifacts/profiles/dhatu_meta.json")
        if dm_path.exists():
            dm = json.loads(dm_path.read_text(encoding="utf-8"))
            ve = VidyutBridgeEngine(dhatu_meta=dm)
            fixtures = sorted((REPO_ROOT / "issues" / "fixtures").glob("ISSUE-000*_gold.ssl"))
            self.assertGreaterEqual(len(fixtures), 6)
            total_vakyas = 0
            for fp in fixtures:
                res = validate_vkg(fp.read_text(encoding="utf-8"))
                self.assertTrue(res.ok, f"{fp.name}: {[str(e) for e in res.errors]}")
                self.assertEqual(len(res.warnings), 0, f"{fp.name} warnings: {[str(w) for w in res.warnings]}")
                for doc in res.docs:
                    total_vakyas += 1
                    sem_ssl = dump_vkg(doc, include_observed=False)
                    res_sem = validate_vkg(sem_ssl)
                    self.assertTrue(res_sem.ok, f"Pure semantic invalid for {doc.meta.get('sample_id')}")
                    self.assertEqual(len(res_sem.warnings), 0)
                    rec = ve.recompile_doc(res_sem.docs[0], script="slp1")
                    orig_surfs = {
                        n.id: normalize_final_anusvara_slp1(to_slp1(str(n.props.get("surface") or n.props.get("norm") or "")))
                        for n in doc.nodes
                        if not n.props.get("virtual") and (n.props.get("surface") or n.props.get("norm"))
                    }
                    for tr in rec["trace"]:
                        nid = tr["node_id"]
                        nd = next(n for n in res_sem.docs[0].nodes if n.id == nid)
                        if nd.props.get("virtual"):
                            continue
                        got = normalize_final_anusvara_slp1(to_slp1(tr["manifested_slp1"]))
                        self.assertTrue(got, f"Empty recompilation for {nid} in {doc.meta.get('sample_id')}")
                        if nid in orig_surfs:
                            self.assertEqual(
                                got, orig_surfs[nid],
                                f"Recompile diff on {doc.meta.get('sample_id')} {nid}: got={got} expected={orig_surfs[nid]}",
                            )
            self.assertEqual(total_vakyas, 16)

        # 2. Gap 6 OOV -am dual-gender contract (M.2.1 + N.2.1 + N.1.1)
        ve_min = VidyutBridgeEngine(dhatu_meta={
            "DHATU:04.0086": {"aupadeshika_slp1": "kru\\Da~", "root_slp1": "kruD", "gana": 4, "padi": "P", "base_karmakatva": "AKARMAKA", "tier": "TIER_A_CORE"},
        })
        oov_am = ve_min.get_candidates("zxyqvam")
        combos = {(c["subanta"]["pada_linga"], c["subanta"]["pada_vibhakti"], c["subanta"]["pada_vacana"]) for c in oov_am if c.get("pada_kind") == "SUBANTA"}
        self.assertIn(("M", 2, 1), combos)
        self.assertIn(("N", 2, 1), combos)
        self.assertIn(("N", 1, 1), combos)

        # 3. 1.4.38 Upasarga valency override & universal Kosha Bahuvrihi (zero static whitelist)
        sys.path.insert(0, str(REPO_ROOT / "pipeline"))
        from v7_node_featurizer import compute_effective_karmakatva
        dm_test = {
            "DHATU:04.0086": {"root_slp1": "kruD", "aupadeshika_slp1": "kru\\Da~", "base_karmakatva": "AKARMAKA"},
            "DHATU:04.0094": {"root_slp1": "druh", "aupadeshika_slp1": "dru\\ha~", "base_karmakatva": "AKARMAKA"},
            "DHATU:01.1160": {"root_slp1": "vas", "aupadeshika_slp1": "va\\sa~", "base_karmakatva": "AKARMAKA"},
        }
        self.assertEqual(compute_effective_karmakatva("DHATU:04.0086", [], [], dm_test), "AKARMAKA")
        self.assertEqual(compute_effective_karmakatva("DHATU:04.0086", ["sam"], [], dm_test), "SAKARMAKA")
        self.assertEqual(compute_effective_karmakatva("DHATU:04.0094", ["aBi"], [], dm_test), "SAKARMAKA")
        self.assertEqual(compute_effective_karmakatva("DHATU:01.1160", ["upa"], [], dm_test), "SAKARMAKA")

        # 4. Contrastive negation virtual: anushanga normalizes lakara (LAT -> Lat) & validates cleanly
        rec_anush = {
            "text_slp1": "DarmaH eva varDate na aDarmaH",
            "tokens": [
                {"token_id": "t0", "index": 0, "surface_slp1": "DarmaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:Darma:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
                {"token_id": "t1", "index": 1, "surface_slp1": "eva", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:eva:1", "pada_linga": "AVY", "pada_vibhakti": 0, "pada_vacana": 0, "vritti_flags": {"is_avyaya": True}}}]},
                {"token_id": "t2", "index": 2, "surface_slp1": "varDate", "candidates": [{"pada_kind": "TINANTA", "tinanta": {"dhatu_id": "DHATU:01.0863", "root_slp1": "vfD", "lakara": "LAT", "purusha": 1, "vacana": 1, "abhihita_slot": "KARTA"}}]},
                {"token_id": "t3", "index": 3, "surface_slp1": "na", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:na:1", "pada_linga": "AVY", "pada_vibhakti": 0, "pada_vacana": 0, "vritti_flags": {"is_avyaya": True}}}]},
                {"token_id": "t4", "index": 4, "surface_slp1": "aDarmaH", "candidates": [{"pada_kind": "SUBANTA", "subanta": {"pratipadika_id": "PRAT:aDarma:1", "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1, "vritti_flags": {"is_avyaya": False}}}]},
            ],
        }
        pred_anush = {
            "selected_cand_indices": [0, 0, 0, 0, 0],
            "virtual_nodes": [
                {"id": "vk_anushanga_1", "kind": "kriya.primary", "dhatu": "01.0863", "root": "vfD", "manifest": "tin_kartari", "lakara": "LAT", "purusha": "prathama", "vacana": "sg", "virtual": "anushanga"},
            ],
            "dag_edges": [
                {"src": "vk_anushanga_1", "dst": 2, "label": "SAMUCCAYA", "rel_prob": 1.0},
                {"src": 2, "dst": 0, "label": "KARTA", "rel_prob": 0.99},
                {"src": 0, "dst": 1, "label": "PARTICLE_FOCUS", "rel_prob": 0.99},
                {"src": "vk_anushanga_1", "dst": 4, "label": "KARTA", "rel_prob": 0.99},
                {"src": "vk_anushanga_1", "dst": 3, "label": "NEGATION_NA_MA", "rel_prob": 0.99},
            ],
        }
        doc_anush = from_v7_prediction(rec_anush, pred_anush)
        val_anush = validate_vkg(dump_vkg(doc_anush))
        self.assertTrue(val_anush.ok, [str(e) for e in val_anush.errors])
        vk_node = next(n for n in doc_anush.nodes if n.props.get("virtual") == "anushanga")
        self.assertEqual(vk_node.props.get("lakara"), "Lat")

    def test_v76_review_edge_case_regressions(self) -> None:
        """Lock in v7.6 review fixes across L1 bridge, featurizer, and L2 solver."""
        from vakya_ai_bridge import VidyutBridgeEngine
        sys.path.insert(0, str(REPO_ROOT / "pipeline"))
        from v7_node_featurizer import featurize_v7_node, LINGA_BASE_TO_ID

        dm_path = Path("/home/samarth/AIExp/samskrit-ml/artifacts/profiles/dhatu_meta.json")
        ont_path = Path("/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m/amarakosha_ontology.json")
        if not (dm_path.exists() and ont_path.exists()):
            return
        dm = json.loads(dm_path.read_text(encoding="utf-8"))
        ont = json.loads(ont_path.read_text(encoding="utf-8"))
        ve = VidyutBridgeEngine(dhatu_meta=dm, ont_map=ont)

        # 1. rAmaH & asuram must rank basic nominal [0] ahead of rare pur=2/3 TINANTA homographs (rA LAT 1PL, sur LAN 1SG)
        c_rama = ve.get_candidates("rAmaH", max_cands=6)
        self.assertEqual(c_rama[0]["pada_kind"], "SUBANTA")
        self.assertEqual(c_rama[0]["subanta"]["pratipadika_id"], "PRAT:rAma:1")
        c_asura = ve.get_candidates("asuram", max_cands=6)
        self.assertEqual(c_asura[0]["pada_kind"], "SUBANTA")
        self.assertEqual(c_asura[0]["subanta"]["pratipadika_id"], "PRAT:asura:1")

        # 2. SravaRam (Sru + lyu~w) must strip Vidyut tilde & carry Nitya-Napumsaka (3.3.115) base_linga=N
        c_sru = ve.get_candidates("SravaRam", max_cands=10)
        lyut_sru = [
            c for c in c_sru
            if c.get("pada_kind") == "SUBANTA"
            and ((c.get("subanta") or {}).get("kridanta_spec") or {}).get("kridanta_class") == "LYUT_GHAN_KTIN"
            and (c.get("subanta") or {}).get("pada_linga") == "N"
        ]
        self.assertTrue(lyut_sru, "SravaRam must expose Neuter LYUT_GHAN_KTIN candidate")
        self.assertEqual(lyut_sru[0]["subanta"]["pratipadika_linga"], "N")
        nd_ly = featurize_v7_node({"surface_slp1": "SravaRam"}, lyut_sru[0], {}, {}, ont, dm)
        self.assertEqual(nd_ly["node_linga_base"], int(LINGA_BASE_TO_ID["N"]))

        # 3. OOV -am dual-gender contract: pratipadika_linga must be TRI so Akarmaka/[asti] selects N.1.1 (zero orphans)
        c_oov = ve.get_candidates("zyxwvutam", max_cands=6)
        self.assertTrue(all(c["subanta"]["pratipadika_linga"] == "TRI" for c in c_oov if c.get("pada_kind") == "SUBANTA"))

        # 4. Arsha -ate fallback (jayate <- ji 01.0642) must backfill canonical root_slp1='ji'
        c_jay = ve.get_candidates("jayate", max_cands=6)
        t_jay = [c for c in c_jay if c.get("pada_kind") == "TINANTA"]
        self.assertTrue(t_jay)
        self.assertEqual(t_jay[0]["tinanta"].get("root_slp1"), "ji")


if __name__ == "__main__":
    unittest.main()
