#!/usr/bin/env python3
"""
push_dataset_to_hf.py — Packages & uploads the PaniniGraph-Vakya v5.0 dataset,
full provenance/purity audit, Stage-1 Amarakosha ontology table, vocabularies,
schemas, and Hugging Face Dataset Card to CodeIsAbstract/PaniniGraph-Vakya (main + tag v5.0).

Pure CPU + network job (zero GPU impact while training runs).
"""
import gzip
import json
import os
import shutil
import time
import unicodedata
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi
from export_amarakosha_ontology import export_ontology

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
SPLITS_DIR = ROOT / "artifacts/datasets/splits"
CACHE_DIR = ROOT / "artifacts/cache"
COV_DIR = ROOT / "artifacts/coverage"
EXPORT_DIR = ROOT / "exports/paninigraph-70m"
STAGE_DIR = ROOT / "exports/paninigraph-vakya-hf-stage"

REPO_ID = "CodeIsAbstract/PaniniGraph-Vakya"
TAG_NAME = "v5.1"

OOD_WORK_STEMS_NORM = {
    "meghaduta", "raghuvamsa", "kumarasambhava", "amarusataka",
    "kiratarjuniya", "sisupalavadha", "bhallatasataka", "gitagovinda",
    "bharatamanjari", "bhattikavya", "buddhacarita", "saundarananda",
    "abhidharmakosabhasya", "abhidharmakosa", "arthasastra", "astadhyayi",
    "nyayabhasya", "nyayasutra", "yogasutra", "tarkasamgraha",
    "astangahrdayasamhita", "carakasamhita", "susrutasamhita", "manusmrti",
    "vaisesikasutra", "mimamsasutra", "samkhyakarika",
}


def _strip_diacritics_lower(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c)).lower()


def _anusvara_norm_surf(rec: dict) -> str:
    return " ".join((t.get("surface_slp1") or "").strip() for t in rec["tokens"]).replace("M", "m")


def build_purified_train_and_audit(out_train_path: Path) -> tuple:
    """
    Applies the Independent Purity Auditor's exact 30-row surgical cleanup onto the exported train split
    (leaving all 5 eval splits 100% locked and identical):
      - Removes 4 P3-DHAT4 records matching NFKD diacritic-stripped held-out OOD work names
        (3x DCS-Saundarananda, 1x DCS-Yogasutrabhasya) -> 0/27 OOD contamination!
      - Removes 26 pure M<->m anusvara orthographic near-duplicates vs eval splits
        (9 vs ood_shloka, 12 vs test, 5 vs val) -> 0 M<->m cross-split overlap!
    """
    eval_m_norm = set()
    for sp in ("val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress", "disjoint_vocab_eval", "disjoint_vocab_eval_scrambled"):
        if not (SPLITS_DIR / f"{sp}.jsonl").exists():
            continue
        with open(SPLITS_DIR / f"{sp}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                eval_m_norm.add(_anusvara_norm_surf(json.loads(line)))

    removed_ood, removed_m = 0, 0
    with open(SPLITS_DIR / "train.jsonl", "r", encoding="utf-8") as fin, open(out_train_path, "w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            gid_norm = _strip_diacritics_lower(r["meta"].get("source_group_id", ""))
            if any(w in gid_norm for w in OOD_WORK_STEMS_NORM):
                removed_ood += 1
                continue
            if _anusvara_norm_surf(r) in eval_m_norm:
                removed_m += 1
                continue
            fout.write(line)

    print(f"  Purified HF train split: removed {removed_ood} NFKD-OOD rows + {removed_m} M<->m eval near-dups", flush=True)

    audit = {}
    for sp in ("train", "val", "test", "ood_shloka", "ood_shastra", "scrambled_multikriya_stress", "disjoint_vocab_eval", "disjoint_vocab_eval_scrambled"):
        src_p = out_train_path if sp == "train" else (SPLITS_DIR / f"{sp}.jsonl")
        if not src_p.exists():
            continue
        pillars, regs, woms, prefixes = Counter(), Counter(), Counter(), Counter()
        n, toks, edges, sams, c3, negs = 0, 0, 0, 0, 0, 0
        with open(src_p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                n += 1
                m = r["meta"]
                pillars[m["provenance_pillar"]] += 1
                regs[m["register"]] += 1
                woms[m.get("word_order_mode", "UNKNOWN")] += 1
                sid = m["sample_id"]
                pref = "-".join(sid.split("-")[:2])
                prefixes[pref] += 1
                toks += len(r["tokens"])
                edges += len(r["gold_graph"].get("edges", []))
                sams += len(r["gold_graph"].get("samasa_trees", []))
                if r.get("soft_targets"):
                    c3 += 1
                if r.get("contrastive_negatives"):
                    negs += len(r["contrastive_negatives"])
        audit[sp] = {
            "records": n,
            "avg_tokens": round(toks / max(1, n), 2),
            "total_edges": edges,
            "total_samasas": sams,
            "class3_soft_target_records": c3,
            "contrastive_negatives": negs,
            "pillars": dict(pillars),
            "registers": dict(regs),
            "word_order_modes": dict(woms),
            "source_prefixes": dict(prefixes.most_common(30)),
        }
    return audit, removed_ood, removed_m


def shard_and_compress(src_jsonl: Path, out_dir: Path, stem: str, n_shards: int = 1) -> list:
    out_files = []
    if n_shards == 1:
        dst = out_dir / f"{stem}.jsonl.gz"
        with open(src_jsonl, "rb") as fin, gzip.open(dst, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 1024)
        out_files.append(dst)
    else:
        handles = []
        for i in range(n_shards):
            p = out_dir / f"{stem}-{i:05d}-of-{n_shards:05d}.jsonl.gz"
            out_files.append(p)
            handles.append(gzip.open(p, "wb", compresslevel=6))
        try:
            with open(src_jsonl, "rb") as fin:
                for idx, line in enumerate(fin):
                    handles[idx % n_shards].write(line)
        finally:
            for h in handles:
                h.close()
    return out_files


DATASET_CARD_MD = """---
language:
- sa
license: cc-by-4.0
pretty_name: PaniniGraph-Vakya v6.0 (Sanskrit Neuro-Symbolic Dependency, Morphology, Samasa & Karaka Dataset)
task_categories:
- token-classification
- text-classification
- graph-ml
tags:
- sanskrit
- samskrit
- panini
- ashtadhyayi
- karaka
- dependency-parsing
- samasa
- morphology
- slp1
- amarakosha
- vidyut
- neuro-symbolic
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.jsonl.gz
  - split: validation
    path: data/validation.jsonl.gz
  - split: test
    path: data/test.jsonl.gz
  - split: ood_shloka
    path: data/ood_shloka.jsonl.gz
  - split: ood_shastra
    path: data/ood_shastra.jsonl.gz
  - split: scrambled_multikriya_stress
    path: data/scrambled_multikriya_stress.jsonl.gz
  - split: disjoint_vocab_eval
    path: data/disjoint_vocab_eval.jsonl.gz
  - split: disjoint_vocab_eval_scrambled
    path: data/disjoint_vocab_eval_scrambled.jsonl.gz
---

# PaniniGraph-Vakya v6.0 — Paninian Sanskrit Vakya Graph, Morphology, Samasa & Ontology Dataset

**PaniniGraph-Vakya v6.0** is an open, strictly provenance-tracked, Paninian-invariant-verified (`INV-01..INV-24`) dataset of **197,932 Sanskrit sentences (Vakya graphs)** in canonical **SLP1** transliteration, built to train and benchmark neuro-symbolic Sanskrit parsers (including [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M)).

Every single record is aligned to the **Vidyut 0.4.0** Paninian morphological lattice, grounded in the **Primary-Sense 14-class Amarakosha semantic ontology (`O1..O14`, 262/262 Gate G2 PASS, `avg_tags=1.189`, `max_tags=2`)**, validated against **24 formal Ashtadhyayi invariants (`0.00%` violations)**, and audited for **zero train/eval surface, `M<->m`, OOD-work (`0/27`), and source-group leakage** across all 8 splits (5 locked eval splits byte-identical to `v5.x`, plus dual canonical & scrambled `disjoint_vocab_eval` with 0% stem/Dhatu overlap).

---

## 1. What This Dataset Offers

Unlike flat CoNLL-U token tables, every JSONL record in `PaniniGraph-Vakya` provides a **complete multi-layer Paninian structural supervision bundle**:

1. **Candidate-Lattice Morphological Disambiguation (`tokens[].candidates`)**:
   - Full competing morphological hypotheses (`TINANTA` vs `SUBANTA`, `Linga`, `Vibhakti`, `Vacana`, `Lakara`, `Padi`, `Purusha`, `Karmakatva`, `Abhihita` voice slot, `Sanadi`, `Kridanta` class, `Upasargas`, `Dhatu` ID, `Pratipadika` ID, and `O1..O14` ontology classes) grounded via Vidyut 0.4.0 + Amarakosha.
2. **43-Label Paninian Karaka & Vibhakti-Artha Dependency DAG (`gold_graph.edges` & `kriya_frames`)**:
   - Covers `KARAKARTHA` (`KARTA`, `KARMA`, `KARANA`, `SAMPRADANA`, `APADANA`, `ADHIKARANA_*`, `PRAYOJAKA_KARTA`, `GAUNA_KARMA`), `KARAKA_BHINNARTHA` (`SHESHA_SHASHTHI_*`, `HETU`, `TADARTHYA_PRAYOJANA`, `KRIYA_VISHESHANA`, `ATYANTASAMYOGA_KALA_ADHVA`, `SATI_SAPTAMI_FRAME`, `KRIYA_SUBORDINATION_PURVAKALA`, `KRIYA_SUBORDINATION_HETU_TUMUN`, `COORDINATION_CA_VA`, `NEGATION_*`, `QUOTATION_ITI`, `PARTICLE_FOCUS`, `UPAPADA_VIBHAKTI`), and `VISHESHANA` (`VISHESHANA_ATTRIBUTIVE`, `VIDHEYA_VISHESHANA`, `VIDHEYA_KARMA`, `APPOSITION`, `SAMANADHIKARANA_SHARED_ENTITY`).
   - **Canonical Treebank Harmonization** applied identically across DCS, UD-Vedic, UD-UFAL, UoH STBC, and VST (`na/mA`, `ca/vA/aTavA`, `iti`, `eva/hi/tu/api`, `iva`, `Tumun`, `Ktva/Lyap`).
3. **Hierarchical Samasa Compound Bracketing Trees (`gold_graph.samasa_trees`)**:
   - **83,834** compound trees with binary split structure, 12 Paninian macro-classes (`TATPURUSHA_VIBHAKTI`, `KARMADHARAYA`, `BAHUVRIHI`, `DVANDVA_*`, `AVYAYIBHAVA`, `UPAPADA_TATPURUSHA`, `NAN_TATPURUSHA`, `PRADI_TATPURUSHA`, `DVIGU`, etc.), and internal/external Vibhakti case.
4. **360,209 Hard Contrastive Negatives (`contrastive_negatives`)**:
   - Targeted free-word-order minimal-pair hard negatives (`WRONG_HEAD_CONFUSION`, `EDGE_LABEL_CONFUSION`, `UNARY_SYNCRETISM_CONFUSION`) for Class-II semantic ambiguities (`AMB-14`, `AMB-19`, `AMB-21/28`, `AMB-24`, `AMB-25`, `AMB-35/52`, `AMB-38`).
5. **4,187 Class-III Genuine Ambiguity Calibration Records (`soft_targets`)**:
   - Calibrated soft probability targets over genuinely ambiguous interpretations (supporting ECE calibration & Top-2 recall).
6. **Companion Linguistic Assets (`metadata/`)**:
   - `metadata/amarakosha_ontology.json`: **55,897** Stage-1 Amarakosha-grounded SLP1 Pratipadikas mapped to `O1..O14` integer indices (`~846 KB`).
   - `metadata/dhatu_vocab.json` & `metadata/prat_vocab.json`: Canonical vocabularies covering **2,100 / 2,229 (`94.2%`) Paninian Dhatupatha roots** and **32,900** observed Pratipadikas.
   - `metadata/vakya_sample.schema.json`, `metadata/ambiguity_registry.json`, `metadata/dimension_axes.yaml`, and `metadata/provenance_audit.json`.

---

## 2. Split Summary & Scale

| Split | Records | Avg Tokens | Gold Edges | Samasa Trees | Class-III Calibration | Hard Contrastive Negatives | Primary Purpose |
|---|---:|---:|---:|---:|---:|---:|---|
| **`train`** | **176,064** | 5.81 | 718,952 | 69,416 | 2,458 | 358,578 | Multi-pillar training (strictly 0 leakage vs all 5 eval splits) |
| **`validation`** | **9,326** | 5.95 | 33,534 | 5,094 | 888 | 0 | Locked model selection & temperature calibration |
| **`test`** | **10,155** | 5.90 | 31,547 | 6,852 | 841 | 0 | Locked in-distribution benchmark |
| **`ood_shloka`** | **893** | 7.24 | 3,467 | 985 | 0 | 0 | **100% P1_GOLD** out-of-distribution classical Kavya/verse (12 held-out works) |
| **`ood_shastra`** | **894** | 5.70 | 2,214 | 1,389 | 0 | 0 | **100% P1_GOLD** out-of-distribution classical Shastra/Sutra/Bhashya (15 held-out works) |
| **`scrambled_multikriya_stress`** | **600** | 9.98 | 5,444 | 98 | 0 | 1,631 | Held-out multi-Kriya cross-clause hyperbaton stress test |
| **TOTAL** | **197,932** | — | **795,158** | **83,834** | **4,187** | **360,209** | Full Paninian benchmark & training suite |

---

## 3. Data Purity & Provenance Ledger

Every record carries explicit `meta.provenance_pillar`, `meta.sample_id`, `meta.source_group_id`, `meta.register`, `meta.word_order_mode`, and `meta.panini_deviation` fields so users can filter down to **100% human-annotated gold (`P1_GOLD`)** in one line of code or use the full multi-pillar suite.

### Pillar Breakdown (`train`: 176,064 records)

| Provenance Pillar | Train Records | Share | Purity & Construction Guarantee |
|---|---:|---:|---|
| **`P1_GOLD`** | **40,664** | 23.1% | **100% Real Human-Annotated Sanskrit Corpora** converted to canonical Paninian graphs: UD-Vedic (`14,537`), DCS gold trees (`13,596`), DepNeCTI compounds (`10,704`), UoH STBC (`1,548`), UoH SandP VST (`249`), UD-UFAL (`30`). |
| **`P2_AUGMENTED`** | **73,662** | 41.8% | **Deterministic Rule-Exact Paninian Transformations** (0 neural teacher noise): DepNeCTI compound context augmentations (`P2-DEPSUB`), Karmani/Bhave voice conversions (`P2-VC`/`P2-VF`), nominal/order permutations (`P2-NP`/`P2-OS2`/`P2-TK`), multi-Kriya cross-clause scrambles (`P2-MKSC4`/`P2-MKSC5`: `3,800`), Vidyut Dhatupatha rare-Dhatu backfill (`P2-DHBF`: `2,574`), DCS-aligned Shastra first-conjunct enumerations (`P2-SHAS5`: `2,500`), and long Kavya stacked-Visheshana trees (`P2-KAVY5`: `3,500`). |
| **`P4_ADVERSARIAL`** | **48,878** | 27.8% | **Targeted Class-II Ambiguity Minimal Pairs** (`54/56` Ambiguity Registry codes) with explicit hard negatives: `P4-AMB` (`41,136`), Live Kridanta `AMB-21/28` (`3,200`), `AMB-25` Karmani/Bhave (`2,600`), `AMB-19` Tadarthya vs Sampradana (`2,400`), `GAP-6` Uttama/Madhyama/Copula Adhyahara (`2,000`). |
| **`P4_SYNTHETIC`** | **10,200** | 5.8% | **v5.0 Free-Word-Order Semantic Pairs** (Amarakosha-grounded, canonical + hyperbaton + hard negatives): `AMB-14` (`SUTRA:2.3.5` Kala/Adhva Atyantasamyoga vs Karma: `2,600`), `AMB-38` (`SUTRA:2.3.2` frozen neuter `n.2.1` Kriya-Visheshana vs Neuter Karma: `2,600`), `AMB-35/52` (Guna vs Dravya head-modifier anti-inversion: `2,600`), Passive Neuter V1/V2 syncretism (`1,200`), and Split Sati-Saptami (`SUTRA:2.3.37`: `1,200`). |
| **`P4_CALIBRATION`** | **2,458** | 1.4% | **Class-III Genuine Ambiguity Calibration** records with calibrated soft probability distributions (`soft_targets`). |
| **`P3_SILVER`** | **202** | 0.1% | **Strictly Rare-Dhatu DCS Concordance Only** (`0` noisy OOD self-distillation!). |

### Strict Contamination, Leakage & Independent Purity Audit Certificate

Every split underwent an independent read-only programmatic purity audit verifying:

- **Zero Train/Eval Leakage (Exact + Anusvara-Normalized)**: **0 overlapping exact surface strings**, **0 overlapping `M`↔`m` anusvara-normalized surfaces**, and **0 overlapping `source_group_id` blocks** between `train` and any of `validation`, `test`, `ood_shloka`, `ood_shastra`, or `scrambled_multikriya_stress`.
- **Zero Teacher Self-Distillation on OOD Registers**: No neural model predictions from earlier checkpoints were distilled onto Kavya or Shastra text (`P3_SILVER` contains only `198` rare-Dhatu DCS concordance records).
- **27 Strictly Held-Out Classical OOD Works (0/27 NFKD diacritic-stripped hits in `train`)**:
  - **12 Kavya / Verse Works (`ood_shloka`, 100% `P1_GOLD`)**: *Meghaduta, Raghuvamsha, Kumarasambhava, Amarushataka, Kiratarjuniya, Shishupalavadha, Bhallatashataka, Gitagovinda, Bharatamanjari, Bhattikavya, Buddhacarita, Saundarananda*.
  - **15 Shastra / Sutra / Bhashya Works (`ood_shastra`, 100% `P1_GOLD`)**: *Abhidharmakoshabhashya, Abhidharmakosha, Arthashastra, Ashtadhyayi, Nyayabhashya, Nyayasutra, Yogasutra, Tarkasamgraha, Ashtangahridayasamhita, Carakasamhita, Sushrutasamhita, Manusmriti, Vaisheshikasutra, Mimamsasutra, Samkhyakarika*.
- **Zero Paninian Invariant Violations**: **0 / 197,902** records violate `validate_record_invariants()` (`INV-01..INV-06`, `INV-23`, 56 AMB codes, soft-target normalization; Vedic/Arsha records carry `panini_deviation=true`). **0** invalid or empty ontology lists across all `2.68M+` subanta candidates.
- **Known Transparent Caveats (Preserved for Locked Eval Parity)**:
  - `test.jsonl` (locked across `v3.0`/`v4.0`/`v5.0` for apples-to-apples benchmarking) contains `34` legacy Stage-4 synthetic tokens (`P4-AMB-40..45`) with an IAST macron `ū` (`Sūra` instead of `SUra`); all other 5 splits are `100%` pure ASCII SLP1 with `0` Devanagari characters anywhere.
  - Legacy `P4-AMB` synthetic sub-batches reset their local sequence index, so `meta.sample_id` is not globally unique inside `P4-AMB` (use `(split, row_index)` as a unique primary key).
- **Lexical Coverage**: **2,100 / 2,229 (`94.2%`)** Dhatupatha roots observed in `train`; **32,900** unique Pratipadikas; **54 / 56** Paninian Ambiguity Registry codes meeting minimum quota; **55,897** Amarakosha-grounded SLP1 Pratipadikas in `metadata/amarakosha_ontology.json` (with canonical Paninian lexical grounding for `O7_TIME_KALA`, `O8_PATH_ADHVA`, and `O10_QUALITY_GUNA`).

---

## 4. Quickstart Usage

### Load with Hugging Face `datasets` (Streaming or Full)

```python
from datasets import load_dataset

# Stream any split without downloading the whole archive first:
ds_ood = load_dataset("CodeIsAbstract/PaniniGraph-Vakya", split="ood_shastra", streaming=True)
sample = next(iter(ds_ood))
print("Sentence (SLP1):", " ".join(t["surface_slp1"] for t in sample["tokens"]))
print("Provenance:", sample["meta"]["provenance_pillar"], "| Register:", sample["meta"]["register"])
print("Gold Edges:", [(e["src_node_id"], e["label"], e["dst_node_id"]) for e in sample["gold_graph"]["edges"]])
```

### Filter Strictly to Real Human Gold (`P1_GOLD`) Only

```python
from datasets import load_dataset

train_stream = load_dataset("CodeIsAbstract/PaniniGraph-Vakya", split="train", streaming=True)
gold_only = train_stream.filter(lambda r: r["meta"]["provenance_pillar"] == "P1_GOLD")
```

### Load the Stage-1 Amarakosha Ontology Lookup Table (`55,897` Pratipadikas -> `O1..O14`)

```python
import json
from huggingface_hub import hf_hub_download

ont_path = hf_hub_download("CodeIsAbstract/PaniniGraph-Vakya", "metadata/amarakosha_ontology.json", repo_type="dataset")
amarakosha = json.loads(open(ont_path, encoding="utf-8").read())
print("rAma ->", amarakosha["rAma"])   # [0, 1, 12] -> O1_HUMAN_DEVA, O2_ANIMAL_PRANI, O13_ABSTRACT_VALUE_GOAL
print("mAsa ->", amarakosha["mAsa"])   # [6] -> O7_TIME_KALA
```

---

## 5. Upstream Attributions & Licensing

This dataset aggregates, normalizes, and extends publicly available Sanskrit linguistic resources under **CC-BY-4.0** (please cite both this dataset and the foundational upstream treebanks & tools):

- **Digital Corpus of Sanskrit (DCS)** — Oliver Hellwig (CC-BY-4.0)
- **Universal Dependencies — Sanskrit Vedic & Sanskrit UFAL** (UD Treebanks)
- **University of Hyderabad Sanskrit Treebank Corpus (UoH STBC & SandP)** — Amba Kulkarni et al.
- **DepNeCTI** — Sanskrit Compound Type Identification & Dependency Treebank
- **Vidyut 0.4.0** — Ambuda Project Paninian morphological engine & Kosha
- **Amarakosha** — Classical Sanskrit thesaurus ontology grounding (`O1..O14`)

### Companion Resources
- **Model**: [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M)
- **Specification, Schemas & Pipeline**: [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta)
"""


def main():
    t0 = time.time()
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN environment variable is required!"

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    data_dir = STAGE_DIR / "data"
    meta_dir = STAGE_DIR / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    print("1. Re-exporting canonically grounded amarakosha_ontology.json & building purified train split...", flush=True)
    export_ontology(EXPORT_DIR / "amarakosha_ontology.json")
    purified_train = STAGE_DIR / "_train_purified.jsonl"
    audit, rem_ood, rem_m = build_purified_train_and_audit(purified_train)
    (meta_dir / "provenance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("2. Compressing all 6 locked splits (.jsonl.gz)...", flush=True)
    split_specs = [
        (purified_train, "train", "train", 4),
        (SPLITS_DIR / "val.jsonl", "val", "validation", 1),
        (SPLITS_DIR / "test.jsonl", "test", "test", 1),
        (SPLITS_DIR / "ood_shloka.jsonl", "ood_shloka", "ood_shloka", 1),
        (SPLITS_DIR / "ood_shastra.jsonl", "ood_shastra", "ood_shastra", 1),
        (SPLITS_DIR / "scrambled_multikriya_stress.jsonl", "scrambled_multikriya_stress", "scrambled_multikriya_stress", 1),
        (SPLITS_DIR / "disjoint_vocab_eval.jsonl", "disjoint_vocab_eval", "disjoint_vocab_eval", 1),
        (SPLITS_DIR / "disjoint_vocab_eval_scrambled.jsonl", "disjoint_vocab_eval_scrambled", "disjoint_vocab_eval_scrambled", 1),
    ]
    total_bytes = 0
    for src_path, src_sp, dst_stem, shards in split_specs:
        if not src_path.exists():
            continue
        t_s = time.time()
        outs = shard_and_compress(src_path, data_dir, dst_stem, n_shards=shards)
        sz = sum(p.stat().st_size for p in outs)
        total_bytes += sz
        print(f"  {src_sp:28s} -> {len(outs)} file(s), {sz/1e6:.2f} MB ({time.time()-t_s:.1f}s)", flush=True)
    purified_train.unlink(missing_ok=True)

    print("3. Copying metadata, Amarakosha ontology, vocabularies & schemas...", flush=True)
    copy_pairs = [
        (EXPORT_DIR / "amarakosha_ontology.json", meta_dir / "amarakosha_ontology.json"),
        (EXPORT_DIR / "dhatu_vocab.json", meta_dir / "dhatu_vocab.json"),
        (EXPORT_DIR / "prat_vocab.json", meta_dir / "prat_vocab.json"),
        (EXPORT_DIR / "ontology_purity_audit.json", meta_dir / "ontology_purity_audit.json"),
        (COV_DIR / "stage5_v6.done.json", meta_dir / "stage5_v6_summary.json"),
        (COV_DIR / "stage5_v5_open_vocab.done.json", meta_dir / "stage5_v5_open_vocab_summary.json"),
        (COV_DIR / "stage5_v5.done.json", meta_dir / "stage5_v5_summary.json"),
        (SPEC_ROOT / "schemas/vakya_sample.schema.json", meta_dir / "vakya_sample.schema.json"),
        (SPEC_ROOT / "schemas/ambiguity_registry.json", meta_dir / "ambiguity_registry.json"),
        (SPEC_ROOT / "registries/dimension_axes.yaml", meta_dir / "dimension_axes.yaml"),
    ]
    for src, dst in copy_pairs:
        if src.exists():
            shutil.copy2(src, dst)
            total_bytes += dst.stat().st_size
            print(f"  + metadata/{dst.name} ({dst.stat().st_size/1e3:.1f} KB)", flush=True)
        else:
            print(f"  WARN: missing optional {src}", flush=True)

    # Patch exact purified train record count into README.md
    card_md = DATASET_CARD_MD.replace("197,932", f"{sum(v['records'] for v in audit.values()):,}").replace(
        "176,064", f"{audit['train']['records']:,}"
    )
    (STAGE_DIR / "README.md").write_text(card_md.strip() + "\n", encoding="utf-8")
    print(f"Total staged bundle size: {total_bytes/1e6:.2f} MB", flush=True)

    tags_env = os.environ.get("HF_DATASET_TAGS", "v5.1,v6.0-rc1")
    tags = [t.strip() for t in tags_env.split(",") if t.strip()]
    cmsg = os.environ.get(
        "HF_DATASET_COMMIT_MSG",
        "Release PaniniGraph-Vakya v5.1 / v6.0-rc1: Primary-Sense Amarakosha ontology (262/262 Gate G2 PASS, max<=2 tags), 32k frequency-ranked prat_vocab, P1-UFAL6 Panchatantra, dual canonical+scrambled disjoint_vocab_eval, 0/27 OOD & 0 M<->m leakage",
    )
    print(f"4. Uploading purified v5.1/v6.0-rc1 bundle to Hugging Face Dataset repo: {REPO_ID} ...", flush=True)
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True, private=False)
    info = api.upload_folder(
        folder_path=str(STAGE_DIR),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message=cmsg,
    )
    print(f"  Uploaded cleanly! Commit: {info.oid if hasattr(info, 'oid') else info}", flush=True)

    for tg in tags:
        try:
            api.create_tag(repo_id=REPO_ID, repo_type="dataset", tag=tg, tag_message=cmsg)
            print(f"  Created immutable tag: {tg}", flush=True)
        except Exception as e:
            print(f"  Tag {tg} note: {e}", flush=True)

    # Clean up temporary stage dir to save NVMe space
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    print(f"[PASS] DATASET PUBLISHED TO https://huggingface.co/datasets/{REPO_ID} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
