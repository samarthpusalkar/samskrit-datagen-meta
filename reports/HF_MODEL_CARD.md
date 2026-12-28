---
language:
  - sa
license: apache-2.0
library_name: pytorch
tags:
  - sanskrit
  - panini
  - neuro-symbolic
  - dependency-parsing
  - karaka
  - samasa
  - vidyut
  - graph-transformer
  - onnx
  - int8
  - structured-prediction
datasets:
  - Digital-Corpus-of-Sanskrit
  - UD_Sanskrit-Vedic
  - UD_Sanskrit-UFAL
  - DepNeCTI
  - UoH-STBC
  - Amarakosha
model-index:
  - name: PaniniGraph-70M-v3
    results:
      - task:
          type: structured-prediction
          name: Paninian Sanskrit Semantic Graph Parsing
        dataset:
          type: paninigraph-eval
          name: PaniniGraph Locked Test Split (10,155 sentences)
        metrics:
          - name: Paninian Invariant Violation Rate (INV-01..24)
            type: invariant_violation_rate
            value: 0.00
          - name: Unary Morphological Disambiguation Accuracy
            type: accuracy
            value: 98.82
          - name: DAG Unlabeled Attachment Score (UAS F1)
            type: f1
            value: 84.49
          - name: DAG Labeled Attachment Score (LAS F1)
            type: f1
            value: 79.32
          - name: Samasa Full (Macro + Case) F1
            type: f1
            value: 75.10
          - name: Samasa Macro-Class Accuracy
            type: accuracy
            value: 80.88
          - name: Class-II Ambiguity Mean Accuracy
            type: accuracy
            value: 81.37
          - name: Class-II Worst-Case Ambiguity Slice Accuracy
            type: accuracy
            value: 69.86
          - name: Class-III Top-2 Recall
            type: recall
            value: 99.95
          - name: Class-III Expected Calibration Error (ECE)
            type: ece
            value: 0.0029
      - task:
          type: structured-prediction
          name: OOD Shloka Kavya Generalization
        dataset:
          type: paninigraph-ood-shloka
          name: PaniniGraph Locked OOD Shloka (893 sentences, unseen Kavya works)
        metrics:
          - name: Paninian Invariant Violation Rate
            type: invariant_violation_rate
            value: 0.00
          - name: Unary Accuracy
            type: accuracy
            value: 98.04
          - name: DAG LAS F1
            type: f1
            value: 57.46
          - name: Samasa Full F1
            type: f1
            value: 61.52
          - name: Class-III ECE
            type: ece
            value: 0.0163
      - task:
          type: structured-prediction
          name: OOD Shastra/Bhashya Generalization
        dataset:
          type: paninigraph-ood-shastra
          name: PaniniGraph Locked OOD Shastra (894 sentences, unseen Bhashya/Shastra works)
        metrics:
          - name: Paninian Invariant Violation Rate
            type: invariant_violation_rate
            value: 0.00
          - name: Unary Accuracy
            type: accuracy
            value: 97.76
          - name: DAG LAS F1
            type: f1
            value: 56.77
          - name: Samasa Full F1
            type: f1
            value: 64.87
          - name: Class-III ECE
            type: ece
            value: 0.0236
---

# PaniniGraph-70M (v3): Neuro-Symbolic Paninian Sanskrit Semantic Graph Parser

**PaniniGraph-70M** (`84,259,829` trainable parameters; **`83.00 MB` quantized INT8 ONNX**, **`4.15 ms/sentence` on CPU**) is a compact, neuro-symbolic **Factored Candidate-Graph Transformer** paired with a zero-parameter deterministic **Paninian Constraint Decoder (`INV-01..INV-24`)** for full Sanskrit syntactic-semantic disambiguation (*Karaka-Vibhakti DAG*, *Morphological Candidate Disambiguation*, *Samasa Compound Classification*, *Adhyahara Ellipsis Detection*, and *Calibrated Class-III Ambiguity Quantification*).

- **Specification, Rules & Reproducible Pipeline Repository:** [samarthpusalkar/samskrit-datagen-meta](https://github.com/samarthpusalkar/samskrit-datagen-meta)
- **Canonical Encoding Standard:** **SLP1** (matching `vidyut`)
- **Hard Grammar Guarantee:** **`0.00%`** Paninian invariant violations across all `10,155` locked test sentences and all `1,787` OOD Kavya/Shastra sentences.

---

## 1. Scientific Premise: Neuro-Symbolic Division of Labor

General-purpose LLMs waste billions of parameters memorizing Sanskrit declension tables (*Subanta*), verb conjugations (*Tinanta*), and Sandhi/Prakriya rules that Pāṇini's *Aṣṭādhyāyī* already defines deterministically, while still hallucinating illegal Karaka assignments (e.g., assigning two *Prathama*-case *Karta* roles to an active verb or assigning *Karma* to an *Akarmaka* root).

PaniniGraph-70M enforces a strict three-class epistemic division of labor across the 56 formal Sanskrit ambiguity phenomena (`AMB-01..AMB-56`):

| Ambiguity Class | Linguistic Scope | Owner in PaniniGraph-70M | Guarantee / Evaluation |
| :--- | :--- | :--- | :--- |
| **Class I (Deterministic Grammar)** | Morphology, inflection, *Prakriya*, legal candidate sets, hard Paninian constraints (`INV-01..INV-24`, e.g., *Sutra 1.3.13*, *2.3.1*, *1.4.49*) | **Symbolic Engine** (`vidyut 0.4.0` + `PaninianConstraintDecoder`, `0` neural params) | **`0.00%`** hard invariant violation rate |
| **Class II (Contextual Semantics)** | *Yogyata* (semantic compatibility), *Akanksha* (expectancy), *Anekartha* sense, multi-*Kriya* attachment, *Samasa* macro/case classification, *Vivaksha* | **Neural Graph Transformer** (`PaniniGraph70M v3`, `84.26M` params) | Unary Acc, DAG UAS/LAS F1, Samasa F1, Worst-Case Class-II AMB Accuracy |
| **Class III (Irreducible Ambiguity)** | Context-isolated *Shashthi* (`krishnasya kritih`), poetic *Shlesha*, cross-sentence dropped arguments | **Calibrated Uncertainty Layer** (multi-hot soft KL targets + dedicated post-hoc `temp_c3` scaling) | Top-2 Recall (`99.95%`) & Class-III ECE (`0.0029`, target `<= 0.04`) |

**Scope Boundary:** Sandhi splitting and compound boundary segmentation are intentionally decoupled as upstream modules. PaniniGraph-70M operates on segmented *pada* sequences in canonical **SLP1** (with optional pre-split compound components for *Samasta-pada*).

---

## 2. Model Architecture (`PaniniGraph-70M v3` — `84,259,829` Params)

```
Segmented SLP1 Padas + Vidyut Candidates (B, T, K<=8)
   │
   ├─► 1. Factored Paninian Input Encoder
   │      ├── e_dhatu (2,500 × 512) + e_prat (25,000 × 512)
   │      ├── Multi-scale SLP1 CharCNN (k=2,3,5 -> 256)
   │      ├── Amarakosha Ontology Multi-Hot Linear (O1..O14 -> 512)
   │      ├── Upasarga Embedding Sum (25 × 256)
   │      ├── 13 Factored Grammatical Embeddings (Pada-kind, Vritti, Linga-base/used,
   │      │    Vibhakti, Vacana, Lakara, Padi, Purusha, Karmakatva, Abhihita, Sanadi, Krit)
   │      └── Register Conditioning Embedding (8 × 256, 20% training dropout for OOD)
   │
   ├─► 2. Order-Agnostic Candidate-Graph Transformer (12 Layers, d=512, 8 Heads, SwiGLU d_ff=2048)
   │      ├── Relative Token-Position Attention Bias (clamped [-24, +24])
   │      ├── Stochastic Position Drop (p=0.25) -> free word-order / Shloka hyperbaton invariance
   │      └── Intra-Token Mutual-Exclusion Attention Bias (competing candidates per token)
   │
   ├─► 3. Head 1: Unary Candidate Disambiguator  ──► Soft-pooled Token States z (B, T, 512)
   │
   ├─► 4. Post-Unary Token-Level Syntax Graph Layer (1 Layer, d=512, d_ff=1024, QK-Norm + LayerScale)
   │      └── Pure sentence-level Karaka, coordination & agreement competition on disambiguated tokens
   │
   ├─► 5. Head 2: Hybrid Head-Competition Softmax + Multi-Parent DAG Biaffine Head
   │      ├── Learnable VIRTUAL_ROOT + Biaffine(512) + Pairwise Relative Distance Bias -> (B, T+1, T)
   │      ├── Multi-Parent DAG BCE Head -> captures AMB-28 shared-entity bridges (e.g., Ktva/Shatri)
   │      └── Labeled Relation Biaffine(256 -> 44 Paninian relations) + Distance Bias
   │
   ├─► 6. Head 3: Vidyut-Grounded Samasa Span-Based CKY v3 Head (3 Layers, QK-Norm)
   │      ├── Component Pratipadika + Amarakosha O1..O14 + CharCNN + 6-d Morpho Flags
   │      ├── Sentence-Neighbor Context Enrichment ([z_t, 0.5*(z_{t-1}+z_{t+1})]) -> solves Bahuvrihi
   │      ├── Left-to-Right & Right-to-Left Positional Embeddings + Relative Position Bias (std=0.02)
   │      ├── Soft-Split Bracketing Pooling across predicted outer binary split boundary
   │      └── Attention Pool + Purvapada×Uttarapada Interaction -> Coupled Macro(12) -> Case(8) Heads
   │
   ├─► 7. Head 4: Virtual Adhyahara (Ellipsis) Slot Detector (4 classes: NONE, KARTA, KARMA, COPULA)
   │
   └─► 8. Deterministic PaninianConstraintDecoder (0 Params)
          ├── Hard Unary Legality Mask (INV-03, INV-04, INV-05, INV-23)
          ├── Chu-Liu-Edmonds (CLE) Cycle-Free Maximum Spanning Arborescence + High-Conf Secondary DAG Bridges
          ├── Vibhakti-to-Karaka Legal Relation Mask & Abhihita Uniqueness (INV-01..INV-10)
          └── Exact Paninian Samasa Macro→Case Invariant Mask (INV-20..INV-22) + Calibrated Temperatures
```

### Stability Engineering Highlights
- **QK-Norm + `std=0.02` Positional Init + No-WD on 1D Norms/Biases**: Autopsy of early v3 runs caught `samasa_enc.0.qkv.weight` attention-logit explosion (`norm 129 -> 353`) caused by default `std=1.0` component positional embeddings. Adding QK-Norm (`RMSNorm` on per-head `Q, K`) to the token-graph and Samasa layers and `std=0.02` init eliminated divergence completely.
- **Greedy Weighted Weight-Space Model Soup** (Wortsman et al., ICML 2022): Warm-starting multiple diverse fine-tuning trajectories from the same self-supervised DCS-pretrained basin and linearly blending them in weight space produced a single `84.26M` checkpoint (`comp=82.787`) that strictly outperformed every individual seed (`+0.40` comp, `+0.48` LAS, `+0.14` Samasa) with zero latency overhead.

---

## 3. Dataset Specification, Curation & Zero-Leakage Guarantee

All training semantics are anchored in real Sanskrit corpora and Paninian rules (**Zero Synthetic-Semantics Trap** — no random `(Dhatu, Pratipadika)` nonsense).

### Lexical Knowledge Base (Stage 1 — `0` Schema Errors)
- **Dhatus**: `2,229` canonical *Dhatupatha* entries (`500` Tier A Core + `1,729` Tier B Standard) tracked across 12 dimensions (`D1..D12`), sourced from `SamskritLearning-CSL` and `vidyut-data`.
- **Pratipadikas**: `55,993` stems (`2,000` Tier A Core + `2,004` Tier B Standard + `51,989` Tier C Long-Tail) tracked across 11 dimensions (`P1..P11`), with **`9,793` stems grounded directly from Amarakosha (`namalinganushasana.txt`)** into 14 ontological classes (`O1_HUMAN_DEVA` .. `O14_NUMBER_MEASURE`) and `0` missing Tier-A ontology tags.

### 4-Pillar Data Curation & Exact Split Breakdown
| Split | Total Records | `P1_GOLD` (Real Corpora) | `P2_AUGMENTED` (Paninian Rewrites) | `P4_ADVERSARIAL` (Minimal Pairs) | `P4_CALIBRATION` (Class-III Soft) | Group & Surface Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train.jsonl`** | **`142,809`** | `40,385` | `61,288` | `38,678` | `2,458` | **`0` violations** |
| **`val.jsonl`** | **`9,326`** | `5,812` | `0` | `2,626` | `888` | **`0` violations** |
| **`test.jsonl` (LOCKED)** | **`10,155`** | `6,840` | `0` | `2,474` | `841` | **`0` violations** |
| **`ood_shloka.jsonl` (LOCKED)** | **`893`** | `893` | `0` | `0` | `0` | **`0` violations** |
| **`ood_shastra.jsonl` (LOCKED)** | **`894`** | `894` | `0` | `0` | `0` | **`0` violations** |

- **Pillar 1 (`P1_GOLD`)**: Digital Corpus of Sanskrit (**DCS**, 74 dependency-annotated works), **UD_Sanskrit-Vedic**, **UD_Sanskrit-UFAL**, **UoH Sanskrit Treebank Corpus (STBC / KISS / SanDP)**, and **DepNeCTI** compound treebank.
- **Pillar 2 (`P2_AUGMENTED`)**: Deterministic, semantic-preserving Paninian transformations using `vidyut`: *Voice Flip* (*Kartari ↔ Karmani/Bhave*), *Tinanta ↔ Kridanta Swap*, *Number/Person Sweep*, *Vritti Compression*, *Dropped-Argument Ellipsis (Adhyahara)*, *Enclitic-Safe Hyperbaton Shloka Scrambling* (keeping `iti/eva/ca/hi/na` anchored to host words), and *Nested DepNeCTI Internal Samasa Subtree Extraction* (`+20,595` subtrees). **Never applied to eval/test/OOD splits.**
- **Pillar 4 (`P4_ADVERSARIAL` & `P4_CALIBRATION`)**: Hard semantic minimal pairs across all `56/56` `AMB` codes (`53/56` meeting full `min_train` quota) plus deterministic multi-hot Class-III calibration sets covering `11/11` Class-III ambiguity codes.
- **Self-Supervised Pretraining (Stage 5.5)**: `450,054` real unlabeled DCS sentences (strictly excluding all 27 held-out OOD Kavya/Shastra works and all `20,957` eval/test/OOD surface forms), pretrained for 24 epochs using cosine weight-tied Masked Pratipadika, Masked Dhatu, Masked Vibhakti, and Masked Ontology MLM (`loss 13.22 -> 6.10`).
- **Held-Out OOD Works (100% unseen in pretrain & train)**:
  - `ood_shloka.jsonl`: *Meghadūta, Raghuvaṃśa, Kumārasaṃbhava, Amaruśataka, Kirātārjunīya, Śiśupālavadha, Bhallaṭaśataka, Gītagovinda, Bhāratamañjarī, Bhaṭṭikāvya, Buddhacarita, Saundarananda*, plus DepNeCTI OOD.
  - `ood_shastra.jsonl`: *Abhidharmakośa(bhāṣya), Arthaśāstra, Aṣṭādhyāyī, Nyāyasūtra/bhāṣya, Yogasūtra, Tarkasaṃgraha, Aṣṭāṅgahṛdaya, Caraka/Suśrutasaṃhitā, Manusmṛti, Vaiśeṣika/Mīmāṃsāsūtra, Sāṃkhyakārikā*, plus DepNeCTI OOD.

### Canonical Identifier & Encoding Standard
- **Script Encoding:** Strictly **SLP1** across all JSONL records, vocabularies, and APIs.
- **Dhatu ID:** `DHATU:<gana>.<index>` (e.g., `DHATU:01.0001` for `BU`, `DHATU:08.0010` for `qukfY`).
- **Pratipadika ID:** `PRAT:<slp1_stem>:<homonym_idx>` (e.g., `PRAT:rAma:1`, `PRAT:sItA:1`).
- **Sutra ID:** `SUTRA:<adhyaya>.<pada>.<number>` (e.g., `SUTRA:2.3.1`, `SUTRA:1.4.49`).
- **Ambiguity ID:** `AMB-01..AMB-56` (see [`schemas/ambiguity_registry.json`](https://github.com/samarthpusalkar/samskrit-datagen-meta/blob/main/schemas/ambiguity_registry.json)).

---

## 4. Evaluation Results & Closed-Loop Ablation Study

### Locked Release Gate Scorecard (`paninigraph_70m_final`)
| Metric | `val.jsonl` (`9,326`) | **`test.jsonl` (`10,155`, LOCKED)** | **`ood_shloka.jsonl` (`893`, LOCKED)** | **`ood_shastra.jsonl` (`894`, LOCKED)** |
| :--- | :---: | :---: | :---: | :---: |
| **Paninian Invariant Violation Rate** | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`0.00%`** |
| **Unary Disambiguation Accuracy** | `98.86%` | **`98.82%`** | `98.04%` | `97.76%` |
| **Unary Ambiguous-Only Accuracy** | `98.14%` | **`98.03%`** | `95.44%` | `95.69%` |
| **DAG UAS F1** | `83.50%` | **`84.49%`** | `67.16%` | `63.32%` |
| **DAG LAS F1** | `78.10%` | **`79.32%`** | `57.46%` | `56.77%` |
| **Samasa Full (Macro+Case) F1** | `75.11%` | **`75.10%`** | `61.52%` | `64.87%` |
| **Samasa Macro-Class Accuracy** | `81.57%` | **`80.88%`** | `68.12%` | `70.12%` |
| **Class-II Mean / Worst AMB Slice** | `80.54%` / `65.66%` | **`81.37%` / `69.86%`** | `57.52%` / `42.86%` | `58.84%` / `50.00%` |
| **Class-III Top-2 Recall** | `100.00%` | **`99.95%`** | `100.00%` | `100.00%` |
| **Class-III ECE** *(gate ≤ 0.04)* | **`0.0046`** | **`0.0029`** | **`0.0163`** | **`0.0236`** |

### Closed-Loop Iteration Progression (`val.jsonl`)
| Iteration | Key Architectural / Data Change Driven by `error_tracer.py` | Params | Val Comp | UAS / LAS F1 | Samasa Full (Macro) | Worst C2 | C3 ECE | `RC4` Domain Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter1` | v1 Baseline (BCE arc head, naive random order scramble) | `77.56M` | `74.75` | `63.16 / 57.98%` | `71.52% (79.21%)` | `49.38%` | `0.210` | `13.47%` |
| `iter2` | v2 Hybrid Head-Competition Softmax + Multi-Parent DAG + Enclitic-safe scramble + DepNeCTI arc masking | `81.09M` | `80.74` | `81.29 / 76.14%` | `70.93% (78.03%)` | `63.71%` | `0.052` | `1.91%` |
| `iter3_s1` | Warm-start from 450k-sent DCS MLM pretrain + nested DepNeCTI Samasa subtrees + calibrated `T_c3` | `81.09M` | `81.87` | `82.57 / 77.46%` | `72.65% (79.68%)` | `64.44%` | `0.0035` | `2.44%` |
| `v3_s1` | v3 (Token-Graph layer + Samasa CKY v3 + QK-Norm + CLE) + experimental STBC prose scrambles | `84.26M` | `81.94` | `81.75 / 76.74%` | `74.22% (80.90%)` | `60.01%` | `0.0017` | `7.29%` *(flagged!)* |
| `v3_clean_s1..s3` | Reverted synthetic STBC prose scrambles (`RC4` fix) + balanced source weights + Samasa `ls=0.06` (3 seeds) | `84.26M` | `82.39` | `82.96 / 77.65%` | `74.97% (81.33%)` | `65.47%` | `0.0020` | `2.65%` |
| **`paninigraph_70m_final`** | **Greedy Weighted Model Soup + Low-LR Polish** | **`84.26M`** | **`82.787`** | **`83.50 / 78.10%`** | **`75.11% (81.57%)`** | **`65.66%`** | **`0.0046`** | **`2.61%` (`1.99%` test)** |

---

## 5. Error-to-Distribution Traceability (`RC1..RC6` on Locked `test.jsonl`)

Every test prediction is audited against `coverage_cube_train.json` via `tools/error_tracer.py` (`acc = 78.92%`, `7,899` errors across `37,476` audited slices):

| Root Cause | Error Count | Share of Errors |
| :--- | :---: | :---: |
| `RC1_ZERO_SUPPORT` | `1,362` | `17.24%` |
| `RC2_LOW_SUPPORT_TAIL` | `199` | `2.52%` |
| `RC3_DISTRIBUTION_SKEW` | `505` | `6.39%` |
| `RC4_SYNTHETIC_DOMAIN_GAP` | `157` | **`1.99%`** |
| `RC5_IRREDUCIBLE_CLASS_III` | `0` | **`0.00%`** |
| `RC6_MODEL_OR_FEATURE_BOTTLENECK` | `5,676` | `71.86%` |

### Zero-Shot Generalization: Accuracy vs. Training Support Curve (`test.jsonl`)
| Training Support Bin | Eval Count | Correct | Accuracy |
| :--- | :---: | :---: | :---: |
| **`0` (Unseen `(pratipadika, vibhakti)`)** | `6,134` | `4,772` | **`77.80%`** |
| `1–4` | `2,633` | `2,102` | `79.83%` |
| `5–19` | `3,588` | `2,908` | `81.05%` |
| `20–99` | `4,468` | `3,487` | `78.04%` |
| `100+` | `20,653` | `16,308` | `78.96%` |

The nearly flat curve (`77.80%` zero-shot vs `78.96%` at `100+` support) demonstrates strong compositional Paninian generalization via factored morphology, CharCNN, and Amarakosha ontology embeddings.

---

## 6. Deployment Artifacts & Inference Latency

| File | Format / Precision | Size | Avg Latency (`T=10, K=4`) | Hardware |
| :--- | :--- | :---: | :---: | :--- |
| **`paninigraph_70m_int8.onnx`** | ONNX INT8 (`MatMul+Gemm+Gather`) | **`83.00 MB`** | **`4.15 ms / sent`** | CPU (Ryzen 7 9800X3D, ORT) |
| **`paninigraph_70m_fp32.onnx`** | ONNX FP32 (`max_diff = 1e-5`) | `292.03 MB` | `7.40 ms / sent` | CPU (ORT) |
| **`paninigraph_70m_fp16.pt`** | PyTorch FP16 (includes Samasa CKY head) | `168.59 MB` | **`3.12 ms / sent`** | RTX 5080 (BF16) |
| **`paninigraph_70m_fp32.pt`** | PyTorch FP32 (full souped checkpoint) | `337.12 MB` | `3.20 ms / sent` | RTX 5080 |
| `dhatu_vocab.json` / `prat_vocab.json` | Canonical SLP1 ID vocabularies | `0.72 MB` | — | — |
| `config.json` / `export_manifest.json` | Model architecture, labels & temperatures | `<0.01 MB` | — | — |
| `reports/eval_scorecard.json`, `traceability_report.json`, `coverage_cube_train.json` | Full audit & reproducibility artifacts | — | — | — |

---

## 7. Quickstart & Usage

### Installation
```bash
pip install torch numpy onnxruntime huggingface_hub
```

### Python Inference (Quantized `83 MB` INT8 ONNX on CPU — `~4.15 ms/sent`)
```python
from huggingface_hub import hf_hub_download
import sys
from pathlib import Path

# Download standalone model & inference module from this repo
mod_path = Path(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "inference.py"))
hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "paninigraph_model.py")
sys.path.insert(0, str(mod_path.parent))

from inference import PaniniGraphPipeline

pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", device="cpu")

# Example segmented Vakya record (canonical SLP1, matching schemas/vakya_sample.schema.json):
vakya_record = {
    "meta": {"sample_id": "DEMO-001", "register": "PROSE_KATHA", "panini_deviation": False},
    "tokens": [
        {
            "token_id": "T0", "surface_slp1": "rAmaH",
            "candidates": [{
                "candidate_id": "C0", "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": "PRAT:rAma:1", "pratipadika_linga": "M",
                    "pada_linga": "M", "pada_vibhakti": 1, "pada_vacana": 1,
                    "ontology_classes": ["O1_HUMAN_DEVA"],
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False}
                }
            }]
        },
        {
            "token_id": "T1", "surface_slp1": "vanam",
            "candidates": [{
                "candidate_id": "C0", "pada_kind": "SUBANTA",
                "subanta": {
                    "pratipadika_id": "PRAT:vana:1", "pratipadika_linga": "N",
                    "pada_linga": "N", "pada_vibhakti": 2, "pada_vacana": 1,
                    "ontology_classes": ["O6_PLACE_SPACE"],
                    "vritti_flags": {"is_avyaya": False, "is_kridanta": False, "is_taddhitanta": False, "is_samasta_pada": False}
                }
            }]
        },
        {
            "token_id": "T2", "surface_slp1": "gacCati",
            "candidates": [{
                "candidate_id": "C0", "pada_kind": "TINANTA",
                "tinanta": {
                    "dhatu_id": "DHATU:01.1137", "lakara": "LAT", "padi": "P",
                    "purusha": 1, "vacana": 1, "karmakatva": "SAKARMAKA",
                    "abhihita_slot": "KARTA", "upasargas_slp1": [], "sanadi_chain": []
                }
            }]
        }
    ]
}

result = pipe.parse_record(vakya_record)
print("Invariant Violated:", result["panini_invariant_violated"])
for e in result["edges"]:
    print(f"{e['src_surface_slp1']} --[{e['label']}]--> {e['dst_surface_slp1']} (arc={e['arc_prob']}, rel={e['rel_prob']})")
```

### PyTorch FP16 Inference (Includes Full Samasa CKY v3 Head)
```python
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="pytorch_fp16", device="cuda")
result = pipe.parse_record(vakya_record)
print(result["edges"], result["samasa"], result["adhyahara_predictions"])
```

---

## 8. Limitations & Roadmap for v4

1. **Upstream Segmentation Dependency**: Expects pre-segmented SLP1 *padas* (and optional pre-split compound components for Samasa classification). Pair with a dedicated Sanskrit Sandhi/Samasa segmenter (e.g., `vidyut-chandas` / `CodeIsAbstract/sanskrit-sandhi-samas-v3`).
2. **OOD Domain Gap (`57.5%` OOD Shloka / `56.8%` OOD Shastra LAS vs `79.3%` in-domain test)**: While unary accuracy (`97.8–98.0%`), Class-III ECE (`0.016–0.024`), and hard Paninian legality (`0.00%` violations) hold robustly OOD, unseen poetic *Kavya* (*Alankara*, long hyperbaton) and technical *Bhashya/Shastra* syntax have higher attachment difficulty because training had only `97` `SHASTRA_BHASHYA` sentences.
3. **Inter-Treebank Particle Conventions (`ca`, `iti`, `iva`, `tad/yad`)**: Top `RC6` bottlenecks stem from divergent attachment conventions across DCS, UD-Vedic, and STBC for coordination (`ca`) and quotation (`iti`). Harmonizing conventions and adding 2nd-order sibling/agreement Biaffine features are the primary levers for v4.

---

## 9. Citation & License

- **Code & Model Weights:** Apache 2.0 (respecting upstream corpus licenses for DCS, UD Sanskrit, DepNeCTI, UoH STBC, Amarakosha, and Vidyut).

```bibtex
@misc{pusalkar2026paninigraph70m,
  title  = {PaniniGraph-70M: Neuro-Symbolic Paninian Sanskrit Semantic Graph Parser},
  author = {Samarth Pusalkar},
  year   = {2026},
  url    = {https://huggingface.co/CodeIsAbstract/PaniniGraph-70M},
  note   = {Specification and pipeline: https://github.com/samarthpusalkar/samskrit-datagen-meta}
}
```
