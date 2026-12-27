# Spec 06: 50-90M Neuro-Symbolic Model & Evaluation Contract

This specification defines the exact model architecture contract, training objectives, deterministic Paninian decoder, and release gates for remote GPU workstation training agents.

---

## 1. Model Budget & Architecture Specification (`PaniniGraph-70M`)

Target parameter count: **55M - 85M trainable parameters** (FP16/BF16 training; INT8/INT4 ONNX/WebGPU export = **~40-65 MB** client-side artifact).

### 1.1 Factored Paninian Input Encoder (~18M params)
For each token position `i` and each Vidyut-generated candidate reading `m_{i,k}`:
- `E_dhatu` (`2,500 x 512` = 1.28M): Canonical Dhatu ID embedding, warm-started from English/Sanskrit gloss embeddings.
- `E_prat` (`25,000 x 512` = 12.8M): Canonical Pratipadika ID embedding (all Tier A/B + top Tier C; unseen Tier C stems back off to `E_ontology + char_cnn(slp1)`!).
- `E_ontology` (`64 x 512`): Multi-hot sum over Amarakosha classes `O1..O14` + fine subtypes (`Yogyata` backbone!).
- `E_upasarga` (`32 x 256`): Order-sensitive sum/GRU over 0..3 Upasargas (`sam + pra`).
- `E_grammar` (`~200 x 256`): Sum of factored embeddings for `pada_kind`, `vritti_flags`, `linga_base`, `linga_used`, `vibhakti`, `vacana`, `lakara`, `padi`, `purusha`, `karmakatva`, `abhihita_slot`, `sanadi_chain`, `kridanta_pratyaya`, `taddhita_pratyaya`.
- Linear projection + LayerNorm fuses all factors into candidate representation `h_{i,k} in R^512`.

### 1.2 Order-Agnostic Candidate-Graph Transformer Backbone (~42M params)
- **12 layers**, `d_model = 512`, `n_heads = 8`, `d_ff = 2048` (SwiGLU), RMSNorm, Pre-Norm.
- **Candidate-Aware Attention Mask & Bias:**
  - *Intra-token (`i == j`):* Competing candidates `m_{i,k}` and `m_{i,k'}` attend with a dedicated learned `MUTUAL_EXCLUSION` relation bias.
  - *Inter-token (`i != j`):* Candidates across different tokens attend freely with **stochastically dropped relative position bias** (`p_drop_pos = 0.5` during training!) so the encoder achieves full invariance to `Shloka` hyperbaton (`AMB-52`).
  - *Context Window Tokens:* Optional 2-3 preceding/following sentence summaries appended with `CONTEXT_SENTENCE` segment embeddings for `Adhyahara` / coreference (`AMB-53`).
- Token-level pooled state `z_i` is computed via attention-weighted mixture over token `i`'s candidates (with straight-through / marginal training).

### 1.3 Multi-Task Structured Output Heads (~10M params)
1. **Unary Candidate Disambiguator:** `s_unary(i, k) = MLP(h_{i,k})` -> softmax over token `i`'s Vidyut candidates (handles `AMB-01..11`).
2. **Biaffine Directed DAG Head (Arc + 3-Bucket Relation):**
   - `s_arc(u, v)` and `s_rel(u, v, r)` for all `Karakartha`, `Karaka-bhinnartha`, and `Visheshana/Samanadhikarana` labels.
   - **CRITICAL:** Must allow **multi-head DAG arcs** (`sigmoid` / multi-parent decoding for shared-entity bridges like `shriramam` connecting to BOTH `namami` and `apahartaram`, `AMB-28`) rather than restricting every node to a single tree parent!
3. **Samasa Internal Tree & Relation Head:**
   - Over pre-split compound components `(c_1 .. c_m)`, span-based CKY chart scorer predicting binary bracketing (`AMB-42`), Samasa macro-class (`AMB-39`), internal Tatpurusha vibhakti (`AMB-40`), and Bahuvrihi external case (`AMB-41`).
4. **Virtual `Adhyahara` Slot Detector:**
   - Per Kriya frame, predicts whether an omitted `Karta`, `Karma`, or copula `asti` exists (`AMB-53`).

---

## 2. Training Objectives

```text
L_total = 1.0 * L_unary
        + 1.5 * L_dag_arc_rel
        + 1.0 * L_samasa_cky
        + 0.5 * L_contrastive_margin
        + 0.3 * L_adhyahara
```
- On `CLASS_III_IRREDUCIBLE` (`P4_CALIBRATION`) samples, replace hard cross-entropy with **KL-Divergence against `soft_targets`** so the model learns honest uncertainty!
- On `P2_AUGMENTED` hard negatives, apply pairwise hinge margin loss `max(0, margin - (score(gold) - score(hard_neg)))` to sharpen `Yogyata` boundaries.
- Apply **post-hoc temperature scaling** on `val.jsonl` to calibrate probabilities (`ECE <= 0.04`).

---

## 3. Deterministic Paninian Constraint Decoder (`0` Params, Hard Guarantees)

At inference time, raw logits from Heads 1-3 are passed through a **deterministic Paninian ILP / Constrained Beam Solver** enforcing ALL 24 invariants in `registries/panini_invariants.yaml` (`INV-01..INV-24`):
- Returns **Top-K (`K=3`) calibrated legal parses** with exact Sutra justifications (`Karakatva-nirnaya-hetu`).
- Whenever `P(top1) - P(top2) < 0.20`, the decoder automatically flags an **`AMBIGUITY_CHIP`** identifying the exact `AMB-*` code and competing interpretations for UI display or downstream discourse reasoning.

---

## 4. Release Acceptance Gates

A trained checkpoint is eligible for production release ONLY when ALL gates pass simultaneously:

| Metric | `test.jsonl` (In-Domain) | `ood_shloka.jsonl` (Poetry) | `ood_shastra.jsonl` (Commentary) |
| :--- | :---: | :---: | :---: |
| **Paninian Invariant Violations (`INV-01..24`)** | **`0.00%`** | **`0.00%`** | **`0.00%`** |
| **Unary Reading Accuracy (Dhatu/Stem/Case/Linga)** | `>= 96.5%` | `>= 93.0%` | `>= 92.0%` |
| **DAG Karaka + Bhinnartha Labeled F1 (LAS)** | `>= 93.0%` | `>= 88.0%` | `>= 87.0%` |
| **Samasa Macro-Class + Relation F1** | `>= 90.0%` | `>= 85.0%` | `>= 86.0%` |
| **Class-II Worst-Case `AMB-*` Slice Accuracy** | `>= 85.0%` | `>= 80.0%` | `>= 78.0%` |
| **Class-III Calibration (`ECE`)** | `<= 0.04` | `<= 0.06` | `<= 0.06` |
| **Class-III Top-2 Parse Recall** | `>= 95.0%` | `>= 92.0%` | `>= 90.0%` |
| **Errors Attributed to `RC1_ZERO_SUPPORT` + `RC2_LOW_SUPPORT`** | `<= 1.0%` | `<= 3.0%` | `<= 3.0%` |
