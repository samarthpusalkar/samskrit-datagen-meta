# PaniniGraph v7 Design Confirmation & Final ONNX Tensor Contract

**Date:** 2026-12-29  
**From:** AI Modeling & Dataset Team (`samskrit-datagen-meta` / `CodeIsAbstract`)  
**To:** Usage Team (`/vakya/` Interactive Paninian Graph App)  
**Ref:** `V7_ARCHITECTURE_SPEC.txt` (commit `f8e4ab2`)  
**Status:** **CONFIRMED & LOCKED FOR PARALLEL IMPLEMENTATION**

---

## 1. Architectural Confirmation & Version Isolation Guarantee

We confirm the full architectural shift to **Paninian Sub-Clause Factorization + Pure Order-Invariant Yogyata Scorer (`PaniniGraph v7`)**:

1. **Zero Positional Features Anywhere**: Neither the shared lexical encoder `E_lex` nor Heads 1, 2, or 3 accept token indices, relative positional biases, left/right distances, or sequence order. All `N!` permutations of any sentence produce **bitwise-identical (`0.00%` drop)** neural logits (**Gate V7-1**).
2. **Kridanta Voice & Transitivity Parity**: Every Kriya node — **both Tinanta AND Kridanta** (`kta`, `ktavatu`, `ktvA/lyap`, `tumun`, `Satf`, `SAnac`, `kritya`, `tfc/Rvul`, `lyuw/GaY/ktin`) — receives populated `node_dhatu_id`, `node_upasarga_ids`, `node_sanadi_id`, `node_karmakatva_id`, `node_abhihita_id`, and `node_krt_class_id` (**Gate V7-2**).
3. **Compound Tail Grounding**: Every nominal node includes `node_compound_tail_id` (Uttarapada head-tail `prat_id`, e.g., `rAjaputra -> putra`, `sarvasampad -> sampad`, `putralABa -> lABa`) sharing the 32,000-stem frequency-ranked `prat_vocab.json` table + Primary-Sense `amarakosha_ontology.json` (`28,053` stems, `262/262` purity).
4. **Compact Browser-First Packaging**:
   - **Trainable parameters**: `~26.0M` (`E_lex` factored `128-d` lexical embeddings + CharCNN + morph/ontology SwiGLU trunk + Heads 1, 2, 3).
   - **Single Main Yogyata ONNX**:
     - `paninigraph_v7_yogyata_int8.onnx` (**`<= 35 MB`** target ~27–30 MB; per-channel `MatMul+Gemm+Gather` INT8, tiny final scoring projections in FP32 for `<= 0.30%` parity).
     - `paninigraph_v7_yogyata_web_int8.onnx` (**`<= 45 MB`** target ~40–42 MB; WASM/WebGPU-safe `MatMul+Gemm`-only INT8, zero quantized `Gather`).
     - `paninigraph_v7_yogyata_fp32.onnx` (reference FP32).
   - **Companion Samasa CKY ONNX**: Retain proven `paninigraph_70m_samasa_int8.onnx` (`22.81 MB`, `0.85 ms/sent`) and `paninigraph_70m_samasa_web_int8.onnx` (`41.31 MB`, `0.83 ms/sent`) with unchanged 9-input / 3-output contract.
   - **Target Latency**: `< 3 ms/sentence` total on CPU/WASM (Pass 1 + optional Pass 2 rerank).
5. **100% `v6.0` Isolation Guarantee**: All existing `v6.0` weights (`paninigraph_70m_*.onnx`, `paninigraph_70m_*.pt`) on HF `main` and all immutable tags (`v3.0`, `v4`, `v4.0`, `v5`, `v5.0`, `v5.0-rc1`, `v5.1`, `v6.0-rc1`, `v6.0-rc2`, `v6.0`) remain **100% untouched**. All `v7` artifacts ship under parallel `paninigraph_v7_*` filenames and new tags (`v7.0-rc1`, `v7.0`).

---

## 2. Final Locked ONNX Tensor Contract (`paninigraph_v7_yogyata_*.onnx`)

All 3 semantic heads share a single per-node encoder `E_lex` inside one unified ONNX graph.

### 2.1 Node Feature Inputs (`N` candidate nodes; `N >= 1`, dynamic axis `N`)

> **Important (Bitwise Permutation Invariance):** To eliminate even IEEE-754 `1e-7` floating-point summation-order drift in Head 2/Head 3 pooling across sentence permutations, Stage 1 should sort the `N` node list by a purely position-free canonical key `(pada_kind, surface_slp1, dhatu_id, prat_id, vibhakti, vacana, linga_used)` before indexing. Head 1 and Head 2 `max`-pool are already bitwise invariant even without sorting.

| # | Input Tensor Name | Shape | Dtype | Vocab / Semantics |
|---:|---|---|---|---|
| 1 | `node_pada_kind` | `[N]` | `int64` | `0=PAD, 1=TINANTA, 2=SUBANTA_NOMINAL, 3=KRIDANTA_KRIYA, 4=AVYAYA` |
| 2 | `node_dhatu_id` | `[N]` | `int64` | `0..2499` (`dhatu_vocab.json`, **populated for BOTH Tinanta AND Kridanta**) |
| 3 | `node_upasarga_ids` | `[N, 3]` | `int64` | `0..24` (`UPASARGA_LIST`; `[0,0,0]` for bare dhatu — gates 1.4.48 `upa/anu/aDi/A+vas` vs bare `vas`, `A+nI` vs `nI`) |
| 4 | `node_sanadi_id` | `[N]` | `int64` | `0..7` (`SANADI_LIST`: `0=<NA>, 1=nic, 2=san, 3=yan, 4=yanluk, 5=kyac, 6=kyan, 7=kamac` — gates 1.4.52) |
| 5 | `node_karmakatva_id` | `[N]` | `int64` | `0..3` (`0=<NA>, 1=AKARMAKA, 2=SAKARMAKA, 3=DVIKARMAKA` — **NON-ZERO for ALL Kridantas**) |
| 6 | `node_abhihita_id` | `[N]` | `int64` | `0..3` (`0=<NA>, 1=KARTA, 2=KARMA, 3=BHAVA` — **NON-ZERO for ALL Kridantas**) |
| 7 | `node_krt_class_id` | `[N]` | `int64` | `0..11` (`0=<NA>, 1=NONE_TINANTA, 2=KTA, 3=KTAVATU, 4=SHATRI, 5=SHANAC, 6=KTVA_LYAP, 7=TUMUN, 8=KRITYA_TAVYAT_ANIYAR_YAT, 9=TRIN_NVUL, 10=LYUT_GHAN_KTIN, 11=OTHER_KRIT`) |
| 8 | `node_prat_id` | `[N]` | `int64` | `0..31999` (`prat_vocab.json`, v6/v7 frequency-ranked 32k stems; `0` for Tinanta) |
| 9 | `node_compound_tail_id` | `[N]` | `int64` | `0..31999` (Uttarapada tail `prat_id` for Samasas, e.g. `rAjaputra->putra`; `0` if non-compound) |
| 10 | `node_char_ids` | `[N, 20]` | `int64` | ASCII SLP1 characters (`0..127`, pad=`0`, `M$` normalized to `m`) for CharCNN |
| 11 | `node_ont_mh` | `[N, 14]` | `float32` | Multi-hot Primary-Sense Amarakosha `O1..O14` (caller-specific preserved; empty backfilled from `amarakosha_ontology.json` with compound-tail fallback) |
| 12 | `node_vritti_flags` | `[N, 4]` | `float32` | `[is_avyaya, is_kridanta, is_taddhitanta, is_samasta_pada]` |
| 13 | `node_linga_base` | `[N]` | `int64` | `0..8` (`0=<NA>, 1=M, 2=F, 3=N, 4=TRI, 5=AVY, 6=NITYA_M, 7=NITYA_F, 8=NITYA_N`) |
| 14 | `node_linga_used` | `[N]` | `int64` | `0..4` (`0=<NA>, 1=M, 2=F, 3=N, 4=AVY`) |
| 15 | `node_vibhakti` | `[N]` | `int64` | `0..8` (`0=AVY/TIN, 1..7=V1..V7, 8=SAMBODHANA`) |
| 16 | `node_vacana` | `[N]` | `int64` | `0..3` (`0=NA, 1=SG, 2=DU, 3=PL`) |
| 17 | `kriya_mask` | `[N]` | `bool` | `True` for all Kriya nodes (`TINANTA` and verbal `KRIDANTA`) in the sentence; drives Head 2's order-invariant bag-of-Kriyas context |

### 2.2 Head 1 (`yogyata_kriya_arg`) Query Inputs (`P1 >= 1`, dynamic axis `P1`)

| # | Input Tensor Name | Shape | Dtype | Semantics |
|---:|---|---|---|---|
| 18 | `h1_kriya_idx` | `[P1]` | `int64` | Index in `0..N-1` of Kriya node `K` |
| 19 | `h1_arg_idx` | `[P1]` | `int64` | Index in `0..N-1` of Argument node `A` |
| 20 | `h1_role_id` | `[P1]` | `int64` | Candidate relation ID `R` in `0..43` (`EDGE_LABELS`, 100% identical to v6) |

### 2.3 Head 2 (`samarthya_mod_pair`) Query Inputs (`P2 >= 1`, dynamic axis `P2`)

| # | Input Tensor Name | Shape | Dtype | Semantics |
|---:|---|---|---|---|
| 21 | `h2_head_idx` | `[P2]` | `int64` | Index in `0..N-1` of Head nominal node `H` |
| 22 | `h2_mod_idx` | `[P2]` | `int64` | Index in `0..N-1` of Modifier/Shashthi nominal node `M` |
| 23 | `h2_compat_flags` | `[P2, 8]` | `float32` | `[same_vibhakti, same_vacana, same_linga, mod_is_trilinga_or_O10, head_is_kridanta, mod_is_v6, head_is_samasa_bahuvrihi, mod_is_samasa_bahuvrihi]` |

### 2.4 Head 3 (`subclause_reranker`) Query Inputs (`C >= 1, M >= 1, S >= 1`, dynamic axes `C, M, S`)

| # | Input Tensor Name | Shape | Dtype | Semantics |
|---:|---|---|---|---|
| 24 | `h3_kriya_idx` | `[C, M]` | `int64` | Kriya node index for candidate partition `c`, sub-clause `m` (`0` if padded) |
| 25 | `h3_arg_idx` | `[C, M, S]` | `int64` | Argument node indices assigned to sub-clause `m` (`0` if padded) |
| 26 | `h3_role_id` | `[C, M, S]` | `int64` | Assigned `EDGE_LABELS` ID (`0..43`) for each slot (`0` if padded) |
| 27 | `h3_slot_mask` | `[C, M, S]` | `bool` | `True` for real argument slots in sub-clause `(c, m)` |
| 28 | `h3_clause_mask` | `[C, M]` | `bool` | `True` for real sub-clauses in candidate partition `c` |

### 2.5 Output Tensors (6 outputs)

| # | Output Tensor Name | Shape | Dtype | Semantics |
|---:|---|---|---|---|
| 1 | `h1_yogyata_logit` | `[P1]` | `float32` | Calibrated compatibility logit for `(K, R, A)` (`sigmoid` = `P(valid | K, R, A)`) |
| 2 | `h1_role_logits` | `[P1, 44]` | `float32` | Calibrated role logits over `EDGE_LABELS` (`0..43`) for `(K, A)`; mask to Paninian-legal roles for `A`'s vibhakti |
| 3 | `h2_attach_logit` | `[P2]` | `float32` | Calibrated attachment logit for `(H, M)` (`sigmoid` = `P(M modifies H)` vs independent) |
| 4 | `h2_mod_rel_logits` | `[P2, 12]` | `float32` | 12-way modifier/Shashthi relation logits (`MOD_REL_LABELS`, below) |
| 5 | `h3_coherence_logits` | `[C]` | `float32` | Global narrative & 3-way `(Karta, Kriya, Karma)` coherence score per candidate partition `c` |
| 6 | `node_embs` | `[N, 384]` | `float32` | Shared `E_lex` per-node representations |

---

## 3. Canonical Enum Tables (Locked)

### 3.1 `MOD_REL_LABELS` (12 classes — Head 2 `h2_mod_rel_logits`)
```json
[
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
  "KARTA_2_3_65"
]
```

### 3.2 `EDGE_LABELS` (44 classes — Head 1 `h1_role_id` / `h1_role_logits` & Head 3 `h3_role_id`)
100% identical to `v6.0` `EDGE_LABELS` (`0=NO_EDGE`, `1=KARTA`, ..., `43=SAMANADHIKARANA_SHARED_ENTITY`).

### 3.3 `UPASARGA_LIST` (25 IDs), `ONTOLOGY_LIST` (14 IDs), `KARMAKATVA_LIST` (4 IDs), `ABHIHITA_LIST` (4 IDs), `SANADI_LIST` (8 IDs), `KRT_CLASS_LIST` (12 IDs), `LINGA_BASE_LIST` (9 IDs), `LINGA_USED_LIST` (5 IDs)
100% identical to `v6.0` `paninigraph_model.py` constants.

---

## 4. Two-Pass Browser/Server Execution Pattern (< 3 ms Total)

1. **Pass 1 (Pairwise Yogyata + Samarthya, ~0.7 ms CPU/WASM)**:
   - Stage 1 builds the `N` canonical nodes and enumerates only Paninian-legal Head 1 `(K, R, A)` triples (`P1`) and Head 2 `(H, M)` pairs (`P2`).
   - Pass dummy `C=1, M=1, S=1` with `h3_slot_mask=[[[False]]]`, `h3_clause_mask=[[False]]`.
   - Read `h1_yogyata_logit`, `h1_role_logits`, `h2_attach_logit`, `h2_mod_rel_logits`.
2. **Deterministic Global Assignment Solver (Stage 2/4 in `/vakya/` & `pipeline/v7_factorizer_solver.py`)**:
   - Solves exact max-weight assignment over all `M <= 8` Kriyas enforcing Paninian Akanksha/valency (unique Karta/Karma unless Dvikarmaka 1.4.51 / Nic 1.4.52; mandatory Abhihita matching; mutual exclusion between `VISHESHANA` modifier attachment and independent `KARMA`/`KRIYA_VISHESHANA` attachment).
   - Emits top `K <= 4` valid sub-clause partitions.
   - If `K == 1` or top-1 margin is decisive -> **DONE in 1 ONNX call (< 1 ms)**.
3. **Pass 2 (Optional Head 3 Sub-Clause Rerank for Multi-Kriya Ambiguity, ~0.7 ms CPU/WASM)**:
   - Pass the same `N` nodes, dummy `P1=1, P2=1`, and the `C=K` candidate partitions in `h3_*`.
   - Combined score: `score(c) = sum(Head1) + sum(Head2) + lambda_h3 * h3_coherence_logits[c]` (`lambda_h3` calibrated on `val` and exported in `v7_export_manifest.json`).

---

## 5. Companion Ship Gates (`GATE V7-1 .. V7-6`)

We will train, export, and transparently report BOTH **RAW standalone neural metrics** and **full-pipeline metrics** on ALL 6 ship gates (`V7-1` bitwise 0.00% permutation drop, `V7-2` Kridanta voice >=95%, `V7-3` 3-Kriya & Same-Verb 2-Kriya >=85%, `V7-4` Polysemous/Adj/Shashthi >=90%, `V7-5` 4-Way Saptami >=90% & Classical Shloka >=95% RAW, `V7-6` <=35 MB INT8 / <=45 MB Web-INT8 / <=0.30% parity / <3 ms / >=99% 204-perm with 0 AI-Degraded / >=90% overall 13-Family).
