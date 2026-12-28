---
language:
- sa
- en
license: apache-2.0
library_name: pytorch
tags:
- sanskrit
- samskritam
- panini
- ashtadhyayi
- neuro-symbolic
- dependency-parsing
- karaka
- samasa
- onnx
- int8
- webgpu
- graph-transformer
model-index:
- name: PaniniGraph-70M-v4
  results:
  - task:
      type: structured-prediction
      name: Paninian Vakya Semantic Graph & Samasa Disambiguation
    dataset:
      name: Samskrit-Meta-Data-Rules v4 Harmonized Locked Test (DCS + UD-Vedic + UD-UFAL + UoH STBC + DepNeCTI)
      type: custom
      split: test
    metrics:
    - name: Paninian Invariant Violations (FP32 & Dual INT8 ONNX)
      type: invariant_violation_pct
      value: 0.0
    - name: Unary Disambiguation Accuracy (FP32 / Dual INT8 ONNX)
      type: accuracy
      value: 98.86
    - name: DAG LAS F1 (FP32)
      type: f1
      value: 78.95
    - name: DAG LAS F1 (Dual INT8 ONNX)
      type: f1
      value: 78.92
    - name: Samasa Full Macro+Case F1 (FP32 / Dual INT8 ONNX)
      type: f1
      value: 74.78
    - name: Class-III Top-2 Recall
      type: recall
      value: 100.0
    - name: Class-III Calibration ECE
      type: ece
      value: 0.0023
---

# PaniniGraph-70M (`v4.0`) — Neuro-Symbolic Paninian Sanskrit Disambiguator & Dual Browser-Ready ONNX Bundle

**`PaniniGraph-70M v4.0`** is an **`84,260,465`-parameter** neuro-symbolic Factored Candidate-Graph Transformer for Classical, Epic, Vedic, and Shastra Sanskrit (**canonical SLP1 encoding**), paired with a **0-parameter deterministic Paninian Constraint Decoder (`INV-01..INV-24`)** guaranteeing **`0.00%` Paninian grammar violations** across both PyTorch FP32/FP16 and quantized **Dual INT8 ONNX** runtimes.

- **GitHub Repository (Code, Specs, Schemas, Reports):** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta)
- **Version Traceability & Rollback:**
  - **`v4.0` / `v4` / `main`** (current): Dual Main + Samasa ONNX (`INT8` & browser-safe `WEB_INT8`), 2nd-order pairwise morphological biases, GAP-1..GAP-7 upgrades, canonical treebank harmonization, `2,098/2,229` observed Dhatus, `100.0%` Class-III Top-2 recall across all 5 splits.
  - **`v3.0`** (archived immutable tag): Original v3 release (`84,259,829` params). Load anytime via `revision="v3.0"`!

---

## What's New in `v4.0` (Addressing `GAP-1` through `GAP-7`)

1. **Dual Browser-Ready ONNX Bundle (`GAP-1`)**:
   - Main Vakya graph (`paninigraph_70m_int8.onnx`: **`83.03 MB`**, `4.26 ms/sent` CPU) now outputs `z_tokens` alongside `(unary, arc_head, arc_dag, rel, adhyahara)`.
   - Companion **Samasa CKY ONNX graph** (`paninigraph_70m_samasa_int8.onnx`: **`24.49 MB`**, `0.58 ms/sent` CPU) runs end-to-end compound Macro + Case + Split decoding directly in ONNXRuntime — eliminating the PyTorch-only Samasa limitation from `v3.0`!
   - Dedicated **Browser WASM/WebGPU-Safe** `MatMul+Gemm`-only variants (`paninigraph_70m_web_int8.onnx` `125.38 MB` + `paninigraph_70m_samasa_web_int8.onnx` `62.96 MB`, zero quantized `Gather` ops).
2. **Canonical Treebank Convention Harmonization (Workstream 1)**:
   - Unified conflicting particle & subordination labels (`na/mA`, `ca/vA/aTavA`, `iti`, `eva/hi/tu/api/vE/Kalu`, `iva`, `Tumun`, `Ktva/Lyap`) deterministically across DCS, UD-Vedic, UD-UFAL, and UoH STBC splits.
3. **2nd-Order Pairwise Morphological Agreement & Selective Anti-Position-Shortcut (`v4` Architecture, +636 params)**:
   - Differentiable, ONNX/WebGPU-safe 12-d pairwise morphological agreement & role compatibility features (`same_vib`, `same_linga`, `same_vac`, `full_samanadhikarana`, `src_tinanta`, `src_kridanta`, `dst_v1/v2/v3/v4_abstract/v4_human/v6`) injected into `token_graph_layer`, `arc_tok_logits`, and `rel_logits`.
   - Selective enclitic-preserving positional dropout + `WRONG_HEAD_CONFUSION` multi-kriya contrastive margin loss.
4. **Hard Paninian Decoder Upgrades (`GAP-7` + `04108e1`, 0 Params)**:
   - `VIRTUAL_ROOT` legality mask preventing oblique/V2 Subantas from attaching to `VIRTUAL_ROOT` when an overt Kriya exists.
   - Multi-Kriya non-Dvikarmaka 1-to-1 Karma bipartite allocation (`GAP-7`).
   - Passive V2 syncretism guard, Tumun/Ktva/`na` masks, secondary DAG `KARMA` uniqueness (`INV-19`), and `SUTRA:1.4.105` Uttama/Madhyama Adhyahara recovery (`GAP-6`).
5. **94.1% Ashtadhyayi Dhatupatha Coverage (`2,098 / 2,229` Observed Dhatus)**:
   - Expanded from `1,178` (`v3.0`) to **`2,098 / 2,229`** via DCS concordance mining + ontology-constrained Vidyut Prakriya backfill, plus targeted `AMB-19`, `AMB-21/28`, `AMB-25`, `GAP-6`, and non-STBC multi-kriya cross-clause scrambles (`0` split leakage across all 6 splits).
6. **Vidyut 0.4.0 Kosha Lattice Fix**:
   - Fixed `PaniniEngine` enum parsing (`repr()` vs SLP1 `str()`), restoring exact `Vibhakti`, `Prayoga`, `Purusha`, `Vacana`, and `Linga` lattice generation at live inference time.

---

## Locked 5-Split Evaluation: `v3.0` vs `v4.0` (PyTorch FP32 & Dual INT8 ONNX)

All evaluations below use the **identical harmonized splits** with strict **0 group & surface leakage** against `train` (`157,615` records).

### 1. `v3.0` vs `v4.0` Comparison (FP32 Reference)

| Split | Sentences | `v3.0` LAS | **`v4.0` LAS** | **ΔLAS** | `v4.0` Unary | `v4.0` Samasa Full (Macro) | `v4.0` C2 Worst | `v4.0` C3 Top-2 | `v3.0` -> **`v4.0` ECE** | INV Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl` (LOCKED)** | `10,155` | `78.06%` | **`78.95%`** | **`+0.89%`** | **`98.86%`** | `74.78% (80.31%)` | **`69.02%`** | **`100.00%`** | `0.0029` -> **`0.0023`** | **`0.00%`** |
| **`val.jsonl`** | `9,326` | `76.73%` | **`77.65%`** | **`+0.92%`** | **`98.88%`** | `74.93% (81.61%)` | **`64.91%`** | **`100.00%`** | `0.0046` -> **`0.0028`** | **`0.00%`** |
| **`ood_shloka.jsonl` (LOCKED)** | `893` | `55.43%` | **`56.49%`** | **`+1.06%`** | `97.90%` | `60.81% (67.72%)` | `42.86%` | **`100.00%`** | `0.0163` -> **`0.0157`** | **`0.00%`** |
| **`ood_shastra.jsonl` (LOCKED)** | `894` | `55.83%` | **`56.27%`** | **`+0.44%`** | `97.69%` | `64.36% (69.40%)` | **`50.26%`** | **`100.00%`** | `0.0236` -> **`0.0203`** | **`0.00%`** |
| **`scrambled_multikriya_stress.jsonl`** | `600` | `48.36%` | **`52.52%`** | **`+4.16%`** | `98.85%` | **`95.92% (95.92%)`** | `23.08%` | **`100.00%`** | `0.0081` -> **`0.0064`** | **`0.00%`** |

### 2. Mandatory Dual INT8 ONNX Evaluation Gate (`paninigraph_70m_int8.onnx` + `paninigraph_70m_samasa_int8.onnx`)

| Split | Dual INT8 Unary | Dual INT8 UAS / LAS | **INT8 vs FP32 ΔLAS** (Gate `≥ -0.50%`) | Dual INT8 Samasa Full (Macro) | Dual INT8 ECE (**ΔECE**, Gate `≤ 0.005`) | INT8 INV Viol | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl` (LOCKED)** | **`98.85%`** | **`83.77% / 78.92%`** | **`-0.03%`** | **`74.68% (80.25%)`** | **`0.0025`** (`+0.0002`) | **`0.00%`** | ✅ **PASS** |
| **`val.jsonl`** | **`98.86%`** | **`82.65% / 77.62%`** | **`-0.03%`** | **`74.85% (81.45%)`** | **`0.0041`** (`+0.0013`) | **`0.00%`** | ✅ **PASS** |
| **`ood_shloka.jsonl`** | **`97.94%`** | **`65.53% / 56.64%`** | **`+0.15%`** | **`61.42% (68.12%)`** | **`0.0152`** (`-0.0005`) | **`0.00%`** | ✅ **PASS** |
| **`ood_shastra.jsonl`** | **`97.70%`** | **`61.89% / 56.10%`** | **`-0.17%`** | **`64.51% (69.40%)`** | **`0.0214`** (`+0.0011`) | **`0.00%`** | ✅ **PASS** |
| **`scrambled_multikriya_stress.jsonl`** | **`98.83%`** | **`55.99% / 52.36%`** | **`-0.16%`** | **`95.92% (95.92%)`** | **`0.0068`** (`+0.0004`) | **`0.00%`** | ✅ **PASS** |

---

## Exported Artifacts & Latency Benchmarks (`T=10, K=4` Main; `S=2, M=3` Samasa)

| Artifact | Quant Ops | Size (MB) | Latency (ORT CPU / GPU BF16) | Recommended Target |
| :--- | :---: | :---: | :---: | :--- |
| **`paninigraph_70m_int8.onnx`** | `MatMul+Gemm+Gather` | **`83.03 MB`** | **`4.26 ms`** (CPU) | Server / Desktop / Edge Vakya |
| **`paninigraph_70m_samasa_int8.onnx`** | `MatMul+Gemm+Gather` | **`24.49 MB`** | **`0.58 ms`** (CPU) | Server / Desktop / Edge Samasa CKY |
| **`paninigraph_70m_web_int8.onnx`** | `MatMul+Gemm` only | **`125.38 MB`** | **`4.21 ms`** (CPU) | Browser `onnxruntime-web` (WASM/WebGPU) Vakya |
| **`paninigraph_70m_samasa_web_int8.onnx`** | `MatMul+Gemm` only | **`62.96 MB`** | **`0.58 ms`** (CPU) | Browser `onnxruntime-web` (WASM/WebGPU) Samasa |
| `paninigraph_70m_fp32.onnx` | FP32 | `292.06 MB` | `7.44 ms` (CPU) | Reference ONNX Vakya (`max_diff=1e-5`) |
| `paninigraph_70m_samasa_fp32.onnx` | FP32 | `96.81 MB` | `0.59 ms` (CPU) | Reference ONNX Samasa (`max_diff=1e-5`) |
| `paninigraph_70m_fp16.pt` | PyTorch FP16 | `168.59 MB` | **`3.43 ms`** (RTX 5080 BF16) | GPU Server / Batch Inference |
| `paninigraph_70m_fp32.pt` | PyTorch FP32 | `337.12 MB` | — | Fine-Tuning / Research Reference |

---

## Live Samskrit Benchmark Outputs (Verified Directly on Dual INT8 ONNX & Web-INT8 ONNX)

- **`bARena rAvaRaH rAmeRa hanyate`** (Karmani order flip + V3 Karta vs Karana):
  - `hanyate --[KARANA]--> bARena (0.98)`, `hanyate --[KARMA]--> rAvaRaH (0.98)`, `hanyate --[KARTA]--> rAmeRa (0.96)`, `INV_VIOL=False`
- **`ApadAm apahartAram SrIrAmam namAmi`** (Live Kridanta `2.3.65` Shashthi Karma + `1.4.105` Adhyahara):
  - `apahartAram --[KARMA]--> ApadAm (0.97)`, `SrIrAmam --[VISHESHANA_ATTRIBUTIVE]--> apahartAram (0.98)`, `namAmi --[KARMA]--> SrIrAmam (0.98)`, `ADHYAHARA: DROPPED_KARTA (namAmi)`, `INV_VIOL=False`
- **`daSaraTaH putralABAya kartum fzIn AhUtavAn izwim`** (GAP-7 Scrambled Multi-Kriya + AMB-19 Tadarthya + Samasa):
  - `kartum --[TADARTHYA_PRAYOJANA]--> putralABAya (0.92)`, `AhUtavAn --[KRIYA_SUBORDINATION_HETU_TUMUN]--> kartum (0.76)`, `AhUtavAn --[KARTA]--> daSaraTaH (0.96)`, `AhUtavAn --[KARMA]--> fzIn (0.98)`, `kartum --[KARMA]--> izwim (0.98)`, `SAMASA[putralABAya]: TATPURUSHA_VIBHAKTI | V6 (p=0.834)`, `INV_VIOL=False`
- **Samasa CKY ONNX Verification**:
  - `mahArAjaH` -> `KARMADHARAYA | V1_SAMANADHIKARANA (p=0.840)`
  - `devAlaye` -> `TATPURUSHA_VIBHAKTI | V6 (p=0.834)`
  - `putralABAya` -> `TATPURUSHA_VIBHAKTI | V6 (p=0.834)`

---

## Quickstart Usage & Version Rollback

```bash
pip install torch onnxruntime huggingface_hub numpy
```

```python
from huggingface_hub import hf_hub_download
import importlib.util, sys

# Download self-contained model & inference code from Hugging Face (pin revision="v4.0" or "v3.0")
rev = "v4.0"
model_py = hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "paninigraph_model.py", revision=rev)
infer_py = hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "inference.py", revision=rev)
sys.path.insert(0, str(__import__("pathlib").Path(model_py).parent))

from inference import PaniniGraphPipeline

# 1. Compact Dual INT8 ONNX (83 MB Main + 24.5 MB Samasa CKY, ~4.8 ms/sent CPU):
pipe = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v4.0")

# 2. Browser WASM/WebGPU-safe Dual INT8 ONNX (MatMul+Gemm only):
pipe_web = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v4.0")

# 3. PyTorch GPU FP16:
pipe_gpu = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="pytorch_fp16", device="cuda", revision="v4.0")

# 4. Rollback to archived v3.0 anytime:
pipe_v3 = PaniniGraphPipeline.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v3.0")
```

## License & Citation

Apache-2.0. Built on the formal neuro-symbolic Paninian dataset specification in [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) with Vidyut 0.4.0 Prakriya & Kosha, DCS, UD-Vedic, UD-UFAL, UoH STBC, and DepNeCTI.
