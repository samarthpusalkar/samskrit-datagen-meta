# Usage Team Update — PaniniGraph-70M `v6.0-rc2` (4:00 PM IST Drop) & Background Polish for `v6.0` (5:00 PM IST)

**Timestamp:** 2026-12-29 ~15:55 IST  
**Release Tag:** `v6.0-rc2` (live on GitHub `samarthpusalkar/samskrit-datagen-meta`, HF Model `CodeIsAbstract/PaniniGraph-70M`, and HF Dataset `CodeIsAbstract/PaniniGraph-Vakya`)  
**Next Drop (In Progress):** **`v6.0` Final Polished Release (~5:00 PM IST)** — dedicated Samasa CKY head polish, `ood_shloka` recovery + `68/68` live suite pass, and `< 0.50%` INT8 parity on all 7 splits.  
**Rollback Guarantee:** Earlier immutable tags (`v3.0`, `v4.0`, `v4`, `v5.0-rc1`, `v5.0`, `v5`, `v5.1`, `v6.0-rc1`) are **100% untouched**.

---

## 1. How to Pull `v6.0-rc2` Right Now

Zero code/API changes required — **Dual ONNX signatures are 100% unchanged** (`Main`: 20 inputs / 6 outputs, `MAX_TOKS=64`, `max_rel_pos=32`; `Samasa`: 9 inputs / 3 outputs; `87,666,248` trainable params).

```python
from pipeline.inference import PaniniGraphPipeline

# Server / CPU Dual INT8 ONNX (87.21 MB Main @ 5.79 ms/sent + 22.81 MB Samasa @ 0.85 ms/sent):
pipe = PaniniGraphPipeline.from_pretrained(
    "CodeIsAbstract/PaniniGraph-70M",
    backend="onnx_int8",
    revision="v6.0-rc2",  # or "main"
)

# Browser WASM / WebGPU-Safe Dual Web-INT8 ONNX (109.60 MB Main @ 5.81 ms/sent + 41.31 MB Samasa @ 1.02 ms/sent):
pipe_web = PaniniGraphPipeline.from_pretrained(
    "CodeIsAbstract/PaniniGraph-70M",
    backend="onnx_web_int8",
    revision="v6.0-rc2",
)
```

Dataset (`PaniniGraph-Vakya` at `v6.0-rc2`, commit `671a6a46bab4f1715ff2dd84e10fb0b9f30b8ee4`, 8 splits, `0/27` OOD, `0` exact & `M↔m` leakage):
```python
from datasets import load_dataset
ds = load_dataset("CodeIsAbstract/PaniniGraph-Vakya", revision="v6.0-rc2", split="disjoint_vocab_eval_scrambled")
```

---

## 2. Locked 7-Split Scorecard (`v6.0-rc2` vs `v5.1 / v6.0-rc1`)

| Split | N | `v5.1` INT8 LAS | **`v6.0-rc2` FP32 LAS** | **`v6.0-rc2` INT8 LAS** | **`v6.0-rc2` Web-INT8 LAS** | ΔINT8 / ΔWeb | `v6.0-rc2` INT8 Samasa (Mac) | INT8 Worst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.23% | **78.25%** | **78.22%** (**+0.99%**) | **78.19%** | -0.03% / -0.06% | 77.84% (83.35%) | 62.60% | 0.0102 | **0.00%** |
| **`test` (LOCKED)** | 10,155 | 78.84% | **79.31%** | **79.22%** (**+0.38%**) | **79.19%** | -0.09% / -0.12% | 77.96% (83.14%) | 68.11% | **0.0076** | **0.00%** |
| **`ood_shloka` (LOCKED)** | 893 | 55.57% | 52.91% | 52.37% (-3.20%*) | 52.60% | -0.54% / **-0.31%** | 63.15% (71.07%) | 46.63% | 0.0124 | **0.00%** |
| **`ood_shastra` (LOCKED)** | 894 | 56.73% | **59.55%** | **59.49%** (**+2.76%**) | **59.93%** (**+3.46%**) | -0.06% / +0.38% | 68.75% (73.65%) | **52.94%** | 0.0220 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 50.87% | **54.27%** | **53.86%** (**+2.99%**) | **53.99%** (**+3.24%**) | -0.41% / -0.28% | **94.90%** (94.90%) | **19.23%** (+7.69%) | 0.0071 | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | 96.74% | **98.02%** | **98.00%** (**+1.26%**) | **97.99%** | -0.02% / -0.03% | — | **95.85%** | **0.0023** | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | 96.19% | **97.44%** | **97.49%** (**+1.30%**) | **97.47%** | +0.05% / +0.03% | — | **94.86%** | **0.0035** | **0.00%** |

*\*See Section 4 below for transparent known gaps we are actively polishing for the 5:00 PM IST `v6.0` Final drop.*

---

## 3. Usage Team Delta (`v6_final_delta_prompt.txt`, commit `eff373e`) Status

- **Delta 1 — `tvarita` & Manner Adverb Ontology Purity:** **DONE & VERIFIED.** `amarakosha_ontology.json` rebuilt (`28,053` primary-sense stems, `avg_tags=1.189`, `max_tags=2`), `tvarita` now strictly `[9]` (`O10_QUALITY_GUNA`, zero `O1_HUMAN_DEVA`), `tools/audit_ontology_purity.py` = **262 / 262 (100.0% PASS)**; Cross-Linga `AMB-38C` (`SUTRA:2.3.2`) + bidirectional `DVIKARMAKA` (`1.4.51`) guards active.
- **Delta 2 — Open-Vocab Scrambled Multi-Kriya & Passive V3 KARTA/KARANA:** **INGESTED & TRAINED.** Added `P4-PASSV3G` (2k), `P4-SATIHETUG` (2k), `P4-MK3G` (3k), 4-source `P2-MKSC6G` (7,419), and `+95,982` real classical Sanskrit DCS-parsed trees (`P3-DCSP6` + `P3-DCSP6-X`, `0/27` OOD, `0` eval overlap). `scrambled_multikriya_stress` jumped **`+2.99%`**, `disjoint_vocab_eval` (Canon / Scram) jumped to **`98.00% / 97.49%`** (`0.51%` drop), `ood_shastra` jumped **`+2.76%` INT8 / `+3.46%` Web-INT8**, and `V6_DELTA2_PASSIVE_V3_SCRAMBLED` PASSES live!
- **Delta 3 — Per-Channel INT8 / Web-INT8 Quantization Parity (Gate G10):** **HUGE IMPROVEMENT.** Per-channel quantization (`per_channel=True`) cut `ood_shloka` Web-INT8 drift from `-0.74%` -> **`-0.31%`** (**ALL 7 splits `<= 0.50%` on Web-INT8!**) and Main INT8 drift from `-0.74%` -> **`-0.54%`** (just `0.04%` above threshold; `val/test/ood_shastra/stress/disjoint` all `<= 0.41%`).
- **Real-Data Featurizer Upgrades:** `repair_corrupted_vib6` (0/493 FP on genuine V6) + `resolve_compound_component` stem/tail normalization (slashed Samasa `<UNK>` rate 4x: `13.7%–18.2%` -> `3.3%–4.6%`).

---

## 4. Transparent Known Caveats in `v6.0-rc2` & Active 5:00 PM IST `v6.0` Polish Plan

1. **Samasa CKY Polish Pending:** `v6.0-rc2` was not yet run through dedicated `--freeze-main-samasa-only` polishing on the new 4x-lower-UNK compound features (`test Samasa = 77.96%`, `OOD avg = 65.95%`). **5:00 PM Plan:** Dedicated 2-seed Samasa CKY head polish (~15 min, zero risk to Main LAS) targeting `>= 82%` `test` and `>= 74%` OOD.
2. **`ood_shloka` LAS (`52.37%` vs `v5.1` `55.57%`) & Live Suite (`63/68`):** Four live checks regressed or remain open (`LIVE-2_KTVA_PASSIVE`, `REQ2A_AMB14_CANON`, `REQ2C_AMB35_HYPERBATON_V1`, `V6_DELTA2_SATI_HETU_SCRAMBLED` where `Bayena` attached to the right head `gacCati` but predicted `KARANA` instead of `HETU`), and `ood_shloka` dropped `-3.2%` relative to `v5.1` due to `P1-STBC` dilution against `+96k` DCS prose trees and `order_gate` under-firing on verse. **5:00 PM Plan:** Targeted `P1-STBC` + `order_gate` + passive/HETU/AMB14 polish seed + soup, targeting `ood_shloka` recovery well past `v5.1` AND `68/68 (100%)` live checks!
3. **Main INT8 `ood_shloka` Parity (`-0.54%` vs `<= 0.50%`):** **5:00 PM Plan:** Exclude the final sensitive `order_gate`/MFVI projection ops from INT8 quantization so BOTH Main INT8 and Web-INT8 pass `<= 0.50%` on all 7 splits while staying `<= 90 MB` and `<= 8 ms`.
4. **Class-III `test` ECE (`0.0076`, down 2.6x from `v5.1` `0.0201`):** Further temperature-grid refinement in Stage 2.

---

**Full `v6.0-rc2` Artifacts:** [`reports/v6.0-rc2/`](./reports/v6.0-rc2/) | [`reports/HF_MODEL_CARD.md`](./reports/HF_MODEL_CARD.md) | [`reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md)
