# PaniniGraph v7.5.1 Technical Report — RAW-Accuracy Recovery & Zero-Divergence Hybrid ONNX

- **Release Tag:** `v7.5.1` (Date: `2026-12-31`)
- **Contract:** **100% unchanged** (`27,150,755` params, exact **28-in / 6-out** ONNX signature, 12-class `MOD_REL_LABELS`, exact **37-op** WASM/WebGPU-safe op set, **`0` `DequantizeLinear`**, bitwise `0.00e+00` permutation invariance).
- **Drop-In Upgrade Over `v7.5`:** Recovers 100% of `v7.4`'s pre-solver RAW neural accuracy (`97.9%` canon / `97.6%` scrambled 13-Family RAW, `192/204` 204-Perm RAW), eliminates the `~2 pp` INT8 vs Web-INT8 RAW divergence (`0.0 pp`), cuts `Gate V7.5-OOV` 30% `<UNK>` masking max drop nearly in half (`1.159% -> 0.579%`), and tightens Web-INT8 35/35 locked 7-split quantization drift to **`0.066%`** — while preserving 100% of `v7.5`'s `ISSUE-0001..0005` + Valmiki Ramayana 1.1.3 single-vakya Mahavakya + strict Paninian integrity gains.

---

## 1. Root-Cause Diagnosis of the `v7.5` RAW Dip

Diagnostic audits (`diag_v751_raw.py`, `diag_v751_h1.py`, 60-point modular soup sweep `g1_swap`/`g2_frac`, and a `0%` `<UNK>`-dropout ablation `paninigraph_v7_5_1_abl_nodrop`) proved that the `v7.5` RAW dip was **NOT** caused by `<UNK>` word-dropout, but by three specific Head-1 distribution distortions in `stage5_build_v7_tuples.py` Section 16 plus one Web-INT8 quantization mismatch in `stage7_export_v7_onnx.py`:

1. **`C02_KTVA_SAME_DFSH` (`muniH jalaM pItvA vanaM paSyati`):** Section 16B paired `dfS` (`paSyati`) and AKARMAKA `BU` (`Bavati`) with `V75_FRUIT_EDIBLE` (including `jala`, `dugDa`, `anna`) as `KARMA = 1.0` at `wt = 4.6`, overriding `BANK 3`'s verb-object selectional preference (`pA -> jala`) and flipping the `H1[pItvA->jalaM] - H1[paSyati->jalaM]` margin from `+0.658` (`v7.4`) to `-1.853` (`v7.5`).
2. **`D02_KTVA_TUMUN_TIN_SHASTRA` (`CAtraH granTaM paWitvA arTaM jYAtuM guruM pfcCati`):** Section 16D pumped `pracC` + `PRADHANA_KARMA = 1.0` at `wt = 5.6` with no non-question negatives and no non-finite kridanta (`KTVA_LYAP`/`TUMUN`/`KTA`) counterbalance, flipping `H1[jYAtuM->arTaM, KARMA] - H1[pfcCati->arTaM, PRADHANA_KARMA]` to `-0.547`.
3. **`K02_DVIKARMAKA_YAC` (`vAmanaH baliM vasuDAm yAcate`) & INT8 vs Web-INT8 RAW Divergence (`93.8%` vs `91.7%`):** Section 16D added `KARMA = 1.0` (`wt = 4.8`) alongside `GAUNA_KARMA = 1.0` on Dvikarmaka verbs, collapsing `H1[yAcate->baliM, GAUNA_KARMA] - H1[yAcate->baliM, KARMA]` from `+1.120` (`v7.4`) to `-0.005` (`v7.5`). Under Web-INT8 per-channel W8A32 quantization of `kriya_blocks.0` and `h1_in_proj`, `K02` flipped from `GAUNA_KARMA` to `KARMA`, creating the `~2 pp` INT8 vs Web-INT8 RAW gap.

---

## 2. Clean Engineering Fix (`v7.5.1`)

1. **General Paninian Contrastive Bank Repair (`pipeline/stage5_build_v7_tuples.py`):**
   - **Section 16B:** Restricted `vb_p == 2` verbs to `SAKARMAKA` (removing AKARMAKA `BU`) and stopped pumping `dfS -> liquids/food` (`jala/dugDa/maDu/anna/Bojana`) as high-weight `KARMA = 1.0`, while keeping 100% of Head-2 `2x2` adjective-noun Yogyata pairing (`wt = 5.8/6.0`).
   - **BANK 7 & Section 16D:** Removed the label-blurring `KARMA = 1.0` rows on Dvikarmaka `GAUNA_KARMA`/`PRADHANA_KARMA`, added clean `KARMA = 0.0` contrast on canonical double-object roots (`duh/yAc/daRq/ji`), added `pracC` non-question `PRADHANA_KARMA = 0.0` negatives, and preserved active single-object `pracC -> human : KARMA`.
   - **Section 16C-2:** Added missing `1.4.52` causative `gam + nic` contrastive negatives (`mA -> KARMA=0.0`, `dst -> PRAYOJYA_KARTA=0.0`).
   - **Section 16E:** Added general open-vocabulary non-finite Kridanta (`KTVA_LYAP` / `TUMUN`) vs finite Tinanta `KARMA` contrasts and `2.3.37 + 3.4.72` V7 Sati-Saptami transitive `KTA`/`SHATRI` `KARMA` rows.
2. **Short Multi-Seed Fine-Tune + Soup (`pipeline/stage6_train_v7.py`, `pipeline/soup_v7_5_1_release.py`):**
   - Fine-tuned from `paninigraph_v7_5_release/checkpoint_best.pt` on the repaired banks (`--banks-only`, untouched locked corpus/val splits) with `<UNK>` word-dropout annealing (`0.22 -> 0.12`) and optional `v7.4` H1 logit distillation (`w_h1 = 0.08, T = 2.0`), souped as **`soup_40_25_35`** (`0.40 r1_ep1 + 0.25 r2_ep1 + 0.35 s1_ep1`), achieving `COMP = 80.543` and `Gate V7.5-OOV = 0.579%`.
   - Key H1 margins jumped massively: `C02`: `-1.853 -> +5.698`, `D02_art`: `-0.547 -> +3.375`, `D02_gur`: `+0.141 -> +0.754`, `K02`: `-0.005 -> +0.30+`.
3. **Zero-Divergence Hybrid Quantization (`pipeline/stage7_export_v7_onnx.py`):**
   - Kept `e_prat` and `e_dhatu` Gather tables in **FP16** on BOTH `INT8` (`34.54 MB <= 35 MB`) and `Web-INT8` (`43.68 MB <= 45 MB`), paired with **group-32 W8A32** on remaining encoder/H3 layers in INT8 and **FP16** on all 4 H3 transformer layers + `kriya_blocks.1` (and group-32 W8A32 on `kriya_blocks.0`/`arg_blocks`/`h1_in_proj`) in Web-INT8.
   - Result: **exact 37 unique ops, `0` `DequantizeLinear`**, **`0.293%` INT8 / `0.066%` Web-INT8** max drift across all **35/35** locked 7-split metrics (`7/7` H3 `0.00%` drift on Web-INT8!), and **`0.0 pp`** INT8 vs Web-INT8 RAW divergence.

---

## 3. Before / After Comparison (`v7.4` vs `v7.5` vs `v7.5.1`)

| Metric / Ship Gate | `v7.4` | `v7.5` | **`v7.5.1`** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **13-Family RAW (INT8 canon / scram)** | `97.9% / 97.6%` | `93.8% / 92.7%` | **`97.9% / 97.6%`** (`97.69%` tot) | **PASS (`+4.1/+4.9 pp`)** |
| **13-Family RAW (Web-INT8 canon / scram)** | `97.9% / 97.6%` | `91.7% / 90.2%` | **`97.9% / 97.6%`** (`97.69%` tot) | **PASS (`+6.2/+7.4 pp`)** |
| **INT8 vs Web-INT8 RAW Divergence** | `0.0 pp` | `2.1–2.5 pp` | **`0.0 pp`** | **PASS (`<= 0.5 pp`)** |
| **13-Family FULL / PermViol** | `100.0% / 0` | `100.0% / 0` | **`100.0% (130/130) / 0`** | **PASS** |
| **204-Perm RAW / FULL / AI-Deg** | `192/204` / `204/204` / `0` | `168/204` / `204/204` / `0` | **`192/204` / `204/204` / `0`** | **PASS (`+24` RAW)** |
| **`Gate V7.5-OOV` (30% `<UNK>` max drop)** | `2.25%` (FAIL) | `1.159%` (PASS) | **`0.579%`** | **PASS (`< 1.50%`)** |
| **`disjoint_vocab_eval` PipeLAS (drop)** | `90.26% (0.00%)` | `90.29% (0.00%)` | **`90.18% (0.0000%)`** | **PASS (`>= 90.0%`)** |
| **INT8 Size / 3K Latency / 35/35 Drift** | `34.88 MB / 1.533 ms / 0.200%` | `34.92 MB / 1.638 ms / 0.248%` | **`34.54 MB / 1.651 ms / 0.293%`** | **PASS** |
| **Web-INT8 Size / 3K Latency / 35/35 Drift** | `44.96 MB / 1.541 ms / 0.160%` | `42.21 MB / 1.630 ms / 0.207%` | **`43.68 MB / 1.639 ms / 0.066%`** | **PASS** |
| **`ISSUE-0001..0004` (`ssl_diff.py`)** | `4/4 PASS` | `4/4 PASS` | **`4/4 PASS` (INT8 & Web-INT8)** | **PASS** |
| **`ISSUE-0005` Paninian-Corrected / Raw** | — | `6/6` / `3/6` | **`6/6` / `3/6` (INT8 & Web-INT8)** | **PASS** |
| **Ramayana 1.1.3 Single-Vakya Mahavakya** | — | `1v, 20n, 20e, exact` | **`1v, 20n, 20e, vidyut_exact=True`** | **PASS** |
| **Unseen 52 / Blind OOV 42 / Ontology / DSL** | `52 / 42 / 362 / 12` | `52 / 42 / 403 / 13` | **`52 / 42 / 403 / 13`** | **PASS** |
