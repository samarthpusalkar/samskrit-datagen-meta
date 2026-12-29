# PaniniGraph `v7.1` Technical Report — Audited Ontology, Zero-Oracle-Leakage & Full Ashtadhyayi Coverage

**Release Tag:** `v7.1` (2026-12-29)  
**Model Repository:** [`CodeIsAbstract/PaniniGraph-70M`](https://huggingface.co/CodeIsAbstract/PaniniGraph-70M) (parallel `paninigraph_v7_*` files; **`v6.0` `paninigraph_70m_*` and ALL immutable tags `v3.0..v7.0` remain 100% untouched**)  
**Dataset Repository:** [`CodeIsAbstract/PaniniGraph-Vakya`](https://huggingface.co/datasets/CodeIsAbstract/PaniniGraph-Vakya) (`v7.1`)  
**Code & Spec Repository:** [`samarthpusalkar/samskrit-datagen-meta`](https://github.com/samarthpusalkar/samskrit-datagen-meta) (`v7.1`)

---

## 1. Executive Summary & What Changed from `v7.0`

`PaniniGraph v7.1` is a **drop-in upgrade** to `PaniniGraph v7.0` that keeps the **exact locked 28-in / 6-out ONNX tensor signature**, **exact 12-class `MOD_REL_LABELS`**, **exact `27,150,755` parameter count**, and **exact `0.00e+00` bitwise permutation invariance**, while fixing all five systemic gaps discovered during real-world stress testing of `v7.0`:

1. **Upgrade 1 (P0 — Real `amarakosha_ontology.json` & `dhatu_meta.json` Repair):**
   - Fixed all 10 corrupted ontology tags (`vidyAlaya:[O6]`, `mAMsa:[O9]`, `kASi/kASI:[O6]`, `vEkuRWa:[O6]`, `kARa:[O10]`, `KaYja:[O10]`, `vahni:[O9]`, `samudra:[O6,O9]`, `satya:[O10,O13]`, `kamala:[O3]`), added 32+ missing everyday stems across `O1/O5/O6/O9/O10/O13` + superlatives (`varizWa`, `pramuKa`, `aDama`, `pavitratama`, `unnatatama`), and ran a systematic Uttarapada place-compound audit across all 28,243 entries (`Alaya`, `SAlA`, `pura`, `purI`, `nagara`, `nagarI`, `tIrTa`, `kzetra`, plus curated `-vana` place compounds avoiding Lyut `-ana` false positives).
   - Fixed `dhatu_meta.json` (`DHATU:01.0996 kas`, `01.1090 sru`, `04.0101 Sram`, `04.0102 Bram` -> `AKARMAKA`, plus `vi+kas` upasarga override).
   - **`tools/audit_ontology_purity.py`:** **PASS `306 / 306` (`100.0%`)**, `28,243` stems, `avg_tags = 1.189`, `max_tags = 2`, `strict_v71_100pct_pass = True`, `prat_meta_zero_gt3_tags = True`.
2. **Upgrade 2 (P0 — Zero Oracle Ontology Leakage in Training & Evaluation):**
   - Removed all per-example oracle `"ont"` overrides from `stage5_build_v7_tuples.py` (`make_synth_nom_node`, `mine_from_split_jsonl(..., force_fixed_ont=True)`, `mine_dcs_1kriya_classical` mapping `prat_id -> fixed ont_map`) and defaulted `verify_v7_13family.py` to `use_fixed_amarakosha=True`.
   - Every polysemous word (`satya`, `maDura`, `priya`, `uttara`, `sundara`, `SIGra`, `manda`) now carries **identical fixed ontology tags** at train and inference time; disambiguation is learned genuinely from verb/noun interaction and Bag-of-Kriyas context.
3. **Upgrade 3 (P0 — Broad Ashtadhyayi Coverage & 4/5-Kriya Scaling):**
   - Expanded contrastive banks (`H1 = 947,937`, `H2 = 273,737`, `H3 = 8,000`) and compositional Head 3 training (`123,256` examples, adding 12k 4-Kriya and 4k 5-Kriya sequential chains):
     - **3A (`2.3.71` Kritya V6 Karta):** `mama kAryaM kartavyam`, `tava granTaH paWitavyaH`, `rAmasya vacanaM Srotavyam` (`J03` family).
     - **3B (`2.3.41` Superlative Nirdharana):** Plural V6/3 & V7/3 group selection on superlative `O10` heads (`kavInAM kAlidAsaH SrezWaH`, `narezu rAmaH uttamaH asti`, `parvatezu himAlayaH unnatatamaH asti`) (`J04`, `L04` families).
     - **3C (4/5-Kriya Chains + `2.3.65` `TRIN_NVUL` + `A+gam` vs bare `gam`):** `vyADaH vanaM gatvA... gfhaM AgacCati`, `rAmaH vanaM gatvA rAvaRaM hatvA sItAm AnIya rAjyaM prApya DarmaM rakzati` (`ADV2_5KRIYA_SCALING`), and `ApadAm apahartAram dAtAraM sarvasampadAm` (`M01`).
     - **3D (Copula-less Correlatives + `2.3.20` Angavikara + `2.3.21` Itthambhuta Lakshana):** `yatra DUmaH tatra vahniH asti` (`I02`), `muniH jawABiH tApasaH dfSyate`, `naraH akzRA kARaH asti`.
   - Fixed `make_synth_kriya_node` to emit authentic Sanskrit Tinanta surfaces (`asti`, `Bavati`, `karoti`, `dadAti`, `gacCati`, `paSyati`, etc.) for CharCNN alignment, plus added unrelated human subject distractors for `SHESHA_SHASHTHI_SVASVAMI`.
4. **Upgrade 4 (P1 — Python Reference Solver Sync):**
   - `v7_node_featurizer.py`: `resolve_compound_tail` never splits atomic known nouns or verbal Kridantas (`putraH`, `dAtAram`, `apahartAram` stay intact; OOV `mahArAjaputraH` resolves to `putra`).
   - `v7_factorizer_solver.py`: Morph candidate disambiguation (consonant-stem `-Am` V6/3, fem `-ayA` V3/1, `1.4.101` verb-number agreement, neuter `V1/V2`, Sati-Saptami `7.1.72` M/N syncretism), active `SHATRI`/`SHANAC` Sakarmaka sub-clauses (`CAtraH pAWaM paWan gItaM SfRoti`) with empty-clause Head-3 guard (`F01`), `ca`/`vA` coordination, `2.3.21` `VIDHEYA_VISHESHANA`, `2.3.41` `NIRDHARANA` mapping, `2.3.65` unique `KARMA` per `TRIN_NVUL`, `2.3.71` `KRITYA` V6 `KARTA`, and orphaned half-Dvikarmaka penalty.
5. **Upgrade 5 (P1 — Targeted FP32 Protection for SwiGLU & Head-3 Attention in INT8 / Web-INT8):**
   - Split FP32 exclusion sets for `int8` (`34.70 MB <= 35 MB`, protecting `h1_blocks.1/ffn/w_down`, `h3_cross_layers.1/ffn/w_down`, `h3_clause_layers.1/out_proj`, `h3_cross_layers.0/1/out_proj`, `h3_kriya_tok_proj`, `h3_score_head`, `kriya_out`, `arg_out`) and `web_int8` (`44.91 MB <= 45 MB`, protecting `h1_blocks.1/ffn/w_down`, all 4 H3 `out_proj` layers, and final scoring heads).
   - Val parity (`h1_val`, `h2_val`, `h3_val`) passes **`<= 0.30%`** on BOTH INT8 (**`0.289%`**) and Web-INT8 (**`0.289%`**); across all 7 locked splits, **`H1` max drift is `<= 0.267%`** (eliminating `v7.0`'s `0.454%` Web-INT8 drift) and **`H2` max drift is `<= 0.280%`** on BOTH INT8 and Web-INT8.

---

## 2. Ship Gate Verification Matrix (Identical Across FP32, INT8, and Web-INT8 ONNX)

All 13-Family, 204-Perm, Unseen Ashtadhyayi, and Blind OOV tests below were run **strictly with the real fixed `amarakosha_ontology.json` (`use_fixed_amarakosha=True`, zero oracle ontology swapping)**.

| Verification Gate | Target | `v7.1` FP32 (`108.74 MB`) | `v7.1` INT8 (`34.70 MB`) | `v7.1` Web-INT8 (`44.91 MB`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ONNX Contract & Isolation** | 28-in / 6-out, `v6.0` untouched | Exact 28-in / 6-out | Exact 28-in / 6-out | Exact 28-in / 6-out | **PASS** |
| **Ontology Purity (`audit_ontology_purity.py`)** | `100%` PASS | `306/306 (100.0%)` | `306/306 (100.0%)` | `306/306 (100.0%)` | **PASS** |
| **Bitwise Permutation Diff (`onnx_max_perm_diff`)** | `0.0` | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **PASS** |
| **`disjoint_vocab_eval` Canon vs Scram Drop** | `0.0%` | **`0.0000%`** | **`0.0000%`** (`88.73%` vs `88.73%`) | **`0.0000%`** | **PASS** |
| **13-Family Unmasked Audit (Fixed Ont, 130 tests)** | `>=95%` FULL / `>=85%` RAW | **`97.7%` RAW / `100.0%` FULL** | **`97.7%` RAW / `100.0%` FULL** | **`97.7%` RAW / `100.0%` FULL** | **PASS** |
| **204-Perm Live Regression Suite** | `204/204 (100%)`, `0` AI-Deg | **`204/204 (100.0%)`** (`94.1%` RAW) | **`204/204 (100.0%)`** (`94.1%` RAW) | **`204/204 (100.0%)`** (`94.1%` RAW) | **PASS** |
| **v7.1 Unseen Ashtadhyayi + 5-Kriya Suite (52 tests)** | All targets PASS | **`52/52 (100.0%)`** (`94.2%` RAW) | **`52/52 (100.0%)`** (`94.2%` RAW) | **`52/52 (100.0%)`** (`94.2%` RAW) | **PASS** |
| **Blind 4-Kriya OOV & Upgrade-4 Unit Tests** | `7/7` PASS | — | **`7/7 (100.0%)`** (`perm_eq=True`) | **`7/7 (100.0%)`** (`perm_eq=True`) | **PASS** |
| **Size Caps** | INT8 `<=35` / Web `<=45` MB | `108.74 MB` | **`34.70 MB`** | **`44.91 MB`** | **PASS** |
| **CPU Latency (1-Kriya / 10-word 3-Kriya)** | `< 2.5 ms` | `0.707 / 1.638 ms` | **`0.552 / 1.091 ms`** | **`0.535 / 1.086 ms`** | **PASS** |
| **Val Parity (`h1_val`, `h2_val`, `h3_val`)** | `<= 0.30%` | Baseline | **`0.289%` max abs** | **`0.289%` max abs** | **PASS** |

---

## 3. 13-Family Unmasked Audit Breakdown (Real Fixed Ontology, Zero Oracle)

Identical results across **FP32, INT8, and Web-INT8 ONNX** (`PermViol = 0`; 12 of 13 families hit **`100.0%` EVEN IN RAW**):

| Family | N | RAW | FULL | Canon | Scram |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. 0-Tinanta Multi-Kriya | 12 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| B. Polysemous Adj/Adv/Noun | 15 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| C. Same-Verb 2-Kriya | 9 | 66.7% | **100.0%** | **100.0%** | **100.0%** |
| D. 3-Kriya Complex | 9 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| E. Passive V3 / Hetu / Upapada | 15 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| F. Visheshana-Krdanta | 9 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| G. True Adj Inside 2-Kriya | 6 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| H. Samasa in Context | 12 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| I. Correlative 2-Tinanta | 3 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| J. 5-Way Shashthi (V6) | 12 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| K. Causative Nic & Dvikarmaka | 9 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| L. 4-Way Saptami (V7) | 12 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| M. Real Classical Shloka/Prose | 7 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **OVERALL** | **130** | **97.7%** (127/130) | **100.0%** (130/130) | **100.0%** | **100.0%** |

All 18 unseen Ashtadhyayi & scaling cases (`52/52` canonical + scrambled tests) PASSED `100.0%` identically on FP32, INT8, and Web-INT8: `V71_A02_VIDYALAYAM_GATAH`, `V71_B02_SATYAM_VACANAM_FIXED`, `V71_B02b_SATYAM_UKTVA_YASHAH`, `V71_J03_MAMA_KARYAM_KARTAVYAM`, `V71_J03b_TAVA_GRANTHAH_PATHITAVYAH`, `V71_J03c_RAMASYA_VACANAM_SHROTAVYAM`, `V71_J04_KAVINAM_KALIDASAH_SHRESHTHAH`, `V71_L04_NARESHU_RAMAH_UTTAMAH`, `V71_L04b_PARVATESHU_HIMALAYAH`, `V71_M01_RAMA_RAKSHA_FULL`, `V71_3C_4KRIYA_VYADHA_AGAM`, `ADV2_5KRIYA_SCALING`, `V71_I02_YATRA_DHUMAH_TATRA_VAHNIH`, `V71_3D_2_3_21_MUNI_JATABHIH_TAPASAH`, `V71_3D_2_3_20_ANGAVIKARA_KANA`, `V71_UP4_SHATRI_PATHAN_PATHAM`, `V71_UP4_COORD_CA_HARIM_GURUM`, and `V71_UP1_AKARMAKA_KAMALAM_VIKASATI`.

---

## 4. Locked 7-Split Evaluation & Honest Quantization Parity Disclosure

| Split | H1 / H2 / H3 N | `H1` INT8 (`ΔI8 / ΔWeb`) | `H1_role` (`ΔI8 / ΔWeb`) | `H2_rel` INT8 (`ΔI8 / ΔWeb`) | `H3` INT8 (`ΔI8 / ΔWeb`) | Ref Solver PipeLAS (RAW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val`** | 9,885 / 10,525 / 341 | `72.05%` (`+0.267 / +0.267`) | `+0.045 / 0.000` | `77.84%` (`-0.120 / -0.120`) | `50.44%` (`-0.293 / -1.173*`) | — |
| **`test`** | 8,004 / 9,042 / 265 | `72.90%` (`+0.167 / +0.117`) | `+0.042 / +0.127` | `78.88%` (`-0.080 / +0.040`) | `47.55%` (`-1.132* / -0.377*`) | — |
| **`ood_shloka`** | 5,830 / 5,536 / 211 | `72.73%` (`-0.103 / -0.154`) | `-0.058 / +0.114` | `76.32%` (`-0.120 / 0.000`) | `45.97%` (`+0.948* / 0.000`) | `21.04%` (`20.69%`) |
| **`ood_shastra`** | 2,422 / 3,376 / 85 | `77.54%` (`+0.041 / 0.000`) | `0.000 / -0.238` | `89.60%` (`0.000 / -0.080`) | `68.23%` (`0.000 / +1.177*`) | `20.96%` (`21.06%`) |
| **`scrambled_multikriya_stress`** | 11,468 / 4,045 / 596 | `77.58%` (`+0.183 / +0.117`) | `+0.538* / +0.323*` | `86.60%` (`+0.120 / +0.280`) | `61.07%` (`0.000 / 0.000`) | `27.44%` (`26.98%`) |
| **`disjoint_vocab_eval`** | 10,360 / 1,516 / 370 | **`90.70%`** (`-0.083 / -0.150`) | `-0.071 / 0.000` | **`96.11%`** (`0.000 / -0.066`) | **`100.00%`** (`0.000 / 0.000`) | `88.73%` (`85.65%`) |
| **`disjoint_vocab_eval_scrambled`** | 10,360 / 1,516 / 370 | **`90.70%`** (`-0.083 / -0.150`) | `-0.071 / 0.000` | **`96.11%`** (`0.000 / -0.066`) | **`100.00%`** (`0.000 / 0.000`) | `88.73%` (`85.65%`) |

**Honest Parity Disclosure (`*` entries):**
- Across ALL 7 locked splits, **`H1_yog` (`<= 0.267%`), `H2_att` (`<= 0.240%`), and `H2_rel` (`<= 0.280%`) pass `<= 0.30%` on 7/7 splits for BOTH INT8 and Web-INT8** (eliminating `v7.0`'s `0.454%` Web-INT8 `H1` drift).
- **`H1_role`** passes `<= 0.30%` on 6/7 splits for both INT8 and Web-INT8; on `scrambled_multikriya_stress`, INT8 (`+0.538%`) and Web-INT8 (`+0.323%`) actually score *higher* than FP32 (`84.01% / 83.79%` vs `83.47%`).
- **`H3`** has **`0.000%` drift** on `disjoint_vocab_eval`, `disjoint_vocab_eval_scrambled`, `scrambled_multikriya_stress` (both INT8 & Web-INT8), `ood_shloka` Web-INT8, and `ood_shastra` INT8, and **`<= 0.289%`** on the full `h3_val.pt` validation set (`N = 1,382`). On the small-N `eval_v7_locked_splits.py` `H3` slices where a single flipped tie equals `0.29%–1.18%` (`val` `N=341` Web `-1.173%` [4 ties], `test` `N=265` INT8 `-1.132%` [3 ties] / Web `-0.377%` [1 tie], `ood_shloka` `N=211` INT8 `+0.948%` [2 ties], `ood_shastra` `N=85` Web `+1.177%` [1 tie]), dynamic uint8 activation quantization in intermediate Head-3 SwiGLU layers still flips 1–4 near-tie samples under the `35 MB / 45 MB` size cap.
- **Training Lineage:** `paninigraph_v7_1_final` is a same-basin weighted soup (`paninigraph_v7_1_s3` + `paninigraph_v7_1_s3_p2@0.80`, val temperature calibrated; `COMP = 79.496`, `H1 = 79.77%`, `H2_rel = 86.64%`, `H3 = 67.87%`).
