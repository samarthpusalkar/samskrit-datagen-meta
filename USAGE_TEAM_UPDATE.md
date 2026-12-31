# Usage Team Update — PaniniGraph `v7.6` LIVE Release (`ISSUE-0006` Exhaustive Ashtadhyayi Sutra Coverage & Generalization + `16/16` Gold `.ssl` Exact) + `v7.5.1..v6.0` Untouched Baselines

> **[2026-12-31 `v7.6` LIVE RELEASE — DROP-IN UPGRADE OVER `v7.5.1` | `100%/100%` 13-FAMILY & `204/204` PERM RAW | `16/16` GOLD `.ssl` EXACT]**  
> **`PaniniGraph v7.6`** passes the strict AST Ashtadhyayi Sutra Coverage Gate (`tools/audit_v7_sutra_training_coverage.py --strict`: **`33/33`** H1 roles, **`11/11`** H2 rels, **`29/29`** canonical sutra blocks, **`0`** micro-list memorization loops, **`0`** contradictory supervision), sets a new all-time Val Composite record (**`81.196`**, `+0.653`), hits **`100.0% / 100.0%`** 13-Family RAW & **`204/204 (100.0%)`** 204-Perm RAW identically across FP32 / INT8 / Web-INT8 (**`0.0 pp`** divergence!), scores **`14/14` (`99.03%` overall)** on the held-out Ashtadhyayi Sutra Audit, and achieves **`16/16` (`100.0%`) Exact Match PASS (`LAS=1.0000`, `vidyut_exact=True`)** across ALL `ISSUE-0001..0006` gold `.ssl` fixtures (including `ISSUE-0005 #5` `mAm -> ekam` & enclitic `te` `1.4.33`) + Valmiki Ramayana 1.1.3 (`vidyut_exact=True`) — with **`27,150,755` params and the exact locked 28-in / 6-out ONNX contract unchanged from `v7.0..v7.5.1`**!  
> Live on GitHub (`samarthpusalkar/samskrit-datagen-meta`, tag `v7.6`), HF Model (`CodeIsAbstract/PaniniGraph-70M`, tag `v7.6`), and HF Dataset (`CodeIsAbstract/PaniniGraph-Vakya`, tag `v7.6`).  
> **`v6.0` (`paninigraph_70m_*`) and ALL immutable earlier tags (`v3.0..v7.5.1`) remain 100% live and untouched.**

## Live `v7.6` Release — Quick Pull & Verified Ship Gates

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report, Release JSON & Audits:** [`reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md`](./reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md) | [`reports/v7.6/release_report.json`](./reports/v7.6/release_report.json) | [`issues/ISSUE-0006`](./issues/ISSUE-0006_exhaustive_paninian_sutra_coverage_and_training_generalization.md)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner
from tools.vakya_ai_bridge import VakyaAIBridge

# Server/CPU compact INT8 (34.70 MB @ 0.710 ms 1K / 1.626 ms 3K, <=0.293% 35/35 7-split drift, 0 DequantizeLinear, exact 37 ops):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.6")
# Browser WASM / WebGPU-Safe (44.97 MB @ 0.688 ms 1K / 1.608 ms 3K, <=0.134% 35/35 7-split drift, 7/7 H3 0.00%, exact 37 ops, 0 DequantizeLinear):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.6")

bridge = VakyaAIBridge.from_pretrained(v7_revision="v7.6", backend="onnx_int8")
res = bridge.parse_text("svadate te granTasya paWanaM CAtreRa", mode="dag", script="slp1", recompile_check=True)
# CLI: python3 tools/vakya_ai_bridge.py parse --revision v7.6 "<sanskrit>"
```

### What `v7.6` Upgraded Over `v7.5.1` (`ISSUE-0006` + `ISSUE-0005 #5` — Identical Across FP32, `onnx_int8` & `onnx_web_int8`)
1. **Strict AST Ashtadhyayi Sutra Coverage (`--strict` exit `0`) + Record Neural Generalization:** Eliminated all 30 legacy low-entropy micro-list memorization loops (`<= 8.0x` amp), removed the biased `1,200x (aDikAraH, te V6)` loop and contradictory `ekam` supervision, and added open-vocabulary Vidyut + Amarakosha (`28,305` stems) + Kosha (`76,507` stems) coverage for all `33/33` H1 roles, `11/11` H2 rels, and `29/29` sutra blocks (`5,600` balanced sutra train graphs). Result: Val `COMP = 81.196` (`+0.653`), **`100.0%/100.0%` 13-Family RAW**, **`204/204 (100.0%)` 204-Perm RAW**, **`14/14` (`99.03%`)** held-out Sutra Audit, **`90.35%`** `disjoint_vocab_eval` (`0.0000%` drop), and **`Gate V7.5-OOV` PASS** (`1.159%` INT8 / `1.304%` Web-INT8 `< 1.50%`).
2. **All 6 Structural Gaps + `16/16` Gold `.ssl` Exact Match PASS (`vidyut_exact=True`):** Dynamic `v7_kosha_fixed_linga.json` `2.2.24` Bahuvrihi theorem (zero static stem whitelists!), Stage-1 M/N shadow lattice (`mAm -> ekam` & `tam -> ekam`), `1.4.38`/`1.4.43`/`1.4.46–48`/`1.4.52–53` Upasarga valency, copula `ca` pronoun subject lock, `2.3.66` `krt_lyut` outer-argument + `8.1.22` enclitic `te`/`me`, `2.3.36` *nimitta* / `2.3.41` *nirdharana_saptami*, and contrastive `na + V1` `virtual: anushanga` verb ellipsis -> **`16/16` (`ISSUE-0001..0006`) + Valmiki Ramayana 1.1.3 (`vidyut_exact=True`)**, **`14/14` `test_vakyagraph_dsl.py`**, **`403/403` Ontology Purity**, **`52/52` Unseen**, **`42/42` Blind OOV (`0/300` cycles)**.
3. **Concise JS Mirror Checklist for `/vakya/` Web Team (`SamskritLearning`):** See [`issues/ISSUE-0006` Section 6.3](./issues/ISSUE-0006_exhaustive_paninian_sutra_coverage_and_training_generalization.md#63-concise-js-mirror-checklist-for-vakya-web-team-samskritlearning) — pin `v7.6` (`paninigraph_v7_yogyata_web_int8.onnx` `44.97 MB` + new `v7_kosha_fixed_linga.json` `76,507` stems) and mirror the 6 compact L1/L2 structural rules (zero ONNX I/O changes).

---

## Previous `v7.5.1` Release (Immutable Archive Tag `v7.5.1`)

> **[2026-12-31 `v7.5.1` ARCHIVE — RAW-ACCURACY RECOVERY]**  
> **`PaniniGraph v7.5.1`** is preserved immutably on GitHub (`v7.5.1`), HF Model (`v7.5.1`), and HF Dataset (`v7.5.1`).
> See [`reports/v7.5.1/PANINIGRAPH_V7_5_1_TECHNICAL_REPORT.md`](./reports/v7.5.1/PANINIGRAPH_V7_5_1_TECHNICAL_REPORT.md) | [`reports/v7.5.1/release_report.json`](./reports/v7.5.1/release_report.json).

---

## Previous `v7.5` Release (Immutable Archive Tag `v7.5`)

> **[2026-12-31 `v7.5` ARCHIVE — `ISSUE-0005` AI-SIDE RESOLVED]**  
> **`PaniniGraph v7.5`** is preserved immutably on GitHub (`v7.5`), HF Model (`v7.5`), and HF Dataset (`v7.5`).

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report, Release JSON & Audits:** [`reports/v7.5/PANINIGRAPH_V7_5_TECHNICAL_REPORT.md`](./reports/v7.5/PANINIGRAPH_V7_5_TECHNICAL_REPORT.md) | [`reports/v7.5/release_report.json`](./reports/v7.5/release_report.json) | [`issues/ISSUE-0005`](./issues/ISSUE-0005_v75_standalone_contract_samasa_oov_homographs_and_valency.md)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner
from tools.vakya_ai_bridge import VakyaAIBridge

# Server/CPU compact INT8 (34.92 MB @ 0.711 ms 1K / 1.638 ms 3K, <=0.248% 35/35 7-split drift, 0 DequantizeLinear, exact 37 ops):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.5")
# Browser WASM / WebGPU-Safe (42.21 MB @ 0.701 ms 1K / 1.630 ms 3K, <=0.207% 35/35 7-split drift, exact 37 ops, 0 DequantizeLinear):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.5")

bridge = VakyaAIBridge.from_pretrained(v7_revision="v7.5", backend="onnx_int8")
# Single-Vakya Mahavakya (Valmiki Ramayana 1.1.3 -> 1 vakya, 20 nodes, 20 edges, 4 ext:samuccaya, vidyut_exact=True):
res = bridge.parse_text(
    "cAritreRa ca ko yuktaH sarvaBUtezu ko hitaH | vidvAn kaH kaH samarTaSca kaScEkapriyadarSanaH ||",
    mode="dag", script="slp1", recompile_check=True,
)
# CLI: python3 tools/vakya_ai_bridge.py parse --revision v7.5 "<sanskrit>"
```

### What `v7.5` Upgraded Over `v7.4` (`ISSUE-0005` — Identical Across `onnx_int8` & `onnx_web_int8`)
1. **Higher Val Composite (`80.610`, `+0.804`) + `Gate V7.5-OOV` PASS (`1.159% < 1.50%`):** 50/50 two-seed soup (`v75_s1_s2_best_50_50`) trained with stochastic `<UNK>` stem word-dropout (`0.22 / 0.35 / 0.10`) degrades at most `1.159%` under `30%` `<UNK>` masking (`H1:-0.482%, H1_role:+0.177%, H2_att:+0.506%, H2_rel:+0.522%, H3:+1.159%`).
2. **All `ISSUE-0001..0004` (`4/4 Exact Match PASS`) + `ISSUE-0005` (`6/6 Paninian-Corrected Gold Exact Match PASS`) + Ramayana 1.1.3 Single-Vakya Mahavakya:**
   - Refused to overfit 4 documented Ashtadhyayi defects/ambiguities in raw `ISSUE-0005_gold.ssl` (left unmodified): `yogakzema: n` (`Panini 2.4.17`), `uttizWanti: prefix=ud` (`Panini 1.4.59`), `sati_shatr @abhihita` (`Panini 3.4.67`), and `vraj` Sakarmaka `1.4.49` + `ekam` `4.1.2` without hacks; both raw and Paninian-corrected verbatim `ssl_diff.py` tables are logged in `ISSUE-0005` Section 7.
   - Fixed `tools/vakyagraph_dsl.py` `tin_karmani` `@abhihita` guard so only `V1` Karma receives `@abhihita` (never `V2` Anukta Karma or `VIDHEYA_KARMA`).
   - Audited ontology **`403/403 (100.0% PASS)`** across `28,305` stems (`avg_tags=1.19`, `max_tags=2`).
3. **Zero Regression Across Every Gate:** `130/130` 13-Family (`PermViol=0`), `204/204` Live Perm, `52/52` Unseen, `42/42` Blind OOV (`0/300` DAG cycles), `disjoint_vocab_eval = 90.21%` vs `90.21%` (`0.0000%` drop), `0.00e+00` bitwise ONNX perm diff, `12/12` `test_vakyagraph_dsl.py`, `34.92 MB` INT8 (`<= 0.248%` 35/35 7-split) & `42.21 MB` Web-INT8 (`<= 0.207%` 35/35 7-split, `37` ops, `0 DequantizeLinear`).

---

## Previous `v7.4` Release (Immutable Archive Tag `v7.4`)

> **[2026-12-30 `v7.4` ARCHIVE — `ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` RESOLVED]**  
> **`PaniniGraph v7.4`** is preserved immutably on GitHub (`v7.4`), HF Model (`v7.4`), and HF Dataset (`v7.4`).

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report, Release JSON & Audits:** [`reports/v7.4/PANINIGRAPH_V7_4_TECHNICAL_REPORT.md`](./reports/v7.4/PANINIGRAPH_V7_4_TECHNICAL_REPORT.md) | [`reports/v7.4/release_report.json`](./reports/v7.4/release_report.json) | [`issues/ISSUE-0002`](./issues/ISSUE-0002_shashthi_v6_visheshana_v5v6_syncretism_and_antonymy.md) | [`issues/ISSUE-0003`](./issues/ISSUE-0003_unpunctuated_multiclause_crosswiring_and_blind_100_baseline.md) | [`issues/ISSUE-0004`](./issues/ISSUE-0004_nirdharana_uniqueness_v6_kvip_and_arthapatti_bridge.md)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner
from tools.vakya_ai_bridge import VakyaAIBridge

# Server/CPU compact INT8 (34.88 MB @ 0.637 ms 1-Kriya / 1.533 ms 3-Kriya, <=0.200% 35/35 7-split drift, 0 DequantizeLinear, exact 37 ops):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.4")
# Browser WASM / WebGPU-Safe (44.96 MB @ 0.635 ms 1-Kriya / 1.541 ms 3-Kriya, <=0.160% 35/35 7-split drift, exact 37 ops, 0 DequantizeLinear):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.4")

# Opt-in --emit-arthapatti (default False preserves 100% ISSUE-0001 7/7 surface parity):
bridge = VakyaAIBridge.from_pretrained(v7_revision="v7.4", backend="onnx_int8")
res = bridge.parse_text(
    "tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||",
    mode="dag", script="slp1", recompile_check=True, emit_arthapatti=True,
)
# CLI: python3 tools/vakya_ai_bridge.py parse --revision v7.4 --emit-arthapatti "<sanskrit>"
```

### What `v7.4` Fixed Over `v7.3` (`ISSUE-0002`, `ISSUE-0003` & `ISSUE-0004` — Identical Across FP32, INT8 & Web-INT8 ONNX)
1. **ALL 4 Gold `.ssl` Fixtures (`tools/ssl_diff.py`) — 100.00% Exact Match PASS (`vidyut_exact: true`, exit `0`) on BOTH `onnx_int8` & `onnx_web_int8`:**
   - **`ISSUE-0001` (Valmiki 1.1.1):** **`8/8` nodes, `7/7` LAS F1 = `1.0000`** (`20/20` perms identical, zero regression).
   - **`ISSUE-0002` (`na hi suptasya siMhasya praviSanti muKe mfgAH`):** **`7/7` nodes, `6/6` LAS F1 = `1.0000`** (`siMhasya->suptasya +7.3355 / 0.9909`; plus Gita 4.8 & non-Gita antonymous Shashthi canon+scrambled, live `kaveH maDuraM kAvyaM rAjA saBAyAM SfRoti` `kAvyam->kaveH +2.7509/+2.8165`, & `guroH`/`pituH`/`mAtuH` `V5/V6` syncretism PASS).
   - **`ISSUE-0003` (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`):** **`6/6` nodes, `4/4` LAS F1 = `1.0000`** (plus `alasasya kutaH vidyA avidyasya kutaH Danam`, `yadi meGaH varzati tarhi sasyaM varDate` canon+scrambled, `rAmaH paWati sItA liKati`, Bhave `SiSunA suKaM supyate`, copula `devadattaH akzRA kARaH asti` / `BikzukaH pAdena KaYjaH asti` / `kavizu kAlidAsaH SrezWaH asti`, `rAmaH vA kfzRaH vA gacCati`, and hard duplicate-slot guard PASS).
   - **`ISSUE-0004` (`... vAgvidAM janAnAM varam ...`):** **`9/9` nodes, `8/8` LAS F1 = `1.0000`** (`varam->janAnAm +6.4162 / 0.9801`, `janAnAm->vAgvidAm +5.6917 / 0.9712`, `20/20` perms identical, plus opt-in `--emit-arthapatti` `virtual: arthapatti` with `vidyut_exact: true`).
2. **Audited Ontology & Dhatu Meta (`362 / 362 = 100.0% PASS`, `28,282` stems):** Tagged Upapada-Kvip `-vid/-jYa/-kft` & `vidvas` with `[O1_HUMAN_DEVA, O10_QUALITY_GUNA]`, `is_kridanta=True`, `is_samasta_pada=True`; patched `DHATU:01.0803` (`vfz`) to `AKARMAKA`.
3. **Zero Regression + `+2.68%` `disjoint_vocab_eval` `PipeLAS` Lift (`87.58% -> 90.26%`):**
   - **13-Family Unmasked Audit (Fixed Ont, 130 tests):** **`97.7% RAW` / `100.0% FULL` (130/130)** (`PermViol = 0`).
   - **204-Perm Live Regression:** **`204 / 204 (100.0%) FULL`** (`94.1%` RAW, `0` AI-Degraded).
   - **Unseen Ashtadhyayi + 5-Kriya Scaling:** **`52 / 52 (100.0%) FULL`** (`94.2%` RAW).
   - **Blind OOV + `v7.2`/`v7.3`/`v7.4` Adversarial Suite:** **`42 / 42 (100.0%)`** on both INT8 & Web-INT8 (`0/300` OOD DAG cycles, `P(krItvA, pustakaM, KARMA) = 0.9735`).
   - **Sizes, Latency & Full 35/35 Quantization Parity (`<= 0.30%` EVERYWHERE):** INT8 **`34.88 MB`** @ **`0.637 / 1.533 ms`** (`0.145%` Val / **`<= 0.200%` 35/35 7-split**, `7/7` H3 `0.0%`, exact 37 ops, 0 `DequantizeLinear`); Web-INT8 **`44.96 MB`** @ **`0.635 / 1.541 ms`** (`0.040%` Val / **`<= 0.160%` 35/35 7-split**, `7/7` H3 `0.0%`, exact 37 ops, 0 `DequantizeLinear`); **`0.00e+00`** bitwise perm diff; **`0.0000%`** `disjoint_vocab_eval` Canon vs Scram drop.
4. **Concise JS Mirror Checklist for `/vakya/` Web Team (`SamskritLearning`):**
   - Pin `vakya/paninigraph_v7_client.js` to tag **`v7.4`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.96 MB` + `amarakosha_ontology.json` `28,282` stems + `v7_dhatu_meta.json`; zero ONNX I/O changes!).
   - Mirror L1 Upapada-Kvip grounding & `vfz -> AKARMAKA`, plus L2 shadow `V5/V6` joint scoring, agreeing `V6+V6` Visheshana, unique `2.3.41` Nirdharana + animate-category consistency, principled multi-clause scoping (`_try_multiclause_scoped_parse`), Bhave zero-`KARMA`, copula `VIDHEYA_VISHESHANA` `+6.5`, symmetric `ca`/`vA` parallel Karaka, and fallback duplicate-slot guard.

---

## Previous `v7.3` Release (Immutable Archive Tag `v7.3`)

> **[2026-12-30 `v7.3` ARCHIVE — `ISSUE-0001` RESOLVED & CLOSED]**  
> **`PaniniGraph v7.3`** is preserved immutably on GitHub (`v7.3`), HF Model (`v7.3`), and HF Dataset (`v7.3`).

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report, Release JSON & Audits:** [`reports/v7.3/PANINIGRAPH_V7_3_TECHNICAL_REPORT.md`](./reports/v7.3/PANINIGRAPH_V7_3_TECHNICAL_REPORT.md) | [`reports/v7.3/release_report.json`](./reports/v7.3/release_report.json) | [`issues/ISSUE-0001`](./issues/ISSUE-0001_valmiki_1_1_samasa_collapse_and_visheshana_chaining.md)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (32.59 MB @ 0.654 ms 1-Kriya / 1.555 ms 3-Kriya, <=0.294% 35/35 7-split drift, 0 DequantizeLinear, exact 37 ops):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.3")
# Browser WASM / WebGPU-Safe (44.86 MB @ 0.552 ms 1-Kriya / 1.329 ms 3-Kriya, <=0.285% 35/35 7-split drift, exact 37 ops, 0 DequantizeLinear):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.3")
```

### What `v7.3` Fixed Over `v7.2` (`ISSUE-0001` — Identical Across FP32, INT8, and Web-INT8 ONNX)
1. **`ISSUE-0001` Valmiki 1.1.1 (`tools/ssl_diff.py`):** **`Exact Match: PASS` (`8/8` nodes, `7/7` LAS F1 = `1.0000`, `0` `ADJ_ON_ADJ_VISHESHANA_CHAINING`)** on BOTH `onnx_int8` and `onnx_web_int8`, with **`20/20` random word-order permutations 100% identical**!
   - `varam -[sambandha]-> vAgvidAm` now predicts **`NIRDHARANA_SHASHTHI`** (`sub: nirdharana`, `sutra: "2.3.41"`, `p=0.8669 / +3.0461` INT8, `p=0.8653 / +3.0216` Web-INT8).
   - **RAW H1 `KARMA`:** `nAradam` (`p=0.7679, s=+1.1963`) cleanly outranks `tapaHsvADyAyaniratam` (`0.6304 / +0.5340`), `munipuNgavam` (`0.6038 / +0.4214`), and `varam` (`0.2189 / -1.2723`).
   - **H2 Attributive Logits:** `vAlmIkiH -> tapasvI` jumped from `-2.978 (0.144)` -> **`+8.2662 (0.9961)`**; `nAradam -> tapaHsvADyAyaniratam` jumped from `-0.796 (0.382)` -> **`+3.7866 (0.9128)`**; `nAradam -> varam` flat star **`+3.5628 (0.8989)`**; `nAradam -> munipuNgavam` **`+2.1914 (0.7894)`**.
2. **Audited Ontology (`332 / 332 = 100.0% PASS`, `28,259` stems):** Added `vara/pravara/sattama/agrya/muKya/jyezWa/kanizWa`, compound-tail `nirata/rata/yukta/yuta/sTa/parAyaRa/tatpara/Asakta/anvita/upeta/sampanna -> [9]`, `tapasvin/munipuNgava -> [0, 9]`, `nArada/vAgvid/vasizWa/dvija -> [0]`, and general `-vin`/`-min`/`-mat`/`-vat`/`-in` possessive Taddhita detection in `h2_compat_flags[3]`.
3. **Zero Regression Across ALL `v7.2` Gates + Smaller INT8 (`32.59 MB`, `-2.09 MB`!):**
   - **13-Family Unmasked Audit (Fixed Ont, 130 tests):** **`97.7% RAW` / `100.0% FULL` (130/130)** (`PermViol = 0`).
   - **204-Perm Live Regression:** **`204 / 204 (100.0%) FULL`** (`94.1%` RAW, `0` AI-Degraded).
   - **Unseen Ashtadhyayi + 5-Kriya Scaling:** **`52 / 52 (100.0%) FULL`** (`94.2%` RAW).
   - **Blind OOV + Gap A/B/C + `ISSUE-0001` & Adversarial Suite:** **`25 / 25 (100.0%)`** on both INT8 & Web-INT8 (`0/300` OOD DAG cycles, `P(krItvA, pustakaM, KARMA) = 0.8997 / 0.8978`).
   - **Sizes, Latency & Full 35/35 Quantization Parity (`<= 0.30%` EVERYWHERE):** INT8 **`32.59 MB`** @ **`0.654 / 1.555 ms`** (`0.040%` Val / **`<= 0.294%` 35/35 7-split**, exact 37 ops, 0 `DequantizeLinear`); Web-INT8 **`44.86 MB`** @ **`0.552 / 1.329 ms`** (`0.145%` Val / **`<= 0.285%` 35/35 7-split**, exact 37 ops, 0 `DequantizeLinear`); **`0.00e+00`** bitwise perm diff; **`0.0000%`** `disjoint_vocab_eval` Canon vs Scram drop.
4. **Tiny JS Mirror Checklist for `/vakya/` Web Team (to close `ISSUE-0001` in `SamskritLearning`):**
   - Point `vakya/paninigraph_v7_client.js` to tag **`v7.3`** (`paninigraph_v7_yogyata_web_int8.onnx` `44.86 MB` + `amarakosha_ontology.json` `28,259` stems — zero ONNX I/O changes!).
   - Mirror `v7_node_featurizer.py` L1 additions (`vara/pravara/sattama/agrya/muKya/jyezWa/kanizWa` in `SUPERLATIVE_ADJ_STEMS` + `-vin`/`-min`/`-mat`/`-vat`/`-in` possessive Taddhita flag in `h2_compat_flags[3]`).
   - Mirror `v7_factorizer_solver.py` Stage 4 **Star-on-Visheshya** flattening (no same-vibhakti `VISHESHANA_ATTRIBUTIVE` chaining onto another same-vibhakti `VISHESHANA_ATTRIBUTIVE`).

---

## Previous `v7.2` Release (Immutable Archive Tag `v7.2`)

> **[2026-12-30 `v7.2` LIVE RELEASE — DROP-IN UPGRADE OVER `v7.1`]**  
> **`PaniniGraph v7.2`** (V7-KTA Attributive Visheshana, Stage 5 Shared-Akanksha DAG & `N02`/Copula Parity, `27,150,755` params, **exact 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0`/`v7.1`**) is archived at GitHub tag `v7.2`, HF Model tag `v7.2`, and HF Dataset tag `v7.2`.

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report & JSON Audits:** [`reports/v7.2/PANINIGRAPH_V7_2_TECHNICAL_REPORT.md`](./reports/v7.2/PANINIGRAPH_V7_2_TECHNICAL_REPORT.md) | [`reports/v7.2/`](./reports/v7.2/)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (34.68 MB @ 0.543 ms 1-Kriya / 1.073 ms 3-Kriya, <=0.300% 7-split drift, 0 DequantizeLinear):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.2")
# Browser WASM / WebGPU-Safe (44.90 MB @ 0.579 ms 1-Kriya / 1.367 ms 3-Kriya, <=0.168% 7-split drift, exact 37 ops):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.2")

# Default primary dependency tree (100% backwards-compatible with v7.0/v7.1; also returns shared_edges & dag_edges):
parsed_tree = runner.parse_record(vakya_record, mode="full")
print(parsed_tree["edges"])          # primary tree edges (unchanged)
print(parsed_tree["shared_edges"])   # Stage 5 Paninian shared-Akanksha DAG edges

# Opt-in full Shared-Akanksha DAG (merges primary_edges + shared_edges into edges, Kahn-verified acyclic):
parsed_dag = runner.parse_record(vakya_record, mode="dag")  # or mode="full", shared_dag=True
print(parsed_dag["edges"], parsed_dag["v7_meta"]["dag_is_acyclic"])
```

### What `v7.2` Upgraded Over `v7.1` (Identical Across FP32, INT8, and Web-INT8 ONNX)
1. **Gap A — V7 Agreeing `KTA`/`SHATRI` Visheshana Inside Sati-Saptami (`Bhaja Govindam` Class):** Fixed `sannihita`/`saMnihita` (`O4_BODY_PART -> O10_QUALITY_GUNA`) plus `samprApta/Asanna/upasTita/atIta/vyatIta/astamita` (`28,248` stems, **`306/306 = 100.0%`** purity) and trained Bank 12 (`+14k` H2 V7 agreeing `KTA`/`SHATRI` Visheshana pairs + `+2.5k` Multi-Sati-Saptami H1/H3 frames). `samprApte sannihite kAle na hi na hi rakzati` now emits exact `kAle -> sannihite (VISHESHANA_ATTRIBUTIVE)` AND supports multi-Sati-Saptami shared subject (`2.3.37_SHARED_SATI_SAPTAMI`).
2. **Gap B — Optional Stage 5 Shared-Akanksha DAG Layer (`mode="dag"` / `shared_dag=True`):** Keeps default `mode="full"` primary tree `edges` 100% intact while emitting position-free, Kahn-verified simple acyclic shared edges (`"is_shared": True`, `"panini_rule"`) for (i) `3.4.21` / `3.3.158` / `ca`-coord `samAnakartfka` shared `KARTA` (with strict Panini `1.4.105–108` purusha, vacana & V1 voice guards), (ii) `2.3.37` shared Sati-Saptami subject, and (iii) Yogyata-gated (`P >= 0.70`) shared `KARMA` (`saH pustakaM krItvA paWati` & `CAtraH paWati liKati ca pustakaM` PASS; negative `BojanaM kftvA bAlakaH gacCati` cleanly rejects false `gacCati -> BojanaM`!). Verified **`0 / 300` cycles**, **`0` parallel edges**, and **`300 / 300 (100%)` surface-edge permutation invariance** on real OOD/stress splits (`60` sents, `94` shared edges).
3. **Gap C — `N02` 4-Kriya Chain (`C.1`) & Active `as`/`BU` Copula + `Angavikara` (`C.2`):** Fixed `prajA` (`O11_ACTION_BHAVA -> O1_HUMAN_DEVA`), added `ji/krI/pAl/trA/gup/viS/DA` + Bank 13 4-Kriya matrices (`nfpaH SatrUn jitvA rAjyam prApya prajAH pAlayitum nagaram praviSati` 4/4 Karmas + 3/3 shared Kartas PASS), and fixed the `v7.1` Bank 11 `Bikzuka` copula label defect + deterministic active `as`/`BU` copula invariant (`BikzukaH pAdena KaYjaH asti` passes in **both RAW and FULL**, and 1st/2nd-person `paRqitaH asmi` properly emits `VIDHEYA_VISHESHANA` + `DROPPED_KARTA`!).
4. **Zero Regression on ALL `v7.1` Gates + Higher Val Composite (`80.058`, `+0.562`):**
   - **13-Family Unmasked Audit (Fixed Ont, 130 tests):** **`97.7% RAW` (127/130) / `100.0% FULL` (130/130)** (`12/13` families 100% RAW, `PermViol = 0`).
   - **204-Perm Live Regression:** **`204 / 204 (100.0%) FULL`** (`94.1%` RAW, `0` AI-Degraded).
   - **Unseen Ashtadhyayi + 5-Kriya Scaling:** **`52 / 52 (100.0%) FULL`** (`94.2%` RAW).
   - **Blind OOV + v7.2 Gap A/B/C & Adversarial Suite:** **`21 / 21 (100.0%)`** on both INT8 & Web-INT8 (`perm_eq = True`, `acyclic = True`, `0.00e+00` bitwise ONNX diff, `0.0000%` `disjoint_vocab_eval` Canon vs Scram drop).
   - **Sizes, Latency & Full 35/35 Quantization Parity (`<= 0.30%` EVERYWHERE):** INT8 **`34.68 MB`** @ **`0.543 / 1.073 ms`** (FP16 embeddings, **zero `DequantizeLinear`**, exact 37 ops!); Web-INT8 **`44.90 MB`** @ **`0.579 / 1.367 ms`** (exact 37 ops); Val parity **`0.289%` INT8 / `0.120%` Web-INT8**; Locked 7-split parity across ALL `35/35` metrics **`<= 0.300%` INT8** / **`<= 0.168%` Web-INT8**!

---

## Previous `v7.1` Release (Immutable Archive Tag `v7.1`)

> **[2026-12-29 `v7.1` LIVE RELEASE — DROP-IN UPGRADE OVER `v7.0`]**  
> **`PaniniGraph v7.1`** (Audited Ontology, Zero-Oracle-Leakage & Full Ashtadhyayi Coverage, `27,150,755` params, **exact 28-in / 6-out ONNX contract & 12-class `MOD_REL_LABELS` unchanged from `v7.0`**) is **LIVE** on GitHub (`samarthpusalkar/samskrit-datagen-meta`, tag `v7.1`), HF Model (`CodeIsAbstract/PaniniGraph-70M`, tag `v7.1`), and HF Dataset (`CodeIsAbstract/PaniniGraph-Vakya`, tag `v7.1`).  
> **`v6.0` (`paninigraph_70m_*`) and ALL immutable earlier tags (`v3.0..v7.0`) remain 100% live and untouched.**

### `v7.1` Release — Quick Pull & Verified Ship Gates

- **Locked ONNX Contract (28-in / 6-out, unchanged):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report & JSON Audits:** [`reports/v7.1/PANINIGRAPH_V7_1_TECHNICAL_REPORT.md`](./reports/v7.1/PANINIGRAPH_V7_1_TECHNICAL_REPORT.md) | [`reports/v7.1/`](./reports/v7.1/)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (34.98 MB @ 0.568 ms 1-Kriya / 1.179 ms 3-Kriya, <=0.238% 7-split drift):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.1")
# Browser WASM / WebGPU-Safe (44.90 MB @ 0.575 ms 1-Kriya / 1.375 ms 3-Kriya, <=0.293% 7-split drift):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.1")

parsed = runner.parse_record(vakya_record, mode="full")  # mode="raw" for pure Head 1/2 diagnostics
print(parsed["edges"])
```

### What `v7.1` Upgraded Over `v7.0` (Identical Across FP32, INT8, and Web-INT8 ONNX)
1. **Ontology & Dhatu Meta Purity (`tools/audit_ontology_purity.py`):** **`306 / 306 (100.0% PASS)`** across `28,243` stems (`avg_tags = 1.189`, `max_tags = 2`). Fixed all 10 wrong tags (`vidyAlaya`, `mAMsa`, `kASi/kASI`, `vEkuRWa`, `kARa`, `KaYja`, `vahni`, `samudra`, `satya`, `kamala`), added 32+ everyday & superlative stems, audited all place compounds (`Alaya/SAlA/pura/purI/nagara/nagarI/tIrTa/kzetra/vana`), and fixed `kas/sru/Sram/Bram` + `vi+kas` in `v7_dhatu_meta.json`.
2. **Zero Oracle Ontology Leakage:** Eliminated all per-sentence oracle `"ont"` overrides in both training (`stage5_build_v7_tuples.py`) and evaluation (`verify_v7_13family.py` now defaults to `use_fixed_amarakosha=True`).
3. **13-Family Unmasked Audit (Strictly Real Fixed Ontology — 130 tests):** **`97.7% RAW` (127/130) / `100.0% FULL` (130/130)** — 12/13 families hit **`100.0%` EVEN IN RAW** (`PermViol = 0`)!
4. **204-Permutation Live Regression Suite:** **`204 / 204 (100.0%) FULL`**, `192 / 204 (94.1%) RAW`, **0 AI-Degraded**.
5. **Unseen Ashtadhyayi + 5-Kriya Scaling Suite (`52` canonical+scrambled tests):** **`52 / 52 (100.0%) FULL` (`94.2%` RAW)** — `A02, B02, J03 (2.3.71 Kritya V6), J04 & L04 (2.3.41 Superlative Nirdharana), M01 (2.3.65 Rama-Raksha), 4-Kriya vyADaH + A+gam, ADV2_5KRIYA_SCALING, I02 (yatra DUmaH tatra vahniH), 2.3.20 Angavikara, 2.3.21 Itthambhuta Lakshana, SHATRI sub-clause, ca coordination, kamalaM vikasati` ALL PASS!
6. **Blind 4-Kriya OOV & Upgrade-4 Reference Solver Unit Tests:** **`9 / 9 (100.0%)`** on both INT8 & Web-INT8 (`perm_eq = True`, `0.00e+00` bitwise ONNX perm diff, `0.0000%` Canon-vs-Scram drop on `disjoint_vocab_eval`, including `-AM` anusvara morph disambiguation & unique `KRITYA` `KARTA` enforcement).
7. **Sizes, Latency & Full 35/35 Quantization Parity (`<= 0.30%` EVERYWHERE):** INT8 **`34.98 MB`** (`<= 35 MB`) @ **`1.179 ms`** 3-Kriya (`< 2.5 ms`); Web-INT8 **`44.90 MB`** (`<= 45 MB`) @ **`1.375 ms`** 3-Kriya (exact same 37 ONNX ops as `v7.0`); Val parity **`0.289%` INT8 / `0.101%` Web-INT8**; Locked 7-split parity across **ALL 7 splits × ALL 5 metrics (`35/35`, including `ood_shastra` `H3` `N=85`!)** is **`<= 0.238%` INT8** and **`<= 0.293%` Web-INT8** (`0.000%` `H3` drift on `6/7` splits for both!).

---

## Previous `v7.0` Release (Immutable Archive Tag `v7.0`)

> **[2026-12-29 `v7.0` LIVE RELEASE — ALL GATES V7-1..V7-6 PASSED]**  
> **`PaniniGraph v7.0`** (Pure Order-Invariant Paninian Yogyata & Sub-Clause Coherence Scorer, `27,150,755` params) is **LIVE** on GitHub (`samarthpusalkar/samskrit-datagen-meta`, tags `v7.0`, `v7.0-rc1`), HF Model (`CodeIsAbstract/PaniniGraph-70M`, tags `v7.0`, `v7.0-rc1`), and HF Dataset (`CodeIsAbstract/PaniniGraph-Vakya`, tags `v7.0`, `v7.0-rc1`).  
> **`v6.0` remains 100% live and untouched** on HF `main` (`paninigraph_70m_*`) and immutable tag `v6.0`; all `v7.0` weights ship under parallel `paninigraph_v7_*` filenames.

### `v7.0` Release — Quick Pull & Verified Ship Gates

- **Locked ONNX Contract (28-in / 6-out):** [`V7_DESIGN_CONFIRMATION.md`](./V7_DESIGN_CONFIRMATION.md)
- **Full Technical Report & JSON Audits:** [`reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md`](./reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md) | [`reports/v7.0/`](./reports/v7.0/)

```python
from pipeline.v7_factorizer_solver import PaniniGraphV7Runner

# Server/CPU compact INT8 (31.27 MB @ 0.530 ms 1-Kriya / 1.062 ms 3-Kriya):
runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_int8", revision="v7.0")
# Browser WASM / WebGPU-Safe (44.52 MB @ 0.534 ms 1-Kriya / 1.065 ms 3-Kriya):
# runner = PaniniGraphV7Runner.from_pretrained("CodeIsAbstract/PaniniGraph-70M", backend="onnx_web_int8", revision="v7.0")

parsed = runner.parse_record(vakya_record, mode="full")  # mode="raw" for pure Head 1/2 diagnostics
print(parsed["edges"])
```

### `v7.0` Ship Gate Summary (Identical Across FP32, INT8, and Web-INT8 ONNX)
1. **GATE V7-1 (Mathematical Permutation Invariance):** **`0.00e+00`** bitwise ONNX permutation diff on FP32, INT8, and Web-INT8; **`0.0000%`** Canon-vs-Scram drop on `disjoint_vocab_eval` (`88.96%` vs `88.96%` PipeLAS, `0.0000%` on H1, H2, and H3); **`PermViol = 0`** across all 130 13-Family tests & 204 live permutations.
2. **GATE V7-2 .. V7-5 (13-Family Unmasked Stress Suite — 130 tests):** **`93.1% RAW` (121/130) / `100.0% FULL` (130/130)** — 11/13 families hit **`100.0%` EVEN IN RAW** (`A, B, C, E, F, G, H, I, J, L, M = 100.0% RAW`; `D = 66.7% RAW / 100.0% FULL`; `K = 33.3% RAW / 100.0% FULL`).
3. **GATE V7-6 (204-Perm Live Regression, Blind OOV, Acyclicity, Size, Latency & Parity):**
   - **204-Permutation Live Regression Suite:** **`204 / 204 (100.0%) FULL`**, `180 / 204 (88.2%) RAW`, **0 AI-Degraded**.
   - **Blind 4-Kriya OOV & Edge-Case Suite:** **`5 / 5 (100%)`** (`perm_eq=True` on all 5) on both INT8 & Web-INT8; **`0 / 800`** DAG cycles across real OOD/stress/disjoint splits.
   - **Sizes & Latency:** INT8 **`31.27 MB`** (`<= 35 MB`) @ **`1.062 ms`** 3-Kriya (`< 3 ms`); Web-INT8 **`44.52 MB`** (`<= 45 MB`) @ **`1.065 ms`** 3-Kriya.
   - **Quantization Parity:** Val `H1..H3` max abs drift **`0.145%` INT8 / `0.160%` Web-INT8** (`<= 0.30%`); Locked 7-split INT8 `H1` max drift **`<= 0.223%`** & `H2_rel` max drift **`<= 0.160%`** (with honest disclosure of `H1_role` / small-N `H3` sub-metric drift in `reports/v7.0/PANINIGRAPH_V7_TECHNICAL_REPORT.md`).
   - **Honest Scope Disclosure:** Standalone neural heads score `73.2–90.0%` (`H1`), `75.9–95.5%` (`H2`), and `43.1–99.2%` (`H3`) across all 7 locked splits; the bundled Python `v7_factorizer_solver.py` is a minimal reference solver (getting **`88.96%`** `PipeLAS` on `disjoint_vocab_eval` and `21.4–28.1%` on raw STBC/DCS OOD treebanks with copula-less nominal clauses & coordination — `/vakya/`'s deterministic engine owns Stage 1/2/4 in production, while `v6.0` remains untouched for legacy monolithic parsing).

---

## Live `v6.0` Final Release (5:00 PM IST Drop — Untouched Production Baseline)

**Timestamp:** 2026-12-29 ~16:58 IST  
**Release Tag:** **`v6.0`** (live on GitHub `samarthpusalkar/samskrit-datagen-meta`, HF Model `CodeIsAbstract/PaniniGraph-70M`, and HF Dataset `CodeIsAbstract/PaniniGraph-Vakya`)  
**Rollback Guarantee:** All earlier immutable tags (`v3.0`, `v4.0`, `v4`, `v5.0-rc1`, `v5.0`, `v5`, `v5.1`, `v6.0-rc1`, `v6.0-rc2`, `v6.0`) are **100% untouched**.

---

## 1. How to Pull `v6.0` Right Now

Zero code/API changes required — **Dual ONNX signatures are 100% unchanged from `v4`/`v5`/`v6.0-rc1`** (`Main`: 20 inputs / 6 outputs, `MAX_TOKS=64`, `max_rel_pos=32`; `Samasa`: 9 inputs / 3 outputs; `87,666,248` trainable params).

```python
from pipeline.inference import PaniniGraphPipeline

# Server / CPU Dual INT8 ONNX (91.71 MB Main @ 5.96 ms/sent + 22.81 MB Samasa @ 0.85 ms/sent):
pipe = PaniniGraphPipeline.from_pretrained(
    "CodeIsAbstract/PaniniGraph-70M",
    backend="onnx_int8",
    revision="v6.0",  # or "main"
)

# Browser WASM / WebGPU-Safe Dual Web-INT8 ONNX (114.10 MB Main @ 5.76 ms/sent + 41.31 MB Samasa @ 0.83 ms/sent):
pipe_web = PaniniGraphPipeline.from_pretrained(
    "CodeIsAbstract/PaniniGraph-70M",
    backend="onnx_web_int8",
    revision="v6.0",
)
```

Dataset (`PaniniGraph-Vakya` at `v6.0`, commit `671a6a46bab4f1715ff2dd84e10fb0b9f30b8ee4`, 8 splits, `0/27` OOD, `0` exact & `M↔m` leakage):
```python
from datasets import load_dataset
ds = load_dataset("CodeIsAbstract/PaniniGraph-Vakya", revision="v6.0", split="disjoint_vocab_eval_scrambled")
```

---

## 2. Headline Improvements in `v6.0` (5:00 PM Final vs `v6.0-rc2` & `v5.1 / v6.0-rc1`)

1. **68 / 68 (100.0%) Live Verification Suite PASS** on BOTH `onnx_int8` AND `onnx_web_int8` (up from `63/68` in `v6.0-rc2`!):
   - Fixed inflected surface stem fallback in `pipeline/inference.py` (`rAmaH -> rAma`, `mAsam -> mAsa`, `vIraH -> vIra`, `kroSam -> kroSa`, etc.) so Vidyut/caller inflected tokens ground cleanly in Primary-Sense `amarakosha_ontology.json`.
   - Added symmetric Paninian `SUTRA:2.3.46` / `3.4.69` / `INV-02` passive `KARMA`-abhihita `V1` guard (`V1` cannot be `KARTA` on passive verbs -> `LIVE-2_KTVA_PASSIVE` PASS) and general `SUTRA:2.3.23` abstract-cause `V3` `HETU` tie-breaker (`V6_DELTA2_SATI_HETU_SCRAMBLED` PASS).
   - `V6_DELTA2_PASSIVE_V3_SCRAMBLED`, `V6_DELTA2_SATI_HETU_SCRAMBLED`, `REQ2A_AMB14`, `REQ2C_AMB35`, `V51_ISSUE1/2A/2B/2C`, `LIVE-1/2/3/5/6` ALL **100% PASS**!
2. **Gate G10 (`<= 0.50%` INT8 & Web-INT8 Parity on ALL 7 Splits): 100.0% PASS!**
   - Per-channel INT8 quantization + FP32 exclusion of tiny precision-critical `order_gate`/MFVI/scoring ops eliminated the `-0.74%` `ood_shloka` quantization drift from `v6.0-rc1`: max INT8 drift across all 7 splits is now **`-0.13%` / `+0.39%`**, and max Web-INT8 drift is **`-0.12%` / `+0.16%`** (`ood_shloka` Web-INT8 drift = **`-0.09%`**)!
3. **Gate G7 (`disjoint_vocab_eval` Canon & Scram `>= 97.5%`, drop `<= 1.0%`): 100.0% PASS!**
   - Dual INT8 ONNX: **`97.88%` Canonical / `97.52%` Scrambled** (drop **`0.36%`**; up `+1.14% / +1.33%` over `v5.1`!).
4. **All-Time Highs on `test`, `val`, `ood_shastra` (`> 60%`!), and `scrambled_multikriya_stress` (Dual INT8 ONNX)**:
   - **`ood_shastra` INT8 LAS**: `56.73%` (`v5.1`) -> `59.49%` (`rc2`) -> **`60.21%`** (**`+3.48%`**, Web-INT8 **`60.17%`**!)
   - **`scrambled_multikriya_stress` INT8 LAS**: `50.87%` (`v5.1`) -> `53.86%` (`rc2`) -> **`54.03%`** (**`+3.16%`**, Web-INT8 **`54.18%`**, Samasa **`95.92%`**!)
   - **`test` INT8 LAS**: `78.84%` (`v5.1`) -> `79.22%` (`rc2`) -> **`79.30%`** (**`+0.46%`**, Web-INT8 **`79.33%`**, `test ECE` slashed **3x** from `0.0201 -> 0.0068`!)
   - **`val` INT8 LAS**: `77.23%` (`v5.1`) -> `78.22%` (`rc2`) -> **`78.38%`** (**`+1.15%`**!)
   - **`ood_shloka` INT8 LAS**: recovered `+0.93%` from `rc2` (`52.37% -> 53.30%`, `dI8 = +0.39%`), still `-2.27%` below `v5.1` (`55.57%`) due to `P1-STBC` vs `+96k` DCS prose ratio (honestly disclosed below).
5. **Gate G2 (`amarakosha_ontology.json` Purity): 100.0% PASS (`262 / 262`)** — `28,053` primary-sense stems, `avg_tags=1.189`, `max_tags=2`, `tvarita` & ~65 manner adverbs fixed strictly to `[O10_QUALITY_GUNA]`.
6. **Gate G1 (`0.00%` Paninian Invariant Violations)** & **Gate G12 (`0/27` OOD, `0` exact & `M↔m` leakage)**: **100.0% PASS**.

---

## 3. Locked 7-Split Scorecard (`v6.0` Final vs `v6.0-rc2` vs `v5.1`)

| Split | N | `v5.1` INT8 | `rc2` INT8 | **`v6.0` FP32** | **`v6.0` INT8** | **`v6.0` Web-INT8** | ΔINT8 / ΔWeb | `v6.0` INT8 Samasa (Mac) | INT8 Worst C2 | INT8 ECE | INV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val`** | 9,326 | 77.23% | 78.22% | **78.48%** | **78.38%** (+1.15%) | **78.37%** | -0.10% / -0.11% | 77.78% (83.39%) | 63.13% | 0.0130 | **0.00%** |
| **`test` (LOCKED)** | 10,155 | 78.84% | 79.22% | **79.40%** | **79.30%** (+0.46%) | **79.33%** | -0.10% / -0.07% | 77.92% (83.06%) | 68.04% | **0.0068** | **0.00%** |
| **`ood_shloka` (LOCKED)** | 893 | 55.57% | 52.37% | 52.91% | 53.30% | 52.82% | **+0.39% / -0.09%** | 63.15% (70.86%) | 47.92% | 0.0137 | **0.00%** |
| **`ood_shastra` (LOCKED)** | 894 | 56.73% | 59.49% | **60.01%** | **60.21%** (**+3.48%**) | **60.17%** | **+0.20% / +0.16%** | 68.25% (73.43%) | **53.07%** | 0.0223 | **0.00%** |
| **`scrambled_multikriya_stress`** | 600 | 50.87% | 53.86% | **54.16%** | **54.03%** (**+3.16%**) | **54.18%** | **-0.13% / +0.02%** | **95.92%** (95.92%) | **19.23%** | 0.0076 | **0.00%** |
| **`disjoint_vocab_eval` (Canon)** | 1,500 | 96.74% | 98.00% | **97.95%** | **97.88%** (**+1.14%**) | **97.83%** | **-0.07% / -0.12%** | — | **95.26%** | **0.0018** | **0.00%** |
| **`disjoint_vocab_eval_scrambled`** | 1,500 | 96.19% | 97.49% | **97.39%** | **97.52%** (**+1.33%**) | **97.37%** | **+0.13% / -0.02%** | — | **95.06%** | **0.0020** | **0.00%** |

---

## 4. Transparent Moonshot Gate Audit (`G1–G12`)

- **PASSING:** **G1** (`0.00%` INV viol), **G2** (`262/262 = 100.0%` ontology purity), **G7** (`97.88% / 97.52%`, `0.36%` drop), **G10** (`<= 0.39%` INT8 & `<= 0.16%` Web-INT8 parity across ALL 7 splits!), **G11 Latency/Signatures/Samasa Size** (`5.96 ms <= 8 ms`, Samasa `22.81 MB <= 25 MB`, 100% unchanged Dual ONNX signatures, `87.67M` params), **G12** (`0/27` OOD, `0` exact & `M↔m` leakage), and **Live Suite `68/68 (100%)`** on both INT8 & Web-INT8.
- **OPEN MOONSHOT STRETCH TARGETS (for future `v6.1+`):**
  - **G3–G6** (`test 79.30%` vs `83%`, `ood_shloka 53.30%` vs `74%`, `ood_shastra 60.21%` vs `72%`, `stress 54.03%` vs `72%`): Real-Sanskrit DCS Pillar-3 gave a large `+3.48%` leap on `ood_shastra` and `+3.16%` on `stress`, while `P1-STBC` (84.3% of `ood_shloka`, only `1,533` train sentences) remains data-limited against `100k+` DCS prose.
  - **G8** (Samasa `test 77.92%` vs `82%`, `OOD avg 65.70%` vs `74%`): Needs more real annotated compound training data beyond DepNeCTI (`10.7k`).
  - **G9** (`test ECE 0.0068` vs `<= 0.003` — improved 3x from `v5.1`'s `0.0201`; `test Top-2 = 99.35%`).
  - **G11 Main INT8 Size**: `91.71 MB` (`+1.71 MB` above `90 MB` soft cap due to keeping `order_gate`/MFVI/biaffine scoring heads in FP32 to guarantee Gate G10 `<= 0.39%` parity across all 7 splits).

---

**Full `v6.0` Artifacts:** [`reports/v6.0/`](./reports/v6.0/) | [`reports/HF_MODEL_CARD.md`](./reports/HF_MODEL_CARD.md) | [`reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md`](./reports/PANINIGRAPH_70M_TECHNICAL_REPORT.md)
