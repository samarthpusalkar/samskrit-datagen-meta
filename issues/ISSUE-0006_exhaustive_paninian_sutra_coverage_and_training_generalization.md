# `ISSUE-0006`: Exhaustive Paninian Sutra Training Coverage, Dynamic Kosha/Vidyut Generalization & Zero-Patch Architecture Contract (`v7.6` Roadmap)

- **Status:** `OPEN`
- **Severity:** `P0` (Architectural & Training-Distribution Generalization Mandate)
- **Reported By:** Usage / Frontend & Classical Grammar Audit Team (`SamskritLearning`)
- **Target Model / Solver:** `PaniniGraph v7.6` (`CodeIsAbstract/PaniniGraph-70M` + `pipeline/v7_*`)
- **Baseline Verified:** `PaniniGraph v7.5.1` (`samskrit-meta-data-rules@a790600`, HF `f42cfebd`; `95/100` Public Tier-2 Dev+Blind, `100%` Tier-1 Audit, `10/10` Pure-Semantic Forward Vidyut Recompilation on `ISSUE-0001..0005`)
- **Primary Layers:** `L3_NEURAL_SEMANTICS`, `L2_VYAKARANA_SOLVER`, `L1_MORPH_ONTOLOGY`
- **Companion Pure-Semantic Fixture:** [`issues/fixtures/ISSUE-0006_gold.ssl`](./fixtures/ISSUE-0006_gold.ssl) (zero `surface` / `vibhakti` cheat fields — 100% forward-synthesizable via Rust `vidyut.prakriya`)

---

## 1. Executive Mandate: Stop Reactive Finding-by-Finding Patching

`PaniniGraph v7.5.1` closed `ISSUE-0001..0004` and `5/6` of `ISSUE-0005` (`yogakzemam` `2.4.17` `linga: n`, `viSAlanetram` `2.2.24` OOV Bahuvrihi, `gurO AgacCati SizyAH uttizWanti` `1.4.58-60 ud` + `2.3.37` `@abhihita`, `2x2` `N.2.1` Yogyata pairing, and `1.4.51` `SizyeRa guruH praSnaM pfcCyate` `sub: gauna` vs `sub: pradhana` — all re-verified step-by-step against Rust `vidyut.prakriya` and classical *Bhashyas*).

However, deep **pure-semantic forward Vidyut recompilation** (`includeObserved: false`) and **independent unseen commentary-audited stress testing** across classical *Shastra* and *Kavya* reveal a critical anti-pattern we must eliminate permanently before `v7.6`:

> **CRITICAL ARCHITECTURAL RULE FOR `v7.6+`:**
> Do **NOT** fix edge cases by adding 30-word stem whitelists (`FIXED_GENDER_BAHUVRIHI_TAILS`, static noun lists) or narrow heuristic patches after a bug is reported.
> Panini's *Ashtadhyayi* is a **finite, closed generative rule system (~4,000 sutras)**. Every Paninian Karaka, Vibhakti, Upasarga-Valency, Kridanta, Samasa, Pronoun/Enclitic, and Clause-Coordination sutra MUST be **exhaustively enumerated, structurally featurized from Kosha + Vidyut, and systematically represented in neural training data (`>= 200` lexically-diverse canonical + scrambled + OOV + multi-clause examples per sutra)** so there are **zero surprises at inference time**.

---

## 2. Vidyut Prakriya Verification of `ISSUE-0005` (`5/6` Confirmed + `1/6` Open Root Cause)

1. **`ISSUE-0005` Vakyas #1, #2, #3, #4, #6 — Confirmed `PaniniGraph v7.5.1` Wins:**
   - **#1 (`yogakzemam`, Gita 9.22b):** Vidyut non-syncretic Nominative `1/1` trace proves `yogakzema` is `linga: n` (`N.1.1 -> 7.1.24 ato'm -> yogakzemam` vs `M.1.1 -> 8.2.66 + 8.3.15 -> *yogakzemaH`, matching `2.4.17 sa napuMsakam` & Shankara's *Gita Bhashya* 9.22). Raw fixture `ISSUE-0005_gold.ssl` has been updated to `linga: n, pada: Parasmaipada`.
   - **#3 (`uttizWanti` & `AgacCati`):** Vidyut trace proves `prefix: ud` is mandatory to fire `1.4.58 -> 1.4.59 (upasarga) -> 1.4.60 (gati) -> 8.4.55 -> uttizWanti` (`prefix: ut` skips `1.4.58-60` completely!), and `sati_shatr` `AgacCati` (`3.2.124 + 3.4.67 + 2.3.37`) legitimately carries `@abhihita` on `gurO`. Note also that `1.3.24` (*udo'nUrDvakarmaRi* -> `uttizWante`) vs `1.3.78` (*urdhvakarmani* -> `uttizWanti`) requires preserving `pada: Parasmaipada` in pure-semantic `.ssl` (synced in `tools/vakyagraph_dsl.py` and `tools/vakya_ai_bridge.py` in this commit).
   - **#6 (`SizyeRa guruH praSnaM pfcCyate`):** Confirmed `v7.5.1` emits `guruH` as `karma @abhihita { sub: gauna }` and `praSnam` as `karma { sub: pradhana }` (*gauRe karmaRi duhyAdeH*), recompiling `100%` losslessly from pure-semantic `.ssl` via `06.0149 pra\Ca~` -> `3.1.67` -> `6.1.16` -> `6.1.73` -> `8.4.40` -> `pfcCyate`.

2. **`ISSUE-0005` Vakya #5 (`sarvaDarmAn parityajya mAm ekaM SaraRaM vraja`, Gita 18.66a) — Open Two-Layer Bug (`L2` Stage-1 + `L3` Head-2):**
   - Classical *Bhashyas* (Shankara, Ramanuja, Shridhara, Madhusudana) unanimously construe `ekam` (*advitIyam*, "alone") with `mAm` (`e2:mAm -[visheshana]-> e3:ekam`).
   - **Layer A (`L2` Stage-1 Gender-Lock Defect):** Stage 1's Neuter `V1/V2` syncretism tie-breaker awards `eka N.2.1` `+5.0` (intended only to beat `eka N.1.1`) while `eka M.2.1` receives `+2.2`, inflating `N.2.1` by `+2.8` over `M.2.1` and pruning `eka M.2.1` **before Head 2 ever scores `(mAm, ekam)`** (`h2_pairs_scored = 2`).
   - **Layer B (`L3` Neural Head-2 Distribution Gap):** Even when `ekam` is forced to `M.2.1`, `v7.5.1` Head 2 scores `(mAm, ekam) = +0.4322` (`prob = 0.559`) vs `(SaraRam, ekam) = +4.5572` (`prob = 0.933`) because training data over-represents `(common_noun, O14_NUMBER_MEASURE)` relative to `(pronoun [asmad/yuzmad/tad/idam], exclusive modifier [eka/kevala/sarva])`.

---

## 3. Six Structural Generalization Gaps Uncovered Across Unseen Paninian Constructions

Do **not** patch the individual examples in `ISSUE-0006_gold.ssl`; address each **entire structural class**:

1. **Stage-1 Multi-Gender Shadow Lattice + Pronoun Exclusivity (`ISSUE-0006_v1` + `Gita 18.66a`):**
   - Whenever a Trilinga / Sarvanama modifier token (`eka`, `sarva`, `kevala`, `para`, `priya`, `uttama`, etc.) in `-am` (`V2.SG`) co-occurs in a clause containing **both** a non-neuter `V2.SG` head (`mAm`, `tvAm`, `tam`, `naram`) **and** a neuter `V2.SG` head (`SaraRam`, `mitram`, `sTAnam`), Stage 1 MUST:
     1. Never use the intra-Neuter `V1-vs-V2` bonus (`+5.0`) to outrank `M.2.1` on the same stem, AND
     2. Emit **shadow gender candidates (`M.2.1` + `N.2.1`)** into Head 2 (analogous to `v7.4`'s `V5/V6` shadow syncretism) so Head 2 directly competes `(head_M, mod_M)` against `(head_N, mod_N)`, backed by balanced `(pronoun, exclusive modifier)` training data.

2. **Exhaustive Upasarga-Conditioned Valency Overrides (`ISSUE-0006_v2` — Panini `1.4.38`, `1.4.43`, `1.4.46–48`, `1.4.52–53`):**
   - While `1.4.46` (`aDi + SI/sTA/As`) and `1.4.48` (`upa/anu/aDi/AN + vas`) were wired, **`1.4.38` (*krudhadruhor upasrstayoh karma*)** was missing from `dhatu_meta` / `compute_effective_karmakatva`: bare `kruD` (`04.0086`) and `druh` (`04.0094`) are `AKARMAKA` (`1.4.37` `V4 Sampradana`), whereas **any Upasarga-prefixed `kruD / druh`** (`aBikruDyati`, `saMkruDyati`, `aBidruhyati`) is **`SAKARMAKA` (`V2 Karma`)**! Without `1.4.38`, the hard valency invariant blocks `KARMA` and leaves the `V2` argument orphaned.
   - Audit **every** `1.4.24–1.4.55` valency-alternating root in `v7_dhatu_meta.json` (`div` `1.4.43` dual `V2/V3`, `aBiniviS` `1.4.47`, `prati/AN + Sru` `1.4.40`, `anu/prati + gf` `1.4.41`, `Ric` `1.4.52–53`).

3. **Universal Kosha-Driven `2.2.24` vs `2.4.26` Bahuvrihi Theorem & Copula `ca`-Coordination (`ISSUE-0006_v3`):**
   - **Replace static `FIXED_GENDER_BAHUVRIHI_TAILS` with the universal Paninian theorem:** By contrapositive of `2.4.26` (*paravalliNgaM dvandvatatpuruzayoH*), **any** compound whose Uttarapada is Nitya-Napumsaka (`n` only in Kosha) or Nitya-Strilinga (`f` only in Kosha), when inflected in a divergent gender (`m.1.1 -aH`, `f.1.1 -A/-I`), is structurally an exocentric **`2.2.24` Bahuvrihi qualifier (`O10_QUALITY_GUNA`)** across all ~19,000 fixed-gender Kosha nouns (`vAkya`, `vrata`, `caritra`, `vastra`, `cetas`, `CAyA`, etc.).
   - **Fix Neural Head-1 Copula Co-Subject Promotion under `ca`:** In `[asti]` copula clauses with an interrogative or pronominal subject (`kaH`, `saH`, `ayam`, `tvam`, `aham`) and `ca`-coordinated `V1` qualifiers (`kaH SucivastraH ca udAracaritraH ca dakzaH ca`), `v7.5.1` currently relaxes the single-`KARTA` lock because of `ca` and promotes Bahuvrihi predicates to extra `@abhihita KARTA` co-subjects instead of `VIDHEYA_VISHESHANA`! An interrogative/personal pronoun cannot coordinate as a co-subject with descriptive epithets (`"who and pure-garmented are..."`); all descriptive `V1` predicates must attach as `VIDHEYA_VISHESHANA`.

4. **Nominalized `krt_lyut` (`2.3.65 / 2.3.66`) Governing Inner `V6 Karma + V3 Karta` Inside an Outer Clause + `8.1.20–23` Enclitic `V4 vs V6` (`ISSUE-0006_v4`):**
   - In `svadate te granTasya paWanaM CAtreRa` (`2.3.66` *ubhayaprAptau karmaRi* + `1.4.33` *rucyarthAnAm prIyamaNaH* + `8.1.22` enclitic `te`/`me`):
     - `paWanam` (`paW + lyuw 3.3.115`) is simultaneously the `@abhihita KARTA` of `svadate` AND a `krt_lyut` verbal action governing `granTasya` (`V6 KARMA` by `2.3.66`) and `CAtreRa` (`V3 KARTA` by `2.3.18`).
     - Enclitic `te` / `me` (`8.1.22`, `V4/V6` syncretic) must attach as **`V4 SAMPRADANA`** to `1.4.33` `svadate / rocate` rather than greedily attaching as `V6 SAMBANDHA` to `paWanam / Bojanam`.
   - *(Note: `EDGE_SCHEMAS["karta"]["tgt"]` in `vakyagraph_dsl.py` and `vakya/dsl.js` now includes `"kriya.sub"` alongside `"entity"` so nominalized `krt_lyut` sub-nodes validate & recompile cleanly with `2.3.66` `V3+V6`.)*

5. **Saptami & Trtiya Semantic Subtypes (`ISSUE-0006_v5` — `2.3.36` *nimittAt karmayoge*, `2.3.41` *Nirdharana Saptami*, `2.3.6` *Apavarga*, `2.3.20` *Angavikara*, `2.3.21` *Itthambhuta-lakshana*, `2.3.23` *Hetau*):**
   - In *kirAtaH vizARezu kuYjaraM hanti* (Katyayana Varttika *nimittAt karmayoge* under `2.3.36`), `vizARezu` is `adhikarana { sub: nimitta, sutra: "2.3.36" }` on `hanti`. (`"nimitta"` is now whitelisted in `EDGE_SUB_SCHEMAS["adhikarana"]`.)
   - Ensure training data covers all non-spatial Saptami (`vaishayika`, `abhivyapaka`, `nimitta`, `nirdharana`, `sati`, `anadara`) and non-instrumental Trtiya (`apavarga 2.3.6`, `sahayukta 2.3.19` alongside `3.4.72` active `kta` without flipping `kta` to passive!, `angavikara 2.3.20`, `itthambhuta 2.3.21`, `hetau 2.3.23`).

6. **Multi-Clause Mahavakya Coordination & Contrastive Negation Verb Ellipsis (`ISSUE-0006_v6` — `virtual: anushanga`):**
   - **Contrastive `na + V1` Ellipsis (*Anushanga*):** In `DarmaH eva varDate na aDarmaH` (`X V_fin, na Y [V_fin]`), the second `V1` nominal (`aDarmaH`) is negated by `na` under an elided copy of `V_fin` (`k2: kriya.primary { ..., virtual: anushanga }` coordinating `k1` via `ext:samuccaya`). Without `anushanga` synthesis, `aDarmaH` has no legal `V1` slot on `k1` and becomes orphaned or mis-attached as `visheshana` of `DarmaH`.
   - **Multi-Imperative / Multi-Optative Mahavakyas:** Train & test `L1 + L2 + L3` on 2–3 coordinated `Lot` (`2SG / 2PL -ta`) and `VidhiLin` (`3SG -et`, including prefixed `Ric` causatives `-ayet` and `7.2.3` Vrddhi `Lun` aorists) clauses inside a single 1-vakya Mahavakya so `-ta` imperatives are never mis-tagged as `Satf / kta` nominals.
   - **OOV `-am` Dual-Gender Contract (`L1 <-> L2`):** Guarantee in `VidyutBridgeEngine` that any unseen/OOV `-am` token emits **both** `M.2.1` and `N.1.1 / N.2.1` candidates so OOV `-am` adverbs/nouns never become 0-edge orphans in Akarmaka / `[asti]` clauses.

---

## 4. Mandatory Exhaustive Ashtadhyayi Sutra Coverage Matrix & Training Gate for `v7.6`

Before shipping `PaniniGraph v7.6`, the AI datagen pipeline MUST build an automated **`sutra_coverage_audit.py`** report verifying **`>= 200` lexically-randomized training graphs (and `>= 20` held-out eval graphs) per row** across every family below:

| Sutra Block | Required Rules & Phenomenon Matrix (Must All Have `>= 200` Diverse Train Graphs) |
|---|---|
| **1.2.64–1.2.73** | *Ekashesha* duals/plurals (`pitarO` `1.2.70`, `BrAtarO` `1.2.68`) + dual agreement chains (`m.du / f.du / n.du`) |
| **1.3.12–1.3.78 & 3.1.85** | Kartari `Parasmaipada` vs `Atmanepada`, Ubhayapadi `1.3.72`, Upasarga-conditioned Pada (`1.3.19–29`, e.g. `ud+sTA` `1.3.24` vs `1.3.78`), & *Arsha* `3.1.85` |
| **1.4.24–1.4.31** | All 8 *Apadana* sutras (`dhruvam apAye`, `bhItrArtha`, `parAji`, `vAraNArtha`, `antardhi`, `AkhyAtopayoga`, `janikartuH`, `bhuvaH prabhavaH` incl. `-mat/-vat/-at` `V5/V6` syncretism) |
| **1.4.32–1.4.41** | All *Sampradana* sutras (`dAna`, `rucyartha` `1.4.33`, `SlAgh/hnu/sthA/Sap` `1.4.34`, `dhAri` `1.4.35`, `spfh` `1.4.36` `V4/V5 -eByaH`, `kruD/druh/Irzy/asUy` `1.4.37` **paired with `1.4.38` Upasarga->Karma override**, `rAD/Ikz` `1.4.39`, `prati/AN+Sru` `1.4.40`) |
| **1.4.42–1.4.44** | *Karana* (`1.4.42`), **`div` dual `Karana/Karma` (`1.4.43`)**, `parikrayaNa` (`1.4.44`) |
| **1.4.45–1.4.48** | *Adhikarana* (`aupashleshika`, `vaishayika`, `abhivyapaka`) **paired with Upasarga->Karma overrides (`1.4.46` `aDi+SI/sTA/As`, `1.4.47` `aBiniviS`, `1.4.48` `upa/anu/aDi/AN+vas`)** |
| **1.4.49–1.4.55** | `Ipsitatama` (`1.4.49`), `vidheya karma`, `anIpsita` (`1.4.50`), **all 16 `1.4.51` Dvikarmaka roots (`duhyAdi-12` vs `nIvahAdi-4`) in BOTH Kartari AND Karmani (`gauRe` vs `praDAne`)**, `Ric` causative valency shifts (`1.4.52–53`), `prayojaka/prayojya` (`1.4.54–55`) |
| **2.1.4–2.2.29 & 2.4.2–2.4.26** | `Avyayibhava` (`2.4.18`), `Tatpurusha/Karmadharaya` (`2.4.26`), `Upapada-Kvip/Ka` (`3.2.3`, `3.2.61`), `Samahara Dvandva` (`2.4.2–17` `n.sg`) vs `Itaretara Dvandva` (`2.2.29` `du/pl`), **Kosha-generalized `2.2.24` gender-divergent Bahuvrihis** (both attributive and `ca`-coordinated copula `VIDHEYA_VISHESHANA`) |
| **2.3.2–2.3.35** | Upapada `V2/V3/V4/V5` particles (`saha` `2.3.19` + active `3.4.72 kta`, `vinA/pRthak/nAnA` `2.3.32`, `namaH/svasti/alam` `2.3.16`, `aBitaH/paritaH/prati/Dik`), `atyantasamyoga` (`2.3.5`) vs **`apavarga` (`2.3.6`, incl. `ahan` `n.3.1`)**, **`kriyArthopapada` (`2.3.14`)**, `tAdarthya` (`2.3.15`), **`yenANgavikAraH` (`2.3.20`, incl. `akzi` `7.1.75`)**, `itthambhUta` (`2.3.21`), `hetau` (`2.3.23`) |
| **2.3.36–2.3.47** | `nimitta-saptamI` (`2.3.36` Varttika), **`sati-saptamI` (`2.3.37` across `Satf/SAnac/kta`)**, **`anAdara` (`2.3.38` `V6` & `V7` with overt & *arthapatti* head)**, **`nirdhAraNa` (`2.3.41` in BOTH `V6` & `V7`, overt & *arthapatti*)**, **`sambodhana` (`2.3.47` incl. `7.3.108` `-e/-o` vocatives vs `V7 -e`)** |
| **2.3.50–2.3.73** | `SeSa-SaSThI` (`2.3.50` agreeing `V6+V6` chains), **`2.3.65` `krt` genitive**, **`2.3.66` `ubhayaprAptau karmaNi` (`lyut` as outer argument + inner `V6 Karma` + `V3 Karta`)**, `2.3.69` `na lokAvyaya...` (`Satf/ktvA/tumun/tfc` taking `V2 Karma`), `2.3.71` `krtya` `V3/V6` Karta |
| **3.1.26–3.4.72 & 7.1.36–7.2.3** | Prefixed & unprefixed `Ric` (`Lat/Lan/Lot/VidhiLin`), `7.2.3` Vrddhi `Lun`, **all Krtyas (`tavyat`, `anIyar`, `3.1.97 yat`, `3.1.110 kyap`, `3.1.124 Ryat`)**, `3.4.70` passive/bhave `kta` vs `3.4.72` active `kta`, `ktavatu`, `Satf/SAnac`, `7.1.36 vidvas`, `ktvA/lyap/tumun`, `5.4.43 -SaH` avyayas |
| **6.4.8–7.1.75 & 8.1.20–23** | Consonant stems (`-an`, `-in`, `-as/-is/-us`, `-at/-mat/-vat`, `-f`, `go`, `ahan`, `akzi`, `paTin`), all 7 core *Sarvanamas* (`asmad`, `yuzmad`, `tad`, `etad`, `idam`, `yad`, `kim`), **`8.1.20–23` enclitics (`mA, me, tvA, te, naH, vaH`) `V4 vs V6`**, and pronoun + exclusive modifier (`mAm ekam`, `tvAm ekam`, `tam ekam`) |
| **Mahavakya & Ellipsis** | 1-Vakya multi-interrogative (`2..5` clauses), multi-imperative/optative coordination, `yTA..taTA / yad..tad / yadi..tarhi` correlatives with *anushanga* noun ellipsis, and contrastive negation verb ellipsis (`X V_fin, na Y [V_fin]`) |

---

## 5. Acceptance Gates for `PaniniGraph v7.6`

1. **`sutra_coverage_audit.py` Gate:** `100%` of rows in the Section 4 Ashtadhyayi Matrix have `>= 200` training graphs and `>= 95%` held-out LAS **without** sentence-specific solver whitelists.
2. **Pure-Semantic `.ssl` Recompilation Gate (`includeObserved: false`):** Every gold and predicted `.ssl` fixture in `issues/fixtures/ISSUE-0001..0006_gold.ssl` validates with `0` errors / `0` warnings and recompiles forward through `VidyutBridgeEngine.recompile_doc` (with `surface` and `vibhakti` stripped!) to `100%` exact Paninian padas.
3. **Zero Regression Gate:** `ISSUE-0001..0005` (`10/10`, including `ISSUE-0005 #5` `mAm -> ekam` fixed!), `13-Family RAW >= 98%`, `Web-INT8` drift `< 0.15%`, and `0` regressions on the Public Tier-1 (`vakya_audit.mjs`) and Tier-2 (`vakya_benchmark.mjs`, pushing `95/100 -> >= 98/100`) suites.
