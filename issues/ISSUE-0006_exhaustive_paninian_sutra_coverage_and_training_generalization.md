# `ISSUE-0006`: Exhaustive Paninian Sutra Training Coverage, Dynamic Kosha/Vidyut Generalization & Zero-Patch Architecture Contract (`v7.6` Roadmap)

- **Status:** `FIXED_AI_PENDING_WEB_PORT`
- **Severity:** `P0` (Architectural & Training-Distribution Generalization Mandate)
- **Reported By:** Usage / Frontend & Classical Grammar Audit Team (`SamskritLearning`)
- **Target Model / Solver:** `PaniniGraph v7.6` (`CodeIsAbstract/PaniniGraph-70M` + `pipeline/v7_*`)
- **Baseline Verified:** `PaniniGraph v7.5.1` (`samskrit-meta-data-rules@a790600`, HF `f42cfebd`; `95/100` Public Tier-2 Dev+Blind, `100%` Tier-1 Audit, `10/10` Pure-Semantic Forward Vidyut Recompilation on `ISSUE-0001..0005`)
- **Primary Layers:** `L3_NEURAL_SEMANTICS`, `L2_VYAKARANA_SOLVER`, `L1_MORPH_ONTOLOGY`
- **Companion Pure-Semantic Fixture:** [`issues/fixtures/ISSUE-0006_gold.ssl`](./fixtures/ISSUE-0006_gold.ssl) (zero `surface` / `vibhakti` cheat fields — 100% forward-synthesizable via Rust `vidyut.prakriya`)
- **Enforceable Sutra Registry & CI Pre-Training Gate:** [`registries/ashtadhyayi_sutra_coverage.yaml`](../registries/ashtadhyayi_sutra_coverage.yaml) + [`tools/audit_v7_sutra_training_coverage.py`](../tools/audit_v7_sutra_training_coverage.py) (`--strict` MUST exit `0` before Stage-6 training)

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
   - **Layer B (`L3` Neural Head-2 Distribution & Contradictory Supervision Bug):** Even when `ekam` is forced to `M.2.1`, `v7.5.1` Head 2 scores `(mAm, ekam) = +0.4322` (`prob = 0.559`) vs `(SaraRam, ekam) = +4.5572` (`prob = 0.933`). Direct inspection of `pipeline/stage5_build_v7_tuples.py` lines `3099–3125` (`V75_VIDHEYA_KARMA_SCENES`) reveals the exact training-data bug: on tuple `("vraj", "vraja", "asmad", "M", "mAm", "SaraRa", "N", "SaraRam")`, both `if t_lg == "M"` (`L3120`) and `if g_lg == "N"` (`L3123`) fire in the **same** `3,000`-iteration loop, teaching Head 2 **both** `_add_h2(mAm, ekam_m, ..., 1.0)` (`L3121`) **and** `_add_h2(SaraRam, ekam_n, ..., 1.0)` (`L3125`) as positive `1.0` attachments simultaneously with **zero** `(SaraRam, ekam) -> 0.0` exclusivity contrast when a personal/demonstrative pronoun target is present!

---

## 2B. Direct Empirical Audit of `pipeline/stage5_build_v7_tuples.py` (Why Edge Sutras Fail at Inference)

Running `python3 tools/audit_v7_sutra_training_coverage.py --strict` against `pipeline/stage5_build_v7_tuples.py` and [`registries/ashtadhyayi_sutra_coverage.yaml`](../registries/ashtadhyayi_sutra_coverage.yaml) (`29` canonical Ashtadhyayi syntactic/semantic blocks covering `65+` sutras) proves that our unseen test failures are **training-data coverage and lexical-entropy deficits** inside `stage5_build_v7_tuples.py`:

1. **`14 / 33` (`42.4%`) of `H1_VALID_ROLES` Have ZERO Positive Contrastive Generators in `build_paninian_contrastive_banks`:**
   - Completely starved (`0` `_add_h1(..., 1.0)` banks): `PRAYOJAKA_KARTA`, `ADHIKARANA_ABHIVYAPAKA`, `ATYANTASAMYOGA_KALA_ADHVA` (`2.3.5`), `APAVARGA` (`2.3.6`), `SAHAYUKTA` (`2.3.19`), `NIRDHARANA` (`2.3.41` in H1), `ANADARA` (`2.3.38`), `KRIYA_SUBORDINATION_PURVAKALA` (`3.4.21`), `KRIYA_SUBORDINATION_HETU_TUMUN` (`3.3.10`), `KRIYA_SUBORDINATION_SAMAKALA` (`3.2.124`), `NEGATION_PRASAJYA`, `PARTICLE_FOCUS`, `UPAPADA_VIBHAKTI` (`2.3.2/4/16/29/32`), `QUOTATION_ITI`.
   - *(Note: Relying on `dcs_pretrain_v6_600k.pt` silver trees does NOT cover these roles because silver DCS annotations lack fine-grained Paninian Karaka subtype distinctions and contrastive same-vibhakti hard negatives.)*

2. **`2 / 11` (`18.2%`) of Positive `H2 MOD_REL_LABELS` Have ZERO Positive Contrastive Generators:**
   - Completely starved (`0` `_add_h2(..., 1.0, rel)` banks): `VIDHEYA_VISHESHANA` (in H2) and `SAMANADHIKARANA_SHARED_ENTITY` (`3.2.124 / 3.4.70`).

3. **`17 / 29` (`58.6%`) Canonical Ashtadhyayi Sutra Blocks Are Completely Absent (`0` Sutras Covered) & `11 / 29` Are Only Partially Covered (`Only 1 / 29 = 3.4% Fully Covered`):**
   - Completely absent from `stage5_build_v7_tuples.py`: `1.2.64–71` (*Ekashesha* & full *Dvivacana* syncretism), `1.3.12–78 / 3.1.85` (Kartari Atmanepada vs Karmani `-yate` & Upasarga Pada shifts), `2.3.47 / 7.3.108` (`-e/-o` Guna Sambodhana vs `V7 -e`), `1.4.24` (`V5/V6` Apadana vs Shashthi), `1.4.25` (*bhItrArthAnAm bhayahetuH*), `1.4.26–28` (`parA+ji`, `vAraNa`, `antardhi`), `1.4.29–31` (`AkhyAtopayoga`, `janikartuH`, `bhuvaH prabhavaH`), `1.4.32`, `1.4.33` (*rucyarthAnAm prIyamANaH*), `1.4.34–36` (`SlAG`, `DAri`, `spfh` `V4 -eByaH`), **`1.4.37 vs 1.4.38` (`kruD/druh` bare `V4` vs Upasarga `V2` flip)**, `1.4.39–41`, `1.4.42–44` (`div` dual `V3/V2`), `2.3.5 vs 2.3.6` (*atyantasamyoga* vs *apavarga*), `2.3.4/16/29/32` (*upapada vibhakti*), `2.3.50–53` (*karaka-shashthi* `smf/day/IS`), and `3.4.21 / 3.3.10 / 3.3.162 / 7.2.3` (multi-imperative coordination & *anushanga* verb ellipsis).
   - Partially covered blocks missing critical sister sutras: `2.3.19` (*sahayukta* + active `3.4.72` `kta`), `1.4.47` (`aBiniviS`), `2.3.38` (*anAdara*), `1.4.50` (*anIpsita*), `1.4.51` (only `6` of `16` Dvikarmaka roots in `V75_DVIK_KARMANI`, missing `nI/hf/kfz/vah` passive `praDAne` contrast!), `1.4.52–55` (full `Ric` causative `V2 vs V3` matrix), `2.3.69` & **`8.1.20–23` full enclitics (`mA/me/tvA/te/naH/vaH` `V4 vs V6`)**.

4. **`30` Low-Entropy Micro-List Memorization Loops (`100x–1,800x` Duplicate Copies Instead of Open-Vocab Vidyut + Kosha Sampling):**
   - Instead of sampling open-vocabulary stems from `kosha_full` (`~34,000` nouns) + `dhatu_meta` (`~2,000` roots) via `vidyut.prakriya`, recent `v7.4 / v7.5` banks repeated tiny hardcoded lists hundreds or thousands of times — causing the 70M model to memorize specific surface stems rather than learning the Paninian rule:
     - `V75_LYUT_2_3_66` (`L3145->L3151`): **`4` tuples** repeated `1,800x` (**`450.0x` identical duplication**), all with dummy copula `asti` instead of real outer predicates (`svadate`, `rocate`, `varDate`).
     - `V75_NIMITTA` (`L3162->L3168`): **`4` tuples** repeated `1,800x` (**`450.0x` duplication**).
     - `V75_SATI_SHATRI_SCENES` (`L3008->L3017`): **`6` tuples** repeated `2,400x` (**`400.0x` duplication**).
     - `V74_DA_PAIRS` (`L2704->L2712`): **`5` tuples** repeated `2,000x` (**`400.0x` duplication**).
     - `V75_PLACE_APPOS` (`L2993->L2999`): **`4` tuples** repeated `1,200x` (**`300.0x` duplication**).
     - **Zero-variance single-tuple `1,200x–1,800x` loops:**
       - `L3054` (`in loop L3039`): **`1` literal pair `(aDikAraH, te [V6])`** repeated **`1,200x` identically** with **zero `V4 SAMPRADANA` contrast**, directly biasing `te` away from `1.4.33` `V4 SAMPRADANA`!
       - `L3059–3061` (`in loop L3039`): **`1` literal Ramayana 1.1.3 tuple `(kaH, hitaH, sarvaBUtezu)`** repeated **`1,200x` identically**, rather than general open-vocabulary `[asti] + kaH/saH + ca-coordinated Kosha 2.2.24 Bahuvrihis`!
       - `L3194–3197` (`in loop L3168`): **`1` literal Gita 6.5 tuple `(udDaret, AtmanA, AtmAnam)`** repeated **`1,800x` identically**!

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

## 4. Mandatory Exhaustive Ashtadhyayi Sutra Coverage Matrix & Open-Vocabulary Training Gate for `v7.6`

Before shipping `PaniniGraph v7.6`, `pipeline/stage5_build_v7_tuples.py` MUST replace every hardcoded micro-list with **open-vocabulary Vidyut + Amarakosha generative samplers** driven by [`registries/ashtadhyayi_sutra_coverage.yaml`](../registries/ashtadhyayi_sutra_coverage.yaml) and pass `python3 tools/audit_v7_sutra_training_coverage.py --strict` (`exit 0`, enforcing `>= 250` unique lexical tuples, `>= 60` unique *pratipadikas*, and `<= 8.0x` max duplicate amplification ratio per sutra block):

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

1. **`tools/audit_v7_sutra_training_coverage.py --strict` Gate (`exit 0` Mandatory Before Stage-6 Training):**
   - `0 / 33` starved `H1_VALID_ROLES` and `0 / 11` starved `MOD_REL_LABELS`,
   - `29 / 29` (`100%`) Ashtadhyayi sutra blocks in [`registries/ashtadhyayi_sutra_coverage.yaml`](../registries/ashtadhyayi_sutra_coverage.yaml) backed by open-vocabulary Vidyut + Kosha samplers (`>= 250` unique lexical tuples & `>= 60` unique *pratipadikas* per block, `>= 95%` held-out per-sutra LAS **without** sentence-specific solver whitelists),
   - `0` low-entropy micro-list memorization loops (`max_duplicate_amplification_ratio <= 8.0x`) and `0` contradictory symmetric supervision blocks.
2. **Pure-Semantic `.ssl` Recompilation Gate (`includeObserved: false`):** Every gold and predicted `.ssl` fixture in `issues/fixtures/ISSUE-0001..0006_gold.ssl` validates with `0` errors / `0` warnings and recompiles forward through `VidyutBridgeEngine.recompile_doc` (with `surface` and `vibhakti` stripped!) to `100%` exact Paninian padas.
3. **Zero Regression Gate:** `ISSUE-0001..0005` (`10/10`, including `ISSUE-0005 #5` `mAm -> ekam` fixed!), `13-Family RAW >= 98%`, `Web-INT8` drift `< 0.15%`, and `0` regressions on the Public Tier-1 (`vakya_audit.mjs`) and Tier-2 (`vakya_benchmark.mjs`, pushing `95/100 -> >= 98/100`) suites.

---

## 6. Resolution & Verification Log (`PaniniGraph v7.6` — `2026-12-31`, `FIXED_AI_PENDING_WEB_PORT`)

All 3 acceptance gates and all 6 structural generalization gaps are **100% RESOLVED & VERIFIED on BOTH `onnx_int8` (`34.70 MB`) and `onnx_web_int8` (`44.97 MB`)** (`PaniniGraph v7.6`, soup `n_47_35_18`, `COMP = 81.196`, full report at [`reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md`](../reports/v7.6/PANINIGRAPH_V7_6_TECHNICAL_REPORT.md)):

### 6.1 Gate #1 — Strict AST Sutra Coverage Gate (`tools/audit_v7_sutra_training_coverage.py --strict`)
```text
H1 Roles w/ Positive Contrastive Banks : 33/33 (zero-bank=0)
H2 Rels  w/ Positive Contrastive Banks : 11/11 (zero-bank=0)
Sutra Blocks Fully Covered             : 29/29
Sutra Blocks Partially Covered         : 0/29
Sutra Blocks Completely Missing (0)    : 0/29
Micro-List Duplicate Loop Violations   : 0 (max allowed amp ratio = 8.0x)
Contradictory Supervision Violations   : 0
AUDIT VERDICT: PASS (exit 0)
```
- **Held-Out 14-Block Ashtadhyayi Sutra Audit (`reports/v7.6/v7_6_sutra_coverage_audit.json`, `5,600` train graphs / `400` per block, `336` lexically-disjoint eval graphs):** **`14/14` PASS (`99.03%` overall, min `96.43%`, `9/14` blocks at `100.00%`)** identically across `onnx_int8` & `onnx_web_int8` (`B01=100%`, `B02=100%`, `B03=97.92%`, `B04=100%`, `B05=100%`, `B06=100%`, `B07=97.06%`, `B08=96.43%`, `B09=96.88%`, `B10=98.63%`, `B11=100%`, `B12=100%`, `B13=100%`, `B14=100%`).

### 6.2 Gate #2 & #3 — Verbatim `16 / 16` Gold `.ssl` Exact Match (`ISSUE-0001..0006`) + Pure-Semantic Recompilation (`onnx_int8` & `onnx_web_int8` Identical)
```text
[PASS] ISSUE-0001_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | tapaHsvADyAyanirataM tapasvI vAgvidAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||
[PASS] ISSUE-0002_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | न हि सुप्तस्य सिंहस्य प्रविशन्ति मुखे मृगाः
[PASS] ISSUE-0003_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | विद्या ददाति विनयम् विनयात् याति पात्रताम्
[PASS] ISSUE-0004_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | tapaHsvADyAyanirataM tapasvI vAgvidAM janAnAM varam | nAradaM paripapracCa vAlmIkirmunipuNgavam ||
[PASS] ISSUE-0005_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | tezAM nityABiyuktAnAM yogakzemaM vahAmi aham .
[PASS] ISSUE-0005_gold.ssl  #2 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | viSAlanetraM SUraM yoDaM nfpaH paSyati .
[PASS] ISSUE-0005_gold.ssl  #3 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | gurO AgacCati SizyAH uttizWanti .
[PASS] ISSUE-0005_gold.ssl  #4 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | nIlam utpalaM maDuraM PalaM ca sundaraH bAlakaH paSyati .
[PASS] ISSUE-0005_gold.ssl  #5 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | sarvaDarmAn parityajya mAm ekaM SaraRaM vraja .
[PASS] ISSUE-0005_gold.ssl  #6 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | SizyeRa guruH praSnaM pfcCyate .
[PASS] ISSUE-0006_gold.ssl  #1 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | tam ekam mitram manye
[PASS] ISSUE-0006_gold.ssl  #2 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | nfpaH Satrum saMkruDyati
[PASS] ISSUE-0006_gold.ssl  #3 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | kaH SucivastraH ca udAracaritraH ca dakzaH
[PASS] ISSUE-0006_gold.ssl  #4 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | svadate tuByam granTasya paWanam CAtreRa  (+ enclitic `svadate te ...`: exact=True, LAS=1.0000!)
[PASS] ISSUE-0006_gold.ssl  #5 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | kirAtaH vizARezu kuYjaram hanti
[PASS] ISSUE-0006_gold.ssl  #6 | NodeF1=1.0000 LAS=1.0000 | rc_exact=True | DarmaH eva varDate na aDarmaH
[RAM 1.1.3] vakyas=1 valid=True nodes=20 edges=20 ext:samuccaya=4 vidyut_exact=True (15/15 matched, diffs=[])
Summary onnx_int8: 16/16 EXACT MATCH PASS | Summary onnx_web_int8: 16/16 EXACT MATCH PASS
```
- **Regression & Generalization Summary (Identical Across FP32, INT8 & Web-INT8):**
  - **13-Family Unmasked RAW:** **`100.0%` canon / `100.0%` scrambled (`130/130` FULL, `PermViol = 0`, `0.0 pp` divergence)**
  - **204-Perm Live Regression:** **`204/204 (100.0%)` RAW & `204/204 (100.0%)` FULL (`0` AI-Degraded)**
  - **Unseen 52 / Blind OOV 42 / Ontology / DSL:** **`52/52`**, **`42/42` (`0/300` DAG cycles)**, **`403/403` (`100%`)**, **`14/14 OK`**
  - **Locked 7-Split Parity (35/35) & `Gate V7.5-OOV`:** INT8 **`0.293% <= 0.30%`** / OOV **`1.159% < 1.50%`**; Web-INT8 **`0.134% < 0.15%`** (`7/7` H3 `0.00%`) / OOV **`1.304% < 1.50%`**; `disjoint_vocab_eval = 90.35%` vs `90.35%` (`0.0000%` drop); `0.00e+00` bitwise ONNX perm diff.

### 6.3 Concise JS Mirror Checklist for `/vakya/` Web Team (`SamskritLearning`)
1. **Pin Hugging Face Tag to `v7.6` (Zero ONNX I/O Changes!):** Load `paninigraph_v7_yogyata_web_int8.onnx` (`44.97 MB`, exact 37 ops, `0 DequantizeLinear`, `< 0.134%` 35/35 drift), `amarakosha_ontology.json` (`28,305` stems), `v7_dhatu_meta.json`, and the new **`v7_kosha_fixed_linga.json`** (`76,507` stems) from `CodeIsAbstract/PaniniGraph-70M@v7.6`.
2. **Mirror L1/L2 Structural Generalizations (6 compact rules — zero word whitelists):**
   - **Dynamic Kosha `2.2.24` Bahuvrihi:** Replace static tail lists with `v7_kosha_fixed_linga.json` lookup (nitya-`n`/`f` Uttarapada inflected in divergent gender -> `2.2.24` Bahuvrihi `O10_QUALITY_GUNA`).
   - **Stage-1 Multi-Gender Shadow Lattice:** Drop intra-Neuter `V1-vs-V2` bonus inflation over `M.2.1`; emit shadow `M.2.1` + `N.2.1` candidates for `-am` Trilinga/Sarvanama modifiers when non-neuter & neuter `V2.SG` heads coexist (`mAm ekam SaraRam`, `tam ekam mitram`).
   - **Upasarga Valency (`1.4.38`, `1.4.43`, `1.4.46–48`, `1.4.52–53`):** Prefixed `kruD`/`druh` -> `SAKARMAKA` (`V2 KARMA`); mutual exclusivity between `KARMA` and `PRADHANA_KARMA`/`GAUNA_KARMA` on Dvikarmaka Karmani.
   - **Copula `ca` Pronoun Subject Lock:** Under `[asti]` + `ca` with interrogative/personal pronoun `V1` subject (`kaH`/`saH`/`tvam`/`aham`), keep descriptive `V1` predicates as `VIDHEYA_VISHESHANA` (never promote to co-subjects).
   - **`krt_lyut` (`2.3.66`) Outer Argument + `8.1.22` Enclitic `te`/`me`:** Allow `krt_lyut` `kriya.sub` as target of `karta` while governing inner `V6 KARMA` + `V3 KARTA`; route `te`/`me` to `1.4.33` `V4 SAMPRADANA`.
   - **Contrastive `na + V1` Verb Ellipsis (*Anushanga*) + OOV `-am` Dual-Gender + `2.3.41` Nirdharana Saptami & `1.3.78` Parasmaipada Default in Recompiler:** Synthesize `virtual: anushanga` (`ext:samuccaya`) for `X V_fin, na Y [V_fin]`, emit dual `M.2.1` + `N.1.1/N.2.1` for OOV `-am`, and honor `2.3.41` `nirdharana_saptami` + `1.3.78` Parasmaipada default in pure-semantic recompilation.

