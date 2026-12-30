# Vakya Analysis Issues (`.ssl`-Driven Cross-Team Workflow)

This directory tracks **reproducible semantic graph defects, grammar-constraint gaps, and tokenization/sandhi issues** shared between the Usage/Frontend team (`SamskritLearning`), Sanskrit scholars, and the AI team (`samskrit-datagen-meta`).

Every issue uses the canonical **Sanskrit Specific Language (`.ssl`)** format (`specs/07_vakyagraph_dsl_spec.md`) and automated **L0..L4 fault attribution** via `tools/ssl_diff.py`:

| Layer | Scope | Primary Owner |
|---|---|---|
| `L0_TOKENIZATION` | Sandhi splitting (`padaccheda`) & Auto-Samasa collapse (`8.3.36` / `8.2.66`) | Pre-graph Token/Sandhi Engine |
| `L1_MORPH_ONTOLOGY` | Stem, linga, vibhakti, vacana, dhatu, krdanta class, Amarakosha ontology | Vidyut + Lexicon + Ontology |
| `L2_VYAKARANA_SOLVER` | Hard Paninian invariants (vibhakti agreement, star-on-visheshya, Dvikarmaka slot typing, Abhihita) | Factorizer / Global Solver |
| `L3_NEURAL_SEMANTICS` | Genuine semantic ambiguity (Yogyata H1, Samarthya H2, Sub-Clause H3, Samasa ONNX) | `PaniniGraph` Neural Models |
| `L4_RECOMPILER` | Reverse synthesis (`.ssl -> Sanskrit`) via Vidyut | Recompiler |

## Workflow
1. Copy `issues/ISSUE_TEMPLATE.md` -> `issues/ISSUE-XXXX_<short_slug>.md`.
2. Validate both gold and predicted `.ssl` graphs with `python3 tools/vakyagraph_dsl.py validate`.
3. Run `python3 tools/ssl_diff.py gold.ssl pred.ssl --markdown` and paste the verbatim fault table.
4. Iterate cleanly in **Section 8 (Comments & Iteration Log)** with timestamps, commits, and model tags until `ssl_diff.py` exits `0` (`Exact Match: PASS`).

## Active Issues Index

| Issue | Status | Severity | Layers | Summary |
|---|---|---|---|---|
| [`ISSUE-0001`](./ISSUE-0001_valmiki_1_1_samasa_collapse_and_visheshana_chaining.md) | `CLOSED` | `P1` | `L1`, `L2`, `L3` | Valmiki Ramayana 1.1.1 (canonical unspaced): **RESOLVED & VERIFIED in `v7.3`** (`7/7 LAS=1.0000`, `sub: nirdharana` `2.3.41`, positive H2 & RAW H1 `nAradam > tapaH..`, `20/20` Python + `10/10` JS perms, `vakya_audit.mjs` 100% PASS @ `SamskritLearning@2ef175c`) |
| [`ISSUE-0002`](./ISSUE-0002_shashthi_v6_visheshana_v5v6_syncretism_and_antonymy.md) | `CLOSED` | `P1` | `L2`, `L3` | **RESOLVED & VERIFIED in `v7.4`** (`6/6 LAS=1.0000` on Python & JS `int8`/`web_int8`, `siMhasya->suptasya +7.3355/0.9909`, Shadow `V5/V6` joint scoring incl. live `kaveH kAvyaM +2.7509` & `10/10 CASE_SYNCR`, Gita 4.8 & non-Gita antonymous Shashthi PASS @ `SamskritLearning@656476d`) |
| [`ISSUE-0003`](./ISSUE-0003_unpunctuated_multiclause_crosswiring_and_blind_100_baseline.md) | `CLOSED` | `P1` | `L2`, `L3` | **RESOLVED & VERIFIED in `v7.4`** (`4/4 LAS=1.0000` on `vidyA dadAti vinayaM vinayAt yAti pAtratAm`, `alasasya...`, `yadi...tarhi` canon+scrambled, all 4 Section 3 blind fixes, `0.0000%` single-clause drop, Tier-2 benchmark **`72/100 -> 81/100`**, Blind **`33/50 -> 40/50`** `+14%` @ `SamskritLearning@656476d`) |
| [`ISSUE-0004`](./ISSUE-0004_nirdharana_uniqueness_v6_kvip_and_arthapatti_bridge.md) | `CLOSED` | `P1` | `L1`, `L2`, `L3` | **RESOLVED & VERIFIED in `v7.4`** (`8/8 LAS=1.0000` on Python & JS `int8`/`web_int8`, `varam->janAnAm +6.4162` `-> vAgvidAm +5.6917`, `20/20` perms identical, plus opt-in `virtual: arthapatti` with `vidyut_exact: true` @ `SamskritLearning@656476d`) |
| [`ISSUE-0005`](./ISSUE-0005_v75_standalone_contract_samasa_oov_homographs_and_valency.md) | `FIXED_AI_PENDING_WEB_PORT` | `P1` | `L1`, `L2`, `L3` | **`PaniniGraph v7.5` AI-SIDE RESOLVED** (`COMP=80.610`, `Gate V7.5-OOV=1.159% < 1.50%`, `403/403` ontology purity, `34.92 MB` INT8 / `42.21 MB` Web-INT8, `35/35 <= 0.248%/0.207%` 7-split parity, `6/6` Paninian-corrected gold PASS with `2.4.17`/`1.4.59`/`3.4.67`/`1.4.49` audit, Valmiki 1.1.3 1-vakya Mahavakya `20n/20e`, `ISSUE-0001..0004` `4/4` PASS, `130/130`, `204/204`, `52/52`, `42/42`, `90.21%` disjoint OOV `0.0000%` drop) |
