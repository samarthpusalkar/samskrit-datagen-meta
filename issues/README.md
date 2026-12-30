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
| [`ISSUE-0002`](./ISSUE-0002_shashthi_v6_visheshana_v5v6_syncretism_and_antonymy.md) | `OPEN` | `P1` | `L2`, `L3` | Agreeing `V6+V6` Visheshana (`suptasya siMhasya`), joint `V5/V6` syncretism (`guroH`/`kaveH`/`rAjYaH`), and Gita 4.8 antonymous Shashthi (`paritrARAya sADUnAM vinASAya ca duzkftAm`) |
| [`ISSUE-0003`](./ISSUE-0003_unpunctuated_multiclause_crosswiring_and_blind_100_baseline.md) | `OPEN` | `P1` | `L2`, `L3` | Unpunctuated multi-clause cross-wiring (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`, `alasasya kutaH vidyA...`, `yadi...tarhi`) & Tier-2 100-sentence blind baseline (`72/100`: `80%` dev / `64%` blind) |
| [`ISSUE-0004`](./ISSUE-0004_nirdharana_uniqueness_v6_kvip_and_arthapatti_bridge.md) | `OPEN` | `P1` | `L1`, `L2`, `L3` | Duplicate `2.3.41` Nirdharana & agreeing `V6+V6` Upapada-Kvip qualifier (`vAgvidAM janAnAM varam` — Python `v7.3` `6/8 LAS=0.7500`), plus `v7.4` `virtual: arthapatti` implicit intermediate Visheshya bridge proposal |
