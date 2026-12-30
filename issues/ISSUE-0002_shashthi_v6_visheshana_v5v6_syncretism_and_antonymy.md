# `ISSUE-0002` — Agreeing `V6+V6` Visheshana (`suptasya siMhasya`), `V5/V6` Syncretism (`kaveH/guroH/rAjYaH`), & Antonymous Shashthi Semantics (Gita 4.8)

```yaml
issue_id: ISSUE-0002
status: OPEN
severity: P1
created_at: 2026-12-30
updated_at: 2026-12-30
reporter: usage-team
owners:
  - L2_VYAKARANA_SOLVER
  - L3_NEURAL_SEMANTICS
sutras:
  - "SUTRA:2.3.50"   # Shashthi Seshe + agreeing V6+V6 Visheshana (suptasya siMhasya)
  - "SUTRA:1.4.24"   # Dhruvam apaye apadanam (V5 vs V6 syncretic stems: guroH, kaveH, rAjYaH, nadyAH)
  - "SUTRA:2.3.13"   # Caturthi Sampradane / Tadarthya (paritrARAya sADUnAM vinASAya ca duzkftAm)
ambiguity_codes:
  - "AMB-08"         # V5/V6 morphological syncretism (-i/-u/-f/-I/-U & consonant stems)
  - "AMB-24"         # Agreeing V6+V6 Visheshana vs double V6 Sambandha
  - "AMB-26"         # Shashthi head disambiguation under lexical antonymy / world knowledge
repro_env:
  hf_model: "CodeIsAbstract/PaniniGraph-70M"
  model_revision: "v7.3"
  backend: "onnx_int8"
  solver_mode: "full"
  ai_repo_commit: "8048aa3"
  web_repo_commit: "2ef175c"
  vidyut_version: "0.4.0"
```

---

## 1. Summary

Exposed by our new **Tier-2 100-Sentence Stratified Benchmark** (`SamskritLearning/tests/vakya_benchmark.mjs`, where `PaniniGraph v7.3` currently scores **`72/100`** end-to-end: `40/50` dev, `32/50` blind holdout). Three systemic Shashthi/Genitive defects remain in `v7.3`:

1. **`L2_VYAKARANA_SOLVER` — Agreeing `V6+V6` Visheshana Blocked in `v7_factorizer_solver.py`:**
   - Sentence: `na hi suptasya siMhasya praviSanti muKe mfgAH .` (Hitopadesha / Panchatantra)
   - In `pipeline/v7_factorizer_solver.py`, `if mvb == 6:` only emits `SHESHA_SHASHTHI_*` / `2.3.65` labels and **short-circuits before** the same-vibhakti `VISHESHANA_ATTRIBUTIVE` branch. As a result, agreeing Genitive pairs (`suptasya siMhasya`, `mahataH rAjYaH`, `priyasya mitrasya`) can **never** be predicted as `VISHESHANA_ATTRIBUTIVE` — `v7.3` attaches BOTH `suptasya` and `siMhasya` as `sambandha` onto `muKe`!
   - *(Note: We already fixed this in `/vakya/paninigraph_v7_client.js`, where `suptasya siMhasya` immediately passed — mirroring the 3-line condition into `pipeline/v7_factorizer_solver.py` fixes Python parity!)*
2. **`L2 + L3` — `V5 / V6` Syncretism (`guroH`, `kaveH`, `rAjYaH`, `nadyAH`) & Shashthi Head Semantics:**
   - Sentences:
     - `SizyaH guroH vidyAM laBate .` -> `laBate -[apadana]-> guroH` (`V5`)
     - `SizyaH guroH vacanaM SfRoti .` -> `vacanam -[sambandha]-> guroH` (`V6`)
     - `kaveH maDuraM kAvyaM rAjA saBAyAM SfRoti .` -> `kAvyam -[sambandha]-> kaveH` (`V6`)
   - In Python `v7_factorizer_solver.py`, Stage 1 locks `guroH`/`kaveH` to `V5` before Head 2 runs (`h2_pairs_scored = 0` on `kaveH`!). Even after adding **Shadow V5/V6 Joint Neural Scoring** in JS (appending a shadow `V6` node to `E_lex` so Pass 1 scores BOTH `V5 APADANA` via H1 AND `V6 SHESHA_SHASHTHI` via H2), `v7.3` Head 2 still mis-attaches `kaveH` to `saBAyAm` instead of `kAvyam` ("a poem of the poet", `O12_KNOWLEDGE_SPEECH <-> kavi`!).
3. **`L3_NEURAL_SEMANTICS` — Antonymous Shashthi Pairing (Bhagavad Gita 4.8):**
   - Sentence: `paritrARAya sADUnAM vinASAya ca duzkftAm DarmasaMsTApanArTAya samBavAmi yuge yuge .`
   - Even with clean L1 (`sADUnAm V6/3`, `duzkftAm V6/3`), `v7.3` Head 2 attaches **both** `sADUnAm` ("of the righteous") AND `duzkftAm` ("of the evildoers") onto `paritrARAya` ("for protection") instead of `paritrARAya -> sADUnAm` and `vinASAya -> duzkftAm`!
   - *(Bonus L1 note for Python bridge `tools/vakya_ai_bridge.py`: `sADUnAm` was parsed as `sADUnA f.2.1` and `duzkftAm` as `duzkftA f.2.1` instead of `sADu m.6.3` / `duzkft m.6.3`.)*

---

## 2. Repro & Verbatim `tools/ssl_diff.py` Output (`v7.3`)

```bash
python3 tools/vakya_ai_bridge.py parse --revision v7.3 \
  "na hi suptasya siMhasya praviSanti muKe mfgAH ." -o /tmp/i2_pred.ssl
python3 tools/ssl_diff.py issues/fixtures/ISSUE-0002_gold.ssl /tmp/i2_pred.ssl --markdown
```

```markdown
### `.ssl` Diff Summary (Vakya #1)
- **Exact Match:** `FAIL`
- **Nodes:** `7/7` aligned (pred=7, Node F1=`1.0000`)
- **Edges (LAS):** `2/6` (pred=6, LAS F1=`0.3333`, UAS F1=`0.8333`)
- **Fault Layers:** `L1_MORPH_ONTOLOGY`=1, `L3_NEURAL_SEMANTICS`=4

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L1_MORPH_ONTOLOGY` | `MORPH_LINGA_DIFF` | `linga=n` | `linga=m` | Morph mismatch (linga) on 'muKe' |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `e2:siMhasya -[visheshana]-> e1:suptasya` | `e3:muKe -[sambandha]-> e1:suptasya` | Missing gold edge e2:siMhasya -[visheshana]-> e1:suptasya |
```

*(Note: the 3 `ext:*` label diffs above are standard `v7` fine-grained labels vs canonical `.ssl` labels; the core structural failure is `e3:muKe -[sambandha]-> e1:suptasya` instead of `e2:siMhasya -[visheshana]-> e1:suptasya`.)*

---

## 3. Acceptance Criteria
- [ ] `pipeline/v7_factorizer_solver.py`: allow agreeing `V6+V6` (`hn.vib == 6 && same_vac && same_linga`) to score `VISHESHANA_ATTRIBUTIVE` / `APPOSITION` alongside `SHESHA_SHASHTHI_*`, resolving `siMhasya -[visheshana]-> suptasya`.
- [ ] `pipeline/v7_factorizer_solver.py` + `v7` Head 1/2 calibration: support joint `V5/V6` syncretism scoring (`guroH`, `kaveH`, `rAjYaH`, `nadyAH`) so `guroH vidyAM laBate` -> `APADANA`, `guroH vacanaM SfRoti` -> `vacanam -> guroH`, and `kaveH maDuraM kAvyaM rAjA saBAyAM SfRoti` -> `kAvyam -> kaveH`.
- [ ] `v7` Head 2 semantic training: resolve Gita 4.8 (`paritrARAya -> sADUnAm`, `vinASAya -> duzkftAm`) and similar antonymous / paired Shashthi constructions without position heuristics.
- [ ] Zero regression on `ISSUE-0001`, locked 7-split gates, and `SamskritLearning/tests/vakya_audit.mjs` + measurable lift on `SamskritLearning/tests/vakya_benchmark.mjs` (`100` sentences).

---

## 4. Comments & Iteration Log

### `[2026-12-30 15:55 IST] @usage-team`
- **Action:** `REPORTED`
- **Commit / Tag:** `PaniniGraph-70M@v7.3` | `samskrit-datagen-meta@8048aa3`
- **Notes:** Filed from Tier-2 100-sentence stratified benchmark (`72/100` baseline: `80%` dev, `64%` blind holdout). Gold fixture validated at `issues/fixtures/ISSUE-0002_gold.ssl`.
