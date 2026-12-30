# `ISSUE-0003` — Unpunctuated Multi-Clause Cross-Wiring (`vidyA dadAti vinayaM vinayAt yAti pAtratAm`) & Tier-2 100-Sentence Blind Baseline (`72/100`)

```yaml
issue_id: ISSUE-0003
status: OPEN
severity: P1
created_at: 2026-12-30
updated_at: 2026-12-30
reporter: usage-team
owners:
  - L2_VYAKARANA_SOLVER
  - L3_NEURAL_SEMANTICS
sutras:
  - "SUTRA:2.3.46"   # Clause-scoped Abhihita Karta across adjacent finite clauses
  - "SUTRA:1.4.24"   # Apadana scoping (vinayAt -> yAti, NOT dadAti)
  - "SUTRA:2.3.2"    # Karma scoping (vinayam -> dadAti; pAtratAm -> yAti)
ambiguity_codes:
  - "AMB-19"         # Multi-verb argument routing across parallel/chained clauses
  - "AMB-25"         # Unpunctuated half-verse clause boundaries (padya / subhashita)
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

## 1. Summary — Fundamental Architectural & Semantic Finding

Our new **Tier-2 100-Sentence Stratified Benchmark** (`SamskritLearning/tests/vakya_benchmark.mjs`: `50 dev + 50 blind holdout` across 10 real domains) revealed an honest baseline of **`72/100 (72.0%)`** (`40/50` dev, `32/50` blind holdout) on `PaniniGraph v7.3`.

A major systematic failure cluster is **unpunctuated multi-clause classical verses** where two independent finite (or verbless) clauses sit inside one half-verse with no danda between them:
1. `vidyA dadAti vinayaM vinayAt yAti pAtratAm .` (Hitopadesha Prastavika 6)
   - **Gold:** Clause 1: `dadAti -> vidyA (KARTA), vinayam (KARMA)` | Clause 2: `yAti -> vinayAt (APADANA), pAtratAm (KARMA)`
   - **`v7.3` Predicted (even WITH `used_h3_reranker: true`!):** `dadAti -> pAtratAm (KARMA)` and `yAti -> vidyA (KARTA), vinayam (KARMA), vinayAt (APADANA)` — **complete cross-wiring of Clause 1 and Clause 2!**
2. `alasasya kutaH vidyA avidyasya kutaH Danam .` (Chanakya Niti)
   - **Gold:** `vidyA -> alasasya (sambandha)` | `Danam -> avidyasya (sambandha)`
   - **`v7.3` Predicted:** dumped BOTH `alasasya` and `avidyasya` onto `vidyA`!
3. `yadi meGaH varzati tarhi sasyaM varDate .` (Blind Holdout `CX_07`)
   - **`v7.3` Predicted:** `varDate -> meGaH (KARTA)` and `varzati -> sasyam (KARMA)`!

### Root Architectural Insight
- **Within a single clause**, Sanskrit is mathematically order-invariant (`v7`'s zero-position design is a superpower!).
- **Across two independent finite clauses in an unpunctuated half-verse**, a pure bag-of-words solver throws all arguments from Clause 1 and Clause 2 into one pool. When both verbs share compatible ontology slots (`O12/O13` abstract nouns with `dA` vs `yA`), `v7` Head 1 + Head 3 currently lacks either:
  1. Strong enough lexical/semantic Yogyata (`vidyA --dA--> vinaya`, `vinaya --yA--> pAtratA`; `meGa --vfz`, `sasya --vfD`), **OR**
  2. A principled **L2 clause-boundary / multi-finite-Tinanta segmentation or soft clause-locality prior** (strictly disabled within a single clause so single-clause `0%` permutation drop remains untouched, while preventing uncoordinated independent finite verbs from stealing arguments across clause boundaries!).

---

## 2. Repro & Verbatim `tools/ssl_diff.py` Output (`v7.3`)

```bash
python3 tools/vakya_ai_bridge.py parse --revision v7.3 \
  "vidyA dadAti vinayaM vinayAt yAti pAtratAm ." -o /tmp/i3_pred.ssl
python3 tools/ssl_diff.py issues/fixtures/ISSUE-0003_gold.ssl /tmp/i3_pred.ssl --markdown
```

```markdown
### `.ssl` Diff Summary (Vakya #1)
- **Exact Match:** `FAIL`
- **Nodes:** `6/6` aligned (pred=6, Node F1=`1.0000`)
- **Edges (LAS):** `1/4` (pred=4, LAS F1=`0.2500`, UAS F1=`0.2500`)
- **Fault Layers:** `L1_MORPH_ONTOLOGY`=2, `L3_NEURAL_SEMANTICS`=3

| Layer | Code | Gold | Predicted | Diagnosis |
|---|---|---|---|---|
| `L1_MORPH_ONTOLOGY` | `MORPH_LINGA_DIFF` | `linga=f` | `linga=m` | Morph mismatch (linga) on 'vidyA' |
| `L1_MORPH_ONTOLOGY` | `MORPH_LINGA_DIFF` | `linga=m` | `linga=n` | Morph mismatch (linga) on 'vinayam' |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `k1:dadAti -[karta]-> e1:vidyA` | `k2:yAti -[karta]-> e1:vidyA` | Missing gold edge k1:dadAti -[karta]-> e1:vidyA |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `k1:dadAti -[karma]-> e2:vinayam` | `k2:yAti -[karma]-> e2:vinayam` | Missing gold edge k1:dadAti -[karma]-> e2:vinayam |
| `L3_NEURAL_SEMANTICS` | `EDGE_ATTACHMENT_OR_REL_DIFF` | `k2:yAti -[karma]-> e4:pAtratAm` | `k1:dadAti -[karma]-> e4:pAtratAm` | Missing gold edge k2:yAti -[karma]-> e4:pAtratAm |
```

---

## 3. Additional Blind Holdout L2/L3 Findings from Tier-2 Benchmark (`72/100`)

For visibility in `v7.4` planning, our blind holdout (`32/50`) also surfaced:
- **Bhave passive (`SiSunA suKaM supyate`):** `supyate` (`AKARMAKA` Bhave) emitted `KARMA` on `suKam` instead of `KRIYA_VISHESHANA`.
- **Copula `VIDHEYA_VISHESHANA` vs attributive (`devadattaH akzRA kARaH asti`, `kavizu kAlidAsaH SrezWaH asti`):** Head 2 `VISHESHANA_ATTRIBUTIVE` (`devadattaH -> kARaH`) outscored Head 1 `asti -> kARaH:VIDHEYA_VISHESHANA`.
- **Disjunction `vA` (`rAmaH vA kfzRaH vA gacCati`):** `kfzRaH` attached as `rAmaH -> visheshana` instead of second coordinated `KARTA`.
- **Duplicate-slot fallback leak (`gAyakaH maDuraM gItaM uccEH gAyati`, `rAjYaH putraH nagaraM rakzati`):** when beam fallback fires (`-4.0`), it can emit 2 `KARTA` or 2 `KARMA` edges without `ca/vA`!

---

## 4. Acceptance Criteria
- [ ] `tools/ssl_diff.py issues/fixtures/ISSUE-0003_gold.ssl <pred.ssl>` -> **Exact Match: `PASS` (`4/4` LAS F1 = `1.0000`)**.
- [ ] `alasasya kutaH vidyA avidyasya kutaH Danam` & `yadi meGaH varzati tarhi sasyaM varDate` route arguments to their own clauses cleanly.
- [ ] Single-clause free-word-order invariance (`204/204` Live Perm & `20/20` Valmiki 1.1.1) remains **100% (`0.00%` drop)**.
- [ ] Tier-2 `SamskritLearning/tests/vakya_benchmark.mjs` (`100` sentences) blind holdout improves significantly above the `64.0%` (`72/100` overall) `v7.3` baseline.

---

## 5. Comments & Iteration Log

### `[2026-12-30 15:55 IST] @usage-team`
- **Action:** `REPORTED`
- **Commit / Tag:** `PaniniGraph-70M@v7.3` | `samskrit-datagen-meta@8048aa3`
- **Notes:** Filed from new permanent Tier-2 100-sentence stratified benchmark (`SamskritLearning/tests/vakya_benchmark.mjs`). Gold fixture validated at `issues/fixtures/ISSUE-0003_gold.ssl`.
