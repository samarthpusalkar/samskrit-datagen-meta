# `ISSUE-XXXX` — Short Imperative Title

```yaml
issue_id: ISSUE-XXXX
status: OPEN            # OPEN | TRIAGED | IN_PROGRESS | VERIFIED | CLOSED | WONTFIX
severity: P1            # P0_BLOCKER | P1_HIGH | P2_MEDIUM | P3_ENHANCEMENT
created_at: YYYY-MM-DD
updated_at: YYYY-MM-DD
reporter: usage-team    # usage-team | ai-team | scholar | community
owners:                 # one or more layer owners
  - L0_TOKENIZATION     # Pre-graph sandhi split / auto-samasa collapse
  - L1_MORPH_ONTOLOGY   # Vidyut / lexicon / Amarakosha ontology
  - L2_VYAKARANA_SOLVER # Deterministic Paninian factorizer / constraint solver
  - L3_NEURAL_SEMANTICS # PaniniGraph ONNX (H1 Yogyata / H2 Samarthya / H3 Coherence / Samasa)
  - L4_RECOMPILER       # Vidyut reverse synthesis (.ssl -> Sanskrit)
sutras:
  - "SUTRA:X.X.XX"
ambiguity_codes:
  - "AMB-XX"
repro_env:
  hf_model: "CodeIsAbstract/PaniniGraph-70M"
  model_revision: "v7.2"
  backend: "onnx_int8"          # onnx_int8 | onnx_web_int8 | onnx_fp32 | pytorch
  solver_mode: "full"           # full | dag | raw
  ai_repo_commit: "<sha>"
  web_repo_commit: "<sha>"
  vidyut_version: "0.4.0"
```

---

## 1. Summary & Vakya Under Analysis

- **Input Text (Devanagari):** `...`
- **Input Text (SLP1):** `...`
- **Expected Anvaya / Meaning:** ...
- **Symptom in 1-2 sentences:** ...

---

## 2. Exact Reproducibility Steps

```bash
# Step 1: Save Gold & Predicted .ssl (or run live bridge / frontend harness)
python3 tools/vakya_ai_bridge.py parse "<slp1_or_deva_text>" \
  --revision v7.2 --backend onnx_int8 --mode dag --script slp1 --recompile -o /tmp/pred.ssl

# Step 2: Run automated .ssl diff & L0..L4 fault classifier against gold .ssl
python3 tools/ssl_diff.py /tmp/gold.ssl /tmp/pred.ssl --markdown
```

---

## 3. Human-Verified Gold Graph (`.ssl`)

> Must pass `python3 tools/vakyagraph_dsl.py validate` with **0 errors** and `tools/vakya_ai_bridge.py recompile` with **`exact=True`**.

```yaml
ssl: 1
meta:
  text: "..."
  script: slp1
nodes:
  ...
edges:
  ...
```

---

## 4. Actual System Output (`.ssl`)

```yaml
ssl: 1
...
```

---

## 5. Automated `.ssl` Diff & Layered Fault Attribution

> Paste verbatim output of `python3 tools/ssl_diff.py gold.ssl pred.ssl --markdown`.

---

## 6. Deep Root-Cause Breakdown (By Layer)

- **L0 (`TOKENIZATION / SANDHI / AUTO-SAMASA`):** ...
- **L1 (`MORPH / ONTOLOGY`):** ...
- **L2 (`VYAKARANA / SOLVER`):** ...
- **L3 (`NEURAL SEMANTICS`):** ...
- **L4 (`RECOMPILER`):** ...
- **DSL / Schema Considerations (if any):** ...

---

## 7. Proposed Fix & Acceptance Criteria

- [ ] `python3 tools/ssl_diff.py gold.ssl pred.ssl` exits `0` (`Exact Match: PASS`, `LAS F1 = 1.0000`)
- [ ] Permutation invariance holds (`0%` drop across scrambled word orders)
- [ ] Zero regression on existing locked splits / `tests/vakya_audit.mjs` / `tools/test_vakyagraph_dsl.py`
- [ ] Recompiled Sanskrit matches input (`vidyut_exact: true`)

---

## 8. Comments & Iteration Log

> Append timestamped entries below as teams investigate, propose fixes, or verify new model releases. Never delete prior entries.

### `[YYYY-MM-DD HH:MM IST] @author (team)`
- **Action:** `REPORTED | TRIAGED | FIX_PROPOSED | MODEL_TRAINED | VERIFIED | CLOSED`
- **Commit / Tag:** `<repo>@<sha>` / `v7.x`
- **Notes:** ...
