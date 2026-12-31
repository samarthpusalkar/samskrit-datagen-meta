# `ISSUE-0007` — Make the Python Reference Pipeline Reproducible Off-Server & Gate Releases on Raw-Text End-to-End Accuracy

- **Status:** `OPEN`
- **Severity:** `P0` (Reproducibility & Evaluation Validity)
- **Reported By:** Usage / Frontend Team (`SamskritLearning`)
- **Model Under Test:** `PaniniGraph v7.6` (HF `CodeIsAbstract/PaniniGraph-70M@v7.6`, repo tag `v7.6` @ `4f9abc4`) vs `v7.5.1` (`0e400c49`)
- **Environment:** macOS (Apple Silicon), Python 3.9 (miniconda), `vidyut==0.4.0`, `onnxruntime` CPU, `onnx_int8` backend, Vidyut data at `~/.cache/huggingface/hub/vidyut_data/kosha`
- **Primary Layers:** `L1_MORPH_ONTOLOGY` (bridge), evaluation methodology

---

## 1. Summary

`v7.6` passes every synthetic gate (strict AST sutra-coverage `exit 0`, `14/14` held-out sutra blocks at `99%`, `16/16` gold `.ssl`). We independently re-ran it end-to-end and found two problems that those gates cannot see:

1. **The Python reference pipeline (`tools/vakya_ai_bridge.py`) is not reproducible outside the AI training server.** Its full L1 path depends on hardcoded `/home/samarth/AIExp/samskrit-ml/...` paths and on unpublished profile files. Off-server it silently falls back to a weaker path, and when a Vidyut Kosha *is* mounted without those files, it drops every finite verb.
2. **Synthetic in-distribution gates do not predict real-text accuracy.** On our independent, commentary-verified held-out corpus (kept private so it can stay a blind test), swapping `v7.5.1` -> `v7.6` weights is flat: full-graph LAS `68.3% -> 68.3%`, exact-graph count `-1`. The `99%` held-out sutra audit uses graphs from the same generator family (`paninian_sutra_bank_v76.py`) with gold morphology, so L0/L1 errors and real-verse distribution are never exercised.

---

## 2. Exact Reproducibility Steps

```bash
cd samskrit-meta-data-rules/tools

# Case A — Kosha mounted, no server profiles  =>  every tinanta is lost
VIDYUT_KOSHA_DIR=~/.cache/huggingface/hub/vidyut_data/kosha python3 -c '
import sys, os; sys.path.insert(0, "../pipeline")
from vakya_ai_bridge import VidyutBridgeEngine
e = VidyutBridgeEngine(kosha_dir=os.environ["VIDYUT_KOSHA_DIR"])
print("server_engine:", e._server_engine is not None, "kosha:", e.kosha is not None)
for w in ["vadati", "paWati", "corayati", "kaTayati", "dattam"]:
    cs = e.get_candidates(w)
    print(w, sorted({c.get("pada_kind") for c in cs}),
          sorted({(c.get("subanta") or {}).get("pratipadika_id","") or (c.get("tinanta") or {}).get("dhatu_id","") for c in cs}))
'

# Case B — No Kosha (portable fallback, dhatu_meta from HF v7.6)  =>  wrong stems for f- / an- stems
python3 -c '
import sys, json; sys.path.insert(0, "../pipeline")
from huggingface_hub import hf_hub_download
from vakya_ai_bridge import VidyutBridgeEngine
dm = json.load(open(hf_hub_download("CodeIsAbstract/PaniniGraph-70M", "v7_dhatu_meta.json", revision="v7.6")))
e = VidyutBridgeEngine(dhatu_meta=dm)
for w in ["mAtA", "BrAtA", "rAjYA", "dattam"]:
    print(w, sorted({(c.get("subanta") or {}).get("pratipadika_id","") for c in e.get_candidates(w)}))
'
```

### Observed (verbatim)

| Case | Token | Raw Vidyut Kosha | Bridge output | Expected |
|---|---|---|---|---|
| A | `vadati` | 6 entries, 2 Tinanta (`vad` Lat 3sg) | `SUBANTA PRAT:vadati:1` only | `TINANTA` of `vad` (+ Satf `M/N.7.1` shadow) |
| A | `paWati` | 3 entries, 1 Tinanta | `SUBANTA PRAT:paWati:1` only | `TINANTA DHATU:01.0381` |
| A | `corayati` | 6 entries, 2 Tinanta (`cur` Curadi) | `SUBANTA PRAT:corayati:1` only | `TINANTA DHATU:10.0001` |
| A | `dattam` | 16 entries | `SUBANTA PRAT:datta:1` (no kridanta spec) | `kta` of `dA` (`KTA`, abhihita `KARMA`) |
| B | `mAtA` | — | `PRAT:mAtA:1`, `PRAT:mAtan:1` | `mAtf` `F.1.1` |
| B | `BrAtA` | — | `PRAT:BrAtA:1`, `PRAT:BrAtan:1` | `BrAtf` `M.1.1` |
| B | `rAjYA` | — | `PRAT:rAjYA:1`, `PRAT:rAjYan:1` | `rAjan` `M.3.1` |

Note `test_vakyagraph_dsl.py` (`15/15 OK`) still passes on this machine, so the unit tests do not cover this fallback path.

---

## 3. Root Cause

- `pipeline/panini_engine.py` hardcodes `ROOT = Path("/home/samarth/AIExp/samskrit-ml")` and loads `artifacts/profiles/{dhatu_meta,prat_meta,dhatu_lookup,prat_lookup}.json`. `prat_meta.json`, `prat_lookup.json` and `dhatu_lookup.json` are not in this repo, the HF model repo, or the HF dataset (only `prat_vocab.json` is published).
- `VidyutBridgeEngine._try_mount_kosha` mounts a Kosha from `kosha_dir` / `VIDYUT_KOSHA_DIR`, but only builds `_server_engine` if the server profile path exists. `get_candidates` "Fast path 1" needs `_server_engine`. With Kosha mounted but no server engine, the Kosha branch doesn't map `PadaEntry.Tinanta` / `PratipadikaEntry.Krdanta` into candidate dicts, so every finite verb degrades to an opaque `SUBANTA` with the surface as stem.
- The portable fallback has no Vidyut-backed reverse inflection for `-f` (`7.1.94` `anaN`, `6.4.11`) or `-an` (`6.4.134` allopa) stems, so it guesses `-an` from `-A` / `-YA` surfaces.

Consequence: anyone outside the training server who runs `VakyaAIBridge.from_pretrained(...).parse_text(...)` (the documented quick-start) gets a materially worse L1 than the one used to produce the release scorecards. They cannot reproduce the published numbers, and they can't tell model errors apart from bridge errors.

---

## 4. Independent End-to-End Measurement (`v7.5.1` vs `v7.6`, weights-only swap)

Run through the `/vakya/` production pipeline (JS L0/L1/L2 + Python `onnxruntime` sidecar for the ONNX heads). Only the ONNX/vocab revision changes between columns. The JS solver is still the `v7.5.1` mirror, so this isolates the neural-weight delta.

| Suite | `v7.5.1` | `v7.6` |
|---|---:|---:|
| Public Tier-2 stratified benchmark (`tests/vakya_benchmark.mjs`, 100 sents) | `95/100` | `95/100` |
| Private commentary-verified edge-case benchmark (25 sents) | `13/25` | `14/25` |
| Private commentary-verified gold `.ssl` corpus, raw verse input (34 graphs) — exact graphs | `17/34` | `16/34` |
| ... same, full-graph edge UAS / LAS F1 | `73.3% / 68.3%` | `74.0% / 68.3%` |
| ... same, oracle padaccheda input — exact / UAS / LAS | `18/34`, `77.4%`, `71.9%` | `17/34`, `78.1%`, `71.9%` |

The private corpus stays private so it remains a true blind test (no sentences, IDs or sources are shared here). Its failure mix, by layer, for `v7.6`: roughly half of the non-exact graphs are `L1` (morphology / Kosha lookup / kridanta recognition on real surfaces), with the rest split between `L3` (relation choice: *hetu* vs *karana*, *sampradana* vs *apadana*, *nimitta* vs plain *adhikarana*), `L2` (missing verbless-copula and imperative-coordination scoping in kavya / upanishad verses) and `L0` (sandhi). These are the same structural classes listed in `ISSUE-0006`. The synthetic `99%` doesn't carry over to real verses.

---

## 5. Requested Fixes & Acceptance Criteria (for `v7.6.1` / `v7.7`)

1. **Portable, reproducible L1 (blocking):**
   - Remove hardcoded `/home/samarth/...` paths. Read `PANINIGRAPH_PROFILE_DIR` / `VIDYUT_KOSHA_DIR` env vars or `hf_hub_download` paths.
   - Publish `prat_meta.json`, `prat_lookup.json`, `dhatu_lookup.json` (or the script that regenerates them from public Vidyut data) on HF under the release tag.
   - Make the Kosha-only branch (no server profiles) map `PadaEntry.Tinanta` and `PratipadikaEntry.Krdanta` correctly, or fail loudly. Never silently emit `SUBANTA PRAT:<surface>`.
   - **Acceptance:** on a clean machine (`pip install vidyut==0.4.0` + `hf_hub_download` only), every token in the Section 2 table yields the expected reading, and a new unit test in `tools/test_vakyagraph_dsl.py` runs the off-server path (`_server_engine is None`) on these tokens.
2. **Raw-text end-to-end ship gate (blocking for release claims):**
   - Add a release gate that runs raw sentences end-to-end (`L0+L1+L2+L3`, no gold morphology) on a human/commentary-verified held-out set that is not produced by `paninian_sutra_bank_v76.py` or any generator in `pipeline/`. Report full-graph exact %, UAS, LAS and per-layer fault counts via `tools/ssl_diff.py`.
   - Report each release as a delta against the previous tag on that set. "Synthetic `99%`" shouldn't be headlined without it.
   - **Acceptance:** the Usage team re-runs our private blind corpus on the next tag and sees a measurable LAS gain over `68.3%` (raw) / `71.9%` (oracle padaccheda), with no exact-graph regressions.
3. **Bridge parity:** document the exact environment (paths, files, versions) behind each number in `release_report.json` so any third party can reproduce it.

---

## 8. Comments & Iteration Log

### `[2026-12-31 16:10 IST] @usage-team (SamskritLearning)`
- **Action:** `REPORTED`
- **Commit / Tag:** `samskrit-meta-data-rules@4f9abc4` / `v7.6`
- **Notes:** `tools/audit_v7_sutra_training_coverage.py --strict` independently re-verified `PASS` on `v7.6` (`33/33` H1, `11/11` H2, `29/29` blocks, `0` micro-list loops, `0` contradictory supervision), and `test_vakyagraph_dsl.py` gives `15/15 OK`. Training-data coverage is now fine. The open gaps are bridge reproducibility and real-text evaluation. The frontend is being ported to the `v7.6` solver rules separately; numbers above are a weights-only swap.
