# 07 — Sanskrit Specific Language (`.ssl` / `ssl: 1`, alias `vkg: 1`) Cross-Repo Specification

**Status:** Active (v1)  
**Canonical File Extension:** `.ssl` (**S**anskrit **S**pecific **L**anguage; legacy `.vkg` / `.yaml` also accepted)  
**Reference Implementations (100% Schema Parity):**
- **Python (AI / Data / Eval Pipeline):** `tools/vakyagraph_dsl.py` + `tools/vakya_ai_bridge.py`
- **JavaScript (Web Studio `/vakya/`):** `SamskritLearning/vakya/dsl.js`

---

## 1. Architectural Principle — Pure Semantic Interlingua (*Artha* vs. *Shabda*)

`.ssl` (**Sanskrit Specific Language**) is a **pure semantic graph representation (*Artha* / Karaka IR)** — strictly decoupled from surface morphological realization (*Shabda*):

```text
  Source Text (Sanskrit / Other)
         │   [Parser / Decoder: Vidyut + PaniniGraph v7]
         ▼
  ┌───────────────────────────────────────────────────────────┐
  │   Canonical .ssl  (PURE SEMANTIC INTERLINGUA — Artha)     │
  │   • Meaning-bearing nodes: dhatu/concept, prefix, sanadi, │
  │     voice/focus (manifest), tense/mood (lakara),          │
  │     stem/concept, linga, vacana, virtual (epistemic mode) │
  │   • Semantic edges: karaka, sub-role, sambandha,          │
  │     visheshana, purvakala, prayojana, bhavalakshana, ext  │
  │   • NO surface strings, NO case endings (vibhakti),       │
  │     NO redundant verb agreement copies, NO word order     │
  └───────────────────────────────────────────────────────────┘
         │                                     │
         ▼                                     ▼
  [Paninian Realizer (Vidyut)]     [Any Target-Language Realizer]
  Karaka -> Vibhakti (2.3.x)       Different case, postposition,
  Agreement (1.4.105, 2.3.46)      or word-order rules — SAME .ssl
```

**Why this separation is mandatory:**
1. **No Redundant Grammar Cheats:** Surface word forms (`surface:`) and case endings (`vibhakti:`) are **outputs of a Paninian realizer (Vidyut)**, NOT semantic primitives. Putting `vibhakti: 2` on a `karma` entity leaks realized morphology into the meaning layer and creates contradictions if a realizer switches voice (`tin_kartari` -> `tin_karmani`) or targets another language!
2. **Cross-Language Transposability:** A canonical `.ssl` graph contains **all** semantic information needed to synthesize the sentence via Panini/Vidyut **or** transpose it into any target language with completely different grammatical rules (English word order + prepositions, Hindi/Marathi postpositions, etc.).
3. **Two Explicit Modes of `.ssl`:**
   - **Canonical Pure Semantic `.ssl` (Default in `/vakya/` export & `fmt --semantic`):** Omits `surface`, `vibhakti`, `text`, and redundant verb `purusha`/`vacana` (keeping `purusha`/`vacana` on a verb ONLY when the Abhihita entity is unexpressed/pro-drop).
   - **Observed Parse Snapshot `.ssl` (`includeObserved: true`):** Optionally retains observed `surface`, `vibhakti`, and `meta.text` **strictly as evaluation/debugging annotations** for `tools/ssl_diff.py` and `issues/ISSUE-XXXX` — realizers MUST still derive forms from semantics rather than trusting `surface`.

---

## 2. Syntax Overview

### Canonical Pure Semantic `.ssl` (Zero `surface` / Zero `vibhakti` — Vidyut or any target realizer compiles it)

```yaml
# Single or multi-vakya stream (separate multiple sentences with `---`)
ssl: 1
meta:
  script: slp1               # deva (default) | slp1
  krtya_karta_vib: 3         # 3 (default Tritiya) | 6 (Shashthi 2.3.71)
  tags: [multi_kriya, shared_karta]

nodes:
  k1: kriya.primary { dhatu: "01.0381", root: "paWa~", manifest: tin_kartari, lakara: Lat }
  k2: kriya.sub { dhatu: "08.0010", root: "qukfY", manifest: sub_ktva }
  e1: entity { stem: "bAlaka", linga: m, vacana: sg }
    meta: { gloss: "boy", ontology: [HUMAN] }
  e2: entity { stem: "Bojana", linga: n, vacana: sg }
  e3: entity { stem: "pAWa", linga: m, vacana: sg }

edges:
  - k1 -[karta @abhihita @verified]-> e1
  - k1 -[karma]-> e3 { src: ai }
  - k1 -[purvakala]-> k2
  - k2 -[karta @shared]-> e1
  - k2 -[karma]-> e2 { src: ai }
```

*(In **Observed Parse Snapshot** mode for `ssl_diff.py` / `issues/`, nodes may also carry optional observed `surface:` and `vibhakti:` fields to verify realizer output against an original text.)*

- **Node declarations** support compact semi-proto inline maps (`id: kind { k: v }`) with optional indented YAML child lines (e.g. `meta:` blocks), OR full YAML block form (`kind:` indented under `id:`).
- **Edge declarations** use typed arrow syntax `src -[relation @flag1 @flag2]-> tgt { props }` (inline flags: `@abhihita`, `@shared`, `@verified`), or inline map form `- { from: k1, to: e1, rel: karta }`.
- **Multi-Vakya documents** are separated by `---` on its own line.

---

## 3. Restricted Node Types (Nature & Property Composure)

Every node MUST declare one of 5 linguistically restricted `kind` values. Properties outside a kind's allowed set are **hard schema errors**:

| Node `kind` | Linguistic Nature | Required (at least one) | Allowed Properties | Key Restrictions |
|---|---|---|---|---|
| `kriya.primary` | Main clause verb or independent krdanta | `dhatu` \| `root` \| `virtual` | `dhatu`, `root`, `manifest`, `lakara`, `prefix`, `sanadi`, `pada`, `purusha`, `vacana`, `virtual`, `surface`, `norm`, `pos`, `meta` | Max 1 per vakya; forbids `stem`, `linga`, `vibhakti`, `sub_*`/`vish_*` manifests |
| `kriya.sub` | Subordinate action (`ktva`/`lyap`/`tumun`/Sati-Saptami/`iti`-clause) | `dhatu` \| `root` \| `virtual` | `dhatu`, `root`, `manifest`, `lakara`, `prefix`, `sanadi`, `pada`, `purusha`, `vacana`, `clause`, `virtual`, `surface`, `norm`, `pos`, `meta` | Conditionally **forbids** `purusha` & `lakara` when `manifest` is non-tinanta (`sub_ktva`, `sub_lyap`, `sub_tumun`, `sati_*`) |
| `kriya.visheshana` | Participial qualifier governing its own karakas (`shatr`/`shanach`/`trch`/`nvul`/`kta`) | `dhatu` \| `root` | `dhatu`, `root`, `manifest`, `prefix`, `sanadi`, `surface`, `norm`, `pos`, `meta` | Forbids `lakara`, `purusha`, `pada`, `stem`, `linga`, `vibhakti` |
| `entity` | Subanta nominal / pronoun (supports typed `virtual` Adhyahara) | `stem` \| `surface` \| `virtual` | `stem`, `linga`, `vacana`, `vibhakti`, `quoted`, `override`, `virtual`, `surface`, `norm`, `pos`, `meta` | Forbids `dhatu`, `root`, `manifest`, `lakara`, `prefix`, `sanadi`, `purusha` |
| `avyaya` | Indeclinable particle / adverb | `surface` \| `norm` | `surface`, `norm`, `gloss`, `pos`, `meta` | Strictly indeclinable: forbids `dhatu`, `stem`, `linga`, `vacana`, `vibhakti`, `purusha` |

**Value Domains:**
- `linga`: `m | f | n | t`
- `vacana`: `sg | du | pl` (also accepts `1 | 2 | 3`, `eka | dvi | bahu`)
- `purusha`: `prathama | madhyama | uttama` (also accepts `3p | 2p | 1p`)
- `vibhakti`: integer `1..8` (1=Prathama .. 8=Sambodhana)
- `lakara`: `Lat | Lit | Lut | Lrt | Lot | Lan | VidhiLin | AshirLin | Lun | Lrn | Let`
- `virtual` (unexpressed / Adhyahara Shastric epistemic mode — allowed on `kriya.primary`, `kriya.sub`, `entity`; English aliases `grammatical`/`inferred`/`discourse`/`vivaksha`/`ambiguous` also accepted & normalized):
  - `true` (shorthand)
  - `nitya_adhyahara` — syntax-forced expectancy (*Nitya-Adhyahara*, e.g. verbless `[asti]`, `1.4.105` `[aham]`/`[tvam]`)
  - `arthapatti` — reader/commentator-postulated implied *visheshya* (*Arthapatti*, e.g. `[janAnAm]` for `vAgvidAm`)
  - `anushanga` — carried over from adjacent sentence/verse in the same *prakarana* (*Anushanga*, e.g. `[praSnam]` from Valmiki 1.1.2–5)
  - `avivakshita` — speaker-known but intentionally unexpressed in surface words (*Avivakshita*, e.g. passive agent `[janena]`)
  - `sandigdha` — genuinely underspecified / multiple competing fillers (*Sandigdha*; optional `meta: { candidates: [...] }`)
- **Edge `sub:` (optional Paninian sub-type restricted by parent relation):**
  - `sambandha`: `nirdharana` (`2.3.41`), `sva_svami` (`2.3.50`), `janya_janaka`, `avayava_avayavi`, `anadara` (`2.3.38`), `shesha`, `karyakarana`
  - `karma`: `ipsitatama`, `pradhana`, `gauna` (`1.4.51`), `prayojya` (`1.4.52`), `vidheya`, `akathita`
  - `karta`: `svatantra`, `prayojaka` (`1.4.55`)
  - `karana`: `sadhakatama`, `angavikara` (`2.3.20`), `itthambhuta_lakshana` (`2.3.21`)
  - `adhikarana`: `aupashleshika`, `vaishayika`, `abhivyapaka`, `kala_adhva` (`2.3.5`), `nirdharana` (`2.3.41`)
  - `visheshana`: `bhedaka`, `vidheya`, `samana_adhikarana`
  - `upapada`: `sahayukta` (`2.3.19`), `vibhakti`
- `pos`: `[x, y]` numeric pair

---

## 4. Typed Edge Grammar & Extensibility

Built-in relations enforce `(source.kind -> target.kind)` endpoint types (self-loops are always forbidden):

| Relation(s) | Allowed Sources | Allowed Targets | v7 AI Label Mapping |
|---|---|---|---|
| `karta`, `karana`, `sampradana`, `apadana`, `adhikarana`, `hetu`, `kriyavisheshana`, `sambodhana` | `kriya.*` | `entity`, `avyaya` | `KARTA`, `KARANA`, `SAMPRADANA`, `APADANA`, `ADHIKARANA`, `HETU`, `KRIYA_VISHESHANA`, `SAMBODHANA` |
| `karma` | `kriya.*` | `entity`, `avyaya`, `kriya.sub` | `KARMA`, `PRADHANA_KARMA`, `GAUNA_KARMA` |
| `purvakala`, `bhavalakshana` | `kriya.primary`, `kriya.sub` | `kriya.sub` | `PURVAKALA`, `SATI_SAPTAMI` |
| `prayojana` | `kriya.primary`, `kriya.sub` | `kriya.sub`, `entity` | `PRAYOJANA`, `TADARTHYA` |
| `samanadhikarana` | `kriya.visheshana` | `entity` | `SAMANADHIKARANA` |
| `sambandha`, `visheshana` | `entity`, `kriya.*` | `entity` | `SAMBANDHA`, `VISHESHANA` |
| `upapada` | `kriya.*`, `entity`, `avyaya` | `entity`, `avyaya` | `UPAPADA_VIBHAKTI`, `SAHAYUKTA` |
| `avyaya` | `kriya.*`, `entity` | `avyaya` | `AVYAYA`, `PARTICLE`, `NEGATION` |
| `ext:<slug>` (e.g. `ext:samuccaya`, `ext:pratiyogi`) | any node | any node | `<SLUG>` (custom grammar extension) |

---

## 5. Python API & CLI Usage

```python
from tools.vakyagraph_dsl import (
    validate_vkg, dump_vkg,
    from_v7_prediction, from_vakya_sample, to_v7_record,
)

# 1. Export a PaniniGraphV7Runner prediction to .vkg
doc = from_v7_prediction(rec, pred, ai_model="PaniniGraph-v7.2")
vkg_text = dump_vkg(doc)

# 2. Validate and load a .vkg golden test file into v7 records
res = validate_vkg(open("golden.vkg").read())
assert res.ok, res.errors
v7_records = [to_v7_record(d) for d in res.docs]
```

```bash
# Validate .vkg files in CI
python3 tools/vakyagraph_dsl.py validate path/to/file.vkg

# Format / canonicalize
python3 tools/vakyagraph_dsl.py fmt path/to/file.vkg

# Convert AI JSONL <-> .vkg
python3 tools/vakyagraph_dsl.py from-jsonl data/eval.jsonl --limit 20 -o sample.vkg
python3 tools/vakyagraph_dsl.py to-jsonl sample.vkg -o sample.jsonl
```

---

## 6. Full Python Vidyut + Multi-Model AI Bridge (`tools/vakya_ai_bridge.py`)

For end-to-end communication (`Raw Sanskrit Text <-> Python Vidyut + PaniniGraph v7.2 (+ optional v6.0 Samasa ONNX) <-> vkg/1 DSL`), use `tools/vakya_ai_bridge.py`:

```python
from tools.vakya_ai_bridge import VakyaAIBridge

bridge = VakyaAIBridge.from_pretrained(
    v7_revision="v7.2",
    backend="onnx_int8",
    enable_v6_samasa=False,  # set True to also enrich compounds with v6.0 Samasa ONNX
)

# Forward: Raw Sanskrit (Devanagari / SLP1 / IAST) -> Vidyut -> PaniniGraph v7.2 (DAG) -> validated .vkg
res = bridge.parse_text("rAmaH vanaM gatvA rAvaRaM hatvA sItAm Anayati .", mode="dag", script="slp1", recompile_check=True)
assert res.validation.ok
print(res.vkg_text)

# Direct adapter for eval scripts that already have (rec, pred):
vkg = bridge.prediction_to_vkg(rec, pred, script="slp1")

# Reverse: Any .vkg (from /vakya/ Web Studio, human author, or AI) -> Rust Python Vidyut Recompiler
val, recompiled = bridge.recompile_vkg(res.vkg_text, script="deva")
print(recompiled[0]["sentence"], recompiled[0]["validation"]["is_exact"])
```

```bash
# CLI: Text -> Vidyut + PaniniGraph v7.2 -> .vkg (paste directly into /vakya/ Graph DSL Studio!)
python3 tools/vakya_ai_bridge.py parse "रामः वनं गत्वा रावणं हत्वा सीताम् आनयति ।" --mode dag --recompile -o out.vkg

# CLI: Reverse synthesize & trace any .ssl via Rust Python Vidyut
python3 tools/vakya_ai_bridge.py recompile out.ssl --trace
```

---

## 7. `.ssl`-Driven Issue Reporting & Automated Fault Attribution (`tools/ssl_diff.py` + `issues/`)

Use `tools/ssl_diff.py` to compare any human-verified `gold.ssl` against a predicted `pred.ssl` (aligning nodes by Paninian surface/dhatu, independent of node IDs) and classify every mismatch into **`L0_TOKENIZATION`**, **`L1_MORPH_ONTOLOGY`**, **`L2_VYAKARANA_SOLVER`**, **`L3_NEURAL_SEMANTICS`**, or **`L4_RECOMPILER`**:

```bash
python3 tools/ssl_diff.py gold.ssl pred.ssl --markdown
```

File reproducible cross-team issues under [`issues/`](../issues/README.md) using [`issues/ISSUE_TEMPLATE.md`](../issues/ISSUE_TEMPLATE.md) (see [`ISSUE-0001`](../issues/ISSUE-0001_valmiki_1_1_samasa_collapse_and_visheshana_chaining.md) for the inaugural example).


