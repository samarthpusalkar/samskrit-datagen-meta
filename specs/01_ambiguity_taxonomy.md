# Spec 01: Exhaustive Paninian & Computational Sanskrit Ambiguity Taxonomy (`AMB-01` .. `AMB-56`)

This specification defines the complete, mutually-aligned catalog of ambiguities across all 8 Adhyayas of the Ashtadhyayi plus real-world Computational Sanskrit discourse hurdles. Every code here MUST match `schemas/ambiguity_registry.json` 1-to-1.

**Explicit Scope Exclusion:** Surface Sandhi splitting and compound boundary character-segmentation (NP-hard string segmentation) are handled by an upstream module. Ambiguity codes below start **after** pada segmentation (with optional compound component splits provided for `Samasta-pada`).

---

## 1. Three-Class Partition (Decides Symbolic vs Neural vs Calibrated Handling)

- **`CLASS_I_SYMBOLIC`:** Deterministically resolvable by Vidyut + Paninian rules (`INV-01..INV-24`). Zero ML capacity should be spent learning these; they exist in the registry only to verify the symbolic candidate generator never drops valid parses or violates constraints.
- **`CLASS_II_SEMANTIC`:** Grammatically legal competing analyses resolvable from sentence/local-window semantics (`Yogyata`, `Akanksha`, `Amarakosha` ontology, `Upasarga+Dhatu` frames, selectional preferences). **Primary training target of the 50-90M Neuro-Symbolic model.**
- **`CLASS_III_IRREDUCIBLE`:** Fundamentally underdetermined in an isolated sentence (`Vivaksha` choice, cross-sentence `Adhyahara`, `Shlesha`, missing Vedic `Svara`). **Must NEVER be forced to single-label argmax during training when context is absent; requires soft multi-hot targets, Top-K evaluation, or multi-sentence context / explicit `Vivaksha` dials.**

---

## 2. Undefined Semantic Primitives in Ashtadhyayi (Panini's Oracle Hooks)

Every `CLASS_II` and `CLASS_III` code below reduces to one or more of 7 extralinguistic primitives that Panini deliberately leaves undefined (*loka-siddha*, `1.2.53`):

| Primitive ID | Paninian Term | Sutra Anchor | Computational Signal Needed |
| :--- | :--- | :--- | :--- |
| `PRIM-VIV` | `Vivaksha` | `1.4.23+` | Explicit speaker framing dial (Encode) / discourse prior (Decode) |
| `PRIM-SAM` | `Samarthya` / `Sapekshatva` | `2.1.1` | Semantic fitness & external-modifier blocking for `Samasa`/`Taddhita` |
| `PRIM-ABH` | `Abhihita` / `Anabhihita` | `2.3.1` | 4-way expressor ledger (`Tin`, `Krit`, `Taddhita`, `Samasa`) |
| `PRIM-YOG` | `Yogyata` + `Akanksha` + `Sannidhi` | Nyaya/Vyakarana | Ontology compatibility (`O1..O14`) + Dhatu valency frames |
| `PRIM-KAR` | Karaka cognitive predicates | `1.4.24,32,42,49,54` | Autonomy (`svatantra`), primary desire (`ipsitatama`), beneficiary, fixed point |
| `PRIM-ONT` | `Prani/Dravya/Guna/Kriya/Jati/Kala/Desha` | `1.2.51-57`, `2.1.55`, `2.3.5` | Amarakosha + IndoWordNet ontological class vectors |
| `PRIM-PRG` | `Kartrabhipraya`, Tense distance, Mood, Register | `1.3.72`, `3.2.110-115`, `3.3.161+` | Pragmatic intent flags + multi-sentence discourse window |

---

## 3. Complete 10-Layer Taxonomy (56 Formal Ambiguity Codes)

### Layer A: Morphological Syncretism & Lexical Category (`AMB-01` .. `AMB-08`)
- `AMB-01` (`CLASS_II`, Decode): **Subanta Vibhakti/Vacana/Linga Syncretism** — identical surface form maps to multiple `(linga, vibhakti, vacana)` tuples (`phalam` n.1.1/2.1; `ramabhyam` 3/4/5.2; `nagare` n.1.2/2.2/7.1).
- `AMB-02` (`CLASS_II`, Decode): **Subanta vs Tinanta Category Collision** — `bhavati` (`bhu` Lat 3.1 vs `bhavat` f.7.1), `pashya`, `dadati` (Tinanta vs `Shatri` f.7.1).
- `AMB-03` (`CLASS_II`, Decode): **Subanta/Kridanta vs Avyaya/Upapada Collision** — `krite` (`kta` 7.1 vs "for the sake of"), `madhye`, `agre`, `puratah`, `namah`.
- `AMB-04` (`CLASS_II`, Decode): **Competing Pratipadika Stem Origins** — `apadam` (`apad` f.6.3 "of misfortunes" vs `apada` m/n.2.1 "footless"), `devah`.
- `AMB-05` (`CLASS_II`, Decode): **Dhatu Homonymy & Gana Collision** — `vid` (G2 know / G4 exist / G6 find / G7 consider), `as` (G2 be / G4 throw), `da` (give / cut).
- `AMB-06` (`CLASS_II`, Decode): **Aupadeshika vs Atideshika / Sanadi Collision** — `bhavayati` (G1 `bhu` + `Nic` vs G10 `bhu`), `namadhatu` vs primary dhatu.
- `AMB-07` (`CLASS_II`, Decode): **Anekartha Lexical Sense Ambiguity** — single stem/dhatu with divergent ontological meanings (`go` = cow/earth/speech/ray/arrow; `hari` = Vishnu/lion/monkey/sun).
- `AMB-08` (`CLASS_III`, Encode): **Variable Gender (`Linganushasana`) & Lexical Synonym Selection** — choosing surface linga/stem when `nagara`/synonyms permit multiple realizations.

### Layer B: Upasarga & Dhatu Semantic Valency (`AMB-09` .. `AMB-12`)
- `AMB-09` (`CLASS_II`, Decode/Encode): **Upasarga Meaning Shift** (`1.4.58-59`) — `harati` vs `praharati` vs `aharati` vs `viharati` vs `samharati`.
- `AMB-10` (`CLASS_II`, Decode): **Upasarga Semantic-Triggered Case Flip** (`1.4.46-48`) — `upavasati` ("dwells in" -> Karma 2nd vs "fasts in" -> Adhikarana 7th); `adhitishthati` (Adhikarana -> Karma 2nd).
- `AMB-11` (`CLASS_II`, Decode/Encode): **Sense-Driven Padi (`P/A`) Switch** (`1.3.18-71`, `1.3.66`) — `bhuj` ("protect" P vs "eat" A); `vi+ji` A; `parikri`.
- `AMB-12` (`CLASS_III`, Encode): **`Kartrabhipraya` P/A Pragmatic Choice** (`1.3.72`) — `yajate` (for self) vs `yajati` (for another) on Ubhayapadi roots.

### Layer C: Vibhakti-to-Karaka & Karaka-vs-Bhinnartha Overloading (`AMB-13` .. `AMB-26`)
- `AMB-13` (`CLASS_II`, Decode): **Prathama Role Clash** (`2.3.46`) — Abhihita-Karta vs Abhihita-Karma vs Predicate (`Vidheya`) vs Apposition vs Sambodhana.
- `AMB-14` (`CLASS_II`, Decode): **Dvitiya Role Clash** (`2.3.2, 2.3.5, 2.3.29`) — Karma vs Continuous `Kala/Adhva` (`masam adhite`) vs `Kriya-visheshana` (`madhuram gayati`) vs `Upapada` (`abhitah/vina`).
- `AMB-15` (`CLASS_II`, Decode): **Dvikarmaka Pradhana vs Gauna Karma** (`1.4.51`) — `gam dogdhi payah` (which 2nd-case noun is main Karma vs secondary Karma, and which becomes 1st in passive).
- `AMB-16` (`CLASS_II`, Decode): **Causative (`Nic`) Prayojya-Karta vs Original Karma** (`1.4.52-53`) — `devadattah yajnadattam gramam gamayati` (two 2nd-case nouns!).
- `AMB-17` (`CLASS_II`, Decode): **Tritiya Anabhihita-Karta vs Karana** (`2.3.18`) — `ramena banena ravanah hatah` (both 3rd case; animacy + tool ontology decides!).
- `AMB-18` (`CLASS_II`, Decode): **Tritiya Karaka vs Non-Karaka (`Bhinnartha`)** (`2.3.6, 19-23`) — Karana/Karta vs `Hetu` (`punyena`), `Apavarga` (`masena`), `Sahayukta` (`putrena saha`), `Angavikara` (`akshna`), `Lakshana` (`jatabhih`).
- `AMB-19` (`CLASS_II`, Decode): **Caturthi Sampradana vs Tadarthya/Purpose vs Upapada** (`2.3.13-16`) — `putralabhaya` (purpose of `kartum`) vs beneficiary of main verb vs `namah/svasti`.
- `AMB-20` (`CLASS_II`, Decode): **Panchami Apadana vs Hetu vs Comparison vs Lyablope** (`2.3.23, 25, 28, 42`) — `bhayat kampate`, `ramat shreshthah`, `prasadat prekshate`.
- `AMB-21` (`CLASS_II`, Decode): **Shashthi Karaka (`2.3.65-66`) vs Shesha (`2.3.50`)** — `apadam apahartaram` (Karma-shashthi of Kridanta) vs `rajnah putrah` (possessive/kinship Shesha).
- `AMB-22` (`CLASS_III`, Decode): **Shashthi Karta vs Karma Ambiguity on Kridanta** (`2.3.65`) — `krishnasya kritih` (alone without `2.3.66` disambiguator).
- `AMB-23` (`CLASS_II`, Decode): **Shesha-Shashthi Subtype & Nirdharana/Anadara** (`2.3.38, 41, 50`) — possession vs part-whole vs kinship vs material vs `kavinam kalidasah` vs `rudatah pravrajit`.
- `AMB-24` (`CLASS_II`, Decode): **Saptami Adhikarana vs Sati-Saptami (`2.3.37`) vs Nimitta vs Nirdharana** — `samprapte kale` vs `nagare` (aupashleshika/vaishayika/abhivyapaka) vs `carmani dvipinam hanti`.
- `AMB-25` (`CLASS_II`, Decode): **Karmani vs Bhave Voice Ambiguity** (`3.1.67`, `3.4.69`) — `yak + Atmanepada + 3.1` (`kriyate`, `drishyate`, optionally transitive roots) when Karma is absent or implicit.
- `AMB-26` (`CLASS_III`, Encode): **Vivaksha Case-Framing & Optional Case Rules** (`2.3.71`, `1.4.23+`) — `maya kartavyam` vs `mama kartavyam`; `asinA chinatti` vs `asih chinatti`; `vrikshat` vs `vrikshasya`.

### Layer D: Kridanta & Multi-Kriya Graph Structure (`AMB-27` .. `AMB-34`)
- `AMB-27` (`CLASS_II`, Decode): **Multi-Kriya Attachment Scope** — which Kriya (primary Tinanta vs `Tumun`/`Ktva`/`Shatri`/`Kta`/`Trin`) owns a given Karaka or Purpose/Time modifier (`dasharathah putralabhaya ishtim kartum rshin ahutavan`).
- `AMB-28` (`CLASS_II`, Decode): **Shared-Entity DAG Bridging (`Samanadhikarana`)** — one entity node serves as Karma of main Kriya AND Abhihita-Karta/Karma of a Kridanta (`shriramam` <-> `namami` & `apahartaram`).
- `AMB-29` (`CLASS_II`, Decode): **Kridanta Internal Abhihita Polysemy** (`3.3.18, 94, 121`, `3.4.70-72`) — `Kta` (Karma/Bhava/Karta), `Lyut` (Bhava/Karana/Adhikarana), `Ghan` (Bhava/Karma/Karana/Adhikarana), `Ktin`.
- `AMB-30` (`CLASS_II`, Decode): **Live Action Kridanta vs Lexicalized Noun (`Rudha/Yogarudha`)** — `data` (opens a Kriya subgraph taking `sampadam`) vs `ratha`/`pankaja`/`nayana` (closed noun entity).
- `AMB-31` (`CLASS_II`, Decode): **Ktva/Lyap Implicit Karta Binding Across Voice** (`3.4.21`) — binding `hatva` to 3rd-case `ramena` (NOT 1st-case `sita`) in `ramena ravanam hatva sita aniyate`.
- `AMB-32` (`CLASS_II`, Decode): **Multiple Sati-Saptami Participles Sharing One Subject** (`2.3.37`) — `samprapte sannihite kale`.
- `AMB-33` (`CLASS_III`, Encode): **Primary Kriya Focus & Subordination Packaging** — choosing which action becomes Tinanta vs `Ktva`/`Tumun`/`Shatri`/`Kta`/`Sati-Saptami`.
- `AMB-34` (`CLASS_III`, Encode): **Overlapping Kridanta Suffix Selection** — choosing `Trin` vs `Nvul` vs `Ac`, `Tavyat` vs `Aniyar` vs `Yat`, `Kta` vs `Ktavatu`.

### Layer E: Visheshana, Samanadhikarana & Predication (`AMB-35` .. `AMB-38`)
- `AMB-35` (`CLASS_II`, Decode): **Head (`Visheshya`) vs Modifier (`Visheshana`) Symmetry** — same case/linga/vacana (`nilam utpalam`); resolved by `Guna -> Dravya/Jati` ontology.
- `AMB-36` (`CLASS_II`, Decode): **Attributive Visheshana vs Predicative (`Vidheya`) vs Coordination (`ca`-elision)** — `ramah sundarah asti` & `ramam rajanam akarot` vs `sundarah ramah`.
- `AMB-37` (`CLASS_II`, Decode): **Nitya-Linga & Number-Mismatch Samanadhikarana** (`1.2.51-57`) — `vedah pramanam`, `sah me darah`, `apah`.
- `AMB-38` (`CLASS_II`, Decode): **Kriya-Visheshana (Frozen n.2.1) vs Neuter Karma** — `shighram gacchati` vs `phalam khadati`.

### Layer F: Samasa / Samasta-pada (`AMB-39` .. `AMB-45`)
*(Assumes compound component stems are provided by upstream segmenter.)*
- `AMB-39` (`CLASS_II`, Decode): **Samasa Macro-Class Collision** — `Karmadharaya` vs `Bahuvrihi` (`pitambarah`), `Dvigu` vs `Bahuvrihi` (`panchagavam`), `Tatpurusha` vs `Bahuvrihi`.
- `AMB-40` (`CLASS_II`, Decode): **Erased Tatpurusha Internal Vibhakti (`2.1.24 - 2.2.22`)** — 2nd vs 3rd vs 4th vs 5th vs 6th vs 7th (`devadattah` 3rd vs 4th; `yupadaru` 4th; `corabhayam` 5th; `putralabha` 6th).
- `AMB-41` (`CLASS_II`, Decode): **Bahuvrihi Hidden External-Referent Case (`2.2.24`)** — 2nd (`praptodakah`) through 7th (`virapurushah`).
- `AMB-42` (`CLASS_II`, Decode): **Multi-Member Binary Bracketing (Catalan Ambiguity)** — `[maha+raja]+putra` vs `maha+[raja+putra]`.
- `AMB-43` (`CLASS_II`, Decode): **Upapada-Samasa (`2.2.19`) & Madhyamapadalopi Hidden Predicate** — `kumbhakarah`, `shakaparthivah`.
- `AMB-44` (`CLASS_II`, Decode): **Avyayibhava 16 Senses (`2.1.6`) & Dvandva/Ekashesa (`2.2.29`, `1.2.64`)** — `Itaretara` vs `Samahara` vs `Ekashesa` (`pitarau`).
- `AMB-45` (`CLASS_III`, Encode): **Vigraha (Analytic) vs Samasa (Compressed) `Vritti` Choice** (`2.1.11`, respecting `Samarthya` / `Sapekshatva` `2.1.1`).

### Layer G: Taddhitanta & Sanadi Graph Compression (`AMB-46` .. `AMB-49`)
- `AMB-46` (`CLASS_II`, Decode): **Taddhita Suffix Polysemy & Shaisika (`4.1.76 - 5.4.160`)** — `vaidika`, `parthiva`, `dasharathih` vs `gargyah`, `aN/thak/yat/matup`.
- `AMB-47` (`CLASS_II`, Decode): **Abhihita by Taddhita (`2.3.1`)** — `shatyah` absorbing 3rd-case price karaka.
- `AMB-48` (`CLASS_II`, Decode): **Sanadi Graph Compression (`Nic/San/Yan/Namadhatu`)** (`3.1.5-32`) — unpacking `cikirsati` -> `kartum icchati`, `putriyati` -> `putram icchati`.
- `AMB-49` (`CLASS_III`, Encode): **Analytic Phrase vs Taddhita / Sanadi Compression Choice**.

### Layer H: Discourse, Ellipsis, Scope, Poetry & Register (`AMB-50` .. `AMB-56`)
- `AMB-50` (`CLASS_II`, Decode): **Negation & Particle Scope (`na`, `ma`, `eva`, `api`, `ca`, `va`)** — *Prasajya-pratishedha* (verb negation) vs *Paryudasa* (term negation); `eva` focus target; `ca` noun vs clause coordination.
- `AMB-51` (`CLASS_II`, Decode): **Quotation / `iti` Boundary & Citation Nodes** — `"dukrin karane"`, nested direct speech vs causal `iti` ("thinking that").
- `AMB-52` (`CLASS_II`, Decode): **Metrical Hyperbaton (`Shloka` / `Anvaya` Scrambling)** — non-projective long-distance dependencies across padas 1-4.
- `AMB-53` (`CLASS_III`, Decode): **Ellipsis (`Adhyahara`) & Zero-Anaphora** — dropped `asti`, dropped subject/object pronoun, cross-sentence antecedent resolution (`sah/tat/yah/sva`).
- `AMB-54` (`CLASS_III`, Decode): **Figurative `Lakshana` vs Literal `Abhidha` & Poetic `Shlesha`** — `gangayam ghoshah`; intentional dual parses.
- `AMB-55` (`CLASS_II`, Decode): **Non-Paninian Epic (`Arsha`) & Shastra Register Deviations** — epic P/A/lakara relaxations; nominalized Shastra syntax.
- `AMB-56` (`CLASS_III`, Encode/Decode): **Lakara Pragmatic Nuance & Lost Vedic `Svara`** (`3.2.110-115`, `3.3.161+`) — `Lit` vs `Lan` vs `Lun`; `Lot` vs `Vidhilin`; accent-dependent `indra-shatruh`.
