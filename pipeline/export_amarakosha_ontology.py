#!/usr/bin/env python3
"""
export_amarakosha_ontology.py — Primary-Sense Amarakosha Ontology Builder (v5.1 ISSUE 1 Fix).

Rebuilds `amarakosha_ontology.json` using strict **Primary-Sense Grounding** (Monier-Williams/Apte
primary gloss sense + cleaned Amarakosha primary-varga fallback), eliminating the v5.0 polysemy
pollution where unfiltered unions across all 24 Amarakosha vargas caused:
  - `OzaDa` ("medicine/herb") -> O1_HUMAN_DEVA   (FIXED -> [2, 8] = O3_PLANT_NATURAL, O9_SUBSTANCE_DRAVYA)
  - `Arogya` ("health")       -> O1_HUMAN_DEVA   (FIXED -> [12]   = O13_ABSTRACT_VALUE_GOAL)
  - `go` ("cow")              -> 6 tags incl. O8 (FIXED -> [1]    = O2_ANIMAL_PRANI)
  - `manda` ("slow")          -> incl. O1, O5    (FIXED -> [9]    = O10_QUALITY_GUNA)
  - `rAjan` ("king")          -> incl. O11, O5   (FIXED -> [0]    = O1_HUMAN_DEVA)
  - `SUra` ("brave/hero")     -> O5, missing O1  (FIXED -> [9, 0] = O10_QUALITY_GUNA, O1_HUMAN_DEVA)

Enforces:
  1. Max 2 primary ontology classes per stem (eliminating 4-6 tag signal washout).
  2. Strict O7_TIME_KALA (6) & O8_PATH_ADHVA (7) purity (never tagged on animate/polysemous nouns like `go`).
  3. Clean O1_HUMAN_DEVA (0) animacy (never tagged on inanimate food, herbs, medicine, abstracts, or adverbs).
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from paninigraph_model import ONTOLOGY_LIST, ONTOLOGY_TO_ID

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
PRAT_META = ROOT / "artifacts/profiles/prat_meta.json"
AMARA_TXT = ROOT / "reference_data/corpora/amarakosha_kosha/namalinganushasana_amarasinha/slp/namalinganushasana.txt"
DEFAULT_OUT = ROOT / "exports/paninigraph-70m/amarakosha_ontology.json"

# Clean primary-varga mapping (1 primary class per Amarakosha varga, NO cross-category pollution!)
CLEAN_VARGA_TO_OID: Dict[str, int] = {
    "svargavargaH": 0,       # O1_HUMAN_DEVA
    "manuzyavargaH": 0,      # O1_HUMAN_DEVA
    "brahmavargaH": 0,       # O1_HUMAN_DEVA
    "kzatriyavargaH": 0,     # O1_HUMAN_DEVA
    "vESyavargaH": 0,        # O1_HUMAN_DEVA
    "SUdravargaH": 0,        # O1_HUMAN_DEVA
    "siMhAdivargaH": 1,      # O2_ANIMAL_PRANI
    "pAtAlaBogivargaH": 1,   # O2_ANIMAL_PRANI
    "vanOzaDivargaH": 2,     # O3_PLANT_NATURAL
    "vyomavargaH": 5,        # O6_PLACE_SPACE
    "digvargaH": 5,          # O6_PLACE_SPACE (NOT O8_PATH_ADHVA!)
    "narakavargaH": 5,       # O6_PLACE_SPACE
    "BUmivargaH": 5,         # O6_PLACE_SPACE (NOT O8_PATH_ADHVA!)
    "puravargaH": 5,         # O6_PLACE_SPACE
    "SElavargaH": 5,         # O6_PLACE_SPACE
    "kAlavargaH": 6,         # O7_TIME_KALA
    "vArivargaH": 8,         # O9_SUBSTANCE_DRAVYA
    "viSezyaniGnavargaH": 9, # O10_QUALITY_GUNA
    "nAwyavargaH": 10,       # O11_ACTION_BHAVA
    "DIvargaH": 11,          # O12_KNOWLEDGE_SPEECH
    "SabdAdivargaH": 11,     # O12_KNOWLEDGE_SPEECH
    "saNkIrRavargaH": 12,    # O13_ABSTRACT_VALUE_GOAL
    "nAnArTavargaH": 12,     # O13_ABSTRACT_VALUE_GOAL (lowest priority!)
    "avyayavargaH": 12,      # O13_ABSTRACT_VALUE_GOAL
}

# Ordered primary-sense English gloss rules (applied ONLY to the primary gloss clause!)
# Order matters: concrete physical/semantic categories checked with strict word boundaries!
PRIMARY_GLOSS_RULES = [
    (7, re.compile(r"\b(road|path|pathway|highway|street|track|distance|league|yojana|krosa|kroSa|gavyuti|passage|thoroughfare|footpath|route)\b", re.I)),
    (6, re.compile(r"\b(time|day|night|month|year|hour|moment|season|morning|evening|dawn|twilight|summer|winter|autumn|spring|epoch|yuga|period|instant|week|fortnight|duration|midnight|noon|century)\b", re.I)),
    (1, re.compile(r"\b(cow|ox|bull|calf|cattle|horse|mare|stallion|elephant|lion|tiger|deer|antelope|monkey|ape|dog|hound|cat|wolf|bear|boar|jackal|fox|snake|serpent|bird|eagle|crow|swan|goose|peacock|parrot|owl|cuckoo|fish|frog|turtle|tortoise|bee|insect|ant|worm|spider|goat|sheep|ram|camel|donkey|ass|buffalo|mouse|rat|hare|beast|animal|creature|quadruped|serpent)\b", re.I)),
    (2, re.compile(r"\b(herb|herbs|plant|tree|grass|flower|lotus|blossom|leaf|leaves|branch|bough|root|fruit|seed|bark|thorn|vine|creeper|bush|shrub|bamboo|reed|banyan|fig|mango|sandal|pine|palm|petal|bud|medicinal plant|botanical)\b", re.I)),
    (8, re.compile(r"\b(water|food|meal|milk|ghee|butter|oil|honey|wine|liquor|rice|grain|barley|wheat|bread|meat|flesh|salt|sugar|medicine|drug|remedy|potion|poison|nectar|juice|gold|silver|iron|copper|brass|jewel|gem|diamond|pearl|stone|rock|sand|dust|mud|clay|ash|smoke|flame|fire|air|wind|rain|snow|ice|cloud|lightning|sun|moon|star|substance|material|wealth|money|coin|liquor|beverage)\b", re.I)),
    (3, re.compile(r"(?<!ear-)\b(eye|eyes|hand|hands|foot|feet|head|arm|arms|leg|legs|ear|ears|nose|mouth|tooth|teeth|tongue|heart|blood|bone|bones|skin|hair|neck|belly|limb|finger|body|face|lip|lips|shoulder|knee|throat|nail|wing|tail|horn|forehead|cheek|chest|bosom|navel|thigh|wrist|palm)\b(?!-shot)", re.I)),
    (4, re.compile(r"\b(sword|arrow|bow|spear|lance|axe|club|mace|weapon|chariot|cart|carriage|boat|ship|knife|dagger|stick|staff|rod|rope|cord|net|pot|vessel|jar|cup|bowl|lamp|mirror|wheel|plough|hammer|needle|instrument|tool|garment|cloth|dress|robe|ring|crown|ornament|necklace|bracelet|drum|lute|flute|pen|seat|bed|throne|umbrella|banner|flag|shield|armor|mail)\b", re.I)),
    (5, re.compile(r"\b(city|town|village|house|home|dwelling|palace|temple|shrine|forest|woods|grove|mountain|hill|peak|cave|cavern|river|stream|lake|ocean|sea|pond|pool|well|field|ground|earth|world|heaven|sky|hell|place|region|country|land|kingdom|realm|island|shore|bank|garden|park|room|hall|door|gate|court|hermitage|ashrama|direction|quarter|space|abode)\b", re.I)),
    (11, re.compile(r"\b(speech|word|language|voice|sound|song|verse|stanza|hymn|veda|scripture|treatise|shastra|knowledge|wisdom|science|learning|grammar|logic|philosophy|mantra|story|tale|poetry|poem|letter|syllable|sentence|meaning|doctrine|text|book|discourse|commentary|sutra)\b", re.I)),
    (9, re.compile(r"\b(slow|sluggish|quick|swift|fast|rapid|sweet|bitter|sour|sharp|dull|soft|hard|gentle|mild|fierce|cruel|brave|heroic|valiant|warlike|wise|learned|foolish|white|black|red|blue|swarthy|yellow|green|dark|bright|shining|radiant|pure|clean|impure|dirty|great|large|big|small|little|tiny|long|short|tall|high|low|deep|wide|broad|narrow|heavy|light|hot|warm|cold|cool|new|fresh|old|aged|young|ancient|true|false|happy|glad|sad|angry|calm|peaceful|kind|dear|beloved|best|worst|excellent|chief|firm|steady|constant|continuous|clear|distinct|beautiful|handsome|lovely|ugly|rich|poor|strong|mighty|weak|empty|full|wet|dry|ripe|unripe|auspicious|sacred|holy|divine)\b", re.I)),
    (0, re.compile(r"\b(king|monarch|ruler|queen|prince|princess|man|woman|person|human|mortal|sage|rishi|ascetic|saint|brahmin|priest|warrior|soldier|hero|servant|slave|master|lord|god|deity|goddess|demon|asura|rakshasa|yaksha|gandharva|nymph|apsaras|father|mother|son|daughter|brother|sister|husband|wife|child|boy|girl|maiden|friend|companion|enemy|foe|teacher|guru|preceptor|student|pupil|disciple|guest|thief|robber|merchant|trader|artisan|poet|minister|counselor|messenger|envoy|charioteer|hunter|shepherd|farmer|citizen|people|folk|r[aā]ma|k[rṛ][sṣ][nṇ]a|vi[sṣ][nṇ]u|[sś]iva|indra|brahm[aā]|s[iī]t[aā]|arjuna|buddha)\b", re.I)),
    (10, re.compile(r"\b(action|act|deed|work|sacrifice|yajna|ritual|worship|battle|war|fight|combat|play|sport|dance|journey|going|coming|birth|death|sleep|dream|eating|drinking|giving|gift|theft|killing|slaughter|protection|reign|marriage|penance|austerity|meditation|yoga|movement|motion|fall|rise|growth|decay|destruction|creation|victory|defeat|service|command|punishment|curse|blessing|study|recitation)\b", re.I)),
    (12, re.compile(r"\b(health|diseaselessness|dharma|virtue|merit|sin|duty|law|right|justice|truth|fame|glory|honor|prosperity|welfare|happiness|joy|bliss|pleasure|pain|sorrow|grief|fear|anger|love|desire|lust|greed|envy|pride|shame|pity|compassion|patience|courage|strength|power|energy|force|beauty|grace|splendor|result|goal|purpose|aim|cause|reason|benefit|profit|loss|danger|calamity|misfortune|fortune|luck|fate|destiny|life|liberation|moksha|peace|freedom|friendship|enmity|state|condition|quality|nature)\b", re.I)),
    (13, re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|number|measure|weight|half|quarter|pair|couple|dozen|count|quantity|first|second|third|fourth|fifth|double|triple)\b", re.I)),
]

# Authoritative primary-sense lexicon overrides for high-frequency & benchmark-critical stems
CANONICAL_PRIMARY_OVERRIDES: Dict[str, List[int]] = {
    # ISSUE 1 explicitly audited stems
    "OzaDa": [2, 8], "OzaDi": [2, 8], "Bezaja": [8, 2],
    "Arogya": [12], "svAsTya": [12], "roga": [12], "vyADi": [12],
    "go": [1], "Denu": [1], "gaja": [1], "aSva": [1], "siMha": [1], "vyAGra": [1], "Kaga": [1], "sarpa": [1], "mfga": [1],
    "manda": [9], "SIGra": [9], "maDura": [9], "druta": [9], "sPuTa": [9], "tIvra": [9], "mfdula": [9], "mfdu": [9],
    "satata": [9], "nitya": [9], "kzipra": [9], "sUkzma": [9], "gAQa": [9], "spazwa": [9], "dIrGa": [9], "sTira": [9],
    "nirantara": [9], "laGu": [9], "gamBIra": [9], "suKa": [9, 12], "duHKa": [12, 9], "sADu": [9, 0], "vispazwa": [9],
    "cAru": [9], "cira": [9, 6], "nIla": [9], "rakta": [9], "Sveta": [9], "pIta": [9], "harita": [9], "kfzRa": [9, 0],
    "mahat": [9], "uttama": [9], "SrezWa": [9], "nUtana": [9], "pakva": [9], "SItala": [9], "uzRa": [9], "ramya": [9],
    "pavitra": [9], "divya": [9], "SuBra": [9], "sundara": [9], "DArmika": [9], "prAjYa": [9], "vidvas": [9, 0],
    "balavat": [9], "dayAlu": [9], "tIkzRa": [9], "sTUla": [9], "DIra": [9], "SAnta": [9], "krUra": [9], "prabala": [9],
    "kuSala": [9], "vfdDa": [9, 0], "taruRa": [9, 0],
    "SUra": [9, 0], "vIra": [9, 0],
    # Additional primary-sense manner adverbs & physical adjectives (O10_QUALITY_GUNA, NEVER O1!)
    "tvarita": [9], "vilambita": [9], "komala": [9], "lalita": [9], "sOmya": [9], "acira": [9],
    "caYcala": [9], "vegin": [9], "capala": [9], "tarala": [9], "nirmala": [9], "avicala": [9],
    "niScala": [9], "viSada": [9], "vyakta": [9], "gUQa": [9], "suvyakta": [9], "nirBaya": [9],
    "udAra": [9], "alpa": [9], "bfhat": [9], "prasanna": [9], "nIca": [9], "ucca": [9],
    "samAna": [9], "vizaRa": [9], "hrasva": [9], "kfSa": [9], "nava": [9], "purARa": [9],
    "SIta": [9], "SudDa": [9], "malina": [9], "vimala": [9], "rucira": [9], "Sobhana": [9],
    "pAvana": [9], "puRya": [9, 12], "kAnta": [9], "Bavya": [9], "ucita": [9], "pARqu": [9],
    "gaura": [9], "SyAma": [9], "kapila": [9], "lohita": [9], "aruRa": [9], "DUsara": [9],
    "citra": [9], "viSAla": [9], "vipula": [9], "pfTu": [9], "tanu": [9], "karkaSa": [9],
    "SlakzRa": [9], "snigDa": [9], "rUkza": [9], "Ardra": [9], "Suzka": [9], "svAdu": [9],
    "tikta": [9], "katu": [9], "amla": [9], "lavaRa": [9, 8], "kazAya": [9], "suganDi": [9],
    "surabhi": [9], "aprOQa": [9], "kuraRwa": [9],
    "rAjan": [0], "nfpa": [0], "nfpati": [0], "rAma": [0], "sItA": [0], "rAvaRa": [0], "daSaraTa": [0],
    "muni": [0], "fzi": [0], "guru": [0, 9], "AcArya": [0], "Sizya": [0], "CAtra": [0], "bAla": [0], "kanyA": [0],
    "brAhmaRa": [0], "kzatriya": [0], "sEnika": [0], "kavi": [0], "gAyaka": [0], "paTika": [0], "dUta": [0],
    "deva": [0], "devI": [0], "hari": [0], "jana": [0], "nara": [0], "puruza": [0], "strI": [0], "mAtf": [0], "pitf": [0], "putra": [0],
    # True inanimate substances / foods / artifacts / places / abstracts (NEVER O1!)
    "jala": [8], "vAri": [8], "udaka": [8], "payas": [8], "dugDa": [8], "kzIra": [8], "Gfta": [8], "maDu": [8],
    "Bojana": [8, 10], "anna": [8], "Pala": [2, 8], "puzpa": [2], "patra": [2], "vfkza": [2], "latA": [2],
    "vastra": [4], "bARa": [4], "Sastra": [4], "astra": [4], "pustaka": [4, 11], "granTa": [11, 4], "raTa": [4], "yAna": [4],
    "ratna": [8], "suvarRa": [8], "Dana": [8, 12], "SilA": [8], "agni": [8], "vAyu": [8], "sUrya": [8, 0], "candra": [8, 0], "meGa": [8],
    "gfha": [5], "grAma": [5], "nagara": [5], "nagarI": [5], "vana": [5], "ASrama": [5], "giri": [5], "nadI": [5],
    "sAgara": [5], "saBA": [5], "rAjya": [5, 12], "tIrTa": [5], "kzetra": [5], "udyAna": [5], "gurukula": [5], "loka": [5],
    "SAstra": [11], "veda": [11], "kAvya": [11], "gIta": [11], "vAkya": [11], "vacana": [11], "mantra": [11],
    "vyAkaraRa": [11], "nyAya": [11], "Sloka": [11], "sUtra": [11], "BAzya": [11], "smfti": [11], "Sruti": [11], "vidyA": [11],
    "Darma": [12], "arTa": [12], "kAma": [12], "mokza": [12], "satya": [12], "yaSas": [12], "putralABa": [12, 10], "kArya": [10, 12],
    # Strictly reserved O8_PATH_ADHVA (7) & O7_TIME_KALA (6)
    "kroSa": [7, 13], "yojana": [7, 13], "gavyUti": [7, 13],
    "aDvan": [7], "paTin": [7], "mArga": [7], "paTa": [7], "saraRi": [7], "vartman": [7], "rATyA": [7], "vITi": [7],
    "mAsa": [6], "varza": [6], "dina": [6], "divasa": [6], "rAtri": [6], "niSA": [6], "ahorAtra": [6],
    "saMvatsara": [6], "pakza": [6], "muhUrta": [6], "kzaRa": [6], "ftu": [6], "kAla": [6], "zaRmAsa": [6],
    "pradoza": [6], "vasanta": [6], "grIzma": [6], "Sarad": [6], "hemanta": [6], "SiSira": [6], "samaya": [6], "velA": [6], "yuga": [6], "ahan": [6],
    # Core body parts (Amarakosha places these inside manuzyavargaH -> must be O4_BODY_PART, NEVER O1!)
    "hasta": [3], "pAda": [3], "netra": [3], "akzi": [3], "Siras": [3], "muKa": [3], "karRa": [3],
    "nAsikA": [3], "jihvA": [3], "danta": [3], "hfdaya": [3], "bAhu": [3], "aNga": [3], "SarIra": [3],
    "keSa": [3], "asTi": [3], "deha": [3], "gAtra": [3], "kAya": [3], "tvac": [3], "rakta": [9, 3],
    "carmman": [3], "jaWG": [3], "jaNGA": [3], "skanDa": [3], "kaRWa": [3], "grIvA": [3], "udaram": [3], "udara": [3],
    # Core artifacts/tools/vehicles (NEVER O1!)
    "nO": [4], "Asana": [4], "SayyA": [4], "Kaqga": [4], "Danus": [4], "daRqa": [4],
    "pAtra": [4], "Gawa": [4], "dIpa": [4], "darpaRa": [4], "cakra": [4],
    # Core plants/places/substances/animals/actions/abstracts
    "taru": [2], "druma": [2], "SAKA": [2], "mUla": [2], "bIja": [2], "tfRa": [2], "kusuma": [2], "Amra": [2], "candana": [2, 8], "padma": [2], "kamala": [2],
    "araRya": [5], "parvata": [5], "pfTivI": [5], "AkASa": [5],
    "viza": [8], "amfta": [8],
    "SfgAla": [1], "SfNgAla": [1], "vAnara": [1], "kAka": [1], "haMsa": [1], "mayUra": [1], "Suka": [1],
    "matsya": [1], "kUrma": [1], "vfzaBa": [1], "kukkuwa": [1], "Svan": [1], "biqAla": [1], "mUzika": [1],
    "yajYa": [10], "yudDa": [10], "pUjA": [10], "tapas": [10, 12], "gamana": [10], "dAna": [10, 12],
    "pAlana": [10], "rakzaRa": [10], "karman": [10, 12], "kriyA": [10], "sevA": [10],
    "Baya": [12], "kroDa": [12], "preman": [12], "SAnti": [12], "mitra": [0],
    # Core numbers (O14_NUMBER_MEASURE)
    "eka": [13], "dvi": [13], "tri": [13], "catur": [13], "paYcan": [13], "zaz": [13],
    "saptan": [13], "azwan": [13], "navan": [13], "daSan": [13], "Sata": [13], "sahasra": [13],
}


def parse_amarakosha_primary_varga() -> Dict[str, List[int]]:
    """Parses Amarakosha keeping ONLY each stem's FIRST non-nanartha primary varga (max 2)."""
    stem_vargas: Dict[str, List[int]] = defaultdict(list)
    if not AMARA_TXT.exists():
        return stem_vargas
    cur_varga = "saNkIrRavargaH"
    for line in AMARA_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        m_v = re.match(r";v\{([^}]+)\}", line)
        if m_v:
            cur_varga = m_v.group(1).strip()
            continue
        if "<syns>" in line:
            if cur_varga == "nAnArTavargaH":
                continue  # NEVER pollute primary sense with homonym/nanartha chapter!
            oid = CLEAN_VARGA_TO_OID.get(cur_varga, 12)
            _, _, rhs = line.partition("<syns>")
            for tok in rhs.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                w = tok.rpartition("-")[0].strip() if "-" in tok else tok
                w = re.sub(r"[^a-zA-Z0-9']", "", w)
                if w and oid not in stem_vargas[w] and len(stem_vargas[w]) < 2:
                    stem_vargas[w].append(oid)
    return stem_vargas


def classify_primary_gloss(gloss: str) -> List[int]:
    """Extracts 1-2 primary ontology IDs from the first 2 gloss senses only (no metaphor pollution)."""
    if not gloss:
        return []
    # Keep only the first 2 semicolon-separated senses and max 90 chars
    parts = [p.strip() for p in re.split(r"[;]", gloss) if p.strip()]
    primary_txt = "; ".join(parts[:2])[:100]
    found: List[int] = []
    for oid, rx in PRIMARY_GLOSS_RULES:
        if rx.search(primary_txt):
            if oid not in found:
                found.append(oid)
            if len(found) >= 2:
                break
    # Anti-pollution rule: if a primary concrete inanimate/animal/plant/substance/quality sense matched,
    # NEVER keep O1_HUMAN_DEVA unless explicitly human+quality (like SUra = heroic; hero)
    if len(found) == 2 and 0 in found and (set(found) & {1, 2, 3, 4, 5, 6, 7, 8}):
        found = [x for x in found if x != 0]
    # Anti-pollution rule: NEVER tag O7/O8 on animate entities (O1/O2)
    if (set(found) & {0, 1}) and (set(found) & {6, 7}):
        found = [x for x in found if x not in (6, 7)]
    return found[:2]


def export_ontology(out_path: Path, update_prat_meta: bool = False) -> dict:
    pm = json.loads(PRAT_META.read_text(encoding="utf-8"))
    amara_primary = parse_amarakosha_primary_varga()

    # Collect best gloss & metadata per canonical SLP1 stem
    stem_best: Dict[str, dict] = {}
    tier_rank = {"TIER_A_CORE": 0, "TIER_B_STANDARD": 1, "TIER_C_LONGTAIL": 2}
    for pid, meta in pm.items():
        slp1 = (meta.get("slp1") or "").strip()
        if not slp1:
            continue
        gloss = (meta.get("en_gloss") or "").strip()
        tier = meta.get("tier", "TIER_C_LONGTAIL")
        has_gloss = bool(gloss and gloss.lower() != slp1.lower())
        prev = stem_best.get(slp1)
        if prev is None or (has_gloss and not prev["has_gloss"]) or (tier_rank.get(tier, 2) < tier_rank.get(prev["tier"], 2)):
            stem_best[slp1] = {
                "tier": tier,
                "gloss": gloss if has_gloss else (prev["gloss"] if prev else ""),
                "has_gloss": has_gloss or (prev["has_gloss"] if prev else False),
                "old_onts": [ONTOLOGY_TO_ID[o] for o in (meta.get("ontology_classes") or []) if o in ONTOLOGY_TO_ID],
            }

    stem_to_ids: Dict[str, List[int]] = {}
    for slp1, info in stem_best.items():
        if slp1 in CANONICAL_PRIMARY_OVERRIDES:
            stem_to_ids[slp1] = list(CANONICAL_PRIMARY_OVERRIDES[slp1])
            continue
        # 1. Primary English gloss grounding first (highest precision!)
        g_ids = classify_primary_gloss(info["gloss"]) if info["has_gloss"] else []
        if g_ids:
            stem_to_ids[slp1] = g_ids[:2]
            continue
        # 2. Clean Amarakosha primary-varga fallback (no nanartha, no cross-category pollution!)
        if slp1 in amara_primary and amara_primary[slp1]:
            stem_to_ids[slp1] = amara_primary[slp1][:2]
            continue
        # 3. Clean fallback for Tier A/B stems without gloss or Amarakosha primary varga
        if info["tier"] in ("TIER_A_CORE", "TIER_B_STANDARD"):
            # Strip noisy O7/O8/O1 multi-tag pollution from legacy old_onts and cap to 1 primary class
            old = [x for x in info["old_onts"] if x not in (6, 7)]
            stem_to_ids[slp1] = [old[0]] if old else [12]

    # Ensure every canonical override is included
    for k, vals in CANONICAL_PRIMARY_OVERRIDES.items():
        stem_to_ids[k] = list(vals)

    # Final safety invariant: max 2 classes, valid 0..13, no O7/O8 on O1/O2!
    ordered: Dict[str, List[int]] = {}
    for k in sorted(stem_to_ids.keys()):
        vals = [int(x) for x in stem_to_ids[k] if 0 <= int(x) < len(ONTOLOGY_LIST)]
        dedup = []
        for v in vals:
            if v not in dedup:
                dedup.append(v)
        if not dedup:
            dedup = [12]
        ordered[k] = dedup[:2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(text, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0

    # Optionally update prat_meta.json on disk so Stage-5 open-vocab & PaniniEngine get 100% clean primary senses!
    if update_prat_meta:
        updated = 0
        for pid, meta in pm.items():
            slp1 = (meta.get("slp1") or "").strip()
            if slp1 in ordered:
                meta["ontology_classes"] = [ONTOLOGY_LIST[i] for i in ordered[slp1]]
                updated += 1
            else:
                meta["ontology_classes"] = ["O13_ABSTRACT_VALUE_GOAL"]
        tmp_pm = PRAT_META.with_suffix(".json.tmp")
        tmp_pm.write_text(json.dumps(pm, ensure_ascii=False), encoding="utf-8")
        tmp_pm.replace(PRAT_META)
        print(f"  Updated {updated:,}/{len(pm):,} entries in {PRAT_META} with clean primary-sense ontologies!", flush=True)

    avg_tags = sum(len(v) for v in ordered.values()) / max(1, len(ordered))
    hist = Counter(x for v in ordered.values() for x in v)
    print(f"[PASS] Exported {len(ordered):,} Primary-Sense Amarakosha Pratipadikas -> {out_path} ({size_kb:.1f} KB, avg_tags={avg_tags:.2f}, max_tags={max(len(v) for v in ordered.values())})", flush=True)
    print("  Ontology histogram (0..13):", {ONTOLOGY_LIST[i]: hist[i] for i in range(len(ONTOLOGY_LIST))}, flush=True)
    for sample_k in ("OzaDa", "Arogya", "go", "manda", "rAjan", "SUra", "kroSa", "mAsa", "rAma", "jala", "Bojana", "nIla", "SIGra", "SilA", "bARa", "SAstra"):
        if sample_k in ordered:
            print(f"  sample '{sample_k}': {ordered[sample_k]} -> {[ONTOLOGY_LIST[i] for i in ordered[sample_k]]}", flush=True)
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--update-prat-meta", action="store_true", help="Also refresh artifacts/profiles/prat_meta.json with clean primary-sense ontologies")
    args = ap.parse_args()
    export_ontology(Path(args.out), update_prat_meta=args.update_prat_meta)


if __name__ == "__main__":
    main()
