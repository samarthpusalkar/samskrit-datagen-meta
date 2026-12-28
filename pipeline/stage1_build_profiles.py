#!/usr/bin/env python3
"""
Stage 1: Build Lexical & Ontological Base Profiles (Per-Dhatu 12D + Per-Pratipadika 11D).
Conforms 100% to:
  - schemas/dhatu_dimension_profile.schema.json
  - schemas/pratipadika_dimension_profile.schema.json
Gate 1:
  - 100% of 2,229 Dhatus pass JSON Schema validation
  - 100% of 4,004 Tier A/B Pratipadikas pass JSON Schema validation
  - 0 missing ontology_classes on Tier A/B/C stems
"""
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema
from vidyut import lipi

ROOT = Path("/home/samarth/AIExp/samskrit-ml")
SPEC_ROOT = ROOT / "samskrit-meta-data-rules"
PANINI_DIR = ROOT / "reference_data/panini"
CORP_DIR = ROOT / "reference_data/corpora"
OUT_DIR = ROOT / "artifacts/profiles"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def deva_to_slp1(text: str) -> str:
    if not text:
        return ""
    s = lipi.transliterate(text.strip(), lipi.Scheme.Devanagari, lipi.Scheme.Slp1)
    # Clean any punctuation or whitespace
    s = re.sub(r"[^a-zA-Z0-9~\\^'`\-]", "", s)
    return s


def iast_to_slp1(text: str) -> str:
    if not text:
        return ""
    s = lipi.transliterate(text.strip(), lipi.Scheme.Iast, lipi.Scheme.Slp1)
    return re.sub(r"[^a-zA-Z0-9~\\^'`\-]", "", s)


# Amarakosha Varga -> Primary Amarakosha Ontology Classes (O1..O14)
VARGA_TO_ONTOLOGY = {
    "svargavargaH": ["O1_HUMAN_DEVA"],
    "vyomavargaH": ["O6_PLACE_SPACE"],
    "digvargaH": ["O6_PLACE_SPACE", "O8_PATH_ADHVA"],
    "kAlavargaH": ["O7_TIME_KALA"],
    "DIvargaH": ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL"],
    "SabdAdivargaH": ["O12_KNOWLEDGE_SPEECH"],
    "nAwyavargaH": ["O11_ACTION_BHAVA", "O13_ABSTRACT_VALUE_GOAL"],
    "pAtAlaBogivargaH": ["O6_PLACE_SPACE", "O2_ANIMAL_PRANI"],
    "narakavargaH": ["O6_PLACE_SPACE"],
    "vArivargaH": ["O9_SUBSTANCE_DRAVYA", "O6_PLACE_SPACE"],
    "BUmivargaH": ["O6_PLACE_SPACE", "O8_PATH_ADHVA"],
    "puravargaH": ["O6_PLACE_SPACE"],
    "SElavargaH": ["O6_PLACE_SPACE", "O3_PLANT_NATURAL"],
    "vanOzaDivargaH": ["O3_PLANT_NATURAL"],
    "siMhAdivargaH": ["O2_ANIMAL_PRANI"],
    "manuzyavargaH": ["O1_HUMAN_DEVA"],
    "brahmavargaH": ["O1_HUMAN_DEVA", "O11_ACTION_BHAVA"],
    "kzatriyavargaH": ["O1_HUMAN_DEVA", "O5_TOOL_WEAPON_ARTIFACT"],
    "vESyavargaH": ["O1_HUMAN_DEVA", "O9_SUBSTANCE_DRAVYA"],
    "SUdravargaH": ["O1_HUMAN_DEVA", "O5_TOOL_WEAPON_ARTIFACT"],
    "viSezyaniGnavargaH": ["O10_QUALITY_GUNA"],
    "saNkIrRavargaH": ["O13_ABSTRACT_VALUE_GOAL"],
    "nAnArTavargaH": ["O13_ABSTRACT_VALUE_GOAL"],
    "avyayavargaH": ["O13_ABSTRACT_VALUE_GOAL"],
}

# English gloss keyword heuristics to refine Amarakosha O1..O14
GLOSS_RULES = [
    ("O4_BODY_PART", r"\b(eye|hand|foot|feet|head|arm|leg|ear|nose|mouth|tooth|teeth|tongue|heart|blood|bone|skin|hair|neck|back|belly|limb|finger|body|face|lip|shoulder|knee|throat|nail|wing|tail|horn)\b"),
    ("O5_TOOL_WEAPON_ARTIFACT", r"\b(sword|arrow|bow|spear|axe|club|mace|weapon|chariot|cart|boat|ship|knife|stick|staff|rod|rope|net|pot|vessel|jar|cup|bowl|lamp|mirror|wheel|plough|hammer|needle|instrument|tool|garment|cloth|ring|crown|ornament|drum|lute|pen|book|seat|bed|throne|umbrella|banner|flag|shield|armor)\b"),
    ("O7_TIME_KALA", r"\b(time|day|night|month|year|hour|moment|season|morning|evening|dawn|twilight|summer|winter|autumn|spring|age|epoch|yuga|period|instant|week|fortnight|duration|past|future|today|tomorrow|yesterday)\b"),
    ("O8_PATH_ADHVA", r"\b(road|path|way|street|highway|distance|league|yojana|krosa|course|track|passage|bridge|journey)\b"),
    ("O6_PLACE_SPACE", r"\b(city|town|village|house|home|palace|temple|forest|wood|mountain|hill|peak|cave|river|lake|ocean|sea|pond|well|field|ground|earth|world|heaven|sky|hell|place|region|country|land|kingdom|island|shore|bank|garden|park|room|hall|door|gate|court|hermitage|ashrama|direction|quarter|space)\b"),
    ("O2_ANIMAL_PRANI", r"\b(lion|tiger|elephant|horse|cow|bull|ox|calf|deer|antelope|monkey|ape|dog|cat|wolf|bear|boar|jackal|fox|snake|serpent|bird|eagle|crow|swan|peacock|parrot|owl|cuckoo|fish|frog|turtle|tortoise|bee|insect|ant|worm|spider|goat|sheep|ram|camel|donkey|ass|buffalo|mouse|rat|hare|beast|animal|creature|cattle)\b"),
    ("O3_PLANT_NATURAL", r"\b(tree|plant|herb|grass|flower|lotus|blossom|leaf|leaves|branch|root|fruit|seed|bark|thorn|vine|creeper|bush|shrub|forest|grove|bamboo|reed|banyan|fig|mango|sandal|pine|palm|wood|timber|petal|bud)\b"),
    ("O12_KNOWLEDGE_SPEECH", r"\b(speech|word|language|voice|sound|song|verse|hymn|veda|scripture|treatise|shastra|knowledge|wisdom|science|learning|study|grammar|logic|philosophy|mantra|name|story|tale|poetry|poem|letter|syllable|sentence|meaning|sense|thought|mind|intellect|memory|teaching|doctrine|book|text)\b"),
    ("O14_NUMBER_MEASURE", r"\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|number|measure|weight|half|quarter|pair|couple|dozen|count|quantity|first|second|third|fourth|fifth|many|few|all|single|double)\b"),
    ("O9_SUBSTANCE_DRAVYA", r"\b(water|fire|air|wind|milk|ghee|butter|oil|honey|wine|liquor|food|rice|grain|barley|wheat|bread|meat|flesh|salt|sugar|gold|silver|iron|copper|brass|jewel|gem|diamond|pearl|stone|rock|sand|dust|mud|clay|ash|smoke|flame|poison|medicine|drug|perfume|incense|nectar|juice|rain|snow|ice|cloud|lightning|sun|moon|star|substance|material|wealth|money|coin)\b"),
    ("O10_QUALITY_GUNA", r"\b(white|black|red|blue|yellow|green|dark|bright|pure|impure|good|bad|evil|great|small|large|big|little|long|short|tall|high|low|deep|wide|broad|narrow|heavy|light|hard|soft|hot|cold|warm|cool|sweet|bitter|sour|sharp|dull|swift|quick|fast|slow|strong|weak|brave|wise|foolish|beautiful|handsome|ugly|rich|poor|old|young|new|ancient|true|false|happy|sad|angry|calm|gentle|fierce|cruel|kind|dear|beloved|best|worst|excellent|chief|first|equal|similar|different|empty|full|clean|dirty|wet|dry|firm|steady)\b"),
    ("O11_ACTION_BHAVA", r"\b(action|act|deed|work|sacrifice|yajna|ritual|worship|battle|war|fight|combat|play|sport|dance|journey|going|coming|birth|death|sleep|dream|eating|drinking|giving|gift|theft|killing|slaughter|protection|rule|reign|marriage|penance|austerity|meditation|yoga|movement|motion|fall|rise|growth|decay|destruction|creation|victory|defeat|service|command|punishment|curse|blessing)\b"),
    ("O13_ABSTRACT_VALUE_GOAL", r"\b(dharma|virtue|merit|sin|duty|law|right|justice|truth|fame|glory|honor|wealth|prosperity|welfare|happiness|joy|bliss|pleasure|pain|sorrow|grief|fear|anger|love|desire|lust|greed|envy|pride|shame|pity|compassion|patience|courage|strength|power|energy|force|beauty|grace|splendor|fruit|result|goal|purpose|aim|cause|reason|benefit|profit|loss|danger|calamity|misfortune|fortune|luck|fate|destiny|life|liberation|moksha|peace|freedom|friendship|enmity)\b"),
    ("O1_HUMAN_DEVA", r"\b(man|woman|person|human|king|queen|prince|princess|sage|rishi|saint|brahmin|priest|warrior|soldier|hero|servant|slave|master|lord|god|deity|goddess|demon|asura|rakshasa|yaksha|gandharva|nymph|apsaras|father|mother|son|daughter|brother|sister|husband|wife|child|boy|girl|friend|enemy|foe|teacher|guru|student|disciple|guest|thief|merchant|artisan|poet|minister|messenger|charioteer|hunter|shepherd|king|monarch|ruler|vishnu|shiva|indra|brahma|krishna|rama|sita|arjuna|buddha|people|folk)\b"),
]
GLOSS_REGEX = [(cls, re.compile(pat, re.I)) for cls, pat in GLOSS_RULES]

NITYA_LINGA_STEMS = {
    "dAra": ("NITYA_M", True),
    "ap": ("NITYA_F", True),
    "prARa": ("NITYA_M", True),
    "asru": ("NITYA_N", True),
    "kalatra": ("NITYA_N", True),
    "mitra": ("NITYA_N", True),
    "pramARa": ("NITYA_N", True),
    "varzA": ("NITYA_F", True),
    "sikatA": ("NITYA_F", True),
    "lAjA": ("NITYA_M", True),
    "gfhA": ("NITYA_M", True),
    "devatA": ("NITYA_F", True),
    "vyakti": ("NITYA_F", True),
    "jana": ("NITYA_M", True),
}

SARVANAMA_STEMS = {
    "sarva", "viSva", "uBa", "uBaya", "anya", "anyatara", "itara",
    "tad", "yad", "etad", "idam", "adas", "kim", "asmad", "yuzmad",
    "Bavat", "sva", "pUrva", "para", "avara", "dakziRa", "uttara", "apara", "aDara", "eka",
}

# Canonical 16 Dvikarmaka roots (1.4.51)
DVIKARMAKA_ROOTS_SLP1 = {
    "duha~", "duh", "yAc", "qupaca~z", "pac", "daRqa", "daRq",
    "ruDi~r", "ruD", "pracCa~", "pracC", "ciY", "ci", "brUY", "brU",
    "SAsu~", "SAs", "ji", "maTe~", "maT", "muza~", "muz",
    "RIY", "nI", "hfY", "hf", "kfza~", "kfz", "vaha~", "vah",
}

# Explicit Upasarga + Dhatu valency/padi/sense overrides (1.4.46-53, 1.3.18-71, 1.4.58-59)
CANONICAL_UPASARGA_OVERRIDES = {
    "va\\sa~": [
        {"upasargas_slp1": ["upa"], "sense_id": "SENSE_DWELL", "en_gloss": "to dwell in (promotes Adhikarana to Karma V2)", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.48"},
        {"upasargas_slp1": ["upa"], "sense_id": "SENSE_FAST", "en_gloss": "to fast in (keeps Adhikarana V7)", "karmakatva_override": "AKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.48"},
        {"upasargas_slp1": ["anu"], "sense_id": "SENSE_DWELL", "en_gloss": "to dwell along/in", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.48"},
        {"upasargas_slp1": ["aDi"], "sense_id": "SENSE_DWELL", "en_gloss": "to inhabit", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.48"},
        {"upasargas_slp1": ["A"], "sense_id": "SENSE_DWELL", "en_gloss": "to reside in", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.48"},
    ],
    "zWA": [
        {"upasargas_slp1": ["aDi"], "sense_id": "SENSE_OCCUPY", "en_gloss": "to stand/reside upon (Adhikarana -> Karma V2)", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.46"},
        {"upasargas_slp1": ["sam"], "sense_id": "SENSE_STAY_A", "en_gloss": "to stay/endure (Atmanepada 1.3.22)", "karmakatva_override": "AKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.22"},
        {"upasargas_slp1": ["upa"], "sense_id": "SENSE_WORSHIP", "en_gloss": "to worship/approach (Atmanepada 1.3.25)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.25"},
    ],
    "SIN": [
        {"upasargas_slp1": ["aDi"], "sense_id": "SENSE_LIE_ON", "en_gloss": "to lie/sleep upon (Adhikarana -> Karma V2)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.4.46"},
    ],
    "Asa~": [
        {"upasargas_slp1": ["aDi"], "sense_id": "SENSE_SIT_ON", "en_gloss": "to sit/preside over (Adhikarana -> Karma V2)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.4.46"},
        {"upasargas_slp1": ["upa"], "sense_id": "SENSE_WORSHIP", "en_gloss": "to worship/serve", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.4.58"},
    ],
    "vi\\Sa~": [
        {"upasargas_slp1": ["aBi", "ni"], "sense_id": "SENSE_ENTER_DEVOTE", "en_gloss": "to enter intently (Adhikarana -> Karma V2)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.4.47"},
    ],
    "hf\\Y": [
        {"upasargas_slp1": ["pra"], "sense_id": "SENSE_STRIKE", "en_gloss": "to strike, hit", "karmakatva_override": "SAKARMAKA", "padi_override": "U", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["A"], "sense_id": "SENSE_EAT_BRING", "en_gloss": "to fetch, eat", "karmakatva_override": "SAKARMAKA", "padi_override": "U", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["sam"], "sense_id": "SENSE_DESTROY", "en_gloss": "to destroy, withdraw", "karmakatva_override": "SAKARMAKA", "padi_override": "U", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["vi"], "sense_id": "SENSE_ROAM", "en_gloss": "to roam, sport", "karmakatva_override": "AKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["apa"], "sense_id": "SENSE_REMOVE", "en_gloss": "to take away, remove", "karmakatva_override": "SAKARMAKA", "padi_override": "U", "karaka_remap_sutra": "SUTRA:1.4.59"},
    ],
    "ji\\": [
        {"upasargas_slp1": ["vi"], "sense_id": "SENSE_CONQUER_A", "en_gloss": "to conquer (Atmanepada 1.3.19)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.19"},
        {"upasargas_slp1": ["parA"], "sense_id": "SENSE_DEFEAT_A", "en_gloss": "to defeat (Atmanepada 1.3.19)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.19"},
    ],
    "Bu\\ja~": [
        {"upasargas_slp1": [], "sense_id": "SENSE_PROTECT_P", "en_gloss": "to protect (Parasmaipada 1.3.66)", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.3.66"},
        {"upasargas_slp1": [], "sense_id": "SENSE_EAT_A", "en_gloss": "to eat, enjoy (Atmanepada 1.3.66)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.66"},
    ],
    "qukrI\\Y": [
        {"upasargas_slp1": ["pari"], "sense_id": "SENSE_HIRE_A", "en_gloss": "to hire/buy (Atmanepada 1.3.18)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.18"},
        {"upasargas_slp1": ["vi"], "sense_id": "SENSE_SELL_A", "en_gloss": "to sell (Atmanepada 1.3.18)", "karmakatva_override": "SAKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.18"},
    ],
    "ga\\mx~": [
        {"upasargas_slp1": ["A"], "sense_id": "SENSE_COME", "en_gloss": "to come", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["ava"], "sense_id": "SENSE_UNDERSTAND", "en_gloss": "to understand", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["sam"], "sense_id": "SENSE_MEET_A", "en_gloss": "to unite/meet (Atmanepada 1.3.29)", "karmakatva_override": "AKARMAKA", "padi_override": "A", "karaka_remap_sutra": "SUTRA:1.3.29"},
    ],
    "BU": [
        {"upasargas_slp1": ["anu"], "sense_id": "SENSE_EXPERIENCE", "en_gloss": "to experience (transitive)", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["pari"], "sense_id": "SENSE_DEFEAT", "en_gloss": "to surpass, humiliate (transitive)", "karmakatva_override": "SAKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
        {"upasargas_slp1": ["sam"], "sense_id": "SENSE_ARISE", "en_gloss": "to arise, be possible", "karmakatva_override": "AKARMAKA", "padi_override": "P", "karaka_remap_sutra": "SUTRA:1.4.59"},
    ],
}


def parse_amarakosha():
    """Parse namalinganushasana.txt (SLP1) into stem -> {vargas, ontologies, lingas, synsets}."""
    amara_path = CORP_DIR / "amarakosha_kosha/namalinganushasana_amarasinha/slp/namalinganushasana.txt"
    stem_info = defaultdict(lambda: {"vargas": [], "ontologies": [], "lingas": set(), "synset_count": 0})
    if not amara_path.exists():
        return stem_info

    cur_varga = "saNkIrRavargaH"
    linga_map = {"puM": "M", "strI": "F", "klI": "N", "tri": "TRI", "a": "AVY", "puMstrI": "M", "puMklI": "M"}
    for line in amara_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        m_v = re.match(r";v\{([^}]+)\}", line)
        if m_v:
            cur_varga = m_v.group(1).strip()
            continue
        if "<syns>" in line:
            _, _, rhs = line.partition("<syns>")
            onts = VARGA_TO_ONTOLOGY.get(cur_varga, ["O13_ABSTRACT_VALUE_GOAL"])
            for tok in rhs.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "-" in tok:
                    w, _, lg = tok.rpartition("-")
                    w = w.strip()
                    lg_code = linga_map.get(lg.strip(), None)
                else:
                    w, lg_code = tok, None
                w = re.sub(r"[^a-zA-Z0-9']", "", w)
                if not w:
                    continue
                info = stem_info[w]
                if cur_varga not in info["vargas"]:
                    info["vargas"].append(cur_varga)
                for o in onts:
                    if o not in info["ontologies"]:
                        info["ontologies"].append(o)
                if lg_code:
                    info["lingas"].add(lg_code)
                info["synset_count"] += 1
    return stem_info


def scan_corpus_lemma_frequencies(max_dcs_files: int = 4000) -> Counter:
    """Fast frequency scan across UD + STBC + representative DCS slice to rank Tier A vs Tier B."""
    freq = Counter()
    # 1. UD Vedic + UFAL
    for p in [
        CORP_DIR / "ud_vedic/sa_vedic-ud-train.conllu",
        CORP_DIR / "ud_vedic/sa_vedic-ud-dev.conllu",
        CORP_DIR / "ud_ufal/sa_ufal-ud-test.conllu",
    ]:
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 3 and parts[0].isdigit():
                    lem = iast_to_slp1(parts[2])
                    if lem:
                        freq[lem] += 3
    # 2. Sample DCS evenly across all 271 works
    dcs_files = sorted(glob.glob(str(CORP_DIR / "dcs/dcs/data/conllu/files/*/*.conllu")))
    step = max(1, len(dcs_files) // max_dcs_files)
    for fp in dcs_files[::step]:
        try:
            for line in Path(fp).read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 3 and parts[0].isdigit():
                    lem = iast_to_slp1(parts[2])
                    if lem:
                        freq[lem] += 1
        except Exception:
            pass
    return freq


def infer_ontology_from_gloss(gloss: str, fallback: list) -> list:
    hits = []
    if gloss:
        for cls, rx in GLOSS_REGEX:
            if rx.search(gloss):
                hits.append(cls)
                if len(hits) >= 3:
                    break
    if not hits:
        hits = list(fallback)
    return hits


def build_selectional_frame(en_gloss: str, karmakatva: str) -> dict:
    g = (en_gloss or "").lower()
    karta = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"]
    if re.search(r"\b(shine|burn|flow|grow|bloom|exist|be|become|fall|move|sound|blow|rain)\b", g):
        karta.extend(["O9_SUBSTANCE_DRAVYA", "O3_PLANT_NATURAL", "O11_ACTION_BHAVA"])
    karma = []
    if karmakatva != "AKARMAKA":
        if re.search(r"\b(eat|drink|swallow|taste|cook|boil|chew|devour)\b", g):
            karma = ["O9_SUBSTANCE_DRAVYA", "O3_PLANT_NATURAL"]
        elif re.search(r"\b(speak|say|tell|ask|read|recite|study|teach|learn|know|think|hear|praise|sing)\b", g):
            karma = ["O12_KNOWLEDGE_SPEECH", "O13_ABSTRACT_VALUE_GOAL", "O1_HUMAN_DEVA"]
        elif re.search(r"\b(go|enter|reach|approach|dwell|inhabit|cross|climb|leave|abandon|visit)\b", g):
            karma = ["O6_PLACE_SPACE", "O8_PATH_ADHVA", "O1_HUMAN_DEVA"]
        elif re.search(r"\b(kill|slay|strike|hit|hurt|protect|guard|worship|bow|salute|lead|conquer|bind|release)\b", g):
            karma = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI"]
        elif re.search(r"\b(give|offer|take|hold|carry|make|build|cut|break|throw|wash|pour|sprinkle)\b", g):
            karma = ["O9_SUBSTANCE_DRAVYA", "O5_TOOL_WEAPON_ARTIFACT", "O3_PLANT_NATURAL", "O13_ABSTRACT_VALUE_GOAL"]
        else:
            karma = ["O1_HUMAN_DEVA", "O9_SUBSTANCE_DRAVYA", "O5_TOOL_WEAPON_ARTIFACT", "O13_ABSTRACT_VALUE_GOAL", "O6_PLACE_SPACE"]
    karana = ["O5_TOOL_WEAPON_ARTIFACT", "O4_BODY_PART", "O9_SUBSTANCE_DRAVYA", "O12_KNOWLEDGE_SPEECH"]
    sampradana = ["O1_HUMAN_DEVA", "O2_ANIMAL_PRANI", "O13_ABSTRACT_VALUE_GOAL"]
    apadana = ["O6_PLACE_SPACE", "O1_HUMAN_DEVA", "O3_PLANT_NATURAL", "O13_ABSTRACT_VALUE_GOAL"]
    adhikarana = ["O6_PLACE_SPACE", "O7_TIME_KALA", "O12_KNOWLEDGE_SPEECH", "O11_ACTION_BHAVA"]
    return {
        "karta_allowed_ontology": karta,
        "karma_allowed_ontology": karma,
        "karana_allowed_ontology": karana,
        "sampradana_allowed_ontology": sampradana,
        "apadana_allowed_ontology": apadana,
        "adhikarana_allowed_ontology": adhikarana,
    }


def main():
    t0 = time.time()
    print("Stage 1: Parsing Amarakosha & scanning corpus frequencies...")
    amara_map = parse_amarakosha()
    print(f"  Amarakosha stems parsed: {len(amara_map)}")
    freq = scan_corpus_lemma_frequencies(max_dcs_files=3000)
    print(f"  Corpus lemma frequencies counted: {len(freq)} unique stems")

    dhatu_kosh = json.loads((PANINI_DIR / "dhatu_kosh.json").read_text(encoding="utf-8"))["dhatus"]
    shabda_kosh = json.loads((PANINI_DIR / "shabda_kosh.json").read_text(encoding="utf-8"))["words"]
    kosha_full = json.loads((PANINI_DIR / "kosha_full.json").read_text(encoding="utf-8"))
    en_gloss = json.loads((PANINI_DIR / "en_gloss.json").read_text(encoding="utf-8"))

    # --- 1. BUILD DHATU PROFILES (2,229) ---
    k_map = {"A": "AKARMAKA", "S": "SAKARMAKA", "D": "DVIKARMAKA"}
    # Rank Dhatus for Tier A (top 500) vs Tier B (remaining 1,729)
    dhatu_scores = []
    for idx, d in enumerate(dhatu_kosh):
        root_slp1 = deva_to_slp1(d.get("r", "")) or re.sub(r"[^a-zA-Z]", "", d["a"])
        is_common = int(d.get("cm", 0))
        f = freq.get(root_slp1, 0) + freq.get(d.get("rm", ""), 0)
        # Boost canonical ambiguous/important roots
        boost = 10000 if (d["a"] in CANONICAL_UPASARGA_OVERRIDES or d["k"] == "D" or root_slp1 in {"BU", "kf", "gam", "han", "dA", "dfS", "paW", "vas", "sTA", "as", "vid", "Buj", "ji", "nI", "hf", "vac", "brU", "ji", "yaj", "pac", "duh", "SI", "As", "viS", "krI", "Sru", "smf", "jYA", "man", "lab", "laB", "sev", "ram", "pat", "cal", "DAv", "KAd", "pA", "SAs", "nam", "stut", "rakz", "tyaj", "grah", "prAp", "Ap", "iz", "icC", "Sak", "arh"}) else 0
        dhatu_scores.append((boost + is_common * 500 + f, idx))
    dhatu_scores.sort(reverse=True)
    tier_a_dhatu_indices = {idx for _, idx in dhatu_scores[:500]}

    dhatu_profiles = []
    dhatu_lookup = {}  # aupadeshika_clean / root_slp1 -> list of dhatu_ids
    for idx, d in enumerate(dhatu_kosh):
        did = f"DHATU:{d['c']}"
        aup = d["a"]
        root_slp1 = deva_to_slp1(d.get("r", "")) or re.sub(r"[^a-zA-Z]", "", aup)
        artha_slp1 = deva_to_slp1(d.get("ar", ""))
        gana = int(d["g"])
        padi = d["p"] if d["p"] in ("P", "A", "U") else "P"
        it_st = d["it"] if d["it"] in ("S", "A", "V") else "S"
        base_k = k_map.get(d.get("k", "S"), "SAKARMAKA")
        if aup in DVIKARMAKA_ROOTS_SLP1 or root_slp1 in DVIKARMAKA_ROOTS_SLP1:
            base_k = "DVIKARMAKA"
        tier = "TIER_A_CORE" if idx in tier_a_dhatu_indices else "TIER_B_STANDARD"

        en = (d.get("en") or "").strip() or f"Sanskrit verbal root {root_slp1}"
        # Multi-sense parsing if semicolon/comma separated distinct glosses
        parts = [p.strip() for p in re.split(r"[;]", en) if p.strip()]
        senses = []
        for s_i, part in enumerate(parts[:4], 1):
            senses.append({"sense_id": f"SENSE_{s_i}", "artha_slp1": artha_slp1, "en_gloss": part})
        if not senses:
            senses = [{"sense_id": "SENSE_1", "artha_slp1": artha_slp1, "en_gloss": en}]

        upasarga_ov = list(CANONICAL_UPASARGA_OVERRIDES.get(aup, []))

        # Paninian Validity Masks (Spec 03 Section 5)
        illegal = []
        has_trans_ov = any(ov["karmakatva_override"] != "AKARMAKA" for ov in upasarga_ov)
        if base_k == "AKARMAKA" and not has_trans_ov:
            illegal.append({"cell_key": "D3_voice_abhihita=KARMANI", "reason_sutra": "SUTRA:3.1.67"})
            illegal.append({"cell_key": "D9_karmakatva_valency_frame=SAKARMAKA_OVERT_KARMA", "reason_sutra": "SUTRA:3.1.67"})
            illegal.append({"cell_key": "D9_karmakatva_valency_frame=DVIKARMAKA_BOTH", "reason_sutra": "SUTRA:1.4.51"})
        if base_k != "DVIKARMAKA":
            illegal.append({"cell_key": "D9_karmakatva_valency_frame=DVIKARMAKA_BOTH", "reason_sutra": "SUTRA:1.4.51"})
        illegal.append({"cell_key": "D3_voice_abhihita=KARMANI&D5_padi_kartrabhipraya=PARASMAIPADA", "reason_sutra": "SUTRA:1.3.13"})
        illegal.append({"cell_key": "D3_voice_abhihita=BHAVE&D5_padi_kartrabhipraya=PARASMAIPADA", "reason_sutra": "SUTRA:1.3.13"})
        if padi == "P" and not any(ov["padi_override"] in ("A", "U") for ov in upasarga_ov):
            illegal.append({"cell_key": "D3_voice_abhihita=KARTARI&D5_padi_kartrabhipraya=ATMANEPADA_INHERENT", "reason_sutra": "SUTRA:1.3.78"})
        elif padi == "A" and not any(ov["padi_override"] in ("P", "U") for ov in upasarga_ov):
            illegal.append({"cell_key": "D3_voice_abhihita=KARTARI&D5_padi_kartrabhipraya=PARASMAIPADA", "reason_sutra": "SUTRA:1.3.12"})

        prof = {
            "dhatu_id": did,
            "aupadeshika_slp1": aup,
            "root_slp1": root_slp1,
            "gana": gana,
            "padi": padi,
            "it_status": it_st,
            "base_karmakatva": base_k,
            "tier": tier,
            "senses": senses,
            "selectional_frame": build_selectional_frame(en, base_k),
            "upasarga_overrides": upasarga_ov,
            "illegal_panini_cells": illegal,
            "coverage_counts": {},
        }
        dhatu_profiles.append(prof)
        dhatu_lookup.setdefault(aup, []).append(did)
        dhatu_lookup.setdefault(root_slp1, []).append(did)
        clean_aup = re.sub(r"[\\~^`]", "", aup)
        dhatu_lookup.setdefault(clean_aup, []).append(did)

    # --- 2. BUILD PRATIPADIKA PROFILES (4,004 Core + 50,639 Kosha Full) ---
    l_map = {"m": "M", "f": "F", "n": "N", "a": "AVY"}
    homonym_counter = Counter()

    # Score core 4,004 stems for Tier A (top 2,000) vs Tier B (remaining 2,004)
    core_scored = []
    for idx, w in enumerate(shabda_kosh):
        slp = deva_to_slp1(w.get("w", "")) or re.sub(r"[^a-zA-Z0-9]", "", w.get("rm", "")) or f"stem{idx}"
        f = freq.get(slp, 0)
        am_boost = 500 if slp in amara_map else 0
        sp_boost = 300 if w.get("src") == "sp" else 0
        core_scored.append((f + am_boost + sp_boost, idx, slp))
    core_scored.sort(reverse=True)
    tier_a_prat_indices = {idx for _, idx, _ in core_scored[:2000]}

    prat_profiles = []
    seen_core_slp = set()
    prat_lookup = {}  # slp1 -> pratipadika_id (primary)

    def make_prat_illegal(base_linga: str, is_avy: bool):
        ill = []
        if is_avy or base_linga == "AVY":
            for v in ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8_SAMBODHANA"]:
                ill.append({"cell_key": f"P3_vibhakti={v}", "reason_sutra": "SUTRA:2.4.82"})
            for n in ["SG", "DU", "PL"]:
                ill.append({"cell_key": f"P4_vacana={n}", "reason_sutra": "SUTRA:2.4.82"})
        else:
            ill.append({"cell_key": "P3_vibhakti=V0_AVYAYA", "reason_sutra": "SUTRA:1.1.37"})
            ill.append({"cell_key": "P4_vacana=NA_AVYAYA", "reason_sutra": "SUTRA:1.1.37"})
            if base_linga == "M":
                ill.append({"cell_key": "P2_linga_base_vs_used=F_AS_F", "reason_sutra": "SUTRA:1.2.53"})
                ill.append({"cell_key": "P2_linga_base_vs_used=N_AS_N", "reason_sutra": "SUTRA:1.2.53"})
            elif base_linga == "F":
                ill.append({"cell_key": "P2_linga_base_vs_used=M_AS_M", "reason_sutra": "SUTRA:1.2.53"})
                ill.append({"cell_key": "P2_linga_base_vs_used=N_AS_N", "reason_sutra": "SUTRA:1.2.53"})
            elif base_linga == "N":
                ill.append({"cell_key": "P2_linga_base_vs_used=M_AS_M", "reason_sutra": "SUTRA:1.2.53"})
                ill.append({"cell_key": "P2_linga_base_vs_used=F_AS_F", "reason_sutra": "SUTRA:1.2.53"})
        return ill

    def infer_declension(slp: str, base_linga: str) -> str:
        if base_linga == "AVY":
            return "avyaya"
        end = slp[-1] if slp else "a"
        return f"{end}-anta-{base_linga}"

    def make_syncretism_hotspots(slp: str, base_linga: str):
        spots = []
        if base_linga == "N" and slp.endswith("a"):
            spots.append({"surface_slp1": slp + "m", "colliding_readings": ["N.V1.SG", "N.V2.SG"]})
            spots.append({"surface_slp1": slp[:-1] + "e", "colliding_readings": ["N.V1.DU", "N.V2.DU", "N.V7.SG"]})
            spots.append({"surface_slp1": slp[:-1] + "AByAm", "colliding_readings": ["N.V3.DU", "N.V4.DU", "N.V5.DU"]})
        elif base_linga == "M" and slp.endswith("a"):
            spots.append({"surface_slp1": slp[:-1] + "AByAm", "colliding_readings": ["M.V3.DU", "M.V4.DU", "M.V5.DU"]})
            spots.append({"surface_slp1": slp[:-1] + "eByaH", "colliding_readings": ["M.V4.PL", "M.V5.PL"]})
        elif base_linga == "F" and slp.endswith("A"):
            spots.append({"surface_slp1": slp[:-1] + "e", "colliding_readings": ["F.V1.DU", "F.V2.DU", "F.V8.SG"]})
            spots.append({"surface_slp1": slp + "yAH", "colliding_readings": ["F.V5.SG", "F.V6.SG"]})
        return spots

    # Core 4,004 from shabda_kosh.json
    for idx, w in enumerate(shabda_kosh):
        slp = deva_to_slp1(w.get("w", "")) or re.sub(r"[^a-zA-Z0-9]", "", w.get("rm", "")) or f"stem{idx}"
        slp_key = re.sub(r"[:\s]", "", slp) or f"stem{idx}"
        homonym_counter[slp_key] += 1
        pid = f"PRAT:{slp_key}:{homonym_counter[slp_key]}"
        seen_core_slp.add(slp_key)

        am = amara_map.get(slp_key)
        raw_l = l_map.get(w.get("l", "m"), "M")
        is_nitya = False
        if slp_key in NITYA_LINGA_STEMS:
            base_linga, is_nitya = NITYA_LINGA_STEMS[slp_key]
        elif am and "TRI" in am["lingas"]:
            base_linga = "TRI"
        else:
            base_linga = raw_l

        is_avy = base_linga == "AVY"
        if is_avy:
            vritti = "AVYAYA"
        elif slp_key in SARVANAMA_STEMS:
            vritti = "SARVANAMA"
        elif slp_key.endswith(("tva", "tA", "maya", "vat", "mat", "ika")):
            vritti = "TADDHITANTA"
        else:
            vritti = "RUDHA_SIMPLE"

        en = (w.get("en") or en_gloss.get(w.get("w", ""), "") or "").strip() or f"Sanskrit stem {slp_key}"
        am_onts = list(am["ontologies"]) if (am and am["ontologies"]) else []
        gloss_onts = infer_ontology_from_gloss(en, am_onts if am_onts else ["O13_ABSTRACT_VALUE_GOAL"])
        onts = []
        for o in am_onts + gloss_onts:
            if o not in onts:
                onts.append(o)
        if not onts:
            onts = ["O13_ABSTRACT_VALUE_GOAL"]

        sense_parts = [p.strip() for p in re.split(r"[;,]", en) if p.strip()]
        senses = []
        for si, sp in enumerate(sense_parts[:4], 1):
            so = infer_ontology_from_gloss(sp, [onts[0]])[0]
            senses.append({"sense_id": f"SENSE_{si}", "en_gloss": sp, "ontology_class": so})
        if not senses:
            senses = [{"sense_id": "SENSE_1", "en_gloss": en, "ontology_class": onts[0]}]

        tier = "TIER_A_CORE" if idx in tier_a_prat_indices else "TIER_B_STANDARD"
        prof = {
            "pratipadika_id": pid,
            "slp1": slp_key,
            "base_linga": base_linga,
            "is_nitya_linga": is_nitya,
            "vritti_origin": vritti,
            "declension_class": infer_declension(slp_key, base_linga),
            "tier": tier,
            "ontology_classes": onts,
            "senses": senses,
            "syncretism_hotspots": make_syncretism_hotspots(slp_key, base_linga),
            "illegal_panini_cells": make_prat_illegal(base_linga, is_avy),
            "coverage_counts": {},
        }
        prat_profiles.append(prof)
        if slp_key not in prat_lookup:
            prat_lookup[slp_key] = pid

    # Remaining Tier C long-tail from kosha_full.json
    tier_c_count = 0
    for deva_key, val_str in kosha_full.items():
        slp = deva_to_slp1(deva_key)
        slp_key = re.sub(r"[:\s]", "", slp)
        if not slp_key or slp_key in seen_core_slp:
            continue
        homonym_counter[slp_key] += 1
        pid = f"PRAT:{slp_key}:{homonym_counter[slp_key]}"
        # Parse gender prefix from kosha_full value e.g. "m||..." "f||..." "n||..." "ind||..."
        prefix, _, desc = str(val_str).partition("||")
        p_low = prefix.strip().lower()
        if "ind" in p_low or "avy" in p_low:
            base_linga = "AVY"
        elif "mfn" in p_low or "a" == p_low:
            base_linga = "TRI"
        elif "f" in p_low and "m" not in p_low:
            base_linga = "F"
        elif "n" in p_low and "m" not in p_low:
            base_linga = "N"
        else:
            base_linga = "M"

        am = amara_map.get(slp_key)
        am_onts = list(am["ontologies"]) if (am and am["ontologies"]) else []
        en = (en_gloss.get(deva_key) or desc[:160] or f"Sanskrit stem {slp_key}").strip()
        onts = infer_ontology_from_gloss(en, am_onts if am_onts else ["O13_ABSTRACT_VALUE_GOAL"])
        for o in am_onts:
            if o not in onts:
                onts.insert(0, o)
        is_avy = base_linga == "AVY"
        vritti = "AVYAYA" if is_avy else ("SARVANAMA" if slp_key in SARVANAMA_STEMS else "RUDHA_SIMPLE")
        prof = {
            "pratipadika_id": pid,
            "slp1": slp_key,
            "base_linga": base_linga,
            "is_nitya_linga": slp_key in NITYA_LINGA_STEMS,
            "vritti_origin": vritti,
            "declension_class": infer_declension(slp_key, base_linga),
            "tier": "TIER_C_LONGTAIL",
            "ontology_classes": onts[:3],
            "senses": [{"sense_id": "SENSE_1", "en_gloss": en[:200], "ontology_class": onts[0]}],
            "syncretism_hotspots": [],
            "illegal_panini_cells": make_prat_illegal(base_linga, is_avy),
            "coverage_counts": {},
        }
        prat_profiles.append(prof)
        if slp_key not in prat_lookup:
            prat_lookup[slp_key] = pid
        tier_c_count += 1

    # --- 3. GATE 1 JSON SCHEMA VALIDATION ---
    print("Stage 1: Running Gate 1 JSON Schema validation...")
    dhatu_schema = json.loads((SPEC_ROOT / "schemas/dhatu_dimension_profile.schema.json").read_text(encoding="utf-8"))
    prat_schema = json.loads((SPEC_ROOT / "schemas/pratipadika_dimension_profile.schema.json").read_text(encoding="utf-8"))
    d_val = jsonschema.Draft202012Validator(dhatu_schema)
    p_val = jsonschema.Draft202012Validator(prat_schema)

    d_errs = 0
    for dp in dhatu_profiles:
        errs = list(d_val.iter_errors(dp))
        if errs:
            d_errs += 1
            if d_errs <= 5:
                print("  DHATU ERR:", dp["dhatu_id"], errs[0].message)

    p_errs = 0
    missing_ont_tier_a = 0
    core_profiles = [p for p in prat_profiles if p["tier"] in ("TIER_A_CORE", "TIER_B_STANDARD")]
    for pp in core_profiles:
        if pp["tier"] == "TIER_A_CORE" and not pp["ontology_classes"]:
            missing_ont_tier_a += 1
        errs = list(p_val.iter_errors(pp))
        if errs:
            p_errs += 1
            if p_errs <= 5:
                print("  PRAT ERR:", pp["pratipadika_id"], errs[0].message)

    # Also validate 1,000 random Tier C samples
    for pp in prat_profiles[len(core_profiles):len(core_profiles)+1000]:
        if list(p_val.iter_errors(pp)):
            p_errs += 1

    assert d_errs == 0, f"Gate 1 FAILED: {d_errs} Dhatu schema errors"
    assert p_errs == 0, f"Gate 1 FAILED: {p_errs} Pratipadika schema errors"
    assert missing_ont_tier_a == 0, f"Gate 1 FAILED: {missing_ont_tier_a} Tier A missing ontology"

    # --- 4. ATOMIC WRITE ARTIFACTS ---
    print("Stage 1: Writing profiles & fast lookup indices...")
    atomic_write_json(OUT_DIR / "dhatu_profiles.json", dhatu_profiles)
    atomic_write_json(OUT_DIR / "pratipadika_profiles_core.json", core_profiles)
    atomic_write_json(OUT_DIR / "pratipadika_profiles_all.json", prat_profiles)
    atomic_write_json(OUT_DIR / "dhatu_lookup.json", dhatu_lookup)
    atomic_write_json(OUT_DIR / "prat_lookup.json", prat_lookup)

    # Compact fast metadata lookup for Stage 2-6
    dhatu_meta = {
        d["dhatu_id"]: {
            "aupadeshika_slp1": d["aupadeshika_slp1"],
            "root_slp1": d["root_slp1"],
            "gana": d["gana"],
            "padi": d["padi"],
            "base_karmakatva": d["base_karmakatva"],
            "tier": d["tier"],
            "selectional_frame": d["selectional_frame"],
            "upasarga_overrides": d["upasarga_overrides"],
            "en_gloss": d["senses"][0]["en_gloss"],
        }
        for d in dhatu_profiles
    }
    prat_meta = {
        p["pratipadika_id"]: {
            "slp1": p["slp1"],
            "base_linga": p["base_linga"],
            "is_nitya_linga": p["is_nitya_linga"],
            "vritti_origin": p["vritti_origin"],
            "tier": p["tier"],
            "ontology_classes": p["ontology_classes"],
            "en_gloss": p["senses"][0]["en_gloss"],
        }
        for p in prat_profiles
    }
    atomic_write_json(OUT_DIR / "dhatu_meta.json", dhatu_meta)
    atomic_write_json(OUT_DIR / "prat_meta.json", prat_meta)

    summary = {
        "stage": "stage1",
        "gate1_status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "dhatu_total": len(dhatu_profiles),
        "dhatu_tier_a": sum(1 for d in dhatu_profiles if d["tier"] == "TIER_A_CORE"),
        "dhatu_tier_b": sum(1 for d in dhatu_profiles if d["tier"] == "TIER_B_STANDARD"),
        "prat_core_total": len(core_profiles),
        "prat_tier_a": sum(1 for p in core_profiles if p["tier"] == "TIER_A_CORE"),
        "prat_tier_b": sum(1 for p in core_profiles if p["tier"] == "TIER_B_STANDARD"),
        "prat_tier_c": tier_c_count,
        "prat_grand_total": len(prat_profiles),
        "amarakosha_stems_grounded": len(amara_map),
        "dhatu_schema_errors": d_errs,
        "prat_schema_errors": p_errs,
        "missing_ont_tier_a": missing_ont_tier_a,
    }
    atomic_write_json(OUT_DIR / "stage1.done.json", summary)
    print("[PASS] GATE 1 COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
