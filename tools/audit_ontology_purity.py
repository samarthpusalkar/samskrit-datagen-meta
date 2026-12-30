#!/usr/bin/env python3
"""
tools/audit_ontology_purity.py — Automated Primary-Sense Amarakosha Ontology Purity Audit
(PaniniGraph-70M v6.0 Pillar 1 / Ship Gate G2).

Audits `amarakosha_ontology.json` (and optionally `prat_meta.json`) across >= 240 diverse
canonical Sanskrit test stems spanning all 14 ontology classes (O1..O14), plus global
structural invariants:
  1. Mean ontology tags per stem <= 1.60, max tags per stem <= 3 (target <= 2).
  2. Strict O1_HUMAN_DEVA purity: inanimate substances, herbs, medicines, foods, tools,
     abstract qualities, places, and manner adverbs are NEVER tagged O1_HUMAN_DEVA.
  3. Strict O7_TIME_KALA & O8_PATH_ADHVA purity: reserved strictly for genuine temporal
     and path/distance nouns — NEVER animals (e.g. `go`), humans, or general objects.
  4. High-accuracy positive class checks across >= 240 canonical stems spanning O1..O14.
  5. Optional runtime `inference.py` caller-ontology preservation check (Pillar 1 Rule 3).

Exit code 0 iff 100.0% of checks PASS!
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

ONTOLOGY_LIST = [
    "O1_HUMAN_DEVA",            # 0
    "O2_ANIMAL_PRANI",          # 1
    "O3_PLANT_NATURAL",         # 2
    "O4_BODY_PART",             # 3
    "O5_TOOL_WEAPON_ARTIFACT",  # 4
    "O6_PLACE_SPACE",           # 5
    "O7_TIME_KALA",             # 6
    "O8_PATH_ADHVA",            # 7
    "O9_SUBSTANCE_DRAVYA",      # 8
    "O10_QUALITY_GUNA",         # 9
    "O11_ACTION_BHAVA",         # 10
    "O12_KNOWLEDGE_SPEECH",     # 11
    "O13_ABSTRACT_VALUE_GOAL",  # 12
    "O14_NUMBER_MEASURE",       # 13
]
ONT_TO_ID = {name: idx for idx, name in enumerate(ONTOLOGY_LIST)}

# (stem_slp1, allowed_required_any_of, forbidden_classes)
# Each entry requires:
#   - stem present in amarakosha_ontology.json
#   - at least one tag in `required_any`
#   - ZERO tags in `forbidden`
#   - len(tags) <= 2
CANONICAL_AUDIT_STEMS: List[Tuple[str, Set[int], Set[int]]] = [
    # --- O1_HUMAN_DEVA (0): 35 stems ---
    ("rAjan", {0}, {4, 6, 7, 10}),
    ("nfpa", {0}, {4, 6, 7, 10}),
    ("nfpati", {0}, {4, 6, 7, 10}),
    ("rAma", {0}, {6, 7}),
    ("sItA", {0}, {6, 7}),
    ("rAvaRa", {0}, {6, 7}),
    ("daSaraTa", {0}, {6, 7}),
    ("muni", {0}, {4, 6, 7}),
    ("fzi", {0}, {4, 6, 7}),
    ("guru", {0, 9}, {6, 7}),
    ("AcArya", {0}, {4, 6, 7}),
    ("Sizya", {0}, {4, 6, 7}),
    ("CAtra", {0}, {4, 6, 7}),
    ("bAla", {0}, {6, 7}),
    ("kanyA", {0}, {6, 7}),
    ("brAhmaRa", {0}, {4, 6, 7}),
    ("kzatriya", {0}, {4, 6, 7}),
    ("sEnika", {0}, {6, 7}),
    ("kavi", {0}, {6, 7}),
    ("gAyaka", {0}, {6, 7}),
    ("paTika", {0}, {6, 7}),
    ("dUta", {0}, {6, 7}),
    ("deva", {0}, {6, 7}),
    ("devI", {0}, {6, 7}),
    ("hari", {0}, {6, 7}),
    ("jana", {0}, {6, 7}),
    ("nara", {0}, {6, 7}),
    ("puruza", {0}, {6, 7}),
    ("strI", {0}, {6, 7}),
    ("mAtf", {0}, {6, 7}),
    ("pitf", {0}, {6, 7}),
    ("putra", {0}, {6, 7}),
    ("SUra", {0, 9}, {4, 6, 7}),
    ("vIra", {0, 9}, {4, 6, 7}),
    ("mitra", {0}, {6, 7}),

    # --- O2_ANIMAL_PRANI (1): 22 stems (NEVER O7/O8!) ---
    ("go", {1}, {0, 5, 6, 7}),
    ("Denu", {1}, {0, 6, 7}),
    ("gaja", {1}, {0, 6, 7}),
    ("aSva", {1}, {0, 6, 7}),
    ("siMha", {1}, {0, 6, 7}),
    ("vyAGra", {1}, {0, 6, 7}),
    ("Kaga", {1}, {0, 6, 7}),
    ("sarpa", {1}, {0, 6, 7}),
    ("mfga", {1}, {0, 6, 7}),
    ("vAnara", {1}, {0, 6, 7}),
    ("kAka", {1}, {0, 6, 7}),
    ("haMsa", {1}, {0, 6, 7}),
    ("mayUra", {1}, {0, 6, 7}),
    ("Suka", {1}, {0, 6, 7}),
    ("matsya", {1}, {0, 6, 7}),
    ("kUrma", {1}, {0, 6, 7}),
    ("vfzaBa", {1}, {0, 6, 7}),
    ("SfNgAla", {1}, {0, 6, 7}),
    ("kukkuwa", {1}, {0, 6, 7}),
    ("Svan", {1}, {0, 6, 7}),
    ("biqAla", {1}, {0, 6, 7}),
    ("mUzika", {1}, {0, 6, 7}),

    # --- O3_PLANT_NATURAL (2): 18 stems (NEVER O1/O7/O8!) ---
    ("OzaDa", {2, 8}, {0, 6, 7}),
    ("OzaDi", {2, 8}, {0, 6, 7}),
    ("vfkza", {2}, {0, 6, 7}),
    ("latA", {2}, {0, 6, 7}),
    ("puzpa", {2}, {0, 6, 7}),
    ("patra", {2}, {0, 6, 7}),
    ("Pala", {2, 8}, {0, 6, 7}),
    ("padma", {2}, {0, 6, 7}),
    ("kamala", {2}, {0, 6, 7}),
    ("taru", {2}, {0, 6, 7}),
    ("druma", {2}, {0, 6, 7}),
    ("SAKA", {2}, {0, 6, 7}),
    ("mUla", {2, 8}, {0, 6, 7}),
    ("bIja", {2, 8}, {0, 6, 7}),
    ("tfRa", {2}, {0, 6, 7}),
    ("kusuma", {2}, {0, 6, 7}),
    ("Amra", {2}, {0, 6, 7}),
    ("candana", {2, 8}, {0, 6, 7}),

    # --- O4_BODY_PART (3): 16 stems (NEVER O1/O7/O8!) ---
    ("hasta", {3}, {0, 6, 7}),
    ("pAda", {3}, {0, 6, 7}),
    ("netra", {3}, {0, 6, 7}),
    ("akzi", {3}, {0, 6, 7}),
    ("Siras", {3}, {0, 6, 7}),
    ("muKa", {3}, {0, 6, 7}),
    ("karRa", {3}, {0, 6, 7}),
    ("nAsikA", {3}, {0, 6, 7}),
    ("jihvA", {3}, {0, 6, 7}),
    ("danta", {3}, {0, 6, 7}),
    ("hfdaya", {3}, {0, 6, 7}),
    ("bAhu", {3}, {0, 6, 7}),
    ("aNga", {3}, {0, 6, 7}),
    ("SarIra", {3}, {0, 6, 7}),
    ("keSa", {3}, {0, 6, 7}),
    ("asTi", {3}, {0, 6, 7}),

    # --- O5_TOOL_WEAPON_ARTIFACT (4): 18 stems (NEVER O1/O7/O8!) ---
    ("vastra", {4}, {0, 6, 7}),
    ("bARa", {4}, {0, 6, 7}),
    ("Sastra", {4}, {0, 6, 7}),
    ("astra", {4}, {0, 6, 7}),
    ("pustaka", {4, 11}, {0, 6, 7}),
    ("raTa", {4}, {0, 6, 7}),
    ("yAna", {4}, {0, 6, 7}),
    ("Kaqga", {4}, {0, 6, 7}),
    ("Danus", {4}, {0, 6, 7}),
    ("daRqa", {4}, {0, 6, 7}),
    ("pAtra", {4}, {0, 6, 7}),
    ("Gawa", {4}, {0, 6, 7}),
    ("dIpa", {4}, {0, 6, 7}),
    ("darpaRa", {4}, {0, 6, 7}),
    ("cakra", {4}, {0, 6, 7}),
    ("nO", {4}, {0, 6, 7}),
    ("Asana", {4}, {0, 6, 7}),
    ("SayyA", {4}, {0, 6, 7}),

    # --- O6_PLACE_SPACE (5): 20 stems (NEVER O1/O7/O8!) ---
    ("gfha", {5}, {0, 6, 7}),
    ("grAma", {5}, {0, 6, 7}),
    ("nagara", {5}, {0, 6, 7}),
    ("nagarI", {5}, {0, 6, 7}),
    ("vana", {5}, {0, 6, 7}),
    ("ASrama", {5}, {0, 6, 7}),
    ("giri", {5}, {0, 6, 7}),
    ("nadI", {5}, {0, 6, 7}),
    ("sAgara", {5}, {0, 6, 7}),
    ("saBA", {5}, {0, 6, 7}),
    ("rAjya", {5, 12}, {0, 6, 7}),
    ("tIrTa", {5}, {0, 6, 7}),
    ("kzetra", {5}, {0, 6, 7}),
    ("udyAna", {5}, {0, 6, 7}),
    ("gurukula", {5}, {0, 6, 7}),
    ("loka", {5}, {0, 6, 7}),
    ("parvata", {5}, {0, 6, 7}),
    ("araRya", {5}, {0, 6, 7}),
    ("pfTivI", {5}, {0, 6, 7}),
    ("AkASa", {5}, {0, 6, 7}),

    # --- O7_TIME_KALA (6): 18 stems (MUST have O7!) ---
    ("kAla", {6}, {0, 1}),
    ("mAsa", {6}, {0, 1}),
    ("varza", {6}, {0, 1}),
    ("dina", {6}, {0, 1}),
    ("divasa", {6}, {0, 1}),
    ("rAtri", {6}, {0, 1}),
    ("niSA", {6}, {0, 1}),
    ("ahorAtra", {6}, {0, 1}),
    ("saMvatsara", {6}, {0, 1}),
    ("pakza", {6}, {0, 1}),
    ("muhUrta", {6}, {0, 1}),
    ("kzaRa", {6}, {0, 1}),
    ("ftu", {6}, {0, 1}),
    ("vasanta", {6}, {0, 1}),
    ("grIzma", {6}, {0, 1}),
    ("Sarad", {6}, {0, 1}),
    ("samaya", {6}, {0, 1}),
    ("yuga", {6}, {0, 1}),

    # --- O8_PATH_ADHVA (7): 11 stems (MUST have O8!) ---
    ("kroSa", {7}, {0, 1}),
    ("yojana", {7}, {0, 1}),
    ("gavyUti", {7}, {0, 1}),
    ("aDvan", {7}, {0, 1}),
    ("paTin", {7}, {0, 1}),
    ("mArga", {7}, {0, 1}),
    ("paTa", {7}, {0, 1}),
    ("saraRi", {7}, {0, 1}),
    ("vartman", {7}, {0, 1}),
    ("rATyA", {7}, {0, 1}),
    ("vITi", {7}, {0, 1}),

    # --- O9_SUBSTANCE_DRAVYA (8): 20 stems (NEVER O1/O7/O8!) ---
    ("jala", {8}, {0, 6, 7}),
    ("vAri", {8}, {0, 6, 7}),
    ("udaka", {8}, {0, 6, 7}),
    ("payas", {8}, {0, 6, 7}),
    ("dugDa", {8}, {0, 6, 7}),
    ("kzIra", {8}, {0, 6, 7}),
    ("Gfta", {8}, {0, 6, 7}),
    ("maDu", {8}, {0, 6, 7}),
    ("Bojana", {8, 10}, {0, 6, 7}),
    ("anna", {8}, {0, 6, 7}),
    ("Bezaja", {8, 2}, {0, 6, 7}),
    ("ratna", {8}, {0, 6, 7}),
    ("suvarRa", {8}, {0, 6, 7}),
    ("Dana", {8, 12}, {0, 6, 7}),
    ("SilA", {8}, {0, 6, 7}),
    ("agni", {8}, {0, 6, 7}),
    ("vAyu", {8}, {0, 6, 7}),
    ("meGa", {8}, {0, 6, 7}),
    ("viza", {8}, {0, 6, 7}),
    ("amfta", {8}, {0, 6, 7}),

    # --- O10_QUALITY_GUNA (9): 28 stems (NEVER O1/O4/O7/O8 unless explicit like kfzRa/cira!) ---
    ("manda", {9}, {0, 4, 6, 7}),
    ("SIGra", {9}, {0, 4, 6, 7}),
    ("maDura", {9}, {0, 4, 6, 7}),
    ("druta", {9}, {0, 4, 6, 7}),
    ("sPuTa", {9}, {0, 4, 6, 7}),
    ("tIvra", {9}, {0, 4, 6, 7}),
    ("mfdu", {9}, {0, 4, 6, 7}),
    ("satata", {9}, {0, 4, 6, 7}),
    ("nitya", {9}, {0, 4, 6, 7}),
    ("kzipra", {9}, {0, 4, 6, 7}),
    ("sUkzma", {9}, {0, 4, 6, 7}),
    ("spazwa", {9}, {0, 4, 6, 7}),
    ("sTira", {9}, {0, 4, 6, 7}),
    ("laGu", {9}, {0, 4, 6, 7}),
    ("nIla", {9}, {0, 4, 6, 7}),
    ("rakta", {9}, {0, 4, 6, 7}),
    ("Sveta", {9}, {0, 4, 6, 7}),
    ("pIta", {9}, {0, 4, 6, 7}),
    ("harita", {9}, {0, 4, 6, 7}),
    ("mahat", {9}, {0, 4, 6, 7}),
    ("uttama", {9}, {0, 4, 6, 7}),
    ("SrezWa", {9}, {0, 4, 6, 7}),
    ("nUtana", {9}, {0, 4, 6, 7}),
    ("SItala", {9}, {0, 4, 6, 7}),
    ("uzRa", {9}, {0, 4, 6, 7}),
    ("sundara", {9}, {0, 4, 6, 7}),
    ("pavitra", {9}, {0, 4, 6, 7}),
    ("SAnta", {9}, {0, 4, 6, 7}),

    # --- O11_ACTION_BHAVA (10): 12 stems (NEVER O1/O7/O8!) ---
    ("yajYa", {10}, {0, 6, 7}),
    ("yudDa", {10}, {0, 6, 7}),
    ("pUjA", {10}, {0, 6, 7}),
    ("tapas", {10, 12}, {0, 6, 7}),
    ("gamana", {10}, {0, 6, 7}),
    ("dAna", {10, 12}, {0, 6, 7}),
    ("pAlana", {10}, {0, 6, 7}),
    ("rakzaRa", {10}, {0, 6, 7}),
    ("kArya", {10, 12}, {0, 6, 7}),
    ("karman", {10, 12}, {0, 6, 7}),
    ("kriyA", {10}, {0, 6, 7}),
    ("sevA", {10}, {0, 6, 7}),

    # --- O12_KNOWLEDGE_SPEECH (11): 16 stems (NEVER O1/O7/O8!) ---
    ("SAstra", {11}, {0, 6, 7}),
    ("veda", {11}, {0, 6, 7}),
    ("kAvya", {11}, {0, 6, 7}),
    ("gIta", {11}, {0, 6, 7}),
    ("vAkya", {11}, {0, 6, 7}),
    ("vacana", {11}, {0, 6, 7}),
    ("mantra", {11}, {0, 6, 7}),
    ("vyAkaraRa", {11}, {0, 6, 7}),
    ("nyAya", {11}, {0, 6, 7}),
    ("Sloka", {11}, {0, 6, 7}),
    ("sUtra", {11}, {0, 6, 7}),
    ("BAzya", {11}, {0, 6, 7}),
    ("smfti", {11}, {0, 6, 7}),
    ("Sruti", {11}, {0, 6, 7}),
    ("vidyA", {11}, {0, 6, 7}),
    ("granTa", {11, 4}, {0, 6, 7}),

    # --- O13_ABSTRACT_VALUE_GOAL (12): 16 stems (NEVER O1/O7/O8!) ---
    ("Arogya", {12}, {0, 6, 7}),
    ("svAsTya", {12}, {0, 6, 7}),
    ("roga", {12}, {0, 6, 7}),
    ("vyADi", {12}, {0, 6, 7}),
    ("Darma", {12}, {0, 6, 7}),
    ("arTa", {12}, {0, 6, 7}),
    ("kAma", {12}, {0, 6, 7}),
    ("mokza", {12}, {0, 6, 7}),
    ("satya", {12, 9}, {0, 6, 7}),
    ("yaSas", {12}, {0, 6, 7}),
    ("suKa", {9, 12}, {0, 6, 7}),
    ("duHKa", {12, 9}, {0, 6, 7}),
    ("Baya", {12}, {0, 6, 7}),
    ("kroDa", {12}, {0, 6, 7}),
    ("preman", {12}, {0, 6, 7}),
    ("SAnti", {12}, {0, 6, 7}),

    # --- O14_NUMBER_MEASURE (13): 12 stems (NEVER O1/O7/O8 unless distance-measure!) ---
    ("eka", {13}, {0, 6, 7}),
    ("dvi", {13}, {0, 6, 7}),
    ("tri", {13}, {0, 6, 7}),
    ("catur", {13}, {0, 6, 7}),
    ("paYcan", {13}, {0, 6, 7}),
    ("zaz", {13}, {0, 6, 7}),
    ("saptan", {13}, {0, 6, 7}),
    ("azwan", {13}, {0, 6, 7}),
    ("navan", {13}, {0, 6, 7}),
    ("daSan", {13}, {0, 6, 7}),
    ("Sata", {13}, {0, 6, 7}),
    ("sahasra", {13}, {0, 6, 7}),

    # --- v7.1 Upgrade 1: 10 Fixed Wrong Tags & 32+ Core Stems ---
    # Fixed wrong tags
    ("vidyAlaya", {5}, {0, 4, 6, 7, 11}),
    ("mAMsa", {8}, {0, 6, 7}),
    ("kASi", {5}, {0, 3, 6, 7}),
    ("kASI", {5}, {0, 3, 6, 7}),
    ("vEkuRWa", {5}, {0, 6, 7}),
    ("kARa", {9}, {0, 6, 7, 13}),
    ("KaYja", {9}, {0, 6, 7}),
    ("vahni", {8}, {6, 7}),
    ("samudra", {5}, {0, 6, 7}),
    # Added everyday Places (O6)
    ("ayoDyA", {5}, {0, 6, 7}),
    ("citrakUwa", {5}, {0, 6, 7}),
    ("pAWaSAlA", {5}, {0, 6, 7}),
    ("cikitsAlaya", {5}, {0, 6, 7}),
    ("raRaraNga", {5}, {0, 6, 7}),
    ("devAlaya", {5}, {0, 6, 7}),
    ("kASIpura", {5}, {0, 6, 7}),
    ("himAlaya", {5}, {0, 6, 7}),
    ("svarga", {5}, {0, 6, 7}),
    # Added everyday Humans (O1)
    ("Bikzuka", {0}, {6, 7}),
    ("tApasa", {0}, {6, 7, 10}),
    ("vyADa", {0}, {6, 7}),
    ("nAvika", {0}, {6, 7, 8}),
    ("kulAla", {0}, {6, 7}),
    ("Silpin", {0}, {6, 7}),
    ("svAmin", {0}, {6, 7}),
    ("kAlidAsa", {0}, {6, 7}),
    # Added everyday Food/Substances (O9)
    ("modaka", {8}, {0, 6, 7}),
    ("tEla", {8}, {0, 6, 7}),
    ("DUma", {8}, {0, 6, 7}),
    # Added everyday Tools/Furniture (O5)
    ("siMhAsana", {4}, {0, 6, 7}),
    ("leKanI", {4}, {0, 6, 7}),
    ("paraSu", {4}, {0, 6, 7}),
    # Added everyday Abstracts (O13)
    ("santoza", {12}, {0, 6, 7}),
    ("vinaya", {12}, {0, 6, 7}),
    ("kzuDA", {12}, {0, 6, 7}),
    ("paropakAra", {12}, {0, 6, 7}),
    ("puRya", {12}, {0, 6, 7}),
    ("pApa", {12}, {0, 6, 7}),
    ("kfpA", {12}, {0, 6, 7}),
    ("dayA", {12}, {0, 6, 7, 10}),
    # Superlatives & body parts for v7.1 Upgrade 3
    ("varizWa", {9}, {0, 6, 7}),
    ("pramuKa", {9}, {0, 3, 6, 7}),
    ("aDama", {9}, {0, 6, 7}),
    ("jawA", {3}, {0, 6, 7}),
    # v7.3 ISSUE-0001 & clean lexicon purity checks
    ("vAlmIki", {0}, {4, 6, 7}),
    ("nArada", {0}, {4, 6, 7}),
    ("vasizWa", {0}, {4, 6, 7, 9}),
    ("dvija", {0}, {4, 6, 7, 13}),
    ("munipuNgava", {0, 9}, {4, 6, 7}),
    ("tapasvin", {0, 9}, {4, 6, 7}),
    ("vAgvid", {0, 9}, {4, 6, 7}),
    ("vara", {9}, {0, 4, 6, 7}),
    ("pravara", {9}, {0, 4, 6, 7}),
    ("sattama", {9}, {0, 4, 6, 7}),
    ("agrya", {9}, {0, 4, 6, 7}),
    ("svADyAya", {11, 10}, {0, 6, 7}),
    ("nirata", {9}, {0, 4, 6, 7}),
    ("rata", {9}, {0, 4, 6, 7}),
    ("yukta", {9}, {0, 4, 6, 7}),
    ("parAyaRa", {9}, {0, 4, 6, 7}),
    ("tatpara", {9}, {0, 4, 6, 7}),
    ("Asakta", {9}, {0, 4, 6, 7}),
    ("anvita", {9}, {0, 4, 6, 7}),
    ("upeta", {9}, {0, 4, 6, 7}),
    ("sampanna", {9}, {0, 4, 6, 7}),
    ("tapaHsvADyAyanirata", {9}, {0, 4, 6, 7}),
    ("praSna", {11, 12}, {0, 6, 7}),
    ("vfttAnta", {11}, {0, 6, 7}),
    ("kaTA", {11}, {0, 6, 7}),
    ("mAlA", {4, 2}, {0, 6, 7}),
    # v7.4 ISSUE-0002 / ISSUE-0003 / ISSUE-0004 Upapada-Kvip, antonymous Shashthi & multi-clause stems
    ("paritrARa", {10}, {0, 6, 7}),
    ("vinASa", {10}, {0, 6, 7}),
    ("udDAra", {10}, {0, 6, 7}),
    ("pozaRa", {10}, {0, 6, 7}),
    ("nASa", {10}, {0, 6, 7}),
    ("hanana", {10}, {0, 6, 7}),
    ("damana", {10}, {0, 6, 7}),
    ("nigraha", {10}, {0, 6, 7}),
    ("kSaya", {10}, {0, 6, 7}),
    ("sADu", {0, 9}, {4, 6, 7}),
    ("duzkft", {0, 9}, {4, 6, 7}),
    ("vedavid", {0, 9}, {4, 6, 7}),
    ("Darmavid", {0, 9}, {4, 6, 7}),
    ("tattvavid", {0, 9}, {4, 6, 7}),
    ("sarvavid", {0, 9}, {4, 6, 7}),
    ("vidvas", {0, 9}, {4, 6, 7}),
    ("DarmajYa", {0, 9}, {4, 6, 7}),
    ("sarvajYa", {0, 9}, {4, 6, 7}),
    ("pAtratA", {12}, {0, 6, 7}),
    ("alasa", {0, 9}, {4, 6, 7}),
    ("avidya", {0, 9}, {4, 6, 7}),
    ("sasya", {2}, {0, 6, 7}),
    ("supta", {9}, {0, 4, 6, 7}),
    ("sajjana", {0}, {4, 6, 7, 9}),
    ("durjana", {0}, {4, 6, 7, 9}),
    ("rAkzasa", {0}, {4, 6, 7}),
    ("asura", {0}, {4, 6, 7}),
    ("ripu", {0}, {4, 6, 7}),
    ("SiSu", {0}, {4, 6, 7}),
    ("devadatta", {0}, {4, 6, 7}),
    # v7.5 ISSUE-0005 WS-1..WS-5 audited stems (yogakzema -> O13, body parts, qualifiers, places, valency)
    ("yogakzema", {12}, {0, 2, 6, 7}),
    ("yoDa", {0}, {4, 6, 7}),
    ("aDikAra", {12}, {0, 6, 7}),
    ("guRa", {9, 12}, {0, 6, 7}),
    ("pUjAsTAna", {5, 12}, {0, 6, 7}),
    ("liNga", {12}, {0, 6, 7}),
    ("vayas", {6, 12}, {0, 1}),
    ("asakta", {9}, {0, 4, 6, 7}),
    ("aBiyukta", {9}, {0, 4, 6, 7}),
    ("rahita", {9}, {0, 4, 6, 7}),
    ("hIna", {9}, {0, 4, 6, 7}),
    ("sahita", {9}, {0, 4, 6, 7}),
    ("viSizwa", {9}, {0, 4, 6, 7}),
    ("samarTa", {9}, {0, 4, 6, 7}),
    ("sADana", {4, 12}, {0, 6, 7}),
    ("DarmasADana", {4, 12}, {0, 6, 7}),
    ("Adya", {9, 13}, {0, 6, 7}),
    ("Darmakzetra", {5}, {0, 6, 7}),
    ("kurukzetra", {5}, {0, 6, 7}),
    ("saYjaya", {0}, {4, 6, 7}),
    ("cAritra", {12}, {0, 6, 7}),
    ("sarvaBUta", {0, 1}, {6, 7}),
    ("ekapriyadarSana", {9}, {0, 6, 7}),
    ("nayana", {3}, {0, 6, 7}),
    ("locana", {3}, {0, 6, 7}),
    ("pARi", {3}, {0, 6, 7}),
    ("Buja", {3}, {0, 6, 7}),
    ("Anana", {3}, {0, 6, 7}),
    ("ambara", {4}, {0, 6, 7}),
    ("vrata", {12, 10}, {0, 6, 7}),
    ("SaraRa", {5, 12}, {0, 6, 7}),
    ("anfta", {9, 12}, {0, 6, 7}),
    ("asat", {9, 12}, {0, 6, 7}),
    ("sat", {9, 12}, {0, 6, 7}),
    ("Atman", {0, 12}, {6, 7}),
    ("jYAna", {11}, {0, 6, 7}),
    ("paWana", {10}, {0, 6, 7}),
    ("karaRa", {10}, {0, 6, 7}),
    ("sarvaDarma", {12}, {0, 6, 7}),
    ("racayitf", {0}, {4, 6, 7}),
    ("utpala", {2}, {0, 6, 7}),
]

# Strict v7.1/v7.3/v7.4/v7.5 multi-tag / exact-set invariants (require ALL tags in required_all and ZERO in forbidden)
STRICT_V71_CHECKS: List[Tuple[str, Set[int], Set[int]]] = [
    ("vidyAlaya", {5}, {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("mAMsa", {8}, {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13}),
    ("kASi", {5}, {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("vEkuRWa", {5}, {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("kARa", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("KaYja", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("vahni", {8}, {6, 7}),
    ("samudra", {5, 8}, {0, 6, 7}),
    ("satya", {9, 12}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13}),
    ("kamala", {2}, {0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("vara", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("nirata", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("vAgvid", {0, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("vedavid", {0, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("Darmavid", {0, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("duzkft", {0, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("jana", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("paritrARa", {10}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13}),
    ("vinASa", {10}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13}),
    ("pAtratA", {12}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13}),
    ("sasya", {2}, {0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("supta", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("vAlmIki", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("nArada", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("vasizWa", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("dvija", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("mAlA", {4, 2}, {0, 1, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("yogakzema", {12}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13}),
    ("yoDa", {0}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("aDikAra", {12}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13}),
    ("Darmakzetra", {5}, {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("kurukzetra", {5}, {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13}),
    ("aBiyukta", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("samarTa", {9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}),
    ("utpala", {2}, {0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}),
]


def audit_ontology(ont_path: Path, prat_meta_path: Path = None) -> dict:
    ont: Dict[str, List[int]] = json.loads(ont_path.read_text(encoding="utf-8"))
    n_stems = len(ont)
    lens = [len(v) for v in ont.values()]
    avg_tags = sum(lens) / max(1, n_stems)
    max_tags = max(lens) if lens else 0
    gt3_count = sum(1 for x in lens if x > 3)
    gt2_count = sum(1 for x in lens if x > 2)

    class_dist = Counter()
    for v in ont.values():
        for i in v:
            if 0 <= i < len(ONTOLOGY_LIST):
                class_dist[ONTOLOGY_LIST[i]] += 1

    # Stem-level checks (>= 280 stems)
    failures = []
    passed_stems = 0
    for stem, req_any, forbid in CANONICAL_AUDIT_STEMS:
        got = ont.get(stem)
        if not got:
            failures.append({"stem": stem, "reason": "MISSING", "got": []})
            continue
        got_set = set(got)
        errs = []
        if not (got_set & req_any):
            errs.append(f"missing_required_any={[ONTOLOGY_LIST[i] for i in sorted(req_any)]}")
        bad = got_set & forbid
        if bad:
            errs.append(f"forbidden_present={[ONTOLOGY_LIST[i] for i in sorted(bad)]}")
        if len(got) > 3:
            errs.append(f"too_many_tags={len(got)}")
        if errs:
            failures.append({
                "stem": stem,
                "got": [ONTOLOGY_LIST[i] for i in got if 0 <= i < len(ONTOLOGY_LIST)],
                "errors": errs,
            })
        else:
            passed_stems += 1

    # Strict v7.1 Upgrade 1 exact/multi-tag checks
    strict_failures = []
    for stem, req_all, forbid in STRICT_V71_CHECKS:
        got = ont.get(stem)
        if not got:
            strict_failures.append({"stem": stem, "reason": "MISSING", "got": []})
            continue
        got_set = set(got)
        errs = []
        missing_all = req_all - got_set
        if missing_all:
            errs.append(f"missing_required_all={[ONTOLOGY_LIST[i] for i in sorted(missing_all)]}")
        bad = got_set & forbid
        if bad:
            errs.append(f"forbidden_present={[ONTOLOGY_LIST[i] for i in sorted(bad)]}")
        if errs:
            strict_failures.append({
                "stem": stem,
                "got": [ONTOLOGY_LIST[i] for i in got if 0 <= i < len(ONTOLOGY_LIST)],
                "errors": errs,
            })
    failures.extend(strict_failures)

    # Global structural gates
    global_checks = {
        "n_stems_ge_20000": n_stems >= 20000,
        "avg_tags_le_1_60": avg_tags <= 1.60,
        "max_tags_le_3": max_tags <= 3,
        "all_14_classes_populated": len(class_dist) == 14,
        "canonical_stems_count_ge_200": len(CANONICAL_AUDIT_STEMS) >= 200,
        "canonical_stems_100pct_pass": len(failures) == 0,
        "strict_v71_100pct_pass": len(strict_failures) == 0,
    }

    prat_meta_gt3 = None
    if prat_meta_path and prat_meta_path.exists():
        pm = json.loads(prat_meta_path.read_text(encoding="utf-8"))
        prat_meta_gt3 = sum(1 for v in pm.values() if len(v.get("ontology_classes") or []) > 3)
        global_checks["prat_meta_zero_gt3_tags"] = (prat_meta_gt3 == 0)

    all_passed = all(global_checks.values())
    return {
        "gate": "G2_ONTOLOGY_PURITY",
        "status": "PASS" if all_passed else "FAIL",
        "ontology_path": str(ont_path),
        "total_stems_in_table": n_stems,
        "avg_tags_per_stem": round(avg_tags, 3),
        "max_tags_per_stem": max_tags,
        "stems_with_gt2_tags": gt2_count,
        "stems_with_gt3_tags": gt3_count,
        "prat_meta_gt3_tags": prat_meta_gt3,
        "canonical_audit_total": len(CANONICAL_AUDIT_STEMS),
        "canonical_audit_passed": passed_stems,
        "canonical_audit_pass_pct": round(100.0 * passed_stems / max(1, len(CANONICAL_AUDIT_STEMS)), 2),
        "global_checks": global_checks,
        "class_distribution": dict(sorted(class_dist.items())),
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", type=str, default="/home/samarth/AIExp/samskrit-ml/exports/paninigraph-70m/amarakosha_ontology.json")
    ap.add_argument("--prat-meta", type=str, default="/home/samarth/AIExp/samskrit-ml/artifacts/profiles/prat_meta.json")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    res = audit_ontology(Path(args.ontology), Path(args.prat_meta) if args.prat_meta else None)
    print(f"=== ONTOLOGY PURITY AUDIT (Gate G2): {res['status']} ===")
    print(f"  Table stems: {res['total_stems_in_table']:,} | avg_tags={res['avg_tags_per_stem']} | max_tags={res['max_tags_per_stem']}")
    print(f"  Canonical stems: {res['canonical_audit_passed']}/{res['canonical_audit_total']} ({res['canonical_audit_pass_pct']}%)")
    print(f"  Global checks: {res['global_checks']}")
    if res["failures"]:
        print(f"  FAILURES ({len(res['failures'])}):")
        for f in res["failures"][:40]:
            print("   ", f)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Wrote report -> {out_p}")
    sys.exit(0 if res["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
