"""Phase 2: Scientific identity resolution, anatomical decomposition, and query builder."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Any

import httpx

from src.taxonomy import (
    GBIF_MATCH_URL,
    GBIF_SEARCH_URL,
    KNOWN_TAXON_FIXES,
    MUSEUM_TO_GBIF_PHYLUM,
    _clean_taxon_query,
    _phylum_matches,
)
from .models import (
    AssetClass,
    ExcelReferenceRow,
    IdentityType,
    NormalizedSpecimenRecord,
    ResolutionStatus,
)
from .store import CurationStore

logger = logging.getLogger(__name__)


@dataclass
class GBIFStats:
    """Tracks live vs. cached GBIF calls and error outcomes."""

    live_requests: int = 0
    cache_hits: int = 0
    errors: int = 0
    matches: int = 0
    synonyms_resolved: int = 0
    error_messages: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Controlled Taxonomic Helpers (never invent missing scientific species!)
# ---------------------------------------------------------------------------

# Expected GBIF classes for Chordate museum sub-sections (catches misfiled Bats/Turtles/Rays)
MUSEUM_TO_GBIF_CLASS: dict[str, set[str]] = {
    "PHYLUM PISCES": {"Actinopterygii", "Elasmobranchii", "Holocephali", "Petromyzonti", "Myxini", "Teleostei", "Chondrichthyes"},
    "PHYLUM AMPHIBIA": {"Amphibia"},
    "PHYLUM REPTILIA": {"Reptilia", "Testudines", "Squamata", "Crocodylia"},
    "PHYLUM REPTALIA": {"Reptilia", "Testudines", "Squamata", "Crocodylia"},
    "PHYLUM AVES": {"Aves"},
    "SPECIMEN OF AVES": {"Aves"},
    "SPECIMEN OF MAMMALS": {"Mammalia"},
}

# Spelling / obsolete-genus repairs where a specific taxon IS clearly intended
SPELLING_AND_SYNONYM_REPAIRS: dict[str, str] = {
    **KNOWN_TAXON_FIXES,
    "amphioxus": "Branchiostoma",
    "amphioxius": "Branchiostoma",
    "chameleon": "Chamaeleo",
    "dinosarous": "Dinosauria",
    "dryopsis": "Ahaetulla",
    "eurasian golden oriole": "Oriolus oriolus",
    "exocetus": "Exocoetus",
    "hemiramphus": "Hemiramphus",
    "krait bungarus": "Bungarus",
    "large amphipoda": "Amphipoda",
    "leeches": "Hirudinidae",
    "liverfluke": "Fasciola",
    "mylobates": "Myliobatis",
    "ophidia": "Serpentes",
    "ophiocephalus": "Channa",
    "physalia": "Physalia",
    "scoliodon": "Scoliodon",
    "seaurchin": "Echinoidea",
    "teleostei diodon": "Diodon",
    "teleost": "Teleostei",
    "teleostet": "Teleostei",
    "varanus": "Varanus",
}

# Broad vernacular organism terms -> honest higher-rank taxon + ambiguity flag
# Never converts a broad vernacular term into a guessed species binomial.
BROAD_VERNACULAR_TAXA: dict[str, tuple[str, str, bool]] = {
    # key -> (gbif_query_taxon, display_common_name, is_ambiguous_vernacular)
    "sponge": ("Porifera", "sponge", True),
    "sycon sponge": ("Sycon", "sycon sponge", False),
    "starfish": ("Asteroidea", "starfish", True),
    "feather star": ("Crinoidea", "feather star", True),
    "sea anemone": ("Actiniaria", "sea anemone", True),
    "coral": ("Anthozoa", "coral", True),
    "corals": ("Anthozoa", "coral", True),
    "tapeworm": ("Cestoda", "tapeworm", True),
    "liverfluke": ("Fasciola", "liver fluke", False),
    "earthworm": ("Lumbricidae", "earthworm", True),
    "leech": ("Hirudinidae", "leech", True),
    "butterfly": ("Lepidoptera", "butterfly", True),
    "moth": ("Lepidoptera", "moth", True),
    "housefly": ("Musca domestica", "housefly", False),
    "wasp": ("Vespidae", "wasp", True),
    "cicada": ("Cicadidae", "cicada", True),
    "dragon fly": ("Odonata", "dragonfly", True),
    "grasshopper": ("Orthoptera", "grasshopper", True),
    "centipede": ("Chilopoda", "centipede", True),
    "millipede": ("Diplopoda", "millipede", True),
    "scorpion": ("Scorpiones", "scorpion", True),
    "crab": ("Decapoda", "crab", True),
    "hermit crab": ("Paguridae", "hermit crab", True),
    "spider crab": ("Majidae", "spider crab", True),
    "prawn": ("Penaeidae", "prawn", True),
    "lobster": ("Nephropidae", "lobster", True),
    "cakeurchin": ("Clypeasteroida", "cake urchin / sand dollar", True),
    "fresh water mussel": ("Unionidae", "freshwater mussel", True),
    "freshwater mussel": ("Unionidae", "freshwater mussel", True),
    "pearl oyster": ("Pinctada", "pearl oyster", False),
    "octopus": ("Octopus", "octopus", True),
    "fish": ("Actinopterygii", "fish", True),
    "shark": ("Selachimorpha", "shark", True),
    "sting ray fish": ("Myliobatiformes", "stingray", True),
    "stingray": ("Myliobatiformes", "stingray", True),
    "eel": ("Anguilliformes", "eel", True),
    "mullet": ("Mugilidae", "mullet", True),
    "tiger shark": ("Galeocerdo cuvier", "tiger shark", False),
    "cat fish (murrel)": ("Channa", "murrel / snakehead", False),
    "frog": ("Anura", "frog", True),
    "bull frog": ("Hoplobatrachus", "bullfrog", True),
    "toad": ("Bufonidae", "toad", True),
    "salamander": ("Caudata", "salamander", True),
    "axolotl": ("Ambystoma mexicanum", "axolotl", False),
    "turtle": ("Testudines", "turtle", True),
    "tortoise": ("Testudinidae", "tortoise", True),
    "crocodile": ("Crocodylidae", "crocodile", True),
    "cobra": ("Elapidae", "cobra", True),
    "viper": ("Viperidae", "viper", True),
    "snake": ("Serpentes", "snake", True),
    "water snake": ("Natricidae", "water snake", True),
    "house lizard": ("Gekkonidae", "house gecko / lizard", True),
    "bird": ("Aves", "bird", True),
    "duck": ("Anatidae", "duck", True),
    "crow": ("Corvus", "crow", True),
    "parrot": ("Psittaciformes", "parrot", True),
    "pigeon": ("Columba", "pigeon", True),
    "owl": ("Strigiformes", "owl", True),
    "robin": ("Turdidae", "robin", True),
    "sparrow": ("Passeridae", "sparrow", True),
    "heron": ("Ardeidae", "heron", True),
    "hoopoe": ("Upupa epops", "hoopoe", False),
    "wood pecker": ("Picidae", "woodpecker", True),
    "bat": ("Chiroptera", "bat", True),
    "mammal": ("Mammalia", "mammal", True),
    "monkey": ("Primates", "monkey", True),
    "mongoose": ("Herpestidae", "mongoose", True),
    "squirrel": ("Sciuridae", "squirrel", True),
    "fox": ("Vulpes", "fox", True),
    "tiger": ("Panthera tigris", "tiger", False),
    "rat": ("Rattus", "rat", True),
    "rabbit": ("Oryctolagus cuniculus", "rabbit", True),
    "rabbits": ("Oryctolagus cuniculus", "rabbit", True),
    "cat": ("Felis catus", "cat", True),
    "dog": ("Canis lupus", "dog", True),
    "horse": ("Equus caballus", "horse", True),
    "pig": ("Sus scrofa", "pig", True),
    "sheep": ("Ovis aries", "sheep", True),
    "goat": ("Capra hircus", "goat", True),
    "cow": ("Bos taurus", "cow", True),
    "lamprey": ("Petromyzontiformes", "lamprey", True),
    "dinosaurs": ("Dinosauria", "dinosaur", True),
    "molluscan": ("Mollusca", "mollusc", True),
    # Unresolveably vague or color-only names
    "white crab": ("Decapoda", "white crab", True),
    "white spotted fish": ("Actinopterygii", "white spotted fish", True),
    "mange robin": ("Copsychus saularis", "magpie-robin (typo)", True),
}

# Anatomical target canonicalization -> (canonical_target, asset_class, synonyms)
ANATOMY_SPECS: list[tuple[re.Pattern[str], str, AssetClass, list[str]]] = [
    (re.compile(r"\binternal structure of .*heart\b", re.I), "heart internal structure", "anatomical_cross_section", ["cardiac cross section", "heart chambers"]),
    (re.compile(r"\bheart and lungs\b", re.I), "heart and lungs", "internal_organ", ["cardiopulmonary anatomy", "thoracic organs"]),
    (re.compile(r"\bheart with valves\b|\bheart chamber\b|\bheart\b", re.I), "heart", "internal_organ", ["cardiac anatomy", "heart chambers"]),
    (re.compile(r"\bliver and pancreas\b", re.I), "liver and pancreas", "internal_organ", ["hepatic and pancreatic anatomy"]),
    (re.compile(r"\bskull\b", re.I), "skull", "skull", ["cranium", "cranial skeleton"]),
    (re.compile(r"\bskeleton\b", re.I), "skeleton", "skeleton", ["osteology", "complete skeleton"]),
    (re.compile(r"\bjaw\b", re.I), "jaw", "skeletal_structure", ["mandible and maxilla", "jawbone"]),
    (re.compile(r"\bknee bone\b", re.I), "knee bone", "bone", ["patella", "knee joint"]),
    (re.compile(r"\bvertebral column\b", re.I), "vertebral column", "skeletal_structure", ["spine", "vertebrae"]),
    (re.compile(r"\bteeth\b|\btooth\b", re.I), "tooth", "skeletal_structure", ["dentition", "dental anatomy"]),
    (re.compile(r"\beye ball\b|\beye\b", re.I), "eye", "anatomical_organ", ["ocular anatomy", "eyeball"]),
    (re.compile(r"\bear\b", re.I), "ear", "anatomical_organ", ["auditory organ", "inner and outer ear"]),
    (re.compile(r"\bhand\b", re.I), "hand", "external_organ", ["manual anatomy", "hand bones and muscles"]),
    (re.compile(r"\bskin\b", re.I), "skin", "anatomical_cross_section", ["integumentary system", "skin cross-section"]),
    (re.compile(r"\bbuccal cavity\b", re.I), "buccal cavity", "external_organ", ["oral cavity", "mouth cavity"]),
    (re.compile(r"\bbrain\b", re.I), "brain", "internal_organ", ["encephalon", "neuroanatomy"]),
    (re.compile(r"\blarynx\b", re.I), "larynx", "internal_organ", ["voice box", "laryngeal anatomy"]),
    (re.compile(r"\bliver\b", re.I), "liver", "internal_organ", ["hepatic anatomy"]),
    (re.compile(r"\blungs\b", re.I), "lungs", "internal_organ", ["pulmonary anatomy"]),
    (re.compile(r"\bstomach\b", re.I), "stomach", "internal_organ", ["gastric anatomy"]),
    (re.compile(r"\bkidney\b", re.I), "kidney", "internal_organ", ["renal anatomy"]),
    (re.compile(r"\bappendix\b", re.I), "appendix", "internal_organ", ["cecal appendix"]),
    (re.compile(r"\bcolon\b", re.I), "colon", "internal_organ", ["large intestine"]),
    (re.compile(r"\bsmall intestine\b", re.I), "small intestine", "internal_organ", ["intestinal anatomy"]),
    (re.compile(r"\bair bladder\b", re.I), "air bladder", "internal_organ", ["swim bladder"]),
    (re.compile(r"\bdigestive system\b", re.I), "digestive system", "internal_organ", ["gastrointestinal tract"]),
    (re.compile(r"\bexcretory system\b", re.I), "excretory system", "internal_organ", ["urinary system"]),
    (re.compile(r"\burinogenital system\b", re.I), "urinogenital system", "internal_organ", ["urogenital anatomy"]),
    (re.compile(r"\breproductive system\b", re.I), "reproductive system", "internal_organ", ["genital anatomy"]),
    (re.compile(r"\bvisceral\b", re.I), "viscera", "internal_organ", ["internal organs"]),
    (re.compile(r"\bembryo with uterus\b|\bembryo\b", re.I), "embryo", "other_biological_structure", ["embryonic specimen"]),
    (re.compile(r"\bplacenta\b", re.I), "placenta", "other_biological_structure", ["placental anatomy"]),
    (re.compile(r"\breproduction\b", re.I), "reproductive anatomy", "internal_organ", ["reproductive tract"]),
    (re.compile(r"\beggs\b", re.I), "eggs", "other_biological_structure", ["egg clutch"]),
    (re.compile(r"\bshell\b|\bshells\b", re.I), "shell", "external_organ", ["calcareous shell", "cuttlebone"]),
    (re.compile(r"\btail\b", re.I), "tail", "external_organ", ["caudal spine", "stingray tail"]),
    (re.compile(r"\bheads and legs\b", re.I), "head and legs", "external_organ", ["avian head and feet"]),
    (re.compile(r"\bbeaks?\b|\btearing type\b|\bcrushing type\b|\bcatching type\b|\boatching type\b", re.I), "beaks", "other_biological_structure", ["avian beak morphology"]),
    (re.compile(r"\bclaws?\b", re.I), "claws", "other_biological_structure", ["avian or mammalian claws"]),
    (re.compile(r"\bfore limb\b|\bhind limb\b|\bg[ui]?rdles?\b", re.I), "limb / girdle osteology", "skeletal_structure", ["comparative osteology"]),
    (re.compile(r"\bdissection\b", re.I), "dissection", "anatomical_cross_section", ["anatomical dissection"]),
]

# Contextual exclusion hints (never blanket-block valid biological terms)
CONTEXTUAL_EXCLUSIONS: dict[str, list[str]] = {
    "heart": ["decorative golden heart", "valentine heart", "jewelry heart", "love emoji"],
    "eye": ["cyberpunk character", "robot character", "game character", "anime character"],
    "ear": ["fossil cranium unrelated to ear", "anime elf ear"],
    "cobra": ["sports car", "ford mustang cobra", "vehicle"],
    "viper": ["pc radiator", "sports car", "dodge viper", "game weapon"],
    "wasp": ["helicopter", "aircraft", "westland wasp"],
    "moth": ["airplane", "biplane", "aircraft"],
    "duck": ["amphibious airplane", "rubber ducky toy"],
    "grasshopper": ["aircraft", "cocktail"],
    "chiton": ["ancient greek garment", "statuette"],
    "sepia": ["film logo", "20th century fox", "photo filter"],
    "hydra": ["mythological dragon", "fictional villain logo"],
    "aphrodite": ["video game character", "marble statue"],
    "solen": ["shipwreck cutlery", "spoon"],
    "earthworm": ["earthworm jim video game"],
    "feather star": ["letter opener", "ornament"],
    "dna": ["drone show", "abstract logo"],
    "beak": ["ceramic pottery vessel"],
}


@dataclass
class DecompositionResult:
    organism_raw: str | None
    anatomical_target: str | None
    asset_class: AssetClass
    anatomical_synonyms: list[str]
    is_human: bool
    is_educational_concept: bool
    is_fossil: bool
    qualifiers: list[str]


def _strip_model_modifiers(text: str) -> tuple[str, list[str]]:
    qualifiers: list[str] = []
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    for pat, qname in (
        (r"\bmale\b", "male"),
        (r"\bfemale\b", "female"),
        (r"\bventral\b", "ventral view"),
        (r"\bdorsal\b", "dorsal view"),
        (r"\bdisarticulated\b", "disarticulated"),
        (r"\bmodel\b", "model"),
        (r"\(life cycle\)|\blife cycle\b", "life cycle"),
        (r"\blarva\b", "larva"),
        (r"\bcolony\b", "colony"),
        (r"\bwith shell\b", "with shell"),
    ):
        if re.search(pat, cleaned, flags=re.I):
            qualifiers.append(qname)
    cleaned = re.sub(r"\s*-\s*ventral\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:model|male|female)\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_,.")
    return cleaned, qualifiers


def decompose_item_name(item_name: str, asset_type: str = "", category: str = "") -> DecompositionResult:
    """Decompose a museum label into organism, anatomical_target, and asset_class."""
    raw = re.sub(r"\s+", " ", str(item_name or "")).strip()
    low = raw.lower()
    cat_low = str(category or "").lower()

    # Check fossils & non-organism educational concepts first
    is_fossil = "archaeopteryx" in low or "dinosar" in low or "dinosaur" in low or "fossil" in low
    if any(k in low for k in ("cell division", "dna model", "comparative tooth study")):
        target = "cell division / mitosis" if "cell" in low else ("DNA double helix" if "dna" in low else "comparative dentition")
        return DecompositionResult(
            organism_raw=None,
            anatomical_target=target,
            asset_class="educational_model",
            anatomical_synonyms=["mitosis" if "cell" in low else ("DNA structure" if "dna" in low else "vertebrate teeth")],
            is_human=False,
            is_educational_concept=True,
            is_fossil=False,
            qualifiers=[],
        )

    # Human reproductive systems (implicit human when in educational models)
    if low in ("female reproductive system", "male reproductive system"):
        return DecompositionResult(
            organism_raw="human",
            anatomical_target=low,
            asset_class="internal_organ",
            anatomical_synonyms=["human reproductive anatomy"],
            is_human=True,
            is_educational_concept=False,
            is_fossil=False,
            qualifiers=["female" if "female" in low else "male"],
        )

    if low == "human anatomy":
        return DecompositionResult(
            organism_raw="human",
            anatomical_target="full body anatomy",
            asset_class="educational_model",
            anatomical_synonyms=["human anatomical model"],
            is_human=True,
            is_educational_concept=False,
            is_fossil=False,
            qualifiers=[],
        )

    stripped, qualifiers = _strip_model_modifiers(raw)
    stripped_low = stripped.lower()

    # Match anatomical target pattern
    matched_spec = None
    for pat, target, aclass, syns in ANATOMY_SPECS:
        m = pat.search(stripped_low)
        if m:
            matched_spec = (m, target, aclass, syns)
            break

    if matched_spec:
        m, target, aclass, syns = matched_spec
        # Extract organism either from "X of Y" or prefix/suffix around matched anatomy
        is_human = bool(re.search(r"\bhuman\b", stripped_low))
        if is_human:
            org = "human"
        else:
            of_match = re.match(r"^(?:.+?)\s+of\s+(.+)$", stripped_low, flags=re.I)
            if of_match:
                org = of_match.group(1).strip()
            else:
                # Remove the matched anatomical phrase and connector words
                remainder = (stripped[:m.start()] + " " + stripped[m.end():]).strip()
                remainder = re.sub(r"\b(internal structure of|with uterus|and|of|in)\b", " ", remainder, flags=re.I)
                org = re.sub(r"\s+", " ", remainder).strip(" -_,.")

        # Special cleanups for labels like "SHEEP PLACENTA", "HERMIT CRAB WITH SHELL", "DENDALIUM SHELL"
        if "hermit crab" in stripped_low:
            org = "hermit crab"
            target = None
            aclass = "whole_organism"
            syns = []
        elif "dendalium shell" in stripped_low:
            org = "Dentalium"
            target = "shell"
            aclass = "external_organ"

        org = re.sub(r"\s+", " ", org).strip()
        is_human = is_human or org.lower() == "human"

        if "anatomy" in low and aclass == "internal_organ":
            pass
        if is_human and target in ("eye", "ear"):
            aclass = "anatomical_organ"

        return DecompositionResult(
            organism_raw=org or None,
            anatomical_target=target,
            asset_class=aclass,
            anatomical_synonyms=list(syns),
            is_human=is_human,
            is_educational_concept=False,
            is_fossil=is_fossil,
            qualifiers=qualifiers,
        )

    # Multi-type museum displays ("DIFFERENT TYPES OF ...")
    diff_match = re.match(r"^different types of\s+(.+)$", stripped_low, flags=re.I)
    if diff_match:
        org = diff_match.group(1).strip()
        return DecompositionResult(
            organism_raw=org,
            anatomical_target=None,
            asset_class="fossil" if is_fossil else "educational_model",
            anatomical_synonyms=[],
            is_human=False,
            is_educational_concept=False,
            is_fossil=is_fossil,
            qualifiers=["comparative_collection"],
        )

    if "exotic marine molluscan shells" in stripped_low:
        return DecompositionResult(
            organism_raw="molluscan",
            anatomical_target="shell",
            asset_class="educational_model",
            anatomical_synonyms=["marine mollusc shells"],
            is_human=False,
            is_educational_concept=False,
            is_fossil=False,
            qualifiers=["comparative_collection"],
        )

    # Life cycle / larva / colony whole organisms
    org_clean = re.sub(r"\s*\(life cycle\)|\blife cycle of\b|\blife cycle\b|\blarva\b|\bcolony\b", "", stripped, flags=re.I)
    org_clean = re.sub(r"\s+", " ", org_clean).strip(" -_,.")
    return DecompositionResult(
        organism_raw=org_clean or stripped,
        anatomical_target=None,
        asset_class="fossil" if is_fossil else ("educational_model" if "life cycle" in low else "whole_organism"),
        anatomical_synonyms=[],
        is_human=False,
        is_educational_concept=False,
        is_fossil=is_fossil,
        qualifiers=qualifiers,
    )


def _is_usable_phase2_match(
    data: dict[str, Any],
    queried_name: str,
    expected_phyla: set[str],
    reject_fuzzy: bool = False,
) -> bool:
    """Validate GBIF match: reject Kingdom fallback and reject HIGHERRANK phylum fallback
    unless the higher taxon name itself (e.g. Porifera, Aves) was explicitly queried."""
    match_type = str(data.get("matchType", "NONE")).upper()
    rank = str(data.get("rank", "")).upper()
    if match_type == "NONE" or rank in {"KINGDOM", ""}:
        return False
    if reject_fuzzy and match_type == "FUZZY":
        return False
    canon = str(data.get("canonicalName") or "").lower().strip()
    if rank in {"PHYLUM", "CLASS"} and canon != queried_name.lower().strip():
        return False
    if expected_phyla and not _phylum_matches(data, expected_phyla):
        return False
    return bool(data.get("usageKey") or canon)

async def _cached_gbif_match(
    client: httpx.AsyncClient,
    store: CurationStore,
    stats: GBIFStats,
    name: str,
) -> dict[str, Any]:
    key = f"match:Animalia:{name.lower().strip()}"
    cached = store.get_gbif_cache(key)
    if cached is not None:
        stats.cache_hits += 1
        return cached
    try:
        stats.live_requests += 1
        resp = await client.get(GBIF_MATCH_URL, params={"name": name, "kingdom": "Animalia"}, timeout=20.0)
        resp.raise_for_status()
        data = resp.json()
        store.set_gbif_cache(key, data)
        return data
    except Exception as exc:
        stats.errors += 1
        stats.error_messages.append(f"match({name}): {type(exc).__name__}: {exc}")
        logger.warning("GBIF match failed for '%s': %s: %s", name, type(exc).__name__, exc)
        return {}


async def _cached_gbif_search(
    client: httpx.AsyncClient,
    store: CurationStore,
    stats: GBIFStats,
    name: str,
    expected_phyla: set[str],
) -> dict[str, Any]:
    key = f"search:Animalia:{name.lower().strip()}"
    cached = store.get_gbif_cache(key)
    if cached is None:
        try:
            stats.live_requests += 1
            resp = await client.get(
                GBIF_SEARCH_URL,
                params={"q": name, "highertaxonKey": "1", "limit": "15"},
                timeout=20.0,
            )
            resp.raise_for_status()
            cached = resp.json()
            store.set_gbif_cache(key, cached)
        except Exception as exc:
            stats.errors += 1
            stats.error_messages.append(f"search({name}): {type(exc).__name__}: {exc}")
            logger.warning("GBIF search failed for '%s': %s: %s", name, type(exc).__name__, exc)
            return {}
    else:
        stats.cache_hits += 1

    results = cached.get("results") or []
    name_l = name.lower().strip()
    cands: list[tuple[int, dict[str, Any]]] = []
    for rec in results:
        if str(rec.get("kingdom") or "") != "Animalia":
            continue
        if str(rec.get("canonicalName") or "").lower().strip() != name_l:
            continue
        rank = str(rec.get("rank") or "").upper()
        if rank == "KINGDOM":
            continue
        phy_ok = _phylum_matches(rec, expected_phyla)
        if expected_phyla and not phy_ok:
            continue
        score = (20 if phy_ok else 0) + (10 if rank in {"GENUS", "SPECIES"} else 3) + (5 if rec.get("taxonomicStatus") == "ACCEPTED" else 2)
        cands.append((score, rec))

    if not cands:
        return {}
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    return {
        "usageKey": best.get("key"),
        "acceptedUsageKey": best.get("acceptedKey"),
        "canonicalName": best.get("canonicalName"),
        "scientificName": best.get("scientificName"),
        "rank": best.get("rank"),
        "kingdom": best.get("kingdom"),
        "phylum": best.get("phylum"),
        "class": best.get("class"),
        "order": best.get("order"),
        "family": best.get("family"),
        "genus": best.get("genus"),
        "status": best.get("taxonomicStatus"),
        "matchType": "SEARCH_EXACT",
    }


async def _cached_gbif_species_by_key(
    client: httpx.AsyncClient,
    store: CurationStore,
    stats: GBIFStats,
    usage_key: int,
) -> dict[str, Any]:
    key = f"species:{usage_key}"
    cached = store.get_gbif_cache(key)
    if cached is not None:
        stats.cache_hits += 1
        return cached
    try:
        stats.live_requests += 1
        resp = await client.get(f"https://api.gbif.org/v1/species/{usage_key}", timeout=15.0)
        if resp.status_code == 200:
            data = resp.json()
            store.set_gbif_cache(key, data)
            return data
    except Exception as exc:
        stats.errors += 1
        stats.error_messages.append(f"species({usage_key}): {type(exc).__name__}: {exc}")
    return {}


async def _cached_gbif_synonyms(
    client: httpx.AsyncClient,
    store: CurationStore,
    stats: GBIFStats,
    usage_key: int,
) -> list[str]:
    key = f"synonyms:{usage_key}"
    cached = store.get_gbif_cache(key)
    if cached is None:
        try:
            stats.live_requests += 1
            resp = await client.get(
                f"https://api.gbif.org/v1/species/{usage_key}/synonyms",
                params={"limit": "10"},
                timeout=15.0,
            )
            if resp.status_code == 200:
                cached = resp.json()
                store.set_gbif_cache(key, cached)
            else:
                return []
        except Exception as exc:
            stats.errors += 1
            stats.error_messages.append(f"synonyms({usage_key}): {type(exc).__name__}: {exc}")
            return []
    else:
        stats.cache_hits += 1

    out: list[str] = []
    for row in (cached.get("results") or [])[:5]:
        cname = str(row.get("canonicalName") or "").strip()
        if cname and cname not in out:
            out.append(cname)
    return out


# ---------------------------------------------------------------------------
# Query & Exclusion Builders
# ---------------------------------------------------------------------------

def build_search_queries(
    original_name: str,
    common_name: str | None,
    accepted_sci: str | None,
    anatomical_target: str | None,
    anatomical_synonyms: list[str],
    synonyms: list[str],
    is_human: bool,
    is_educational_concept: bool,
) -> list[str]:
    queries: list[str] = []

    def add(q: str) -> None:
        qc = re.sub(r"\s+", " ", q).strip()
        if qc and qc.lower() not in {x.lower() for x in queries}:
            queries.append(qc)

    if is_educational_concept:
        if anatomical_target:
            add(anatomical_target)
        add(original_name)
        for s in anatomical_synonyms:
            add(s)
        add(f"{anatomical_target or original_name} educational anatomical model")
        add(f"{anatomical_target or original_name} scientific 3D scan")
        return queries

    # 1. Exact common / clean name
    if common_name and anatomical_target:
        add(f"{common_name} {anatomical_target}")
    elif common_name:
        add(common_name)
    add(original_name)

    # 2. Verified scientific name + anatomical target
    if accepted_sci and anatomical_target:
        add(f"{accepted_sci} {anatomical_target}")
    if accepted_sci and not is_human:
        add(accepted_sci)

    # 3. Synonym combinations
    for syn in synonyms[:2]:
        if anatomical_target:
            add(f"{syn} {anatomical_target}")
        elif not is_human:
            add(syn)

    # 4. Anatomical synonyms
    for asyn in anatomical_synonyms[:2]:
        subj = accepted_sci or common_name or ""
        add(f"{subj} {asyn}".strip())

    # 5. Educational / scientific 3D scan / museum specimen variants
    base_subj = f"{accepted_sci or common_name or original_name} {anatomical_target or ''}".strip()
    if anatomical_target or is_human:
        add(f"{base_subj} educational anatomical model")
    add(f"{base_subj} scientific 3D scan")
    if not is_human:
        add(f"{base_subj} museum digitized specimen")
    return queries


def build_contextual_exclusions(
    original_name: str,
    anatomical_target: str | None,
    common_name: str | None,
    asset_class: AssetClass,
) -> list[str]:
    exclusions: list[str] = ["powerpoint slide", "2d infographic", "game character"]
    tokens = f"{original_name} {anatomical_target or ''} {common_name or ''}".lower()
    for trigger, concepts in CONTEXTUAL_EXCLUSIONS.items():
        if re.search(rf"\b{re.escape(trigger)}\b", tokens):
            exclusions.extend(concepts)
    if asset_class == "skeleton":
        exclusions.append("isolated skull without postcranial skeleton")
    elif asset_class == "skull":
        exclusions.append("full body skin without cranium")
    elif asset_class == "internal_organ":
        exclusions.append("decorative stylized organ")
    return exclusions


# ---------------------------------------------------------------------------
# Main Resolver
# ---------------------------------------------------------------------------

async def resolve_excel_row(
    row: ExcelReferenceRow,
    client: httpx.AsyncClient,
    store: CurationStore,
    stats: GBIFStats,
) -> NormalizedSpecimenRecord:
    """Transform one Excel reference row into a validated NormalizedSpecimenRecord."""

    # 1. Routing exclusions & empty names
    if row.routing_action == "exclude_3d":
        return NormalizedSpecimenRecord(
            reference_id=row.reference_id,
            asset_type=row.asset_type,
            original_name=row.item_name,
            original_category=row.category,
            scrape_target=row.scrape_target,
            search_reference=row.search_reference,
            routing_action="exclude_3d",
            asset_class="educational_model",
            identity_type="chart_reference",
            identity_confidence=1.0,
            evidence=[{"source": "excel_routing", "detail": "2D chart/reference only; excluded from 3D scraping"}],
            resolution_status="NOT_APPLICABLE",
        )

    if row.routing_action == "unsupported_target" or not row.item_name.strip():
        flags = list(row.validation_flags)
        return NormalizedSpecimenRecord(
            reference_id=row.reference_id,
            asset_type=row.asset_type,
            original_name=row.item_name,
            original_category=row.category,
            scrape_target=row.scrape_target,
            search_reference=row.search_reference,
            routing_action=row.routing_action,
            asset_class="other_biological_structure",
            identity_type="unresolved",
            identity_confidence=0.0,
            evidence=[{"source": "excel_validation", "flags": flags}],
            ambiguity_flags=flags,
            resolution_status="UNRESOLVED",
        )

    decomp = decompose_item_name(row.item_name, row.asset_type, row.category)

    # 2. Collection asset routing -> decompose anatomy, mark manual inspection queue
    if row.routing_action == "manual_inspection_queue":
        exclusions = build_contextual_exclusions(
            row.item_name, decomp.anatomical_target, decomp.organism_raw, decomp.asset_class
        )
        return NormalizedSpecimenRecord(
            reference_id=row.reference_id,
            asset_type=row.asset_type,
            original_name=row.item_name,
            original_category=row.category,
            scrape_target=row.scrape_target,
            search_reference=row.search_reference,
            routing_action="manual_inspection_queue",
            normalized_common_name=decomp.organism_raw.lower() if decomp.organism_raw else None,
            anatomical_target=decomp.anatomical_target,
            asset_class=decomp.asset_class,
            identity_type="collection_asset",
            excluded_concepts=exclusions,
            identity_confidence=0.5,
            evidence=[{"source": "excel_routing", "detail": "Collection asset routed to manual inspection queue"}],
            ambiguity_flags=["collection_asset_manual_inspection", *row.validation_flags],
            resolution_status="NOT_APPLICABLE",
        )

    # 3. Educational non-taxonomic concepts (e.g., CELL DIVISION, DNA MODEL)
    if decomp.is_educational_concept:
        queries = build_search_queries(
            row.item_name,
            None,
            None,
            decomp.anatomical_target,
            decomp.anatomical_synonyms,
            [],
            is_human=False,
            is_educational_concept=True,
        )
        exclusions = build_contextual_exclusions(row.item_name, decomp.anatomical_target, None, decomp.asset_class)
        return NormalizedSpecimenRecord(
            reference_id=row.reference_id,
            asset_type=row.asset_type,
            original_name=row.item_name,
            original_category=row.category,
            scrape_target=row.scrape_target,
            search_reference=row.search_reference,
            routing_action=row.routing_action,
            anatomical_target=decomp.anatomical_target,
            asset_class=decomp.asset_class,
            identity_type="educational_concept",
            search_queries=queries,
            excluded_concepts=exclusions,
            identity_confidence=0.95,
            evidence=[{"source": "decomposition", "detail": "Educational non-taxonomic concept"}],
            resolution_status="RESOLVED",
        )

    # 4. Human anatomy classification (separate from zoological species search!)
    if decomp.is_human:
        ambiguities: list[str] = []
        status: ResolutionStatus = "RESOLVED"
        conf = 0.95
        if decomp.anatomical_target == "full body anatomy":
            ambiguities.append("broad_anatomical_subject")
            status = "PARTIALLY_RESOLVED"
            conf = 0.75

        queries = build_search_queries(
            row.item_name,
            "human",
            "Homo sapiens",
            decomp.anatomical_target,
            decomp.anatomical_synonyms,
            ["human"],
            is_human=True,
            is_educational_concept=False,
        )
        exclusions = build_contextual_exclusions(row.item_name, decomp.anatomical_target, "human", decomp.asset_class)
        return NormalizedSpecimenRecord(
            reference_id=row.reference_id,
            asset_type=row.asset_type,
            original_name=row.item_name,
            original_category=row.category,
            scrape_target=row.scrape_target,
            search_reference=row.search_reference,
            routing_action=row.routing_action,
            normalized_common_name="human",
            scientific_name="Homo sapiens",
            accepted_scientific_name="Homo sapiens",
            taxonomic_rank="SPECIES",
            kingdom="Animalia",
            phylum="Chordata",
            taxon_class="Mammalia",
            order="Primates",
            family="Hominidae",
            genus="Homo",
            anatomical_target=decomp.anatomical_target,
            asset_class=decomp.asset_class,
            identity_type="human_anatomy",
            synonyms=["Homo sapiens", "human"],
            search_queries=queries,
            excluded_concepts=exclusions,
            identity_confidence=conf,
            evidence=[{
                "source": "human_anatomy_rule",
                "detail": "Classified as Homo sapiens human anatomy; excluded from zoological GBIF search",
                "qualifiers": decomp.qualifiers,
            }],
            ambiguity_flags=ambiguities,
            resolution_status=status,
        )

    # 5. Zoological organism / anatomical specimen -> GBIF anchored resolution
    org_raw = (decomp.organism_raw or row.item_name).strip()
    org_low = org_raw.lower()
    expected_phyla = MUSEUM_TO_GBIF_PHYLUM.get(row.category.upper().strip(), set())

    gbif_candidates: list[str] = []
    common_name: str | None = None
    ambiguities = list(row.validation_flags)
    is_broad_vernacular = False

    if org_low in BROAD_VERNACULAR_TAXA:
        taxon_q, cname, is_amb = BROAD_VERNACULAR_TAXA[org_low]
        gbif_candidates.append(taxon_q)
        common_name = cname
        is_broad_vernacular = is_amb
        if is_amb:
            ambiguities.append("broad_vernacular_group")
    elif org_low in SPELLING_AND_SYNONYM_REPAIRS:
        gbif_candidates.append(SPELLING_AND_SYNONYM_REPAIRS[org_low])
        gbif_candidates.append(org_raw)
    else:
        gbif_candidates.append(org_raw)
        simplified = _clean_taxon_query(org_raw)
        if simplified and simplified.lower() != org_low:
            gbif_candidates.append(simplified)

    if "comparative_collection" in decomp.qualifiers:
        ambiguities.append("multi_specimen_educational_display")

    best_gbif: dict[str, Any] = {}
    queried_name = ""

    # Try phylum-compatible GBIF match first, then relaxed Animalia, then GBIF /species/search
    for cand in gbif_candidates:
        data = await _cached_gbif_match(client, store, stats, cand)
        if data and _is_usable_phase2_match(data, cand, expected_phyla, reject_fuzzy=is_broad_vernacular):
            best_gbif = data
            queried_name = cand
            break

    if not best_gbif and expected_phyla:
        for cand in gbif_candidates:
            data = await _cached_gbif_match(client, store, stats, cand)
            if data and _is_usable_phase2_match(data, cand, set(), reject_fuzzy=is_broad_vernacular):
                best_gbif = data
                queried_name = cand
                break

    if not best_gbif:
        for cand in gbif_candidates:
            hit = await _cached_gbif_search(client, store, stats, cand, expected_phyla)
            if hit:
                best_gbif = hit
                queried_name = cand
                break

    if not best_gbif and expected_phyla:
        for cand in gbif_candidates:
            hit = await _cached_gbif_search(client, store, stats, cand, set())
            if hit:
                best_gbif = hit
                queried_name = cand
                break

    # Extract taxonomy strictly from GBIF response (never invent missing fields!)
    sci_name: str | None = None
    acc_name: str | None = None
    rank: str | None = None
    kingdom: str | None = None
    phylum: str | None = None
    t_class: str | None = None
    order: str | None = None
    family: str | None = None
    genus: str | None = None
    usage_key: int | None = None
    accepted_key: int | None = None
    synonyms: list[str] = []
    evidence: list[dict[str, Any]] = []

    if best_gbif:
        stats.matches += 1
        usage_key = int(best_gbif["usageKey"]) if best_gbif.get("usageKey") is not None else None
        accepted_key = int(best_gbif["acceptedUsageKey"]) if best_gbif.get("acceptedUsageKey") is not None else usage_key
        sci_name = str(best_gbif.get("canonicalName") or best_gbif.get("scientificName") or "") or None
        acc_data = best_gbif

        if str(best_gbif.get("status") or "").upper() == "SYNONYM" and accepted_key and accepted_key != usage_key:
            fetched_acc = await _cached_gbif_species_by_key(client, store, stats, accepted_key)
            if fetched_acc:
                acc_data = fetched_acc
                stats.synonyms_resolved += 1

        acc_name = str(acc_data.get("canonicalName") or acc_data.get("scientificName") or sci_name or "") or None
        rank = str(acc_data.get("rank") or best_gbif.get("rank") or "") or None
        kingdom = str(acc_data.get("kingdom") or "") or None
        phylum = str(acc_data.get("phylum") or "") or None
        t_class = str(acc_data.get("class") or "") or None
        order = str(acc_data.get("order") or "") or None
        family = str(acc_data.get("family") or "") or None
        genus = str(acc_data.get("genus") or "") or None

        if sci_name and acc_name and sci_name.lower() != acc_name.lower():
            synonyms.append(sci_name)
        if org_low in SPELLING_AND_SYNONYM_REPAIRS and org_raw.lower() != (acc_name or "").lower():
            synonyms.append(org_raw)
        if accepted_key:
            synonyms.extend(await _cached_gbif_synonyms(client, store, stats, accepted_key))

        # Flag if catalogue category disagrees with GBIF phylum or class (do NOT overwrite original_category!)
        expected_classes = MUSEUM_TO_GBIF_CLASS.get(row.category.upper().strip(), set())
        if expected_phyla and phylum and phylum not in expected_phyla:
            ambiguities.append(f"category_taxonomy_mismatch:{row.category}->{phylum}")
        elif expected_classes and t_class and t_class not in expected_classes:
            ambiguities.append(f"category_taxonomy_mismatch:{row.category}->{t_class}")

        evidence.append({
            "source": "gbif_taxon_api",
            "query": queried_name,
            "match_type": best_gbif.get("matchType"),
            "status": best_gbif.get("status"),
            "gbif_usage_key": usage_key,
            "gbif_accepted_key": accepted_key,
            "url": f"https://www.gbif.org/species/{accepted_key}" if accepted_key else "",
        })
    else:
        ambiguities.append("gbif_no_match")
        evidence.append({
            "source": "gbif_taxon_api",
            "query": gbif_candidates,
            "match_type": "NONE",
        })

    # Determine identity_type and resolution_status conservatively
    if not best_gbif:
        identity_type: IdentityType = "unresolved"
        res_status: ResolutionStatus = "UNRESOLVED"
        confidence = 0.2 if common_name else 0.0
    elif decomp.anatomical_target:
        identity_type = "zoological_anatomy"
        if is_broad_vernacular or (rank and rank.upper() in {"PHYLUM", "CLASS", "ORDER"}):
            res_status = "PARTIALLY_RESOLVED"
            confidence = 0.72
        else:
            res_status = "RESOLVED"
            confidence = 0.90
    elif is_broad_vernacular or (rank and rank.upper() in {"PHYLUM", "CLASS", "ORDER"}):
        identity_type = "zoological_higher_taxon"
        res_status = "AMBIGUOUS"
        confidence = 0.55
    else:
        identity_type = "zoological_species"
        if str(best_gbif.get("matchType") or "").upper() == "FUZZY":
            ambiguities.append("gbif_fuzzy_match")
            res_status = "PARTIALLY_RESOLVED"
            confidence = 0.75
        else:
            res_status = "RESOLVED"
            confidence = 0.95 if rank in {"SPECIES", "GENUS"} else 0.80

    queries = build_search_queries(
        row.item_name,
        common_name or org_raw,
        acc_name,
        decomp.anatomical_target,
        decomp.anatomical_synonyms,
        synonyms,
        is_human=False,
        is_educational_concept=False,
    )
    exclusions = build_contextual_exclusions(
        row.item_name, decomp.anatomical_target, common_name or org_raw, decomp.asset_class
    )

    return NormalizedSpecimenRecord(
        reference_id=row.reference_id,
        asset_type=row.asset_type,
        original_name=row.item_name,
        original_category=row.category,
        scrape_target=row.scrape_target,
        search_reference=row.search_reference,
        routing_action=row.routing_action,
        normalized_common_name=common_name or (org_raw.lower() if not acc_name else None),
        scientific_name=sci_name,
        accepted_scientific_name=acc_name,
        taxonomic_rank=rank,
        kingdom=kingdom,
        phylum=phylum,
        taxon_class=t_class,
        order=order,
        family=family,
        genus=genus,
        gbif_usage_key=usage_key,
        gbif_accepted_key=accepted_key,
        anatomical_target=decomp.anatomical_target,
        asset_class=decomp.asset_class,
        identity_type=identity_type,
        synonyms=synonyms,
        search_queries=queries,
        excluded_concepts=exclusions,
        identity_confidence=confidence,
        evidence=evidence,
        ambiguity_flags=ambiguities,
        resolution_status=res_status,
    )
