"""Stage 1: Clean, fix typos, deduplicate, and route Zoology Museum records."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from .config import INPUT_CSV, sanitize_folder_name, slugify

logger = logging.getLogger(__name__)

# Known phylum/group typo corrections
PHYLUM_FIXES: dict[str, str] = {
    "PHYLUM REPTALIA": "PHYLUM REPTILIA",
    "PHYLUM COELENTERETA": "PHYLUM COELENTERATA",
    "PHYLUM ARTHOPODA": "PHYLUM ARTHROPODA",
    "PHYLUM PLATYHELMINTHIS": "PHYLUM PLATYHELMINTHES",
    "PHYLUM ASCHELMINTHIS": "PHYLUM ASCHELMINTHES",
    "PHYLUM ECHINODERM": "PHYLUM ECHINODERMATA",
}

# Embedded catalog cross-references such as "(also in 203,234,230)", "(see271)", "(SEE 183)"
_CATALOG_NOTE_RE = re.compile(
    r"\s*\(\s*(?:also\s+in|see)\s*[^)]*\)",
    flags=re.IGNORECASE,
)

# Priority order when deduplicating an item that appears in multiple Section_Types
_SECTION_PRIORITY = {
    "Specimen": 0,
    "Model": 1,
    "Box Specimen": 2,
    "Chart": 3,
}

# Word-boundary regex patterns for concepts, processes, organelles, posters, and system charts
_CONCEPT_PATTERNS = (
    r"\bmitosis\b",
    r"\bmeiosis\b",
    r"\bcell division\b",
    r"\bcell membrane\b",
    r"\bcell wall\b",
    r"\btypical cell\b",
    r"\bultra ?structure\b",
    r"\bendoplasmic reticulum\b",
    r"\bgolgi\b",
    r"\bmitochondria\b",
    r"\bnucleus\b",
    r"\bmicroscope\b",
    r"\bisotopes?\b",
    r"\bvermicompost\b",
    r"\bchromosome\b",
    r"\bchromosomes\b",
    r"\blife cycle\b",
    r"\blife history\b",
    r"\bcycle\b",
    r"\bdevelopment of\b",
    r"\bchick development\b",
    r"\bearly development\b",
    r"\bcanal system\b",
    r"\bdigestive system\b",
    r"\brespiratory system\b",
    r"\bcirculatory system\b",
    r"\bexcretory system\b",
    r"\bendocrine system\b",
    r"\bnervous system\b",
    r"\breproductive system\b",
    r"\breproductuve system\b",
    r"\burino ?genital\b",
    r"\bvascular system\b",
    r"\barterial system\b",
    r"\bvenous system\b",
    r"\bcerebral\b",
    r"\bcranial nerves\b",
    r"\bcomparative study\b",
    r"\banatomy\b",
    r"\bexternals\b",
    r"\bexternal features?\b",
    r"\breproduction\b",
    r"\bhistology\b",
    r"\bhistological\b",
    r"\bevolution\b",
    r"\bevolutoin\b",
    r"\bfood web\b",
    r"\bfood chain\b",
    r"\becosystem\b",
    r"\bgametogenesis\b",
    r"\bspermatogenesis\b",
    r"\boogenesis\b",
    r"\bfertilization\b",
    r"\bcleavage\b",
    r"\bgastrulation\b",
    r"\bembryology\b",
    r"\bmetamorphosis\b",
    r"\badaptive radiation\b",
    r"\bmimicry\b",
    r"\bmigration\b",
    r"\bblood groups?\b",
    r"\bneuron\b",
    r"\bsynapse\b",
    r"\bnephron\b",
    r"\bsarcomere\b",
    r"\bdna\b",
    r"\brna\b",
    r"\btranscription\b",
    r"\btranslation\b",
    r"\bprotein synthesis\b",
    r"\bmendel\b",
    r"\blinkage\b",
    r"\bcrossing over\b",
    r"\bmutation\b",
    r"\bpedigree\b",
    r"\becological\b",
    r"\bpollution\b",
    r"\bnitrogen cycle\b",
    r"\bcarbon cycle\b",
    r"\bwater cycle\b",
    r"\bdissection of\b",
    r"\bts of\b",
    r"\bt\.s\.? of\b",
    r"\b-?ts\b",
    r"\bls of\b",
    r"\bl\.s\.? of\b",
    r"\bsection of\b",
    r"\bpart\s*-\s*i+\b",
    r"\bsense organs?\b",
    r"\bmouth parts?\b",
    r"\bappendages of\b",
    r"\bstructure\s*&\s*biology\b",
    r"\b-structure\b",
    r"\bpathogenic protozoa\b",
    r"\bfishery resour[cs]es?\b",
    r"\breef fishes\b",
    r"\bornamental fishes\b",
    r"\bcorangids\b",
    r"\bsoft corals and sea plants\b",
    r"\bcephalopod fauna\b",
    r"\bplanktonic.*rotifers\b",
    r"\bexotic marine molluscan shells\b",
    r"\bdifferent types of\b",
    r"\bplacenta types\b",
)

# Word-boundary regex patterns for anatomical models, osteology, organs, or box collections
_ANATOMY_PATTERNS = (
    r"\bskull\b",
    r"\bskeleton\b",
    r"\bheart\b",
    r"\bbrain\b",
    r"\beye\b",
    r"\beye ball\b",
    r"\bear\b",
    r"\bhand\b",
    r"\bjaw\b",
    r"\bkidney\b",
    r"\bknee bone\b",
    r"\blarynx\b",
    r"\bliver\b",
    r"\blungs\b",
    r"\bskin model\b",
    r"\bstomach\b",
    r"\bbuccal cavity\b",
    r"\bpancreas\b",
    r"\bsmall intestine\b",
    r"\bcolon of\b",
    r"\bappendix of\b",
    r"\bair bladder\b",
    r"\bvertebra\w*\b",
    r"\bg[ui]?rdles?\b",
    r"\bfore ?limbs?\b",
    r"\bhind ?limbs?\b",
    r"\bosteology\b",
    r"\bcollection of\b",
    r"\breproductive system\b",
    r"\bdigestive system\b",
    r"\bexcretory system\b",
    r"\burinogenital system\b",
    r"\bdisarticulated\b",
    r"\bbone\b",
    r"\bbeaks?\b",
    r"\bclaws?\b",
    r"\bhorns?\b",
    r"\bteeth\b",
    r"\btooth\b",
    r"\btongue\b",
    r"\bgizzard\b",
    r"\bwing\b",
    r"\bcarapace\b",
    r"\bplastron\b",
    r"\borgan\b",
    r"\bembryo\b",
    r"\bplacenta\b",
    r"\bvisceral\b",
    r"\bshell of\b",
    r"\beggs of\b",
    r"\bheads and legs\b",
    r"\bfish tail\b",
    r"\btearing type\b",
    r"\bcrushing type\b",
    r"\bcatching type\b",
    r"\boatching type\b",
)

_CONCEPT_RE = re.compile("|".join(_CONCEPT_PATTERNS), flags=re.IGNORECASE)
_ANATOMY_RE = re.compile("|".join(_ANATOMY_PATTERNS), flags=re.IGNORECASE)


def clean_item_name(raw_name: str) -> str:
    """Strip catalog notes and normalize whitespace without destroying species text."""
    text = str(raw_name or "").strip()
    text = _CATALOG_NOTE_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" ,;.")
    return text


def clean_phylum(raw_phylum: str) -> str:
    """Normalize whitespace and correct known phylum spelling errors."""
    text = re.sub(r"\s+", " ", str(raw_phylum or "").strip()).upper()
    return PHYLUM_FIXES.get(text, text)


def route_track(clean_name: str, section_type: str, phylum: str) -> str:
    """Assign each canonical entity to Species, Anatomy_Model, or Chart_Concept."""
    name_l = clean_name.lower()
    sec_l = str(section_type or "").strip().lower()
    phy_l = str(phylum or "").strip().lower()

    # Box specimens are comparative osteology/collections except single whole species (e.g., VARANUS)
    if sec_l == "box specimen":
        if any(k in name_l for k in ("collection", "osteology", "skeleton", "type", "girdle", "vertebra", "limb")):
            return "Anatomy_Model"
        return "Species"

    # Charts: biological concepts/processes/organ-system diagrams -> Chart_Concept;
    # skeletal/organ charts -> Anatomy_Model; single-species charts -> Species
    if sec_l == "chart":
        if _CONCEPT_RE.search(name_l):
            return "Chart_Concept"
        if _ANATOMY_RE.search(name_l):
            return "Anatomy_Model"
        return "Species"

    # Physical models: anatomical/organ/skeletal models -> Anatomy_Model;
    # concept models (DNA, cell division, isotopes, posters) -> Chart_Concept;
    # whole-organism models (e.g. MONGOOSE, RABBIT, EARTHWORM) -> Species
    if sec_l == "model":
        if "skull" in phy_l or "skeleton" in phy_l or _ANATOMY_RE.search(name_l):
            return "Anatomy_Model"
        if _CONCEPT_RE.search(name_l):
            return "Chart_Concept"
        return "Species"

    # Wet/dry Specimens: most are Species, but organ/embryo/life-cycle entries route specifically
    if _CONCEPT_RE.search(name_l):
        return "Chart_Concept"
    if _ANATOMY_RE.search(name_l):
        return "Anatomy_Model"
    return "Species"


def load_and_clean_catalog(csv_path: Path = INPUT_CSV) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 519-row catalog, return (raw_df_with_keys, unique_canonical_df)."""
    raw_df = pd.read_csv(csv_path)
    raw_df["Record_ID"] = raw_df["Record_ID"].astype(int)
    raw_df["Clean_Item_Name"] = raw_df["Item_Name"].apply(clean_item_name)
    raw_df["Canonical_Key"] = raw_df["Clean_Item_Name"].str.lower().str.strip()
    raw_df["Clean_Phylum"] = raw_df["Phylum_or_Group"].apply(clean_phylum)
    raw_df["Section_Type_Clean"] = raw_df["Section_Type"].astype(str).str.strip()

    records: list[dict[str, object]] = []
    for canonical_key, group in raw_df.groupby("Canonical_Key", sort=True):
        # Choose representative row preferring Specimen > Model > Box Specimen > Chart
        sorted_group = group.assign(
            _prio=group["Section_Type_Clean"].map(lambda s: _SECTION_PRIORITY.get(s, 99))
        ).sort_values(["_prio", "Record_ID"])
        rep = sorted_group.iloc[0]

        record_ids = sorted(group["Record_ID"].astype(int).tolist())
        clean_name = str(rep["Clean_Item_Name"])
        section_type = str(rep["Section_Type_Clean"])
        phylum = str(rep["Clean_Phylum"])
        track = route_track(clean_name, section_type, phylum)

        records.append(
            {
                "Canonical_Key": canonical_key,
                "Record_IDs": ",".join(str(rid) for rid in record_ids),
                "Occurrence_Count": len(record_ids),
                "Clean_Item_Name": clean_name,
                "Section_Type": section_type,
                "Section_Folder": sanitize_folder_name(section_type, "Specimen"),
                "Clean_Phylum": phylum,
                "Phylum_Folder": sanitize_folder_name(phylum, "UNSPECIFIED"),
                "Track": track,
                "Slug": slugify(clean_name),
            }
        )

    unique_df = pd.DataFrame(records).sort_values("Canonical_Key").reset_index(drop=True)
    logger.info(
        "Stage 1 cleaning complete: %d raw rows -> %d unique canonical items (Tracks: %s)",
        len(raw_df),
        len(unique_df),
        unique_df["Track"].value_counts().to_dict(),
    )
    return raw_df, unique_df
