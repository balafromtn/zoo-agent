"""Phase 3 scientific search query generator built on Phase 2 NormalizedSpecimenRecord."""

from __future__ import annotations

import re

from src.curation.models import NormalizedSpecimenRecord

# Higher-taxon anatomical adjectives for clearer biological queries (e.g. parrot -> avian)
_TAXON_ADJECTIVES: dict[str, list[str]] = {
    "aves": ["avian", "bird"],
    "psittaciformes": ["avian", "bird"],
    "anatidae": ["avian", "waterfowl"],
    "elasmobranchii": ["elasmobranch", "cartilaginous fish"],
    "selachimorpha": ["elasmobranch", "shark"],
    "actinopterygii": ["teleost fish", "bony fish"],
    "amphibia": ["amphibian"],
    "anura": ["amphibian", "anuran"],
    "reptilia": ["reptilian", "reptile"],
    "squamata": ["reptilian", "squamate"],
    "mammalia": ["mammalian", "mammal"],
    "chondrichthyes": ["elasmobranch", "cartilaginous fish"],
}

_ANATOMICAL_EXPANSIONS: dict[str, list[str]] = {
    "heart": ["cardiovascular anatomy", "heart anatomy"],
    "heart internal structure": ["heart chambers anatomy", "cardiac cross section"],
    "eye": ["ocular anatomy", "eyeball cross section"],
    "ear": ["auditory anatomy", "inner ear anatomy"],
    "jaw": ["jaw skeleton", "cranial anatomy"],
    "skull": ["cranium", "cranial anatomy"],
    "skeleton": ["osteology", "skeletal anatomy"],
    "vertebral column": ["vertebrae spine", "axial skeleton"],
    "brain": ["encephalon", "neuroanatomy"],
    "digestive system": ["gastrointestinal tract"],
}


def _clean_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-_/()]+", " ", str(text or ""))).strip()


def build_source_queries(
    identity: NormalizedSpecimenRecord,
    max_queries: int = 4,
) -> list[str]:
    """Generate ordered, non-redundant scientific search queries from a Phase 2 record."""
    queries: list[str] = []

    def add(q: str) -> None:
        qc = re.sub(r"\s+", " ", str(q or "")).strip()
        if qc and qc.lower() not in {x.lower() for x in queries}:
            queries.append(qc)

    common = _clean_phrase(identity.normalized_common_name or "")
    orig = _clean_phrase(identity.original_name)
    acc_sci = _clean_phrase(identity.accepted_scientific_name or "")
    sci = _clean_phrase(identity.scientific_name or "")
    target = _clean_phrase(identity.anatomical_target or "")

    # 1. Human anatomy: keep strictly focused on human / Homo sapiens structures
    if identity.identity_type == "human_anatomy":
        if target and target != "full body anatomy":
            add(f"human {target} anatomical model")
            for exp in _ANATOMICAL_EXPANSIONS.get(identity.anatomical_target or "", []):
                add(f"human {exp}")
            add(f"Homo sapiens {target}")
            add(f"human {target} 3D")
        else:
            add("human anatomy 3D model")
            add("Homo sapiens anatomical model")
        return queries[:max_queries]

    # 2. Educational non-taxonomic concepts (e.g., CELL DIVISION, DNA MODEL)
    if identity.identity_type == "educational_concept":
        for q in identity.search_queries:
            add(_clean_phrase(q))
        if target:
            add(f"{target} 3D model")
        return queries[:max_queries]

    # 3. Zoological anatomy (e.g., PARROT HEART, SHARK JAW, SKULL OF CROCODILE)
    if identity.identity_type == "zoological_anatomy" or target:
        subj = common or acc_sci or orig
        if subj and target:
            add(f"{subj} {target} anatomy 3D")
        if acc_sci and target and acc_sci.lower() != subj.lower():
            add(f"{acc_sci} {target}")
        # Add parent-class anatomical equivalents (e.g., avian heart, elasmobranch jaw)
        for clade_key in (
            (identity.order or "").lower(),
            (identity.taxon_class or "").lower(),
            (acc_sci or "").lower(),
        ):
            for adj in _TAXON_ADJECTIVES.get(clade_key, [])[:1]:
                if target:
                    add(f"{adj} {target} 3D")
        for exp in _ANATOMICAL_EXPANSIONS.get(identity.anatomical_target or "", [])[:1]:
            if subj:
                add(f"{subj} {exp}")
        if not queries:
            add(orig)
        return queries[:max_queries]

    # 4. Zoological species (specific genus or binomial)
    if identity.identity_type == "zoological_species":
        if acc_sci:
            add(acc_sci)
        if sci and sci.lower() != acc_sci.lower():
            add(sci)
        for syn in identity.synonyms[:2]:
            add(_clean_phrase(syn))
        if orig and orig.lower() not in {x.lower() for x in queries}:
            add(orig)
        if acc_sci and len(queries) < max_queries:
            add(f"{acc_sci} specimen")
        return queries[:max_queries]

    # 5. Zoological higher taxon or unresolved (never invent species, use verified clade / common terms)
    if common and acc_sci and acc_sci.lower() != common.lower():
        add(f"{common} {acc_sci}")
    if acc_sci:
        add(acc_sci)
    if common:
        add(f"{common} zoology 3D")
        add(common)
    if orig:
        add(orig)
    return queries[:max_queries]


def build_adapter_queries(
    identity: NormalizedSpecimenRecord,
    source_name: str,
) -> list[str]:
    """Tune query list slightly per repository without altering scientific identity."""
    base = build_source_queries(identity, max_queries=4)
    if source_name == "morphosource":
        # MorphoSource works best with clean taxonomic names or anatomical target + taxon
        ms_queries: list[str] = []
        if identity.identity_type == "human_anatomy":
            if identity.anatomical_target:
                ms_queries.append(f"Homo sapiens {identity.anatomical_target}")
            ms_queries.append("Homo sapiens")
        else:
            if identity.accepted_scientific_name and identity.anatomical_target:
                ms_queries.append(f"{identity.accepted_scientific_name} {identity.anatomical_target}")
            if identity.accepted_scientific_name:
                ms_queries.append(identity.accepted_scientific_name)
            for syn in identity.synonyms[:1]:
                if syn not in ms_queries:
                    ms_queries.append(syn)
            if not ms_queries and identity.normalized_common_name:
                ms_queries.append(identity.normalized_common_name)
        return ms_queries[:3] or base[:2]

    if source_name == "smithsonian_3d":
        # Smithsonian 3D is concise title search
        si_queries: list[str] = []
        if identity.accepted_scientific_name:
            si_queries.append(identity.accepted_scientific_name)
        if identity.normalized_common_name:
            si_queries.append(
                f"{identity.normalized_common_name} {identity.anatomical_target or ''}".strip()
            )
        if not si_queries:
            si_queries.append(_clean_phrase(identity.original_name))
        return list(dict.fromkeys(si_queries))[:2]

    if source_name == "morphomuseum":
        # MorphoMuseuM publishes peer-reviewed vertebrate/morphometric papers
        mm_queries: list[str] = []
        if identity.accepted_scientific_name and identity.anatomical_target:
            mm_queries.append(f"{identity.accepted_scientific_name} {identity.anatomical_target}")
        elif identity.accepted_scientific_name:
            mm_queries.append(identity.accepted_scientific_name)
        elif identity.normalized_common_name:
            mm_queries.append(f"{identity.normalized_common_name} {identity.anatomical_target or ''}".strip())
        return mm_queries[:2]

    return base
