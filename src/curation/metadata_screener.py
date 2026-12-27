"""Stage A deterministic metadata screening for all discovered Phase 3 candidates."""

from __future__ import annotations

import re

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord
from src.curation.verification_models import MatchDecision, MetadataScreeningResult, ScreeningTier

_WORD_RE = re.compile(r"[a-z0-9]+")

# Anatomical term equivalence groups for deterministic matching & mismatch checking
_ANATOMY_SYNONYMS: dict[str, set[str]] = {
    "heart": {"heart", "cardiac", "ventricle", "atrium", "pericardium", "myocardium", "valves", "aorta"},
    "eye": {"eye", "eyeball", "ocular", "cornea", "retina", "lens", "iris", "optic"},
    "ear": {"ear", "cochlea", "tympanic", "ossicle", "malleus", "incus", "stapes", "auditory", "labyrinth"},
    "jaw": {"jaw", "jaws", "mandible", "maxilla", "dentition", "teeth"},
    "skull": {"skull", "cranium", "cranial", "calvaria", "neurocranium", "braincase"},
    "skeleton": {"skeleton", "skeletal", "osteology", "articulated"},
    "brain": {"brain", "encephalon", "cerebrum", "cerebellum", "endocast"},
    "kidney": {"kidney", "renal", "nephron", "ureter"},
    "liver": {"liver", "hepatic"},
    "stomach": {"stomach", "gastric", "gaster"},
    "lungs": {"lung", "lungs", "pulmonary", "bronchi", "trachea"},
    "larynx": {"larynx", "laryngeal", "glottis", "thyroid cartilage"},
    "air bladder": {"air bladder", "swim bladder", "gas bladder"},
    "digestive system": {"digestive", "alimentary", "gastrointestinal", "intestine", "gut", "esophagus"},
    "excretory system": {"excretory", "urinary", "kidney", "renal", "nephron"},
    "reproductive system": {"reproductive", "genital", "gonad", "testis", "ovary", "uterus"},
    "embryo": {"embryo", "embryonic", "fetus", "fetal", "larva"},
    "placenta": {"placenta", "placental"},
    "beak": {"beak", "bill", "rhamphotheca", "rostrum"},
    "hand": {"hand", "manus", "metacarpal", "carpal", "phalanges"},
    "knee bone": {"knee", "patella", "stifle"},
    "skin": {"skin", "integument", "dermis", "epidermis"},
    "buccal cavity": {"buccal", "oral cavity", "mouth", "palate", "tongue", "teeth"},
}

# Unrelated parts that signal clear anatomical mismatch when target is elsewhere
_CONFUSING_BONE_OR_ORGAN_TOKENS: dict[str, set[str]] = {
    "eye": {"skull", "cranium", "phalanx", "ungule", "femur", "tibia", "calcaneus", "vertebra", "pelvis"},
    "heart": {"skull", "cranium", "femur", "phalanx", "calcaneus", "mandible", "wing", "feather", "sternum"},
    "ear": {"femur", "tibia", "pelvis", "calcaneus", "phalanx"},
    "brain": {"femur", "calcaneus", "tibia", "pelvis", "phalanx"},
    "placenta": {"mandible", "cranium", "femur", "skull", "jaw"},
    "embryo": {"mandible", "femur", "tibia", "calcaneus", "ungule"},
    "air bladder": {"skull", "cranium", "mandible", "jaw", "otolith", "fin"},
    "skeleton": {"skull", "cranium", "mandible", "calcaneus", "ungule", "molar", "incisor"},
}

_DECORATIVE_OR_ENTERTAINMENT_PHRASES = (
    "cyberpunk",
    "game asset",
    "game ready",
    "low poly prop",
    "jewelry",
    "pendant",
    "necklace",
    "earring",
    "ring",
    "trophy",
    "ornament",
    "valentine",
    "golden heart",
    "cute cartoon",
    "chibi",
    "pokemon",
    "digimon",
    "powerpoint",
    "presentation slide",
    "infographic",
    "logo",
    "wallpaper",
    "practice sculpt",
    "first blender",
    "beginner sculpt",
    "fantasy sword",
    "fire sculpture",
    "tea service",
    "lidar landscape",
    "roman statue",
    "stone statue",
)

_NON_SCIENTIFIC_CATEGORIES = (
    "architecture",
    "cars & vehicles",
    "weapons & military",
    "furniture & home",
    "places & travel",
    "electronics & gadgets",
    "fashion & style",
    "music",
    "news & politics",
    "sports & fitness",
)

_SCIENTIFIC_CATEGORIES = ("science & technology", "animals & pets", "nature & plants")

_NON_BIO_CONTEXT_WORDS = {
    "statue", "krater", "sword", "superhero", "causeway", "excavation",
    "stratigraphy", "octagon", "roman", "cathedral", "building", "weapon",
}

_NON_HUMAN_TAXON_TOKENS = {
    "shark", "fish", "frog", "toad", "parrot", "bird", "avian", "dog", "canine", "cat", "feline",
    "horse", "equine", "cow", "bovine", "pig", "porcine", "mouse", "rat", "rabbit", "monkey",
    "lizard", "snake", "turtle", "crab", "beetle", "insect", "octopus", "squid", "jellyfish",
}

_HUMAN_TOKENS = {"human", "homo sapiens", "h. sapiens", "medical student"}

_GENERIC_STOPWORDS = {
    "animal", "animals", "specimen", "specimens", "model", "models", "male", "female",
    "collection", "structure", "internal", "external", "system", "anatomy", "body",
    "phylum", "class", "order", "family", "genus", "part", "diagram", "mount", "dry",
}


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(str(text or "").lower()) if len(t) >= 3 and t not in _GENERIC_STOPWORDS}


def _anatomy_keywords(target: str) -> set[str]:
    tlow = target.lower().strip()
    out: set[str] = set()
    for key, syns in _ANATOMY_SYNONYMS.items():
        if key in tlow or tlow in key:
            out.update(syns)
    out.update(_tokens(tlow))
    return out


def screen_candidate_metadata(
    identity: NormalizedSpecimenRecord,
    candidate: DiscoveredCandidate,
) -> MetadataScreeningResult:
    """Stage A: Deterministic metadata screening combining taxonomy, anatomy, and source signals."""
    if candidate.source_name == "morphomuseum" or candidate.downloadable_status == "external_dataset_reference":
        return MetadataScreeningResult(
            screening_tier="EXTERNAL_RESEARCH_REFERENCE",
            deterministic_score=0.0,
            organism_signal="UNKNOWN",
            anatomy_signal="UNKNOWN",
            matched_terms=[],
            mismatch_flags=["external_research_reference_only"],
            shortlisted_for_semantic=False,
            shortlisted_for_vision=False,
            notes="Crossref journal DOI reference without verified direct 3D model asset.",
        )

    title_low = candidate.model_title.lower()
    desc_low = (candidate.model_description or "").lower()
    tags_low = " ".join(candidate.source_tags).lower()
    cat_low = (candidate.source_category or "").lower()
    tax_blob = " ".join(str(v).lower() for v in candidate.source_taxonomy.values() if v)
    haystack = f"{title_low} {desc_low} {tags_low} {cat_low} {tax_blob}"

    title_toks = _tokens(title_low)
    all_toks = _tokens(haystack)

    mismatch_flags: list[str] = []
    matched_terms: list[str] = []

    if candidate.candidate_status == "FILTERED_OUT_INITIAL":
        reason = str(candidate.initial_match_signals.get("filter_reason") or "filtered_out_initial")
        mismatch_flags.append(reason)

    # Check decorative / game / slide phrases
    for phrase in _DECORATIVE_OR_ENTERTAINMENT_PHRASES:
        if phrase in haystack:
            mismatch_flags.append(f"decorative_or_non_scientific:{phrase}")

    # Check non-scientific source categories and artifact keywords when lacking strong anatomy/museum signals
    cat_tokens = {c.strip() for c in cat_low.split(",") if c.strip()}
    if any(nc in cat_low for nc in _NON_SCIENTIFIC_CATEGORIES) and candidate.source_name == "sketchfab":
        mismatch_flags.append(f"non_scientific_category:{cat_low[:40]}")

    non_bio_word_hits = _NON_BIO_CONTEXT_WORDS & all_toks
    if non_bio_word_hits and candidate.source_name == "sketchfab":
        if not any(sc in cat_low for sc in _SCIENTIFIC_CATEGORIES):
            mismatch_flags.append(f"non_biological_object:{sorted(non_bio_word_hits)[0]}")

    # Check Phase 2 contextual exclusions
    for excl in identity.excluded_concepts:
        ex_low = excl.lower().strip()
        if ex_low and ex_low in f"{title_low} {desc_low}":
            mismatch_flags.append(f"excluded_concept:{ex_low}")

    # --- 1. Organism matching ---
    organism_signal: MatchDecision = "UNKNOWN"
    sci_candidates = [
        s.lower().strip()
        for s in ([identity.accepted_scientific_name, identity.scientific_name] + identity.synonyms)
        if s and s.strip()
    ]
    common_toks = _tokens(identity.normalized_common_name or identity.original_name)
    higher_toks = _tokens(
        " ".join(filter(None, [identity.genus, identity.family, identity.order, identity.taxon_class, identity.phylum]))
    )

    if identity.identity_type == "human_anatomy":
        has_human = any(h in haystack for h in _HUMAN_TOKENS)
        non_human_hits = _NON_HUMAN_TAXON_TOKENS & title_toks
        if has_human and not non_human_hits:
            organism_signal = "EXACT"
            matched_terms.append("human")
        elif non_human_hits and not has_human:
            organism_signal = "MISMATCH"
            mismatch_flags.append(f"non_human_for_human_anatomy:{sorted(non_human_hits)[0]}")
        else:
            organism_signal = "UNKNOWN"
    else:
        exact_sci_hit = False
        for sc in sci_candidates:
            if sc and sc in haystack:
                exact_sci_hit = True
                matched_terms.append(sc)
                break
        if exact_sci_hit:
            organism_signal = "EXACT"
        elif common_toks and (common_toks & all_toks):
            matched_terms.extend(sorted(common_toks & all_toks))
            organism_signal = "EXACT" if identity.identity_type == "zoological_higher_taxon" else "RELATED"
        elif higher_toks and (higher_toks & all_toks):
            matched_terms.extend(sorted(higher_toks & all_toks))
            organism_signal = "RELATED"
        elif any(h in title_low for h in _HUMAN_TOKENS) and identity.identity_type in (
            "zoological_species",
            "zoological_anatomy",
        ):
            organism_signal = "MISMATCH"
            mismatch_flags.append("human_model_for_zoological_taxon")

    # --- 2. Anatomical matching ---
    anatomy_signal: MatchDecision = "GENERIC"
    target = (identity.anatomical_target or "").lower().strip()
    if target:
        anat_kws = _anatomy_keywords(target)
        hit_anat = [kw for kw in anat_kws if (kw in haystack if " " in kw else kw in all_toks)]
        if hit_anat:
            matched_terms.extend(sorted(set(hit_anat))[:4])
            # Check if title names an incompatible specific structure when target is another organ
            confusing_hits = set()
            for key, bad_set in _CONFUSING_BONE_OR_ORGAN_TOKENS.items():
                if key in target:
                    confusing_hits |= (bad_set & title_toks)
            if confusing_hits and not (anat_kws & title_toks):
                anatomy_signal = "MISMATCH"
                mismatch_flags.append(f"incompatible_anatomy_in_title:{sorted(confusing_hits)[0]}")
            else:
                anatomy_signal = "EXACT" if (anat_kws & title_toks) or any(
                    kw in title_low for kw in anat_kws if " " in kw
                ) else "RELATED"
        else:
            # Check explicit mismatching organ in title
            confusing_hits = set()
            for key, bad_set in _CONFUSING_BONE_OR_ORGAN_TOKENS.items():
                if key in target:
                    confusing_hits |= (bad_set & title_toks)
            if confusing_hits:
                anatomy_signal = "MISMATCH"
                mismatch_flags.append(f"wrong_anatomy_token:{sorted(confusing_hits)[0]}")
            elif organism_signal in ("EXACT", "RELATED") and identity.asset_class != "whole_organism":
                # Likely a whole-organism scan returned when an internal organ was requested
                anatomy_signal = "UNKNOWN"
            else:
                anatomy_signal = "UNKNOWN"
    else:
        # Whole organism requested
        anatomy_signal = "EXACT" if organism_signal in ("EXACT", "RELATED") else "UNKNOWN"

    # --- 3. Scoring & Tier ---
    score = 0.0
    if organism_signal == "EXACT":
        score += 0.45
    elif organism_signal == "RELATED":
        score += 0.25
    elif organism_signal == "MISMATCH":
        score -= 0.45

    if target:
        if anatomy_signal == "EXACT":
            score += 0.35
        elif anatomy_signal == "RELATED":
            score += 0.22
        elif anatomy_signal == "MISMATCH":
            score -= 0.45
    else:
        score += 0.15 if organism_signal in ("EXACT", "RELATED") else 0.0

    # Source / category / usability / preview signals (for ranking only — NOT license proof)
    if candidate.source_name in ("morphosource", "smithsonian_3d"):
        score += 0.12
    elif any(sc in cat_low for sc in _SCIENTIFIC_CATEGORIES):
        score += 0.12
    if identity.asset_class == "educational_model" and any(
        w in haystack for w in ("life cycle", "metamorphosis", "development", "larva", "pupa", "stages")
    ):
        score += 0.16
    if candidate.preview_image_url:
        score += 0.05
    if candidate.downloadable_status == "downloadable":
        score += 0.05

    # Detect non-overriding educational / anatomical labelling priority cues
    label_cues: list[str] = []
    explicit_label_kws = ("anatomical labels", "labeled anatomy", "labelled anatomy", "with labels", "annotated")
    structural_kws = ("dissection", "internal structure", "anatomical parts", "educational model", "cross section", "cross-section", "cutaway", "anatomy")
    for kw in explicit_label_kws:
        if kw in haystack:
            label_cues.append(kw)
    for kw in structural_kws:
        if kw in haystack and kw not in label_cues:
            label_cues.append(kw)

    if any(kw in explicit_label_kws for kw in label_cues):
        label_tier = 1
    elif any(kw in ("dissection", "internal structure", "anatomical parts", "educational model", "cutaway") for kw in label_cues):
        label_tier = 2
    elif label_cues:
        label_tier = 3
    else:
        label_tier = 4

    # Only add tiny tie-breaker bonus if there are NO mismatch flags and subject/anatomy aren't mismatched
    if not mismatch_flags and organism_signal != "MISMATCH" and anatomy_signal != "MISMATCH":
        if label_tier == 1:
            score += 0.04
        elif label_tier == 2:
            score += 0.02

    if mismatch_flags:
        score -= 0.30 * min(2, len(mismatch_flags))

    score = round(max(0.0, min(1.0, score)), 3)

    if mismatch_flags and (
        organism_signal == "MISMATCH"
        or anatomy_signal == "MISMATCH"
        or any(
            f.startswith((
                "non_biological_",
                "non_scientific_category:",
                "decorative_or_non_scientific:",
                "excluded_concept:",
            ))
            for f in mismatch_flags
        )
    ):
        tier: ScreeningTier = "OBVIOUS_MISMATCH"
    elif organism_signal == "EXACT" and (not target or anatomy_signal in ("EXACT", "RELATED")) and not mismatch_flags:
        tier = "STRONG_MATCH"
    elif (organism_signal in ("EXACT", "RELATED") or anatomy_signal in ("EXACT", "RELATED")) and score >= 0.30:
        tier = "POSSIBLE_MATCH"
    else:
        tier = "WEAK_MATCH"

    return MetadataScreeningResult(
        screening_tier=tier,
        deterministic_score=score,
        organism_signal=organism_signal,
        anatomy_signal=anatomy_signal,
        matched_terms=sorted(set(matched_terms)),
        mismatch_flags=sorted(set(mismatch_flags)),
        shortlisted_for_semantic=False,
        shortlisted_for_vision=False,
        educational_label_cues=label_cues,
        label_priority_tier=label_tier,
        notes=f"Stage A tier={tier}, score={score}, label_tier={label_tier}",
    )


def assign_shortlists(
    candidates_and_screens: list[tuple[DiscoveredCandidate, MetadataScreeningResult]],
    max_semantic: int = 6,
) -> list[tuple[DiscoveredCandidate, MetadataScreeningResult]]:
    """Rank reference candidates and mark Stage B shortlists conservatively."""
    tier_priority = {
        "STRONG_MATCH": 0,
        "POSSIBLE_MATCH": 1,
        "WEAK_MATCH": 2,
        "OBVIOUS_MISMATCH": 3,
        "EXTERNAL_RESEARCH_REFERENCE": 4,
    }
    ordered = sorted(
        candidates_and_screens,
        key=lambda item: (
            tier_priority.get(item[1].screening_tier, 9),
            -item[1].deterministic_score,
            item[1].label_priority_tier,
            0 if item[0].downloadable_status == "downloadable" else 1,
            0 if item[0].preview_image_url else 1,
            item[0].candidate_id,
        ),
    )

    selected = 0
    for _cand, screen in ordered:
        if screen.screening_tier in ("EXTERNAL_RESEARCH_REFERENCE", "OBVIOUS_MISMATCH"):
            continue
        if selected < max_semantic:
            screen.shortlisted_for_semantic = True
            selected += 1

    # If a reference had only WEAK/OBVIOUS candidates (no STRONG/POSSIBLE), ensure at least
    # 1 borderline non-external candidate is still checked if semantic shortlist was 0?
    # Note: STRONG/POSSIBLE/WEAK are all covered above; OBVIOUS_MISMATCH stays rejected deterministically.
    return ordered
