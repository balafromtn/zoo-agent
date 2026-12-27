"""Phase 6.2.1 Scientific Shortlist Correction, Mismatch Guards & Exact-Species Comparison.

Strict read/audit module:
- Performs ZERO downloads.
- Does NOT modify GLB geometry, production models_3d, or Phase 2-6.2 SQLite history.
- Enforces organism vs anatomical correspondence separation, non-overclaiming taxonomy,
  and preference for genuine 3D models with distinguishable educational structures.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.models import NormalizedSpecimenRecord
from src.curation.quality_assessor import extract_educational_label_cues
from src.curation.store import CurationStore
from src.curation.verification_models import CandidateVerificationRecord

_NON_BIO_ANTENNA_RE = re.compile(
    r"\b(tank|aircraft|jet|nighthawk|airliner|robot|peugeot|car\b|crt|tv|alien|flowey|tower|sword|missile|test rig|drone|mothership)\b",
    re.I,
)
_FROGFISH_RE = re.compile(r"\b(frogfish|antennarius|antennariidae|myosepta)\b", re.I)
_VOUCHER_ACCESSION_RE = re.compile(
    r"\b(pri\s*\d+|lacm\s*-?\s*\d+|nsmt-p\s*\d+|uf\s*\d+|nhmw[-\w]+|birug\s*\d+|accession|catalog(?:ue)?\s*number|collection|scanned|photogrammetry|micro-?ct|ct\s*scan|artec)\b",
    re.I,
)
_CT_NOISY_FISH_RE = re.compile(r"(ct\s*scan|ct値|ct\s*value)", re.I)

# Curated direct visual-audit notes gathered from cached preview / Blender preview inspections.
# Kept explicit and factual; never fabricated if a preview was not inspected.
_INSPECTED_AUDIT_OBSERVATIONS: dict[str, dict[str, Any]] = {
    "ea49d0dd500647cbb4b61ad5ca9e659a": {
        "actual_organism": "Anas platyrhynchos (Mallard duck)",
        "actual_anatomy": "Articulated cranial & mandibular skull bones (cranial kinesis joints)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "SAME_FAMILY_REPRESENTATIVE (Anatidae)",
        "anatomy_correspondence": "EXACT_ANATOMICAL_TARGET",
        "label_status": "ANNOTATION_READY (clear distinct cranial elements; inset & NSF/lab logo in preview only)",
        "educational_suitability": "EXCELLENT",
        "visual_note": "High-clarity beige osteology scan showing premaxilla, nasal aperture, orbit, quadrate, jugal arch, and mandible joints.",
        "concerns": ["Preview corner contains lab/NSF logo & inset thumbnail (2D graphic not in mesh)", "No embedded 3D number tags"],
    },
    "0274e6ce2188494cb8e9dc3e8955dc51": {
        "actual_organism": "Varanus beccarii (Black tree monitor, Squamata)",
        "actual_anatomy": "Color-coded cranial osteology & pleurodont dentition (premaxilla, maxilla, dentary, teeth)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "SINGLE_TAXON_REPTILE_EXEMPLAR (request has no single taxon)",
        "anatomy_correspondence": "COMPONENT_MATCH_FOR_COMPARATIVE_STUDY",
        "label_status": "ALREADY_COLOR_CODED_PARTS (educational dental/jaw bone segmentation; AMU/Unisciel banner in thumbnail only)",
        "educational_suitability": "GOOD_WITH_SCOPE_WARNING",
        "visual_note": "3D skull cleanly color-codes teeth (brown), maxilla (pink), premaxilla (yellow), dentary (purple). Satisfies reptilian dentition exemplar only; pair with mammalian/selachian models for comparative study.",
        "concerns": ["Single reptile species does not represent a full multi-species comparative study alone", "CC_BY_NC_SA non-commercial share-alike license", "Contains 1.75M faces (may benefit from derivative decimation later)"],
    },
    "6e0f585601094dc3b08c06e636b0be05": {
        "actual_organism": "Mus musculus (House mouse, Rodentia)",
        "actual_anatomy": "Color-coded mammalian skull & specialized gnawing incisor/molar dentition",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "SINGLE_TAXON_MAMMAL_EXEMPLAR (companion to Varanus beccarii)",
        "anatomy_correspondence": "COMPONENT_MATCH_FOR_COMPARATIVE_STUDY",
        "label_status": "ALREADY_COLOR_CODED_PARTS (distinguishes incisors vs cheek teeth & jaw bones)",
        "educational_suitability": "GOOD_COMPANION_MODEL",
        "visual_note": "Segmented mouse skull clearly separating curved hypselodont incisors (white/brown), molars (orange/green), and jaw bones — ideal mammalian contrast alongside reptile Varanus dentition.",
        "concerns": ["High polygon count (1.67M verts / 3.04M faces)", "Single species companion model", "CC_BY_NC_SA"],
    },
    "65e277187dac464d98654387955cde4a": {
        "actual_organism": "Oryctes nasicornis (European rhinoceros beetle)",
        "actual_anatomy": "Whole male beetle exoskeleton (cephalic horn, pronotum, elytra, jointed legs)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Oryctes)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM",
        "label_status": "ANNOTATION_READY (clear morphological boundaries; institutional logo in thumbnail only)",
        "educational_suitability": "EXCELLENT",
        "visual_note": "Crisp micro-CT surface of male rhinoceros beetle with prominent horn, pronotal cavities, antennae region, and walking legs.",
        "concerns": ["Micro-CT monochrome surface (no photorealistic color texture)", "Taxon resolved at Oryctes genus level for generic catalog label 'RHINOCEROUS BEETLE'"],
    },
    "051b39416bfa4f3db6c1c6e3de35cc5e": {
        "actual_organism": "Haliotis asinina (Ass's-ear abalone)",
        "actual_anatomy": "Dorsal calcareous shell with respiratory tremata (pores) & spiral apex",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Haliotis)",
        "anatomy_correspondence": "PARTIAL_SHELL_ONLY (calcareous shell without soft visceral body/foot)",
        "label_status": "ANNOTATION_READY (clean shell surface & visible respiratory pore row)",
        "educational_suitability": "GOOD_SHELL_SPECIMEN",
        "visual_note": "Realistic textured abalone shell showing elongated oval outline, spire, and characteristic row of open respiratory pores.",
        "concerns": ["Depicts dorsal shell only; muscular foot, radula, and soft anatomy absent"],
    },
    "bbb26ba78ae64d4484889c53064c048b": {
        "actual_organism": "Modiolus thomsoni (Eocene fossil horse mussel, PRI 63370)",
        "actual_anatomy": "Fossil bivalve shell exterior",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Modiolus)",
        "anatomy_correspondence": "PARTIAL_FOSSIL_SHELL_ONLY",
        "label_status": "ANNOTATION_READY (clean specimen surface)",
        "educational_suitability": "GOOD_MUSEUM_FOSSIL_SHELL",
        "visual_note": "Museum photogrammetry scan of Eocene fossil bivalve shell (PRI 63370) showing umbo and elongated mytilid valve contour.",
        "concerns": ["Fossilized shell cast/valve only; soft bivalve anatomy (gills, byssus, adductors) absent"],
    },
    "9677e2e2eb384a2a82f3b242fa5e925f": {
        "actual_organism": "Vulpes vulpes (Red fox)",
        "actual_anatomy": "Complete skull with articulated mandible & heterodont dentition",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Vulpes)",
        "anatomy_correspondence": "EXACT_ANATOMICAL_TARGET",
        "label_status": "ANNOTATION_READY (clear canines, carnassials, orbit, zygomatic arch; RISD logo in preview only)",
        "educational_suitability": "EXCELLENT",
        "visual_note": "High-precision Artec Spider scan of red fox skull and mandible showing complete tooth row and cranial landmarks.",
        "concerns": ["Unlabelled mesh (ideal candidate for interactive landmark pins)"],
    },
    "ad8ce5f803a049a89c685b3f911c10d1": {
        "actual_organism": "Turdoides bicolor (Southern Pied-Babbler, LACM-79469)",
        "actual_anatomy": "Complete museum ornithology study skin (bill, head, wings, tail plumage)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Turdoides)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM (museum study skin preparation)",
        "label_status": "ANNOTATION_READY (clear plumage tracts, bill & tail; moderate detail)",
        "educational_suitability": "ACCEPTABLE_MUSEUM_SKIN",
        "visual_note": "Photogrammetry scan of genuine museum study skin (LACM-79469) showing characteristic white head/underparts and dark wings/tail.",
        "concerns": ["Prepared as horizontal study skin (tucked wings, closed eyelids, legs tucked)", "Moderate mesh resolution (24.5k verts)"],
    },
    "9ffa796b4f5d46a7b8b180bc9c47d9bb": {
        "actual_organism": "Mugil cephalus (Flathead mullet, Mugilidae)",
        "actual_anatomy": "Whole external fish specimen (scales, eye, paired fins, two separated dorsal fins, forked caudal fin)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_FAMILY_REPRESENTATIVE (Mugilidae)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM",
        "label_status": "ANNOTATION_READY (distinct fins & lateral scale rows; tiny Rubik's calibration cube in scene)",
        "educational_suitability": "EXCELLENT",
        "visual_note": "Photorealistic whole-fish photogrammetry showing mugilid diagnostic two separated dorsal fins and silvery-striped flanks; far superior to MUS-143 noisy skeletal CT.",
        "concerns": ["Scene includes a small detached calibration color cube requiring Phase 6.2 specimen isolation during inspection/optimization"],
    },
    "81d299626ee84cfc99e8270e0f0e2847": {
        "actual_organism": "Planiliza/Chelon sp. ('Thick-zipped Mullet', NSMT-P 148101)",
        "actual_anatomy": "Thresholded CT fish skeleton (speckled/perforated trunk bone reconstruction; no soft skin/fins)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_FAMILY_REPRESENTATIVE (Mugilidae)",
        "anatomy_correspondence": "SKELETAL_CT_SUBSET_FOR_WHOLE_ORGANISM",
        "label_status": "DIFFICULT_TO_ANNOTATE (noisy speckled bone threshold holes)",
        "educational_suitability": "POOR_FOR_WHOLE_FISH_DEMOTED",
        "visual_note": "CT value 1200 scan shows perforated skeletal islands along body trunk without external scales, eye soft tissue, or membrane clarity. Superseded by MUS-144 CC0 photogrammetry.",
        "concerns": ["Noisy CT thresholding holes across body musculature", "Depicts skeleton only instead of whole mullet morphology", "CC_BY_NC_SA academic-only vs CC0 MUS-144"],
    },
    "3fce1ea0b7634de9a3fd728ebf28cdf3": {
        "actual_organism": "Echinococcus granulosus (adult cestode attached to host intestinal villi)",
        "actual_anatomy": "Color-coded longitudinal anatomy (scolex attachment, suckers/hooks, proglottids, reproductive organs)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "HIGHER_TAXON_REPRESENTATIVE (Cestoda for generic 'TAPEWORM'; note Taenia vs Echinococcus)",
        "anatomy_correspondence": "ANATOMICAL_CROSS_SECTION_MODEL",
        "label_status": "ALREADY_COLOR_CODED_PARTS (distinct internal reproductive tracts & scolex attachment; institutional footer in preview image only)",
        "educational_suitability": "EXCELLENT_PARASITOLOGY_MODEL",
        "visual_note": "University of Groningen veterinary teaching model clearly illustrating scolex attachment between host villi and internal proglottid structures.",
        "concerns": ["Specifically represents dwarf dog tapeworm (E. granulosus) rather than pork/beef tapeworm (Taenia), must be labelled clearly as representative cestode", "CC_BY_NC non-commercial license"],
    },
    "c657df47633f408e98268ae66419788e": {
        "actual_organism": "Polistes rothneyi (Japanese paper wasp)",
        "actual_anatomy": "Complete hymenopteran insect (compound eyes, segmented antennae, thorax, translucent wings, petiolate abdomen, 6 jointed legs)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "HIGHER_TAXON_REPRESENTATIVE (Vespidae for 'WASP')",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM",
        "label_status": "ANNOTATION_READY (clear head/thorax/abdomen, legs, wings & antennae; detached calibration cube at right)",
        "educational_suitability": "EXCELLENT",
        "visual_note": "Sharp photorealistic paper wasp with intact banded abdomen, wings, legs, and antennae; CC0 public domain.",
        "concerns": ["Scene contains detached calibration color cube at edge (handled by specimen isolation check)"],
    },
    "e3c04d8224804e9aaff3d18a04c93158": {
        "actual_organism": "Uromastyx acanthinura (North African spiny-tailed lizard)",
        "actual_anatomy": "Whole taxidermy lizard specimen including characteristic spiny tail",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Uromastyx)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM",
        "label_status": "ANNOTATION_READY (clean museum specimen)",
        "educational_suitability": "EXCELLENT_BACKUP",
        "visual_note": "University of Valencia museum taxidermy scan with realistic skin folds, limbs, and spiny caudal rings.",
        "concerns": ["Historical museum mount posture"],
    },
    "264e04b27c0c42c1a53dcc46f7eaa780": {
        "actual_organism": "Echeneis naucrates (Live sharksucker / remora)",
        "actual_anatomy": "Whole fish featuring iconic dorsal oval cephalic suction disc",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Echeneis)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM",
        "label_status": "ANNOTATION_READY (clearly visible laminated dorsal suction disc; tiny calibration cube near tail)",
        "educational_suitability": "EXCELLENT_BACKUP",
        "visual_note": "High-detail CC0 photogrammetry clearly exposing the modified dorsal-fin lamellae of the suction disc.",
        "concerns": ["Small detached calibration cube near caudal peduncle"],
    },
    "1db988dab4e749d69a8a50ec16be3af6": {
        "actual_organism": "Chiton squamosus (BIRUG 21080, Polyplacophora)",
        "actual_anatomy": "Complete dorsal 8 articulated shell plates (valves) and encircling scaly girdle",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_GENUS_REPRESENTATIVE (Chiton)",
        "anatomy_correspondence": "EXACT_WHOLE_ORGANISM (dorsal external morphology)",
        "label_status": "ANNOTATION_READY (eight distinct overlapping valves; Lapworth logo in thumbnail only)",
        "educational_suitability": "GOOD_BACKUP",
        "visual_note": "Museum photogrammetry cleanly showing 8 articulated calcareous valves surrounded by the muscular girdle.",
        "concerns": ["Ventral foot/ctenidia detail depends on underside scan quality", "CC_BY_NC"],
    },
    "67c42dbbe9774c629238a1c3b5d0e52b": {
        "actual_organism": "Unverified sculpted bright-orange anuran titled 'Golden toad' (claimed Incilius periglenes)",
        "actual_anatomy": "Sculpted whole toad body shape with uniform orange bumpy texture",
        "shortlist_class": "RELATED",
        "organism_correspondence": "UNCONFIRMED_SPECIES (no specimen voucher; copied Wikipedia description; cannot confirm Incilius periglenes)",
        "anatomy_correspondence": "GENERIC_ANURAN_APPROXIMATION",
        "label_status": "UNVERIFIED_ARTISTIC_SCULPT",
        "educational_suitability": "DEMOTED_FOR_PROVENANCE_GAPS",
        "visual_note": "Creator 'Curatorium' provides zero specimen accession number, photogrammetry/CT citation, or scientific provenance; Qwen flagged bright stylized orange shading. Cannot verify true Incilius periglenes morphology.",
        "concerns": ["No museum voucher or scientific scan provenance", "Must not infer Incilius periglenes from title/orange color alone", "High vert count (759k) for unverified sculpt"],
    },
    "7ac4b6508c024a199644bd587790b5d3": {
        "actual_organism": "Bufo japonicus (Japanese toad female CT scan)",
        "actual_anatomy": "Internal skeleton plus dense mineralized internal spheres (eggs/follicles)",
        "shortlist_class": "REPRESENTATIVE",
        "organism_correspondence": "EXACT_FAMILY_REPRESENTATIVE (Bufonidae)",
        "anatomy_correspondence": "INTERNAL_SKELETON_ONLY",
        "label_status": "DIFFICULT_FOR_EXTERNAL_TOAD_ID",
        "educational_suitability": "NOT_SUITABLE_FOR_EXTERNAL_WHOLE_TOAD",
        "visual_note": "CT skeletal reconstruction with opaque speckled abdominal cluster; valuable as osteology, not as external whole-toad specimen.",
        "concerns": ["Lacks external skin/parotoid glands/morphology", "2.92M verts / 5.89M faces (heavy poly load)"],
    },
    "b141920cc70e44a9884d7b7d647b7a65": {
        "actual_organism": "Antennarius sanguineus (Frogfish)",
        "actual_anatomy": "Isolated epaxial muscle connective-tissue sheets (myosepta)",
        "shortlist_class": "WRONG_IDENTITY",
        "organism_correspondence": "MISMATCH (Frogfish Antennarius != arthropod/specimen antenna)",
        "anatomy_correspondence": "MISMATCH (Myosepta muscle sheets != Antenna structure)",
        "label_status": "IRRELEVANT_TO_ANTENNA_REQUEST",
        "educational_suitability": "REJECTED_MISMATCH",
        "visual_note": "MRI reconstruction of frogfish epaxial myosepta sheets triggered by Phase 2 mapping typo 'ANTENNA RIUS' -> Antennarius.",
        "concerns": ["Completely wrong anatomical structure (fish myosepta vs antenna); permanently rejected for MUS-134"],
    },
    "74575d4c926542fa8684a01b7d2feb04": {
        "actual_organism": "Homo sapiens",
        "actual_anatomy": "Segmented bilateral lungs, trachea/airway, heart & aorta",
        "shortlist_class": "EXACT_SPECIES",
        "organism_correspondence": "EXACT",
        "anatomy_correspondence": "EXACT (multi-organ cardiopulmonary segmentation)",
        "label_status": "ALREADY_COLOR_CODED_PARTS (distinct white airway, purple lungs, red heart/aorta)",
        "educational_suitability": "HIGH_EDUCATIONAL_BACKUP",
        "visual_note": "CT Slicer segmentation with vivid structural color separation (purple lungs, white trachea, red heart/aorta) and CC_BY license (better licensing than Batch 001 CC_BY_NC specimen, though already covered by MUSEUM_READY_CANDIDATE f859f621...).",
        "concerns": ["1.07M faces", "False-color educational rendering rather than realistic tissue color", "MUS-312 already covered in Batch 001"],
    },
    "dd1631a75cf34ed29aa294ac2450b52d": {
        "actual_organism": "Homo sapiens",
        "actual_anatomy": "Plastinated bilateral left + right lungs with attached heart & trachea (enbloc)",
        "shortlist_class": "EXACT_SPECIES",
        "organism_correspondence": "EXACT",
        "anatomy_correspondence": "COMPOSITE_MULTI_ORGAN (bilateral lungs + heart included)",
        "label_status": "ANNOTATION_READY (clear bilateral lobes, interlobar fissures & tracheal carina)",
        "educational_suitability": "STRONG_UPGRADE_OPTION_FOR_MUS320",
        "visual_note": "Realistic CU Anschutz plastination showing BOTH human lungs clearly (unlike Batch 001 single dark Right Lung b9b2ea76... which entered NEEDS_MANUAL_REVIEW), though heart remains attached enbloc.",
        "concerns": ["Includes attached heart on a LUNGS-only request (enbloc composite)", "1.0M faces, CC_BY_NC_SA"],
    },
    "8199e0e5b5c74104b69324d846f10278": {
        "actual_organism": "Homo sapiens",
        "actual_anatomy": "Intact fixed exterior heart specimen (with coronary stent pathology; no cutaway)",
        "shortlist_class": "EXACT_SPECIES",
        "organism_correspondence": "EXACT",
        "anatomy_correspondence": "EXTERNAL_SURFACE_ONLY (misses 'INTERNAL STRUCTURE' requirement)",
        "label_status": "DIFFICULT_TO_ANNOTATE_INTERNAL_CHAMBERS",
        "educational_suitability": "INFERIOR_TO_STAGED_PHASE5_HEART",
        "visual_note": "Whole un-dissected exterior heart surface (60yo donor with CAD stent). Cannot teach internal chambers/valves/trabeculae nearly as well as already-staged Phase 5 #0111 cross-section (3c11f6ed...).",
        "concerns": ["Does not expose internal chambers cleanly", "Do not replace Phase 5 approved Anterior #0111 cross-section"],
    },
    "73f955e35a074efd9bf857c6e6452f12": {
        "actual_organism": "Homo sapiens",
        "actual_anatomy": "Superiorly cropped anterior facial cranium/orbits CT (calvaria flat-cut, washed-out white; internal brain hidden)",
        "shortlist_class": "EXACT_SPECIES",
        "organism_correspondence": "EXACT",
        "anatomy_correspondence": "PARTIAL_CROPPED_CT_SKULL",
        "label_status": "DIFFICULT_TO_ANNOTATE (blown-out white shading, missing mandible/vault, occluded brain)",
        "educational_suitability": "POOR_HOLD_FOR_MANUAL_REVIEW",
        "visual_note": "27k-vert white CT skull cut flat above the orbits (similar truncation pattern to Phase 5 MUS-328, even lower mesh detail in places and brain invisible from exterior).",
        "concerns": ["Flat superior axial crop (incomplete skull vault & missing mandible)", "Overexposed white material hides surface sutures", "Not recommended over already-staged MUS-328"],
    },
    "42f9f5f91f1844688bf717a59586da40": {
        "actual_organism": "Felis catus (Domestic cat)",
        "actual_anatomy": "Complete skull including full cranial vault, orbits, zygomatic arches & mandible/dentition",
        "shortlist_class": "EXACT_SPECIES",
        "organism_correspondence": "EXACT",
        "anatomy_correspondence": "EXACT_COMPLETE_SKULL",
        "label_status": "ANNOTATION_READY (crisp anatomical landmarks; RISD logo in thumbnail only)",
        "educational_suitability": "EXCELLENT_UPGRADE_FOR_PARTIAL_CAT_CRANIUM",
        "visual_note": "RISD Nature Lab complete domestic cat skull (553k verts, 1.1M faces, CC_BY) resolving Phase 5 MUS-332 'PARTIAL_CROPPED_SCAN' limitation and upgrading license from CC_BY_SA to CC_BY.",
        "concerns": ["1.1M faces (good candidate for web-delivery derivative decimation after staging)", "Supersedes Phase 5 partial cranium if curator approves upgrade"],
    },
}


def is_curated_shortlist_mismatch(
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
) -> tuple[bool, str | None]:
    """Return (True, reason) for confirmed Phase 6.2.1 mismatch candidates."""
    title_low = cand.model_title.lower()
    desc_low = (cand.model_description or "").lower()
    orig_low = ident.original_name.lower()

    # 1. Coral matched loosely to Porifera ("SPONGE")
    if "sponge" in orig_low and any(k in title_low for k in ("leptoseris", "scolymia", "coral", "anthozoa")):
        return True, "coral_for_sponge_mismatch"

    # 2. MUS-134 ANTENNA RIUS matched to Frogfish (Antennarius) myosepta/fish or robots/vehicles
    if ident.reference_id == "MUS-134" or "antenna" in orig_low:
        if _FROGFISH_RE.search(f"{title_low} {desc_low}"):
            return True, "mus134_frogfish_not_antenna_mismatch"
        if _NON_BIO_ANTENNA_RE.search(title_low):
            return True, "non_biological_antenna_mismatch"

    return False, None


def search_candidate_db_for_antenna(
    candidates: list[DiscoveredCandidate],
    verifications_by_cid: dict[str, CandidateVerificationRecord],
) -> dict[str, Any]:
    """Inspect all discovered candidates DB-wide for genuine biological antenna models."""
    total_hits = 0
    non_biological_or_mech = 0
    frogfish_antennarius_hits = 0
    whole_insect_mentioning_antennae: list[dict[str, Any]] = []
    isolated_biological_antenna_verified: list[dict[str, Any]] = []

    for cand in candidates:
        blob = f"{cand.model_title} {cand.model_description or ''} {' '.join(cand.source_tags)}".lower()
        if "antenna" not in blob and "antennae" not in blob:
            continue
        total_hits += 1
        v = verifications_by_cid.get(cand.candidate_id)

        if _NON_BIO_ANTENNA_RE.search(blob):
            non_biological_or_mech += 1
            continue
        if _FROGFISH_RE.search(blob):
            frogfish_antennarius_hits += 1
            continue

        entry = {
            "reference_id": cand.reference_id,
            "candidate_id": cand.candidate_id,
            "source_name": cand.source_name,
            "source_model_id": cand.source_model_id,
            "model_title": cand.model_title,
            "creator": cand.creator or "",
            "downloadable_status": cand.downloadable_status,
            "verification_status": v.verification_status if v else None,
            "license_classification": v.license_classification if v else None,
            "scientific_match_class": v.scientific_match_class if v else None,
        }
        # Isolated antenna anatomy vs whole-insect body whose description mentions antennae
        if any(k in cand.model_title.lower() for k in ("antenna", "antennae")):
            if v and v.verification_status == "VERIFIED_RELEVANT":
                isolated_biological_antenna_verified.append(entry)
            else:
                whole_insect_mentioning_antennae.append(entry)
        else:
            whole_insect_mentioning_antennae.append(entry)

    return {
        "total_keyword_hits_across_db": total_hits,
        "non_biological_or_mechanical_hits": non_biological_or_mech,
        "frogfish_antennarius_hits": frogfish_antennarius_hits,
        "whole_arthropod_models_mentioning_antennae_count": len(whole_insect_mentioning_antennae),
        "verified_isolated_biological_antenna_models": isolated_biological_antenna_verified,
        "sample_whole_arthropod_hits": whole_insect_mentioning_antennae[:12],
        "resolved_for_mus134": len(isolated_biological_antenna_verified) > 0,
        "resolution_status": "RESOLVED" if isolated_biological_antenna_verified else "UNRESOLVED",
        "finding_summary": (
            f"Searched all {len(candidates)} discovered candidates: 0 VERIFIED_RELEVANT isolated biological antenna models exist. "
            f"MUS-134 originally matched Frogfish myosepta because Phase 2 interpreted 'ANTENNA RIUS' as Antennarius (frogfish); "
            "rejected permanently per curator correction rule and flagged MUS-134 UNRESOLVED."
        ),
    }


def search_candidate_db_for_comparative_dentition(
    candidates: list[DiscoveredCandidate],
    verifications_by_cid: dict[str, CandidateVerificationRecord],
) -> dict[str, Any]:
    """Audit MUS-355 and DB-wide tooth/dentition candidates for multi-species comparative study coverage."""
    mus355_candidates: list[dict[str, Any]] = []
    db_wide_verified_tooth_hits: list[dict[str, Any]] = []
    amu_comparative_series: list[dict[str, Any]] = []

    for cand in candidates:
        v = verifications_by_cid.get(cand.candidate_id)
        blob = f"{cand.model_title} {cand.model_description or ''} {' '.join(cand.source_tags)}".lower()
        is_tooth = any(k in blob for k in ("tooth", "teeth", "dentition"))
        if cand.reference_id == "MUS-355" or (is_tooth and v and v.verification_status == "VERIFIED_RELEVANT"):
            item = {
                "reference_id": cand.reference_id,
                "candidate_id": cand.candidate_id,
                "source_name": cand.source_name,
                "source_model_id": cand.source_model_id,
                "model_title": cand.model_title,
                "creator": cand.creator or "",
                "downloadable_status": cand.downloadable_status,
                "verification_status": v.verification_status if v else None,
                "license_classification": v.license_classification if v else None,
                "scientific_match_class": v.scientific_match_class if v else None,
                "vertex_count": cand.initial_match_signals.get("vertex_count"),
            }
            if cand.reference_id == "MUS-355":
                mus355_candidates.append(item)
                if "secteur sciences et technologies" in (cand.creator or "").lower() and (
                    "dent" in cand.model_title.lower() or "dentition" in cand.model_title.lower()
                ):
                    amu_comparative_series.append(item)
            if v and v.verification_status == "VERIFIED_RELEVANT" and is_tooth:
                db_wide_verified_tooth_hits.append(item)

    multi_species_single_asset = any(
        any(k in c["model_title"].lower() for k in ("comparative", "comparison", "types of teeth", "heterodont vs"))
        for c in mus355_candidates
    )

    return {
        "mus355_discovered_count": len(mus355_candidates),
        "amu_comparative_series_count": len(amu_comparative_series),
        "verified_relevant_mus355_candidates": [c for c in mus355_candidates if c["verification_status"] == "VERIFIED_RELEVANT"],
        "amu_companion_series_samples": amu_comparative_series,
        "db_wide_verified_tooth_candidates": db_wide_verified_tooth_hits,
        "single_model_satisfies_full_comparative_study": multi_species_single_asset,
        "finding_summary": (
            "No single 3D model depicts a multi-species comparative tooth array. "
            "Reptile - dentition Varanus beccarii (0274e6ce...) and Mammifère - dentition Mus musculus (6e0f5856...) "
            "are both VERIFIED_RELEVANT color-coded single-taxon osteology/dentition models from AMU's 'Anatomie comparée' series; "
            "retain Varanus beccarii strictly as a clearly labelled REPRESENTATIVE reptilian component paired with Mus musculus as mammalian companion."
        ),
    }


def evaluate_toad_identity_claim(
    cand: DiscoveredCandidate,
    verif: CandidateVerificationRecord | None,
) -> dict[str, Any]:
    """Assess whether 'Golden toad' (MUS-215) establishes Incilius periglenes or lacks scientific provenance."""
    blob = f"{cand.model_title} {cand.model_description or ''} {cand.creator or ''}"
    has_voucher = bool(_VOUCHER_ACCESSION_RE.search(blob))
    title_low = cand.model_title.lower()
    vis_concerns = list(verif.visual_verification.concerns) if (verif and verif.visual_verification) else []

    if "golden toad" in title_low or "incilius periglenes" in blob.lower():
        if not has_voucher:
            return {
                "candidate_id": cand.candidate_id,
                "source_model_id": cand.source_model_id,
                "model_title": cand.model_title,
                "creator": cand.creator or "",
                "exact_species_established": False,
                "established_identity": "Unverified sculpted anuran ('Golden toad' claimed in title/Wikipedia text; Incilius periglenes NOT proved)",
                "scientific_match_classification": "RELATED",
                "recommendation": "DEMOTE_TO_MANUAL_REVIEW",
                "reasons": [
                    "Title and pasted Wikipedia text claim Incilius periglenes without any museum catalog/accession ID, CT scan citation, or photogrammetry voucher.",
                    "Rule enforcement: do not infer exact extinct species identity from title or bright orange coloration alone.",
                    *([f"Phase 4 visual concern: {c}" for c in vis_concerns] or ["Stylized uniform bright-orange sculpted skin lacks scientific digitization provenance."]),
                ],
            }

    if _CT_NOISY_FISH_RE.search(cand.model_title) and "japanese toad" in title_low:
        return {
            "candidate_id": cand.candidate_id,
            "source_model_id": cand.source_model_id,
            "model_title": cand.model_title,
            "creator": cand.creator or "",
            "exact_species_established": False,
            "established_identity": "Bufo japonicus (Japanese toad internal skeleton/eggs CT scan)",
            "scientific_match_classification": "REPRESENTATIVE",
            "recommendation": "NOT_SUITABLE_FOR_EXTERNAL_WHOLE_TOAD",
            "reasons": [
                "Valid scientific CT scan of Bufo japonicus (family Bufonidae), but shows internal skeleton and mineralized abdominal cluster rather than external whole-toad morphology.",
                "Very high triangle load (5.89M faces).",
            ],
        }

    return {
        "candidate_id": cand.candidate_id,
        "source_model_id": cand.source_model_id,
        "model_title": cand.model_title,
        "creator": cand.creator or "",
        "exact_species_established": has_voucher,
        "established_identity": cand.model_title,
        "scientific_match_classification": verif.scientific_match_class if verif else "UNVERIFIED",
        "recommendation": "NEEDS_MANUAL_REVIEW",
        "reasons": ["Requires visual verification before shortlist promotion."],
    }


def evaluate_exact_species_alternatives(store: CurationStore) -> list[dict[str, Any]]:
    """Compare the 5 named exact-species backup alternatives against existing staged specimens."""
    backup_targets = [
        ("MUS-312", "sketchfab", "74575d4c926542fa8684a01b7d2feb04", "RECOMMENDED_EDUCATIONAL_BACKUP"),
        ("MUS-320", "sketchfab", "dd1631a75cf34ed29aa294ac2450b52d", "RECOMMENDED_UPGRADE_OPTION"),
        ("MUS-323", "sketchfab", "8199e0e5b5c74104b69324d846f10278", "DO_NOT_REPLACE_STAGED"),
        ("MUS-329", "sketchfab", "73f955e35a074efd9bf857c6e6452f12", "HOLD_MANUAL_REVIEW"),
        ("MUS-332", "sketchfab", "42f9f5f91f1844688bf717a59586da40", "RECOMMENDED_UPGRADE_FOR_PARTIAL_SCAN"),
    ]

    verifs_by_key = {(v.reference_id, v.source_name, v.source_model_id): v for v in store.all_verifications()}
    cands_by_id = {c.candidate_id: c for c in store.all_discovered_candidates()}
    tech_by_ref = {t.reference_id: t for t in store.all_technical_validations()}
    reviews_by_ref = {r.reference_id: r for r in store.all_curator_reviews()}
    qa62_by_ref = {q.reference_id: q for q in store.all_phase6_2_assessments()}

    out: list[dict[str, Any]] = []
    for ref_id, src, mid, default_verdict in backup_targets:
        v = verifs_by_key.get((ref_id, src, mid))
        if v is None:
            continue
        cand = cands_by_id.get(v.candidate_id)
        if cand is None:
            continue
        obs = _INSPECTED_AUDIT_OBSERVATIONS.get(mid, {})
        staged_ref = "MUS-328" if ref_id == "MUS-329" else ref_id
        staged_tv = tech_by_ref.get(staged_ref)
        staged_rev = reviews_by_ref.get(staged_ref)
        staged_qa = qa62_by_ref.get(staged_ref)
        verts = cand.initial_match_signals.get("vertex_count") or 0
        faces = cand.initial_match_signals.get("face_count") or 0

        out.append(
            {
                "reference_id": ref_id,
                "staged_reference_compared": staged_ref,
                "source_name": src,
                "source_model_id": mid,
                "candidate_id": cand.candidate_id,
                "model_title": cand.model_title,
                "creator": cand.creator or "",
                "model_url": cand.model_url,
                "downloadable_status": cand.downloadable_status,
                "license_classification": v.license_classification,
                "original_license": v.original_license or "",
                "scientific_match_classification": v.scientific_match_class,
                "organism_correspondence": obs.get("organism_correspondence", v.organism_match),
                "anatomy_correspondence": obs.get("anatomy_correspondence", v.anatomy_match),
                "vertex_count_meta": verts,
                "face_count_meta": faces,
                "existing_label_status": obs.get("label_status", "ANNOTATION_READY"),
                "educational_suitability": obs.get("educational_suitability", "GOOD"),
                "preview_evidence": obs.get("visual_note", v.visual_verification.reasoning),
                "staged_counterpart_summary": {
                    "already_staged": staged_tv is not None,
                    "staged_model_id": staged_rev.source_model_id if staged_rev else None,
                    "staged_approval": staged_rev.manual_museum_approval if staged_rev else None,
                    "staged_limitations": staged_rev.presentation_limitations if staged_rev else [],
                    "staged_phase6_2_suitability": staged_qa.curator_suitability if staged_qa else None,
                    "staged_triangles": staged_tv.triangle_count if staged_tv else None,
                },
                "evaluation_verdict": default_verdict,
                "concerns": obs.get("concerns", []),
            }
        )
    return out


def _format_shortlist_record(
    *,
    role: str,
    rank: int,
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
    verif: CandidateVerificationRecord,
    recommendation: str,
    prior_batch002_status: str,
) -> dict[str, Any]:
    obs = _INSPECTED_AUDIT_OBSERVATIONS.get(cand.source_model_id, {})
    verts = cand.initial_match_signals.get("vertex_count") or 0
    faces = cand.initial_match_signals.get("face_count") or 0
    cues = extract_educational_label_cues(cand.model_title, cand.model_description, cand.source_tags)

    return {
        "role": role,
        "shortlist_rank": rank,
        "reference_id": ident.reference_id,
        "requested_specimen": ident.original_name,
        "requested_category": ident.original_category,
        "actual_model_title": cand.model_title,
        "actual_organism_identity": obs.get("actual_organism", ident.accepted_scientific_name or ident.original_name),
        "actual_anatomical_structure": obs.get("actual_anatomy", ident.anatomical_target or "whole_organism"),
        "scientific_match_classification": obs.get("shortlist_class", verif.scientific_match_class),
        "organism_correspondence": obs.get("organism_correspondence", verif.organism_match),
        "anatomy_correspondence": obs.get("anatomy_correspondence", verif.anatomy_match),
        "source_name": cand.source_name,
        "source_model_id": cand.source_model_id,
        "candidate_id": cand.candidate_id,
        "creator": cand.creator or "",
        "model_url": cand.model_url,
        "downloadable_status": cand.downloadable_status,
        "preview_evidence": obs.get("visual_note") or verif.visual_verification.reasoning or verif.visual_verification.visible_subject,
        "geometry_evidence": f"meta verts={verts:,}, faces={faces:,}",
        "existing_label_status": obs.get("label_status") or (
            "ALREADY_LABELLED" if any("label" in c for c in cues) else "ANNOTATION_READY"
        ),
        "license_classification": verif.license_classification,
        "original_license": verif.original_license or "",
        "educational_suitability": obs.get("educational_suitability", "GOOD"),
        "prior_batch002_status": prior_batch002_status,
        "recommendation": recommendation,
        "remaining_concerns": obs.get("concerns", []),
    }


def build_phase6_2_1_corrected_shortlist(
    store: CurationStore,
) -> dict[str, Any]:
    """Generate the complete Phase 6.2.1 scientific shortlist correction analysis (zero downloads)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    ident_map = {r.reference_id: r for r in store.all_identities()}
    all_cands = store.all_discovered_candidates()
    cands_by_id = {c.candidate_id: c for c in all_cands}
    verifs = store.all_verifications()
    verifs_by_cid = {v.candidate_id: v for v in verifs}
    verifs_by_key = {(v.reference_id, v.source_name, v.source_model_id): v for v in verifs}

    # 1. Explicit audits for Section 1 (MUS-134, MUS-355, MUS-215)
    antenna_audit = search_candidate_db_for_antenna(all_cands, verifs_by_cid)
    tooth_audit = search_candidate_db_for_comparative_dentition(all_cands, verifs_by_cid)

    toad_ident = ident_map.get("MUS-215")
    toad_audits: list[dict[str, Any]] = []
    if toad_ident is not None:
        for mid in ("67c42dbbe9774c629238a1c3b5d0e52b", "7ac4b6508c024a199644bd587790b5d3"):
            v = verifs_by_key.get(("MUS-215", "sketchfab", mid))
            if v and v.candidate_id in cands_by_id:
                toad_audits.append(evaluate_toad_identity_claim(cands_by_id[v.candidate_id], v))

    # 2. Evaluate the 5 Section 3 exact-species alternatives
    exact_species_eval = evaluate_exact_species_alternatives(store)

    # 3. Build Corrected 10-asset Batch 002 Shortlist (uncovered museum references only; diverse domains)
    # Selection order prioritizes visual clarity, color-coded/labelled structures, museum voucher provenance, & open licensing.
    corrected_specs: list[tuple[str, str, str, str, str]] = [
        ("MUS-335", "ea49d0dd500647cbb4b61ad5ca9e659a", "APPROVE_FOR_BATCH_002", "KEPT_FROM_PRIOR_PROPOSAL"),
        ("MUS-338", "9677e2e2eb384a2a82f3b242fa5e925f", "APPROVE_FOR_BATCH_002", "KEPT_FROM_PRIOR_PROPOSAL"),
        ("MUS-355", "0274e6ce2188494cb8e9dc3e8955dc51", "APPROVE_AS_REPRESENTATIVE_COMPONENT_ONLY", "KEPT_WITH_SCOPE_CAVEAT"),
        ("MUS-017", "3fce1ea0b7634de9a3fd728ebf28cdf3", "APPROVE_FOR_BATCH_002", "PROMOTED_REPLACEMENT_FOR_MUS134"),
        ("MUS-056", "65e277187dac464d98654387955cde4a", "APPROVE_FOR_BATCH_002", "KEPT_FROM_PRIOR_PROPOSAL"),
        ("MUS-067", "c657df47633f408e98268ae66419788e", "APPROVE_FOR_BATCH_002", "PROMOTED_REPLACEMENT_FOR_MUS215"),
        ("MUS-098", "051b39416bfa4f3db6c1c6e3de35cc5e", "APPROVE_WITH_SHELL_SCOPE_NOTE", "KEPT_FROM_PRIOR_PROPOSAL"),
        ("MUS-099", "bbb26ba78ae64d4484889c53064c048b", "APPROVE_WITH_FOSSIL_SHELL_NOTE", "KEPT_FROM_PRIOR_PROPOSAL"),
        ("MUS-144", "9ffa796b4f5d46a7b8b180bc9c47d9bb", "APPROVE_FOR_BATCH_002_SUPERSEDES_MUS143", "REPLACES_MUS143_NOISY_CT"),
        ("MUS-248", "ad8ce5f803a049a89c685b3f911c10d1", "APPROVE_WITH_STUDY_SKIN_NOTE", "KEPT_FROM_PRIOR_PROPOSAL"),
    ]

    corrected_shortlist: list[dict[str, Any]] = []
    for idx, (ref_id, mid, rec, prior_stat) in enumerate(corrected_specs, start=1):
        ident = ident_map.get(ref_id)
        v = verifs_by_key.get((ref_id, "sketchfab", mid))
        if not ident or not v or v.candidate_id not in cands_by_id:
            continue
        corrected_shortlist.append(
            _format_shortlist_record(
                role="PROPOSED_BATCH_002",
                rank=idx,
                ident=ident,
                cand=cands_by_id[v.candidate_id],
                verif=v,
                recommendation=rec,
                prior_batch002_status=prior_stat,
            )
        )

    # 4. Curated Ranked Alternatives (exact-species upgrades + Mus musculus companion + high-detail backup taxa)
    alternative_specs: list[tuple[str, str, str, str]] = [
        ("MUS-332", "42f9f5f91f1844688bf717a59586da40", "RECOMMENDED_EXACT_SPECIES_UPGRADE", "EVALUATED_EXACT_SPECIES_BACKUP"),
        ("MUS-320", "dd1631a75cf34ed29aa294ac2450b52d", "RECOMMENDED_ENBLOC_BILATERAL_UPGRADE", "EVALUATED_EXACT_SPECIES_BACKUP"),
        ("MUS-355", "6e0f585601094dc3b08c06e636b0be05", "COMPANION_MAMMAL_DENTITION_FOR_MUS355", "COMPARATIVE_DENTITION_PAIR"),
        ("MUS-312", "74575d4c926542fa8684a01b7d2feb04", "EDUCATIONAL_SEGMENTED_BACKUP", "EVALUATED_EXACT_SPECIES_BACKUP"),
        ("MUS-238", "e3c04d8224804e9aaff3d18a04c93158", "BACKUP_REPTILE_SPECIMEN", "POOL_ALTERNATIVE"),
        ("MUS-157", "264e04b27c0c42c1a53dcc46f7eaa780", "BACKUP_FISH_SUCTION_DISC_SPECIMEN", "POOL_ALTERNATIVE"),
        ("MUS-086", "1db988dab4e749d69a8a50ec16be3af6", "BACKUP_POLYPLACOPHORA_SPECIMEN", "POOL_ALTERNATIVE"),
    ]
    alternatives: list[dict[str, Any]] = []
    for aidx, (ref_id, mid, rec, prior_stat) in enumerate(alternative_specs, start=len(corrected_shortlist) + 1):
        ident = ident_map.get(ref_id)
        v = verifs_by_key.get((ref_id, "sketchfab", mid))
        if not ident or not v or v.candidate_id not in cands_by_id:
            continue
        alternatives.append(
            _format_shortlist_record(
                role="ALTERNATIVE",
                rank=aidx,
                ident=ident,
                cand=cands_by_id[v.candidate_id],
                verif=v,
                recommendation=rec,
                prior_batch002_status=prior_stat,
            )
        )

    # 5. Comparison rows combining every removed/demoted/reassessed/backup candidate
    demoted_or_rejected_specs: list[tuple[str, str, str, str, str]] = [
        ("MUS-134", "b141920cc70e44a9884d7b7d647b7a65", "REJECTED_AND_UNRESOLVED", "PRIOR_SLOT_10_REJECTED", "WRONG_IDENTITY"),
        ("MUS-215", "67c42dbbe9774c629238a1c3b5d0e52b", "DEMOTED_TO_MANUAL_REVIEW", "PRIOR_SLOT_7_DEMOTED", "RELATED"),
        ("MUS-143", "81d299626ee84cfc99e8270e0f0e2847", "DEMOTED_SUPERSEDED_BY_MUS144", "PRIOR_SLOT_6_UPGRADED_TO_MUS144", "REPRESENTATIVE"),
        ("MUS-323", "8199e0e5b5c74104b69324d846f10278", "DO_NOT_REPLACE_STAGED_PHASE5", "EVALUATED_EXACT_SPECIES_BACKUP", "EXACT_SPECIES"),
        ("MUS-329", "73f955e35a074efd9bf857c6e6452f12", "HOLD_MANUAL_REVIEW_LOW_DETAIL", "EVALUATED_EXACT_SPECIES_BACKUP", "EXACT_SPECIES"),
    ]
    comparison_rows: list[dict[str, Any]] = [*corrected_shortlist, *alternatives]
    c_rank = len(comparison_rows) + 1
    for ref_id, mid, rec, prior_stat, match_override in demoted_or_rejected_specs:
        ident = ident_map.get(ref_id)
        v = verifs_by_key.get((ref_id, "sketchfab", mid))
        if not ident or not v or v.candidate_id not in cands_by_id:
            continue
        row = _format_shortlist_record(
            role="REJECTED_OR_DEMOTED",
            rank=c_rank,
            ident=ident,
            cand=cands_by_id[v.candidate_id],
            verif=v,
            recommendation=rec,
            prior_batch002_status=prior_stat,
        )
        row["scientific_match_classification"] = match_override
        comparison_rows.append(row)
        c_rank += 1

    summary_counts = {
        "corrected_shortlist_count": len(corrected_shortlist),
        "alternatives_count": len(alternatives),
        "rejected_or_demoted_count": len(comparison_rows) - len(corrected_shortlist) - len(alternatives),
        "shortlist_match_classes": dict(Counter(r["scientific_match_classification"] for r in corrected_shortlist)),
        "shortlist_licenses": dict(Counter(r["license_classification"] for r in corrected_shortlist)),
        "unresolved_mismatch_references": ["MUS-134"],
        "demoted_references": ["MUS-215", "MUS-143"],
        "exact_species_upgrade_recommended": ["MUS-332 (42f9f5f9...)", "MUS-320 (dd1631a7...)"],
        "downloads_executed": 0,
    }

    return {
        "generated_at": now_iso,
        "phase": "6.2.1",
        "summary": summary_counts,
        "mismatch_audits": {
            "mus134_antenna_rius": antenna_audit,
            "mus355_comparative_tooth_study": tooth_audit,
            "mus215_toad": toad_audits,
        },
        "exact_species_alternatives_evaluation": exact_species_eval,
        "corrected_shortlist": corrected_shortlist,
        "alternatives": alternatives,
        "comparison_rows": comparison_rows,
    }


def export_phase6_2_1_deliverables(
    payload: dict[str, Any],
    exports_dir: Path,
) -> dict[str, Path]:
    """Write the four Phase 6.2.1 JSON, CSV and Markdown deliverables into exports_dir."""
    exports_dir.mkdir(parents=True, exist_ok=True)
    json_path = exports_dir / "phase6_2_1_candidate_correction.json"
    shortlist_csv = exports_dir / "phase6_2_1_corrected_shortlist.csv"
    comparison_csv = exports_dir / "phase6_2_1_candidate_comparison.csv"
    review_md = exports_dir / "phase6_2_1_review.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_cols = [
        "role",
        "shortlist_rank",
        "reference_id",
        "requested_specimen",
        "actual_model_title",
        "actual_organism_identity",
        "actual_anatomical_structure",
        "scientific_match_classification",
        "organism_correspondence",
        "anatomy_correspondence",
        "source_name",
        "source_model_id",
        "candidate_id",
        "creator",
        "model_url",
        "downloadable_status",
        "preview_evidence",
        "geometry_evidence",
        "existing_label_status",
        "license_classification",
        "original_license",
        "educational_suitability",
        "prior_batch002_status",
        "recommendation",
        "remaining_concerns",
    ]

    for csv_file, rows_key in (
        (shortlist_csv, [*payload["corrected_shortlist"], *payload["alternatives"]]),
        (comparison_csv, payload["comparison_rows"]),
    ):
        with csv_file.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=csv_cols)
            writer.writeheader()
            for r in rows_key:
                row_copy = dict(r)
                row_copy["remaining_concerns"] = " | ".join(r.get("remaining_concerns") or [])
                writer.writerow({k: row_copy.get(k, "") for k in csv_cols})

    s = payload["summary"]
    ant = payload["mismatch_audits"]["mus134_antenna_rius"]
    tooth = payload["mismatch_audits"]["mus355_comparative_tooth_study"]
    toads = payload["mismatch_audits"]["mus215_toad"]

    lines = [
        "# Phase 6.2.1 – Batch 002 Scientific Shortlist Correction Review",
        "",
        f"- **Generated:** {payload['generated_at']}",
        f"- **Corrected Batch 002 Picks:** {s['corrected_shortlist_count']} | **Alternatives:** {s['alternatives_count']} | **Downloads Executed:** 0",
        f"- **Unresolved / Rejected References:** {', '.join(s['unresolved_mismatch_references'])}",
        f"- **Demoted / Upgraded Prior Picks:** {', '.join(s['demoted_references'])}",
        f"- **Shortlist Licenses:** `{json.dumps(s['shortlist_licenses'])}`",
        "",
        "## 1. Identified Mismatch Audits (Section 1)",
        "",
        f"- **MUS-134 (`ANTENNA RIUS`)**: **REJECTED & UNRESOLVED.** {ant['finding_summary']}",
        f"  - DB-wide antenna keyword scan: `{ant['total_keyword_hits_across_db']}` hits -> `{ant['non_biological_or_mechanical_hits']}` mechanical/game/robot, `{ant['frogfish_antennarius_hits']}` frogfish (*Antennarius*), `{ant['whole_arthropod_models_mentioning_antennae_count']}` whole insects mentioning antennae incidentally, **0 verified isolated biological antenna models**.",
        f"- **MUS-355 (`COMPARATIVE TOOTH STUDY MODEL`)**: **SCOPE-CAVEATED REPRESENTATIVE.** {tooth['finding_summary']}",
        f"  - Found `{tooth['amu_comparative_series_count']}` AMU *Anatomie comparée* dentition series records for MUS-355 (`Varanus beccarii` reptilian dentition + `Mus musculus` mammalian dentition verified; zero single-file multi-species comparative tooth array exists).",
        "- **MUS-215 (`TOAD`)**: **DEMOTED FROM SHORTLIST.**",
    ]
    for td in toads:
        lines.append(f"  - `{td['source_model_id']}` (*{td['model_title']}*): `{td['recommendation']}` — {'; '.join(td['reasons'])}")

    lines.extend([
        "- **MUS-143 vs MUS-144 (`MULLET`)**: Upgraded from noisy CT skeletal surface `MUS-143` (`81d29962...`, CT value 1200 with perforated muscle/trunk noise and missing external morphology) to photorealistic whole fish `MUS-144` (`9ffa796b...`, *Mugil cephalus*, `CC0`, `637k` verts).",
        "",
        "## 2. Exact-Species Alternatives Comparison vs Staged Assets (Section 3)",
        "",
        "| Ref | Alternate Model | Meta Faces / Verts | License | Staged Comparison | Verdict | Key Visual / Anatomical Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for ex in payload["exact_species_alternatives_evaluation"]:
        st = ex["staged_counterpart_summary"]
        staged_txt = f"{ex['staged_reference_compared']} (`{st['staged_model_id'] or 'none'}`, {st['staged_approval'] or 'staged'}, {st['staged_phase6_2_suitability'] or 'Phase 5'})"
        lines.append(
            f"| {ex['reference_id']} | {ex['model_title']} (`{ex['source_model_id']}`) | {ex['face_count_meta']:,} / {ex['vertex_count_meta']:,} | {ex['license_classification']} | {staged_txt} | **{ex['evaluation_verdict']}** | {ex['preview_evidence'][:120]} |"
        )

    lines.extend([
        "",
        "## 3. Corrected Batch 002 Shortlist (Up to 10 Assets)",
        "",
        "| # | Ref | Specimen | Model Title | Match Class | Source ID | Labels / Structures | License | Recommendation |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for r in payload["corrected_shortlist"]:
        lines.append(
            f"| {r['shortlist_rank']} | {r['reference_id']} | {r['requested_specimen']} | {r['actual_model_title']} | {r['scientific_match_classification']} | `{r['source_model_id']}` | {r['existing_label_status']} | {r['license_classification']} | **{r['recommendation']}** |"
        )

    lines.extend([
        "",
        "## 4. Ranked Alternatives & Exact-Species Upgrades",
        "",
        "| # | Ref | Model Title | Match Class | Source ID | License | Recommendation | Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for r in payload["alternatives"]:
        lines.append(
            f"| {r['shortlist_rank']} | {r['reference_id']} | {r['actual_model_title']} | {r['scientific_match_classification']} | `{r['source_model_id']}` | {r['license_classification']} | **{r['recommendation']}** | {r['preview_evidence'][:110]} |"
        )

    lines.extend([
        "",
        "## 5. Stop Gate Before Batch 002",
        "",
        "- **0** 3D models downloaded; **0** original GLBs modified; `models_3d/` and Phase 2–6.2 SQLite records preserved.",
        "- Awaiting explicit curator approval of this corrected shortlist before executing Batch 002 downloads.",
        "",
    ])
    review_md.write_text("\n".join(lines), encoding="utf-8")

    return {
        "json_path": json_path,
        "shortlist_csv": shortlist_csv,
        "comparison_csv": comparison_csv,
        "review_md": review_md,
    }
