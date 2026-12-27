"""Read-only Collection Coverage Audit & Batch 003 Acquisition Planning (362 Eligible Records).

Strict non-destructive & curation-only safeguards:
- 100% READ-ONLY against `agent_cache.sqlite` (never mutates Phase 2-6.2.4 records).
- NEVER downloads 3D models, NEVER auto-approves any candidate, NEVER executes pending
  Batch 002 curator commands, NEVER promotes files to `models_3d/`, and NEVER counts
  `PENDING_CURATOR_REVIEW`, unapproved Phase 4 results, or legacy `models_3d/` archive
  entries as collected/approved coverage.
- Only the 10 explicit curator `APPROVED` records in `stage6_curator_reviews` count
  as collected (`APPROVED_EXACT_MODEL` or `APPROVED_REPRESENTATIVE_MODEL`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from src.config import EXPORTS_DIR, ensure_directories
from src.curation.batch_selector import _MATCH_CLASS_PRIORITY, reconcile_eligible_pool
from src.curation.discovery_models import DiscoveredCandidate
from src.curation.licensing import evaluate_license_eligibility
from src.curation.models import NormalizedSpecimenRecord
from src.curation.stage6_2_1_shortlist import (
    _INSPECTED_AUDIT_OBSERVATIONS,
    is_curated_shortlist_mismatch,
)
from src.curation.store import CurationStore
from src.curation.verification_models import CandidateVerificationRecord

CoverageStatus = Literal[
    "APPROVED_EXACT_MODEL",
    "APPROVED_REPRESENTATIVE_MODEL",
    "PENDING_CURATOR_REVIEW",
    "CANDIDATES_REQUIRE_VERIFICATION",
    "NO_SUITABLE_CANDIDATE",
    "REQUIRES_BETTER_ALTERNATIVE",
    "LICENSING_HOLD",
    "SCIENTIFIC_IDENTITY_UNRESOLVED",
]

# Uncovered references whose top verified candidates were explicitly demoted in Phase 6.2.1/6.2.3
# audit inspections (noise, partial crops, fossil substitution, provenance gaps, AI sculpts, or ambiguity).
_DEMOTED_UNCOVERED_REASONS: dict[str, str] = {
    "MUS-143": "Candidate 81d299626ee8 (CT scan Thick-zipped Mullet) shows thresholded bone holes and omits external soft anatomy; search intact Mugil/Planiliza photogrammetry or pair with MUS-144.",
    "MUS-154": "Ambiguous catalog name 'CAT FISH (MURREL)' matched Channa argus (murrel/snakehead) rather than Siluriformes catfish; confirm intended taxon or source Siluriformes scan.",
    "MUS-169": "Verified candidate 6687a6f71fa9 (Homonotichthys) is a Cretaceous fossil slab fish rather than a representative extant bony teleost.",
    "MUS-215": "Candidate 67c42dbbe977 ('Golden toad' sculpt by Curatorium) lacks voucher provenance and anatomical confirmation of Incilius periglenes (demoted Phase 6.2.1).",
    "MUS-329": "Candidate 73f955e35a07 ('Human Skull with Brain Model') is superiorly cropped with washed-out white CT shading and occluded brain (demoted Phase 6.2.1).",
    "MUS-331": "Candidate 0bdeaab21c5c represents fossil Homo erectus/ergaster (OH-9) without mandible rather than an anatomical Homo sapiens skull.",
    "MUS-360": "Candidate a2c6d298e637 ('DNA Double Helix [TRIPO]') is an AI-generated Tripo mesh rather than an accurate double-helix pedagogical model.",
}

# Staged or approved references that require better anatomical/stage/quality alternatives even though an asset exists.
_STAGED_BETTER_ALTERNATIVE_NOTES: dict[str, tuple[str, str]] = {
    "MUS-332": ("APPROVED_WITH_LIMITATION_UPGRADE_PENDING", "Phase 5 cranium 5f84fe61 is cropped (PARTIAL_CROPPED_SCAN); Batch 002 complete cat skull 42f9f5f91f awaits pending curator approval."),
    "MUS-034": ("APPROVED_LIFE_STAGE_REPRESENTATIVE", "Approved Papilio machaon asset depicts pupa/chrysalis stage; seek adult butterfly or full metamorphosis series."),
    "MUS-093": ("APPROVED_HIGHER_TAXON_REPRESENTATIVE", "Approved Freshwater Pearl Mussel is family/order representative only; seek Unionidae exact binomial or internal anatomy."),
    "MUS-319": ("PENDING_STAGED_NEEDS_ANNOTATION_CLEANUP", "Batch 001 Human Liver 727821a93b has stylized shader and 6 floating 3D text slabs; consider clean unencumbered anatomical liver."),
    "MUS-320": ("PENDING_STAGED_PARTIAL_ORGAN", "Batch 001 Right Lung b9b2ea76e6 depicts single lobe only; consider bilateral human lungs + bronchial tree."),
    "MUS-314": ("PENDING_STAGED_FOSSIL_FRAGMENT", "Batch 001 Irhoud 3 mandible 7a7ff4513c is a fossil hominid CT fragment; consider clean complete modern human mandible."),
    "MUS-330": ("PENDING_STAGED_ARCHAEOLOGICAL_CAST", "Batch 001 Oberkassel skull 66b2b96702 is an archaeological cast (1.94M tris); consider modern clean Homo sapiens cranium."),
    "MUS-056": ("PENDING_STAGED_MICRO_CT_BOUNDARIES", "Batch 002 Oryctes nasicornis 65e277187d held for ventral/leg micro-CT scan boundary inspection."),
    "MUS-355": ("PENDING_STAGED_HEAVY_COMPANION_MESH", "Batch 002 Mus musculus companion 6e0f585601 decimation failed seam test (3.036M original held); seek welded or lower-poly mammalian dentition companion."),
}

# Clean high-priority Batch 003 shortlist selection (strictly uncovered, zero mismatches,
# excludes demoted refs, verified previews & provenance, distinct educational coverage).
BATCH003_PREFERRED_ASSET_OVERRIDES: dict[str, tuple[str, str]] = {
    "MUS-238": ("e3c04d8224804e9aaff3d18a04c93158", "Exact genus Uromastyx acanthinura museum specimen (Museo UV Historia Natural, CC_BY)."),
    "MUS-248": ("ad8ce5f803a049a89c685b3f911c10d1", "Museum study skin Southern Pied-Babbler LACM-79469 (MooreLab, CC_BY)."),
    "MUS-035": ("456c8d2b022f4aaabf2fe843e872a282", "High-detail CC0 photogrammetry Chinese Red-headed Centipede (ffish.asia)."),
    "MUS-037": ("d951c0870cd048a88711aa2dce1a6398", "High-detail CC0 photogrammetry Meimuna iwasakii cicada (ffish.asia)."),
    "MUS-042": ("0e0ea664998c4a368472a4c23ff205d2", "CC0 photogrammetry Greater Blue Skimmer dragonfly adult (ffish.asia)."),
    "MUS-043": ("d2cb9cbf4fd54c479158c776a84618f4", "CC0 photogrammetry Ezo Green-eyed Skimmer adult (ffish.asia)."),
    "MUS-047": ("db05a3eed3474db8b20445cb04c8b844", "High-detail Antarctic amphipod Stegopanoploea scan, 617k verts (mverheye, CC_BY)."),
    "MUS-051": ("3144a284a13b41b196d64d0dd72f345b", "CC0 photogrammetry Yattoko Amabiko millipede (covers MUS-051, MUS-052, MUS-079)."),
    "MUS-061": ("ce7c22309f824131be0882a8f4d90528", "CC0 photogrammetry Maja spinigera spider crab (covers MUS-061, MUS-082)."),
    "MUS-086": ("ae5d3d2e93fe40c1b4401c4bd6304b4e", "CC0 museum shell Stenoplax conspicua PRI 76778 (covers MUS-086, MUS-087)."),
    "MUS-091": ("34f9db0aaac5481f9251481e42ce8eac", "CC0 photogrammetry Cristaria tenuis freshwater mussel (covers MUS-091, MUS-092, MUS-095)."),
    "MUS-114": ("7ea67daa8b43498186af9004f1cef1e4", "CC0 photogrammetry Clypeaster japonicus cake urchin (ffish.asia)."),
    "MUS-131": ("8a83411fe16b407a84fac1bfb4826221", "Detailed 3D Sea lamprey anatomical scan (Alain Sorazu, CC_BY_SA)."),
    "MUS-146": ("f00d3f9e6f59431e9a438f5d7571645d", "CC0 photogrammetry Channa argus spotted snakehead (731k verts; covers MUS-146, MUS-147)."),
    "MUS-157": ("264e04b27c0c42c1a53dcc46f7eaa780", "CC0 photogrammetry Echeneis naucrates sharksucker showing dorsal disc (ffish.asia)."),
    "MUS-158": ("4e32ce898e4b4fad96860c45d9ac04af", "CC0 photogrammetry Anguilla japonica Japanese eel (covers MUS-158, MUS-159, MUS-175)."),
    "MUS-163": ("50a885b437134ea5a7800ad6985ee588", "CC0 photogrammetry Periophthalmus modestus mudskipper (ffish.asia)."),
    "MUS-170": ("6e73c83cf10f4c6f8189dff3b4936ff6", "CC0 photogrammetry inflated Diodon balloonfish (ffish.asia)."),
    "MUS-198": ("57b098657ebf49c9b718f407b70f6d25", "CC0 photogrammetry Rhinobatos schlegelii guitarfish (covers MUS-198, MUS-199)."),
    "MUS-230": ("af459d1d6a1640038ceb9bf70af93b70", "CC0 photogrammetry Japanese gecko lizard (ffish.asia)."),
    "MUS-031": ("5b05b3da1eec4412be8ef2172efa2c5f", "Blaschka historic glass scientific model of Sand Mason Worm (Univ. of Dundee, CC_BY_NC_SA; glass model limitation documented)."),
    "MUS-356": ("e204c18a3e3246cc888f51d5820c3da1", "Natural History Museum Vienna Lesser starlet coral NHMW-ZOO-EV-0008797 (CC_BY_NC)."),
}


def _build_improved_query_suggestion(ident: NormalizedSpecimenRecord) -> str:
    """Construct targeted scientific/anatomical recovery queries without inventing taxonomy."""
    sci = ident.accepted_scientific_name or ident.scientific_name or ""
    syns = ", ".join(ident.synonyms[:2]) if ident.synonyms else ""
    anat = ident.anatomical_target or ""
    name = ident.original_name
    parts: list[str] = []
    if sci:
        parts.append(f'"{sci}" {anat}'.strip())
    if syns:
        parts.append(f"synonyms: {syns}")
    if ident.identity_type == "human_anatomy":
        parts.append(f'Homo sapiens anatomical 3D model "{name}" (NIH 3D / Sketchfab anatomy)')
    elif ident.resolution_status == "UNRESOLVED":
        parts.append(f"Curator spelling/label check for '{name}' ({ident.original_category}), then query Smithsonian 3D + MorphoSource + Sketchfab")
    else:
        parts.append(f"Query Sketchfab downloadable + MorphoSource Open + Smithsonian 3D CC0 for {sci or name}")
    return " | ".join(parts)


def _rank_verif_key(
    ident: NormalizedSpecimenRecord,
    cand: DiscoveredCandidate,
    v: CandidateVerificationRecord,
) -> tuple[Any, ...]:
    tier = _MATCH_CLASS_PRIORITY.get(v.scientific_match_class, 9)
    st_rank = {
        "VERIFIED_RELEVANT": 0,
        "NEEDS_MANUAL_REVIEW": 1,
        "UNVERIFIED_NO_PREVIEW": 2,
        "EXTERNAL_RESEARCH_REFERENCE": 3,
        "REJECTED_MISMATCH": 4,
    }.get(v.verification_status, 5)
    elig = evaluate_license_eligibility(v.license_classification, cand.downloadable_status)
    elig_rank = 0 if elig["eligible_for_auto_download"] else 1
    dl_rank = 0 if (cand.downloadable_status or "").lower() == "downloadable" else 1
    scr_rank = {
        "STRONG_MATCH": 0,
        "POSSIBLE_MATCH": 1,
        "WEAK_MATCH": 2,
        "EXTERNAL_RESEARCH_REFERENCE": 3,
        "OBVIOUS_MISMATCH": 4,
    }.get(v.metadata_screening.screening_tier, 5)
    return (st_rank, elig_rank, dl_rank, tier, scr_rank, -v.confidence, cand.source_name, cand.source_model_id)


def _build_batch003_contact_sheet(
    shortlist: list[dict[str, Any]],
    out_png: Path,
    generated_at: str,
) -> Path | None:
    if not shortlist:
        return None
    cols = 4
    rows_n = math.ceil(len(shortlist) / cols)
    tile_w, tile_h = 440, 295
    img_h = 185
    pad = 14
    header_h = 84
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + rows_n * (tile_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, canvas_w, header_h], fill=(22, 33, 46))
    draw.text((16, 12), f"Batch 003 Prioritized Shortlist Visual Preview Sheet ({len(shortlist)} Unique Candidate Models)", fill=(255, 255, 255), font=font)
    draw.text((16, 34), "ALL items are UNAPPROVED and PENDING curator authorization prior to any download | Representative limits explicitly labelled", fill=(210, 224, 238), font=font)
    draw.text((16, 54), f"Generated: {generated_at} | Sources inspected from Phase 4 cached thumbnails (0 new downloads)", fill=(165, 190, 215), font=font)

    for idx, entry in enumerate(shortlist):
        r_idx = idx // cols
        c_idx = idx % cols
        x0 = pad + c_idx * (tile_w + pad)
        y0 = header_h + pad + r_idx * (tile_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(255, 255, 255), outline=(44, 118, 178), width=2)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + 22], fill=(44, 118, 178))
        refs_str = ",".join(entry["covers_reference_ids"])
        draw.text((x0 + 8, y0 + 5), f"#{entry['priority_rank']:02d} {refs_str} | {entry['license_classification']} | {entry['scientific_match_class']}", fill=(255, 255, 255), font=font)

        img_path = entry.get("cached_preview_path") or ""
        if img_path and Path(img_path).is_file():
            try:
                im = Image.open(img_path).convert("RGB")
                im.thumbnail((tile_w - 16, img_h - 8))
                px = x0 + (tile_w - im.width) // 2
                py = y0 + 26 + (img_h - im.height) // 2
                canvas.paste(im, (px, py))
            except Exception:
                draw.text((x0 + 16, y0 + 80), "[Preview load error]", fill=(160, 40, 40), font=font)
        else:
            draw.text((x0 + 16, y0 + 80), "[Preview unavailable]", fill=(140, 90, 40), font=font)

        cap_y = y0 + 26 + img_h
        draw.text((x0 + 8, cap_y + 2), f"{entry['model_title'][:54]}", fill=(20, 26, 36), font=font)
        draw.text((x0 + 8, cap_y + 18), f"Catalog: {entry['primary_item_name'][:32]} | ID: {entry['source_model_id'][:12]}", fill=(55, 70, 88), font=font)
        draw.text((x0 + 8, cap_y + 34), f"Creator: {entry['creator'][:32]} | Verts: {entry['vertex_count'] or 'N/A'}", fill=(70, 85, 102), font=font)
        draw.text((x0 + 8, cap_y + 50), f"Scope: {entry['scope_note'][:56]}", fill=(92, 60, 30), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def run_collection_coverage_audit(
    store: CurationStore | None = None,
    exports_dir: Path | None = None,
    batch003_limit: int = 20,
) -> dict[str, Any]:
    """Build the authoritative 362-record collection coverage matrix, gap lists, and Batch 003 plan.

    Strictly read-only against SQLite; writes audit/planning deliverables only to `exports_dir`.
    """
    ensure_directories()
    target_exports = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    target_exports.mkdir(parents=True, exist_ok=True)

    own_store = store is None
    active_store = store or CurationStore()
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        all_idents = active_store.all_identities()
        eligible_idents = [r for r in all_idents if r.routing_action == "identity_resolution"]
        cands_by_id = {c.candidate_id: c for c in active_store.all_discovered_candidates()}
        verifs = active_store.all_verifications()
        revs = active_store.all_curator_reviews()
        tech_by_cid = {t.candidate_id: t for t in active_store.all_technical_validations()}
        p62_b2 = {
            r.candidate_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_002", assessment_version="phase6_2_2_v1")
        }
        p62_b2opt = {
            r.candidate_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_002_opt", assessment_version="phase6_2_3_v1")
        }
        p62_b1 = {
            r.candidate_id: r
            for r in active_store.all_phase6_2_assessments(batch_id="batch_001", assessment_version="phase6_2_v1")
        }
        if not p62_b1:
            p62_b1 = {
                r.candidate_id: r
                for r in active_store.all_phase6_2_assessments()
                if r.batch_id == "batch_001"
            }

        prev_by_url = {p.preview_url: p for p in active_store.all_preview_cache_entries()}
        _, remaining_pool, _ = reconcile_eligible_pool(active_store)
        rem_by_ref: dict[str, list[CandidateVerificationRecord]] = defaultdict(list)
        for _, vs in remaining_pool:
            for v in vs:
                rem_by_ref[v.reference_id].append(v)

        vers_by_ref: dict[str, list[CandidateVerificationRecord]] = defaultdict(list)
        for v in verifs:
            vers_by_ref[v.reference_id].append(v)
        revs_by_ref: dict[str, list] = defaultdict(list)
        for r in revs:
            revs_by_ref[r.reference_id].append(r)

        # Also map existing downloaded/staged models by (source_name, source_model_id)
        dl_by_key = {
            (d.source_name, d.source_model_id): d
            for d in active_store.all_download_attempts()
            if d.download_status in ("DOWNLOADED", "SKIPPED_EXISTING") and d.local_path
        }

        matrix_rows: list[dict[str, Any]] = []
        gaps_rows: list[dict[str, Any]] = []
        better_alt_rows: list[dict[str, Any]] = []
        verification_queue_rows: list[dict[str, Any]] = []

        for ident in eligible_idents:
            rid = ident.reference_id
            vs = vers_by_ref[rid]
            rs = revs_by_ref[rid]
            non_rej_pending_cnt = sum(
                1 for v in vs if v.verification_status not in ("REJECTED_MISMATCH", "EXTERNAL_RESEARCH_REFERENCE")
            )

            approved_revs = [r for r in rs if r.manual_museum_approval == "APPROVED"]
            pending_revs = [r for r in rs if r.manual_museum_approval == "PENDING_CURATOR_REVIEW"]

            resolved_sci = ident.accepted_scientific_name or ident.scientific_name or "UNRESOLVED"
            tax_conf = f"{ident.resolution_status} ({ident.identity_confidence:.2f})"
            better_alt_flag = False
            better_alt_reason = ""
            better_alt_category = ""

            if approved_revs:
                ar = approved_revs[0]
                ver = next((v for v in vs if v.source_model_id == ar.source_model_id), None)
                cand = cands_by_id.get(ar.candidate_id)
                tech = tech_by_cid.get(ar.candidate_id)
                match_cls = ver.scientific_match_class if ver else "REPRESENTATIVE"
                is_exact = match_cls == "EXACT_SPECIES"
                cov_status: CoverageStatus = "APPROVED_EXACT_MODEL" if is_exact else "APPROVED_REPRESENTATIVE_MODEL"
                acq_status = "CURATOR_APPROVED_STAGED"
                approved_cnt = len(approved_revs)
                prov = f"{ar.source_name}:{ar.source_model_id} | {ver.model_title if ver else ''} | creator={cand.creator if cand else ''} | batch={ar.batch_id}"
                exact_rep = "EXACT_SPECIES" if is_exact else f"REPRESENTATIVE ({match_cls})"
                sci_lim = "; ".join(ar.presentation_limitations) if ar.presentation_limitations else ("None" if is_exact else f"Representative taxon match ({match_cls})")
                quality_str = f"Phase 5 Pilot APPROVED ({tech.technical_status if tech else 'TECHNICAL_PASS'})"
                vis_str = "VERIFIED_RELEVANT + Blender Preview Reviewed"
                geom_str = "GENUINE_3D (trimesh + Blender validated)"
                lbl_str = "ANNOTATION_READY"
                lic_str = f"ELIGIBLE ({ver.license_classification if ver else ''})"
                if rid in _STAGED_BETTER_ALTERNATIVE_NOTES:
                    better_alt_flag = True
                    better_alt_category, better_alt_reason = _STAGED_BETTER_ALTERNATIVE_NOTES[rid]
                    next_action = f"Retained as {cov_status}; {better_alt_reason}"
                else:
                    next_action = "Ready for museum packaging once complete collection passes review."

            elif pending_revs:
                # Choose primary staged record (prefer non-REJECT / optimized or higher slot)
                pr = pending_revs[0]
                for cand_pr in pending_revs:
                    if cand_pr.source_model_id != "6e0f585601094dc3b08c06e636b0be05":
                        pr = cand_pr
                        break
                ver = next((v for v in vs if v.source_model_id == pr.source_model_id), None)
                cand = cands_by_id.get(pr.candidate_id)
                ass = p62_b2opt.get(pr.candidate_id) or p62_b2.get(pr.candidate_id) or p62_b1.get(pr.candidate_id)
                cov_status = "PENDING_CURATOR_REVIEW"
                acq_status = f"STAGED_PENDING_CURATOR_REVIEW ({pr.batch_id})"
                approved_cnt = 0
                prov = f"Pending only: {pr.source_name}:{pr.source_model_id} | {ver.model_title if ver else ''} | batch={pr.batch_id}"
                match_cls = ver.scientific_match_class if ver else "REPRESENTATIVE"
                exact_rep = f"{match_cls} (pending approval)" if match_cls == "EXACT_SPECIES" else f"REPRESENTATIVE ({match_cls}, pending approval)"
                sci_lim = "; ".join(pr.presentation_limitations) if pr.presentation_limitations else ("None reported" if match_cls == "EXACT_SPECIES" else f"Representative taxon ({match_cls})")
                quality_str = ass.curator_suitability if ass else "STAGED_PENDING_ASSESSMENT"
                vis_str = ass.visual_quality if ass else (ver.verification_status if ver else "UNVERIFIED")
                geom_str = ass.geometry_quality if ass else "GENUINE_3D"
                lbl_str = ass.label_readiness if ass else "UNVERIFIED"
                lic_str = f"ELIGIBLE ({ver.license_classification if ver else ''})"
                if rid in _STAGED_BETTER_ALTERNATIVE_NOTES:
                    better_alt_flag = True
                    better_alt_category, better_alt_reason = _STAGED_BETTER_ALTERNATIVE_NOTES[rid]
                next_action = f"Awaiting manual curator decision for {pr.batch_id} staged asset ({pr.source_model_id[:12]})."

            elif not vs:
                approved_cnt = 0
                prov = "None"
                exact_rep = "NONE"
                sci_lim = "No discovered candidates in SQLite"
                quality_str = "Not assessed (0 candidates)"
                vis_str = "NO_CANDIDATES"
                geom_str = "NONE"
                lbl_str = "UNVERIFIED"
                lic_str = "NO_CANDIDATE"
                if ident.resolution_status == "UNRESOLVED":
                    cov_status = "SCIENTIFIC_IDENTITY_UNRESOLVED"
                    acq_status = "SCIENTIFIC_IDENTITY_UNRESOLVED"
                    next_action = f"Curator taxonomy check needed for '{ident.original_name}' -> {_build_improved_query_suggestion(ident)}"
                else:
                    cov_status = "NO_SUITABLE_CANDIDATE"
                    acq_status = "NO_CANDIDATE_DISCOVERED"
                    next_action = _build_improved_query_suggestion(ident)

            else:
                approved_cnt = 0
                # Analyze discovered candidates cleanly
                rem_vs = [
                    v for v in rem_by_ref.get(rid, [])
                    if not is_curated_shortlist_mismatch(ident, cands_by_id[v.candidate_id])[0]
                ]
                vr_all = [
                    v for v in vs
                    if v.verification_status == "VERIFIED_RELEVANT"
                    and not is_curated_shortlist_mismatch(ident, cands_by_id[v.candidate_id])[0]
                ]
                sorted_vs = sorted(
                    vs,
                    key=lambda v: _rank_verif_key(ident, cands_by_id[v.candidate_id], v),
                )
                best_v = (rem_vs[0] if rem_vs else (vr_all[0] if vr_all else sorted_vs[0]))
                best_c = cands_by_id[best_v.candidate_id]

                if rid in _DEMOTED_UNCOVERED_REASONS:
                    cov_status = "REQUIRES_BETTER_ALTERNATIVE"
                    acq_status = "CANDIDATE_DEMOTED_REQUIRES_BETTER_ALTERNATIVE"
                    better_alt_flag = True
                    better_alt_category = "DEMOTED_VERIFIED_CANDIDATE"
                    better_alt_reason = _DEMOTED_UNCOVERED_REASONS[rid]
                    prov = f"Demoted candidate only: {best_v.source_name}:{best_v.source_model_id} | {best_v.model_title}"
                    exact_rep = f"NONE_APPROVED ({best_v.scientific_match_class} demoted)"
                    sci_lim = better_alt_reason
                    quality_str = "DEMOTED_IN_SHORTLIST_AUDIT"
                    vis_str = best_v.verification_status
                    geom_str = "Not staged (demoted)"
                    lbl_str = "UNVERIFIED"
                    lic_str = f"{best_v.license_classification} ({best_c.downloadable_status})"
                    next_action = f"Source cleaner alternative: {_build_improved_query_suggestion(ident)}"

                elif ident.resolution_status == "UNRESOLVED" and not rem_vs:
                    cov_status = "SCIENTIFIC_IDENTITY_UNRESOLVED"
                    acq_status = "SCIENTIFIC_IDENTITY_UNRESOLVED"
                    prov = f"Unapproved candidate under unresolved ID: {best_v.source_name}:{best_v.source_model_id}"
                    exact_rep = "NONE (Identity unresolved)"
                    sci_lim = f"Catalog name '{ident.original_name}' unresolved in Phase 2 GBIF check"
                    quality_str = "Not staged"
                    vis_str = best_v.verification_status
                    geom_str = "Not staged"
                    lbl_str = "UNVERIFIED"
                    lic_str = f"{best_v.license_classification} ({best_c.downloadable_status})"
                    next_action = _build_improved_query_suggestion(ident)

                elif rem_vs:
                    # Clean verified & license-eligible candidate exists waiting for Batch 003+ review
                    best_rem = sorted(rem_vs, key=lambda v: _rank_verif_key(ident, cands_by_id[v.candidate_id], v))[0]
                    bc = cands_by_id[best_rem.candidate_id]
                    cov_status = "CANDIDATES_REQUIRE_VERIFICATION"
                    acq_status = "ELIGIBLE_CANDIDATE_SHORTLISTED"
                    prov = f"Shortlist candidate (unapproved): {best_rem.source_name}:{best_rem.source_model_id} | {best_rem.model_title}"
                    exact_rep = f"NONE_APPROVED (Candidate: {best_rem.scientific_match_class})"
                    sci_lim = (
                        f"Representative specimen ({bc.model_title}); not an exact species voucher for '{ident.original_name}'"
                        if best_rem.scientific_match_class != "EXACT_SPECIES"
                        else "Candidate verified in Phase 4; awaiting Blender 3D geometry & curator review"
                    )
                    if best_rem.scientific_match_class != "EXACT_SPECIES":
                        better_alt_flag = True
                        better_alt_category = "REPRESENTATIVE_ONLY_CANDIDATE"
                        better_alt_reason = f"Best available candidate ({best_rem.source_model_id[:12]}) is {best_rem.scientific_match_class}; check if exact-species scan exists before or alongside representative approval."
                    quality_str = "Awaiting Batch 003+ multi-view Blender geometry QC"
                    vis_str = "Phase 4 VERIFIED_RELEVANT (multi-view 3D QC pending)"
                    geom_str = "Not staged yet"
                    lbl_str = "ANNOTATION_READY (estimated from metadata)"
                    lic_str = f"ELIGIBLE ({best_rem.license_classification})"
                    next_action = f"Review Batch 003/004 shortlist & previews for {best_rem.source_name}:{best_rem.source_model_id[:12]} prior to curator authorization."

                elif vr_all:
                    # Has VERIFIED_RELEVANT candidate, but excluded from remaining_pool:
                    # Distinguish sibling already downloaded vs duplicate conflict vs true licensing/non-downloadable hold.
                    has_elig_license = any(
                        evaluate_license_eligibility(v.license_classification, cands_by_id[v.candidate_id].downloadable_status)["eligible_for_auto_download"]
                        for v in vr_all
                    )
                    has_sibling_dl = any(
                        (v.source_name, v.source_model_id) in dl_by_key
                        for v in vr_all
                    )
                    if has_sibling_dl:
                        cov_status = "CANDIDATES_REQUIRE_VERIFICATION"
                        acq_status = "SIBLING_ASSET_STAGED_REQUIRES_REF_REVIEW"
                        prov = f"Sibling staged asset: {best_v.source_name}:{best_v.source_model_id} | {best_v.model_title}"
                        exact_rep = f"NONE_APPROVED (Sibling candidate: {best_v.scientific_match_class})"
                        sci_lim = "Asset already downloaded under sibling catalog ref; needs independent curator mapping or better species-specific asset."
                        quality_str = "Sibling GLB staged; ref-specific verification pending"
                        vis_str = "Phase 4 VERIFIED_RELEVANT"
                        geom_str = "Staged under sibling ref"
                        lbl_str = "ANNOTATION_READY"
                        lic_str = f"ELIGIBLE ({best_v.license_classification})"
                        next_action = "Evaluate reusing staged sibling specimen vs acquiring dedicated asset for this record."
                    elif has_elig_license:
                        # Excluded due to unresolved duplicate conflict (e.g. Linckia laevigata MUS-122/124)
                        cov_status = "CANDIDATES_REQUIRE_VERIFICATION"
                        acq_status = "DUPLICATE_CONFLICT_RESOLUTION_NEEDED"
                        prov = f"Duplicate-flagged candidate: {best_v.source_name}:{best_v.source_model_id} | {best_v.model_title}"
                        exact_rep = f"NONE_APPROVED (Candidate: {best_v.scientific_match_class})"
                        sci_lim = "Excluded by cross-source duplicate conflict check; verify canonical asset before batch selection."
                        quality_str = "Blocked by unresolved duplicate group"
                        vis_str = "Phase 4 VERIFIED_RELEVANT"
                        geom_str = "Not staged"
                        lbl_str = "ANNOTATION_READY"
                        lic_str = f"ELIGIBLE ({best_v.license_classification})"
                        next_action = "Resolve duplicate group conflict or pick non-conflicting alternative."
                    else:
                        cov_status = "LICENSING_HOLD"
                        acq_status = "BLOCKED_LICENSE_OR_NOT_DOWNLOADABLE"
                        prov = f"Restricted/Unknown candidate: {best_v.source_name}:{best_v.source_model_id} | {best_v.model_title}"
                        exact_rep = f"NONE_APPROVED (Hold: {best_v.scientific_match_class})"
                        sci_lim = f"Relevant model found ({best_v.source_name}) but blocked: license={best_v.license_classification}, dl={best_c.downloadable_status}"
                        quality_str = "Hold pending license clearance or replacement"
                        vis_str = "Phase 4 VERIFIED_RELEVANT"
                        geom_str = "Not staged"
                        lbl_str = "UNVERIFIED"
                        lic_str = f"HOLD ({best_v.license_classification}, dl={best_c.downloadable_status})"
                        next_action = f"Confirm {best_v.source_name} open license OR search CC0/CC_BY replacement: {_build_improved_query_suggestion(ident)}"

                else:
                    # Has candidates in SQLite, none VERIFIED_RELEVANT yet
                    needs_ver = [
                        v for v in vs
                        if v.verification_status in ("NEEDS_MANUAL_REVIEW", "UNVERIFIED_NO_PREVIEW")
                        and not is_curated_shortlist_mismatch(ident, cands_by_id[v.candidate_id])[0]
                    ]
                    if needs_ver:
                        top_nv = sorted(needs_ver, key=lambda v: _rank_verif_key(ident, cands_by_id[v.candidate_id], v))[0]
                        top_c = cands_by_id[top_nv.candidate_id]
                        elig_top = evaluate_license_eligibility(top_nv.license_classification, top_c.downloadable_status)
                        cov_status = "CANDIDATES_REQUIRE_VERIFICATION"
                        acq_status = "CANDIDATE_DISCOVERED_UNVERIFIED"
                        prov = f"Unverified top candidate: {top_nv.source_name}:{top_nv.source_model_id} | {top_nv.model_title}"
                        exact_rep = "NONE_APPROVED (Unverified)"
                        sci_lim = f"Stage A={top_nv.metadata_screening.screening_tier}; Stage C visual check not completed yet."
                        quality_str = "Not visually verified yet"
                        vis_str = top_nv.verification_status
                        geom_str = "Not staged"
                        lbl_str = "UNVERIFIED"
                        lic_str = f"{'ELIGIBLE' if elig_top['eligible_for_auto_download'] else 'HOLD'} ({top_nv.license_classification})"
                        next_action = f"Run Stage B/C visual check on top {len(needs_ver)} candidates (start with {top_nv.source_name}:{top_nv.source_model_id[:16]})."
                        if top_nv.metadata_screening.screening_tier == "STRONG_MATCH" and elig_top["eligible_for_auto_download"] and (top_c.downloadable_status or "").lower() == "downloadable":
                            verification_queue_rows.append({
                                "reference_id": rid,
                                "item_name": ident.original_name,
                                "accepted_scientific_name": resolved_sci,
                                "source_name": top_nv.source_name,
                                "source_model_id": top_nv.source_model_id,
                                "model_title": top_nv.model_title,
                                "creator": top_c.creator or "",
                                "license_classification": top_nv.license_classification,
                                "verification_status": top_nv.verification_status,
                                "has_preview_url": bool(top_c.preview_image_url),
                                "model_url": top_c.model_url,
                            })
                    else:
                        cov_status = "NO_SUITABLE_CANDIDATE"
                        acq_status = "ALL_CANDIDATES_REJECTED_OR_EXTERNAL"
                        prov = "None (all discovered candidates rejected or DOI-only)"
                        exact_rep = "NONE"
                        sci_lim = "All discovered candidates failed relevance/biological checks or are MorphoMuseuM external DOIs"
                        quality_str = "No suitable 3D model candidate"
                        vis_str = "ALL_REJECTED_OR_EXTERNAL"
                        geom_str = "NONE"
                        lbl_str = "UNVERIFIED"
                        lic_str = "NO_SUITABLE_CANDIDATE"
                        next_action = _build_improved_query_suggestion(ident)

            row = {
                "reference_id": rid,
                "scientific_common_name": f"{ident.original_name} ({ident.original_category})",
                "resolved_scientific_identity": resolved_sci,
                "taxonomic_confidence": tax_conf,
                "existing_approved_model_count": approved_cnt,
                "approved_model_source_and_provenance": prov,
                "exact_or_representative_classification": exact_rep,
                "scientific_limitation_note": sci_lim,
                "model_quality_assessment": quality_str,
                "visual_verification_status": vis_str,
                "geometry_classification": geom_str,
                "annotation_readiness": lbl_str,
                "license_eligibility": lic_str,
                "pending_candidate_count": non_rej_pending_cnt,
                "acquisition_status": acq_status,
                "coverage_status": cov_status,
                "requires_better_alternative": better_alt_flag,
                "better_alternative_reason": better_alt_reason,
                "recommended_next_action": next_action,
            }
            matrix_rows.append(row)

            if cov_status not in ("APPROVED_EXACT_MODEL", "APPROVED_REPRESENTATIVE_MODEL"):
                gaps_rows.append(row)
            if better_alt_flag:
                better_alt_rows.append({
                    "reference_id": rid,
                    "item_name": ident.original_name,
                    "resolved_scientific_identity": resolved_sci,
                    "coverage_status": cov_status,
                    "alternative_category": better_alt_category or cov_status,
                    "reason": better_alt_reason,
                    "recommended_next_action": next_action,
                })

        # Also add UNCOVERED REQUIRES_BETTER_ALTERNATIVE refs that already ended up in better_alt_rows?
        # Wait: better_alt_flag is already True for _DEMOTED_UNCOVERED_REASONS + representative-only + staged upgrades.

        # Build prioritized Batch 003 shortlist (up to `batch003_limit` unique uncovered assets)
        shortlist: list[dict[str, Any]] = []
        used_mids: set[str] = set()
        # Lookup all verified candidates per (source_model_id) across remaining pool
        vs_by_mid: dict[str, list[CandidateVerificationRecord]] = defaultdict(list)
        for (_, mid), vs in remaining_pool:
            for v in vs:
                if not is_curated_shortlist_mismatch(all_idents_map := {r.reference_id: r for r in eligible_idents}.get(v.reference_id, eligible_idents[0]), cands_by_id[v.candidate_id])[0]:
                    vs_by_mid[mid].append(v)

        for rank_idx, (primary_ref, (mid, selection_rationale)) in enumerate(BATCH003_PREFERRED_ASSET_OVERRIDES.items(), start=1):
            if len(shortlist) >= batch003_limit:
                break
            if mid in used_mids:
                continue
            cand_vs = [v for v in vs_by_mid.get(mid, []) if not revs_by_ref[v.reference_id] and v.reference_id not in _DEMOTED_UNCOVERED_REASONS]
            if not cand_vs:
                continue
            rep_v = next((v for v in cand_vs if v.reference_id == primary_ref), cand_vs[0])
            cand = cands_by_id[rep_v.candidate_id]
            ident = {r.reference_id: r for r in eligible_idents}[primary_ref]
            prev = prev_by_url.get(cand.preview_image_url or "")
            covered_refs = sorted({v.reference_id for v in cand_vs})
            verts = cand.initial_match_signals.get("vertex_count")
            faces = cand.initial_match_signals.get("face_count")
            risks: list[str] = []
            if faces and int(faces) > 1_500_000:
                risks.append(f"high_poly:{faces}_tris (derivative decimation recommended post-staging)")
            if "cc0" in cand.model_title.lower() and "ffish" in (cand.creator or "").lower():
                risks.append("check_for_detached_calibration_cube_during_blender_qc")
            if rep_v.scientific_match_class != "EXACT_SPECIES":
                risks.append(f"representative_taxon_only ({rep_v.scientific_match_class})")
            if "blaschka" in cand.model_title.lower():
                risks.append("historic_scientific_glass_model_not_tissue_scan")

            shortlist.append({
                "priority_rank": len(shortlist) + 1,
                "primary_reference_id": primary_ref,
                "covers_reference_ids": covered_refs,
                "primary_item_name": ident.original_name,
                "resolved_catalog_taxon": ident.accepted_scientific_name or ident.scientific_name or "",
                "source_name": rep_v.source_name,
                "source_model_id": mid,
                "candidate_id": rep_v.candidate_id,
                "model_title": cand.model_title,
                "creator": cand.creator or "",
                "model_url": cand.model_url,
                "preview_image_url": cand.preview_image_url or "",
                "cached_preview_path": str(prev.cached_image_path) if (prev and prev.cached_image_path and Path(prev.cached_image_path).is_file()) else "",
                "scientific_match_class": rep_v.scientific_match_class,
                "organism_match": rep_v.organism_match,
                "anatomy_match": rep_v.anatomy_match,
                "license_classification": rep_v.license_classification,
                "original_license": rep_v.original_license or "",
                "attribution_summary": f"{cand.model_title} by {cand.creator or 'Unknown'} via {rep_v.source_name} ({rep_v.original_license or rep_v.license_classification})",
                "vertex_count": verts,
                "face_count": faces,
                "technical_and_visual_risks": "; ".join(risks) if risks else "None identified from preview metadata",
                "scope_note": f"REPRESENTATIVE ({cand.model_title.split(',')[0]})" if rep_v.scientific_match_class != "EXACT_SPECIES" else "EXACT_SPECIES",
                "selection_rationale": selection_rationale,
                "curator_authorization_status": "AWAITING_CURATOR_AUTHORIZATION_FOR_DOWNLOAD",
            })
            used_mids.add(mid)

        contact_sheet = _build_batch003_contact_sheet(
            shortlist,
            target_exports / "next_acquisition_batch003_contact_sheet.png",
            generated_at=now_iso,
        )

        # Write outputs strictly to target_exports
        cov_counts = dict(Counter(r["coverage_status"] for r in matrix_rows))
        acq_counts = dict(Counter(r["acquisition_status"] for r in matrix_rows))
        non_3d_counts = dict(Counter(r.routing_action for r in all_idents if r.routing_action != "identity_resolution"))

        approved_exact = [r["reference_id"] for r in matrix_rows if r["coverage_status"] == "APPROVED_EXACT_MODEL"]
        approved_rep = [r["reference_id"] for r in matrix_rows if r["coverage_status"] == "APPROVED_REPRESENTATIVE_MODEL"]

        summary_report = {
            "generated_at": now_iso,
            "audit_mode": "READ_ONLY_NO_DOWNLOADS_NO_APPROVALS_NO_DB_MUTATION",
            "catalogue_totals": {
                "total_excel_rows": len(all_idents),
                "eligible_3d_records": len(eligible_idents),
                "excluded_or_non_3d_records": non_3d_counts,
            },
            "verified_approved_collection_counts": {
                "approved_exact_species_count": len(approved_exact),
                "approved_exact_species_refs": approved_exact,
                "approved_representative_count": len(approved_rep),
                "approved_representative_refs": approved_rep,
                "total_collected_approved_count": len(approved_exact) + len(approved_rep),
                "uncovered_records_remaining": len(gaps_rows),
            },
            "coverage_status_breakdown_362": cov_counts,
            "acquisition_status_breakdown_362": acq_counts,
            "better_alternatives_needed_count": len(better_alt_rows),
            "stage_b_c_unverified_strong_eligible_queue_count": len(verification_queue_rows),
            "batch003_shortlist": {
                "unique_candidate_assets": len(shortlist),
                "uncovered_references_covered": sum(len(s_item["covers_reference_ids"]) for s_item in shortlist),
                "exact_species_in_shortlist": sum(1 for s_item in shortlist if s_item["scientific_match_class"] == "EXACT_SPECIES"),
                "representative_in_shortlist": sum(1 for s_item in shortlist if s_item["scientific_match_class"] != "EXACT_SPECIES"),
                "contact_sheet_path": str(contact_sheet) if contact_sheet else None,
            },
        }

        (target_exports / "collection_coverage_362_report.json").write_text(
            json.dumps(summary_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (target_exports / "next_acquisition_batch003_shortlist.json").write_text(
            json.dumps({"generated_at": now_iso, "items": shortlist, "next_verification_queue_sample": verification_queue_rows[:50]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        m_fields = list(matrix_rows[0].keys()) if matrix_rows else []
        with (target_exports / "collection_coverage_362_matrix.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=m_fields)
            w.writeheader()
            w.writerows(matrix_rows)

        with (target_exports / "collection_gaps_uncovered.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=m_fields)
            w.writeheader()
            w.writerows(gaps_rows)

        if better_alt_rows:
            b_fields = list(better_alt_rows[0].keys())
        else:
            b_fields = ["reference_id", "item_name", "resolved_scientific_identity", "coverage_status", "alternative_category", "reason", "recommended_next_action"]
        with (target_exports / "collection_better_alternatives_needed.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=b_fields)
            w.writeheader()
            w.writerows(better_alt_rows)

        if shortlist:
            s_fields = [k for k in shortlist[0].keys() if k != "covers_reference_ids"] + ["covers_reference_ids"]
            with (target_exports / "next_acquisition_batch003_shortlist.csv").open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=s_fields)
                w.writeheader()
                for s_item in shortlist:
                    row_copy = dict(s_item)
                    row_copy["covers_reference_ids"] = "; ".join(s_item["covers_reference_ids"])
                    w.writerow(row_copy)

        if verification_queue_rows:
            vq_fields = list(verification_queue_rows[0].keys())
            with (target_exports / "next_verification_queue_strong_matches.csv").open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=vq_fields)
                w.writeheader()
                w.writerows(verification_queue_rows)

        _write_coverage_audit_markdown(
            target_exports / "collection_coverage_audit_and_plan.md",
            summary=summary_report,
            shortlist=shortlist,
            better_alts=better_alt_rows,
            verification_queue=verification_queue_rows,
        )
        return summary_report
    finally:
        if own_store:
            active_store.close()


def _write_coverage_audit_markdown(
    out_md: Path,
    summary: dict[str, Any],
    shortlist: list[dict[str, Any]],
    better_alts: list[dict[str, Any]],
    verification_queue: list[dict[str, Any]],
) -> None:
    cat = summary["catalogue_totals"]
    app = summary["verified_approved_collection_counts"]
    cov = summary["coverage_status_breakdown_362"]
    b3 = summary["batch003_shortlist"]
    lines = [
        "# Virtual Zoological Museum — 362-Record Collection Coverage Audit & Acquisition Plan",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Execution Mode:** `{summary['audit_mode']}`",
        f"- **Catalogue Scope:** `{cat['total_excel_rows']}` total rows -> **`{cat['eligible_3d_records']}` eligible 3D records** (`{cat['excluded_or_non_3d_records']}` non-3D excluded/manual)",
        "",
        "## 1. Verified Collection Progress (Strict Curator-Approved Standard)",
        "",
        f"- **Curator-Approved Exact-Species Models (`APPROVED_EXACT_MODEL`):** **`{app['approved_exact_species_count']}`** (`{', '.join(app['approved_exact_species_refs'])}`)",
        f"- **Curator-Approved Representative Models (`APPROVED_REPRESENTATIVE_MODEL`):** **`{app['approved_representative_count']}`** (`{', '.join(app['approved_representative_refs'])}`)",
        f"- **Total Verified Collected Records:** **`{app['total_collected_approved_count']} / {cat['eligible_3d_records']}`** (`{app['total_collected_approved_count'] / max(cat['eligible_3d_records'], 1) * 100:.2f}%`)",
        f"- **Remaining Uncovered Eligible Records:** **`{app['uncovered_records_remaining']}`**",
        "",
        "*(Pending Batch 001 [25] and Batch 002 [11] assets, unapproved Phase 4 candidates, and legacy `models_3d/` files are strictly NOT counted as collected.)*",
        "",
        "## 2. Authoritative 362-Record Gap Classification",
        "",
        "| Coverage Status | Record Count | Share of 362 | Interpretation |",
        "| :--- | ---: | ---: | :--- |",
    ]
    total_e = max(cat["eligible_3d_records"], 1)
    interp = {
        "APPROVED_EXACT_MODEL": "Curator-approved exact-species 3D asset (note: MUS-332 has full-skull upgrade pending in Batch 002)",
        "APPROVED_REPRESENTATIVE_MODEL": "Curator-approved representative taxon asset with documented taxonomic scope",
        "PENDING_CURATOR_REVIEW": "Staged Batch 001 (25) or uncovered Batch 002 (9) asset awaiting explicit curator approval commands",
        "CANDIDATES_REQUIRE_VERIFICATION": "Eligible shortlisted candidates needing Blender multi-view/curator check, OR Stage B/C Qwen visual verification",
        "REQUIRES_BETTER_ALTERNATIVE": "Discovered candidates demoted due to quality/CT-noise/crop/AI/taxonomic ambiguity",
        "LICENSING_HOLD": "Relevant model exists but blocked by UNKNOWN, STANDARD_LICENSE, CC_BY_ND, or non-downloadable flag",
        "SCIENTIFIC_IDENTITY_UNRESOLVED": "Phase 2 GBIF taxonomy unresolved; requires curator spelling/taxon confirmation",
        "NO_SUITABLE_CANDIDATE": "Zero suitable 3D candidates discovered or all candidates rejected as biological/anatomical mismatches",
    }
    for k in (
        "APPROVED_EXACT_MODEL",
        "APPROVED_REPRESENTATIVE_MODEL",
        "PENDING_CURATOR_REVIEW",
        "CANDIDATES_REQUIRE_VERIFICATION",
        "REQUIRES_BETTER_ALTERNATIVE",
        "LICENSING_HOLD",
        "SCIENTIFIC_IDENTITY_UNRESOLVED",
        "NO_SUITABLE_CANDIDATE",
    ):
        cnt = cov.get(k, 0)
        lines.append(f"| `{k}` | {cnt} | {cnt / total_e * 100:.1f}% | {interp.get(k, '')} |")

    lines.extend([
        "",
        "## 3. Prioritized Next Acquisition Shortlist — Batch 003 (Awaiting Curator Authorization)",
        "",
        f"- **Selected Unique Models:** `{b3['unique_candidate_assets']}` (covering **`{b3['uncovered_references_covered']}`** currently uncovered eligible catalogue records)",
        f"- **Identity Split:** `{b3['exact_species_in_shortlist']}` `EXACT_SPECIES`, `{b3['representative_in_shortlist']}` `REPRESENTATIVE` (all representative limitations documented)",
        "",
        "| Rank | Covers Refs | Primary Specimen | Candidate Title | ID | Class | License | Attribution & Risks |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for s_item in shortlist:
        lines.append(
            f"| {s_item['priority_rank']} | `{', '.join(s_item['covers_reference_ids'])}` | {s_item['primary_item_name']} | "
            f"{s_item['model_title'][:42]} | `{s_item['source_model_id'][:12]}` | `{s_item['scientific_match_class']}` | "
            f"`{s_item['license_classification']}` | {s_item['attribution_summary'][:54]} — Risks: {s_item['technical_and_visual_risks'][:46]} |"
        )

    lines.extend([
        "",
        "## 4. Records Flagged for Better Alternatives & Stage B/C Verification",
        "",
        f"- **Better Alternatives Needed (`collection_better_alternatives_needed.csv`):** `{len(better_alts)}` records (includes `MUS-332` partial scan upgrade, Batch 001/002 flagged assets, demoted candidates, and representative-only matches where exact-species scans should be pursued).",
        f"- **Unverified Strong Matches (`next_verification_queue_strong_matches.csv`):** `{len(verification_queue)}` uncovered references already have `STRONG_MATCH` downloadable/license-eligible candidates (including Smithsonian 3D `CC0` sponges/corals/crabs & Sketchfab museum scans) ready for Phase 4 Stage B/C Qwen verification and Smithsonian thumbnail lookup.",
        "",
        "## 5. Recommended Next Execution Sequence",
        "",
        f"1. **Execute Approved Batch 002 Commands (Curator Decision Step):** Running your 9 ready Batch 002 approvals (`MUS-067`, `MUS-144`, `MUS-335`, `MUS-332` full skull, `MUS-355 Varanus`, `MUS-338`, `MUS-017`, `MUS-098`, `MUS-099`) and Batch 001 manual review decisions first converts up to {cov.get('PENDING_CURATOR_REVIEW', 0)} staged uncovered assets into verified coverage without any new downloads.",
        f"2. **Authorize Batch 003 Acquisition:** Review `next_acquisition_batch003_contact_sheet.png` and authorize which of the {b3['unique_candidate_assets']} shortlisted Batch 003 assets (covering {b3['uncovered_references_covered']} uncovered refs) may be downloaded to `staging/phase6/batch_003/` for Blender 5-view & geometry QC.",
        f"3. **Run Stage B/C Verification + Smithsonian Preview Enrichment (`Batch 003B`):** Verify the {len(verification_queue)} uncovered `STRONG_MATCH` candidates (plus Smithsonian 3D CC0 candidates) and expand targeted queries for the {cov.get('LICENSING_HOLD', 0)} `LICENSING_HOLD` + {cov.get('NO_SUITABLE_CANDIDATE', 0)} `NO_SUITABLE_CANDIDATE` + {cov.get('SCIENTIFIC_IDENTITY_UNRESOLVED', 0)} `SCIENTIFIC_IDENTITY_UNRESOLVED` records.",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")
