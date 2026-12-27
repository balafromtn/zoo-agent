"""Cross-source duplicate detection preserving provenance without deleting records."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import re
from typing import Iterable

from src.curation.discovery_models import DiscoveredCandidate
from src.curation.preview_cache import hamming_distance_hex
from src.curation.verification_models import DuplicateGroupRecord, DuplicateStatus, PreviewCacheEntry

# Known platform placeholder/default thumbnails that must NEVER trigger duplicate groups
KNOWN_PLACEHOLDER_SHA256: frozenset[str] = frozenset(
    {
        # Sketchfab default 640x400 missing/placeholder thumbnail
        "4a39cc86fdf4727dbe74cc459491fac6fd2d75cb749545eeea7be0956bc7ba04",
        # MorphoSource default 442x442 blue-cube work icon
        "ff055336041c3f7d310ad69109eda4a887b16ec501f35afc0a547c4adb97ee72",
    }
)

KNOWN_PLACEHOLDER_URL_MARKERS: tuple[str, ...] = (
    "4c57687b657445e1b46c83b35e494ad4/",
    "/assets/work-",
    "default_thumb",
    "missing_thumb",
    "no_thumbnail",
    "placeholder",
)

# Flat / uniform gradient perceptual hashes (solid image / default missing banner)
KNOWN_PLACEHOLDER_DHASHES: frozenset[str] = frozenset(
    {
        "0000000000000000",
        "ffffffffffffffff",
        "0f0f0f0f0f0f0f0f",
    }
)

_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+")


def is_placeholder_preview(
    preview_url: str | None,
    entry: PreviewCacheEntry | None = None,
) -> bool:
    """Return True if preview URL or cached image matches known placeholder/missing assets."""
    purl = str(preview_url or "").strip().lower()
    if not purl:
        return True
    if any(marker in purl for marker in KNOWN_PLACEHOLDER_URL_MARKERS):
        return True
    if entry is not None:
        if entry.fetch_status != "OK":
            return True
        if entry.image_sha256 and entry.image_sha256.lower() in KNOWN_PLACEHOLDER_SHA256:
            return True
        if entry.perceptual_hash and entry.perceptual_hash.lower() in KNOWN_PLACEHOLDER_DHASHES:
            return True
    return False


def _canonical_url(url: str | None) -> str:
    s = str(url or "").strip().lower()
    if not s:
        return ""
    s = s.split("?")[0].rstrip("/")
    return s


def normalize_creator_name(creator: str | None) -> str:
    """Normalize creator/institution name for matching while preserving original value."""
    if not creator:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", " ".join(creator.strip().lower().split())).strip()
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    return cleaned


def _norm_title_creator(title: str, creator: str | None) -> tuple[str, str] | None:
    t = re.sub(r"[^a-z0-9]+", " ", " ".join(str(title or "").strip().lower().split())).strip()
    c = normalize_creator_name(creator)
    if len(t) < 8 or not c:
        return None
    return (t, c)


def _group_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:14]}"


def detect_cross_source_duplicates(
    candidates: Iterable[DiscoveredCandidate],
    preview_entries: dict[str, PreviewCacheEntry] | None = None,
) -> list[DuplicateGroupRecord]:
    """Identify cross-source duplicate and near-duplicate model groups across unique assets.

    Excludes placeholder/missing thumbnails and never merges or deletes candidate records.
    """
    preview_map = preview_entries or {}

    asset_map: dict[tuple[str, str], list[DiscoveredCandidate]] = defaultdict(list)
    for cand in candidates:
        asset_map[(cand.source_name, cand.source_model_id)].append(cand)

    unique_assets = [
        (key, cands[0], cands) for key, cands in sorted(asset_map.items(), key=lambda x: x[0])
    ]

    groups: list[DuplicateGroupRecord] = []
    grouped_asset_keys: set[tuple[str, str]] = set()

    def _emit_group(
        prefix: str,
        key: str,
        status: DuplicateStatus,
        basis: list[str],
        members: list[tuple[tuple[str, str], DiscoveredCandidate, list[DiscoveredCandidate]]],
    ) -> None:
        all_cids: list[str] = []
        all_refs: set[str] = set()
        sources: set[str] = set()
        model_ids: list[str] = []
        provenance: list[dict[str, object]] = []
        for akey, rep, clones in members:
            grouped_asset_keys.add(akey)
            sources.add(rep.source_name)
            model_ids.append(f"{rep.source_name}:{rep.source_model_id}")
            refs_for_asset = sorted({c.reference_id for c in clones})
            all_refs.update(refs_for_asset)
            all_cids.extend(c.candidate_id for c in clones)
            provenance.append(
                {
                    "source_name": rep.source_name,
                    "source_model_id": rep.source_model_id,
                    "model_title": rep.model_title,
                    "model_url": rep.model_url,
                    "creator": rep.creator,  # Original creator string preserved verbatim
                    "reference_ids": refs_for_asset,
                }
            )
        groups.append(
            DuplicateGroupRecord(
                group_id=_group_id(prefix, key),
                duplicate_status=status,
                match_basis=basis,
                candidate_ids=sorted(set(all_cids)),
                reference_ids=sorted(all_refs),
                source_names=sorted(sources),
                source_model_ids=sorted(set(model_ids)),
                provenance=provenance,
            )
        )

    # 1. Canonical URL matches across distinct sources / source IDs
    by_url: dict[str, list[tuple[tuple[str, str], DiscoveredCandidate, list[DiscoveredCandidate]]]] = defaultdict(list)
    for item in unique_assets:
        url = _canonical_url(item[1].model_url)
        if url:
            by_url[url].append(item)
    for url, members in sorted(by_url.items()):
        if len(members) > 1:
            _emit_group("dup_url", url, "CONFIRMED_DUPLICATE", ["canonical_url"], members)

    # 2. Exact preview SHA-256 matches (STRICTLY excluding placeholder/missing images)
    by_sha: dict[str, list[tuple[tuple[str, str], DiscoveredCandidate, list[DiscoveredCandidate]]]] = defaultdict(list)
    for item in unique_assets:
        if item[0] in grouped_asset_keys:
            continue
        purl = str(item[1].preview_image_url or "").strip()
        pnorm = purl.replace("http://", "https://", 1) if purl.startswith("http://") else purl
        entry = preview_map.get(pnorm) or preview_map.get(purl)
        if is_placeholder_preview(purl, entry):
            continue
        if entry and entry.image_sha256:
            by_sha[entry.image_sha256].append(item)
    for sha, members in sorted(by_sha.items()):
        distinct_sources = {m[1].source_name for m in members}
        if len(members) > 1 and len(distinct_sources) > 1:
            _emit_group("dup_sha", sha, "CONFIRMED_DUPLICATE", ["image_sha256"], members)
        elif len(members) > 1:
            # Same-source image hash only triggers if titles share >0 significant words (extra placeholder guard)
            title_sets = [
                {w for w in re.findall(r"[a-z0-9]{3,}", m[1].model_title.lower())}
                for m in members
            ]
            if any(title_sets[i] & title_sets[j] for i in range(len(title_sets)) for j in range(i + 1, len(title_sets))):
                _emit_group("dup_sha_same", sha, "POSSIBLE_DUPLICATE", ["image_sha256"], members)

    # 3. Title + normalized Creator signature across distinct sources (never merges on title alone)
    by_tc: dict[tuple[str, str], list[tuple[tuple[str, str], DiscoveredCandidate, list[DiscoveredCandidate]]]] = defaultdict(list)
    for item in unique_assets:
        if item[0] in grouped_asset_keys:
            continue
        sig = _norm_title_creator(item[1].model_title, item[1].creator)
        if sig is not None:
            by_tc[sig].append(item)
    for sig, members in sorted(by_tc.items()):
        distinct_sources = {m[1].source_name for m in members}
        if len(members) > 1 and len(distinct_sources) > 1:
            _emit_group(
                "dup_tc",
                f"{sig[0]}::{sig[1]}",
                "POSSIBLE_DUPLICATE",
                ["metadata_signature_title_creator"],
                members,
            )

    # 4. Perceptual dHash near-duplicate across distinct sources (full scan, placeholder-excluded)
    phash_items: list[tuple[str, tuple[tuple[str, str], DiscoveredCandidate, list[DiscoveredCandidate]]]] = []
    for item in unique_assets:
        if item[0] in grouped_asset_keys:
            continue
        purl = str(item[1].preview_image_url or "").strip()
        pnorm = purl.replace("http://", "https://", 1) if purl.startswith("http://") else purl
        entry = preview_map.get(pnorm) or preview_map.get(purl)
        if is_placeholder_preview(purl, entry):
            continue
        if entry and entry.perceptual_hash:
            phash_items.append((entry.perceptual_hash, item))

    visited_idx: set[int] = set()
    for i, (hi, item_i) in enumerate(phash_items):
        if i in visited_idx:
            continue
        cluster = [item_i]
        for j in range(i + 1, len(phash_items)):
            if j in visited_idx:
                continue
            hj, item_j = phash_items[j]
            if item_j[1].source_name == item_i[1].source_name:
                continue
            if hamming_distance_hex(hi, hj) <= 4:
                cluster.append(item_j)
                visited_idx.add(j)
        if len(cluster) > 1:
            visited_idx.add(i)
            _emit_group(
                "dup_phash",
                f"{item_i[0][0]}_{item_i[0][1]}_{hi}",
                "POSSIBLE_DUPLICATE",
                ["perceptual_hash"],
                cluster,
            )

    return groups
