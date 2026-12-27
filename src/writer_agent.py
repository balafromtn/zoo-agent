"""Stage 4: Strict 95-105 word museum description generator with surgical LLM guardrail."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from .config import DESC_MAX_WORDS, DESC_MIN_WORDS
from .llm_client import query_ollama

logger = logging.getLogger(__name__)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _sentence_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3}


def _is_duplicate_sentence(new_sentence: str, existing_text: str, threshold: float = 0.72) -> bool:
    """Detect verbatim or near-duplicate appended sentences using token Jaccard overlap."""
    new_norm = re.sub(r"\W+", " ", new_sentence.lower()).strip()
    if not new_norm:
        return True
    new_toks = _sentence_tokens(new_sentence)
    for sent in _split_sentences(existing_text):
        sent_norm = re.sub(r"\W+", " ", sent.lower()).strip()
        if new_norm == sent_norm or (len(new_norm) > 25 and new_norm in sent_norm):
            return True
        if not new_toks:
            continue
        ex_toks = _sentence_tokens(sent)
        if not ex_toks:
            continue
        jaccard = len(new_toks & ex_toks) / len(new_toks | ex_toks)
        if jaccard >= threshold:
            return True
    return False


def _dedupe_sentences(text: str) -> str:
    """Remove accidental verbatim/near-duplicate sentences while preserving order."""
    kept: list[str] = []
    for sent in _split_sentences(text):
        if kept and _is_duplicate_sentence(sent, " ".join(kept), threshold=0.80):
            continue
        kept.append(sent)
    return " ".join(kept).strip()


def _normalize_paragraph(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^#+\s+.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*|\*|`|_", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    return _dedupe_sentences(cleaned)


def count_words(text: str) -> int:
    return len(text.split())


def _is_valid_wc(wc: int) -> bool:
    return DESC_MIN_WORDS <= wc <= DESC_MAX_WORDS


def _distance_to_band(wc: int) -> int:
    if _is_valid_wc(wc):
        return 0
    return min(abs(wc - DESC_MIN_WORDS), abs(wc - DESC_MAX_WORDS))


def _build_facts_block(item: dict[str, Any], enriched: dict[str, Any]) -> str:
    lines = [
        f"Catalog Item: {item['Clean_Item_Name']}",
        f"Section Type: {item['Section_Type']}",
        f"Museum Group / Phylum: {item['Clean_Phylum']}",
        f"Track: {item['Track']}",
        f"Canonical / Taxonomic Name: {enriched.get('Canonical_Name') or item['Clean_Item_Name']}",
    ]
    if enriched.get("Taxon_Order"):
        lines.append(f"Order: {enriched['Taxon_Order']}")
    if enriched.get("Taxon_Family"):
        lines.append(f"Family: {enriched['Taxon_Family']}")
    if enriched.get("Article_Title"):
        lines.append(f"Reference Title: {enriched['Article_Title']}")
    if enriched.get("Article_Snippet"):
        lines.append(f"Reference Facts: {enriched['Article_Snippet']}")
    if enriched.get("Latest_Location_Name"):
        obs_date = enriched.get("Observation_Date") or "recent record"
        lines.append(
            f"Recent Documented Sighting: {enriched['Latest_Location_Name']} ({obs_date})"
        )
    return "\n".join(lines)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


async def _surgical_adjust(
    client: httpx.AsyncClient,
    draft: str,
    facts: str,
) -> tuple[str, int]:
    """Adjust a near-miss draft by editing/appending ONLY one short sentence."""
    wc = count_words(draft)
    if _is_valid_wc(wc):
        return draft, wc

    if wc < DESC_MIN_WORDS:
        need = 100 - wc
        prompt = (
            f"Write strictly ONE NEW plain-text sentence of EXACTLY {need} words "
            f"(minimum {DESC_MIN_WORDS - wc}, maximum {DESC_MAX_WORDS - wc} words) "
            f"adding a fresh zoological or museum-display fact NOT already stated below. "
            f"Do NOT repeat, paraphrase, or reuse the wording of any existing sentence.\n"
            f"Verified facts:\n{facts}\n\n"
            f"Existing paragraph (do NOT repeat any sentence from it):\n{draft}\n\n"
            f"Output ONLY the single new sentence."
        )
        addition = _normalize_paragraph(
            await query_ollama(
                client,
                prompt,
                system_prompt=(
                    "You are a concise museum editor. Output ONLY one original plain-text sentence "
                    "with the exact requested word count. Never repeat previous sentences."
                ),
                temperature=0.35,
            )
        )
        if _is_duplicate_sentence(addition, draft):
            logger.debug("Rejected duplicate surgical addition: %s", addition)
            return draft, wc
        if draft and draft[-1] not in ".!?":
            draft = f"{draft}."
        if addition and addition[-1] not in ".!?":
            addition = f"{addition}."
        combined = _normalize_paragraph(f"{draft} {addition}")
        return combined, count_words(combined)

    # Too long: trim ONLY the final sentence so earlier content stays stable
    sentences = _split_sentences(draft)
    if len(sentences) >= 2:
        prefix = " ".join(sentences[:-1])
        prefix_wc = count_words(prefix)
        target_last = max(5, 100 - prefix_wc)
        min_last = DESC_MIN_WORDS - prefix_wc
        max_last = DESC_MAX_WORDS - prefix_wc
        if min_last >= 4:
            prompt = (
                f"Rewrite this final sentence to have EXACTLY {target_last} words "
                f"(strictly between {min_last} and {max_last} words). Preserve its core meaning. "
                f"Output ONLY the single rewritten sentence.\n\n"
                f"Sentence to shorten ({count_words(sentences[-1])} words):\n{sentences[-1]}"
            )
            new_last = _normalize_paragraph(
                await query_ollama(
                    client,
                    prompt,
                    system_prompt="You are a concise museum editor. Output ONLY one plain-text sentence with the exact requested word count.",
                    temperature=0.1,
                )
            )
            if new_last and new_last[-1] not in ".!?":
                new_last = f"{new_last}."
            combined = _normalize_paragraph(f"{prefix} {new_last}")
            return combined, count_words(combined)
        # If prefix itself is already inside 95-105 words, drop the extra trailing sentence cleanly
        if _is_valid_wc(prefix_wc):
            return prefix, prefix_wc

    # Last fallback: full-paragraph concise rewrite with explicit delta
    excess = wc - 100
    prompt = (
        f"Remove EXACTLY {excess} words from this paragraph so it has {100} words "
        f"(strictly {DESC_MIN_WORDS}-{DESC_MAX_WORDS}). Output ONLY the revised paragraph.\n\n{draft}"
    )
    revised = _normalize_paragraph(await query_ollama(client, prompt, temperature=0.1))
    return revised, count_words(revised)


async def generate_description(
    client: httpx.AsyncClient,
    item: dict[str, Any],
    enriched: dict[str, Any],
) -> dict[str, Any]:
    """Generate a single-paragraph scientific museum description strictly 95-105 words."""
    system_prompt = (
        "You are a senior zoology museum curator. Write strictly ONE plain-text paragraph "
        "of EXACTLY 100 words (four sentences of about 25 words each; acceptable range: 95 to 105 words). "
        "Base every factual claim ONLY on the provided verified metadata and standard introductory "
        "zoology knowledge consistent with those facts. Do NOT invent taxonomy, do NOT include URLs, "
        "DOIs, markdown, titles, bullet points, or word counts. Cover: (1) taxonomy or specimen/model type, "
        "(2) key morphological or structural features, and (3) habitat, biological function, or educational significance."
    )

    facts = _build_facts_block(item, enriched)
    base_prompt = (
        f"Write a single-paragraph museum placard description strictly between {DESC_MIN_WORDS} "
        f"and {DESC_MAX_WORDS} words (4 sentences, ~25 words per sentence) using these verified facts:\n\n{facts}"
    )

    best_text = ""
    best_wc = 0
    best_dist = 10_000
    attempts = 0
    current_prompt = base_prompt

    def _update_best(text: str, wc: int) -> None:
        nonlocal best_text, best_wc, best_dist
        dist = _distance_to_band(wc)
        if dist < best_dist or best_wc == 0:
            best_text = text
            best_wc = wc
            best_dist = dist

    # Phase 1: Up to 3 full-draft attempts
    for attempt in range(1, 4):
        attempts += 1
        raw = await query_ollama(client, current_prompt, system_prompt=system_prompt)
        candidate = _normalize_paragraph(raw)
        wc = count_words(candidate)
        _update_best(candidate, wc)

        if _is_valid_wc(wc):
            logger.info("Description valid on attempt %d for '%s': %d words.", attempts, item["Canonical_Key"], wc)
            return {
                "Museum_Description": candidate,
                "Description_Word_Count": wc,
                "Description_Valid": True,
                "Description_Attempts": attempts,
            }

        # If within 20 words, switch immediately to surgical single-sentence adjustment!
        if abs(wc - 100) <= 22:
            break

        direction = "ADD" if wc < DESC_MIN_WORDS else "REMOVE"
        delta = abs(100 - wc)
        current_prompt = (
            f"Your draft had {wc} words. {direction} EXACTLY {delta} words to hit 100 words "
            f"(strictly {DESC_MIN_WORDS}-{DESC_MAX_WORDS}). Return ONLY the single paragraph.\n\n{best_text}"
        )

    # Phase 2: Up to 3 surgical single-sentence adjustments (much easier for 4B models)
    working_text = best_text
    for _ in range(3):
        attempts += 1
        adj_text, adj_wc = await _surgical_adjust(client, working_text, facts)
        _update_best(adj_text, adj_wc)
        if _is_valid_wc(adj_wc):
            logger.info(
                "Description valid after surgical edit (attempt %d) for '%s': %d words.",
                attempts,
                item["Canonical_Key"],
                adj_wc,
            )
            return {
                "Museum_Description": adj_text,
                "Description_Word_Count": adj_wc,
                "Description_Valid": True,
                "Description_Attempts": attempts,
            }
        # Only adopt the edit as the new base if it moved closer to 95-105
        if _distance_to_band(adj_wc) <= _distance_to_band(count_words(working_text)):
            working_text = adj_text

    # Phase 3: Deterministic sentence-boundary check (never breaks words or grammar)
    sentences = _split_sentences(best_text)
    if len(sentences) >= 2 and _is_valid_wc(count_words(" ".join(sentences[:-1]))):
        trimmed = " ".join(sentences[:-1])
        twc = count_words(trimmed)
        return {
            "Museum_Description": trimmed,
            "Description_Word_Count": twc,
            "Description_Valid": True,
            "Description_Attempts": attempts,
        }

    logger.warning(
        "Description for '%s' missed 95-105 target after %d attempts (best: %d words).",
        item["Canonical_Key"],
        attempts,
        best_wc,
    )
    return {
        "Museum_Description": best_text,
        "Description_Word_Count": best_wc,
        "Description_Valid": _is_valid_wc(best_wc),
        "Description_Attempts": attempts,
    }
