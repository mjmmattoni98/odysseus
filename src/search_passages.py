"""Bounded, extractive search observations; never generate source claims."""
from __future__ import annotations

import math
import re

from src.search_intent import SEARCH_STOPWORDS, fold_accents, unicode_tokens

_FILLER = SEARCH_STOPWORDS | frozenset({"compare", "explain", "documentation", "document"})

_DATE_FIELD_PATTERN = r"(?:Published|Updated|Discussed on HN|Age)"
_CONTENT_HEADER_RE = re.compile(
    rf"\n(\[CONTENT(?: \d+)?\] From: [^\n]+\nTitle: [^\n]*(?:\n{_DATE_FIELD_PATTERN}: [^\n]*)?\n-+\n)"
)
_SUMMARY_SECTION_RE = re.compile(
    r"SEARCH RESULTS SUMMARY:\n(?P<body>.*?)(?:\n={10,}\nFETCHED PAGE CONTENT:|\n={10,}\nEND OF WEB SEARCH|\n\n\[CONTENT(?: \d+)?\] From:|\Z)",
    re.DOTALL,
)
_SUMMARY_ENTRY_RE = re.compile(
    r"(?m)^\[(\d+)\]\s+([^\n]+)\n\s+URL:\s+([^\n]+)"
    rf"(?:\n\s+({_DATE_FIELD_PATTERN}):\s+([^\n]+))?"
    r"(?:\n\s+Snippet:\s+([^\n]+))?"
)
_EXCERPT_SUFFIX = "\n[Excerpts shortened across sources; use web_fetch on a source URL for full details.]"


def _compact_summary_header(output: str, max_chars: int) -> str:
    """Build a compact index of ALL search results (including unfetched URLs and dates)."""
    if max_chars < 180:
        return ""
    match = _SUMMARY_SECTION_RE.search(output)
    if not match:
        return ""
    body = match.group("body")
    entries = list(_SUMMARY_ENTRY_RE.finditer(body))
    if not entries:
        # Already-compacted summary (idempotent second pass of bounded_search_observation).
        compact_lines = [ln.rstrip() for ln in body.strip().splitlines() if ln.strip()]
        if not compact_lines or not compact_lines[0].startswith("["):
            return ""
        lines = ["SEARCH RESULTS SUMMARY:"]
        used = len(lines[0])
        for ln in compact_lines:
            if used + len(ln) + 1 > max_chars:
                break
            lines.append(ln)
            used += len(ln) + 1
        return "\n".join(lines) if len(lines) > 1 else ""
    lines = ["SEARCH RESULTS SUMMARY:"]
    used = len(lines[0])
    per_snippet = 140 if len(entries) <= 6 else 80
    for em in entries:
        idx, title, url, date_key, pub, snippet = em.groups()
        date_bit = f" | {date_key}: {pub.strip()}" if pub else ""
        head = f"[{idx}] {title.strip()}{date_bit} — {url.strip()}"
        if snippet and per_snippet >= 60:
            sn = " ".join(snippet.split())
            if len(sn) > per_snippet:
                sn = sn[:per_snippet].rstrip() + "..."
            line = f"{head}\n    {sn}"
        else:
            line = head
        if used + len(line) + 1 > max_chars:
            # Drop snippet to keep remaining URLs/dates visible.
            if used + len(head) + 1 <= max_chars:
                line = head
            else:
                break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) if len(lines) > 1 else ""


def bounded_search_observation(output: str, budget: int = 8000) -> str:
    """Budget all fetched sources while preserving the compact source summary and dates."""
    if len(output) <= budget:
        return output
    matches = list(_CONTENT_HEADER_RE.finditer(output))
    if not matches:
        return output[:budget].rstrip() if len(output) > budget else output

    source_match = re.search(r"```sources\n.*?```", output, re.DOTALL)
    note_match = re.search(r"^\[Note: [^\n]+\]$", output, re.MULTILINE)
    date_match = re.search(r"^Search date: .*$", output, re.MULTILINE)
    query_match = re.search(r"^Query: .*$", output, re.MULTILINE)
    meta_match = re.search(r"^Provider: .*$", output, re.MULTILINE)
    clean_query = ""
    if query_match:
        clean_query = re.sub(r"^Query:\s*", "", query_match.group(0)).strip()

    prefix_parts = [
        m.group(0) for m in (source_match, note_match, date_match, query_match, meta_match) if m
    ]
    base_prefix = "\n".join(prefix_parts)
    suffix = _EXCERPT_SUFFIX
    headers = [match.group(1) for match in matches]
    header_cost = sum(len(h) + 2 for h in headers) + 4

    # Reserve up to ~25% of budget for the compact summary (only if every fetched
    # page still gets at least 180 chars of real content).
    room_without_summary = budget - len(base_prefix) - len(suffix) - header_cost
    summary_cap = min(int(budget * 0.28), max(0, room_without_summary - 180 * len(matches)))
    compact_summary = _compact_summary_header(output, summary_cap) if summary_cap >= 180 else ""
    prefix = "\n\n".join(p for p in (base_prefix, compact_summary) if p)

    room = budget - len(prefix) - len(suffix) - header_cost
    if room < 100 * len(matches):
        # Retry without the summary if headers alone crowd the budget.
        prefix = base_prefix
        room = budget - len(prefix) - len(suffix) - header_cost
        if room < 100 * len(matches):
            return output  # Caller retains its hard cap for exceptional metadata.

    per_page = room // len(matches)
    blocks = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(output)
        body = output[match.end():end]
        body = re.split(
            r"\n(?:Key Points:|TL;DR:|Important Quotes:|Data / Statistics:|={20,}|<!-- SOURCES:|\[Excerpts shortened across sources;)",
            body,
            maxsplit=1,
        )[0].strip()
        # Strip a stray trailing closing fence left when an already-fenced tool
        # output enters a second compaction pass.
        if index == len(matches) - 1 and body.endswith("\n```") and body.count("```") % 2 == 1:
            body = body[:-4].rstrip()
        if len(body) > per_page:
            body = search_excerpt(body, clean_query, per_page)
        blocks.append(headers[index] + body)

    combined = (prefix + "\n\n" if prefix else "") + "\n\n".join(blocks) + suffix
    return combined[:budget] if len(combined) > budget else combined


def _fold_with_offset_map(text: str) -> tuple[str, list[int] | None, list[int] | None]:
    """Accent-fold ``text`` while keeping exact offset maps across Unicode folding.

    Returns ``(folded, fold_to_orig, orig_to_fold)``. Pure-ASCII strings use the
    zero-allocation identity fast path (``None, None``); non-ASCII strings build
    explicit maps so canceling deltas (e.g. NFD combining marks ``-1`` plus
    ``…`` ``+2``) can never drift offsets.
    """
    if text.isascii():
        return text, None, None
    out_parts: list[str] = []
    fold_to_orig: list[int] = []
    orig_to_fold: list[int] = [0] * (len(text) + 1)
    cur_len = 0
    for orig_idx, ch in enumerate(text):
        orig_to_fold[orig_idx] = cur_len
        piece = fold_accents(ch)
        if piece:
            out_parts.append(piece)
            fold_to_orig.extend([orig_idx] * len(piece))
            cur_len += len(piece)
    orig_to_fold[len(text)] = cur_len
    return "".join(out_parts), fold_to_orig, orig_to_fold


def search_excerpt(text: str, query: str, max_chars: int) -> str:
    """Keep the opening plus relevant, non-overlapping literal page excerpts.

    Offsets are selected from the original text, so qualifiers and negation
    within a passage are preserved. Explicit omission markers prevent these
    disjoint excerpts from masquerading as a continuous quotation.
    """
    if len(text) <= max_chars:
        return text
    marker = "\n[...text omitted; fetch source for full context...]\n"
    if max_chars < 200:
        return text[:max_chars]
    clean_query = re.sub(r"(?<!\S)-?(?:site|filetype):\S+", "", query, flags=re.I)
    clean_query = re.sub(r"^Query:\s*", "", clean_query, flags=re.I)
    terms = list(dict.fromkeys(
        t for t in unicode_tokens(clean_query, fold=True)
        if len(t) >= 2 and t not in _FILLER and not t.isdigit()
    ))[:24]
    if not terms:
        return text[: max_chars - len(marker)] + marker

    # Match against an accent-folded view and map match offsets back to original
    # string positions even when compatibility/NFD characters alter length.
    search_surface, fold_to_orig, orig_to_fold = _fold_with_offset_map(text)
    patterns = [re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I) for term in terms]
    hits, counts = [], []
    for pattern in patterns:
        anchors, count = [], 0
        for match in pattern.finditer(search_surface):
            count += 1
            if len(anchors) < 24:
                anchors.append(match)
        hits.append(anchors)
        counts.append(count)
    if not any(hits):
        return text[: max_chars - len(marker)] + marker

    lead_end = min(240, max_chars // 5)
    boundary = text.rfind(" ", 0, lead_end)
    if boundary > 0:
        lead_end = boundary
    remaining = max_chars - lead_end - 3 * len(marker)
    width = max(1, remaining // 2)
    weights = [1 / (1 + math.log1p(count)) for count in counts]
    candidates = {}
    for matches in hits:
        for match in matches[:24]:
            orig_pos = (
                fold_to_orig[min(match.start(), len(fold_to_orig) - 1)]
                if fold_to_orig
                else match.start()
            )
            start = max(lead_end, min(len(text) - width, orig_pos - width // 3))
            if start > lead_end:
                boundary = text.find(" ", start, min(len(text), start + 60))
                if boundary >= 0:
                    start = boundary + 1
            end = min(len(text), start + width)
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
            if end <= start:
                continue
            if orig_to_fold is not None:
                passage = search_surface[orig_to_fold[start]:orig_to_fold[end]]
            else:
                passage = search_surface[start:end]
            coverage = [bool(pattern.search(passage)) for pattern in patterns]
            score = sum(weight for weight, matched in zip(weights, coverage) if matched)
            candidates[(start, end)] = (score, {i for i, matched in enumerate(coverage) if matched})
    selected = [(0, lead_end)]
    covered = set()
    for (start, end), (score, matched) in sorted(candidates.items(), key=lambda item: (-item[1][0], item[0][0])):
        if score <= 0 or any(start < b and end > a for a, b in selected):
            continue
        if selected[1:] and not matched - covered:
            continue
        selected.append((start, end))
        covered.update(matched)
        if len(selected) == 3:
            break
    if len(selected) == 2:
        start, end = selected[1]
        end = min(len(text), start + max_chars - lead_end - 2 * len(marker))
        boundary = text.rfind(" ", start, end)
        if boundary > start:
            end = boundary
        selected[1] = (start, end)
    selected.sort()
    output = marker.join(text[start:end] for start, end in selected)
    if selected[-1][1] < len(text):
        output += marker
    return output[:max_chars]
