"""Read search evidence saved with previous answers."""

import re


def previous_search_evidence(message, history):
    """Resolve questions about the preceding answer from its saved evidence."""
    question = message.casefold().strip(" \t\r\n¿?¡!.")
    if not re.fullmatch(
        r"(?:(?:did|have) you (?:actually |really )?(?:search(?:ed)?|brows(?:e|ed))(?: (?:the )?(?:web|internet|online))?(?: for (?:that|this))?"
        r"|(?:what|which) sources did you (?:use|read)"
        r"|(?:show|list)(?: me)? (?:the |your )?sources(?: (?:you used|for (?:that|this)(?: answer)?))?"
        r"|(?:has buscado|buscaste|consultaste)(?: (?:en )?(?:la )?(?:web|internet))?"
        r"|(?:qué|que) fuentes (?:usaste|utilizaste))", question,
    ):
        return None
    previous = next((item for item in reversed(history) if item.role == "assistant"), None)
    metadata = getattr(previous, "metadata", None) or {}
    sources = metadata.get("web_sources") or []
    reports = metadata.get("search_reports") or []
    return {
        "sources": sources,
        "searched": any(report.get("state") in {"ok", "empty", "failed"} for report in reports) or (bool(sources) and not reports),
        "reused": any(report.get("state") == "reused" for report in reports),
        "pages_read": sum(source.get("read_status") == "read" for source in sources),
        "results": len(sources),
    }
