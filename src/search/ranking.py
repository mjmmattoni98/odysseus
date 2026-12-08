"""Compatibility re-export shim for the live ranking module.

The real implementation lives in :mod:`services.search.ranking`, which is what
the search runtime (services/search/core.py) imports. This module used to hold a
parallel copy; it now re-exports so the two cannot drift out of sync again.
"""

from services.search.ranking import (  # noqa: F401
    TIME_WINDOW_DAYS,
    TIME_WINDOW_HOURS,
    _AGE_FORMATS,
    _SPORTS_HINT_RE,
    _utcnow_naive,
    canonical_url,
    date_label_for_kind,
    extract_leading_snippet_date,
    format_published_label,
    is_within_time_window,
    normalize_published_date,
    parse_published_date,
    rank_search_results,
    recency_score,
    rrf_merge_results,
)
