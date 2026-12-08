"""Search result date normalization, URL canonicalization, RRF fusion, and ranking."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from src.search_intent import SEARCH_STOPWORDS, SHORT_QUERY_SUBJECTS, fold_accents, unicode_tokens

logger = logging.getLogger(__name__)

_AGE_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S")

TIME_WINDOW_DAYS: Dict[str, int] = {
    "day": 1,
    "week": 7,
    "month": 31,
    "year": 366,
}

TIME_WINDOW_HOURS: Dict[str, float] = {
    "day": 28.0,
    "week": 7.0 * 24.0,
    "month": 31.0 * 24.0,
    "year": 366.0 * 24.0,
}

_MAX_RELATIVE_AGE_NUM = 10_000_000

_RELATIVE_EN_RE = re.compile(
    r"^\s*(?:(?P<just>just\s+now)|(?P<today>today)|(?P<yesterday>yesterday)|"
    r"(?P<num>\d+)\s*(?P<unit>seconds?|secs?|s|minutes?|mins?|m|"
    r"hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mos?|years?|yrs?|y)\s+ago)\s*$",
    re.I,
)
_RELATIVE_ES_RE = re.compile(
    r"^\s*(?:(?P<today>hoy)|(?P<yesterday>ayer)|(?P<just>ahora(?:\s+mismo)?)|"
    r"hace\s+(?P<num>\d+)\s*(?P<unit>segundos?|segs?|minutos?|mins?|"
    r"horas?|dias?|semanas?|meses?|mes|anos?))\s*$",
    re.I,
)
_LEADING_SNIPPET_DATE_RE = re.compile(
    r"^\s*(?P<date>(?:hace\s+\d+\s+(?:minutos?|horas?|d[ií]as?|semanas?|meses?)|"
    r"\d+\s+(?:minutes?|hours?|days?|weeks?|months?)\s+ago|"
    r"yesterday|ayer|today|hoy|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+20\d{2}|"
    r"\d{1,2}\s+(?:de\s+)?(?:ene(?:ro)?|feb(?:rero)?|mar(?:zo)?|abr(?:il)?|may(?:o)?|"
    r"jun(?:io)?|jul(?:io)?|ago(?:sto)?|sep(?:t(?:iembre)?)?|oct(?:ubre)?|"
    r"nov(?:iembre)?|dic(?:iembre)?)(?:\s+de)?\s+20\d{2}))"
    r"(?:\s*(?:\.\.\.|…|[·|—–-]))\s+",
    re.I,
)
_HAS_DATE_SHAPE_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
    r"ene|abr|ago|dic)[a-z]*\b",
    re.I,
)
_ES_MONTH_TO_EN = {
    "enero": "January", "ene": "Jan",
    "febrero": "February", "feb": "Feb",
    "marzo": "March", "mar": "Mar",
    "abril": "April", "abr": "Apr",
    "mayo": "May", "may": "May",
    "junio": "June", "jun": "Jun",
    "julio": "July", "jul": "Jul",
    "agosto": "August", "ago": "Aug",
    "septiembre": "September", "sept": "Sep", "sep": "Sep",
    "octubre": "October", "oct": "Oct",
    "noviembre": "November", "nov": "Nov",
    "diciembre": "December", "dic": "Dec",
}

_TRACKING_QUERY_PARAMS = frozenset({
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid",
    "igshid", "ref_src", "ref_url", "spm", "yclid", "_hsenc", "_hsmi",
})


def _utcnow_naive() -> datetime:
    """Naive UTC 'now'. Matches the naive, UTC-style published dates parsed below,
    and is safe on Python 3.14 where ``datetime.utcnow()`` is removed (#1116)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _to_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _delta_from_unit(num: int, unit: str) -> Optional[timedelta]:
    if num < 0 or num > _MAX_RELATIVE_AGE_NUM:
        return None
    u = unit.lower()
    try:
        if u in {"s"} or u.startswith(("sec", "seg")):
            return timedelta(seconds=num)
        if u in {"m"} or u.startswith("min"):
            return timedelta(minutes=num)
        if u in {"h"} or u.startswith(("hour", "hr", "hora")):
            return timedelta(hours=num)
        if u in {"d"} or u.startswith(("day", "dia")):
            return timedelta(days=num)
        if u in {"w"} or u.startswith(("week", "wk", "semana")):
            return timedelta(weeks=num)
        if u.startswith(("month", "mo", "mes")):
            return timedelta(days=num * 30)
        return timedelta(days=num * 365)
    except (OverflowError, ValueError):
        return None


def parse_published_date(
    raw: Optional[str],
    now: Optional[datetime] = None,
) -> Optional[datetime]:
    """Parse provider/HTML timestamps into naive UTC ``datetime``.

    Supports ISO 8601 (with ``Z``, offsets, fractional seconds), RFC 2822,
    ``YYYY-MM-DD``, English/Spanish relative ages (``"2 days ago"``,
    ``"hace 3 días"``), and month-name dates via ``dateutil``. Rejects invalid
    pre-1990 dates and future/spoofed dates more than 48 hours ahead of ``now``.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = " ".join(raw.strip().split())
    if not text or len(text) > 120:
        return None
    ref = _to_naive_utc(now) if now is not None else _utcnow_naive()
    dt: Optional[datetime] = None

    for fmt in _AGE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
            break
        except ValueError:
            dt = None

    if dt is None:
        iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = _to_naive_utc(datetime.fromisoformat(iso_candidate))
        except (ValueError, OverflowError):
            dt = None

    if dt is None and ("," in text or "GMT" in text.upper() or "UTC" in text.upper()):
        try:
            parsed = parsedate_to_datetime(text)
            if parsed is not None:
                dt = _to_naive_utc(parsed)
        except (TypeError, ValueError, IndexError, OverflowError):
            dt = None

    if dt is None:
        folded = fold_accents(text)
        m_en = _RELATIVE_EN_RE.match(folded)
        if m_en:
            if m_en.group("just") or m_en.group("today"):
                dt = ref
            elif m_en.group("yesterday"):
                dt = ref - timedelta(days=1)
            else:
                delta = _delta_from_unit(int(m_en.group("num")), m_en.group("unit"))
                if delta is not None:
                    try:
                        dt = ref - delta
                    except (OverflowError, ValueError):
                        dt = None
        else:
            m_es = _RELATIVE_ES_RE.match(folded)
            if m_es:
                if m_es.group("just") or m_es.group("today"):
                    dt = ref
                elif m_es.group("yesterday"):
                    dt = ref - timedelta(days=1)
                else:
                    delta = _delta_from_unit(int(m_es.group("num")), m_es.group("unit"))
                    if delta is not None:
                        try:
                            dt = ref - delta
                        except (OverflowError, ValueError):
                            dt = None

    if dt is None and _HAS_DATE_SHAPE_RE.search(fold_accents(text)):
        try:
            from dateutil import parser as dateutil_parser

            translated = re.sub(r"\bde\b", " ", fold_accents(text), flags=re.I)
            translated = re.sub(
                r"\b(" + "|".join(_ES_MONTH_TO_EN.keys()) + r")\b",
                lambda m: _ES_MONTH_TO_EN[m.group(1).lower()],
                translated,
                flags=re.I,
            )
            # Parse against two distinct sentinel defaults so incomplete inputs
            # such as bare "2026", "May", or "May 2026" never fabricate a day/year.
            p1 = dateutil_parser.parse(translated, default=datetime(2000, 1, 1), fuzzy=False)
            p2 = dateutil_parser.parse(translated, default=datetime(2001, 2, 2), fuzzy=False)
            if p1.year == p2.year and p1.month == p2.month and p1.day == p2.day:
                dt = _to_naive_utc(p1)
        except Exception:
            dt = None

    if dt is None:
        return None
    if dt.year < 1990 or dt > ref + timedelta(hours=48):
        return None
    return dt


def normalize_published_date(
    raw: Optional[str],
    now: Optional[datetime] = None,
) -> str:
    """Normalize a raw date string to ISO-8601 UTC (``YYYY-MM-DD`` or ``...Z``)."""
    dt = parse_published_date(raw, now=now)
    if dt is None:
        return ""
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_leading_snippet_date(
    snippet: Optional[str],
    now: Optional[datetime] = None,
) -> str:
    """Extract an unambiguous search-engine date prefix at the start of a snippet.

    Never mines years or copyright lines from the middle of a snippet.
    """
    if not snippet or not isinstance(snippet, str):
        return ""
    match = _LEADING_SNIPPET_DATE_RE.match(snippet)
    if not match:
        return ""
    return normalize_published_date(match.group("date"), now=now)


def date_label_for_kind(date_kind: Optional[str]) -> str:
    """Map date provenance to an honest human/LLM-facing field label."""
    kind = (date_kind or "").strip().lower()
    if kind in {"modified", "updated"}:
        return "Updated"
    if kind == "discussed":
        return "Discussed on HN"
    return "Published"


def format_published_label(
    raw: Optional[str],
    now: Optional[datetime] = None,
) -> str:
    """Format a validated publication/activity date cleanly for LLM consumption.

    Returns ``""`` for unparseable or rejected (e.g. far-future spoofed) dates,
    and omits ``(today)`` for timestamps ahead of ``now`` (beyond minor skew or
    on a future UTC calendar date).
    """
    if not raw or not isinstance(raw, str):
        return ""
    ref = _to_naive_utc(now) if now is not None else _utcnow_naive()
    dt = parse_published_date(raw, now=ref)
    if dt is None:
        return ""
    date_part = dt.strftime("%Y-%m-%d")
    if dt > ref + timedelta(hours=2) or dt.date() > ref.date():
        return date_part
    days_old = max(0, int((ref - dt).total_seconds() // 86400))
    if days_old == 0:
        return f"{date_part} (today)"
    if days_old == 1:
        return f"{date_part} (1 day ago)"
    if days_old <= 30:
        return f"{date_part} ({days_old} days ago)"
    return date_part


def is_within_time_window(
    raw: Optional[str],
    time_filter: Optional[str],
    now: Optional[datetime] = None,
) -> Optional[bool]:
    """Return True if parsed date is inside ``time_filter``, False if older, None if unknown."""
    tf = (time_filter or "").strip().lower()
    max_hours = TIME_WINDOW_HOURS.get(tf)
    if max_hours is None:
        return None
    ref = _to_naive_utc(now) if now is not None else _utcnow_naive()
    dt = parse_published_date(raw, now=ref)
    if dt is None:
        return None
    elapsed_hours = (ref - dt).total_seconds() / 3600.0
    # Date-only YYYY-MM-DD strings carry midnight precision (00:00 UTC); allow up
    # to the end of that UTC day (< max_hours + 20h for "day", +24h otherwise).
    is_date_only = (
        isinstance(raw, str)
        and dt.hour == 0
        and dt.minute == 0
        and dt.second == 0
        and raw.strip() == dt.strftime("%Y-%m-%d")
    )
    if is_date_only:
        if tf == "day":
            return elapsed_hours < 48.0
        return elapsed_hours < max_hours + 24.0
    return elapsed_hours <= max_hours


def recency_score(age_str: Optional[str], now: Optional[datetime] = None) -> float:
    """Score how recent a result is: 1.0 for <=7 days old, 0.0 for >=30 days.

    Future/spoofed dates (>48h ahead of UTC now) and unparseable values score
    0.0. Measured in naive UTC (#1116). ``now`` is injectable for tests.
    """
    if not age_str:
        return 0.0
    ref = _to_naive_utc(now) if now is not None else _utcnow_naive()
    dt = parse_published_date(age_str, now=ref)
    if dt is None:
        return 0.0
    days_old = max(0, (ref - dt).days)
    if days_old <= 7:
        return 1.0
    if days_old >= 30:
        return 0.0
    return (30 - days_old) / 23


def canonical_url(url: str) -> str:
    """Normalize a URL for cross-provider deduplication without altering semantics."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return raw
        host = parsed.hostname.lower().rstrip(".")
        if host.startswith("www.") and len(host) > 4:
            host = host[4:]
        port = parsed.port
        if (parsed.scheme.lower() == "https" and port == 443) or (
            parsed.scheme.lower() == "http" and port == 80
        ):
            port = None
        netloc = f"{host}:{port}" if port else host
        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/")
        kept_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        query = urlencode(kept_params, doseq=True)
        return urlunparse(("https", netloc, path, "", query, ""))
    except ValueError:
        return raw


def rrf_merge_results(
    result_lists: Sequence[Sequence[dict]],
    *,
    limit: int = 10,
    k: int = 20,
) -> List[dict]:
    """Merge ranked result lists with Reciprocal Rank Fusion and URL deduplication.

    Preserves the richest snippet/highlights and the best available normalized
    ``published_date`` / ``age`` across providers.
    """
    merged: Dict[str, dict] = {}
    scores: Dict[str, float] = {}
    order: List[str] = []

    for rlist in result_lists:
        seen_in_list = set()
        for rank_idx, item in enumerate(rlist or (), start=1):
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            key = canonical_url(url)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank_idx))
            if key not in merged:
                copy_item = dict(item)
                prov = copy_item.get("provider")
                copy_item["providers"] = [prov] if prov else []
                merged[key] = copy_item
                order.append(key)
            else:
                existing = merged[key]
                if len(str(item.get("snippet") or "")) > len(str(existing.get("snippet") or "")):
                    existing["snippet"] = item.get("snippet", "")
                if len(str(item.get("highlights") or "")) > len(str(existing.get("highlights") or "")):
                    existing["highlights"] = item.get("highlights", "")
                if not existing.get("title") and item.get("title"):
                    existing["title"] = item.get("title", "")
                existing_date = existing.get("published_date") or existing.get("age")
                new_date = item.get("published_date") or item.get("age")
                existing_parsed = parse_published_date(str(existing_date)) if existing_date else None
                new_parsed = parse_published_date(str(new_date)) if new_date else None
                existing_kind = (existing.get("date_kind") or "published").strip().lower()
                new_kind = (item.get("date_kind") or "published").strip().lower()
                # Prefer a parseable date over missing/unparseable, and prefer true
                # publication provenance over discussion/modified timestamps.
                if new_parsed is not None and (
                    existing_parsed is None
                    or (existing_kind != "published" and new_kind == "published")
                ):
                    existing["published_date"] = new_date
                    existing["age"] = new_date
                    if new_kind == "published":
                        existing.pop("date_kind", None)
                    else:
                        existing["date_kind"] = new_kind
                elif not existing_date and new_date:
                    existing["published_date"] = new_date
                    existing["age"] = new_date
                    if item.get("date_kind"):
                        existing["date_kind"] = item["date_kind"]
                prov = item.get("provider")
                if prov and prov not in existing["providers"]:
                    existing["providers"].append(prov)
                if item.get("engines"):
                    cur_eng = list(existing.get("engines") or [])
                    for eng in item["engines"]:
                        if eng not in cur_eng:
                            cur_eng.append(eng)
                    existing["engines"] = cur_eng

    ranked_keys = sorted(order, key=lambda key: (-scores[key], order.index(key)))
    out: List[dict] = []
    for key in ranked_keys[: max(1, limit)]:
        row = merged[key]
        row["_rrf_score"] = scores[key]
        out.append(row)
    return out


_NEWS_HINTS = {
    "news", "nyheter", "headlines", "breaking", "latest", "today", "idag",
    "noticias", "titulares", "actualidad", "novedades", "hoy",
}
_SPORTS_HINTS = {
    "sport", "sports", "soccer", "football", "hockey", "nba", "nfl", "mlb",
    "fifa", "world cup", "championship", "quarterfinal", "eliminates",
}
# Word-boundary match so "sport" does not fire inside "transport"/"passport"
# and a domain like "transport.gov" is not mistaken for a sports site.
_SPORTS_HINT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(h) for h in _SPORTS_HINTS) + r")\b"
)
_LOW_VALUE_NEWS_DOMAINS = {
    "facebook.com", "www.facebook.com", "sports.yahoo.com", "yahoo.com",
    "www.yahoo.com", "msn.com", "www.msn.com",
}
_TRUSTED_NEWS_DOMAINS = {
    "apnews.com", "www.apnews.com", "reuters.com", "www.reuters.com",
    "bbc.com", "www.bbc.com", "cbc.ca", "www.cbc.ca",
    "ctvnews.ca", "www.ctvnews.ca", "globalnews.ca", "www.globalnews.ca",
    "theguardian.com",
    "www.theguardian.com", "euronews.com", "www.euronews.com",
    "dw.com", "www.dw.com", "government.se", "www.government.se",
}
_PRIMARY_TECH_DOMAINS = {
    "github.com", "www.github.com", "gitlab.com", "www.gitlab.com",
    "huggingface.co", "www.huggingface.co", "arxiv.org", "www.arxiv.org",
    "docs.python.org", "developer.mozilla.org",
}
_SOFTWARE_RELEASE_HINTS = {
    "github", "gitlab", "release", "releases", "version", "versions",
    "versiones", "changelog", "package", "pypi", "npm", "lanzamiento",
    "lanzamientos",
}
# Intentionally excludes bare "model", "released", "launch", "launched", and
# "available" so queries about AI models or software/news releases do not get
# boosted toward /shop and /buy commerce pages.
_PRODUCT_SPEC_HINTS = {
    "product", "hardware", "device", "phone", "laptop", "desktop", "computer",
    "chip", "cpu", "gpu", "mac", "iphone", "ipad", "android", "camera",
    "console", "kindle", "tesla", "car", "price", "pricing", "precio", "precios",
    "cost", "buy", "shop", "order", "preorder", "pre-order", "spec", "specs",
    "specifications", "availability", "ship", "shipping", "vram", "ram",
    "storage", "comprar",
}
_COMMERCE_OR_SPEC_PATH_HINTS = (
    "/shop", "/buy", "/store", "/product", "/products", "/spec", "/specs",
    "/support", "/tech-specs", "/technical-specifications",
)
_LISTICLE_TITLE_RE = re.compile(
    r"\b(?:top\s+\d+\s+(?:best\s+)?|\d+\s+best\s+|los\s+\d+\s+mejores\s+|ultimate\s+guide\b)",
    re.I,
)
_LISTICLE_QUERY_RE = re.compile(r"\b(?:best|top|mejores|ranking|leaderboard)\b", re.I)


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _base_domain(url: str) -> str:
    netloc = _domain(url)
    return netloc[4:] if netloc.startswith("www.") and len(netloc) > 4 else netloc


def _has_word(text: str, term: str) -> bool:
    """True if ``term`` appears in ``text`` as a whole Unicode/folded word."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None


def _is_primary_source_domain(netloc: str) -> bool:
    return bool(
        netloc in _TRUSTED_NEWS_DOMAINS
        or netloc in _PRIMARY_TECH_DOMAINS
        or netloc.endswith((".edu", ".gov"))
    )


def rank_search_results(
    query: str,
    results: List[dict],
    *,
    time_filter: Optional[str] = None,
    queries: Optional[Sequence[str]] = None,
) -> List[dict]:
    """Rank search results by relevance, upstream rank, authority, and recency.

    When ``queries`` carries multiple query variants (e.g. bilingual or
    comparison multi-query RRF), lexical title/snippet overlap takes the best
    match across all variants so results from ``queries[1:]`` are not penalized.
    """
    if not results:
        return []
    variant_strings = [str(q).strip() for q in (queries or ()) if str(q or "").strip()]
    if not variant_strings:
        variant_strings = [str(query or "")]
    variant_term_lists: List[List[str]] = []
    all_raw_terms: List[str] = []
    for variant in variant_strings:
        rt = unicode_tokens(variant, fold=True)
        all_raw_terms.extend(rt)
        st = [t for t in rt if t not in SEARCH_STOPWORDS or t in SHORT_QUERY_SUBJECTS]
        variant_term_lists.append(st or rt)
    raw_terms = list(dict.fromkeys(all_raw_terms))
    query_terms = list(dict.fromkeys(t for tl in variant_term_lists for t in tl))
    query_lc = fold_accents(" ".join(variant_strings)).casefold()
    is_news_query = any(term in _NEWS_HINTS for term in raw_terms)
    is_sports_query = bool(_SPORTS_HINT_RE.search(query_lc))
    is_software_release_query = any(term in _SOFTWARE_RELEASE_HINTS for term in raw_terms)
    is_product_spec_query = any(term in _PRODUCT_SPEC_HINTS for term in raw_terms)
    user_wants_listicle = bool(_LISTICLE_QUERY_RE.search(query_lc))
    has_primary_source = any(
        _is_primary_source_domain(_domain(str(r.get("url") or "")))
        for r in results
        if isinstance(r, dict)
    )
    now = _utcnow_naive()
    tf = (time_filter or "").strip().lower() or None
    if tf == "day":
        recency_weight = 3.0
    elif tf == "week" or is_news_query:
        recency_weight = 2.2
    elif tf in {"month", "year"}:
        recency_weight = 1.4
    else:
        recency_weight = 1.0
    stale_cutoff_hours = TIME_WINDOW_HOURS[tf] * 2.0 if tf in TIME_WINDOW_HOURS else None

    def title_score(title_folded: str) -> float:
        if not title_folded:
            return 0.0
        best = 0.0
        for terms in variant_term_lists:
            if not terms:
                continue
            matches = sum(1 for term in terms if _has_word(title_folded, term))
            best = max(best, matches / len(terms))
        return best

    def snippet_score(snippet_folded: str) -> float:
        if not snippet_folded:
            return 0.0
        length_factor = min(len(snippet_folded), 200) / 200
        best_term = 0.0
        for terms in variant_term_lists:
            if not terms:
                continue
            term_hits = sum(1 for term in terms if _has_word(snippet_folded, term))
            best_term = max(best_term, term_hits / len(terms))
        return (length_factor + best_term) / 2

    def domain_score(url: str) -> float:
        netloc = _domain(url)
        if not netloc:
            return 0.0
        if netloc in _TRUSTED_NEWS_DOMAINS:
            return 1.0
        if netloc.endswith(".edu") or netloc.endswith(".gov"):
            return 1.0
        if netloc in _PRIMARY_TECH_DOMAINS:
            return 0.9
        if netloc.endswith(".org"):
            return 0.7
        return 0.4

    def news_quality_adjustment(title_folded: str, snippet_folded: str, url: str) -> float:
        if not is_news_query:
            return 0.0
        text = f"{title_folded} {snippet_folded}"
        netloc = _domain(url)
        adjustment = 0.0
        if netloc in _TRUSTED_NEWS_DOMAINS:
            adjustment += 1.2
        if any(term in text for term in ("latest news", "breaking news", "daily coverage", "news from", "ultimas noticias")):
            adjustment += 0.4
        if netloc in _LOW_VALUE_NEWS_DOMAINS:
            adjustment -= 0.8
        if not is_sports_query and (_SPORTS_HINT_RE.search(text) or _SPORTS_HINT_RE.search(netloc)):
            adjustment -= 1.5
        subject_terms = [t for t in query_terms if t not in _NEWS_HINTS]
        if subject_terms and not any(_has_word(text, t) or _has_word(netloc, t) for t in subject_terms):
            adjustment -= 1.0
        return adjustment

    def software_release_adjustment(title_folded: str, snippet_folded: str, url: str) -> float:
        if not is_software_release_query:
            return 0.0
        netloc = _domain(url)
        path = urlparse(url).path.lower()
        text = f"{title_folded} {snippet_folded} {netloc} {path}"
        adjustment = 0.0
        if netloc in {"github.com", "www.github.com", "gitlab.com", "www.gitlab.com"}:
            adjustment += 1.6
        if "/releases" in path or "/tags" in path:
            adjustment += 1.2
        if any(_has_word(text, term) for term in ("release", "releases", "changelog", "version")):
            adjustment += 0.4
        if netloc in {"releasealert.dev", "releases.sh", "releasebot.io"}:
            adjustment -= 0.8
        return adjustment

    def product_spec_adjustment(title_folded: str, snippet_folded: str, url: str) -> float:
        if not is_product_spec_query:
            return 0.0
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        path = parsed.path.lower()
        text = f"{title_folded} {snippet_folded} {netloc} {path}"
        adjustment = 0.0
        if any(hint in path for hint in _COMMERCE_OR_SPEC_PATH_HINTS):
            adjustment += 1.1
        if re.search(r"\b(?:official|specs?|specifications|tech specs|buy|shop|store|price|pricing|precio|comprar|available|ships?)\b", text):
            adjustment += 0.5
        if netloc.endswith(".com") and any(_has_word(netloc, term) for term in query_terms if len(term) >= 4):
            adjustment += 0.4
        if re.search(r"\b(?:rumor|rumour|leak|could|expected|reportedly|unannounced)\b", text):
            adjustment -= 0.8
        return adjustment

    max_rrf = max(
        (float(r.get("_rrf_score") or 0.0) for r in results if isinstance(r, dict)),
        default=0.0,
    )

    scored = []
    for idx, result in enumerate(results):
        title = str(result.get("title") or "")
        snippet = str(result.get("snippet") or "")
        url = str(result.get("url") or "")
        title_folded = fold_accents(title).casefold()
        snippet_folded = fold_accents(snippet).casefold()
        date_raw = result.get("published_date") or result.get("age")

        # Gentle upstream-rank preservation so tie-breaks respect engine/RRF order
        # without overpowering explicit recency or domain/release signals.
        if max_rrf > 0 and result.get("_rrf_score"):
            rank_bonus = 0.6 * (float(result["_rrf_score"]) / max_rrf)
        else:
            rank_bonus = 0.35 / (1.0 + idx)

        stale_penalty = 0.0
        if stale_cutoff_hours is not None and date_raw:
            parsed_dt = parse_published_date(str(date_raw), now=now)
            if parsed_dt is not None and ((now - parsed_dt).total_seconds() / 3600.0) > stale_cutoff_hours:
                stale_penalty = -1.8

        listicle_penalty = 0.0
        if (
            has_primary_source
            and not user_wants_listicle
            and not _is_primary_source_domain(_domain(url))
            and _LISTICLE_TITLE_RE.search(title_folded)
        ):
            listicle_penalty = -0.45

        score = (
            2.0 * title_score(title_folded)
            + 1.0 * snippet_score(snippet_folded)
            + 1.5 * domain_score(url)
            + recency_weight * recency_score(str(date_raw) if date_raw else None, now=now)
            + rank_bonus
            + stale_penalty
            + listicle_penalty
            + news_quality_adjustment(title_folded, snippet_folded, url)
            + software_release_adjustment(title_folded, snippet_folded, url)
            + product_spec_adjustment(title_folded, snippet_folded, url)
        )
        scored.append((score, idx, result))

    scored.sort(key=lambda x: (-x[0], x[1]))

    # Mild domain-diversity damping: leave top 2 per domain intact, penalize 3rd+.
    seen_domains: Dict[str, int] = {}
    diversified = []
    for score, idx, result in scored:
        host = _base_domain(str(result.get("url") or ""))
        count = seen_domains.get(host, 0) + 1 if host else 1
        if host:
            seen_domains[host] = count
        adjusted = score - (0.6 * (count - 2) if count > 2 else 0.0)
        diversified.append((adjusted, idx, result))

    diversified.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, _, r in diversified]
