"""Shared publication-recency, language, and Unicode tokenization semantics."""
from __future__ import annotations

import re
import unicodedata

# Compact shared EN + ES stopwords for relevance overlap, ranking denominators,
# query relaxation, and passage scoring.
SEARCH_STOPWORDS_EN = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "by", "to", "of",
    "for", "from", "with", "into", "onto", "near", "over", "under", "about",
    "this", "that", "these", "those", "it", "its", "is", "are", "was", "were",
    "be", "been", "being", "do", "does", "did", "has", "have", "had", "can",
    "could", "should", "would", "will", "what", "whats", "which", "when",
    "where", "who", "whom", "why", "how", "any", "some", "all", "more", "most",
    "very", "just", "also", "i", "me", "my", "we", "our", "you", "your",
    "please", "pls", "find", "search", "lookup", "look", "tell", "show", "give",
    "get", "need", "want", "help", "info", "information", "details", "quick",
    "official", "source", "sources", "links", "link", "latest", "current",
    "newest", "recent", "today", "now", "year", "update", "updates",
})

SEARCH_STOPWORDS_ES = frozenset({
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "en", "con", "por", "para", "sin", "sobre", "entre", "hacia", "desde",
    "hasta", "que", "como", "cual", "cuales", "quien", "quienes", "cuando",
    "donde", "cuanto", "cuanta", "cuantos", "cuantas", "porque", "pero", "sino",
    "mas", "muy", "ya", "no", "si", "su", "sus", "mi", "mis", "tu", "tus",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "esto",
    "eso", "aquel", "aquella", "lo", "le", "les", "se", "me", "te", "nos",
    "es", "son", "fue", "fueron", "era", "ser", "esta", "estan", "hay", "ha",
    "han", "he", "hemos", "habia", "hacer", "hace", "puede", "pueden", "quiero",
    "busca", "buscar", "encuentra", "encontrar", "dime", "dame", "muestra",
    "favor", "info", "informacion", "detalles", "fuente", "fuentes", "enlace",
    "enlaces", "oficial", "oficiales", "ultimo", "ultima", "ultimos", "ultimas",
    "reciente", "recientes", "nuevo", "nueva", "nuevos", "nuevas", "actual",
    "actuales", "hoy", "ayer", "semana", "mes", "ano", "anos", "dia", "dias",
    "salido", "salieron", "salio",
})

SEARCH_STOPWORDS = SEARCH_STOPWORDS_EN | SEARCH_STOPWORDS_ES

SHORT_QUERY_SUBJECTS = frozenset({
    "ai", "ia", "ar", "eu", "uk", "us", "vr", "ml", "dl", "os", "db",
    "go", "js", "ts",
})

_SPANISH_UNIQUE_WORDS = frozenset({
    "noticias", "novedades", "actualidad", "titulares", "ultima", "ultimos",
    "ultimas", "recientes", "nuevos", "nuevas", "semana", "semanas", "meses",
    "lanzamiento", "lanzamientos", "busqueda", "buscar", "dime", "cuales",
    "como", "cuando", "donde", "porque", "sobre", "para", "desde", "hasta",
    "esta", "este", "estos", "estas", "los", "las", "del", "una", "unos",
    "unas", "hoy", "ayer", "manana", "salido", "salieron", "modelos", "modelo",
    "espanol", "espana", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    "guia", "documentacion", "instalacion", "configuracion", "mejores",
    "precio", "precios", "tiempo", "clima",
})

_SPANISH_STRONG_HINTS = frozenset({
    "noticias", "novedades", "actualidad", "lanzamiento", "lanzamientos",
    "busqueda", "recientes", "semana", "semanas", "cuales", "salido",
    "salieron", "espanol", "espana", "documentacion", "configuracion",
    "diciembre", "noviembre", "octubre", "septiembre", "febrero", "enero",
})

_SPANISH_CHAR_RE = re.compile(r"[¿¡ñÑ]")


def fold_accents(text: str) -> str:
    """Fold combining diacritical marks so accented and plain forms match."""
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def unicode_tokens(text: str, *, fold: bool = False) -> list[str]:
    """Return lowercase Unicode alphanumeric tokens (preserves ñ/accents/scripts)."""
    raw = str(text or "")
    if fold:
        raw = fold_accents(raw)
    return re.findall(r"[^\W_]+", raw.casefold())


def detect_query_language(query: str) -> str:
    """Detect high-confidence query language ('es') or return 'auto'.

    Returning 'auto' instead of pinning 'en' preserves cross-language results
    and avoids triggering DuckDuckGo CAPTCHAs inside SearXNG while letting
    clearly Spanish queries request Spanish results cleanly.
    """
    text = str(query or "").strip()
    if not text:
        return "auto"
    if _SPANISH_CHAR_RE.search(text):
        return "es"
    folded = unicode_tokens(text, fold=True)
    if not folded:
        return "auto"
    hits = sum(1 for tok in folded if tok in _SPANISH_UNIQUE_WORDS)
    if hits >= 2:
        return "es"
    if hits == 1 and any(tok in _SPANISH_STRONG_HINTS for tok in folded):
        return "es"
    return "auto"


def _numeric_window_to_filter(amount: int, unit: str) -> str:
    u = fold_accents(unit.casefold())
    if u.startswith(("hour", "hora", "hr")):
        return "day" if amount <= 24 else ("week" if amount <= 168 else "month")
    if u.startswith(("day", "dia")):
        if amount <= 1:
            return "day"
        if amount <= 7:
            return "week"
        if amount <= 31:
            return "month"
        return "year"
    if u.startswith(("week", "semana")):
        return "week" if amount <= 1 else ("month" if amount <= 6 else "year")
    if u.startswith(("month", "mes")):
        return "month" if amount <= 1 else "year"
    return "year"


def reference_lookup_without_date_window(text: str, query_hint: str = "") -> bool:
    """Current reference information need not have been published recently."""
    combined = fold_accents(f"{text} {query_hint}")
    folded_text = fold_accents(text)
    reference = re.search(
        r"\b(?:documentation|documentacion|docs|manuals?|guides?|guias?|"
        r"reference|referencia|installation|instalacion|configuration|"
        r"configuracion|versions?|versiones|release)\b"
        r"|\bprivacy\s+(?:features|settings|protections)\b",
        combined,
        re.I,
    )
    # Bare plural "releases" can refer to a changelog page ("ollama releases")
    # or to recent launches ("new open AI model releases"). Only treat it as a
    # static reference lookup when not paired with new/recent launch cues.
    if not reference and re.search(r"\breleases\b", combined, re.I):
        if not re.search(r"\b(?:new|newest|recent|recently|just|lanzamientos?|nuev[oa]s?)\b", folded_text, re.I):
            reference = True
    publication = re.search(
        r"\b(?:published|publication|publicad[oa]s?|announced|anunciad[oa]s?|"
        r"released|lanzad[oa]s?|lanzamientos?|news|noticias|headlines|titulares|"
        r"recent|recientes?|today|hoy|yesterday|ayer|salido|salieron)\b"
        r"|\b(?:this|last|past)\s+(?:\d+\s+)?(?:hours?|days?|weeks?|months?|years?)\b"
        r"|\b(?:est[ea]|ultim[oa]s?|pasad[oa]s?)\s+(?:\d+\s+)?(?:horas?|dias?|semanas?|meses?|anos?)\b"
        r"|\b(?:since|after|before|between|during|desde)\b|\b20\d{2}\b",
        folded_text,
        re.I,
    )
    return bool(reference and not publication)


def requested_search_publication_window(text: str) -> str | None:
    """Recognize explicit named publication windows in English and Spanish."""
    folded = fold_accents(str(text or ""))
    if not folded:
        return None
    if re.search(
        r"\b(?:today|yesterday|this\s+morning|right\s+now|"
        r"hoy|ayer|esta\s+manana|ahora\s+mismo)\b",
        folded,
        re.I,
    ):
        return "day"
    # Numeric English windows: "last 3 days", "past 2 weeks", "last 48 hours"
    m_en = re.search(
        r"\b(?:this|past|last)\s+(\d+)\s+(hours?|days?|weeks?|months?|years?)\b",
        folded,
        re.I,
    )
    if m_en:
        return _numeric_window_to_filter(max(1, int(m_en.group(1))), m_en.group(2))
    # Numeric Spanish windows: "ultimos 7 dias", "ultimas 2 semanas", "hace 3 dias"
    m_es = re.search(
        r"\b(?:ultim[oa]s?|pasad[oa]s?|hace)\s+(\d+)\s+(horas?|dias?|semanas?|meses?|anos?)\b",
        folded,
        re.I,
    )
    if m_es:
        return _numeric_window_to_filter(max(1, int(m_es.group(1))), m_es.group(2))
    # Singular English named windows
    for unit, value in (("week", "week"), ("month", "month"), ("year", "year")):
        if re.search(rf"\b(?:this|past|last)\s+{unit}\b", folded, re.I):
            return value
    # Spanish named windows
    if re.search(r"\b(?:esta\s+semana|ultima\s+semana|semana\s+pasada|ultimos\s+dias)\b", folded, re.I):
        return "week"
    if re.search(r"\b(?:este\s+mes|ultimo\s+mes|mes\s+pasado|ultimas\s+semanas)\b", folded, re.I):
        return "month"
    if re.search(r"\b(?:este\s+ano|ultimo\s+ano|ano\s+pasado|ultimos\s+meses)\b", folded, re.I):
        return "year"
    return None


def inferred_search_publication_window(text: str) -> str | None:
    """Infer publication recency, not freshness of every requested fact."""
    requested = requested_search_publication_window(text)
    if requested:
        return requested
    if reference_lookup_without_date_window(text):
        return None
    folded = fold_accents(str(text or ""))
    if re.search(
        r"\b(?:current\s+events|what(?:'s| is)\s+happening|"
        r"ultima\s+hora|que\s+(?:ha\s+pasado|esta\s+pasando))\b",
        folded,
        re.I,
    ):
        return "day"
    if re.search(
        r"\b(?:news|neews|headlines|breaking|latest\s+developments|"
        r"noticias|titulares|actualidad|novedades)\b",
        folded,
        re.I,
    ):
        return "week"
    if re.search(
        r"\b(?:recent|recently\s+released|just\s+released|new\s+releases|"
        r"recientes?|recien\s+lanzad[oa]s?|lanzamientos\s+recientes|han\s+salido)\b",
        folded,
        re.I,
    ):
        return "month"
    return None
