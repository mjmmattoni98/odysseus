"""Execution budget for short web lookups, independent of model prose."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.search_intent import unicode_tokens


@dataclass
class WebRecoveryBudget:
    searches: set[str] = field(default_factory=set)
    fetches: int = 0
    browsers: int = 0
    max_searches: int = 2
    max_fetches: int = 1
    max_browsers: int = 3

    def admit(self, tool: str, query: str = "", *, time_filter: str = "") -> bool:
        if tool == "web_search":
            tokens = sorted(unicode_tokens(query, fold=True))
            if not tokens:
                return False
            tf = str(time_filter or "").strip().lower()
            key = " ".join(tokens) + (f"|tf={tf}" if tf else "")
            if key in self.searches or len(self.searches) >= self.max_searches:
                return False
            self.searches.add(key)
        elif tool == "web_fetch":
            if self.fetches >= self.max_fetches:
                return False
            self.fetches += 1
        elif tool == "private_browser":
            if self.max_browsers <= 0 or self.browsers >= self.max_browsers or len(self.searches) < min(2, self.max_searches):
                return False
            self.browsers += 1
        return True

    def instruction(self) -> str:
        if len(self.searches) < self.max_searches:
            return (
                "If the evidence does not answer the question, use a materially different "
                "web_search query (or a different time_filter). Choose the query yourself from the conversation."
            )
        if self.fetches < self.max_fetches and self.max_browsers <= 0:
            return (
                "The web_search budget is exhausted. If evidence is still insufficient, "
                "inspect a promising source URL directly with web_fetch. Do not invent source content."
            )
        if self.max_browsers > 0 and self.browsers < self.max_browsers:
            return (
                "The search budget is exhausted. If evidence is still insufficient, "
                "inspect a promising source with web_fetch or use private_browser for "
                "rendered browsing. Respect tool permissions; do not invent source content."
            )
        return "The web recovery budget is exhausted. Answer from available evidence and state any gaps."
