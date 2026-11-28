"""Deterministic query analysis: which known companies does a question mention?

Only tickers are inferred automatically. Fiscal year/period are NOT turned into filters: a
FY2025 10-K also reports FY2024 and FY2023 figures as comparatives, so filtering on the
question's year would hide the right chunk. See ADR-015.
"""

import re
from dataclasses import dataclass

from filingsqa.companies import COMPANIES

ALIASES: dict[str, tuple[str, ...]] = {
    "AAPL": ("apple",),
    "MSFT": ("microsoft",),
    "NVDA": ("nvidia",),
    "JPM": ("jpmorgan", "jp morgan", "j.p. morgan", "jpmorgan chase"),
    "TSLA": ("tesla",),
}

_PATTERNS: dict[str, re.Pattern[str]] = {
    ticker: re.compile(
        r"(?<![A-Za-z])(\$?"
        + re.escape(ticker)
        + r"|"
        + "|".join(map(re.escape, names))
        + r")(?![A-Za-z])",
        re.IGNORECASE,
    )
    for ticker, names in ALIASES.items()
}
assert set(_PATTERNS) == set(COMPANIES), "every company needs aliases"


def detect_tickers(question: str) -> list[str]:
    """Known tickers mentioned in the question, in order of first mention."""
    found: list[tuple[int, str]] = []
    for ticker, pattern in _PATTERNS.items():
        if m := pattern.search(question):
            found.append((m.start(), ticker))
    return [t for _, t in sorted(found)]


_FISCAL_YEAR = re.compile(r"\b(?:fiscal(?:\s+year)?|FY)\s*'?(\d{4}|\d{2})\b", re.IGNORECASE)
_QUARTER = re.compile(
    r"\b(?:Q[1-4]|(?:first|second|third|fourth)\s+(?:fiscal\s+)?quarter|quarter(?:ly)?)\b",
    re.IGNORECASE,
)
_ANNUAL = re.compile(
    r"\b(?:fiscal\s+year|annual(?:ly)?|full[- ]year|FY\s*'?\d{2,4})\b", re.IGNORECASE
)


@dataclass(frozen=True)
class PeriodHints:
    """Soft hints for ranking, never filters (a 10-K also holds prior years' figures)."""

    fiscal_years: tuple[int, ...] = ()
    forms: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.fiscal_years or self.forms)


def detect_period_hints(question: str) -> PeriodHints:
    years = []
    for m in _FISCAL_YEAR.finditer(question):
        y = int(m.group(1))
        years.append(y + 2000 if y < 100 else y)
    if _QUARTER.search(question):
        forms: tuple[str, ...] = ("10-Q",)
    elif _ANNUAL.search(question):
        forms = ("10-K",)
    else:
        forms = ()
    return PeriodHints(tuple(dict.fromkeys(years)), forms)
