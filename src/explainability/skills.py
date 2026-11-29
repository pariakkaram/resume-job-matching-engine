"""Vocabulary-based skill extraction (spec section 10, ``configs/skills.yaml``).

Rules (also documented at the top of ``skills.yaml``):

* Text and terms are NFKC-normalised, and ``-``, ``_`` and ``/`` are folded to a space, so
  "e-mail" ~ "e mail" and "CI/CD" ~ "CI CD". Whitespace inside a term matches any whitespace.
* A term matches only on token boundaries: no letter, digit, ``+`` or ``#`` directly before or after
  it. So "C" never matches inside "CSS" or "C#", and "Java" never matches "JavaScript".
* Terms of three characters or fewer ("AP", "PR", "RN", "UX", "SQL") match case-sensitively as
  written; longer terms match case-insensitively (``case_sensitive: true`` forces case).
* ``match_name: false`` skips an ambiguous canonical name ("R", "Go", "C"); only its aliases match.
* **Longest match wins**: where terms overlap in the text, only the longest is kept, so
  "Google Analytics" yields Google Analytics but not also Data analysis (alias "analytics").
* The reported skill is always the canonical ``name``.

Matched skills are extracted evidence that a term appears in a document, never proof that a
candidate has the skill.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from src.config import ConfigError

SHORT_TERM_MAX = 3
_FOLD = str.maketrans({"-": " ", "_": " ", "/": " ", "–": " ", "—": " "})
_SPACES = re.compile(r"\s+")
_BOUNDARY_BEFORE = r"(?<![^\W_]|[+#])"  # not preceded by a letter, digit, '+' or '#'
_BOUNDARY_AFTER = r"(?![^\W_]|[+#])"


def normalize(text: str) -> str:
    """NFKC, fold ``- _ /`` (and en/em dashes) to spaces. Keeps one character per folded character."""
    return unicodedata.normalize("NFKC", text or "").translate(_FOLD)


def _term_key(term: str) -> str:
    return _SPACES.sub(" ", normalize(term)).strip()


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    terms: tuple[str, ...]  # normalised search terms


class SkillMatcher:
    """Extract canonical skill names from text with a fixed vocabulary."""

    def __init__(self, skills: Iterable[Mapping[str, Any]]) -> None:
        self.skills: dict[str, Skill] = {}
        self._sensitive: dict[str, str] = {}  # exact term -> skill name
        self._insensitive: dict[str, str] = {}  # casefolded term -> skill name
        for entry in skills:
            name = str(entry.get("name") or "").strip()
            if not name:
                raise ConfigError("Every skill in skills.yaml needs a name")
            if name in self.skills:
                raise ConfigError(f"Skill {name!r} is defined twice in skills.yaml")
            raw = ([name] if entry.get("match_name", True) else []) + list(entry.get("aliases") or [])
            if not raw:
                raise ConfigError(f"Skill {name!r} has match_name: false and no aliases, so it can never match")
            terms = []
            for term in raw:
                key = _term_key(str(term))
                if not key:
                    continue
                sensitive = bool(entry.get("case_sensitive")) or len(key) <= SHORT_TERM_MAX
                table, lookup = (self._sensitive, key) if sensitive else (self._insensitive, key.casefold())
                owner = table.get(lookup)
                if owner is not None and owner != name:
                    raise ConfigError(f"Term {term!r} is used by two skills: {owner!r} and {name!r}")
                table[lookup] = name
                terms.append(key)
            self.skills[name] = Skill(name, str(entry.get("category", "other")), tuple(terms))
        self._patterns = [
            (self._compile(self._sensitive, 0), False),
            (self._compile(self._insensitive, re.IGNORECASE), True),
        ]

    @staticmethod
    def _compile(table: Mapping[str, str], flags: int) -> re.Pattern | None:
        if not table:
            return None
        # Longest first, so at any position the longest term is tried (and kept) first.
        terms = sorted(table, key=lambda t: (-len(t), t))
        body = "|".join(r"\s+".join(re.escape(part) for part in term.split(" ")) for term in terms)
        return re.compile(f"{_BOUNDARY_BEFORE}(?:{body}){_BOUNDARY_AFTER}", flags)

    @classmethod
    def from_config(cls, skills_cfg: Mapping[str, Any]) -> "SkillMatcher":
        entries = skills_cfg.get("skills")
        if not isinstance(entries, list) or not entries:
            raise ConfigError("skills.yaml must contain a non-empty 'skills' list")
        return cls(entries)

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """Non-overlapping ``(start, end, skill)`` matches in the normalised text, longest match first."""
        folded = normalize(text)
        spans = []
        for pattern, insensitive in self._patterns:
            if pattern is None:
                continue
            table = self._insensitive if insensitive else self._sensitive
            for m in pattern.finditer(folded):
                key = _SPACES.sub(" ", m.group(0))
                name = table.get(key.casefold() if insensitive else key)
                if name is not None:
                    spans.append((m.start(), m.end(), name))
        kept: list[tuple[int, int, str]] = []
        taken: list[tuple[int, int]] = []
        for start, end, name in sorted(spans, key=lambda s: (-(s[1] - s[0]), s[0])):
            if all(end <= a or start >= b for a, b in taken):
                kept.append((start, end, name))
                taken.append((start, end))
        return sorted(kept)

    def extract(self, text: str) -> set[str]:
        """Canonical names of every skill found in ``text``."""
        return {name for _, _, name in self.find(text)}

    def category(self, name: str) -> str:
        return self.skills[name].category
