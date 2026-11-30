"""Qué hay que volver a decir: diferencias entre lo que se dijo y el texto nuevo.

Solo se regenera lo que cambia de verdad al oído; el resto sigue siendo el audio
original. Cambiar mayúsculas, puntuación o una tilde que no se oye («que» → «qué»)
solo corrige la transcripción.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_VOWELS = "aeiouyáéíóúàèìòùäëïöüâêîôû"


@dataclass(frozen=True)
class Change:
    """Palabras originales ``[start, end)`` que pasan a ser ``words`` (vacío: se eliminan)."""

    start: int
    end: int
    words: tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.words)

    @property
    def is_delete(self) -> bool:
        return not self.words

    @property
    def is_insert(self) -> bool:
        return self.start == self.end


@dataclass
class TextPlan:
    changes: list[Change] = field(default_factory=list)
    text_fixes: list[tuple[int, str]] = field(default_factory=list)  # (índice original, texto nuevo)

    @property
    def generated_words(self) -> int:
        return sum(len(c.words) for c in self.changes)

    @property
    def empty(self) -> bool:
        return not self.changes and not self.text_fixes


def tokenize(text: str) -> list[str]:
    """Palabras con su puntuación pegada; los signos sueltos se unen a la palabra de al lado."""
    out: list[str] = []
    prefix = ""
    for tok in text.replace(" ", " ").split():
        if re.search(r"\w", tok):
            out.append(prefix + tok)
            prefix = ""
        elif out and not re.match(r"^[¿¡(«\"']", tok):
            out[-1] += tok
        else:
            prefix += tok
    if prefix and out:
        out[-1] += prefix
    return out


def _bare(word: str) -> str:
    return re.sub(r"[^\w'’·-]", "", word.lower(), flags=re.UNICODE).replace("’", "'")


def _plain(word: str) -> str:
    # La ñ y la ç no son tildes: cambian el sonido.
    keep = word.replace("ñ", "\0").replace("ç", "\1")
    keep = "".join(c for c in unicodedata.normalize("NFKD", keep) if not unicodedata.combining(c))
    return keep.replace("\0", "ñ").replace("\1", "ç")


def _syllable_nuclei(word: str) -> int:
    return len(re.findall(f"[{_VOWELS}]+", word))


def sounds_same(a: str, b: str) -> bool:
    """¿Suenan igual? Ignora mayúsculas, puntuación y tildes diacríticas de monosílabos."""
    x, y = _bare(a), _bare(b)
    if x == y:
        return True
    return _plain(x) == _plain(y) and _syllable_nuclei(x) <= 1


def plan_changes(old_words: list[str], new_text: str, *, merge_gap: int = 1) -> TextPlan:
    """Compara y decide. Cambios separados por ``merge_gap`` palabras o menos se unen (menos empalmes)."""
    new_words = tokenize(new_text)
    plan = TextPlan()
    # SequenceMatcher necesita claves comparables: cada palabra se representa por cómo suena.
    keys: dict[str, str] = {}

    def key(w: str) -> str:
        b = _bare(w)
        k = _plain(b) if _syllable_nuclei(b) <= 1 else b
        return keys.setdefault(k, k)

    sm = SequenceMatcher(a=[key(w) for w in old_words], b=[key(w) for w in new_words], autojunk=False)
    raw: list[tuple[int, int, int, int]] = []
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            for k in range(a1 - a0):
                if old_words[a0 + k].strip() != new_words[b0 + k]:
                    plan.text_fixes.append((a0 + k, new_words[b0 + k]))
        else:
            raw.append((a0, a1, b0, b1))
    merged: list[tuple[int, int, int, int]] = []
    for item in raw:
        if merged and item[0] - merged[-1][1] <= merge_gap and item[2] - merged[-1][3] <= merge_gap:
            prev = merged[-1]
            merged[-1] = (prev[0], item[1], prev[2], item[3])
        else:
            merged.append(item)
    for a0, a1, b0, b1 in merged:
        plan.changes.append(Change(a0, a1, tuple(new_words[b0:b1])))
    covered = {i for c in plan.changes for i in range(c.start, c.end)}
    plan.text_fixes = [(i, t) for i, t in plan.text_fixes if i not in covered]
    return plan


def distribute(old_words: list[str], new_text: str) -> list[str]:
    """Reparte el texto corregido entre las palabras existentes (ninguna se queda sin texto)."""
    tokens = tokenize(new_text)
    n = len(old_words)
    if not tokens:
        return list(old_words)
    if len(tokens) == n:
        return tokens
    out: list[list[str]] = [[] for _ in range(n)]
    sm = SequenceMatcher(a=[_bare(w) for w in old_words], b=[_bare(t) for t in tokens], autojunk=False)
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            for k in range(a1 - a0):
                out[a0 + k].append(tokens[b0 + k])
            continue
        span = max(1, a1 - a0)
        for k, tok in enumerate(tokens[b0:b1]):
            slot = min(n - 1, a0 + min(k, span - 1)) if a1 > a0 else min(n - 1, max(0, a0 - 1))
            out[slot].append(tok)
    return [" ".join(p) if p else old_words[i] for i, p in enumerate(out)]
