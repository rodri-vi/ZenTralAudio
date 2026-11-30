"""Texto de la transcripción literal: palabras, variantes entre lecturas y unión de bloques. Python puro."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Ejemplos de estilo: el motor transcribe como el texto que cree que va antes. Sin ellos «limpia» lo que se
# dice y se pierden repeticiones, palabras cortadas y muletillas. Frases inventadas, sin relación con nada.
STYLE = {
    "es": ("Yo, yo... eh, quería, quería decirte... qui- quisiera, mmm, que mi... mi hermano, em, vino ayer, "
           "vino ayer por la ta- tarde, o sea... Y nada, pues eso.",
           "Yo, yo... eh, quería, quería decirte... qui- quisiera, mmm, que mi... mi hermano, pues... em, fue, fue al "
           "me- mercado. A... ayer, o sea, vi- vino, este, vino ayer."),
    "ca": ("Jo, jo... eh, volia, volia dir-te... vo- voldria, mmm, que el meu... el meu germà, em, va venir ahir, "
           "va venir ahir a la ta- tarda, o sigui... I res, doncs això.",),
    "en": ("I, I... uh, wanted, wanted to tell you... I wo- would like, mmm, that my... my brother, um, came "
           "yesterday, came yesterday in the af- afternoon, I mean... And, well, that's it.",),
}

FILLERS = {
    "es": ("eh", "em", "mmm", "ah", "este"),
    "ca": ("eh", "em", "mmm", "ah"),
    "en": ("uh", "um", "mmm", "er", "ah"),
}


def normal(word: str) -> str:
    """Solo letras y cifras, en minúsculas y sin tildes: para comparar palabras."""
    text = unicodedata.normalize("NFKD", word.lower())
    return "".join(ch for ch in text if ch.isalnum())


def split_words(text: str) -> list[str]:
    """Palabras con su puntuación. Los guiones de diálogo («—decía Elena—») se quitan: no son palabras cortadas."""
    text = re.sub(r"(?<=[.?!,;:…])\s*[-–—]+|(?:^|(?<=\s))[-–—]+|[–—]", " ", text.replace("…", "..."))
    out: list[str] = []
    for part in text.split():
        if normal(part):
            out.append(part)
        elif out and not set(part) & set("-–—"):
            out[-1] += part
    return out


def is_fragment(word: str) -> bool:
    return re.search(r"[^\W\d_]-[.,…]*$", word) is not None


def drop_loops(words: list[str], *, most: int = 4) -> list[str]:
    """Quita bucles del motor (la misma frase de 1 a 6 palabras más de ``most`` veces seguidas)."""
    out = list(words)
    for size in range(1, 7):
        i = 0
        while i + size <= len(out):
            key = [normal(w) for w in out[i : i + size]]
            n = 1
            while [normal(w) for w in out[i + n * size : i + (n + 1) * size]] == key:
                n += 1
            if n > most:
                del out[i + size : i + n * size]
            i += 1
    return out


def variants(base: list[str], other: list[str]) -> list[tuple[int, int, list[str]]]:
    """Dónde difieren dos lecturas: ``(i0, i1, palabras)`` para sustituir ``base[i0:i1]``."""
    sm = SequenceMatcher(a=[normal(w) for w in base], b=[normal(w) for w in other], autojunk=False)
    return [(i0, i1, other[j0:j1]) for tag, i0, i1, j0, j1 in sm.get_opcodes() if tag != "equal"]


_TAIL = re.compile(r"[.,;:?!]+$")


def borrow_punctuation(words: list[str], plain: list[str]) -> list[str]:
    """Si el bloque ha salido sin puntuar, se toman los signos y mayúsculas de la lectura normal."""
    marks = sum(bool(_TAIL.search(w)) and not w.endswith("...") for w in words)
    if len(words) < 12 or marks * 18 >= len(words):
        return words
    out = list(words)
    sm = SequenceMatcher(a=[normal(w) for w in words], b=[normal(w) for w in plain], autojunk=False)
    for tag, i0, i1, j0, _j1 in sm.get_opcodes():
        if tag != "equal":
            continue
        for k in range(i1 - i0):
            if not _TAIL.search(out[i0 + k]) and not is_fragment(out[i0 + k]):
                out[i0 + k] = plain[j0 + k]
    return out


def _bare(word: str) -> str:
    return word.strip(".,;:!?¿¡\"'()")


def settle_case(words: list[str], plain: list[str]) -> list[str]:
    """Mayúsculas a media frase, según la lectura normal: los ejemplos de estilo las ponen y quitan sin criterio."""
    out = list(words)
    sm = SequenceMatcher(a=[normal(w) for w in words], b=[normal(w) for w in plain], autojunk=False)
    for tag, i0, i1, j0, _j1 in sm.get_opcodes():
        if tag != "equal":
            continue
        for k in range(i1 - i0):
            i, j = i0 + k, j0 + k
            if i == 0 or j == 0 or ends_sentence(out[i - 1]) or ends_sentence(plain[j - 1]):
                continue
            mine, theirs = _bare(out[i]), _bare(plain[j])
            if mine[:1].isalpha() and mine[:1] != theirs[:1] and mine[:1].lower() == theirs[:1].lower():
                out[i] = out[i].replace(mine, theirs[:1] + mine[1:], 1)
    return out


def ends_sentence(word: str) -> bool:
    w = word.rstrip("»\")'")
    return w.endswith((".", "?", "!")) and not w.endswith("...")


def join_blocks(blocks: list[list[str]]) -> list[list[str]]:
    """Mayúsculas coherentes en las uniones: cada bloque se transcribió por su cuenta."""
    inside: set[str] = set()  # palabras que también van en mayúscula a media frase (nombres propios)
    for words in blocks:
        for a, b in zip(words, words[1:], strict=False):
            if not ends_sentence(a) and not a.endswith("...") and b[:1].isupper():
                inside.add(normal(b))
    out: list[list[str]] = []
    last: str | None = None
    for words in blocks:
        words = list(words)
        if words:
            first = words[0]
            if last is None or ends_sentence(last):
                words[0] = _capital(first)
            elif first[:1].isupper() and not first.isupper() and normal(first) not in inside:
                words[0] = first[:1].lower() + first[1:]
            for i in range(1, len(words)):  # lo que se añadió al comprobar va en minúscula: «terminadas. De- decíamos»
                if ends_sentence(words[i - 1]):
                    words[i] = _capital(words[i])
            last = words[-1]
        out.append(words)
    return out


def _capital(word: str) -> str:
    m = re.search(r"[^\W\d_]", word)
    return word if m is None else word[: m.start()] + word[m.start()].upper() + word[m.start() + 1 :]


def base_form(word: str) -> str:
    """Sin puntos suspensivos (los pone la medida del arrastre o la pausa, no el motor)."""
    return re.sub(r"\.{2,}$", "", word.replace("…", "..."))
