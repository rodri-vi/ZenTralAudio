"""Titubeos de una transcripción literal: muletillas, repeticiones, atascos y palabras arrastradas.

Solo mira palabras, signos y pausas, así que vale para el orden que haya en cada momento. Las dudas («eh»,
«mmm») lo son siempre; «bueno», «o sea» o «y nada» solo cuando van sueltas (entre comas o pausas): en «un
trabajo bueno» no es muletilla. Repetir por énfasis («muy, muy», «sí, sí», «¡Roberto! ¡Roberto!») no se marca.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from engine.edit.transcript import DEFAULT_FILLERS, DISCOURSE_FILLERS, normalize_token

FILLER, REPEAT, STUTTER, DRAWN = "filler", "repeat", "stutter", "drawn"
NAMES = {FILLER: ("muletilla", "muletillas"), REPEAT: ("repetición", "repeticiones"),
         STUTTER: ("atasco", "atascos"), DRAWN: ("palabra arrastrada", "palabras arrastradas")}
MAX_REPEAT = 6
PAUSE_S = 0.25

# Repetirlas seguidas suele ser énfasis o cortesía, no un titubeo (si no hay duda entre medias).
EMPHATIC = {"muy", "no", "si", "ya", "tan", "mas", "bien", "bueno", "vale", "hola", "adios", "gracias", "venga",
            "poco", "casi", "nunca", "nada", "claro", "very", "yes", "so", "really", "bye", "molt", "gracies"}

EXCLAIMED = {"ah", "oh"}
TAGS = {("no",), ("sabes",), ("oi",), ("saps",), ("right",)}  # solo como pregunta: «¿no?»


@dataclass(frozen=True)
class Said:
    """Una palabra tal como va en el orden actual."""

    id: int
    text: str
    drawn: bool = False
    pause_after: float = 0.0  # s hasta la siguiente
    cut_after: bool = False  # lo que iba detrás se ha quitado


def said(order: Iterable[int], words: dict[int, Any], text_of: Any = None) -> list[Said]:
    seq = list(order)
    out = []
    for k, wid in enumerate(seq):
        w = words[wid]
        nxt = words[seq[k + 1]] if k + 1 < len(seq) else None
        gap = nxt.start - w.end if nxt is not None and nxt.id == w.id + 1 else 0.0
        out.append(Said(wid, text_of(wid) if text_of else w.text, bool(getattr(w, "drawn", False)), max(0.0, gap),
                        nxt is not None and nxt.id != w.id + 1))
    return out


def is_fragment(text: str) -> bool:
    """«de-»: cortada. «hablar?-» o «cara.-» son guiones de diálogo."""
    return re.search(r"[^\W\d_]-[.,…]*$", text) is not None


def _ends(text: str) -> bool:
    t = text.rstrip("»\")'")
    return t.endswith((".", "?", "!")) and not t.endswith("...")


def _hesitates(w: Said) -> bool:
    return w.drawn or w.text.rstrip(",").endswith(("…", "...")) or w.pause_after >= PAUSE_S


def _loose_after(w: Said) -> bool:
    return w.text.endswith((",", "…", "...", ";", ":")) or _ends(w.text) or _hesitates(w)


def find(words: Sequence[Said], language: str | None = None, fillers: Iterable[str] | None = None) -> dict[int, str]:
    """Titubeo de cada palabra (por su posición en ``words``). ``fillers``: muletillas que cuentan (todas, si no se dan)."""
    lang = language if language in DEFAULT_FILLERS else "es"
    tokens = [normalize_token(w.text) for w in words]
    marks: dict[int, str] = {}
    known = {tuple(normalize_token(p).split()) for p in DISCOURSE_FILLERS[lang]}
    if fillers is None:
        fillers = [*DEFAULT_FILLERS[lang], *DISCOURSE_FILLERS[lang]]
    listed = {tuple(p.split()) for p in (normalize_token(f) for f in fillers) if p}
    discourse = listed & known
    always = listed - known

    # --- sonidos de duda (y lo que haya añadido el usuario) y palabras empezadas
    for i, w in enumerate(words):
        if is_fragment(w.text):
            marks[i] = STUTTER
        elif tokens[i] in EXCLAIMED and (i == 0 or _ends(words[i - 1].text)):
            marks[i] = ""  # «Ah, ¿pero ahora vienes?»: exclamación, no duda
    for phrase in always:
        n = len(phrase)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) == phrase and not any(k in marks for k in range(i, i + n)):
                marks.update({k: FILLER for k in range(i, i + n)})
    marks = {i: kind for i, kind in marks.items() if kind}

    # --- principio de la palabra siguiente: «de, decíamos», «un… una»
    for i in range(len(words) - 1):
        a, b = tokens[i], tokens[i + 1]
        if i not in marks and a != b and len(b) > len(a) >= 2 and b.startswith(a) \
                and (words[i].text.endswith((",", "…", "...")) or words[i].drawn):
            marks[i] = STUTTER

    # --- muletillas que son palabras, solo si van sueltas
    for phrase in sorted(discourse, key=len, reverse=True):
        n = len(phrase)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) != phrase or any(k in marks for k in range(i, i + n)):
                continue
            last = words[i + n - 1]
            before = words[i - 1] if i else None
            question = last.text.endswith("?") and words[i].text.startswith("¿") and before is not None
            opens = before is None or _ends(before.text) or _loose_after(before) or before.cut_after or (i - 1) in marks
            if question or (phrase not in TAGS and opens and _loose_after(last) and not (n == 1 and _ends(last.text) and before is None)):
                if n == 1 and before is not None and _ends(before.text) and _ends(last.text):
                    continue  # «Vale.» es una respuesta, no una muletilla
                marks.update({k: FILLER for k in range(i, i + n)})

    # --- repeticiones, saltando lo anterior
    core = [i for i in range(len(words)) if marks.get(i) not in (FILLER, STUTTER)]
    for n in range(min(MAX_REPEAT, len(core) // 2), 0, -1):
        k = 0
        while k + 2 * n <= len(core):
            first, second = core[k : k + n], core[k + n : k + 2 * n]
            same = [tokens[i] for i in first] == [tokens[i] for i in second] and all(tokens[i] for i in first)
            if same and not any(i in marks for i in first) and _is_slip(words, tokens, first, second):
                marks.update(dict.fromkeys(first, REPEAT))
                k += n
                continue
            # «las instalaciones en, las instalaciones»: lo repetido se quedó a medias con una palabrita de más
            gap, second = core[k + n : k + n + 1], core[k + n + 1 : k + 2 * n + 1]
            if n >= 2 and len(second) == n and [tokens[i] for i in first] == [tokens[i] for i in second] \
                    and not any(i in marks for i in [*first, *gap]) and len(tokens[gap[0]]) <= 3 \
                    and (words[gap[0]].drawn or words[gap[0]].text.endswith((",", "…", "..."))):
                marks.update(dict.fromkeys([*first, *gap], REPEAT))
                k += n + 1
            else:
                k += 1
    for i, w in enumerate(words):
        if w.drawn and i not in marks:
            marks[i] = DRAWN
    return marks


def _is_slip(words: Sequence[Said], tokens: list[str], first: list[int], second: list[int]) -> bool:
    last = words[first[-1]]
    if second[0] - first[-1] > 1:  # hay una duda o un atasco en medio
        return True
    if _ends(last.text):
        return False  # «¿Quieres la verdad? La verdad es…», «¡Roberto! ¡Roberto!»
    if len(first) > 1 or last.drawn or last.text.rstrip(",").endswith(("…", "...")):
        return True
    token = tokens[first[0]]
    return token not in EMPHATIC and not (len(token) >= 5 and last.text.endswith(","))  # «excelente, excelente»


def count(marks: dict[int, str], words: Sequence[Said] | None = None) -> dict[str, int]:
    """Cuántos hay de cada tipo (una repetición o muletilla de varias palabras cuenta una vez)."""
    out = dict.fromkeys((FILLER, REPEAT, STUTTER, DRAWN), 0)
    for i in sorted(marks):
        kind = marks[i]
        if kind != DRAWN and words is not None and words[i].drawn:
            out[DRAWN] += 1  # además de repetida o muletilla
        if kind in (FILLER, REPEAT) and marks.get(i - 1) == kind and words is not None \
                and not _loose_after(words[i - 1]):
            continue
        out[kind] += 1
    return out


def shown_text(words: Sequence[Said], k: int) -> str:
    """Texto de una palabra; si ahora abre frase porque se ha quitado lo anterior, con mayúscula."""
    text = words[k].text
    before = words[k - 1] if k else None
    opens = before is None or (before.cut_after and _ends(before.text))
    if opens and text[:1].islower():
        return text[:1].upper() + text[1:]
    return text


def tidy_text(text: str, drawn: bool, pause_after: bool) -> str:
    """Puntos suspensivos donde toca: en lo que se arrastra o se queda en el aire, no donde los supone el motor."""
    t = text.strip()
    bare = t.replace("...", "…").rstrip("…") if t.rstrip(",").endswith(("...", "…")) else t
    if drawn:
        stem = bare.rstrip(",;:.…")
        return f"{stem}…" if not stem.endswith(("?", "!")) else stem
    if bare != t:
        return f"{bare.rstrip(',')}…" if pause_after else f"{bare.rstrip(',')},"
    return t
