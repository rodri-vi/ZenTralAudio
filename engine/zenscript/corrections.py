"""Correcciones propuestas: qué debería decir el texto, antes de tocar el audio.

Una corrección dice qué palabras (por su identidad, no por su posición) pasan a ser qué texto. Vive en el estado
de edición: se deshace, se rehace y se guarda en el proyecto como todo lo demás. «Arreglar el audio» las convierte
en ediciones normales: lo que sobra se elimina y lo que cambia se vuelve a decir con el perfil de voz.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from core.i18n import tr
from engine.zenscript import disfluency
from engine.zenscript.model import Correction, EditState

GRAMMAR, MANUAL = "grammar", "manual"
REASONS = {
    GRAMMAR: tr("Gramática"), MANUAL: tr("Propuesta tuya"), disfluency.FILLER: tr("Muletilla"), disfluency.REPEAT: tr("Repetido"),
    disfluency.STUTTER: tr("Atasco"),
}
MAX_SENTENCE = 45  # palabras: más largo, se parte por las comas


# --------------------------------------------------------------------------- dónde está cada una


@dataclass(frozen=True)
class Placed:
    """Una corrección en el orden actual: sustituye ``[start, end)`` (vacío: inserta delante de ``start``)."""

    correction: Correction
    start: int
    end: int


def locate(c: Correction, order: Sequence[int]) -> tuple[int, int] | None:
    if c.units:
        if c.units[0] not in order:
            return None
        a = order.index(c.units[0])
        return (a, a + len(c.units)) if tuple(order[a : a + len(c.units)]) == c.units else None
    if c.after is None:
        return 0, 0
    if c.after not in order:
        return None
    a = order.index(c.after) + 1
    return a, a


def placed(state: EditState) -> list[Placed]:
    out = []
    for c in state.corrections:
        at = locate(c, state.order)
        if at is not None:
            out.append(Placed(c, *at))
    return sorted(out, key=lambda p: (p.start, p.end))


def prune(state: EditState) -> EditState:
    """Sin las que ya no tienen sitio (sus palabras se han editado por otro lado)."""
    kept = tuple(c for c in state.corrections if locate(c, state.order) is not None)
    return state if kept == state.corrections else replace(state.copy(), corrections=kept)


def drop(state: EditState, gone: Iterable[Correction]) -> EditState:
    gone = set(gone)
    new = state.copy()
    new.corrections = tuple(c for c in state.corrections if c not in gone)
    return new


def add(state: EditState, new_ones: Iterable[Correction]) -> EditState:
    """Añade propuestas; las que chocan con otra ya puesta la sustituyen."""
    new = state.copy()
    kept = list(state.corrections)
    for c in new_ones:
        here = locate(c, state.order)
        if here is None:
            continue
        kept = [o for o in kept if not _overlap(here, locate(o, state.order))]
        kept.append(c)
    new.corrections = tuple(kept)
    return new


def _overlap(a: tuple[int, int], b: tuple[int, int] | None) -> bool:
    if b is None:
        return False
    if a[0] == a[1] or b[0] == b[1]:
        return a == b or (b[0] < a[0] < b[1]) or (a[0] < b[0] < a[1])
    return a[0] < b[1] and b[0] < a[1]


def change_text(state: EditState, c: Correction, text: str) -> EditState:
    text = text.strip()
    new = state.copy()
    changed = replace(c, text=text, kind=MANUAL)
    if not text and not c.units:
        return drop(state, [c])
    new.corrections = tuple(changed if o == c else o for o in state.corrections)
    return new


# --------------------------------------------------------------------------- de texto a propuestas


@dataclass(frozen=True)
class Sentence:
    words: list[str]  # lo que se corrige: sin titubeos ni puntos suspensivos
    owner: list[int]  # posición en el orden de cada palabra


def sentences(words: Sequence[disfluency.Said], marks: dict[int, str], span: tuple[int, int] | None = None) -> list[Sentence]:
    """Frases limpias de ``words``: lo repetido, lo cortado y las muletillas no se corrigen, se quitan."""
    a, b = span if span is not None else (0, len(words))
    out: list[Sentence] = []
    current: list[str] = []
    owner: list[int] = []

    def close() -> None:
        nonlocal current, owner
        if current:
            out.extend(_parts(current, owner))
        current, owner = [], []

    for i in range(a, b):
        if marks.get(i) not in (disfluency.FILLER, disfluency.REPEAT, disfluency.STUTTER):
            for token in words[i].text.split():
                clean = token.replace("...", "…").rstrip("…").rstrip(",") if token.rstrip(",").endswith(("…", "...")) else token
                if clean:
                    current.append(clean)
                    owner.append(i)
        if words[i].text.rstrip("»\")'").endswith((".", "?", "!")) and not words[i].text.endswith("..."):
            close()
    close()
    return out


def _parts(words: list[str], owner: list[int]) -> list[Sentence]:
    out = []
    while len(words) > MAX_SENTENCE:
        cut = next((k + 1 for k in range(MAX_SENTENCE - 1, 9, -1) if words[k].endswith((",", ";", ":"))), MAX_SENTENCE)
        out.append(Sentence(words[:cut], owner[:cut]))
        words, owner = words[cut:], owner[cut:]
    return [*out, Sentence(words, owner)]


def propose(order: Sequence[int], words: Sequence[disfluency.Said], marks: dict[int, str], found: list[Sentence],
            edits: list[list[dict[str, Any]]], span: tuple[int, int] | None = None) -> list[Correction]:
    """Propuestas de un texto: lo que sobra (titubeos) y lo que cambia (gramática)."""
    a, b = span if span is not None else (0, len(words))
    count: dict[int, int] = {}
    for wid in order:
        count[wid] = count.get(wid, 0) + 1
    out: list[Correction] = []
    taken: set[int] = set()
    for sentence, changes in zip(found, edits, strict=True):
        for e in changes:
            c = _from_edit(order, sentence, e)
            if c is None or any(count[u] > 1 for u in c.units):
                continue
            out.append(c)
            taken.update(c.units)
    out = _said_again(order, words, marks, out, (a, b), taken)
    # --- titubeos, en grupos de palabras seguidas del mismo tipo
    k = a
    while k < b:
        kind = marks.get(k)
        if kind in (disfluency.FILLER, disfluency.REPEAT, disfluency.STUTTER) and order[k] not in taken and count[order[k]] == 1:
            end = k + 1
            while end < b and marks.get(end) == kind and order[end] not in taken and not words[end - 1].text.endswith((",", "…")):
                end += 1
            out.append(Correction(tuple(order[k:end]), order[k - 1] if k else None, "", kind))
            k = end
        else:
            k += 1
    return out


def _said_again(order: Sequence[int], words: Sequence[disfluency.Said], marks: dict[int, str], found: list[Correction],
                span: tuple[int, int], taken: set[int]) -> list[Correction]:
    """Repeticiones que solo se ven con el texto ya corregido: «el instecciones en, el instalaciones»."""
    place = {wid: k for k, wid in enumerate(order)}
    by_first = {place[c.units[0]]: c for c in found if c.units}
    virtual: list[disfluency.Said] = []
    source: list[tuple[Correction | None, int]] = []
    k = span[0]
    while k < span[1]:
        c = by_first.get(k)
        if c is not None:
            for token in c.text.split():
                virtual.append(disfluency.Said(len(virtual), token))
                source.append((c, k))
            k += len(c.units)
            continue
        if marks.get(k) not in (disfluency.FILLER, disfluency.REPEAT, disfluency.STUTTER):
            virtual.append(disfluency.Said(len(virtual), words[k].text, words[k].drawn, words[k].pause_after))
            source.append((None, k))
        k += 1
    again = [i for i, kind in disfluency.find(virtual, fillers=()).items() if kind == disfluency.REPEAT]
    gone = {i for i in again}
    for i in again:  # una corrección se quita entera o no se quita
        c = source[i][0]
        if c is not None and any(source[j][0] is c and j not in gone for j in range(len(source))):
            return found
    out = list(found)
    for i in again:
        c, k = source[i]
        if c is None:
            out.append(Correction((order[k],), order[k - 1] if k else None, "", disfluency.REPEAT))
            taken.add(order[k])
        elif c in out:
            out[out.index(c)] = Correction(c.units, c.after, "", disfluency.REPEAT)
    return out


def _from_edit(order: Sequence[int], sentence: Sentence, e: dict[str, Any]) -> Correction | None:
    start, end, new = int(e["start"]), int(e["end"]), list(e["words"])
    words, owner = sentence.words, sentence.owner
    if start == end:  # falta una palabra
        if start == 0 or start >= len(words):
            return None
        if owner[start - 1] == owner[start]:  # dentro de un fragmento de varias palabras: se rehace entero
            start, end, new = start - 1, start, [words[start - 1], *new]
        else:
            before = owner[start - 1]
            return Correction((), order[before], " ".join(new), GRAMMAR)
    u0, u1 = owner[start], owner[end - 1]
    first = owner.index(u0)
    last = len(owner) - owner[::-1].index(u1)
    text = " ".join([*words[first:start], *new, *words[end:last]])
    if u1 - u0 + 1 > 12:
        return None
    return Correction(tuple(order[u0 : u1 + 1]), order[u0 - 1] if u0 else None, text, GRAMMAR)


# --------------------------------------------------------------------------- de propuestas a ediciones


@dataclass(frozen=True)
class Change:
    """Un trozo que volver a decir: las posiciones ``[start, end)`` pasan a decir ``text``."""

    start: int
    end: int
    text: str
    corrections: tuple[Correction, ...]


def plan(state: EditState, text_of: Callable[[int], str]) -> tuple[list[Placed], list[Change]]:
    """Qué se elimina sin más y qué hay que volver a decir.

    Lo que cambia muy cerca se dice de una vez (un empalme suena mejor que dos), y lo que sobra justo al lado de
    algo que cambia se quita en el mismo empalme.
    """
    items = placed(state)
    groups: list[list[Placed]] = []
    for p in items:
        if groups:
            end = max(q.end for q in groups[-1])
            voice = any(q.correction.text for q in groups[-1])
            near = p.start - end <= (1 if voice and p.correction.text else 0)
            if near and (voice or p.correction.text):
                groups[-1].append(p)
                continue
        groups.append([p])
    removals: list[Placed] = []
    changes: list[Change] = []
    for group in groups:
        if not any(p.correction.text for p in group):
            removals += group
            continue
        while not group[0].correction.text and group[0].end < group[1].start:  # no toca: se quita aparte
            removals.append(group.pop(0))
        start, end = group[0].start, max(p.end for p in group)
        pieces, at = [], start
        for p in group:
            pieces += [_spoken(text_of(state.order[k])) for k in range(at, p.start)]
            if p.correction.text:
                pieces.append(p.correction.text)
            at = p.end
        pieces += [_spoken(text_of(state.order[k])) for k in range(at, end)]
        changes.append(Change(start, end, " ".join(x for x in pieces if x), tuple(p.correction for p in group)))
    return removals, changes


def _spoken(text: str) -> str:
    return text.replace("...", "…").rstrip("…").rstrip(",") if text.rstrip(",").endswith(("…", "...")) else text


def remove(state: EditState, gone: list[Placed]) -> EditState:
    new = drop(state, [p.correction for p in gone])
    for p in sorted(gone, key=lambda q: -q.start):
        del new.order[p.start : p.end]
    return new


def counts(state: EditState) -> tuple[int, int]:
    """(cuántas se quitan, cuántas se vuelven a decir)."""
    items = placed(state)
    said = sum(1 for p in items if p.correction.text)
    return len(items) - said, said
