"""Operaciones de edición sobre ``EditState`` (funciones puras: devuelven un estado nuevo).

Las posiciones (``i0``, ``i1``) son índices en el orden de salida, así una
palabra duplicada puede seleccionarse sin ambigüedad. ``i1`` es exclusivo.
"""

from __future__ import annotations

from collections.abc import Iterable

from core.i18n import tr
from engine.zenscript import disfluency
from engine.zenscript.model import EditState, JoinSetting, PauseMode, ZWord


def _check(state: EditState, i0: int, i1: int) -> tuple[int, int]:
    i0, i1 = max(0, int(i0)), min(len(state.order), int(i1))
    if i1 <= i0:
        raise ValueError(tr("Selección vacía."))
    return i0, i1


def delete(state: EditState, i0: int, i1: int, pause: JoinSetting | None = None) -> EditState:
    """Quita las palabras [i0, i1) del resultado. ``pause`` ajusta la unión que queda."""
    i0, i1 = _check(state, i0, i1)
    new = state.copy()
    del new.order[i0:i1]
    if pause is not None and 0 < i0 < len(new.order):
        new.joins[(new.order[i0 - 1], new.order[i0])] = pause
    return new


def restore(state: EditState, word_ids: Iterable[int]) -> EditState:
    """Vuelve a poner palabras borradas en su sitio original (tras la anterior que siga presente)."""
    new = state.copy()
    for wid in sorted(set(word_ids)):
        if wid in new.order:
            continue
        pos = 0
        for i, other in enumerate(new.order):
            if other < wid:
                pos = i + 1
        new.order.insert(pos, wid)
    return new


def move(state: EditState, i0: int, i1: int, dest: int) -> EditState:
    """Mueve el bloque [i0, i1) para que empiece en la posición ``dest`` del orden actual."""
    i0, i1 = _check(state, i0, i1)
    if i0 <= dest <= i1:
        return state.copy()
    new = state.copy()
    block = new.order[i0:i1]
    del new.order[i0:i1]
    if dest > i1:
        dest -= i1 - i0
    new.order[dest:dest] = block
    return new


def duplicate(state: EditState, i0: int, i1: int, dest: int) -> EditState:
    i0, i1 = _check(state, i0, i1)
    new = state.copy()
    new.order[dest:dest] = state.order[i0:i1]
    return new


def split_after(state: EditState, position: int, pause: JoinSetting | None = None) -> EditState:
    """Divide el fragmento tras la palabra en ``position`` (crea una unión editable)."""
    new = state.copy()
    if not 0 <= position < len(new.order) - 1:
        return new
    wid = new.order[position]
    new.splits.add(wid)
    if pause is not None:
        new.joins[(wid, new.order[position + 1])] = pause
    return new


def join_at(state: EditState, position: int) -> EditState:
    """Une la palabra en ``position`` con la siguiente: deshace la división y cierra la pausa."""
    new = state.copy()
    if not 0 <= position < len(new.order) - 1:
        return new
    a, b = new.order[position], new.order[position + 1]
    new.splits.discard(a)
    if b != a + 1:
        new.joins[(a, b)] = JoinSetting(PauseMode.CLOSE)
    else:
        new.joins.pop((a, b), None)
    return new


def set_pause(state: EditState, position: int, setting: JoinSetting) -> EditState:
    """Ajusta la pausa tras la palabra en ``position`` (si era continua, la convierte en unión)."""
    new = state.copy()
    if not 0 <= position < len(new.order) - 1:
        return new
    a, b = new.order[position], new.order[position + 1]
    if b == a + 1:
        new.splits.add(a)
    new.joins[(a, b)] = setting
    return new


def replace(state: EditState, i0: int, i1: int, patch_id: int, before: JoinSetting,
            after: JoinSetting) -> EditState:
    """Sustituye lo dicho en [i0, i1) por un fragmento nuevo (Voice Patch). El original no se toca."""
    i0, i1 = _check(state, i0, i1)
    new = state.copy()
    new.order[i0:i1] = [patch_id]
    if i0 > 0:
        new.joins[(new.order[i0 - 1], patch_id)] = before
    if i0 + 1 < len(new.order):
        new.joins[(patch_id, new.order[i0 + 1])] = after
    return new


def insert_patch(state: EditState, position: int, patch_id: int, before: JoinSetting,
                 after: JoinSetting) -> EditState:
    """Añade un fragmento nuevo delante de ``position`` sin quitar nada."""
    new = state.copy()
    position = max(0, min(len(new.order), int(position)))
    if 0 < position < len(new.order):
        # Entre dos palabras seguidas del original ya no hay continuidad directa.
        new.joins.pop((new.order[position - 1], new.order[position]), None)
    new.order.insert(position, patch_id)
    if position > 0:
        new.joins[(new.order[position - 1], patch_id)] = before
    if position + 1 < len(new.order):
        new.joins[(patch_id, new.order[position + 1])] = after
    return new


def swap_patch(state: EditState, old_id: int, new_id: int) -> EditState:
    """Cambia una versión de un fragmento por otra, con las mismas uniones a ambos lados."""
    new = state.copy()
    new.order = [new_id if w == old_id else w for w in new.order]
    new.joins = {(new_id if a == old_id else a, new_id if b == old_id else b): j for (a, b), j in state.joins.items()}
    return new


def restore_original(state: EditState, patch_id: int, original_ids: Iterable[int]) -> EditState:
    """Quita el fragmento y vuelve a poner lo que se dijo en la grabación."""
    new = state.copy()
    if patch_id not in new.order:
        return new
    pos = new.order.index(patch_id)
    ids = [w for w in original_ids if w not in new.order]
    new.order[pos : pos + 1] = ids
    new.joins = {k: j for k, j in new.joins.items() if patch_id not in k}
    return new


def fix_text(state: EditState, word_id: int, text: str) -> EditState:
    """Corrige la transcripción (tipo A): cambia el texto, nunca el audio."""
    new = state.copy()
    new.text_fixes[int(word_id)] = text
    return new


def remove_fillers(state: EditState, words: dict[int, ZWord], fillers: list[str],
                   language: str | None = None) -> tuple[EditState, int]:
    """Quita las muletillas presentes en el orden actual. Devuelve (estado, nº de palabras quitadas)."""
    return _without(state, words, fillers, language, {disfluency.FILLER})


def remove_slips(state: EditState, words: dict[int, ZWord], language: str | None = None) -> tuple[EditState, int]:
    """Quita lo que se dijo de más: repeticiones y palabras empezadas. Se queda la última vez que se dice."""
    return _without(state, words, None, language, {disfluency.REPEAT, disfluency.STUTTER})


def _without(state: EditState, words: dict[int, ZWord], fillers: Iterable[str] | None, language: str | None,
             kinds: set[str]) -> tuple[EditState, int]:
    said = disfluency.said(state.order, words, lambda w: state.text_fixes.get(w, words[w].text))
    marks = disfluency.find(said, language, fillers)
    positions = sorted((i for i, kind in marks.items() if kind in kinds), reverse=True)
    new = state.copy()
    for i in positions:
        del new.order[i]
    return new, len(positions)


def shorten_pauses(state: EditState, words: dict[int, ZWord], max_s: float, keep_s: float) -> tuple[EditState, int]:
    """Acorta a ``keep_s`` las pausas originales de más de ``max_s`` que sigan en el resultado."""
    new = state.copy()
    count = 0
    for i in range(len(new.order) - 1):
        a, b = new.order[i], new.order[i + 1]
        if b != a + 1:
            continue
        gap = words[b].start - words[a].end
        if gap > max_s:
            new.splits.add(a)
            new.joins[(a, b)] = JoinSetting(PauseMode.CUSTOM, keep_s)
            count += 1
    return new, count


class History:
    """Deshacer/rehacer y versiones con nombre de un ``EditState``."""

    def __init__(self, initial: EditState, limit: int = 200) -> None:
        self._undo: list[tuple[str, EditState]] = []
        self._redo: list[tuple[str, EditState]] = []
        self.current = initial.copy()
        self.limit = limit
        self.snapshots: dict[str, EditState] = {}

    def apply(self, label: str, new_state: EditState) -> EditState:
        self._undo.append((label, self.current))
        del self._undo[: -self.limit]
        self._redo.clear()
        self.current = new_state
        return self.current

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> str | None:
        if not self._undo:
            return None
        label, prev = self._undo.pop()
        self._redo.append((label, self.current))
        self.current = prev
        return label

    def redo(self) -> str | None:
        if not self._redo:
            return None
        label, nxt = self._redo.pop()
        self._undo.append((label, self.current))
        self.current = nxt
        return label

    def snapshot(self, name: str) -> None:
        self.snapshots[name] = self.current.copy()

    def restore_snapshot(self, name: str) -> EditState:
        return self.apply(tr("Versión «{0}»").format(name), self.snapshots[name].copy())

    def labels(self) -> list[str]:
        return [label for label, _ in self._undo]
