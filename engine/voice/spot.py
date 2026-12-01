"""Dónde va un cambio y qué lo rodea: lo que el modelo necesita para continuar la frase.

Para que una palabra nueva encaje hay que saber cómo venía hablando la persona (ritmo,
entonación, micrófono, sala) y qué dirá después. Aquí se recoge, del audio tal como está
editado en este momento:
- el tramo anterior y su texto: el modelo lo continúa;
- las palabras siguientes: se generan también, para que la frase fluya, y sirven para
  comparar lo generado con lo real y elegir la mejor versión;
- pausas reales a cada lado, ritmo y nivel del hablante.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from engine.zenscript.model import EditMode, EditSettings, EditState

PROMPT_MIN_S = 2.0
PROMPT_MAX_S = 6.5
PROMPT_BREAK_S = 1.5  # una pausa así de larga separa ideas: no se cruza si ya hay bastante contexto
PAUSE_IN_PROMPT_S = 0.25
RIGHT_MAX_WORDS = 6
RIGHT_MIN_WORDS = 3
RIGHT_MIN_S = 1.0
SENTENCE_END = (".", "?", "!")


@dataclass
class EditSpot:
    ids: tuple[int, ...]  # palabras que se sustituyen (vacío: se inserta)
    left_id: int | None
    right_id: int | None
    prompt: np.ndarray  # mono, frecuencia de la sesión; termina justo donde empieza lo nuevo
    prompt_text: str
    prompt_words: list[str] = field(default_factory=list)
    prompt_times: list[tuple[float, float]] = field(default_factory=list)  # en prompt
    right_words: list[str] = field(default_factory=list)
    right_audio: np.ndarray | None = None  # mono, tal como se grabó
    right_times: list[tuple[float, float]] = field(default_factory=list)  # en right_audio
    gap_before: float = 0.0
    gap_after: float = 0.0
    starts_sentence: bool = False
    ends_sentence: bool = False
    chars_per_second: float = 14.0
    sample_rate: int = 48000
    old_pitch: float | None = None  # tono con que se dijo lo que se sustituye: pista de la melodía en ese punto

    @property
    def has_prompt(self) -> bool:
        return self.prompt.shape[0] >= int(0.8 * self.sample_rate)

    def expected_seconds(self, text: str) -> float:
        return len(text.replace(" ", "")) / max(4.0, self.chars_per_second)


def _render_words(session: Any, st: EditState, positions: range) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    """Audio mono y tiempos de las palabras en ``positions`` del orden de ``st``, sin nivelación."""
    from engine.zenscript.render import render

    order = st.order[positions.start : positions.stop]
    if not order:
        return np.zeros(0, np.float32), []
    pairs = set(zip(order, order[1:], strict=False))
    sub = EditState(order=list(order), joins={k: v for k, v in st.joins.items() if k in pairs},
                    text_fixes=dict(st.text_fixes), splits={s for s in st.splits if s in order[:-1]})
    settings = EditSettings(mode=EditMode.NATURAL, leveling=False)
    res = render(session.context, sub, settings)
    return res.samples.mean(axis=0).astype(np.float32), res.word_times


def _ends(text: str) -> bool:
    t = text.strip().rstrip("»\")'")
    return t.endswith(SENTENCE_END) and not t.endswith("...")


def build_spot(session: Any, i0: int, i1: int, state: EditState | None = None) -> EditSpot:
    """Contexto del cambio en las posiciones ``[i0, i1)`` (``i0 == i1``: inserción).

    ``state``: estado sobre el que se calcula (por defecto, el actual de la sesión).
    """
    state = state if state is not None else session.state
    ctx, order = session.context, state.order

    def text_of(wid: int) -> str:
        return state.text_fixes.get(wid, session.by_id[wid].text)

    sr = session.sample_rate
    i0, i1 = max(0, i0), min(len(order), i1)
    ids = tuple(order[i0:i1])
    left_id = order[i0 - 1] if i0 > 0 else None
    right_id = order[i1] if i1 < len(order) else None

    # --- lo que venía diciendo
    k, total = i0, 0.0
    while k > 0:
        w = ctx.words[order[k - 1]]
        dur = w.end - w.start
        gap = ctx.gap_after(order[k - 1]) if k < i0 else 0.0
        if total + dur + gap > PROMPT_MAX_S and total >= PROMPT_MIN_S:
            break
        if total >= PROMPT_MIN_S and gap > PROMPT_BREAK_S:
            break
        total += dur + gap
        k -= 1
    # Mejor empezar tras una pausa que a mitad de frase, si sobra contexto.
    for j in range(k, i0):
        rest = sum(ctx.words[w].end - ctx.words[w].start for w in order[j:i0])
        if rest < max(PROMPT_MIN_S, 3.0):
            break
        if j == 0 or ctx.words[order[j]].pause_before:
            k = j
            break
    prompt, times = _render_words(session, state, range(k, i0))
    gap_before = ctx.gap_before(ids[0]) if ids else (ctx.gap_after(left_id) if left_id is not None else 0.0)
    if times:
        last = times[-1]
        end = int(round(last[2] * sr))
        prompt = prompt[: max(end, 1)] if gap_before <= 0 else prompt
        if gap_before > 0 and left_id is not None and not ctx.is_patch(left_id):
            # La pausa real tras la última palabra: el modelo arranca la frase como el hablante.
            w = ctx.words[left_id]
            have = prompt.shape[0] / sr - last[2]
            want = min(gap_before * 0.8, PAUSE_IN_PROMPT_S)
            if want > have:
                a = int((w.end + max(0.0, have)) * sr)
                b = int((w.end + want) * sr)
                prompt = np.concatenate([prompt, ctx.mono[a:b].astype(np.float32)])
    prompt_words = [text_of(w) for w in order[k:i0]]
    prompt_text = " ".join(prompt_words)

    # --- lo que dirá después
    right_words: list[str] = []
    ends_sentence = bool(ids) and _ends(text_of(ids[-1]))
    if not ids and left_id is not None:
        ends_sentence = _ends(text_of(left_id)) and right_id is None
    r = i1
    span = 0.0
    if not ends_sentence:
        while r < len(order) and len(right_words) < RIGHT_MAX_WORDS:
            wid = order[r]
            w = ctx.words[wid]
            text = text_of(wid)
            right_words.append(text)
            span += w.end - w.start
            r += 1
            if _ends(text):
                break
            enough = len(right_words) >= RIGHT_MIN_WORDS and span >= RIGHT_MIN_S
            if enough and (w.ends_clause or w.pause_after or span >= RIGHT_MIN_S * 1.4):
                break
    right_audio, right_times = (None, [])
    if right_words:
        audio, wt = _render_words(session, state, range(i1, r))
        right_audio, right_times = audio, [(a, b) for _w, a, b in wt]
    gap_after = ctx.gap_after(ids[-1]) if ids else (ctx.gap_before(right_id) if right_id is not None else 0.0)

    # --- ritmo del hablante
    near = [w for w in order[max(0, i0 - 25) : i1 + 25] if not ctx.is_patch(w)]
    chars = sum(len(text_of(w)) for w in near)
    secs = sum(ctx.words[w].end - ctx.words[w].start for w in near)
    cps = chars / secs if secs > 1.0 else 14.0
    original = [w for w in ids if not ctx.is_patch(w)]
    old_pitch = None
    if original:
        from engine.voice.prosody import f0_track, to_mono16

        a, b = ctx.words[original[0]].start, ctx.words[original[-1]].end
        f0 = f0_track(to_mono16(ctx.mono[int(a * sr) : int(b * sr)], sr))
        voiced = f0[f0 > 0]
        old_pitch = float(np.median(voiced)) if voiced.size >= 6 else None
    starts = i0 == 0 or (left_id is not None and _ends(text_of(left_id)))
    return EditSpot(
        ids=ids, left_id=left_id, right_id=right_id, prompt=prompt, prompt_text=prompt_text,
        prompt_words=prompt_words, prompt_times=[(a, b) for _w, a, b in times],
        right_words=right_words, right_audio=right_audio, right_times=right_times, gap_before=float(gap_before),
        gap_after=float(gap_after), starts_sentence=starts, ends_sentence=ends_sentence,
        chars_per_second=float(np.clip(cps, 6.0, 26.0)), sample_rate=sr, old_pitch=old_pitch,
    )
