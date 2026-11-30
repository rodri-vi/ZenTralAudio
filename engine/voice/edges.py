"""Uniones limpias: dónde acaba de verdad una palabra y dónde empieza la siguiente.

Al sustituir una palabra dicha de corrido no vale el límite de la transcripción: marca el pico
de cada letra y llega tarde (~60 ms), así que a la palabra anterior se le queda pegada la
primera letra de la que se quita. Cada lado tiene además su propio corte: entre dos palabras
seguidas hay unos 80 ms de transición que, al separarlas, no son de ninguna.

- ``fit``: encaja una palabra de otro sitio (o regrabada) probando varios cortes a los dos
  lados de cada unión y quedándose con la que mejor se entiende, de oído (modelo fonético).
- ``plan``: si ni así sale limpio (dos vocales encadenadas, «la agua»), el cambio con el perfil
  de voz incluye también la palabra vecina y la unión se lleva a un sitio mejor.

Medido (3 voces, 42 sustituciones): letras de más o de menos respecto al original, de 2,5 a
1,3; un reconocedor independiente entiende mejor 33 de las 42.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from engine.audio_types import AudioBuffer

logger = logging.getLogger("zentralaudio.voice")

END_RANGE = (-0.16, 0.02)
START_RANGE = (-0.06, 0.14)
CONTEXT_WORDS = 3
MAX_GAP_S = 0.8


def _texts(session: Any, ids: list[int]) -> list[str]:
    from engine.voice.patcher import spoken

    language = session.language or "es"
    return [p for w in ids for p in spoken(session.by_id[w].text, language).split()]


def _chain(ctx: Any, wid: int, step: dict[int, int], count: int) -> list[int]:
    """``wid`` y las que le siguen (o preceden) en la grabación, sin cruzar silencios largos."""
    out = [wid]
    while len(out) < count:
        nxt = step.get(out[-1])
        if nxt is None:
            break
        a, b = ctx.words[out[-1]], ctx.words[nxt]
        if max(a.start, b.start) - min(a.end, b.end) > MAX_GAP_S:
            break
        out.append(nxt)
    return out


def is_linked(ctx: Any, left: int | None, right: int | None) -> bool:
    """¿``right`` se dijo de corrido justo detrás de ``left``?"""
    if left is None or right is None or ctx.is_patch(left) or ctx.is_patch(right):
        return False
    return ctx._next.get(left) == right and not ctx.words[left].pause_after  # noqa: SLF001


@dataclass(frozen=True)
class _Ask:
    """Un corte junto a ``ids``: "end" conserva lo de antes; "start", lo de después."""

    side: str
    boundary: float
    ids: tuple[int, ...]

    def window(self, ctx: Any) -> tuple[float, float]:
        if self.side == "end":
            return max(0.0, ctx.words[self.ids[0]].start - 0.06), min(ctx.duration, self.boundary + 0.10)
        return max(0.0, self.boundary - 0.14), min(ctx.duration, ctx.words[self.ids[-1]].end + 0.03)


def _ask_end(ctx: Any, last: int) -> _Ask:
    return _Ask("end", ctx.words[last].end, tuple(reversed(_chain(ctx, last, ctx._prev, CONTEXT_WORDS))))  # noqa: SLF001


def _ask_start(ctx: Any, first: int) -> _Ask:
    return _Ask("start", ctx.words[first].start, tuple(_chain(ctx, first, ctx._next, CONTEXT_WORDS)))  # noqa: SLF001


def stuck(paths: Any, session: Any, asks: list[_Ask], *, cancel_token: Any = None) -> list[int]:
    """Para cada corte: letras ajenas (o propias perdidas) que quedan aun cortando por el mejor sitio."""
    if not asks:
        return []
    ctx, sr = session.context, session.sample_rate
    inputs, items = {}, []
    for k, ask in enumerate(asks):
        t0, t1 = ask.window(ctx)
        inputs[f"clip_{k}"] = ctx.mono[int(t0 * sr) : int(t1 * sr)]
        lo, hi = END_RANGE if ask.side == "end" else START_RANGE
        items.append({"input": f"clip_{k}", "side": ask.side, "words": _texts(session, list(ask.ids)),
                      "center": ask.boundary - t0, "lo": lo, "hi": hi})
    result = _run(paths, session.language, inputs, {"items": items}, sr, cancel_token)
    if result is None:
        return [0] * len(asks)
    return [max(0, int(r["cost"]) - int(r["base"])) for r in result["items"]]


def _run(paths: Any, language: str | None, inputs: dict[str, np.ndarray], params: dict[str, Any], sr: int,
         cancel_token: Any) -> dict[str, Any] | None:
    """Petición al modelo fonético. ``None`` si no está disponible (se usan las correcciones medias)."""
    from engine.voice.prosody import to_mono16
    from models import aligner, voice_ai
    from models.isolated_runners.subprocess_runner import (
        run_isolated_files_task,
        shared_runtime_python,
    )

    language = language or "es"
    if paths is None or language not in aligner.LANGUAGES:
        return None
    weights = aligner.weights_dir(paths, language)
    if any(not (weights / f).is_file() for f in aligner.REQUIRED):
        return None
    python = _python(paths, shared_runtime_python)
    if not python.is_file():
        return None
    buffers = {k: AudioBuffer(samples=to_mono16(x.astype(np.float32), sr)[None, :].astype(np.float32), sample_rate=16000)
               for k, x in inputs.items()}
    worker = Path(voice_ai.__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    try:
        result, _, _ = run_isolated_files_task(python, worker, buffers, "edges", weights, params,
                                               cancel_token=cancel_token, timeout_seconds=180.0)
    except Exception as exc:
        from core.job_manager import JobCancelledError

        if isinstance(exc, JobCancelledError):
            raise
        logger.warning("Cortes sin comprobar: %s", exc)
        return None
    return result


def _python(paths: Any, shared: Any) -> Path:
    from models import voice_ai

    return voice_ai.runtime_python(paths) if voice_ai.installed(paths)[0] else shared(paths.data_root or paths.app_root)


# --------------------------------------------------------------------------- palabras enganchadas


@dataclass(frozen=True)
class Plan:
    """Posiciones que se sustituyen de verdad y texto de las vecinas que hay que volver a decir."""

    i0: int
    i1: int
    before: str = ""
    after: str = ""


def plan(paths: Any, session: Any, order: list[int], text_of: Any, i0: int, i1: int, *,
         cancel_token: Any = None) -> Plan:
    """Si ``[i0, i1)`` se dijo enganchado a una vecina y no se puede separar bien, la incluye.

    Solo si así la unión queda en un sitio mejor, y como mucho una palabra por lado.
    """
    from engine.voice.patch import shares_sound

    ctx = session.context
    if i1 <= i0:
        return Plan(i0, i1)
    left = order[i0 - 1] if i0 > 0 else None
    right = order[i1] if i1 < len(order) else None
    sides: list[tuple[str, _Ask, int]] = []
    if is_linked(ctx, left, order[i0]) and not _ends(text_of(left)):
        need = 1 if shares_sound(text_of(left), text_of(order[i0])) else 2
        sides.append(("left", _ask_end(ctx, left), need))
    if is_linked(ctx, order[i1 - 1], right) and not _ends(text_of(order[i1 - 1])):
        need = 1 if shares_sound(text_of(order[i1 - 1]), text_of(right)) else 2
        sides.append(("right", _ask_start(ctx, right), need))
    now = stuck(paths, session, [a for _, a, _ in sides], cancel_token=cancel_token)
    wide: list[tuple[str, _Ask | None, int]] = []
    for (side, _ask, need), value in zip(sides, now, strict=True):
        if value < need:
            continue
        if side == "left":
            far = order[i0 - 2] if i0 > 1 else None
            wide.append((side, _ask_end(ctx, far) if is_linked(ctx, far, left) else None, value))
        else:
            far = order[i1 + 1] if i1 + 1 < len(order) else None
            wide.append((side, _ask_start(ctx, far) if is_linked(ctx, right, far) else None, value))
    later = iter(stuck(paths, session, [a for _, a, _ in wide if a is not None], cancel_token=cancel_token))
    a, b, before, after = i0, i1, "", ""
    for side, ask, value in wide:
        if ask is not None and next(later) >= value:  # (sin ``ask`` ahí hay una pausa: unión perfecta)
            continue
        if side == "left":
            a, before = i0 - 1, text_of(left)
        else:
            b, after = i1 + 1, text_of(right)
    return Plan(a, b, before, after)


def _ends(text: str) -> bool:
    return text.strip().rstrip("»\")'").endswith((".", "?", "!", "…"))


# --------------------------------------------------------------------------- palabra de otro sitio o regrabada

FADE_S = 0.03
ALIGN_S = 0.006  # al unir dos sonidos sonoros se busca el desfase en que sus ondas encajan
PAUSE_PRE_S, PAUSE_POST_S = 0.03, 0.08


@dataclass(frozen=True)
class Source:
    """Audio que entra en el hueco: un trozo del original (``first``…``last``) o uno ajeno (``audio``)."""

    text: str
    first: int | None = None
    last: int | None = None
    audio: np.ndarray | None = None  # canales de la grabación; recortado a la voz, con algo de silencio


@dataclass
class Fitted:
    audio: np.ndarray
    edges: Any  # PatchEdges o None
    span: tuple[float, float]
    left_linked: bool
    right_linked: bool
    left_dirty: bool = False
    right_dirty: bool = False


# Desplazamientos que se prueban (s), respecto al límite de la transcripción.
END_OFFSETS = (-0.12, -0.09, -0.06, -0.03, 0.0, 0.02)
START_OFFSETS = (-0.05, -0.02, 0.01, 0.04, 0.07)
FOREIGN_OFFSETS = (0.0, 0.015)  # audio ajeno: empieza (o acaba) en su propio silencio
PRIOR = (-0.03, 0.01)  # lo habitual, para desempatar
BASE_NOISE = 1  # letras que el modelo falla aunque la unión sea perfecta


def _limit(offsets: tuple[float, ...], word: Any, sign: int) -> list[float]:
    """Sin comerse más de media palabra: fuera los desplazamientos que pasen de ahí."""
    room = 0.4 * (word.end - word.start)
    return [o for o in offsets if o * sign <= room] or [0.0]


def fit(paths: Any, session: Any, order: list[int], i0: int, i1: int, source: Source, *,
        cancel_token: Any = None) -> Fitted:
    """Encaja ``source`` en ``[i0, i1)`` eligiendo las uniones que mejor se entienden, de oído.

    En los lados en que las vecinas iban de corrido se prueban cortes a los dos lados de la unión
    (dónde dejar la vecina y dónde coger lo nuevo); en los que hay pausa, une la pausa.
    """
    from engine.zenscript.render import PatchEdges

    ctx, sr = session.context, session.sample_rate
    mono = ctx.mono
    left = order[i0 - 1] if i0 > 0 else None
    right = order[i1] if i1 < len(order) else None
    link_l = i1 > i0 and is_linked(ctx, left, order[i0])
    link_r = i1 > i0 and is_linked(ctx, order[i1 - 1], right)

    own = source.audio is None
    if own:
        assert source.first is not None and source.last is not None
        w0, w1 = ctx.words[source.first], ctx.words[source.last]
        run_l = is_linked(ctx, ctx._prev.get(source.first), source.first)  # noqa: SLF001
        run_r = is_linked(ctx, source.last, ctx._next.get(source.last))  # noqa: SLF001
        src, src_mono = session.samples, mono
        s0 = w0.start - (0.0 if run_l else min(PAUSE_PRE_S, ctx.gap_before(source.first) / 2))
        s1 = w1.end + (0.0 if run_r else min(PAUSE_POST_S, ctx.gap_after(source.last) / 2))
        off_start = _limit(START_OFFSETS, w0, 1) if run_l else list(FOREIGN_OFFSETS)
        off_end = _limit(END_OFFSETS, w1, -1) if run_r else [-o for o in FOREIGN_OFFSETS]
    else:
        src, src_mono = source.audio, source.audio.mean(axis=0)
        s0, s1 = 0.0, src.shape[1] / sr
        off_start, off_end = list(FOREIGN_OFFSETS), [-o for o in FOREIGN_OFFSETS]

    words = [p for p in _spoken(source.text, session.language)]
    inputs: dict[str, np.ndarray] = {}
    joins, sides = [], []
    level = _gain(mono, src_mono, sr, ctx, order, i0, i1, s0, s1)

    def cut(x: np.ndarray, t0: float, t1: float) -> np.ndarray:
        return x[int(max(0.0, t0) * sr) : int(min(x.shape[0] / sr, t1) * sr)]

    body = min(1.2, s1 - s0)  # de lo nuevo basta con lo que está junto a la unión
    if link_l:
        ids = list(reversed(_chain(ctx, left, ctx._prev, CONTEXT_WORDS)))  # noqa: SLF001
        t0 = max(0.0, ctx.words[ids[0]].start - 0.06)
        bound = ctx.words[left].end
        lead = min(s0, 0.08)
        inputs["la"], inputs["lb"] = cut(mono, t0, bound + 0.06), cut(src_mono, s0 - lead, s0 + body + 0.05) * level
        joins.append({"a": "la", "b": "lb", "at_a": bound - t0, "at_b": lead,
                      "off_a": _limit(END_OFFSETS, ctx.words[left], -1), "off_b": off_start,
                      "words_a": _texts(session, ids), "words_b": words, "fade": FADE_S, "prior": list(PRIOR)})
        sides.append("l")
    if link_r:
        ids = _chain(ctx, right, ctx._next, CONTEXT_WORDS)  # noqa: SLF001
        bound = ctx.words[right].start
        t0 = max(0.0, bound - 0.10)
        a0 = max(0.0, s1 - body - 0.05)
        inputs["ra"], inputs["rb"] = cut(src_mono, a0, s1 + 0.06) * level, cut(mono, t0, ctx.words[ids[-1]].end + 0.03)
        joins.append({"a": "ra", "b": "rb", "at_a": s1 - a0, "at_b": bound - t0, "off_a": off_end,
                      "off_b": _limit(START_OFFSETS, ctx.words[right], 1), "words_a": words,
                      "words_b": _texts(session, ids), "fade": FADE_S, "prior": list(PRIOR)})
        sides.append("r")
    result = _run(paths, session.language, inputs, {"joins": joins}, sr, cancel_token) if joins else None
    found = dict(zip(sides, result["joins"], strict=True)) if result is not None else {}

    def offsets(side: str) -> tuple[float, float]:
        if side in found:
            return float(found[side]["off_a"]), float(found[side]["off_b"])
        # Sin modelo fonético: las correcciones medias que se han medido.
        near_a = PRIOR[0] if side == "l" or (own and run_r) else 0.0
        near_b = PRIOR[1] if side == "r" or (own and run_l) else 0.0
        return near_a, near_b

    half = FADE_S / 2
    kw: dict[str, Any] = {}
    if link_l:
        x, y = offsets("l")
        end = min(ctx.duration, ctx.words[left].end + x + half)
        start = s0 + y - half
        ref = cut(mono, end - FADE_S, end)
        reach = int(ALIGN_S * sr)
        seg = src_mono[max(0, int(start * sr)) : int(start * sr) + ref.shape[0] + reach + 1]
        a = int(max(0.0, start) * sr) + (_best_shift(ref, seg, reach) if start > 0 else 0)
        kw.update(left_id=left, left_src_end=end, lead=FADE_S)
    else:
        a = int(max(0.0, s0) * sr)
    if link_r:
        x, y = offsets("r")
        b = int(min(src.shape[1] / sr, s1 + x + half) * sr)
        kw.update(right_id=right, right_src_start=max(0.0, ctx.words[right].start + y - half), tail=FADE_S)
    else:
        b = int(min(src.shape[1] / sr, s1) * sr)
    audio = src[:, a : max(a + int(0.05 * sr), b)].astype(np.float32)
    dur = audio.shape[1] / sr
    for key in ("lead", "tail"):
        if key in kw:
            kw[key] = min(kw[key], 0.3 * dur)
    span = (kw.get("lead", 0.0) / 2, max(dur - kw.get("tail", 0.0) / 2, 0.05))

    def dirty(side: str) -> bool:
        return side in found and found[side]["cost"] > found[side]["base"] + BASE_NOISE

    return Fitted(audio, PatchEdges(**kw) if kw else None, span, link_l, link_r, dirty("l"), dirty("r"))


def _spoken(text: str, language: str | None) -> list[str]:
    from engine.voice.patcher import spoken

    return spoken(text, language or "es").split()


def _gain(mono: np.ndarray, src: np.ndarray, sr: int, ctx: Any, order: list[int], i0: int, i1: int, s0: float,
          s1: float) -> np.float32:
    """Nivel aproximado con que sonará lo nuevo (para oír la unión como será)."""
    from engine.voice.prosody import active_level_db

    ids = [w for w in order[max(0, i0 - 2) : i1 + 2] if not ctx.is_patch(w)]
    near = [mono[int(ctx.words[w].start * sr) : int(ctx.words[w].end * sr)] for w in ids]
    a = active_level_db(np.concatenate(near), sr) if near else None
    b = active_level_db(src[int(s0 * sr) : int(s1 * sr)], sr)
    return np.float32(10 ** (np.clip(a - b, -20, 20) / 20)) if a is not None and b is not None else np.float32(1.0)


def _best_shift(ref: np.ndarray, x: np.ndarray, reach: int) -> int:
    """Desfase (0…``reach``) con el que el principio de ``x`` mejor continúa la onda de ``ref``."""
    n = ref.shape[0]
    reach = min(reach, x.shape[0] - n)
    if n < 32 or reach <= 0:
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(x[: n + reach], n)
    rho = (windows @ ref) / (np.sqrt(np.sum(windows**2, axis=1) * float(np.sum(ref**2))) + 1e-9)
    k = int(np.argmax(rho))
    return k if rho[k] > 0.35 else 0


def preview(session: Any, first: int, last: int) -> np.ndarray:
    """Cómo suena un trozo del original sin los restos de sus vecinas (aproximado, para escucharlo)."""
    ctx, sr = session.context, session.sample_rate
    t0, t1 = ctx.words[first].start, ctx.words[last].end
    t0 += PRIOR[1] if is_linked(ctx, ctx._prev.get(first), first) else -PAUSE_PRE_S  # noqa: SLF001
    t1 += PRIOR[0] if is_linked(ctx, last, ctx._next.get(last)) else PAUSE_POST_S  # noqa: SLF001
    x = ctx.mono[int(max(0.0, t0) * sr) : int(min(ctx.duration, t1) * sr)].astype(np.float32).copy()
    n = min(int(0.008 * sr), x.shape[0] // 2)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    x[:n] *= ramp
    x[x.shape[0] - n :] *= ramp[::-1]
    return x
