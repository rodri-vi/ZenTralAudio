"""Render de la edición: del estado editable (EDL) al audio final.

Para cada par de fragmentos que se juntan:
1. se decide la pausa (modo de pausa + ritmo del propio hablante);
2. se compone con audio REAL: la cola tras la palabra anterior (conserva la
   cola de reverberación) y la cabeza antes de la siguiente (conserva la
   respiración); si falta, se rellena con tono de sala de la propia grabación;
3. cada empalme usa un fundido adaptado a lo que une (pausa: largo de igual
   potencia; habla continua: corto, con aviso);
4. la ganancia por fragmento iguala la sonoridad por frase (no por palabra);
5. se valida cada unión (salto de nivel y clics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.i18n import decimal_mark, tr
from engine.zenscript.analysis import (
    HOP_S,
    Features,
    breath_region,
    compute_features,
    zero_crossing_near,
)
from engine.zenscript.model import (
    EditMode,
    EditSettings,
    EditState,
    JoinSetting,
    PauseMode,
    ZWord,
    segments_of,
)

PRE_MARGIN_S = 0.025  # se conserva antes del inicio refinado (ataques suaves)
POST_MARGIN_S = 0.04  # y después del final (caídas y colas cortas)
PHRASE_PAUSE_S = 0.25
LEVEL_DEADBAND_DB = 1.5
LEVEL_MAX_DB = 6.0
LEVEL_MAX_BOOST_DB = 4.0
JUMP_WARN_DB = 3.0


@dataclass(frozen=True)
class PatchEdges:
    """Cómo se funde un fragmento nuevo con el audio original de sus vecinas.

    El fragmento trae en sus extremos los mismos sonidos que el original de al lado, así que
    el fundido se hace dentro de un mismo sonido y no entre dos distintos. Solo vale mientras
    las vecinas sean esas; si cambian, los extremos se recortan y se une como siempre.
    """

    left_id: int | None = None
    left_src_end: float = 0.0  # s del original donde acaba el audio de la izquierda
    lead: float = 0.0  # s del principio del fragmento que repiten el original (= fundido)
    right_id: int | None = None
    right_src_start: float = 0.0  # s del original donde empieza el audio de la derecha
    tail: float = 0.0  # s del final del fragmento que repiten el original (= fundido)


@dataclass
class SourceContext:
    """Análisis reutilizable de la grabación original (se calcula una vez)."""

    samples: np.ndarray
    sample_rate: int
    features: Features
    words: dict[int, ZWord]
    pause_stats: dict[str, float]
    phrase_of: dict[int, int]
    phrase_loudness: dict[int, float]
    room_tone: np.ndarray | None
    _next: dict[int, int] = field(default_factory=dict)
    _prev: dict[int, int] = field(default_factory=dict)
    # Voice Patch: palabra virtual → audio propio (regrabado, reutilizado o generado), ya integrado.
    patches: dict[int, np.ndarray] = field(default_factory=dict)
    edges: dict[int, PatchEdges] = field(default_factory=dict)

    _mono: np.ndarray | None = None

    @property
    def mono(self) -> np.ndarray:
        if self._mono is None:
            self._mono = self.samples.mean(axis=0) if self.samples.shape[0] > 1 else self.samples[0]
        return self._mono

    @property
    def duration(self) -> float:
        return self.samples.shape[1] / self.sample_rate

    def is_patch(self, wid: int) -> bool:
        return wid in self.patches

    def source_audio(self, wid: int) -> np.ndarray:
        return self.patches.get(wid, self.samples)

    @property
    def first_original(self) -> int:
        return min(w for w in self.words if w not in self.patches)

    @property
    def last_original(self) -> int:
        return max(w for w in self.words if w not in self.patches)

    def gap_after(self, wid: int) -> float:
        w = self.words[wid]
        if wid in self.edges:
            return 0.0  # lo que sobra por ese lado es audio de la vecina, no una pausa
        if wid in self.patches:
            return max(0.0, self.patches[wid].shape[1] / self.sample_rate - w.end)
        nxt = self._next.get(wid)
        end = self.words[nxt].start if nxt is not None else self.duration
        return max(0.0, end - w.end) if (w.pause_after or nxt is None) else 0.0

    def gap_before(self, wid: int) -> float:
        w = self.words[wid]
        if wid in self.edges:
            return 0.0
        if wid in self.patches:
            return max(0.0, w.start)
        prv = self._prev.get(wid)
        start = self.words[prv].end if prv is not None else 0.0
        return max(0.0, w.start - start) if (w.pause_before or prv is None) else 0.0


@dataclass(frozen=True)
class JoinReport:
    after_word: int
    before_word: int
    position_s: float
    pause_s: float
    crossfade_ms: float
    level_jump_db: float | None
    click: bool
    continuous_cut: bool
    warnings: tuple[str, ...]


@dataclass
class RenderResult:
    samples: np.ndarray
    sample_rate: int
    word_times: list[tuple[int, float, float]]  # (id, inicio, fin) en el audio editado
    joins: list[JoinReport]
    segment_gains_db: list[float]

    @property
    def warnings(self) -> list[str]:
        return [w for j in self.joins for w in j.warnings]


# --------------------------------------------------------------------------- análisis de la fuente


def _active_level_db(feat: Features, t0: float, t1: float) -> float | None:
    a, b = feat.frame(t0), feat.frame(t1) + 1
    act = feat.active[a:b]
    if act.sum() < 10:  # < 50 ms de voz
        return None
    e = feat.energy_db[a:b][act]
    return float(10 * np.log10(np.mean(10 ** (e / 10))))


def _room_tone(samples: np.ndarray, feat: Features, words: dict[int, ZWord], max_s: float = 12.0) -> np.ndarray | None:
    """Recoge silencios limpios (sin respiraciones) para rellenar pausas."""
    sr = feat.sample_rate
    pieces = []
    total = 0
    for s0, s1 in feat.silences(0.25):
        breath = breath_region(feat, s0, s1)
        a, b = s0 + 0.03, s1 - 0.03
        if breath is not None:
            # se queda con la parte más larga sin respiración
            left, right = (a, breath[0] - 0.02), (breath[1] + 0.02, b)
            a, b = max((left, right), key=lambda r: r[1] - r[0])
        if b - a < 0.15:
            continue
        seg = samples[:, int(a * sr) : int(b * sr)]
        pieces.append(seg)
        total += seg.shape[1]
        if total >= max_s * sr:
            break
    if not pieces or total < 0.3 * sr:
        return None
    tone = np.concatenate(pieces, axis=1).astype(np.float32)
    if float(np.sqrt(np.mean(tone**2))) < 1e-6:  # silencio digital: no hay tono que imitar
        return None
    return tone


def build_context(samples: np.ndarray, sample_rate: int, words: list[ZWord],
                  features: Features | None = None) -> SourceContext:
    feat = features or compute_features(samples, sample_rate)
    by_id = {w.id: w for w in words}
    ordered = sorted(words, key=lambda w: w.id)
    nxt = {a.id: b.id for a, b in zip(ordered, ordered[1:], strict=False)}
    prv = {b: a for a, b in nxt.items()}

    sentence, clause, word = [], [], []
    for a, b in zip(ordered, ordered[1:], strict=False):
        if not a.pause_after:
            continue
        gap = b.start - a.end
        (sentence if a.ends_sentence else clause if a.ends_clause else word).append(gap)

    def med(v: list[float], default: float) -> float:
        return float(np.clip(np.median(v), 0.08, 1.5)) if v else default

    stats = {"sentence": med(sentence, 0.6), "clause": med(clause, 0.3), "word": med(word, 0.18)}

    # Frases: tramos entre pausas largas.
    phrase_of: dict[int, int] = {}
    phrase_bounds: dict[int, list[float]] = {}
    pid = 0
    for i, w in enumerate(ordered):
        if i and (w.start - ordered[i - 1].end) >= PHRASE_PAUSE_S:
            pid += 1
        phrase_of[w.id] = pid
        phrase_bounds.setdefault(pid, [w.start, w.end])[1] = w.end
    loud = {}
    for p, (t0, t1) in phrase_bounds.items():
        lv = _active_level_db(feat, t0, t1)
        if lv is not None:
            loud[p] = lv
    ctx = SourceContext(samples, sample_rate, feat, by_id, stats, phrase_of, loud,
                        _room_tone(samples, feat, by_id), nxt, prv)
    return ctx


# --------------------------------------------------------------------------- piezas y fundidos


def _equal_power(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t), np.sin(t)


def _keep_power(a: np.ndarray, b: np.ndarray, wa: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """``a·wa + b·wb`` con la energía constante, sea cual sea el parecido entre los dos."""
    num = np.sum(a * b, axis=1, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=1, keepdims=True) * np.sum(b * b, axis=1, keepdims=True)) + 1e-12
    rho = np.clip(num / den, 0.0, 1.0)
    norm = np.sqrt(wa**2 + wb**2 + 2.0 * rho * wa * wb)
    return (a * wa + b * wb) / norm


def _linked_fade(a: np.ndarray, b: np.ndarray, sr: int) -> np.ndarray:
    """Funde dos versiones del mismo sonido sin que baje ni suba la energía a mitad.

    Graves y medios van casi en fase y los agudos no: se funden por separado, cada uno según
    lo que se parecen de verdad.
    """
    n = a.shape[1]
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if n < 64:
        return a * (1 - t) + b * t
    from scipy.signal import butter, sosfiltfilt

    sos = butter(2, min(0.95, 3500.0 / (sr / 2)), output="sos")
    pad = min(n - 1, 45)
    la = sosfiltfilt(sos, a, axis=1, padlen=pad)
    lb = sosfiltfilt(sos, b, axis=1, padlen=pad)
    out = _keep_power(la, lb, 1 - t, t) + _keep_power(a - la, b - lb, 1 - t, t)
    return out.astype(np.float32)


def _synth_room_tone(ctx: SourceContext, n: int, rng: np.random.Generator) -> np.ndarray:
    ch = ctx.samples.shape[0]
    if n <= 0:
        return np.zeros((ch, 0), dtype=np.float32)
    tone = ctx.room_tone
    if tone is None:
        return np.zeros((ch, n), dtype=np.float32)
    sr = ctx.sample_rate
    xf = int(0.06 * sr)
    out = np.zeros((ch, n + xf), dtype=np.float32)
    pos = 0
    last = -1
    while pos < n:
        g = int(rng.uniform(0.3, 0.8) * sr)
        g = min(g, tone.shape[1])
        start = int(rng.integers(0, max(1, tone.shape[1] - g)))
        if start == last and tone.shape[1] > g * 2:
            start = (start + g) % (tone.shape[1] - g)
        last = start
        grain = tone[:, start : start + g].copy()
        k = min(xf, grain.shape[1] // 2, pos)
        if k > 0:
            fo, fi = _equal_power(k)
            out[:, pos - k : pos] = out[:, pos - k : pos] * fo + grain[:, :k] * fi
            grain = grain[:, k:]
        m = min(grain.shape[1], out.shape[1] - pos)
        out[:, pos : pos + m] = grain[:, :m]
        pos += m
    return out[:, :n]


def _edge_is_speech(ctx: SourceContext, t: float, wid: int | None = None) -> bool:
    if wid is not None and ctx.is_patch(wid):
        return False
    f = ctx.features.frame(t)
    lo, hi = max(0, f - 2), min(ctx.features.frames, f + 3)
    return bool(ctx.features.active[lo:hi].any())


@dataclass
class _Piece:
    audio: np.ndarray
    fade: int  # muestras de fundido con la pieza anterior
    gain_db: float
    words: list[tuple[int, float, float]] = field(default_factory=list)  # (id, ini, fin) relativos
    src_end: int = -1  # fin en el original (solo tramos de palabras)
    linked: bool = False  # el fundido une el mismo sonido (fragmento con extremos del original)


# --------------------------------------------------------------------------- render


def _pause_seconds(ctx: SourceContext, a: ZWord, b: ZWord, setting: JoinSetting, settings: EditSettings) -> float:
    original = ctx.gap_after(a.id) or ctx.gap_before(b.id)
    mode = setting.mode
    if settings.mode == EditMode.PRECISE and mode == PauseMode.ADAPT:
        mode = PauseMode.KEEP
    if mode == PauseMode.CLOSE:
        return 0.0
    if mode == PauseMode.KEEP:
        return original
    if mode == PauseMode.REDUCE:
        return min(original, max(0.15, original * 0.5))
    if mode == PauseMode.CUSTOM:
        return max(0.0, float(setting.seconds or 0.0))
    # ADAPT: la pausa que este hablante hace en ese contexto.
    if a.ends_sentence:
        target = ctx.pause_stats["sentence"]
    elif a.ends_clause:
        target = ctx.pause_stats["clause"]
    elif ctx.gap_after(a.id) == 0 and ctx.gap_before(b.id) == 0:
        target = 0.0  # se unen dos tramos de habla continua
    else:
        target = min(ctx.pause_stats["word"], original) if original else ctx.pause_stats["word"]
    return float(original + settings.timing_strength * (target - original))


def _segment_gain(ctx: SourceContext, word_ids: tuple[int, ...], target: float | None, settings: EditSettings) -> float:
    if not settings.leveling or settings.mode == EditMode.PRECISE or target is None:
        return 0.0
    phrases = {ctx.phrase_of[w] for w in word_ids if w in ctx.phrase_of}
    levels = [ctx.phrase_loudness[p] for p in phrases if p in ctx.phrase_loudness]
    if not levels:
        return 0.0
    diff = target - float(np.mean(levels))
    if abs(diff) < LEVEL_DEADBAND_DB:
        return 0.0
    diff = float(np.clip(diff, -LEVEL_MAX_DB, LEVEL_MAX_BOOST_DB))
    return diff - math.copysign(LEVEL_DEADBAND_DB / 2, diff)


def render(ctx: SourceContext, state: EditState, settings: EditSettings, *, seed: int = 7) -> RenderResult:
    sr = ctx.sample_rate
    src = ctx.samples
    ch = src.shape[0]
    rng = np.random.default_rng(seed)
    segs = segments_of(state)
    if not segs:
        return RenderResult(np.zeros((ch, 0), dtype=np.float32), sr, [], [], [])

    pro = settings.mode == EditMode.PROFESSIONAL
    precise = settings.mode == EditMode.PRECISE
    loud_values = list(ctx.phrase_loudness.values())
    target = float(np.median(loud_values)) if loud_values else None
    gains = [_segment_gain(ctx, s.word_ids, target, settings) for s in segs]

    def clamp_t(t: float, audio: np.ndarray | None = None) -> int:
        return int(np.clip(round(t * sr), 0, (src if audio is None else audio).shape[1]))

    def linked_in(k: int) -> PatchEdges | None:
        """Extremo izquierdo del tramo ``k`` unido a la vecina original prevista."""
        wid = segs[k].word_ids[0]
        e = ctx.edges.get(wid)
        if e is None or k == 0 or e.lead <= 0:
            return None
        prev = segs[k - 1].word_ids[-1]
        mode = state.joins.get((prev, wid), JoinSetting(settings.default_pause)).mode
        return e if prev == e.left_id and not ctx.is_patch(prev) and mode == PauseMode.KEEP else None

    def linked_out(k: int) -> PatchEdges | None:
        wid = segs[k].word_ids[-1]
        e = ctx.edges.get(wid)
        if e is None or k + 1 >= len(segs) or e.tail <= 0:
            return None
        nxt = segs[k + 1].word_ids[0]
        mode = state.joins.get((wid, nxt), JoinSetting(settings.default_pause)).mode
        return e if nxt == e.right_id and not ctx.is_patch(nxt) and mode == PauseMode.KEEP else None

    src_mono = ctx.mono
    pieces: list[_Piece] = []
    joins_meta: list[tuple[int, int, float, float, bool, int]] = []  # (a, b, pausa, xf_ms, continuo, nº pieza)

    for k, seg in enumerate(segs):
        first, last = ctx.words[seg.word_ids[0]], ctx.words[seg.word_ids[-1]]
        seg_src = ctx.source_audio(first.id)
        pre = 0.0 if first.continuous_start else min(PRE_MARGIN_S, ctx.gap_before(first.id) / 2)
        post = 0.0 if last.continuous_end else min(POST_MARGIN_S, ctx.gap_after(last.id) / 2)
        if k == 0:  # el primer tramo conserva lo que hubiera antes (respiración inicial incluida)
            pre = min(ctx.gap_before(first.id), 0.6) if first.id == ctx.first_original else pre
        if k == len(segs) - 1:
            post = min(ctx.gap_after(last.id), 1.0) if last.id == ctx.last_original else max(post, 0.0)
        a0, a1 = clamp_t(first.start - pre, seg_src), clamp_t(last.end + post, seg_src)
        # Cortes dentro de habla: en un cruce por cero (±3 ms) para que el fundido corto no chasquee.
        if first.continuous_start and k > 0 and not ctx.is_patch(first.id):
            a0 = zero_crossing_near(src_mono, a0, int(0.003 * sr))
        if last.continuous_end and k < len(segs) - 1 and not ctx.is_patch(last.id):
            a1 = zero_crossing_near(src_mono, a1, int(0.003 * sr))
        t0 = first.start - pre  # tiempo (en su audio) en que empieza el tramo
        link_prev = linked_out(k - 1) if k > 0 else None  # la anterior es un fragmento que acaba en esta
        link_self = linked_in(k)  # este es un fragmento que empieza en la anterior
        if link_self is not None:
            a0, t0 = 0, 0.0
        if linked_out(k) is not None:
            a1 = seg_src.shape[1]
        if link_prev is not None:
            a0, t0 = clamp_t(link_prev.right_src_start, seg_src), link_prev.right_src_start
        link_next = linked_in(k + 1) if k + 1 < len(segs) else None
        if link_next is not None:
            a1 = clamp_t(link_next.left_src_end, seg_src)
        seg_words = [(w, ctx.words[w].start - t0, ctx.words[w].end - t0) for w in seg.word_ids]
        link = link_self or link_prev

        if link is not None:
            # Fragmento nuevo: el fundido va dentro del sonido que comparten (ver PatchEdges).
            prev_id = segs[k - 1].word_ids[-1]
            seg_fade = int(round((link.lead if link is link_self else link.tail) * sr))
            joins_meta.append((prev_id, first.id, 0.0, seg_fade / sr * 1000, False, len(pieces)))
        elif k > 0:
            prev_seg = segs[k - 1]
            a = ctx.words[prev_seg.word_ids[-1]]
            b = first
            setting = state.joins.get((a.id, b.id), JoinSetting(settings.default_pause))
            pause = max(0.0, _pause_seconds(ctx, a, b, setting, settings))
            prev_post = 0.0 if a.continuous_end else min(POST_MARGIN_S, ctx.gap_after(a.id) / 2)
            tail_avail = max(0.0, ctx.gap_after(a.id) - prev_post)
            head_avail = max(0.0, ctx.gap_before(b.id) - pre)
            continuous = pause == 0.0 and (
                a.continuous_end or b.continuous_start or _edge_is_speech(ctx, a.end + prev_post, a.id)
                or _edge_is_speech(ctx, b.start - pre, b.id)
            )
            # Reparto de la pausa entre audio real (cola de A, cabeza de B) y tono de sala.
            want_breath = settings.keep_breaths and not precise
            breath = (breath_region(ctx.features, b.start - ctx.gap_before(b.id), b.start)
                      if want_breath and not ctx.is_patch(b.id) else None)
            breath_len = (b.start - breath[0]) if breath else 0.0
            pause_body = max(0.0, pause - pre - prev_post)  # los márgenes ya cuentan como pausa
            t_head = min(head_avail, max(breath_len if breath_len <= pause_body + 0.05 else 0.0, pause_body * 0.5))
            t_tail_min = min(tail_avail, 0.25) if pro else 0.0
            t_tail = min(tail_avail, max(pause_body - t_head, t_tail_min if pause_body > 0 else 0.0))
            if t_tail + t_head > pause_body:  # la cola mínima no puede alargar la pausa pedida
                t_head = max(0.0, pause_body - t_tail)
            if t_tail + t_head < pause_body:
                t_head = min(head_avail, pause_body - t_tail)
            fill = max(0.0, pause_body - t_tail - t_head)
            if precise or not settings.room_tone:
                fill_audio = np.zeros((ch, int(fill * sr)), dtype=np.float32)
            else:
                fill_audio = _synth_room_tone(ctx, int(round(fill * sr)), rng)

            # Fundidos: material de pausa → largo; habla continua → corto.
            if continuous:
                xf_s = 0.006 if precise else 0.008
            elif precise:
                xf_s = 0.01
            else:
                xf_s = 0.04 * settings.crossfade_scale
            xf = max(16, int(xf_s * sr))

            g_prev, g_next = gains[k - 1], gains[k]
            g_fill = (g_prev + g_next) / 2
            # La cola de A sigue a su tramo (contigua, sin fundido); luego tono de sala; luego cabeza de B.
            if t_tail > 0:
                tail0 = pieces[-1].src_end
                a_src = ctx.source_audio(a.id)
                piece = a_src[:, tail0 : clamp_t(tail0 / sr + t_tail, a_src)].astype(np.float32)
                pieces.append(_Piece(piece, 0, g_prev))
            if fill_audio.shape[1] > 0:
                pieces.append(_Piece(fill_audio, min(xf, fill_audio.shape[1] // 2), g_fill))
            joins_meta.append((a.id, b.id, pause, xf_s * 1000, continuous, len(pieces)))
            if t_head > 0:
                h0 = clamp_t(b.start - pre - t_head, seg_src)
                head = seg_src[:, h0:a0].astype(np.float32)
                pieces.append(_Piece(head, min(xf, head.shape[1] // 2), g_next))
                seg_fade = 0
            else:
                seg_fade = xf
        else:
            seg_fade = 0
        body = seg_src[:, a0:a1].astype(np.float32)
        fade = min(seg_fade, body.shape[1] - 1 if link is not None else body.shape[1] // 2,
                   pieces[-1].audio.shape[1] if pieces else 0)
        pieces.append(_Piece(body, max(0, fade), gains[k], seg_words, a1, linked=link is not None))

    # Ensamblado con fundidos y ganancias (las ganancias se rampan dentro de los fundidos).
    total = sum(p.audio.shape[1] - p.fade for p in pieces)
    out = np.zeros((ch, max(0, total)), dtype=np.float32)
    pos = 0
    starts: list[int] = []
    word_times: list[tuple[int, float, float]] = []
    for p in pieces:
        n = p.audio.shape[1]
        start = pos - p.fade
        starts.append(start)
        audio = p.audio
        g = np.float32(10 ** (p.gain_db / 20))
        if p.fade > 0 and p.linked:
            out[:, start:pos] = _linked_fade(out[:, start:pos], audio[:, : p.fade] * g, sr)
            out[:, pos : start + n] = audio[:, p.fade :] * g
        elif p.fade > 0:
            fo, fi = _equal_power(p.fade)
            out[:, start:pos] *= fo
            out[:, start:pos] += audio[:, : p.fade] * fi * g
            out[:, pos : start + n] = audio[:, p.fade :] * g
        else:
            out[:, start : start + n] = audio * g
        for wid, t0, t1 in p.words:
            word_times.append((wid, (start + t0 * sr) / sr, (start + t1 * sr) / sr))
        pos = start + n

    if not np.all(np.isfinite(out)):  # nunca debe llegar audio no válido al reproductor ni al archivo
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.995:
        from engine.audio_types import AudioBuffer
        from engine.dsp.safety_limiter import apply_safety_limiter

        out = apply_safety_limiter(AudioBuffer(samples=out, sample_rate=sr), ceiling_db=-0.3).samples

    reports = _validate(ctx, out, sr, joins_meta, starts, pieces)
    return RenderResult(out, sr, word_times, reports, gains)


# --------------------------------------------------------------------------- validación


def _speech_level(x: np.ndarray, sr: int, a: int, b: int) -> float | None:
    a, b = max(0, a), min(x.shape[1], b)
    if b - a < int(0.05 * sr):
        return None
    hop = int(HOP_S * sr)
    m = x[:, a:b].mean(axis=0)
    n = m.shape[0] // hop
    if n < 4:
        return None
    e = 10 * np.log10(np.mean(m[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    top = e[e > np.percentile(e, 60)]
    return float(10 * np.log10(np.mean(10 ** (top / 10)))) if top.size else None


def _source_level(ctx: SourceContext, t0: float, t1: float) -> float | None:
    sr = ctx.sample_rate
    return _speech_level(ctx.samples, sr, int(t0 * sr), int(t1 * sr))


def _validate(ctx: SourceContext, out: np.ndarray, sr: int, joins_meta, starts: list[int],  # noqa: ANN001
              pieces: list[_Piece]) -> list[JoinReport]:
    """Comprueba cada unión.

    Salto de nivel: se compara con lo que pasaba en el original. Tras la
    palabra A, el hablante seguía con cierto nivel; si lo que ahora sigue a A
    suena más de 3 dB distinto de eso, se avisa (los finales de frase caen de
    forma natural y eso no cuenta como salto).
    """
    reports = []
    # Clic = energía de alta frecuencia (2.ª diferencia) en la unión muy por encima de su entorno.
    # Calibrado con habla real: en puntos naturales el cociente tiene p99 ≈ 2,7.
    hp = np.abs(np.diff(out.mean(axis=0), 2)) if out.shape[1] > 2 else np.zeros(0)
    win = 0.4
    for a_id, b_id, pause, xf_ms, continuous, piece_idx in joins_meta:
        at = starts[piece_idx] if piece_idx < len(starts) else out.shape[1]
        body_idx = next((i for i in range(piece_idx, len(pieces)) if pieces[i].words), None)
        prev_idx = next((i for i in range(piece_idx - 1, -1, -1) if pieces[i].words), None)
        jump = None
        linked = piece_idx < len(pieces) and pieces[piece_idx].linked
        if body_idx is not None and prev_idx is not None and not linked:
            b_out = (starts[body_idx] + pieces[body_idx].words[0][1] * sr) / sr
            a_out = (starts[prev_idx] + pieces[prev_idx].words[-1][2] * sr) / sr
            before = _speech_level(out, sr, int((a_out - win) * sr), int(a_out * sr))
            after = _speech_level(out, sr, int(b_out * sr), int((b_out + win) * sr))
            a_word = ctx.words[a_id]
            nxt = ctx._next.get(a_id)  # noqa: SLF001
            if before is not None and after is not None:
                # Lo natural: lo que seguía a A en el original, o lo que precedía a B.
                b_word = ctx.words[b_id]
                prv = ctx._prev.get(b_id)  # noqa: SLF001
                natural = []
                if nxt is not None:
                    lv0 = _source_level(ctx, a_word.end - win, a_word.end)
                    lv1 = _source_level(ctx, ctx.words[nxt].start, ctx.words[nxt].start + win)
                    if lv0 is not None and lv1 is not None:
                        natural.append(lv1 - lv0)
                if prv is not None:
                    lv0 = _source_level(ctx, ctx.words[prv].end - win, ctx.words[prv].end)
                    lv1 = _source_level(ctx, b_word.start, b_word.start + win)
                    if lv0 is not None and lv1 is not None:
                        natural.append(lv1 - lv0)
                actual = after - before
                lo, hi = (min(natural), max(natural)) if natural else (0.0, 0.0)
                jump = actual - float(np.clip(actual, lo, hi))
        r, w, g = int(0.001 * sr), int(0.05 * sr), int(0.005 * sr)
        fade = pieces[piece_idx].fade if piece_idx < len(pieces) else 0
        local = hp[max(0, at - r) : at + fade + r]
        ref = np.concatenate([hp[max(0, at - w) : max(0, at - g)], hp[at + fade + g : at + fade + w]])
        # En una unión enlazada el fundido une el mismo sonido: lo que haya ahí (p. ej. una «t») es suyo.
        click = bool(not linked and local.size and ref.size
                     and local.max() > 3.0 * (np.percentile(ref, 99) + 1e-9) and local.max() > 0.005)
        warnings = []
        when = f"{at / sr:.1f}".replace(".", decimal_mark())
        if jump is not None and abs(jump) > JUMP_WARN_DB:
            warnings.append(tr("Salto de nivel de {0:+.1f} dB en la unión a {1} s.").format(jump, when).replace(".", decimal_mark(), 1))
        if click:
            warnings.append(tr("Posible clic en la unión a {0} s.").format(when))
        if continuous:
            warnings.append(tr("Corte dentro de habla continua a {0} s: revísalo.").format(when))
        reports.append(JoinReport(a_id, b_id, at / sr, pause, xf_ms, jump, click, continuous, tuple(warnings)))
    return reports
