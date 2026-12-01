"""Voice Patch: integrar una corrección (regrabada, reutilizada o generada) en la grabación.

Una palabra pegada tal cual se nota: otro nivel, otro timbre, otra sala, sin
ruido de fondo. Aquí se iguala con el material original que la rodea:
1. recorte a la voz (sin silencios sobrantes, márgenes cortos);
2. nivel de voz igual al de la frase original (sonoridad de tramos activos);
3. timbre: FIR de fase lineal hacia la huella de la voz del entorno;
4. sala: si el original es más reverberante, se añade sala con el motor acústico;
5. ruido de fondo: si el fragmento es más limpio que el original, se le pone
   debajo el tono de sala de la propia grabación.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.i18n import decimal_mark, tr
from engine.audio_types import AudioBuffer

CONTEXT_S = 3.0


@dataclass
class PatchReport:
    gain_db: float = 0.0
    tonal_match: bool = False
    room_added: tuple[float, float] | None = None  # (decay_s, mezcla %)
    noise_added_db: float | None = None
    duration_s: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _speech_level_db(x: np.ndarray, sr: int) -> float | None:
    from engine.zenscript.analysis import compute_features

    if x.shape[1] < int(0.1 * sr):
        return None
    f = compute_features(x, sr)
    if f.active.sum() < 6:
        return None
    e = f.energy_db[f.active]
    return float(10 * np.log10(np.mean(10 ** (e / 10))))


def trim_to_voice(x: np.ndarray, sr: int, pre_s: float = 0.03, post_s: float = 0.08) -> np.ndarray:
    from engine.zenscript.analysis import compute_features

    f = compute_features(x, sr)
    idx = np.flatnonzero(f.active)
    if idx.size == 0:
        return x
    a = max(0, int((idx[0] * f.hop) - pre_s * sr))
    b = min(x.shape[1], int((idx[-1] + 1) * f.hop + post_s * sr))
    return x[:, a:b]


def conform(audio: np.ndarray, sr_in: int, channels: int, sr_out: int) -> np.ndarray:
    from engine.audio_resampler import resample_audio

    buf = AudioBuffer(samples=np.atleast_2d(audio).astype(np.float32), sample_rate=sr_in)
    if sr_in != sr_out:
        buf = resample_audio(buf, sr_out)
    x = buf.samples
    if x.shape[0] != channels:
        x = np.repeat(x.mean(axis=0, keepdims=True), channels, axis=0)
    return x.astype(np.float32)


def integrate(patch: np.ndarray, context: np.ndarray, sr: int, *, kind: str, room_tone: np.ndarray | None,
              rng: np.random.Generator | None = None, trim: bool = True) -> tuple[np.ndarray, PatchReport]:
    """Iguala ``patch`` (mismos canales y frecuencia que ``context``) al audio original de alrededor."""
    from engine.dsp.voice_match import apply_tonal_match, room_match_mix, voice_profile

    rep = PatchReport()
    x = trim_to_voice(patch, sr) if trim else patch
    # Timbre y sala solo si el fragmento NO sale de la propia grabación.
    if kind != "reused" and context.shape[1] > sr:
        profile = voice_profile(AudioBuffer(samples=context, sample_rate=sr))
        if x.shape[1] >= 4096:
            x = apply_tonal_match(AudioBuffer(samples=x, sample_rate=sr), profile, amount=0.7).samples
            rep.tonal_match = True
        room = room_match_mix(profile, AudioBuffer(samples=x, sample_rate=sr))
        if room is not None:
            from environments.acoustic_simulator import simulate_acoustic_space

            decay, mix = room
            x = simulate_acoustic_space(
                AudioBuffer(samples=np.pad(x, ((0, 0), (0, int(decay * sr * 0.5)))), sample_rate=sr),
                ir_buffer=None,
                acoustics={"room_size": 45.0, "reverb_mix": mix, "decay_s": decay, "predelay_ms": 8.0,
                           "damping": 45.0, "direct_level": 100.0, "reflected_level": 70.0,
                           "stereo_width": 100.0, "apparent_distance": 10.0, "pan": 0.0},
                cacheable=False,
            ).samples
            if x.shape[0] != context.shape[0]:
                x = np.repeat(x.mean(axis=0, keepdims=True), context.shape[0], axis=0)
            rep.room_added = (round(decay, 2), round(mix, 1))
    # Nivel de voz igual al de la frase original.
    target = _speech_level_db(context, sr)
    level = _speech_level_db(x, sr)
    if target is not None and level is not None:
        rep.gain_db = float(np.clip(target - level, -24.0, 24.0))
        x = x * np.float32(10 ** (rep.gain_db / 20))
    # Ruido de fondo: el fragmento no puede sonar más limpio que el resto.
    if room_tone is not None and kind != "reused":
        from engine.zenscript.analysis import compute_features

        floor_ctx = compute_features(context, sr).floor_db if context.shape[1] > sr // 2 else None
        floor_x = compute_features(x, sr).floor_db
        if floor_ctx is not None and floor_x < floor_ctx - 6.0:
            rng = rng or np.random.default_rng(3)
            n = x.shape[1]
            start = int(rng.integers(0, max(1, room_tone.shape[1] - n))) if room_tone.shape[1] > n else 0
            tone = np.resize(room_tone[:, start:start + n], (room_tone.shape[0], n)).astype(np.float32)
            if tone.shape[0] != x.shape[0]:
                tone = np.repeat(tone.mean(axis=0, keepdims=True), x.shape[0], axis=0)
            x = x + tone
            rep.noise_added_db = round(floor_ctx, 1)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.98:
        x = x * np.float32(0.98 / peak)
    rep.duration_s = x.shape[1] / sr
    return x.astype(np.float32), rep


# --------------------------------------------------------------------------- reutilizar palabras


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w\s']", "", text).strip()


@dataclass(frozen=True)
class ReuseCandidate:
    word_ids: tuple[int, ...]
    start: float
    end: float
    score: float
    reasons: tuple[str, ...]


def find_reuse_candidates(words: list[Any], target_text: str, *, exclude: set[int], context_level_db: float | None,
                          features: Any, sentence_final: bool, limit: int = 5) -> list[ReuseCandidate]:
    """Busca en la grabación la misma palabra o expresión dicha en otro momento.

    Puntúa: confianza de la transcripción, límites limpios (junto a pausas o
    alineados), nivel parecido al del punto de destino y posición en la frase
    (final de frase ↔ final de frase), porque la entonación cambia.
    """
    target = _norm(target_text).split()
    if not target:
        return []
    n = len(target)
    norms = [_norm(w.text) for w in words]
    out = []
    for i in range(len(words) - n + 1):
        ids = tuple(words[i + k].id for k in range(n))
        if any(wid in exclude for wid in ids) or norms[i:i + n] != target:
            continue
        first, last = words[i], words[i + n - 1]
        reasons = []
        conf = float(np.mean([words[i + k].confidence for k in range(n)]))
        score = conf
        clean = (first.pause_before or not first.continuous_start) and (last.pause_after or not last.continuous_end)
        if clean:
            score += 0.4
            reasons.append(tr("límites limpios"))
        final_here = last.text.strip().endswith((".", "?", "!"))
        if final_here == sentence_final:
            score += 0.3
            reasons.append(tr("misma posición en la frase"))
        else:
            reasons.append(tr("entonación posiblemente distinta (posición en la frase)"))
        if context_level_db is not None and features is not None:
            a, b = features.frame(first.start), features.frame(last.end) + 1
            act = features.active[a:b]
            if act.any():
                lv = float(10 * np.log10(np.mean(10 ** (features.energy_db[a:b][act] / 10))))
                diff = abs(lv - context_level_db)
                score -= min(0.5, diff / 12.0)
                reasons.append(tr("nivel a {0:.0f} dB del destino").format(diff).replace(".", decimal_mark()))
        out.append(ReuseCandidate(ids, first.start, last.end, round(score, 3), tuple(reasons)))
    out.sort(key=lambda c: -c.score)
    return out[:limit]


def context_window(samples: np.ndarray, sr: int, t0: float, t1: float, seconds: float = CONTEXT_S) -> np.ndarray:
    a = max(0, int((t0 - seconds) * sr))
    b = min(samples.shape[1], int((t1 + seconds) * sr))
    return samples[:, a:b]


VOWELS = set("aeiouy")


def shares_sound(left: str, right: str) -> bool:
    """¿La primera acaba como empieza la segunda (o en vocal y vocal)? Dichas seguidas, se funden."""
    a, b = _norm(left), _norm(right)
    b = b[1:] if b.startswith("h") and not b.startswith("hu") else b
    if not a or not b:
        return False
    return (a[-1] in VOWELS and b[0] in VOWELS) or a[-1] == b[0]


@dataclass(frozen=True)
class ReuseOption:
    """Una posibilidad: qué se reutiliza y qué posiciones del texto sustituye."""

    candidate: ReuseCandidate
    i0: int
    i1: int
    text: str
    with_words: tuple[str, ...] = ()  # vecinas incluidas porque iban enganchadas


def find_reuse_options(session: Any, order: list[int], i0: int, i1: int, text: str, *, sentence_final: bool,
                       level_db: float | None, limit: int = 6) -> list[ReuseOption]:
    """Candidatos para decir ``text`` en ``[i0, i1)``, también junto con la palabra vecina si iba enganchada.

    «la agua» dicho de corrido no se puede partir bien: si en otro sitio se dijo «la casa», encaja
    mejor reutilizar las dos palabras, ya unidas por el propio hablante.
    """
    from engine.voice.edges import is_linked

    ctx = session.context
    exclude = {w for w in order[i0:i1] if not ctx.is_patch(w)}
    variants: list[tuple[str, int, int, tuple[str, ...], float]] = [(text, i0, i1, (), 0.0)]
    left = order[i0 - 1] if i0 > 0 else None
    right = order[i1] if i1 < len(order) else None
    has_left = i1 > i0 and is_linked(ctx, left, order[i0])
    has_right = i1 > i0 and is_linked(ctx, order[i1 - 1], right)
    lt = session.text_of(left) if has_left else ""
    rt = session.text_of(right) if has_right else ""
    bonus_l = 0.5 if has_left and shares_sound(lt, session.text_of(order[i0])) else 0.1
    bonus_r = 0.5 if has_right and shares_sound(session.text_of(order[i1 - 1]), rt) else 0.1
    if has_left:
        variants.append((f"{lt} {text}", i0 - 1, i1, (lt,), bonus_l))
    if has_right:
        variants.append((f"{text} {rt}", i0, i1 + 1, (rt,), bonus_r))
    if has_left and has_right:
        variants.append((f"{lt} {text} {rt}", i0 - 1, i1 + 1, (lt, rt), bonus_l + bonus_r))
    out: list[tuple[float, ReuseOption]] = []
    for full, a, b, extra, bonus in variants:
        skip = exclude | {w for w in order[a:b] if not ctx.is_patch(w)}
        for c in find_reuse_candidates(session.words, full, exclude=skip, context_level_db=level_db,
                                       features=ctx.features, sentence_final=sentence_final, limit=limit):
            out.append((c.score + bonus, ReuseOption(c, a, b, full, extra)))
    out.sort(key=lambda x: -x[0])
    return [o for _, o in out[:limit]]
