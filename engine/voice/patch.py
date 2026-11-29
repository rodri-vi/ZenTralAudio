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


def integrate(patch: np.ndarray, context: np.ndarray, sr: int, *, kind: str,
              room_tone: np.ndarray | None, rng: np.random.Generator | None = None) -> tuple[np.ndarray, PatchReport]:
    """Iguala ``patch`` (mismos canales y frecuencia que ``context``) al audio original de alrededor."""
    from engine.dsp.voice_match import apply_tonal_match, room_match_mix, voice_profile

    rep = PatchReport()
    x = trim_to_voice(patch, sr)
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
            reasons.append("límites limpios")
        final_here = last.text.strip().endswith((".", "?", "!"))
        if final_here == sentence_final:
            score += 0.3
            reasons.append("misma posición en la frase")
        else:
            reasons.append("entonación posiblemente distinta (posición en la frase)")
        if context_level_db is not None and features is not None:
            a, b = features.frame(first.start), features.frame(last.end) + 1
            act = features.active[a:b]
            if act.any():
                lv = float(10 * np.log10(np.mean(10 ** (features.energy_db[a:b][act] / 10))))
                diff = abs(lv - context_level_db)
                score -= min(0.5, diff / 12.0)
                reasons.append(f"nivel a {diff:.0f} dB del destino".replace(".", ","))
        out.append(ReuseCandidate(ids, first.start, last.end, round(score, 3), tuple(reasons)))
    out.sort(key=lambda c: -c.score)
    return out[:limit]


def context_window(samples: np.ndarray, sr: int, t0: float, t1: float, seconds: float = CONTEXT_S) -> np.ndarray:
    a = max(0, int((t0 - seconds) * sr))
    b = min(samples.shape[1], int((t1 + seconds) * sr))
    return samples[:, a:b]
