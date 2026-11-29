"""Igualar voces: lleva una grabación al timbre, volumen y sala de una referencia.

La "huella" de una voz se mide solo en los tramos con habla:
- timbre: espectro medio por tercios de octava (50 Hz - 16 kHz), relativo a los medios;
- volumen: sonoridad integrada BS.1770 (LUFS);
- sala: tiempo de reverberación estimado a ciegas (aproximado).

La corrección de timbre es un FIR de fase lineal diseñado a partir de la
diferencia suavizada entre huellas, limitada a ±12 dB, para no "forzar" una voz
hacia otra con un micrófono muy distinto.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import firwin2, oaconvolve

from engine.audio_types import AudioBuffer
from engine.dsp.loudness import integrated_loudness

PROFILE_VERSION = 1
_MIN_HZ = 50.0
_MAX_HZ = 16000.0


def _band_centers() -> np.ndarray:
    centers = []
    f = _MIN_HZ
    while f <= _MAX_HZ * 1.001:
        centers.append(f)
        f *= 2 ** (1 / 3)
    return np.array(centers)


def tonal_curve(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """(centros, nivel dB relativo a 400-2500 Hz) del habla activa."""
    mono = samples.mean(axis=0) if samples.ndim == 2 else samples
    n_fft = 4096
    hop = n_fft // 2
    if mono.shape[0] < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.shape[0]))
    count = 1 + (mono.shape[0] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(count)[:, None]
    if count > 2000:
        idx = idx[np.linspace(0, count - 1, 2000).round().astype(int)]
    spec = np.abs(np.fft.rfft(mono[idx] * np.hanning(n_fft), axis=1)) ** 2
    energy = spec.sum(axis=1)
    active = spec[energy >= np.percentile(energy, 50)].mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    centers = _band_centers()
    centers = centers[centers < sample_rate / 2 * 0.9]
    levels = []
    for c in centers:
        band = (freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))
        levels.append(10 * np.log10(active[band].mean() + 1e-20) if band.any() else -120.0)
    levels = np.array(levels)
    ref = levels[(centers > 400) & (centers < 2500)].mean()
    return centers, levels - ref


def voice_profile(buffer: AudioBuffer, *, name: str = "") -> dict[str, Any]:
    """Huella serializable (JSON) de una grabación de referencia."""
    from engine.analysis.diagnostics import estimate_rt60

    centers, levels = tonal_curve(buffer.samples, buffer.sample_rate)
    rt60 = estimate_rt60(buffer.samples.mean(axis=0), buffer.sample_rate)
    lufs = integrated_loudness(buffer.samples, buffer.sample_rate)
    return {
        "version": PROFILE_VERSION,
        "name": name,
        "centers": [round(float(c), 2) for c in centers],
        "levels": [round(float(v), 2) for v in levels],
        "lufs": round(float(lufs), 2) if math.isfinite(lufs) else None,
        "rt60": round(float(rt60), 3) if math.isfinite(rt60) else None,
    }


def matching_gains(profile: dict[str, Any], buffer: AudioBuffer, *, amount: float = 1.0,
                   max_gain_db: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Ganancias por banda (dB) que acercan ``buffer`` al timbre de ``profile``."""
    centers, current = tonal_curve(buffer.samples, buffer.sample_rate)
    ref_centers = np.asarray(profile["centers"], dtype=float)
    ref_levels = np.asarray(profile["levels"], dtype=float)
    target = np.interp(centers, ref_centers, ref_levels, left=ref_levels[0], right=ref_levels[-1])
    diff = target - current
    # Suavizado (media móvil de 3 bandas = 1 octava) para no seguir picos de formantes.
    kernel = np.array([0.25, 0.5, 0.25])
    smooth = np.convolve(np.pad(diff, 1, mode="edge"), kernel, mode="valid")
    # Donde ninguna de las dos voces tiene energía real, no se inventa nada.
    silent = (current < -60.0) | (target < -60.0)
    smooth[silent] = 0.0
    return centers, np.clip(smooth * float(amount), -max_gain_db, max_gain_db)


def apply_tonal_match(buffer: AudioBuffer, profile: dict[str, Any], *, amount: float = 1.0) -> AudioBuffer:
    """Aplica el FIR de igualación (fase lineal, sin desplazamiento temporal)."""
    if buffer.num_samples < 4096 or amount <= 0.0:
        return buffer
    sr = buffer.sample_rate
    centers, gains_db = matching_gains(profile, buffer, amount=amount)
    nyq = sr / 2
    grid = np.concatenate([[0.0], centers, [nyq]])
    grid_gain = np.concatenate([[gains_db[0]], gains_db, [gains_db[-1]]])
    f = np.linspace(0, nyq, 2048)
    log_f = np.log2(np.maximum(f, 20.0))
    g = np.interp(log_f, np.log2(np.maximum(grid, 20.0)), grid_gain)
    taps = 4095
    fir = firwin2(taps, f / nyq, 10 ** (g / 20))
    delay = (taps - 1) // 2
    out = np.stack([
        oaconvolve(ch, fir)[delay : delay + buffer.num_samples] for ch in buffer.samples
    ]).astype(np.float32)
    return AudioBuffer(samples=out, sample_rate=sr)


def room_match_mix(profile: dict[str, Any], buffer: AudioBuffer) -> tuple[float, float] | None:
    """(decay_s, reverb_mix %) para añadir sala si la referencia es más reverberante.

    Aproximado: solo añade sala, nunca la quita (para eso están los modelos IA).
    """
    from engine.analysis.diagnostics import estimate_rt60

    ref_rt = profile.get("rt60")
    if not ref_rt:
        return None
    current = estimate_rt60(buffer.samples.mean(axis=0), buffer.sample_rate)
    if not math.isfinite(current):
        current = 0.1
    gap = float(ref_rt) - current
    if gap < 0.12:
        return None
    return float(ref_rt), float(np.clip(gap * 45.0, 6.0, 35.0))
