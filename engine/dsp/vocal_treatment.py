"""Tratamiento vocal: presencia, claridad/aire, control dinámico de sibilancia y saturación suave."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from engine.audio_types import AudioBuffer
from engine.dsp.equalizer import (
    ZERO_PHASE_GAIN_FACTOR,
    _highshelf_sos,
    _peaking_sos,
    apply_sos_safe,
)


def apply_vocal_treatment(
    buffer: AudioBuffer,
    *,
    presence_db: float = 0.0,
    clarity_db: float = 0.0,
    deesser_amount: float = 0.0,
    saturation: float = 0.0,
) -> AudioBuffer:
    """Mejora inteligibilidad y presencia sin estridencia ni sibilancias agresivas."""
    sr = buffer.sample_rate
    x = buffer.samples.astype(np.float64, copy=True)

    # 1. Presencia (3.5 kHz) y claridad (9.5 kHz)
    sos_list: list[np.ndarray] = []
    if abs(presence_db) >= 0.05 and sr > 8000:
        sos_list.append(_peaking_sos(3500.0, presence_db * ZERO_PHASE_GAIN_FACTOR, 1.0, sr))
    if abs(clarity_db) >= 0.05 and sr > 22000:
        sos_list.append(_highshelf_sos(9500.0, clarity_db * ZERO_PHASE_GAIN_FACTOR, 0.707, sr))

    if sos_list:
        x = apply_sos_safe(x, np.vstack(sos_list), zero_phase=True).astype(np.float64)

    # 2. De-esser (5 kHz - 9.5 kHz)
    deess = max(0.0, min(1.0, float(deesser_amount)))
    if deess > 0.01 and sr >= 22050 and x.shape[1] >= 64:
        x = _deess(x, sr, deess)

    # 3. Saturación armónica suave opcional
    sat = max(0.0, min(1.0, float(saturation)))
    if sat > 0.01:
        x = _saturate(x, sr, 1.0 + sat * 2.5)

    return AudioBuffer(samples=x.astype(np.float32), sample_rate=sr)


def _speech_level(x: np.ndarray, sr: int) -> float:
    """Nivel eficaz de la voz, sin las pausas (la referencia para decidir qué es una «s» excesiva)."""
    hop = max(1, int(sr * 0.02))
    frames = x.shape[1] // hop
    if frames < 1:
        return float(np.sqrt(np.mean(np.square(x))))
    power = np.mean(np.square(x[:, : frames * hop]).reshape(x.shape[0], frames, hop), axis=(0, 2))
    loud = power > power.max() * 10 ** (-3.5)  # a menos de 35 dB del tramo más fuerte
    return float(math.sqrt(np.mean(power[loud]))) if loud.any() else 0.0


def _deess(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Baja las eses que sobresalen de la propia voz: actúa igual con una grabación floja que con una fuerte.

    La banda se separa con fase cero (lo que se resta es exactamente lo que se mide) y la ganancia ve venir la ese:
    como la grabación está en memoria, no hace falta reaccionar tarde.
    """
    high = min(0.94, 9500.0 / (sr * 0.5))
    low = 5000.0 / (sr * 0.5)
    if high <= low + 0.05:
        return x
    level = _speech_level(x, sr)
    if level <= 1e-6:
        return x
    sos = butter(2, [low, high], btype="bandpass", output="sos")
    size = max(3, int(sr * 0.003))
    threshold = level * 0.6 * (1.15 - 0.85 * amount)
    deepest = 10.0 ** (-(4.0 + 10.0 * amount) / 20.0)
    out = np.empty_like(x)
    for (start, end), (a, b) in _blocks(x.shape[1], int(sr * _BLOCK_S), int(sr * 0.1)):
        part = x[:, a:b]
        band = sosfiltfilt(sos, part, axis=1) if b - a > 64 else np.zeros_like(part)
        env = np.max(np.abs(band), axis=0)
        env = uniform_filter1d(maximum_filter1d(env, size=size), size=size)
        over = np.maximum(env / threshold - 1.0, 0.0)
        gain = np.maximum(1.0 / (1.0 + over * (1.8 * amount)), deepest)  # sin llegar a cecear
        out[:, start:end] = (part - band * (1.0 - gain)[np.newaxis, :])[:, start - a : end - a]
    return out


_BLOCK_S = 20.0


def _blocks(n: int, size: int, margin: int) -> Iterator[tuple[tuple[int, int], tuple[int, int]]]:
    """Trozos ``(inicio, fin)`` y lo que hay que leer para cada uno: una hora entera no cabe varias veces en memoria."""
    for start in range(0, n, size):
        end = min(n, start + size)
        yield (start, end), (max(0, start - margin), min(n, end + margin))


OVERSAMPLE = 4


def _resample(x: np.ndarray, up: int, down: int) -> np.ndarray:
    try:
        import soxr

        return np.asarray(soxr.resample(x.T, float(down), float(up), quality="HQ")).T
    except ImportError:
        return resample_poly(x, up, down, axis=1)


def _saturate(x: np.ndarray, sr: int, drive: float) -> np.ndarray:
    """Saturación suave con sobremuestreo, sin cambiar el volumen.

    A la frecuencia original los armónicos que no caben se doblan hacia abajo y suenan a chirrido; se calculan con
    sobremuestreo y se quitan los que no caben antes de volver.
    """
    out = np.empty_like(x)
    for (start, end), (a, b) in _blocks(x.shape[1], int(sr * _BLOCK_S), 2048):
        up = _resample(x[:, a:b], OVERSAMPLE, 1)
        np.tanh(up * drive, out=up)
        down = _resample(up, 1, OVERSAMPLE)
        if down.shape[1] < b - a:
            down = np.pad(down, ((0, 0), (0, b - a - down.shape[1])))
        out[:, start:end] = down[:, start - a : end - a]
    before, after = float(np.mean(np.square(x))), float(np.mean(np.square(out)))
    return out * math.sqrt(before / after) if after > 1e-12 else x
