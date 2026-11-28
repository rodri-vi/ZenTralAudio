"""Medición y normalización de sonoridad según ITU-R BS.1770-4 / EBU R128.

Los podcasts y plataformas de voz entregan a una sonoridad integrada fija
(−16 LUFS es el estándar habitual en Apple Podcasts y similares). Normalizar al
final de la cadena da un nivel consistente y evita que los modelos IA, que
devuelven la voz muy fuerte (−9 a −11 LUFS medidos), saturen el limitador.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from engine.audio_types import AudioBuffer


def _biquad_high_shelf(sr: int, f0: float = 1681.974450955533, gain_db: float = 3.999843853973347,
                       q: float = 0.7071752369554196) -> tuple[np.ndarray, np.ndarray]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    sqrt_a = math.sqrt(a)
    b = np.array([
        a * ((a + 1) + (a - 1) * cos_w0 + 2 * sqrt_a * alpha),
        -2 * a * ((a - 1) + (a + 1) * cos_w0),
        a * ((a + 1) + (a - 1) * cos_w0 - 2 * sqrt_a * alpha),
    ])
    den = np.array([
        (a + 1) - (a - 1) * cos_w0 + 2 * sqrt_a * alpha,
        2 * ((a - 1) - (a + 1) * cos_w0),
        (a + 1) - (a - 1) * cos_w0 - 2 * sqrt_a * alpha,
    ])
    return b / den[0], den / den[0]


def _biquad_high_pass(sr: int, f0: float = 38.13547087602444, q: float = 0.5003270373238773) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b = np.array([(1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2])
    den = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    return b / den[0], den / den[0]


def integrated_loudness(samples: np.ndarray, sample_rate: int) -> float:
    """Sonoridad integrada en LUFS (canales con peso 1, bloques de 400 ms al 75 %)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.shape[1] < int(0.4 * sample_rate):
        return float("-inf")
    b1, a1 = _biquad_high_shelf(sample_rate)
    b2, a2 = _biquad_high_pass(sample_rate)
    weighted = lfilter(b2, a2, lfilter(b1, a1, x, axis=1), axis=1)

    block = int(round(0.4 * sample_rate))
    hop = int(round(0.1 * sample_rate))
    count = 1 + (weighted.shape[1] - block) // hop
    squared = np.square(weighted)
    cumulative = np.concatenate([np.zeros((squared.shape[0], 1)), np.cumsum(squared, axis=1)], axis=1)
    starts = np.arange(count) * hop
    power = (cumulative[:, starts + block] - cumulative[:, starts]) / block  # (canales, bloques)
    block_power = power.sum(axis=0)
    with np.errstate(divide="ignore"):
        block_loudness = -0.691 + 10.0 * np.log10(block_power)

    gated = block_power[block_loudness > -70.0]
    if gated.size == 0:
        return float("-inf")
    relative_threshold = -0.691 + 10.0 * np.log10(gated.mean()) - 10.0
    final = block_power[(block_loudness > -70.0) & (block_loudness > relative_threshold)]
    if final.size == 0:
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(final.mean()))


def normalize_loudness(
    buffer: AudioBuffer,
    *,
    target_lufs: float = -16.0,
    max_gain_db: float = 24.0,
) -> AudioBuffer:
    """Aplica la ganancia que lleva la sonoridad integrada a ``target_lufs``.

    Los picos resultantes los controla después el limitador de seguridad.
    El silencio (o casi) se devuelve sin cambios.
    """
    measured = integrated_loudness(buffer.samples, buffer.sample_rate)
    if not math.isfinite(measured):
        return buffer.copy()
    gain_db = max(-max_gain_db, min(max_gain_db, float(target_lufs) - measured))
    gain = np.float32(10.0 ** (gain_db / 20.0))
    return AudioBuffer(samples=(buffer.samples * gain).astype(np.float32), sample_rate=buffer.sample_rate)
