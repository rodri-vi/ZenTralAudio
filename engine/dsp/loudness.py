"""Medición y normalización de sonoridad según ITU-R BS.1770-4 / EBU R128.

Los podcasts y plataformas de voz entregan a una sonoridad integrada fija
(−16 LUFS es el estándar habitual en Apple Podcasts y similares). Normalizar al
final de la cadena da un nivel consistente y evita que los modelos IA, que
devuelven la voz muy fuerte (−9 a −11 LUFS medidos), saturen el limitador.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import sosfilt

from engine.audio_types import AudioBuffer


def _biquad_high_shelf(sr: int, f0: float = 1681.974450955533, gain_db: float = 3.999843853973347,
                       q: float = 0.7071752369554196) -> tuple[np.ndarray, np.ndarray]:
    """Primera etapa de la ponderación K (ITU-R BS.1770-4).

    Misma derivación que libebur128: a 48 kHz reproduce exactamente los
    coeficientes publicados en la norma y los extrapola a otras frecuencias. (La
    fórmula RBJ que se usaba antes daba otros coeficientes y medía ~0,25 dB de menos.)
    """
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    return b, a


def _biquad_high_pass(sr: int, f0: float = 38.13547087602444, q: float = 0.5003270373238773) -> tuple[np.ndarray, np.ndarray]:
    """Segunda etapa (filtro RLB): numerador [1, −2, 1] como en la norma."""
    k = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    return np.array([1.0, -2.0, 1.0]), a


def _k_weighting_sos(sample_rate: int) -> np.ndarray:
    b1, a1 = _biquad_high_shelf(sample_rate)
    b2, a2 = _biquad_high_pass(sample_rate)
    return np.array([np.concatenate([b1, a1]), np.concatenate([b2, a2])], dtype=np.float64)


def _hop_energies(samples: np.ndarray, sample_rate: int, hop: int) -> np.ndarray:
    """Energía ponderada K de cada tramo de ``hop`` muestras, por canal: (canales, tramos).

    Se filtra por trozos de ~60 s conservando el estado del filtro, de modo que la
    memoria no depende de la duración (antes, varias copias float64 completas: casi
    2 GB extra para 30 min en estéreo).
    """
    x = np.asarray(samples)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    sos = _k_weighting_sos(sample_rate)
    zi = np.zeros((sos.shape[0], x.shape[0], 2), dtype=np.float64)
    chunk = hop * max(1, int(round(60.0 * sample_rate / hop)))
    usable = (x.shape[1] // hop) * hop
    parts = []
    for start in range(0, usable, chunk):
        stop = min(usable, start + chunk)
        y, zi = sosfilt(sos, x[:, start:stop].astype(np.float64), axis=1, zi=zi)
        parts.append(np.square(y).reshape(x.shape[0], -1, hop).sum(axis=2))
    if not parts:
        return np.zeros((x.shape[0], 0))
    return np.concatenate(parts, axis=1)


def integrated_loudness(samples: np.ndarray, sample_rate: int) -> float:
    """Sonoridad integrada en LUFS (canales con peso 1, bloques de 400 ms al 75 %)."""
    x = np.asarray(samples)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.shape[1] < int(0.4 * sample_rate):
        return float("-inf")
    hop = max(1, int(round(0.1 * sample_rate)))
    energies = _hop_energies(x, sample_rate, hop)  # (canales, tramos de 100 ms)
    if energies.shape[1] < 4:
        return float("-inf")
    # Bloques de 400 ms = 4 tramos consecutivos de 100 ms (solapamiento del 75 %).
    cumulative = np.concatenate([np.zeros((energies.shape[0], 1)), np.cumsum(energies, axis=1)], axis=1)
    power = (cumulative[:, 4:] - cumulative[:, :-4]) / (4 * hop)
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
    return AudioBuffer(samples=np.multiply(buffer.samples, gain, dtype=np.float32), sample_rate=buffer.sample_rate)
