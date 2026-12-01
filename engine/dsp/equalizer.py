"""Ecualización real con secciones de segundo orden (SOS) y fase cero controlada."""

from __future__ import annotations

import functools
import math

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from engine.audio_types import AudioBuffer


def _matched_sos(sample_rate: int, pole_freq: float, pole_q: float, match_freq: float,
                 mag_match: float, mag_nyquist: float) -> np.ndarray | None:
    """Biquad con los polos del filtro analógico y su misma ganancia en 0 Hz, ``match_freq`` y la mitad de la frecuencia.

    La transformación bilineal habitual aplasta los agudos: a 48 kHz una campana de 16 kHz se desvía más de 3 dB.
    Método de M. Vicanek, «Matched Second Order Digital Filters» (2016). ``None`` si no tiene solución.
    """
    wp = 2.0 * math.pi * pole_freq / sample_rate
    if not 0.0 < wp < math.pi * 0.98:
        return None
    damp = 1.0 / (2.0 * pole_q)
    root = math.sqrt(abs(1.0 - damp * damp)) * wp
    a1 = -2.0 * math.exp(-damp * wp) * (math.cos(root) if damp <= 1.0 else math.cosh(root))
    a2 = math.exp(-2.0 * damp * wp)
    p1 = math.sin(math.pi * match_freq / sample_rate) ** 2
    p0 = 1.0 - p1
    p2 = 4.0 * p0 * p1
    big_a0, big_a1, big_a2 = (1.0 + a1 + a2) ** 2, (1.0 - a1 + a2) ** 2, -4.0 * a2
    big_b0, big_b1 = big_a0, big_a1 * mag_nyquist**2
    big_b2 = (mag_match**2 * (big_a0 * p0 + big_a1 * p1 + big_a2 * p2) - big_b0 * p0 - big_b1 * p1) / p2
    w = 0.5 * (math.sqrt(big_b0) + math.sqrt(big_b1))
    disc = w * w + big_b2
    if disc < 0.0:
        return None
    b0 = 0.5 * (w + math.sqrt(disc))
    b1 = 0.5 * (math.sqrt(big_b0) - math.sqrt(big_b1))
    b2 = -big_b2 / (4.0 * b0) if b0 > 1e-12 else 0.0
    if b0 <= 1e-12 or abs(b2) >= b0 or abs(b1) >= b0 + b2:  # ceros fuera: no se podría invertir para los recortes
        return None
    return np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)


def _inverse(sos: np.ndarray) -> np.ndarray:
    b0, b1, b2, _one, a1, a2 = sos[0]
    return np.array([[1.0 / b0, a1 / b0, a2 / b0, 1.0, b1 / b0, b2 / b0]], dtype=np.float64)


@functools.lru_cache(maxsize=256)
def _peaking(freq: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    nyquist = sample_rate * 0.5
    f0 = max(20.0, min(nyquist * 0.92, freq))
    q = max(0.2, q)
    a = 10.0 ** (abs(gain_db) / 40.0)
    s = 1j * nyquist / f0
    at_nyquist = abs((s * s + s * a / q + 1.0) / (s * s + s / (a * q) + 1.0))
    sos = _matched_sos(sample_rate, f0, a * q, f0, a * a, at_nyquist)
    if sos is not None:
        return sos if gain_db >= 0 else _inverse(sos)
    a = 10.0 ** (gain_db / 40.0)  # RBJ
    w0 = 2.0 * math.pi * f0 / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha / a
    return np.array([[(1.0 + alpha * a) / a0, -2.0 * cos_w0 / a0, (1.0 - alpha * a) / a0, 1.0,
                      -2.0 * cos_w0 / a0, (1.0 - alpha / a) / a0]], dtype=np.float64)


def _peaking_sos(freq: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    """Campana paramétrica en formato SOS, fiel a la analógica hasta el final de los agudos."""
    return _peaking(float(freq), float(gain_db), float(q), int(sample_rate)).copy()


@functools.lru_cache(maxsize=256)
def _highshelf(freq: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    nyquist = sample_rate * 0.5
    f0 = max(200.0, min(nyquist * 0.92, freq))
    q = max(0.3, q)
    a = 10.0 ** (abs(gain_db) / 40.0)

    def analog(f: float) -> float:
        s = 1j * f / f0
        k = math.sqrt(a) / q * s
        return abs(a * (a * s * s + k + 1.0) / (s * s + k + a))

    sos = _matched_sos(sample_rate, f0 * math.sqrt(a), q, f0, analog(f0), analog(nyquist))
    if sos is not None:
        return sos if gain_db >= 0 else _inverse(sos)
    a = 10.0 ** (gain_db / 40.0)  # RBJ
    w0 = 2.0 * math.pi * f0 / sample_rate
    cos_w0 = math.cos(w0)
    k = 2.0 * math.sqrt(a) * math.sin(w0) / (2.0 * q)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + k
    return np.array([[a * ((a + 1.0) + (a - 1.0) * cos_w0 + k) / a0, -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0) / a0,
                      a * ((a + 1.0) + (a - 1.0) * cos_w0 - k) / a0, 1.0,
                      2.0 * ((a - 1.0) - (a + 1.0) * cos_w0) / a0, ((a + 1.0) - (a - 1.0) * cos_w0 - k) / a0]],
                    dtype=np.float64)


def _highshelf_sos(freq: float, gain_db: float, q: float, sample_rate: int) -> np.ndarray:
    """Shelf de agudos en formato SOS, fiel al analógico hasta el final de los agudos."""
    return _highshelf(float(freq), float(gain_db), float(q), int(sample_rate)).copy()


# Con fase cero (sosfiltfilt) cada filtro se aplica dos veces (ida y vuelta): la magnitud
# se eleva al cuadrado. Para que los dB y las frecuencias de corte signifiquen lo que dicen,
# los filtros pensados para fase cero se diseñan con la mitad de ganancia y con la
# frecuencia de corte compensada (−3 dB exactos en la frecuencia indicada).
ZERO_PHASE_GAIN_FACTOR = 0.5


@functools.lru_cache(maxsize=64)
def zero_phase_butter(order: int, freq: float, btype: str, sample_rate: int) -> np.ndarray:
    """Butterworth para fase cero con −3 dB en ``freq`` tras la ida y vuelta."""
    from scipy.signal import sosfreqz

    nyquist = sample_rate * 0.5
    k = (math.sqrt(2.0) - 1.0) ** (1.0 / (2 * order))  # analógico: (|H|²)² = ½ en freq
    fc = freq / k if btype == "lowpass" else freq * k
    # Ajuste fino digital (la transformación bilineal deforma los agudos): bisección sobre fc.
    lo, hi = (freq, nyquist * 0.98) if btype == "lowpass" else (10.0, freq)
    fc = min(max(fc, lo), hi)
    for _ in range(30):
        sos = butter(order, fc / nyquist, btype=btype, output="sos")
        mag2 = abs(sosfreqz(sos, worN=[freq], fs=sample_rate)[1][0]) ** 2
        if abs(mag2 - 1 / math.sqrt(2.0)) < 1e-4:
            break
        too_much = mag2 < 1 / math.sqrt(2.0)  # atenúa demasiado en freq
        if btype == "lowpass":
            lo, hi = (fc, hi) if too_much else (lo, fc)
        else:
            lo, hi = (lo, fc) if too_much else (fc, hi)
        fc = (lo + hi) / 2
    return butter(order, fc / nyquist, btype=btype, output="sos")


def apply_sos_safe(samples: np.ndarray, sos: np.ndarray, *, zero_phase: bool = True) -> np.ndarray:
    """Aplica filtro SOS evitando errores de padding en señales muy cortas."""
    n = samples.shape[1]
    min_padlen = 3 * (2 * sos.shape[0] + 1)
    if zero_phase and n > min_padlen + 4:
        return np.asarray(sosfiltfilt(sos, samples, axis=1), dtype=np.float32)
    return np.asarray(sosfilt(sos, samples, axis=1), dtype=np.float32)


def apply_equalizer(
    buffer: AudioBuffer,
    *,
    hp_freq: float = 80.0,
    lp_freq: float = 18000.0,
    mid_gain_db: float = 0.0,
    mid_freq: float = 2500.0,
    mid_q: float = 1.1,
    extra_bands: list[dict[str, float | bool]] | None = None,
) -> AudioBuffer:
    """Aplica paso alto, paso bajo y bandas paramétricas activas."""
    sr = buffer.sample_rate
    nyquist = sr * 0.5
    x = buffer.samples.astype(np.float64, copy=True)

    sos_sections: list[np.ndarray] = []

    if hp_freq > 22.0 and hp_freq < nyquist * 0.85:
        sos_sections.append(zero_phase_butter(2, hp_freq, "highpass", sr))

    if lp_freq < nyquist * 0.96 and lp_freq > max(150.0, hp_freq * 1.5):
        sos_sections.append(zero_phase_butter(2, lp_freq, "lowpass", sr))

    if abs(mid_gain_db) >= 0.05:
        sos_sections.append(_peaking_sos(mid_freq, mid_gain_db * ZERO_PHASE_GAIN_FACTOR, mid_q, sr))

    if extra_bands:
        for band in extra_bands:
            if not band.get("enabled", True):
                continue
            gain = float(band.get("gain_db", 0.0))
            if abs(gain) >= 0.05:
                sos_sections.append(
                    _peaking_sos(
                        float(band.get("freq", 1000.0)),
                        gain * ZERO_PHASE_GAIN_FACTOR,
                        float(band.get("q", 1.0)),
                        sr,
                    )
                )

    if not sos_sections:
        return buffer.copy()

    combined_sos = np.vstack(sos_sections)
    filtered = apply_sos_safe(x, combined_sos, zero_phase=True)
    return AudioBuffer(samples=filtered, sample_rate=sr)
