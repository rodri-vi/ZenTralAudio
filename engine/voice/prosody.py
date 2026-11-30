"""Medidas de la voz para comparar lo generado con lo real: tono, nivel y espectro por tramas de 10 ms."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from engine.voice.speaker import SR, fbank, to_mono16

HOP_S = 0.01
F0_MIN, F0_MAX = 65.0, 420.0
_WIN = int(0.04 * SR)
_HOP = int(HOP_S * SR)
_NFFT = 2048
_HIGHPASS = butter(2, 70.0 / (SR / 2), btype="high", output="sos")


def f0_track(mono16: np.ndarray, *, voicing: float = 0.45) -> np.ndarray:
    """Tono por trama (Hz; 0 = sin tono claro). Autocorrelación corregida por la ventana (Boersma)."""
    x = np.asarray(mono16, dtype=np.float64)
    if x.shape[0] < _WIN:
        return np.zeros(0)
    if x.shape[0] > 60:  # sin zumbidos de red ni retumbe, que se confunden con un tono grave
        x = sosfiltfilt(_HIGHPASS, x, padlen=min(x.shape[0] - 1, 30))
    frames = np.lib.stride_tricks.sliding_window_view(x, _WIN)[::_HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    frames = frames - frames.mean(axis=1, keepdims=True)
    w = np.hanning(_WIN)
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    spec = np.fft.rfft(frames * w, _NFFT, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, : hi + 2]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, _NFFT)) ** 2)[: hi + 2]
    r = (ac / (ac[:, :1] + 1e-12)) / (wac / wac[0])
    lags = np.arange(lo, hi + 1)
    # Pequeña preferencia por tonos agudos para no caer en la octava inferior.
    cand = r[:, lo : hi + 1] - 0.02 * np.log2(lags / lo)
    best = np.argmax(cand, axis=1)
    rows = np.arange(r.shape[0])
    strength = r[rows, lags[best]]
    k = lags[best]
    a, b, c = r[rows, k - 1], r[rows, k], r[rows, np.minimum(k + 1, hi + 1)]
    denom = a - 2 * b + c
    shift = np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.0)
    f0 = SR / (k + np.clip(shift, -0.5, 0.5))
    floor = np.percentile(rms, 95) * 10 ** (-28 / 20)
    f0 = np.where((strength > voicing) & (rms > floor), f0, 0.0)
    return _fix_octaves(f0)


def _fix_octaves(f0: np.ndarray) -> np.ndarray:
    """Corrige saltos de octava sueltos respecto a la mediana de la voz y quita tramas aisladas."""
    v = f0[f0 > 0]
    if v.size < 8:
        return f0
    med = float(np.median(v))
    out = f0.copy()
    for k in np.flatnonzero(f0 > 0):
        for cand in (out[k] * 2, out[k] / 2):
            if abs(np.log2(out[k] / med)) > 0.75 and abs(np.log2(cand / med)) < 0.5:
                out[k] = cand
                break
    voiced = out > 0
    lone = voiced & ~np.r_[False, voiced[:-1]] & ~np.r_[voiced[1:], False]
    far = voiced & (np.abs(np.log2(np.where(voiced, out, med) / med)) > 1.0)
    out[lone | far] = 0.0
    return out


def semitones(a: float, b: float) -> float:
    return float(12 * np.log2(max(a, 1e-6) / max(b, 1e-6)))


def level_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))


def active_level_db(x: np.ndarray, sr: int) -> float | None:
    """Nivel medio de la voz (solo las tramas que están a menos de 25 dB de las más fuertes)."""
    hop = max(1, int(HOP_S * sr))
    n = x.shape[0] // hop
    if n < 5:
        return None
    e = np.mean(np.asarray(x[: n * hop], dtype=np.float64).reshape(n, hop) ** 2, axis=1) + 1e-12
    top = np.percentile(e, 95)
    act = e[e > top * 10 ** (-25 / 10)]
    return float(10 * np.log10(act.mean())) if act.size >= 3 else None


def mel_db(mono16: np.ndarray, *, span_db: float = 45.0) -> np.ndarray:
    """Espectro en 80 bandas mel (dB) por trama de 10 ms, limitado a ``span_db`` bajo el máximo.

    El límite evita que la comparación la decida el fondo (una grabación con los silencios
    a cero daría diferencias enormes aunque la voz fuera idéntica).
    """
    m = fbank(mono16) * (10.0 / np.log(10.0))
    return np.maximum(m, float(m.max()) - span_db) if m.size else m


def active_region(mono16: np.ndarray, t0: float, t1: float, *, drop_db: float = 32.0) -> tuple[float, float]:
    """Recorta ``[t0, t1]`` a la parte con voz (energía a menos de ``drop_db`` del máximo)."""
    a, b = int(max(0.0, t0) * SR), int(max(t0, t1) * SR)
    seg = mono16[a:b]
    hop = int(0.005 * SR)
    n = seg.shape[0] // hop
    if n < 4:
        return t0, t1
    e = 10 * np.log10(np.mean(seg[: n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1) + 1e-12)
    idx = np.flatnonzero(e > e.max() - drop_db)
    if idx.size == 0:
        return t0, t1
    return t0 + idx[0] * 0.005, t0 + (idx[-1] + 1) * 0.005


def spectral_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distancia media (dB) entre dos grupos de tramas mel con el nivel global igualado."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    d = (ma - ma.mean()) - (mb - mb.mean())
    return float(np.sqrt(np.mean(d**2)))


def edge_f0(f0: np.ndarray, *, last: bool, span: int = 12) -> float | None:
    """Tono en un extremo: mediana de las tramas sonoras dentro de los últimos/primeros ``span``."""
    seg = f0[-span:] if last else f0[:span]
    v = seg[seg > 0]
    return float(np.median(v)) if v.size >= 3 else None


def mel_dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distorsión espectral media (dB) entre dos pronunciaciones, alineadas en el tiempo (DTW)."""
    if a.shape[0] < 2 or b.shape[0] < 2:
        return 0.0
    xa = a - a.mean()
    xb = b - b.mean()
    d = np.sqrt(np.maximum(0.0, ((xa[:, None, :] - xb[None, :, :]) ** 2).mean(axis=2)))
    n, m = d.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
            k = int(np.argmin(opts))
            acc[i, j] = opts[k] + d[i - 1, j - 1]
            steps[i, j] = (steps[i - 1, j - 1], steps[i - 1, j], steps[i, j - 1])[k] + 1
    return float(acc[n, m] / max(1.0, steps[n, m]))


__all__ = ["HOP_S", "SR", "active_level_db", "active_region", "edge_f0", "f0_track", "level_db", "mel_db", "mel_dtw_distance",
           "semitones", "spectral_distance", "to_mono16"]
