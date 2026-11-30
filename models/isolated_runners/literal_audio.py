"""Señal para la transcripción literal: energía, bloques cortados en pausas, tramos con voz y sonidos sostenidos.

NumPy puro (16 kHz, mono). Se ejecuta dentro del worker y se prueba fuera de él.
"""

from __future__ import annotations

import numpy as np

SR = 16000
HOP = 160  # 10 ms
HOP_S = HOP / SR
MAX_BLOCK_S = 18.0
MIN_BLOCK_S = 5.0


def energy_db(x: np.ndarray) -> np.ndarray:
    """Energía cada 10 ms con ventana de 25 ms."""
    if x.shape[0] == 0:
        return np.zeros(0)
    c = np.cumsum(np.r_[0.0, np.asarray(x, dtype=np.float64) ** 2])
    n = max(1, x.shape[0] // HOP)
    mid = np.arange(n) * HOP + HOP // 2
    a, b = np.clip(mid - 200, 0, x.shape[0]), np.clip(mid + 200, 0, x.shape[0])
    return 10.0 * np.log10((c[b] - c[a]) / np.maximum(1, b - a) + 1e-12)


def speech_threshold(db: np.ndarray) -> float:
    """Nivel por encima del cual hay voz: entre el fondo y la voz de esta grabación."""
    if db.size == 0:
        return -50.0
    floor, speech = float(np.percentile(db, 8)), float(np.percentile(db, 95))
    span = max(6.0, speech - floor)
    # Sin pausas (o con mucho ruido) el «fondo» es la propia voz: el umbral nunca se le acerca.
    return min(max(floor + 0.33 * span, speech - 32.0), speech - 9.0)


def blocks(db: np.ndarray, duration: float, *, max_s: float = MAX_BLOCK_S, min_s: float = MIN_BLOCK_S) -> list[tuple[float, float]]:
    """Bloques de hasta ``max_s`` cortados en la pausa más larga: suele ser el final de una frase.

    Cortar en la primera pausa corta partiría justo por un atasco, que es donde más falta hace el contexto.
    """
    cuts, pos, w = [0.0], 0.0, 12
    on = np.r_[False, db <= speech_threshold(db), False].astype(np.int8)
    edges = np.flatnonzero(np.diff(on))
    silences = [((a + b) * 0.5 * HOP_S, (b - a) * HOP_S) for a, b in zip(edges[0::2], edges[1::2], strict=True)]
    pad = np.pad(db, (w, w), mode="edge") if db.size else db
    while duration - pos > max_s and db.size:
        here = [(mid, length) for mid, length in silences if pos + min_s <= mid <= pos + max_s and length >= 0.2]
        if here:
            pos = max(here, key=lambda s: min(s[1], 1.5) + 0.15 * (s[0] - pos) / max_s)[0]
        else:  # sin pausas: donde menos se oiga
            a, b = int((pos + min_s) / HOP_S), min(db.size, int((pos + max_s) / HOP_S))
            if b - a < 10:
                break
            quiet = np.lib.stride_tricks.sliding_window_view(pad[a : b + 2 * w], 2 * w + 1).max(axis=1)[: b - a]
            pos = float((a + int(np.argmin(quiet - 6.0 * np.arange(b - a) / (b - a)))) * HOP_S)
        cuts.append(pos)
    cuts.append(duration)
    return [(a, b) for a, b in zip(cuts, cuts[1:], strict=False) if b - a > 0.05]


def islands(db: np.ndarray, threshold: float, *, join_s: float = 0.05, min_s: float = 0.06) -> list[tuple[float, float]]:
    """Tramos con voz (s), uniendo huecos menores que ``join_s``."""
    on = np.r_[False, db > threshold, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(on))
    out: list[list[float]] = []
    for a, b in zip(edges[0::2], edges[1::2], strict=True):
        if out and (a * HOP_S - out[-1][1]) < join_s:
            out[-1][1] = b * HOP_S
        else:
            out.append([a * HOP_S, b * HOP_S])
    return [(a, b) for a, b in out if b - a >= min_s]


def voiced_frames(x: np.ndarray) -> np.ndarray:
    """Cada 10 ms, ¿hay periodicidad de voz (70–400 Hz)? Una respiración o un golpe, no."""
    win, hop = 640, HOP
    n = max(0, (x.shape[0] - win) // hop + 1)
    out = np.zeros(n, dtype=bool)
    window = np.hanning(win)
    for k in range(n):
        w = x[k * hop : k * hop + win].astype(np.float64)
        w = w - w.mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(w * window, 2048)) ** 2)
        if ac[0] > 1e-9:
            out[k] = ac[40:229].max() / ac[0] > 0.45
    return out


def voiced_fraction(x: np.ndarray) -> float:
    v = voiced_frames(x)
    return float(v.mean()) if v.size else 0.0


def voiced_seconds(x: np.ndarray) -> float:
    v = voiced_frames(x)
    return float(v.sum() * HOP_S + (0.03 if v.any() else 0.0))


def steady_core(x: np.ndarray, *, min_s: float = 0.2, limit_db: float = 6.0) -> tuple[float, float] | None:
    """Tramo con voz más largo si suena siempre igual (un «eeeh» o un «mmm»): ``(inicio, fin)`` en segundos."""
    v = np.r_[False, voiced_frames(x), False].astype(np.int8)
    edges = np.flatnonzero(np.diff(v))
    runs = [(a, b) for a, b in zip(edges[0::2], edges[1::2], strict=True)]
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    start, end = a * HOP_S, b * HOP_S + 0.03
    if end - start < min_s:
        return None
    env = envelope(x[int((start + 0.02) * SR) : int((end - 0.02) * SR)])
    if env.shape[0] < 4:
        return None
    dist = np.sqrt(np.mean((env - np.median(env, axis=0)) ** 2, axis=1))
    return (start, end) if np.percentile(dist, 80) <= limit_db else None


def envelope(x: np.ndarray, step: int = 320) -> np.ndarray:
    """Forma del espectro cada 20 ms (20 bandas hasta 4 kHz, sin nivel)."""
    win = 640
    n = (x.shape[0] - win) // step + 1
    if n <= 0:
        return np.zeros((0, 20))
    f = np.fft.rfftfreq(1024, 1 / SR)
    top = 2595 * np.log10(1 + 4000 / 700)
    edges = 700 * (10 ** (np.linspace(0, top, 22) / 2595) - 1)
    out = np.empty((n, 20))
    window = np.hanning(win)
    for k in range(n):
        s = np.abs(np.fft.rfft(x[k * step : k * step + win] * window, 1024)) ** 2
        out[k] = [10 * np.log10(s[(f >= edges[i]) & (f < edges[i + 2])].sum() + 1e-9) for i in range(20)]
    return out - out.mean(axis=1, keepdims=True)


def change_point(x: np.ndarray, *, limit_db: float = 8.0, hold: int = 6) -> float | None:
    """Segundos en que un sonido sostenido deja de ser el del principio (y ya no vuelve). ``None``: no cambia."""
    env = envelope(x)
    if env.shape[0] < hold + 6:
        return None
    ref = env[1:5].mean(axis=0)
    dist = np.sqrt(np.mean((env - ref) ** 2, axis=1))
    dist = np.convolve(dist, np.ones(3) / 3, mode="same")
    for k in range(4, dist.size - hold + 1):
        if np.all(dist[k : k + hold] >= limit_db):
            return float(k * 320 / SR)
    return None
