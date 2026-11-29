"""Análisis acústico para editar voz: actividad, pausas, respiraciones, límites y puntos de corte.

Todo trabaja con tramas de 5 ms sobre la mezcla mono. Los tiempos que entrega
la transcripción son aproximados (error mediano ~250 ms, ver
docs/zen_script/DESIGN.md); aquí se refinan con la señal real.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import binary_closing, binary_opening

HOP_S = 0.005
MIN_PAUSE_S = 0.12  # silencio mínimo que se considera pausa entre palabras
PAUSE_MATCH_S = 0.5  # distancia máxima entre una pausa y el límite de palabras al que se asigna
CONTINUOUS_SEARCH_S = 0.08
ALIGNED_SEARCH_S = 0.025  # con alineación fonética, el valle se busca muy cerca


@dataclass(frozen=True)
class Features:
    """Rasgos por trama (5 ms)."""

    sample_rate: int
    hop: int
    energy_db: np.ndarray
    flux: np.ndarray  # cambio espectral normalizado 0..1
    active: np.ndarray  # voz (con histéresis y relleno de oclusivas)
    floor_db: float
    speech_db: float

    @property
    def frames(self) -> int:
        return int(self.energy_db.shape[0])

    def frame(self, t: float) -> int:
        return int(np.clip(round(t / HOP_S), 0, self.frames - 1))

    def time(self, frame: int) -> float:
        return frame * HOP_S

    def silences(self, min_s: float = MIN_PAUSE_S) -> list[tuple[float, float]]:
        """Tramos sin voz de al menos ``min_s`` (inicio, fin) en segundos."""
        a = np.concatenate([[False], ~self.active, [False]]).astype(np.int8)
        edges = np.flatnonzero(np.diff(a))
        out = []
        for s, e in zip(edges[0::2], edges[1::2], strict=False):
            if (e - s) * HOP_S >= min_s:
                out.append((s * HOP_S, e * HOP_S))
        return out


def mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return samples[0] if samples.shape[0] == 1 else samples.mean(axis=0, dtype=np.float32)


def _spectral_flux(x: np.ndarray, sample_rate: int, n_frames: int, chunk: int = 20000) -> np.ndarray:
    """Cambio espectral por trama (ventanas de 20 ms sobre la señal a 16 kHz), por bloques."""
    from scipy.signal import resample_poly

    sr16 = 16000
    y = resample_poly(x, sr16, sample_rate).astype(np.float32, copy=False) if sample_rate != sr16 else x
    hop = int(sr16 * HOP_S)
    win = hop * 4
    window = np.hanning(win).astype(np.float32)
    ref = None
    out = np.zeros(n_frames, dtype=np.float32)
    prev = None
    for c0 in range(0, n_frames, chunk):
        c1 = min(n_frames, c0 + chunk)
        idx = np.minimum(np.arange(c0, c1)[:, None] * hop + np.arange(win)[None, :], y.shape[0] - 1)
        spec = np.abs(np.fft.rfft(y[idx] * window, axis=1)).astype(np.float32)
        if ref is None:
            ref = float(np.median(spec)) + 1e-9
        spec = np.log1p(spec / ref)
        stacked = spec if prev is None else np.vstack([prev, spec])
        d = np.sqrt(np.mean(np.diff(stacked, axis=0).clip(min=0) ** 2, axis=1))
        out[c0 + (0 if prev is not None else 1) : c1] = d
        prev = spec[-1:]
    return out / (np.percentile(out, 99) + 1e-9)


def compute_features(samples: np.ndarray, sample_rate: int) -> Features:
    x = mono(np.asarray(samples, dtype=np.float32))  # sin copia si ya es float32 mono
    hop = max(1, int(round(sample_rate * HOP_S)))
    n = max(1, x.shape[0] // hop)
    frames = x[: n * hop].reshape(n, hop)
    energy_db = np.empty(n, dtype=np.float64)
    for c0 in range(0, n, 200_000):  # por bloques: sin copias de todo el audio en float64
        blk = frames[c0 : c0 + 200_000]
        energy_db[c0 : c0 + blk.shape[0]] = 10 * np.log10(np.einsum("ij,ij->i", blk, blk) / hop + 1e-12)

    flux = _spectral_flux(x, sample_rate, n)

    floor = float(np.percentile(energy_db, 10))
    speech = float(np.percentile(energy_db, 95))
    span = max(6.0, speech - floor)
    high = floor + 0.45 * span
    low = floor + 0.25 * span
    active = np.zeros(n, dtype=bool)
    on = False
    for i, v in enumerate(energy_db):  # histéresis
        if not on and v > high:
            on = True
        elif on and v < low:
            on = False
        active[i] = on
    # La histéresis entra tarde en la subida: se extiende hacia atrás mientras supere el umbral bajo.
    starts = np.flatnonzero(np.diff(np.r_[0, active.astype(np.int8)]) == 1)
    for s in starts:
        j = s
        while j > 0 and energy_db[j - 1] > low and not active[j - 1]:
            j -= 1
        active[j:s] = True
    active = binary_closing(active, np.ones(12, dtype=bool))  # oclusivas (< 60 ms)
    active = binary_opening(active, np.ones(6, dtype=bool))  # clics sueltos (< 30 ms)
    return Features(sample_rate, hop, energy_db, np.clip(flux, 0, 1), active, floor, speech)


@dataclass(frozen=True)
class Boundary:
    """Límite refinado de una palabra."""

    start: float
    end: float
    pause_before: bool
    pause_after: bool
    continuous_start: bool  # límite inicial dentro de habla continua (menos fiable)
    continuous_end: bool


def _valley(feat: Features, around: float, radius: float = CONTINUOUS_SEARCH_S) -> float:
    """Punto de menor coste (energía + cambio espectral + distancia) cerca de ``around``."""
    a = feat.frame(around - radius)
    b = feat.frame(around + radius) + 1
    if b <= a:
        return around
    e = feat.energy_db[a:b]
    e_norm = (e - feat.floor_db) / max(6.0, feat.speech_db - feat.floor_db)
    dist = np.abs(np.arange(a, b) * HOP_S - around) / max(radius, 1e-3)
    cost = e_norm + 0.35 * feat.flux[a:b] + 0.15 * dist
    return float((a + int(np.argmin(cost))) * HOP_S)


def refine_boundaries(starts: np.ndarray, ends: np.ndarray, feat: Features, duration: float,
                      aligned: list[tuple[float, float] | None] | None = None) -> list[Boundary]:
    """Ajusta los tiempos aproximados de la transcripción a la señal.

    Cada pausa real se asigna al límite entre palabras más cercano: la palabra
    anterior termina donde baja la energía y la siguiente empieza donde sube.
    Con ``aligned`` (alineación fonética), los límites dentro de habla continua
    parten de esos tiempos y solo se ajustan ±25 ms al valle de energía.
    """
    n = len(starts)
    if n == 0:
        return []
    s = np.asarray(starts, dtype=float).copy()
    e = np.asarray(ends, dtype=float).copy()
    has_al = np.zeros(n, dtype=bool)
    if aligned is not None:
        for i, a in enumerate(aligned[:n]):
            if a is not None and a[1] > a[0]:
                s[i], e[i] = a
                has_al[i] = True
    pause_after = np.zeros(n, dtype=bool)
    # Límite k = entre palabra k y k+1 (aproximado: media de fin y siguiente inicio).
    gaps = (e[:-1] + s[1:]) / 2 if n > 1 else np.array([])
    # Cada límite entre palabras se queda con la pausa más cercana (empate: la más larga).
    best: dict[int, tuple[float, float, float, float]] = {}  # k -> (distancia, -duración, r0, r1)
    if n > 1:
        lo = np.minimum(e[:-1], s[1:])
        hi = np.maximum(e[:-1], s[1:])
        for r0, r1 in feat.silences():
            if r1 <= s[0] + 0.05 or r0 >= e[-1] - 0.05:
                continue  # silencio inicial o final, no está entre palabras
            d = np.maximum(0.0, np.maximum(lo - r1, r0 - hi))
            k = int(np.argmin(d + np.abs(gaps - (r0 + r1) / 2) * 1e-3))
            if d[k] > PAUSE_MATCH_S:
                continue
            cand = (float(d[k]), -(r1 - r0), r0, r1)
            if k not in best or cand < best[k]:
                best[k] = cand
    assigned = {k: (v[2], v[3]) for k, v in best.items()}
    for k, (r0, r1) in assigned.items():
        e[k] = r0
        s[k + 1] = r1
        pause_after[k] = True

    # Bordes del discurso: primera subida y última bajada reales.
    act = np.flatnonzero(feat.active)
    if act.size:
        first, last = act[0] * HOP_S, (act[-1] + 1) * HOP_S
        if abs(s[0] - first) < 1.0:
            s[0] = first
        if abs(e[-1] - last) < 1.0:
            e[-1] = last
    # Límites continuos: un único punto de corte en el valle más cercano.
    cont = np.zeros(n, dtype=bool)
    for k in range(n - 1):
        if pause_after[k]:
            continue
        if has_al[k] and has_al[k + 1]:
            cut = _valley(feat, (e[k] + s[k + 1]) / 2, radius=ALIGNED_SEARCH_S)
        else:
            cut = _valley(feat, (e[k] + s[k + 1]) / 2)
        e[k] = s[k + 1] = cut
        cont[k] = True
    # Coherencia: cada palabra con duración mínima y dentro del audio.
    out = []
    for i in range(n):
        start = float(np.clip(s[i], 0.0, duration))
        end = float(np.clip(max(e[i], start + 0.02), 0.0, duration))
        out.append(Boundary(start, end, pause_before=bool(i == 0 or pause_after[i - 1]),
                            pause_after=bool(i == n - 1 or pause_after[i]),
                            continuous_start=bool(i > 0 and cont[i - 1]), continuous_end=bool(cont[i])))
    return out


def breath_region(feat: Features, gap_start: float, gap_end: float) -> tuple[float, float] | None:
    """Respiración audible dentro de una pausa: tramo ruidoso por encima del suelo, sin voz."""
    a, b = feat.frame(gap_start), feat.frame(gap_end)
    if b - a < 20:
        return None
    e = feat.energy_db[a:b]
    thr = feat.floor_db + 0.15 * max(6.0, feat.speech_db - feat.floor_db)
    loud = e > max(thr, feat.floor_db + 6)
    loud = binary_closing(loud, np.ones(8, dtype=bool))
    idx = np.flatnonzero(loud)
    if idx.size < 30:  # < 150 ms
        return None
    # La respiración suele preceder a la siguiente palabra: el último tramo ruidoso continuo.
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    run = max(runs, key=len)
    if len(run) < 30:
        return None
    return (a + run[0]) * HOP_S, (a + run[-1] + 1) * HOP_S


def zero_crossing_near(x: np.ndarray, index: int, radius: int) -> int:
    """Cruce por cero más cercano (con pendiente cualquiera) en ±radius muestras."""
    a, b = max(1, index - radius), min(x.shape[0] - 1, index + radius)
    if b <= a:
        return index
    seg = x[a - 1 : b]
    zc = np.flatnonzero(np.signbit(seg[:-1]) != np.signbit(seg[1:])) + a
    if zc.size == 0:
        return index
    return int(zc[np.argmin(np.abs(zc - index))])


def shift_boundary(b: Boundary, **kw) -> Boundary:  # noqa: ANN003
    return replace(b, **kw)
