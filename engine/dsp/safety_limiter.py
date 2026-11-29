"""Limitador de salida true peak con anticipación y ataque suave.

- **Pico real (ITU-R BS.1770-4).** Entre dos muestras la señal reconstruida
  puede superar a ambas (hasta ~3 dB en casos extremos; ~0,5 dB medidos en voz
  real). Un limitador que solo mira muestras deja pasar esos picos, que
  después saturan el conversor o el codificador MP3/AAC. Aquí se interpolan
  los puntos intermedios (1/4, 1/2 y 3/4 de muestra, sinc enventanado de 32
  coeficientes) allí donde la señal se acerca al techo, que es el único sitio
  donde pueden aparecer.
- **Sin escalones de ganancia.** La reducción empieza ``LOOKAHEAD_S`` antes del
  pico y llega a él con una rampa lineal (media móvil sobre un mínimo móvil),
  así que no hay saltos instantáneos que distorsionen plosivas o golpes. La
  rampa garantiza matemáticamente que en el pico la ganancia ya es la
  necesaria: cada valor promediado procede de un mínimo que incluye ese pico.
- **Memoria acotada.** Se procesa por bloques con solapamiento, de modo que
  una grabación de una hora no necesita varios GB de matrices temporales.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from engine.audio_types import AudioBuffer
from engine.dsp.kernels import limiter_gain_smoothing, true_peak_scan

LOOKAHEAD_S = 0.0015
RELEASE_S = 0.05
# El pico real casi nunca supera al de muestra en más de esto: por debajo de
# (techo − margen) no hace falta interpolar.
TRUE_PEAK_MARGIN_DB = 3.5
BLOCK_SECONDS = 10.0
PRE_ROLL_SECONDS = 1.0  # deja que la liberación «olvide» el estado anterior al bloque
DETECTION_MARGIN_DB = 0.05
_HALF_TAPS = 16
_PHASES = (0.25, 0.5, 0.75)


def _interpolation_kernel() -> np.ndarray:
    """Coeficientes (fases, 32) para estimar x(n + f) a partir de x[n−15 … n+16]."""
    offsets = np.arange(-_HALF_TAPS + 1, _HALF_TAPS + 1, dtype=np.float64)
    rows = []
    for frac in _PHASES:
        t = frac - offsets
        window = np.i0(8.0 * np.sqrt(np.clip(1.0 - (t / _HALF_TAPS) ** 2, 0.0, 1.0))) / np.i0(8.0)
        taps = np.sinc(t) * window
        rows.append(taps / taps.sum())
    return np.asarray(rows, dtype=np.float32)


_KERNEL = _interpolation_kernel()


def true_peak_envelope(x: np.ndarray, *, threshold: float) -> np.ndarray:
    """Envolvente de pico real por muestra (máximo entre canales).

    Solo se interpola en los intervalos donde alguna muestra supera ``threshold``;
    el pico entre n y n+1 se asigna a ambas muestras porque depende de las dos.
    """
    env = np.ascontiguousarray(np.max(np.abs(x), axis=0), dtype=np.float32)
    if env.shape[0] < 2:
        return env
    candidates = np.flatnonzero(np.maximum(env[:-1], env[1:]) > threshold)
    if candidates.size:
        true_peak_scan(x, candidates, _KERNEL, env)
    return env


def measure_true_peak_db(samples: np.ndarray) -> float:
    """Pico real en dBTP (−inf si la señal es silencio)."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.size == 0:
        return float("-inf")
    peak = 0.0
    for start in range(0, x.shape[1], 1_048_576):
        block = x[:, max(0, start - _HALF_TAPS) : start + 1_048_576 + _HALF_TAPS]
        sample_peak = float(np.max(np.abs(block)))
        if sample_peak <= 0.0:
            continue
        env = true_peak_envelope(block, threshold=sample_peak * 10 ** (-TRUE_PEAK_MARGIN_DB / 20.0))
        peak = max(peak, float(env.max()))
    return 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")


def _block_gain(env: np.ndarray, ceiling_lin: float, lookahead: int, rel_alpha: float) -> np.ndarray:
    desired = np.minimum(1.0, ceiling_lin / np.maximum(env.astype(np.float64), 1e-9))
    held = minimum_filter1d(desired, size=2 * lookahead + 1, mode="nearest")
    released = limiter_gain_smoothing(held, rel_alpha)  # ataque instantáneo, liberación exponencial
    return uniform_filter1d(released, size=2 * lookahead + 1, mode="nearest")  # rampa de ataque


def apply_safety_limiter(buffer: AudioBuffer, *, ceiling_db: float = -1.0, true_peak: bool = True) -> AudioBuffer:
    """Garantiza que ningún pico (real o de muestra) supere ``ceiling_db`` sin cortes bruscos."""
    ceiling_lin = 10.0 ** (min(-0.1, float(ceiling_db)) / 20.0)
    x = buffer.samples
    if x.size == 0:
        return buffer.copy()
    sr = buffer.sample_rate
    n = x.shape[1]
    # El interpolador es una aproximación (como el de cualquier medidor BS.1770):
    # se limita a 0,05 dB por debajo del techo para que medidores más finos también lo respeten.
    target_lin = ceiling_lin * (10.0 ** (-DETECTION_MARGIN_DB / 20.0) if true_peak else 1.0)
    threshold = target_lin * (10.0 ** (-TRUE_PEAK_MARGIN_DB / 20.0) if true_peak else 1.0)

    lookahead = max(2, int(round(sr * LOOKAHEAD_S)))
    rel_alpha = math.exp(-1.0 / max(1.0, sr * RELEASE_S))
    block = max(1, int(sr * BLOCK_SECONDS))
    pre = int(sr * PRE_ROLL_SECONDS) + 2 * lookahead
    post = 2 * lookahead + _HALF_TAPS
    out: np.ndarray | None = None
    for s in range(0, n, block):
        e = min(n, s + block)
        a, b = max(0, s - pre), min(n, e + post)
        seg = x[:, a:b]
        if float(np.max(np.abs(seg))) <= threshold:
            if out is not None:
                out[:, s:e] = x[:, s:e]
            continue
        env = true_peak_envelope(seg, threshold=threshold) if true_peak else np.max(np.abs(seg), axis=0)
        if float(env.max()) <= target_lin:
            if out is not None:
                out[:, s:e] = x[:, s:e]
            continue
        if out is None:  # primer bloque que necesita limitación: copiar lo anterior tal cual
            out = np.empty_like(x, dtype=np.float32)
            out[:, :s] = x[:, :s]
        gain = _block_gain(env, target_lin, lookahead, rel_alpha)[s - a : e - a]
        dest = out[:, s:e]
        np.multiply(x[:, s:e], gain[np.newaxis, :].astype(np.float32), out=dest)
        # Resguardo ante cualquier mínimo sobrepaso numérico de las muestras.
        np.clip(dest, -ceiling_lin, ceiling_lin, out=dest)
    if out is None:
        return buffer.copy()
    return AudioBuffer(samples=out, sample_rate=sr)
