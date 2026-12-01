"""Núcleos recursivos compilados (Numba) con respaldo en Python puro.

Algunas etapas DSP (limitador y compresor) usan recurrencias no lineales que
NumPy no puede vectorizar. Ejecutadas en Python puro tardan varios segundos en
grabaciones largas y, peor aún, retienen el GIL durante todo ese tiempo, lo que
deja sin CPU al callback de audio de tiempo real y produce cortes audibles.

Numba ya es una dependencia transitiva de ``librosa``. Si no está disponible
(por ejemplo, en un entorno mínimo), se usa la implementación de referencia en
Python con exactamente el mismo algoritmo.
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np

logger = logging.getLogger("zentralaudio.dsp.kernels")

_LOCK = threading.Lock()
_LOADED = False
_NUMBA_LIMITER = None
_NUMBA_ATTACK_RELEASE = None
_NUMBA_TRUE_PEAK = None
_NUMBA_DECISION = None


def _python_limiter_smoothing(desired_gain: np.ndarray, rel_alpha: float) -> np.ndarray:
    smooth_gain = np.empty_like(desired_gain)
    cur = 1.0
    for idx in range(desired_gain.shape[0]):
        g = float(desired_gain[idx])
        if g < cur:
            cur = 0.4 * cur + 0.6 * g
        else:
            cur = rel_alpha * cur + (1.0 - rel_alpha) * g
        smooth_gain[idx] = min(cur, g)
    return smooth_gain


def _python_attack_release(target_db: np.ndarray, att_coeff: float, rel_coeff: float) -> np.ndarray:
    out = np.empty_like(target_db)
    cur = 0.0
    for idx in range(target_db.shape[0]):
        target = float(target_db[idx])
        coeff = att_coeff if target < cur else rel_coeff
        cur = coeff * cur + (1.0 - coeff) * target
        out[idx] = cur
    return out


def _numpy_true_peak_scan(x: np.ndarray, candidates: np.ndarray, kernel: np.ndarray, env: np.ndarray) -> None:
    """Referencia vectorizada: interpola los puntos intermedios de cada candidato."""
    n = x.shape[1]
    taps = kernel.shape[1]
    offsets = np.arange(-(taps // 2) + 1, taps // 2 + 1)
    for start in range(0, candidates.size, 65536):
        chunk = candidates[start : start + 65536]
        idx = np.clip(chunk[:, None] + offsets[None, :], 0, n - 1)
        peak = np.zeros(chunk.size, dtype=np.float32)
        for ch in range(x.shape[0]):
            values = np.abs(x[ch][idx] @ kernel.T)
            np.maximum(peak, values.max(axis=1), out=peak)
        env[chunk] = np.maximum(env[chunk], peak)
        last = chunk + 1 < n
        env[chunk[last] + 1] = np.maximum(env[chunk[last] + 1], peak[last])


def _loop_true_peak_scan(x: np.ndarray, candidates: np.ndarray, kernel: np.ndarray, env: np.ndarray) -> None:
    """Mismo cálculo en bucles explícitos (para Numba: sin copias intermedias)."""
    channels, n = x.shape
    phases, taps = kernel.shape
    first = -(taps // 2) + 1
    for i in range(candidates.shape[0]):
        c = candidates[i]
        best = 0.0
        inside = c + first >= 0 and c + first + taps <= n
        for ch in range(channels):
            for ph in range(phases):
                acc = 0.0
                if inside:
                    base = c + first
                    for t in range(taps):
                        acc += x[ch, base + t] * kernel[ph, t]
                else:
                    for t in range(taps):
                        j = min(max(c + first + t, 0), n - 1)
                        acc += x[ch, j] * kernel[ph, t]
                acc = abs(acc)
                if acc > best:
                    best = acc
        if best > env[c]:
            env[c] = best
        if c + 1 < n and best > env[c + 1]:
            env[c + 1] = best


XI_MIN = 10.0 ** (-25.0 / 10.0)  # la relación señal/ruido no se da por menor: evita el ruido musical


def _numpy_decision_directed(gamma: np.ndarray, memory: float, state: np.ndarray, gain: np.ndarray) -> None:
    for t in range(gamma.shape[0]):
        xi = np.maximum(memory * state + (1.0 - memory) * np.maximum(gamma[t] - 1.0, 0.0), XI_MIN)
        g = xi / (1.0 + xi)
        gain[t] = g
        state[:] = g * g * gamma[t]


def _loop_decision_directed(gamma: np.ndarray, memory: float, state: np.ndarray, gain: np.ndarray) -> None:
    for t in range(gamma.shape[0]):
        for k in range(gamma.shape[1]):
            snr = gamma[t, k] - 1.0
            xi = memory * state[k] + (1.0 - memory) * (snr if snr > 0.0 else 0.0)
            if xi < XI_MIN:
                xi = XI_MIN
            g = xi / (1.0 + xi)
            gain[t, k] = g
            state[k] = g * g * gamma[t, k]


def _load_numba() -> None:
    global _LOADED, _NUMBA_LIMITER, _NUMBA_ATTACK_RELEASE, _NUMBA_TRUE_PEAK, _NUMBA_DECISION
    if _LOADED:
        return
    with _LOCK:
        if _LOADED:
            return
        if os.environ.get("ZENTRALAUDIO_DISABLE_NUMBA") == "1":
            _LOADED = True
            return
        try:
            from numba import njit

            _NUMBA_LIMITER = njit(cache=False, nogil=True, fastmath=False)(_python_limiter_smoothing)
            _NUMBA_ATTACK_RELEASE = njit(cache=False, nogil=True, fastmath=False)(
                _python_attack_release
            )
            _NUMBA_TRUE_PEAK = njit(cache=False, nogil=True, fastmath=True)(_loop_true_peak_scan)
            _NUMBA_DECISION = njit(cache=False, nogil=True, fastmath=False)(_loop_decision_directed)
            # Compilar ahora con firmas float64 evita la latencia de JIT en el primer render.
            _NUMBA_LIMITER(np.ones(4, dtype=np.float64), 0.5)
            _NUMBA_ATTACK_RELEASE(np.zeros(4, dtype=np.float64), 0.5, 0.5)
            _NUMBA_TRUE_PEAK(np.zeros((1, 64), dtype=np.float32), np.arange(2, dtype=np.int64),
                             np.ones((3, 32), dtype=np.float32), np.zeros(64, dtype=np.float32))
            for probe in (np.ones((2, 4), dtype=np.float32), np.ones((2, 4), dtype=np.float32)[::-1]):
                _NUMBA_DECISION(probe, 0.9, np.ones(4, dtype=np.float32), np.ones((2, 4), dtype=np.float32))
        except Exception as exc:  # pragma: no cover - depende del entorno
            logger.warning("Numba no disponible; se usarán núcleos DSP en Python: %s", exc)
            _NUMBA_LIMITER = None
            _NUMBA_ATTACK_RELEASE = None
            _NUMBA_TRUE_PEAK = None
            _NUMBA_DECISION = None
        _LOADED = True


def warm_up() -> bool:
    """Compila los núcleos por adelantado. Devuelve True si Numba está activo."""
    _load_numba()
    return _NUMBA_LIMITER is not None


def limiter_gain_smoothing(desired_gain: np.ndarray, rel_alpha: float) -> np.ndarray:
    """Suavizado ataque rápido / liberación exponencial del limitador de seguridad."""
    _load_numba()
    data = np.ascontiguousarray(desired_gain, dtype=np.float64)
    if _NUMBA_LIMITER is not None:
        return _NUMBA_LIMITER(data, float(rel_alpha))
    return _python_limiter_smoothing(data, float(rel_alpha))


def attack_release_smoothing(target_db: np.ndarray, att_coeff: float, rel_coeff: float) -> np.ndarray:
    """Seguidor asimétrico attack/release del compresor (en dB)."""
    _load_numba()
    data = np.ascontiguousarray(target_db, dtype=np.float64)
    if _NUMBA_ATTACK_RELEASE is not None:
        return _NUMBA_ATTACK_RELEASE(data, float(att_coeff), float(rel_coeff))
    return _python_attack_release(data, float(att_coeff), float(rel_coeff))


def true_peak_scan(x: np.ndarray, candidates: np.ndarray, kernel: np.ndarray, env: np.ndarray) -> None:
    """Actualiza ``env`` (en sitio) con el pico interpolado entre cada candidato y el siguiente."""
    _load_numba()
    xs = np.ascontiguousarray(x, dtype=np.float32)
    cand = np.ascontiguousarray(candidates, dtype=np.int64)
    ker = np.ascontiguousarray(kernel, dtype=np.float32)
    if _NUMBA_TRUE_PEAK is not None and env.dtype == np.float32 and env.flags.c_contiguous:
        _NUMBA_TRUE_PEAK(xs, cand, ker, env)
        return
    _numpy_true_peak_scan(xs, cand, ker, env)


def decision_directed(gamma: np.ndarray, memory: float, state: np.ndarray, gain: np.ndarray) -> None:
    """Ganancia de Wiener trama a trama (en ``gain``). ``state`` es lo que se recuerda de la anterior."""
    _load_numba()
    if _NUMBA_DECISION is not None and gamma.dtype == state.dtype == gain.dtype == np.float32:
        _NUMBA_DECISION(gamma, float(memory), state, gain)
        return
    _numpy_decision_directed(gamma, float(memory), state, gain)
