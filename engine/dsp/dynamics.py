"""Compresor dinámico vectorizado por bloques con soft-knee, attack/release y makeup."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter1d

from engine.audio_types import AudioBuffer
from engine.dsp.kernels import attack_release_smoothing

HOLD_MS = 8  # el detector recuerda la última cresta este tiempo (vale hasta voces de 60 Hz)


def apply_compressor(
    buffer: AudioBuffer,
    *,
    enabled: bool = True,
    threshold_db: float = -18.0,
    ratio: float = 2.5,
    attack_ms: float = 12.0,
    release_ms: float = 140.0,
    knee_db: float = 4.0,
    makeup_gain_db: float = 0.0,
) -> AudioBuffer:
    """Comprime picos vocales controlando transitorios y suavizando recuperación."""
    if not enabled or ratio <= 1.01 or buffer.num_samples < 32:
        return buffer.copy()

    sr = buffer.sample_rate
    x = buffer.samples
    # Detección enlazada estéreo (máximo abs entre canales) en bloques de 1 ms para alta velocidad
    hop = max(1, int(round(sr * 0.001)))
    n = x.shape[1]
    num_blocks = math.ceil(n / hop)
    padded_len = num_blocks * hop

    mono_env = np.max(np.abs(x), axis=0)
    if padded_len > n:
        mono_env = np.pad(mono_env, (0, padded_len - n), mode="edge")
    block_peak = mono_env.reshape(num_blocks, hop).max(axis=1)
    env_db = 20.0 * np.log10(np.maximum(block_peak, 1e-6))
    # Retención: entre dos crestas de una voz grave el nivel no baja de verdad. Sin ella, con tiempos rápidos el
    # compresor sigue la forma de la onda y la distorsiona.
    env_db = maximum_filter1d(env_db, size=HOLD_MS + 1, origin=HOLD_MS // 2, mode="nearest")

    # Curva de ganancia estática con soft-knee
    half_knee = max(0.0, float(knee_db)) * 0.5
    slope = 1.0 - (1.0 / max(1.01, float(ratio)))
    overshoot = env_db - float(threshold_db)

    gain_red_db = np.zeros_like(env_db, dtype=np.float64)
    if half_knee > 0.01:
        in_knee = (overshoot > -half_knee) & (overshoot < half_knee)
        above = overshoot >= half_knee
        gain_red_db[in_knee] = -slope * ((overshoot[in_knee] + half_knee) ** 2) / (4.0 * half_knee)
        gain_red_db[above] = -slope * overshoot[above]
    else:
        above = overshoot > 0.0
        gain_red_db[above] = -slope * overshoot[above]

    # Suavizado asimétrico attack/release sobre bloques de 1 ms
    block_sr = sr / float(hop)
    att_coeff = math.exp(-1.0 / max(1e-4, (attack_ms / 1000.0) * block_sr))
    rel_coeff = math.exp(-1.0 / max(1e-4, (release_ms / 1000.0) * block_sr))

    smooth_gr_db = attack_release_smoothing(gain_red_db, att_coeff, rel_coeff)

    # Interpolación suave al número exacto de muestras
    block_centers = (np.arange(num_blocks) + 0.5) * hop
    sample_idx = np.arange(n, dtype=np.float64)
    sample_gr_db = np.interp(sample_idx, block_centers, smooth_gr_db)
    linear_gain = (10.0 ** ((sample_gr_db + float(makeup_gain_db)) / 20.0)).astype(np.float32)

    out = x * linear_gain[np.newaxis, :]
    return AudioBuffer(samples=out, sample_rate=sr)


def apply_noise_gate(
    buffer: AudioBuffer,
    *,
    enabled: bool = False,
    threshold_db: float = -48.0,
    reduction_db: float = 18.0,
) -> AudioBuffer:
    """Expansor descendente suave para reducir ruido residual en pausas entre frases.

    Por debajo del umbral, cada dB que baja la señal se atenúa 1,5 dB más (hasta
    ``reduction_db``). Abre en 2 ms, mantiene 40 ms y cierra en 120 ms para no
    cortar finales de palabra ni «respirar» entre sílabas.
    """
    if not enabled or buffer.num_samples < 64:
        return buffer.copy()
    out = downward_expander(
        buffer.samples, buffer.sample_rate, threshold_db=float(threshold_db), ratio=2.5,
        range_db=float(reduction_db), attack_ms=2.0, release_ms=120.0, hold_ms=40.0,
    )
    return AudioBuffer(samples=out, sample_rate=buffer.sample_rate)


def _envelope_db(x: np.ndarray, sr: int, hop: int) -> np.ndarray:
    env = np.max(np.abs(x), axis=0)
    n = math.ceil(env.shape[0] / hop)
    env = np.pad(env, (0, n * hop - env.shape[0]), mode="edge")
    return 20.0 * np.log10(np.maximum(env.reshape(n, hop).max(axis=1), 1e-6))


def _apply_gain_db(x: np.ndarray, gain_db_blocks: np.ndarray, hop: int) -> np.ndarray:
    n = x.shape[1]
    centers = (np.arange(gain_db_blocks.shape[0]) + 0.5) * hop
    g = np.interp(np.arange(n, dtype=np.float64), centers, gain_db_blocks)
    return (x * (10.0 ** (g / 20.0)).astype(np.float32)[None, :]).astype(np.float32)


def downward_expander(x: np.ndarray, sr: int, *, threshold_db: float, ratio: float, range_db: float,
                      attack_ms: float, release_ms: float, hold_ms: float = 0.0) -> np.ndarray:
    """Expansor descendente (con ``ratio`` alto y ``range_db`` actúa como puerta).

    Por debajo del umbral, cada dB que baja la señal se convierte en ``ratio`` dB
    (atenuación máxima ``range_db``). ``hold_ms`` mantiene la puerta abierta tras
    la última señal fuerte para no cortar colas de palabras.
    """
    if x.shape[1] < 64:
        return x
    hop = max(1, int(sr * 0.001))
    env = _envelope_db(x, sr, hop)
    if hold_ms > 0:
        # Ventana [n − hold, n + 2 ms] (bloques de 1 ms): la puerta sigue abierta
        # ``hold_ms`` después de la última señal fuerte y empieza a abrir 2 ms antes
        # del ataque para no comerse la consonante inicial.
        hold = max(1, int(round(hold_ms)))
        ahead = 2
        if (hold - ahead) % 2:
            hold += 1
        env = maximum_filter1d(env, size=hold + ahead + 1, origin=(hold - ahead) // 2, mode="nearest")
    below = np.minimum(0.0, env - threshold_db)
    gr = np.maximum(below * (max(1.0, ratio) - 1.0), -abs(range_db))
    block_sr = 1000.0
    att = math.exp(-1.0 / max(1e-4, attack_ms / 1000.0 * block_sr))
    rel = math.exp(-1.0 / max(1e-4, release_ms / 1000.0 * block_sr))
    # «attack» = abrir (la ganancia sube), «release» = cerrar (la ganancia baja).
    smooth = attack_release_smoothing(gr, rel, att)
    return _apply_gain_db(x, smooth, hop)
