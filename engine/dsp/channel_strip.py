"""Tira de canal de la voz: ecualizador, puerta, expansor, compresor, limitador y salida.

Orden de la cadena (el habitual en un estudio de voz):
    EQ → puerta → expansor → compresor → limitador → ganancia de salida

Es independiente de la restauración IA: se aplica sobre la voz ya restaurada
(después de «Igualar con» y antes del ambiente acústico), en la previsualización
y en la exportación. Cada sección tiene su propio interruptor y la tira entera
un bypass.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import butter

from engine.audio_types import AudioBuffer
from engine.dsp.dynamics import apply_compressor
from engine.dsp.equalizer import _highshelf_sos, _peaking_sos, apply_sos_safe
from engine.dsp.kernels import attack_release_smoothing

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    # Ecualizador
    "eq_enabled": True,
    "hp_freq": 20.0,  # 20 = apagado
    "low_freq": 120.0,
    "low_gain": 0.0,
    "mid1_freq": 400.0,
    "mid1_gain": 0.0,
    "mid1_q": 1.0,
    "mid2_freq": 3000.0,
    "mid2_gain": 0.0,
    "mid2_q": 1.0,
    "high_freq": 10000.0,
    "high_gain": 0.0,
    "lp_freq": 20000.0,  # 20000 = apagado
    # Puerta
    "gate_enabled": False,
    "gate_threshold": -50.0,
    "gate_range": 40.0,
    "gate_attack": 1.0,
    "gate_hold": 50.0,
    "gate_release": 120.0,
    # Expansor
    "exp_enabled": False,
    "exp_threshold": -40.0,
    "exp_ratio": 2.0,
    "exp_attack": 5.0,
    "exp_release": 150.0,
    # Compresor
    "comp_enabled": True,
    "comp_threshold": -20.0,
    "comp_ratio": 3.0,
    "comp_attack": 10.0,
    "comp_release": 120.0,
    "comp_knee": 6.0,
    "comp_makeup": 0.0,
    # Limitador
    "lim_enabled": True,
    "lim_drive": 0.0,
    "lim_ceiling": -1.0,
    # Salida
    "output_gain": 0.0,
}


PRESETS: dict[str, dict[str, Any]] = {
    "Neutro": {},
    "Voz de podcast": {
        "hp_freq": 80.0, "mid1_freq": 300.0, "mid1_gain": -2.0, "mid1_q": 1.0, "mid2_freq": 3500.0,
        "mid2_gain": 2.0, "mid2_q": 0.9, "high_freq": 10000.0, "high_gain": 1.5,
        "exp_enabled": True, "exp_threshold": -48.0, "exp_ratio": 1.8,
        "comp_threshold": -20.0, "comp_ratio": 3.0, "comp_attack": 10.0, "comp_release": 120.0, "comp_makeup": 3.0,
        "lim_drive": 2.0, "lim_ceiling": -1.0,
    },
    "Radio": {
        "hp_freq": 100.0, "low_freq": 150.0, "low_gain": 1.5, "mid2_freq": 3000.0, "mid2_gain": 3.0,
        "high_gain": 2.0, "comp_threshold": -24.0, "comp_ratio": 4.0, "comp_attack": 5.0, "comp_release": 80.0,
        "comp_makeup": 6.0, "lim_drive": 4.0, "lim_ceiling": -1.0,
    },
    "Locución suave": {
        "hp_freq": 70.0, "high_gain": 1.5, "comp_threshold": -18.0, "comp_ratio": 2.0, "comp_attack": 25.0,
        "comp_release": 250.0, "comp_makeup": 2.0, "lim_drive": 0.0,
    },
    "Silenciar ruido entre frases": {
        "hp_freq": 60.0, "gate_enabled": True, "gate_threshold": -50.0, "gate_range": 25.0, "comp_enabled": False,
    },
}


def preset_params(name: str) -> dict[str, Any]:
    out = dict(DEFAULTS)
    out.update(PRESETS.get(name, {}))
    out["enabled"] = True
    return out


def normalized(params: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULTS)
    if params:
        out.update({k: v for k, v in params.items() if k in DEFAULTS})
    return out


def _lowshelf_sos(freq: float, gain_db: float, sample_rate: int, q: float = 0.707) -> np.ndarray:
    """Shelf de graves (RBJ)."""
    f0 = max(20.0, min(sample_rate * 0.45, float(freq)))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * f0 / float(sample_rate)
    cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    k = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1) - (a - 1) * cos_w0 + k)
    b1 = 2 * a * ((a - 1) - (a + 1) * cos_w0)
    b2 = a * ((a + 1) - (a - 1) * cos_w0 - k)
    a0 = (a + 1) + (a - 1) * cos_w0 + k
    a1 = -2 * ((a - 1) + (a + 1) * cos_w0)
    a2 = (a + 1) + (a - 1) * cos_w0 - k
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def eq_sections(p: dict[str, Any], sample_rate: int) -> list[np.ndarray]:
    nyq = sample_rate / 2
    sos: list[np.ndarray] = []
    if 22.0 < p["hp_freq"] < nyq * 0.9:
        sos.append(butter(2, p["hp_freq"] / nyq, btype="highpass", output="sos"))
    if abs(p["low_gain"]) > 0.05:
        sos.append(_lowshelf_sos(p["low_freq"], p["low_gain"], sample_rate))
    for band in ("mid1", "mid2"):
        if abs(p[f"{band}_gain"]) > 0.05:
            sos.append(_peaking_sos(p[f"{band}_freq"], p[f"{band}_gain"], p[f"{band}_q"], sample_rate))
    if abs(p["high_gain"]) > 0.05:
        sos.append(_highshelf_sos(p["high_freq"], p["high_gain"], 0.707, sample_rate))
    if p["lp_freq"] < min(19900.0, nyq * 0.95):
        sos.append(butter(2, p["lp_freq"] / nyq, btype="lowpass", output="sos"))
    return sos


def eq_response(p: dict[str, Any], sample_rate: int, freqs: np.ndarray) -> np.ndarray:
    """Respuesta en dB del ecualizador (para dibujar la curva)."""
    from scipy.signal import sosfreqz

    sections = eq_sections(normalized(p), sample_rate)
    if not sections:
        return np.zeros_like(freqs)
    _w, h = sosfreqz(np.vstack(sections), worN=freqs, fs=sample_rate)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-9))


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
        from scipy.ndimage import maximum_filter1d

        k = max(1, int(hold_ms))
        env = maximum_filter1d(env, size=2 * k + 1, origin=-k if k > 0 else 0, mode="nearest")
    below = np.minimum(0.0, env - threshold_db)
    gr = np.maximum(below * (max(1.0, ratio) - 1.0), -abs(range_db))
    block_sr = 1000.0
    att = math.exp(-1.0 / max(1e-4, attack_ms / 1000.0 * block_sr))
    rel = math.exp(-1.0 / max(1e-4, release_ms / 1000.0 * block_sr))
    # «attack» = abrir (la ganancia sube), «release» = cerrar (la ganancia baja).
    smooth = attack_release_smoothing(gr, rel, att)
    return _apply_gain_db(x, smooth, hop)


def apply_channel_strip(buffer: AudioBuffer, params: dict[str, Any] | None) -> AudioBuffer:
    """Aplica la tira completa. Con ``enabled`` falso devuelve la señal intacta."""
    p = normalized(params)
    if not p["enabled"] or buffer.num_samples < 32:
        return buffer
    sr = buffer.sample_rate
    x = buffer.samples.astype(np.float32, copy=True)

    if p["eq_enabled"]:
        sections = eq_sections(p, sr)
        if sections:
            # Una sola pasada: con fase cero (ida y vuelta) cada ganancia se aplicaría dos veces.
            x = apply_sos_safe(x.astype(np.float64), np.vstack(sections), zero_phase=False)
    if p["gate_enabled"]:
        x = downward_expander(x, sr, threshold_db=p["gate_threshold"], ratio=10.0, range_db=p["gate_range"],
                              attack_ms=p["gate_attack"], release_ms=p["gate_release"], hold_ms=p["gate_hold"])
    if p["exp_enabled"]:
        x = downward_expander(x, sr, threshold_db=p["exp_threshold"], ratio=p["exp_ratio"], range_db=30.0,
                              attack_ms=p["exp_attack"], release_ms=p["exp_release"])
    if p["comp_enabled"]:
        x = apply_compressor(
            AudioBuffer(samples=x, sample_rate=sr), enabled=True, threshold_db=p["comp_threshold"],
            ratio=p["comp_ratio"], attack_ms=p["comp_attack"], release_ms=p["comp_release"],
            knee_db=p["comp_knee"], makeup_gain_db=p["comp_makeup"],
        ).samples
    if p["lim_enabled"]:
        from engine.dsp.safety_limiter import apply_safety_limiter

        if abs(p["lim_drive"]) > 0.01:
            x = x * np.float32(10 ** (p["lim_drive"] / 20))
        x = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=sr), ceiling_db=p["lim_ceiling"]).samples
    if abs(p["output_gain"]) > 0.01:
        x = x * np.float32(10 ** (p["output_gain"] / 20))
    return AudioBuffer(samples=x.astype(np.float32), sample_rate=sr)


def gain_reduction_summary(before: AudioBuffer, after: AudioBuffer) -> float:
    """Reducción media (dB) en los tramos fuertes: orientación para la interfaz."""
    a = np.max(np.abs(before.samples), axis=0)
    b = np.max(np.abs(after.samples), axis=0)
    loud = a > np.percentile(a, 90)
    if not loud.any():
        return 0.0
    return float(20 * np.log10((np.mean(b[loud]) + 1e-9) / (np.mean(a[loud]) + 1e-9)))
