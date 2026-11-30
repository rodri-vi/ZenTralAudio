"""Marca de agua inaudible en lo generado (PerTh, de Resemble AI, licencia MIT).

Es la misma marca que llevan las voces de Chatterbox: un residuo en el espectro por debajo
de 2 kHz, oculto por la propia voz, que se puede detectar después. Aquí está reescrita en
NumPy (codificador y detector) para aplicarla sin cargar PyTorch; los pesos son los
publicados (``models_data/watermark_perth/perth.npz``, ver ``scripts/download_voice_ai.py``).

La marca se calcula a 32 kHz y solo se suma la diferencia, así que no se pierde nada por
encima de 16 kHz aunque la grabación sea de 48 kHz.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

FOLDER = "watermark_perth"
FILE = "perth.npz"
SR = 32000
N_FFT, HOP, SUBBAND = 2048, 320, 128
MAG_MIN, HEADROOM_DB = 1e-9, 15.0
MIN_SECONDS = 0.3


def weights_path(paths: Any) -> Path:
    return Path(paths.models_dir) / FOLDER / FILE


def available(paths: Any) -> bool:
    return weights_path(paths).is_file()


@lru_cache(maxsize=1)
def _weights(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


# --------------------------------------------------------------------------- señal


def _window() -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # Hann periódica


def _stft(x: np.ndarray) -> np.ndarray:
    pad = np.pad(np.asarray(x, dtype=np.float64), N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(pad, N_FFT)[::HOP]
    return np.fft.rfft(frames * _window(), axis=1).T


def _istft(spec: np.ndarray, length: int) -> np.ndarray:
    w = _window()
    frames = np.fft.irfft(spec.T, N_FFT, axis=1) * w
    out = np.zeros(N_FFT + HOP * (frames.shape[0] - 1))
    norm = np.zeros_like(out)
    for k in range(frames.shape[0]):
        out[k * HOP : k * HOP + N_FFT] += frames[k]
        norm[k * HOP : k * HOP + N_FFT] += w**2
    out = out / np.maximum(norm, 1e-8)
    return out[N_FFT // 2 : N_FFT // 2 + length]


def _magnitude(spec: np.ndarray) -> np.ndarray:
    floor = 20 * np.log10(MAG_MIN)
    return (20 * np.log10(np.maximum(np.abs(spec), MAG_MIN)) - floor) / (-floor + HEADROOM_DB)


def _mask(mag: np.ndarray) -> np.ndarray:
    s = mag.sum(axis=0)
    return (s > s.max() * 0.05).astype(np.float32)


# --------------------------------------------------------------------------- red


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    k = w.shape[2]
    if k == 1:
        return w[:, :, 0] @ x + b[:, None]
    half = (k - 1) // 2
    t = x.shape[1]
    padded = np.pad(x, ((0, 0), (half, half)))
    stacked = np.stack([padded[:, i : i + t] for i in range(k)], axis=1).reshape(x.shape[0] * k, t)
    return w.reshape(w.shape[0], -1) @ stacked + b[:, None]


def _layers(x: np.ndarray, params: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    for n in range(7):
        x = _conv(x, params[f"{prefix}.{n}.conv.weight"], params[f"{prefix}.{n}.conv.bias"])
        if n < 6:
            x = np.where(x > 0, x, 0.01 * x)
    return x


def _resize(x: np.ndarray, size: int) -> np.ndarray:
    pos = np.linspace(0, x.shape[1] - 1, size)
    i = np.minimum(pos.astype(int), x.shape[1] - 1)
    j = np.minimum(i + 1, x.shape[1] - 1)
    f = (pos - i).astype(np.float32)
    return x[:, i] * (1 - f) + x[:, j] * f


def _to32(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return np.asarray(x, dtype=np.float32)
    from engine.audio_resampler import resample_audio
    from engine.audio_types import AudioBuffer

    return resample_audio(AudioBuffer(samples=np.asarray(x, dtype=np.float32)[None, :], sample_rate=sr), SR).samples[0]


def embed(paths: Any, audio: np.ndarray, sr: int) -> np.ndarray:
    """Devuelve ``audio`` (mono) con la marca. Si es demasiado corto o faltan los pesos, tal cual."""
    if not available(paths) or audio.shape[0] < MIN_SECONDS * sr:
        return audio
    params = _weights(str(weights_path(paths)))
    x = _to32(audio, sr)
    spec = _stft(x)
    mag = _magnitude(spec)
    res = _layers(mag[:SUBBAND].astype(np.float32), params, "encoder.layers") * _mask(mag)
    marked = mag.copy()
    marked[:SUBBAND] += res
    floor = 20 * np.log10(MAG_MIN)
    db = np.minimum(marked * (-floor + HEADROOM_DB) + floor, 200.0)
    y = _istft(10 ** (db / 20) * np.exp(1j * np.angle(spec)), x.shape[0])
    delta = (y - _istft(spec, x.shape[0])).astype(np.float32)
    if sr != SR:
        from engine.audio_resampler import resample_audio
        from engine.audio_types import AudioBuffer

        delta = resample_audio(AudioBuffer(samples=delta[None, :], sample_rate=SR), sr).samples[0]
    n = min(audio.shape[0], delta.shape[0])
    out = np.asarray(audio, dtype=np.float32).copy()
    out[:n] += delta[:n]
    return out


def detect(paths: Any, audio: np.ndarray, sr: int) -> float:
    """Confianza (0–1) de que ``audio`` lleve la marca."""
    params = _weights(str(weights_path(paths)))
    mag = _magnitude(_stft(_to32(audio, sr)))
    mask = _mask(mag)
    sub = mag[:SUBBAND].astype(np.float32)
    t = sub.shape[1]
    values, weights = [], []
    for name, size in (("slow", int(t * 1.25)), ("normal", t), ("fast", int(t * 0.75))):
        y = _layers(sub if size == t else _resize(sub, size), params, f"decoder.{name}_layers")
        m = mask[np.minimum((np.arange(y.shape[1]) * t / y.shape[1]).astype(int), t - 1)]
        weights.append(float((y[0] * m).sum() / max(1.0, m.sum())))
        values.append(float((y[1] * m).sum() / max(1.0, m.sum())))
    soft = np.exp(np.array(weights) - max(weights))
    return float(np.clip(np.dot(values, soft / soft.sum()), 0.0, 1.0))
