"""Conversión controlada de frecuencia de muestreo preservando alineación temporal."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

from core.i18n import tr
from engine.audio_types import AudioBuffer


def resample_audio(
    buffer: AudioBuffer,
    target_sample_rate: int,
    *,
    target_length: int | None = None,
) -> AudioBuffer:
    """Convierte la frecuencia de muestreo usando soxr (HQ) o resample_poly como respaldo.

    Si se indica `target_length`, ajusta exactamente el número final de muestras
    para evitar desfases de longitud en mezclas dry/wet tras un ciclo ida/vuelta.
    """
    src_sr = buffer.sample_rate
    dst_sr = int(target_sample_rate)
    if dst_sr <= 0:
        raise ValueError(tr("Frecuencia destino inválida: {0}").format(dst_sr))

    if src_sr == dst_sr:
        out = buffer.samples.copy()
    else:
        try:
            import soxr

            # soxr espera forma (frames, channels)
            resampled = soxr.resample(buffer.samples.T, src_sr, dst_sr, quality="HQ")
            out = np.asarray(resampled.T, dtype=np.float32)
        except ImportError:
            gcd = math.gcd(src_sr, dst_sr)
            up = dst_sr // gcd
            down = src_sr // gcd
            out = np.asarray(resample_poly(buffer.samples, up=up, down=down, axis=1), dtype=np.float32)

    if out.ndim == 1:
        out = out[np.newaxis, :]

    if target_length is not None and target_length > 0:
        cur_len = out.shape[1]
        if cur_len > target_length:
            out = out[:, :target_length]
        elif cur_len < target_length:
            pad = target_length - cur_len
            out = np.pad(out, ((0, 0), (0, pad)), mode="constant")

    return AudioBuffer(samples=out, sample_rate=dst_sr)
