"""Reducción de ruido espectral (Wiener con estimación «decision-directed», en los dos sentidos del tiempo).

La resta espectral de antes suavizaba la ganancia solo hacia delante: cada palabra empezaba con la ganancia todavía
baja (hasta 1,7 dB menos en los primeros 40 ms) y cambiaba también la voz limpia. Como la grabación está en memoria, la
relación señal/ruido se estima hacia delante y hacia atrás y se toma la mayor: los ataques y los finales llegan enteros.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft as sp_fft

from engine.audio_types import AudioBuffer
from engine.dsp.kernels import decision_directed
from engine.dsp.stft import (
    frame_count,
    inverse_chunk,
    iter_spectra,
    overlap_add_chunk,
    overlap_add_norm,
    pad_for_frames,
)


def apply_spectral_denoise(
    buffer: AudioBuffer,
    *,
    amount: float = 0.5,
    smoothing: float = 0.4,
    noise_percentile: float = 12.0,
) -> AudioBuffer:
    """Atenúa ruido estacionario/cuasi-estacionario preservando transitorios vocales.

    Se procesa por bloques de tramas para acotar la memoria en grabaciones largas.
    """
    amt = max(0.0, min(1.0, float(amount)))
    if amt <= 0.01 or buffer.num_samples < 128:
        return buffer.copy()

    smooth = max(0.0, min(0.95, float(smoothing)))
    n_fft, hop = 1024, 256
    win = np.sqrt(np.hanning(n_fft)).astype(np.float32)
    win_sq = win * win
    min_floor = max(0.03, 1.0 - 0.94 * amt)
    memory = 0.94 + 0.05 * smooth / 0.95  # cuánto pesa lo anterior: menos ruido musical
    bias = 0.6 + 0.8 * amt
    percentile = max(5.0, min(40.0, noise_percentile))

    channels = buffer.channels
    padded = [pad_for_frames(ch, n_fft, hop) for ch in buffer.samples]
    lead, total = padded[0][1], padded[0][0].shape[0]
    frames = frame_count(total, n_fft, hop)

    # 1. Energía por trama y 2. perfil de ruido con las tramas más silenciosas. Todos los canales a la vez: con una
    # ganancia común la imagen estéreo no se mueve.
    energy = np.zeros(frames, dtype=np.float64)
    for x_pad, _lead in padded:
        for first, spec in iter_spectra(x_pad, win, hop):
            energy[first : first + spec.shape[0]] += np.mean(_power(spec), axis=1, dtype=np.float64)
    quiet = energy <= np.percentile(energy, percentile)
    noise = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for x_pad, _lead in padded:
        for first, spec in iter_spectra(x_pad, win, hop):
            local = quiet[first : first + spec.shape[0]]
            if np.any(local):
                noise += _power(spec[local]).sum(axis=0, dtype=np.float64)
    noise = np.maximum(noise / max(1, int(np.count_nonzero(quiet))) * bias, 1e-16)

    # 3. Ganancia y reconstrucción, por bloques con un margen de futuro para la pasada hacia atrás.
    views = [sliding_window_view(x_pad, n_fft)[::hop] for x_pad, _lead in padded]
    out = np.zeros((channels, total), dtype=np.float32)
    state = np.ones(n_fft // 2 + 1, dtype=np.float32)
    for first in range(0, frames, _CHUNK):
        count = min(_CHUNK, frames - first)
        specs = [sp_fft.rfft(v[first : first + count + _AHEAD] * win, axis=1, workers=-1) for v in views]
        gamma = np.zeros(specs[0].shape, dtype=np.float32)
        for spec in specs:
            gamma += _power(spec)
        gamma = np.minimum(gamma / noise.astype(np.float32), 1e3)
        gains = np.empty((count, gamma.shape[1]), dtype=np.float32)
        decision_directed(gamma[:count], float(memory), state, gains)
        backward = np.empty_like(gamma)
        decision_directed(gamma[::-1], float(memory), np.ones_like(state), backward)
        gain = np.maximum(np.maximum(gains, backward[::-1][:count]), min_floor)
        for ch, spec in enumerate(specs):
            recon = inverse_chunk(spec[:count] * gain, n_fft)
            recon *= win
            overlap_add_chunk(out[ch], recon, first, hop)
    norm = np.maximum(overlap_add_norm(total, win_sq, hop, frames), 1e-6)
    out /= norm
    return AudioBuffer(samples=out[:, lead : lead + buffer.num_samples], sample_rate=buffer.sample_rate)


_CHUNK = 4096
_AHEAD = 128  # tramas de futuro (0,7 s): a partir de ahí la pasada hacia atrás ya no recuerda nada


def _power(spec: np.ndarray) -> np.ndarray:
    return (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
