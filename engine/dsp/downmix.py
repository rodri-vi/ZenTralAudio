"""Estéreo a mono: lo primero de la cadena, antes de cualquier edición o proceso."""

from __future__ import annotations

import numpy as np

CANCEL_RATIO = 0.25  # por debajo de esto, sumar los canales se lleva casi toda la señal


def downmix(samples: np.ndarray) -> np.ndarray:
    """Media de los canales, en forma ``(1, n)``. La media no puede saturar."""
    if samples.shape[0] == 1:
        return samples
    return np.mean(samples, axis=0, keepdims=True, dtype=np.float32)


def conform_channels(samples: np.ndarray, channels: int) -> np.ndarray:
    """Fragmento con los canales pedidos: media hacia mono, copia hacia estéreo."""
    if samples.shape[0] == channels:
        return samples
    mono = downmix(samples)
    return mono if channels == 1 else np.repeat(mono, channels, axis=0)


def cancels(samples: np.ndarray, mono: np.ndarray) -> bool:
    """¿Están los canales en contrafase (al sumarlos se anula la voz)?"""
    if samples.shape[0] < 2 or samples.shape[1] == 0:
        return False
    power = float(np.mean([np.mean(np.square(ch, dtype=np.float32), dtype=np.float64) for ch in samples]))
    mixed = float(np.mean(np.square(mono), dtype=np.float64))
    return power > 1e-10 and mixed < power * CANCEL_RATIO**2
