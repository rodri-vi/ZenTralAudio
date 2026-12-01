"""Resumen de entrega: sonoridad integrada (LUFS) y pico real (dBTP) de un audio o archivo."""

from __future__ import annotations

import math

import numpy as np

from core.i18n import decimal_mark
from engine.dsp.loudness import integrated_loudness
from engine.dsp.safety_limiter import measure_true_peak_db


def _fmt(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return f"— {unit}"
    return f"{value:.1f}".replace(".", decimal_mark()).replace("-", "−") + f" {unit}"


def describe(samples: np.ndarray, sample_rate: int) -> str:
    """«−16,0 LUFS · −1,0 dBTP» (cadena vacía si no hay audio)."""
    x = np.asarray(samples)
    if x.size == 0:
        return ""
    return f"{_fmt(integrated_loudness(x, sample_rate), 'LUFS')} · {_fmt(measure_true_peak_db(x), 'dBTP')}"
