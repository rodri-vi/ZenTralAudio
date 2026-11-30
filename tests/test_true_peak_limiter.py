"""Limitador de salida true peak: techo real, sin escalones de ganancia y bloques sin costuras."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import resample_poly

from engine.audio_types import AudioBuffer
from engine.dsp import safety_limiter
from engine.dsp.safety_limiter import apply_safety_limiter, measure_true_peak_db

SR = 48000


def _true_peak_8x_db(x: np.ndarray, trim: int = 0) -> float:
    """Referencia independiente: sobremuestreo ×8 (lejos de los bordes del recorte)."""
    peaks = []
    for ch in np.atleast_2d(x):
        up = resample_poly(ch.astype(np.float64), 8, 1)
        peaks.append(np.max(np.abs(up[trim * 8 : len(up) - trim * 8])))
    return float(20 * np.log10(max(peaks)))


def _speech_like(seconds: float = 3.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    syllables = (np.sin(2 * np.pi * 3.0 * t) > 0.2).astype(np.float64)
    voice = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f, a in
                ((150, 0.5), (300, 0.3), (2400, 0.15), (5200, 0.08), (9000, 0.05)))
    clicks = np.zeros(n)
    clicks[rng.integers(0, n, 30)] = rng.uniform(-1, 1, 30)  # plosivas / golpes
    return ((voice * syllables + clicks) * 0.9).astype(np.float32)[None]


@pytest.mark.unit
def test_inter_sample_peaks_are_limited() -> None:
    """Seno a fs/4 con fase 45°: las muestras quedan a −3 dB pero el pico real es 0 dBTP."""
    t = np.arange(SR)
    x = (0.99 * np.sin(2 * np.pi * t / 4 + np.pi / 4)).astype(np.float32)[None]
    assert 20 * np.log10(np.max(np.abs(x))) < -3.0  # un limitador «de muestras» no haría nada
    out = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=SR), ceiling_db=-1.0).samples
    assert _true_peak_8x_db(out, trim=4000) <= -1.0


@pytest.mark.unit
def test_speech_like_signal_respects_the_true_peak_ceiling() -> None:
    x = _speech_like() * np.float32(10 ** (8 / 20))
    out = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=SR), ceiling_db=-1.0).samples
    assert _true_peak_8x_db(out) <= -1.0 + 0.02
    assert measure_true_peak_db(out) <= -1.0
    assert np.max(np.abs(out)) <= 10 ** (-1 / 20)


@pytest.mark.unit
def test_gain_reduction_ramps_in_instead_of_stepping() -> None:
    """Un golpe aislado no debe provocar un salto instantáneo de ganancia (distorsión)."""
    base = (0.05 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)).astype(np.float32)
    x = base.copy()
    x[SR // 2] = 1.0
    out = apply_safety_limiter(AudioBuffer(samples=x[None], sample_rate=SR), ceiling_db=-1.0).samples[0]
    safe = np.abs(base) > 0.01
    gain = np.ones_like(base)
    gain[safe] = out[safe] / base[safe]
    region = slice(SR // 2 - 400, SR // 2 + 400)
    steps = np.abs(np.diff(gain[region][safe[region]]))
    assert gain[region].min() < 0.97  # sí reduce alrededor del golpe
    assert steps.max() < 0.02  # pero en rampa (antes: un escalón del 100 % de la reducción)


@pytest.mark.unit
def test_quiet_signal_is_returned_untouched() -> None:
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)).astype(np.float32)[None]
    out = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=SR), ceiling_db=-1.0).samples
    np.testing.assert_array_equal(out, x)


@pytest.mark.unit
def test_block_processing_has_no_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _speech_like(4.0, seed=3) * np.float32(10 ** (10 / 20))
    whole = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=SR), ceiling_db=-1.0).samples
    monkeypatch.setattr(safety_limiter, "BLOCK_SECONDS", 0.37)
    blocks = apply_safety_limiter(AudioBuffer(samples=x, sample_rate=SR), ceiling_db=-1.0).samples
    np.testing.assert_allclose(blocks, whole, atol=1e-5)


@pytest.mark.unit
def test_numpy_fallback_matches_numba_kernel() -> None:
    from engine.dsp import kernels

    x = _speech_like(1.0, seed=5)[:, :20000]
    x = np.vstack([x, -0.8 * x]).astype(np.float32)
    cand = np.arange(0, 19999, 7, dtype=np.int64)
    env_a = np.max(np.abs(x), axis=0).astype(np.float32)
    env_b = env_a.copy()
    kernels._numpy_true_peak_scan(x, cand, safety_limiter._KERNEL, env_a)  # noqa: SLF001
    kernels.true_peak_scan(x, cand, safety_limiter._KERNEL, env_b)
    np.testing.assert_allclose(env_a, env_b, rtol=1e-4, atol=1e-6)
