"""Medidor de sonoridad conforme a BS.1770 / EBU Tech 3341 y calidad de la exportación."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter

from engine.audio_types import AudioBuffer
from engine.dsp.loudness import (
    _biquad_high_pass,
    _biquad_high_shelf,
    integrated_loudness,
)


def _sine(freq: float, dbfs: float, seconds: float, sr: int) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.unit
def test_k_weighting_matches_the_published_48k_coefficients() -> None:
    b, a = _biquad_high_shelf(48000)
    np.testing.assert_allclose(b, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-9)
    np.testing.assert_allclose(a, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-9)
    b, a = _biquad_high_pass(48000)
    np.testing.assert_allclose(b, [1.0, -2.0, 1.0])
    np.testing.assert_allclose(a, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("level", [-23.0, -33.0])
def test_ebu_tech_3341_stereo_sine_reads_its_level(sr: int, level: float) -> None:
    """EBU Tech 3341, casos 1 y 2: seno de 1 kHz en estéreo a −23/−33 dBFS → −23/−33 LUFS (±0,1)."""
    s = _sine(1000.0, level, 20.0, sr)
    assert integrated_loudness(np.stack([s, s]), sr) == pytest.approx(level, abs=0.1)


@pytest.mark.unit
def test_chunked_meter_matches_a_whole_signal_reference() -> None:
    """La medición por trozos (memoria acotada) da lo mismo que filtrar la señal entera."""
    sr = 8000
    rng = np.random.default_rng(3)
    n = sr * 150  # 150 s: varios trozos de 60 s
    env = 0.05 + 0.3 * (np.sin(2 * np.pi * np.arange(n) / (sr * 7)) > 0)
    x = (rng.standard_normal((2, n)) * env).astype(np.float32)

    b1, a1 = _biquad_high_shelf(sr)
    b2, a2 = _biquad_high_pass(sr)
    w = lfilter(b2, a2, lfilter(b1, a1, x.astype(np.float64), axis=1), axis=1)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    starts = np.arange(1 + (n - block) // hop) * hop
    cum = np.concatenate([np.zeros((2, 1)), np.cumsum(w ** 2, axis=1)], axis=1)
    power = ((cum[:, starts + block] - cum[:, starts]) / block).sum(axis=0)
    loud = -0.691 + 10 * np.log10(power)
    gated = power[loud > -70]
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    reference = -0.691 + 10 * np.log10(power[(loud > -70) & (loud > rel)].mean())
    assert integrated_loudness(x, sr) == pytest.approx(reference, abs=1e-6)


@pytest.mark.unit
def test_16_bit_export_is_dithered_and_reproducible(tmp_path: Path) -> None:
    """Un seno muy suave sin dither se convierte en distorsión; con TPDF queda como ruido."""
    from engine.audio_io import write_audio

    sr = 48000
    quiet = _sine(1000.0, -84.0, 2.0, sr)[None]  # ~2 LSB de pico a 16 bits
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    write_audio(AudioBuffer(samples=quiet, sample_rate=sr), a, export_format="wav", bit_depth=16)
    write_audio(AudioBuffer(samples=quiet, sample_rate=sr), b, export_format="wav", bit_depth=16)
    assert a.read_bytes() == b.read_bytes()  # mismo archivo dos veces (semilla fija)

    data, _ = sf.read(str(a), dtype="float64")
    spectrum = np.abs(np.fft.rfft(data * np.hanning(data.size)))
    freqs = np.fft.rfftfreq(data.size, 1 / sr)
    fundamental = spectrum[np.argmin(np.abs(freqs - 1000))]
    harmonics = max(spectrum[np.argmin(np.abs(freqs - h * 1000))] for h in (3, 5, 7))
    # Truncado sin dither, el 3.er armónico queda a ~−10 dB de la fundamental; con dither no hay armónicos.
    assert 20 * np.log10(harmonics / fundamental) < -30


@pytest.mark.unit
def test_verification_does_not_decode_the_whole_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import engine.audio_io as audio_io

    def _boom(*_a, **_k):  # noqa: ANN002, ANN003
        raise AssertionError("la verificación no debe cargar el archivo completo")

    monkeypatch.setattr(audio_io, "load_audio", _boom)
    x = _sine(440.0, -6.0, 3.0, 44100)
    meta = audio_io.write_audio(AudioBuffer(samples=np.stack([x, x]), sample_rate=44100), tmp_path / "o.flac",
                                export_format="flac", bit_depth=24)
    assert meta.sample_rate == 44100 and meta.channels == 2 and meta.num_samples == x.size


@pytest.mark.unit
def test_export_reports_loudness_and_true_peak(tmp_path: Path, portable_paths, default_settings) -> None:
    from app.dialogs.export_dialog import ExportRequest
    from engine.export_engine import export_with_pipeline

    sr = 48000
    x = (_sine(300.0, -12.0, 4.0, sr) * (np.arange(4 * sr) % sr < 0.7 * sr)).astype(np.float32)
    state = {"model_id": "deepfilternet3", "ai_enabled": False, "intensity": 0,
             "advanced_params": {"loudnorm_enabled": True, "loudnorm_target": -16.0}}
    req = ExportRequest(output_path=tmp_path / "out.wav", export_format="wav", sample_rate=sr, bit_depth=24,
                        mp3_bitrate_kbps=320, channels=1, include_environment=False, allow_overwrite=False)
    report: dict = {}
    export_with_pipeline(x[None], sr, state, req, portable_paths, default_settings, report=report)
    assert report["summary"].startswith("−16,0 LUFS") and report["summary"].endswith("dBTP")


@pytest.mark.unit
def test_loudness_summary_format() -> None:
    from engine.dsp.loudness_report import describe

    assert describe(np.zeros((1, 0), np.float32), 48000) == ""
    text = describe(np.zeros((1, 48000), np.float32), 48000)
    assert text == "— LUFS · — dBTP"


@pytest.mark.unit
@pytest.mark.parametrize("target", [-23.0, -14.0])
def test_delivery_loudness_chosen_at_export(tmp_path: Path, portable_paths, default_settings, target: float) -> None:
    from app.app_controller import apply_delivery_loudness
    from app.dialogs.export_dialog import ExportRequest
    from engine.dsp.safety_limiter import measure_true_peak_db
    from engine.export_engine import export_with_pipeline

    sr = 48000
    x = (_sine(300.0, -20.0, 6.0, sr) * (np.arange(6 * sr) % sr < 0.7 * sr)).astype(np.float32)
    state = {"model_id": "deepfilternet3", "ai_enabled": False, "intensity": 0,
             "advanced_params": {"match_loudness": True}}
    apply_delivery_loudness(state, target)
    out = tmp_path / f"entrega{int(target)}.wav"
    req = ExportRequest(output_path=out, export_format="wav", sample_rate=sr, bit_depth=24, mp3_bitrate_kbps=320,
                        channels=1, include_environment=False, allow_overwrite=False, loudness_target=target)
    export_with_pipeline(x[None], sr, state, req, portable_paths, default_settings)
    data, _ = sf.read(str(out), dtype="float32", always_2d=True)
    assert integrated_loudness(data.T, sr) == pytest.approx(target, abs=0.3)
    assert measure_true_peak_db(data.T) <= -1.0 + 0.01


@pytest.mark.unit
def test_delivery_loudness_none_keeps_the_preview_state() -> None:
    from app.app_controller import apply_delivery_loudness

    state = {"advanced_params": {"loudnorm_enabled": False}}
    apply_delivery_loudness(state, None)
    assert state == {"advanced_params": {"loudnorm_enabled": False}}
