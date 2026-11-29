"""Diagnóstico automático: medidas, recomendación, nota de calidad y barra de la interfaz."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, sosfilt

from engine.analysis import diagnostics as diag
from engine.analysis.quality import QualityScore, is_available, score_quality
from engine.audio_types import AudioBuffer

SR = 48000


def _speech(seconds: float = 8.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Voz sintética rica en armónicos con pausas (síncopas de 0,25 s)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 130 + 30 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum((0.4 / k) * np.sin(k * phase) for k in range(1, 40))
    hiss = rng.standard_normal(t.size) * 0.05  # fricativas: energía de alta frecuencia
    gate = (np.sin(2 * np.pi * 1.2 * t) > 0.1).astype(float)
    room_tone = rng.standard_normal(t.size) * 1e-4  # una grabación real nunca es silencio digital
    return ((voiced + hiss) * gate * 0.3 + room_tone).astype(np.float32)


@pytest.mark.unit
def test_bandwidth_detects_telephone_and_full_band() -> None:
    x = _speech()
    phone = sosfilt(butter(10, 3600, fs=SR, output="sos"), x)
    assert diag.effective_bandwidth(phone, SR) < 5000
    assert diag.effective_bandwidth(x, SR) > 10000


@pytest.mark.unit
def test_clipping_and_hum_detection() -> None:
    x = _speech() * 8.0
    clipped = np.clip(x, -1.0, 1.0)[np.newaxis, :]
    assert diag.clipping_events(clipped) > 10
    assert diag.clipping_events(_speech()[np.newaxis, :]) == 0

    t = np.arange(SR * 8) / SR
    hum = sum(0.02 / k * np.sin(2 * np.pi * 50 * k * t) for k in (1, 2, 3))
    assert diag.hum_frequency((_speech() + hum).astype(np.float32), SR) == 50.0
    assert diag.hum_frequency(_speech(), SR) is None


@pytest.mark.unit
def test_rt60_estimate_tracks_room_size() -> None:
    from environments.acoustic_simulator import build_algorithmic_room_ir

    x = _speech(12.0)
    estimates = []
    for rt in (0.3, 0.8):
        ir = build_algorithmic_room_ir(SR, room_size=60, decay_s=rt, damping=30).samples[0]
        wet = fftconvolve(x, ir)[: x.shape[0]]
        mix = 0.5 * x / np.abs(x).max() + 0.5 * wet / np.abs(wet).max()
        estimates.append(diag.estimate_rt60(mix.astype(np.float32), SR))
    assert estimates[0] < estimates[1]
    assert 0.15 < estimates[0] < 0.6 and 0.5 < estimates[1] < 1.3


@pytest.mark.unit
def test_report_and_recommendations() -> None:
    phone = sosfilt(butter(10, 3600, fs=SR, output="sos"), _speech()).astype(np.float32)
    report = diag.analyze_recording(AudioBuffer(samples=np.stack([phone, phone]), sample_rate=SR), codec_name="MP3")
    keys = {f.key for f in report.findings}
    assert {"bandwidth", "dual_mono", "codec"} <= keys
    assert report.recommendation.model_id == "studio_enhance"
    assert report.worst_severity() == "problem"

    clean = _speech()
    rng = np.random.default_rng(1)
    noisy = (clean + rng.standard_normal(clean.size).astype(np.float32) * 0.03)[np.newaxis, :]
    rec = diag.analyze_recording(AudioBuffer(samples=noisy, sample_rate=SR)).recommendation
    assert rec.model_id == "deepfilternet3"

    clipped = np.clip(clean * 6.0, -1, 1)[np.newaxis, :]
    assert diag.analyze_recording(AudioBuffer(samples=clipped, sample_rate=SR)).recommendation.model_id == "voicefixer"


@pytest.mark.unit
def test_quality_score_flags_noise_mixed_with_voice() -> None:
    buf = AudioBuffer(samples=_speech()[np.newaxis, :], sample_rate=SR)
    report = diag.analyze_recording(buf, quality=QualityScore(overall=2.1, speech=2.8, background=2.5))
    titles = {f.title for f in report.findings}
    assert "Ruido mezclado con la voz" in titles and "Voz degradada" in titles


@pytest.mark.unit
@pytest.mark.skipif(not is_available(), reason="onnxruntime o el modelo DNSMOS no están disponibles")
def test_quality_score_ranks_clean_above_noisy() -> None:
    clean = _speech(10.0, sr=16000)
    noisy = clean + np.random.default_rng(2).standard_normal(clean.size).astype(np.float32) * 0.08
    a = score_quality(AudioBuffer(samples=clean[np.newaxis, :], sample_rate=16000))
    b = score_quality(AudioBuffer(samples=noisy[np.newaxis, :], sample_rate=16000))
    assert a is not None and b is not None
    assert 1.0 <= b.overall <= 5.0 and 1.0 <= a.overall <= 5.0
    assert a.background > b.background


@pytest.mark.unit
def test_diagnostics_bar_shows_scores_and_emits_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.widgets.diagnostics_bar import DiagnosticsBar

    app = QApplication.instance() or QApplication([])
    bar = DiagnosticsBar()
    report = SimpleNamespace(
        findings=[diag.Finding("bandwidth", "Calidad telefónica", "detalle", "problem")],
        recommendation=diag.Recommendation("studio_enhance", "podcast_enhance", ["motivo"]),
    )
    bar.set_report(report, QualityScore(3.2, 3.5, 4.0), "Studio Enhance", "Podcast Enhance")
    bar.set_quality_after(QualityScore(3.6, 3.8, 4.2))
    text = bar._quality_lbl.text()
    assert "3,2" in text and "3,6" in text and "+0,4" in text
    emitted: list[tuple[str, str]] = []
    bar.apply_recommendation_requested.connect(lambda m, p: emitted.append((m, p)))
    bar._apply()
    assert emitted == [("studio_enhance", "podcast_enhance")]
    assert "Calidad telefónica" in bar.details_html()
    bar.clear()
    assert not bar._apply_btn.isEnabled()
    app.processEvents()
