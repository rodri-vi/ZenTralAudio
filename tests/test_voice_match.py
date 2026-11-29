"""Igualar voces: huella de referencia, corrección de timbre, volumen y sala."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from engine.audio_types import AudioBuffer
from engine.dsp.loudness import integrated_loudness
from engine.dsp.voice_match import apply_tonal_match, room_match_mix, tonal_curve, voice_profile
from engine.processing_graph import PipelineConfig
from engine.processing_pipeline import ProcessingPipeline

SR = 48000


def _voice(seconds: float = 10.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120 + 25 * np.sin(2 * np.pi * 0.4 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = sum((0.4 / k) * np.sin(k * phase) for k in range(1, 60))
    sig = (voiced + rng.standard_normal(t.size) * 0.04) * (np.sin(2 * np.pi * 1.1 * t) > 0.0)
    return (0.25 * sig + rng.standard_normal(t.size) * 1e-4).astype(np.float32)


def _bright(x: np.ndarray) -> np.ndarray:
    """Otra voz: micrófono brillante (+agudos) y sin graves."""
    hp = sosfilt(butter(2, 200, "highpass", fs=SR, output="sos"), x)
    hf = sosfilt(butter(2, 3000, "highpass", fs=SR, output="sos"), x)
    return (hp + 1.5 * hf).astype(np.float32)


@pytest.mark.unit
def test_profile_is_json_serialisable_and_measures_loudness() -> None:
    ref = AudioBuffer(samples=_voice()[None, :] * 0.5, sample_rate=SR)
    profile = voice_profile(ref, name="presentador.wav")
    assert json.loads(json.dumps(profile))["name"] == "presentador.wav"
    assert abs(profile["lufs"] - integrated_loudness(ref.samples, SR)) < 0.05
    assert len(profile["centers"]) == len(profile["levels"]) > 20


@pytest.mark.unit
def test_tonal_match_moves_voice_towards_reference() -> None:
    reference = AudioBuffer(samples=_bright(_voice(seed=1))[None, :], sample_rate=SR)
    target = AudioBuffer(samples=_voice(seed=2)[None, :], sample_rate=SR)
    profile = voice_profile(reference)
    centers, ref_curve = tonal_curve(reference.samples, SR)

    def distance(buf: AudioBuffer) -> float:
        _, curve = tonal_curve(buf.samples, SR)
        band = (centers > 80) & (centers < 12000)
        return float(np.sqrt(np.mean((curve[band] - ref_curve[band]) ** 2)))

    before = distance(target)
    matched = apply_tonal_match(target, profile, amount=1.0)
    half = apply_tonal_match(target, profile, amount=0.5)
    assert matched.samples.shape == target.samples.shape
    assert np.isfinite(matched.samples).all()
    assert distance(matched) < before * 0.5
    assert distance(matched) < distance(half) < before
    # Fase lineal y retardo compensado: la voz no se desplaza en el tiempo.
    corr = np.correlate(matched.samples[0, :48000], target.samples[0, :48000], mode="full")
    assert abs(int(np.argmax(np.abs(corr))) - (48000 - 1)) <= 2


@pytest.mark.unit
def test_room_match_only_adds_reverb_when_reference_is_wetter() -> None:
    dry = AudioBuffer(samples=_voice()[None, :], sample_rate=SR)
    assert room_match_mix({"rt60": 0.12}, dry) is None
    decay, mix = room_match_mix({"rt60": 0.8}, dry)
    assert decay == pytest.approx(0.8) and 6.0 <= mix <= 35.0


@pytest.mark.unit
def test_pipeline_matches_tone_and_loudness_without_recomputing_voice(portable_paths, monkeypatch) -> None:
    reference = AudioBuffer(samples=_bright(_voice(seed=3))[None, :] * 0.3, sample_rate=SR)
    profile = voice_profile(reference)
    source = AudioBuffer(samples=np.stack([_voice(seed=4)] * 2), sample_rate=SR)
    pipe = ProcessingPipeline()
    base = {"nr_enabled": False, "comp_enabled": False}
    pipe.render(source, PipelineConfig(ai_enabled=False, intensity=100, advanced_params=dict(base)), paths=portable_paths)

    calls = {"dsp": 0}
    real = ProcessingPipeline._run_dsp_stage
    monkeypatch.setattr(ProcessingPipeline, "_run_dsp_stage",
                        staticmethod(lambda v, c: calls.__setitem__("dsp", calls["dsp"] + 1) or real(v, c)))
    params = dict(base, match_enabled=True, match_profile=profile, match_amount=1.0)
    out = pipe.render(source, PipelineConfig(ai_enabled=False, intensity=100, advanced_params=params), paths=portable_paths)
    assert calls["dsp"] == 0, "igualar no debe repetir la etapa vocal"
    assert abs(integrated_loudness(out.samples, SR) - profile["lufs"]) < 1.0
    _, ref_curve = tonal_curve(reference.samples, SR)
    centers, out_curve = tonal_curve(out.samples, SR)
    _, src_curve = tonal_curve(source.samples, SR)
    band = (centers > 80) & (centers < 12000)
    assert np.sqrt(np.mean((out_curve - ref_curve)[band] ** 2)) < np.sqrt(np.mean((src_curve - ref_curve)[band] ** 2))
