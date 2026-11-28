"""Modo Studio Enhance: sonoridad BS.1770, preset y adaptador encadenado."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.audio_types import AudioBuffer
from engine.dsp.loudness import integrated_loudness, normalize_loudness
from engine.processing_graph import PipelineConfig
from engine.processing_pipeline import ProcessingPipeline


def _speechish(seconds: float = 6.0, sr: int = 48000, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    env = (np.sin(2 * np.pi * 1.5 * t) > -0.3).astype(float)
    return (level * env * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.mark.unit
def test_loudness_meter_matches_reference_values() -> None:
    sr = 48000
    t = np.arange(sr * 5) / sr
    sine = np.sin(2 * np.pi * 997 * t)
    # Referencia EBU Tech 3341: seno 997 Hz a 0 dBFS en un canal ≈ −3,01 LUFS.
    assert abs(integrated_loudness(sine, sr) - (-3.01)) < 0.5
    # 20 dB menos de nivel => 20 LU menos.
    assert abs(integrated_loudness(sine * 0.1, sr) - integrated_loudness(sine, sr) + 20.0) < 0.05
    # El silencio no tiene sonoridad medible.
    assert integrated_loudness(np.zeros(sr * 2), sr) == float("-inf")


@pytest.mark.unit
@pytest.mark.parametrize("target", [-16.0, -23.0])
def test_normalize_loudness_hits_target(target: float) -> None:
    x = _speechish(level=0.05)
    out = normalize_loudness(AudioBuffer(samples=np.stack([x, x]), sample_rate=48000), target_lufs=target)
    assert abs(integrated_loudness(out.samples, 48000) - target) < 0.1


@pytest.mark.unit
def test_pipeline_applies_loudness_then_limiter(portable_paths) -> None:
    x = _speechish(level=0.02)
    source = AudioBuffer(samples=np.stack([x, x]), sample_rate=48000)
    config = PipelineConfig(
        ai_enabled=False,
        intensity=100,
        advanced_params={"nr_enabled": False, "comp_enabled": False, "loudnorm_enabled": True, "loudnorm_target": -16.0},
    )
    out = ProcessingPipeline().render(source, config, paths=portable_paths)
    assert abs(integrated_loudness(out.samples, 48000) - (-16.0)) < 1.0
    assert np.abs(out.samples).max() <= 10 ** (-1.0 / 20.0) + 1e-6


@pytest.mark.unit
def test_podcast_enhance_preset_avoids_dry_mix_and_heavy_dsp(portable_paths) -> None:
    from presets.preset_manager import PresetManager

    preset = PresetManager(portable_paths).get_by_id("podcast_enhance")
    assert preset is not None
    assert preset["intensity"] == 100
    params = preset["params"]
    assert params["loudnorm_enabled"] is True and params["loudnorm_target"] == -16.0
    assert params["nr_enabled"] is False
    assert params["vocal_presence"] == 0.0 and params["vocal_clarity"] == 0.0
    # Medido con DNSMOS: EQ (−0,11) y compresor (−0,05) empeoraban la voz reconstruida.
    assert params["comp_enabled"] is False
    assert params["eq_hp_freq"] <= 22 and params["eq_lp_freq"] >= 24000


@pytest.mark.unit
def test_studio_enhance_chains_denoiser_then_generative_stage(monkeypatch: pytest.MonkeyPatch, portable_paths) -> None:
    from models import studio_enhance_adapter as mod
    from models.model_manager import ModelManager

    adapter = mod.StudioEnhanceAdapter(portable_paths, ModelManager(portable_paths))
    calls: list[str] = []
    closed: list[object] = []

    monkeypatch.setattr(adapter, "is_ready_for_inference", lambda: True)
    monkeypatch.setattr(
        adapter._denoiser,
        "process",
        lambda buf, params, **kw: calls.append(f"denoise:{buf.channels}:{buf.sample_rate}")
        or AudioBuffer(samples=buf.samples * 0.5, sample_rate=buf.sample_rate),
    )
    monkeypatch.setattr(mod, "find_isolated_python", lambda *_a, **_k: Path("/fake/python"))
    monkeypatch.setattr(mod, "shutdown_isolated_workers", lambda exe=None: closed.append(exe))

    def fake_run(**kwargs):
        calls.append(f"enhance:{kwargs['model_id']}:{kwargs['buffer'].sample_rate}")
        assert kwargs["params"]["model_enhance_seed"] == 0
        return AudioBuffer(samples=kwargs["buffer"].samples, sample_rate=kwargs["buffer"].sample_rate)

    monkeypatch.setattr(mod, "run_in_isolated_subprocess", fake_run)
    x = _speechish(seconds=14.0, sr=16000)
    out = adapter.process(AudioBuffer(samples=np.stack([x, x * 0.5]), sample_rate=16000), {})
    assert calls[0] == "denoise:1:16000"  # mezcla mono antes de limpiar
    assert all(c == "enhance:resemble_enhance:44100" for c in calls[1:]) and len(calls) >= 3  # por segmentos
    assert out.sample_rate == 44100 and out.channels == 2
    np.testing.assert_array_equal(out.samples[0], out.samples[1])
    assert len(closed) == 2  # libera el denoiser y el generativo
    assert abs(out.num_samples / 44100 - 14.0) < 0.01
    assert math.isfinite(float(np.abs(out.samples).max()))


@pytest.mark.unit
def test_worker_supports_resemble_without_real_deepspeed() -> None:
    root = Path(__file__).resolve().parent.parent / "models" / "isolated_runners"
    source = (root / "worker_entry.py").read_text(encoding="utf-8")
    assert '"resemble_enhance"' in source and "manual_seed" in source
    assert (root / "stubs" / "deepspeed" / "__init__.py").is_file()


@pytest.mark.unit
def test_selecting_studio_enhance_switches_to_its_preset() -> None:
    from app.app_controller import AppController

    pick = AppController._preset_for_model
    assert pick("studio_enhance", "studio_voice") == "podcast_enhance"
    assert pick("deepfilternet3", "podcast_enhance") == "studio_voice"
    assert pick("deepfilternet3", "noise_removal") == "noise_removal"
