"""Tira de canal (DINÁMICA Y EQ): cada procesador hace lo que dice y la cadena lo aplica."""

from __future__ import annotations

import numpy as np
import pytest

from engine.audio_types import AudioBuffer
from engine.dsp.channel_strip import (
    DEFAULTS,
    apply_channel_strip,
    eq_response,
    is_active,
    preset_params,
)

SR = 48000


def _sine(f: float, amp: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)[None, :]


def _rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def _strip(**over) -> dict:  # noqa: ANN003
    p = dict(DEFAULTS, enabled=True, comp_enabled=False, lim_enabled=False)
    p.update(over)
    return p


@pytest.mark.unit
def test_bypass_returns_the_signal_untouched() -> None:
    buf = AudioBuffer(samples=_sine(440, 0.5), sample_rate=SR)
    assert apply_channel_strip(buf, dict(preset_params("Radio"), enabled=False)) is buf


@pytest.mark.unit
def test_factory_strip_is_on_but_does_not_touch_the_sound() -> None:
    """Activa de serie, y aun así un archivo recién abierto suena tal cual."""
    assert DEFAULTS["enabled"] is True and not is_active(DEFAULTS) and not is_active({})
    buf = AudioBuffer(samples=_sine(440, 0.99), sample_rate=SR)
    assert apply_channel_strip(buf, dict(DEFAULTS)) is buf
    assert apply_channel_strip(buf, preset_params("Neutro")) is buf


@pytest.mark.unit
@pytest.mark.parametrize("move", [
    {"hp_freq": 80.0}, {"lp_freq": 12000.0}, {"low_gain": 0.5}, {"mid1_gain": -0.5}, {"mid2_gain": 0.5},
    {"high_gain": -0.5}, {"gate_enabled": True}, {"exp_enabled": True}, {"comp_threshold": -20.0},
    {"comp_knee": 18.0}, {"comp_makeup": 1.0}, {"lim_drive": 1.0}, {"lim_ceiling": -3.0}, {"output_gain": -1.0},
])
def test_any_move_from_factory_is_heard(move: dict) -> None:
    from engine.dsp.realtime_strip import parameter_vector

    p = dict(DEFAULTS, **move)
    assert is_active(p) and not is_active(dict(p, enabled=False))
    buf = AudioBuffer(samples=_sine(440, 0.9) + _sine(60, 0.05) + _sine(14000, 0.04), sample_rate=SR)
    if not {"gate_enabled", "exp_enabled"} & set(move):  # con señal fuerte, puerta y expansor no actúan
        assert not np.allclose(apply_channel_strip(buf, p).samples, buf.samples, atol=1e-5)
    if not {"hp_freq", "lp_freq", "low_gain", "mid1_gain", "mid2_gain", "high_gain"} & set(move):
        assert not np.array_equal(parameter_vector(p, SR, 64), parameter_vector(DEFAULTS, SR, 64))


@pytest.mark.unit
def test_eq_bands_and_filters() -> None:
    low = AudioBuffer(samples=_sine(60, 0.3), sample_rate=SR)
    mid = AudioBuffer(samples=_sine(3000, 0.3), sample_rate=SR)
    hp = apply_channel_strip(low, _strip(hp_freq=200.0))
    assert _rms_db(hp.samples) < _rms_db(low.samples) - 15  # paso alto quita los 60 Hz
    boost = apply_channel_strip(mid, _strip(mid2_freq=3000.0, mid2_gain=6.0))
    assert _rms_db(boost.samples) - _rms_db(mid.samples) == pytest.approx(6.0, abs=0.6)
    freqs = np.array([3000.0, 300.0])
    resp = eq_response(_strip(mid2_freq=3000.0, mid2_gain=6.0), SR, freqs)
    assert resp[0] == pytest.approx(6.0, abs=0.5) and abs(resp[1]) < 1.0


@pytest.mark.unit
def test_gate_closes_on_quiet_parts_and_opens_on_speech() -> None:
    quiet = _sine(200, 10 ** (-70 / 20), 0.5)
    loud = _sine(200, 0.3, 0.5)
    x = np.concatenate([loud, quiet, loud], axis=1)
    out = apply_channel_strip(AudioBuffer(samples=x, sample_rate=SR),
                              _strip(gate_enabled=True, gate_threshold=-50.0, gate_range=40.0)).samples
    mid = slice(int(0.7 * SR), int(0.9 * SR))
    assert _rms_db(out[:, mid]) < _rms_db(x[:, mid]) - 30
    assert abs(_rms_db(out[:, int(1.2 * SR):int(1.4 * SR)]) - _rms_db(loud)) < 1.0


@pytest.mark.unit
def test_expander_is_gentler_than_the_gate() -> None:
    quiet = _sine(200, 10 ** (-50 / 20), 0.6)
    x = np.concatenate([_sine(200, 0.3, 0.4), quiet], axis=1)
    out = apply_channel_strip(AudioBuffer(samples=x, sample_rate=SR),
                              _strip(exp_enabled=True, exp_threshold=-40.0, exp_ratio=2.0)).samples
    seg = slice(int(0.7 * SR), int(0.95 * SR))
    drop = _rms_db(x[:, seg]) - _rms_db(out[:, seg])
    assert 6 < drop < 14  # 10 dB bajo el umbral con ratio 2:1 → ~10 dB más abajo


@pytest.mark.unit
def test_compressor_and_limiter() -> None:
    x = AudioBuffer(samples=_sine(300, 0.9), sample_rate=SR)
    comp = apply_channel_strip(x, _strip(comp_enabled=True, comp_threshold=-20.0, comp_ratio=4.0, comp_knee=0.0))
    assert _rms_db(comp.samples) < _rms_db(x.samples) - 8
    lim = apply_channel_strip(x, _strip(lim_enabled=True, lim_drive=12.0, lim_ceiling=-3.0))
    assert np.max(np.abs(lim.samples)) <= 10 ** (-3 / 20) + 1e-4


@pytest.mark.unit
def test_presets_are_valid_and_enable_the_strip() -> None:
    from engine.dsp.channel_strip import PRESETS

    for name in PRESETS:
        p = preset_params(name)
        assert p["enabled"] is True and set(p) == set(DEFAULTS)
        out = apply_channel_strip(AudioBuffer(samples=_sine(220, 0.3), sample_rate=SR), p)
        assert np.isfinite(out.samples).all()


@pytest.mark.unit
def test_pipeline_applies_strip_and_bypass_matches_previous_output() -> None:
    from engine.processing_graph import PipelineConfig
    from engine.processing_pipeline import ProcessingPipeline

    x = AudioBuffer(samples=np.concatenate([_sine(300, 0.6), _sine(300, 0.02)], axis=1), sample_rate=SR)
    base_state = {"model_id": "deepfilternet3", "ai_enabled": False, "intensity": 0, "advanced_params": {},
                  "environment": {"enabled": False}}
    pipe = ProcessingPipeline()
    plain = pipe.render(x, PipelineConfig.from_controller_state(base_state))
    off = pipe.render(x, PipelineConfig.from_controller_state(dict(base_state, strip=dict(preset_params("Radio"), enabled=False))))
    np.testing.assert_allclose(off.samples, plain.samples)
    strip = dict(DEFAULTS, enabled=True, comp_enabled=True, comp_threshold=-30.0, comp_ratio=6.0,
                 comp_knee=0.0, lim_enabled=False)
    on = pipe.render(x, PipelineConfig.from_controller_state(dict(base_state, strip=strip)))
    assert _rms_db(on.samples[:, :SR]) < _rms_db(plain.samples[:, :SR]) - 6
    # Cambiar la tira cambia la clave de caché completa (no se reutiliza un render viejo).
    k1 = PipelineConfig.from_controller_state(dict(base_state, strip=strip)).full_cache_key("x")
    k2 = PipelineConfig.from_controller_state(dict(base_state, strip=dict(strip, comp_ratio=2.0))).full_cache_key("x")
    assert k1 != k2


@pytest.mark.unit
def test_tab_knobs_emit_values_and_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.dynamics_tab import DynamicsTab

    app = QApplication.instance() or QApplication([])
    tab = DynamicsTab()
    got: list[dict] = []
    tab.strip_changed.connect(got.append)
    assert tab.bypass.text() == "ACTIVO" and not tab.bypass.isChecked()  # de serie
    tab.bypass.setChecked(True)
    assert got[-1]["enabled"] is False and tab.bypass.text() == "BYPASS"
    tab.bypass.setChecked(False)
    assert got[-1]["enabled"] is True
    control, prm = tab._knobs["mid2_freq"]  # noqa: SLF001
    control.knob.setValue(prm.to_int(5000.0))
    assert got[-1]["mid2_freq"] == pytest.approx(5000.0, rel=0.01)
    assert control.value_label.text() == "5,0 kHz"
    tab._sections["comp_enabled"].power.setChecked(False)  # noqa: SLF001
    assert got[-1]["comp_enabled"] is False
    idx = tab.preset.findData("Radio")
    tab.preset.setCurrentIndex(idx)
    tab._on_preset(idx)  # noqa: SLF001
    assert got[-1]["comp_ratio"] == 4.0 and got[-1]["comp_enabled"] is True
    tab.set_values({"enabled": False, "hp_freq": 90.0})
    assert tab.bypass.isChecked() and tab.values()["hp_freq"] == pytest.approx(90.0, rel=1e-3)
    _ = app
