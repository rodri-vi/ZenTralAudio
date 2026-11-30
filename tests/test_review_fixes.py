"""Regresiones de la revisión general: cada prueba reproduce un fallo real ya corregido."""

from __future__ import annotations

import numpy as np
import pytest

from engine.audio_types import AudioBuffer

SR = 48000


def _tone(seconds: float, amp: float, f: float = 200.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12))


@pytest.mark.unit
def test_restoration_gate_no_longer_crashes_and_attenuates_pauses() -> None:
    """Antes: activar «gate / expansor suave» lanzaba ValueError y rompía todos los renders."""
    from engine.dsp.dynamics import apply_noise_gate

    x = np.concatenate([_tone(0.5, 0.3), _tone(0.5, 10 ** (-70 / 20)), _tone(0.5, 0.3)])[None]
    out = apply_noise_gate(AudioBuffer(samples=x, sample_rate=SR), enabled=True, threshold_db=-48.0,
                           reduction_db=18.0).samples
    pause = slice(int(0.75 * SR), int(0.95 * SR))
    assert _rms_db(out[:, pause]) < _rms_db(x[:, pause]) - 15
    speech = slice(int(1.2 * SR), int(1.4 * SR))
    assert abs(_rms_db(out[:, speech]) - _rms_db(x[:, speech])) < 0.5


@pytest.mark.unit
def test_pipeline_renders_with_the_restoration_gate_enabled() -> None:
    from app.app_controller import build_dsp_parameter_schema
    from engine.processing_graph import PipelineConfig
    from engine.processing_pipeline import ProcessingPipeline

    adv = {p.key: p.default for p in build_dsp_parameter_schema()}
    adv["gate_enabled"] = True
    cfg = PipelineConfig.from_controller_state(
        {"model_id": "deepfilternet3", "ai_enabled": False, "intensity": 80, "advanced_params": adv}
    )
    x = np.concatenate([_tone(0.6, 0.3), _tone(0.6, 0.001)])[None]
    out = ProcessingPipeline().render(AudioBuffer(samples=x, sample_rate=SR), cfg)
    assert np.isfinite(out.samples).all()


@pytest.mark.unit
def test_gate_hold_keeps_the_gate_open_after_the_word_not_before() -> None:
    """El «hold» abría la puerta 2×hold antes del sonido y la cerraba justo al acabar."""
    from engine.dsp.dynamics import downward_expander

    word = _tone(0.3, 0.3)
    tail = _tone(0.3, 10 ** (-60 / 20))  # cola de la palabra por debajo del umbral
    x = np.concatenate([np.zeros(int(0.3 * SR), np.float32), word, tail])[None]
    out = downward_expander(x, SR, threshold_db=-40.0, ratio=10.0, range_db=40.0,
                            attack_ms=1.0, release_ms=5.0, hold_ms=80.0)
    after = slice(int(0.6 * SR) + int(0.01 * SR), int(0.6 * SR) + int(0.06 * SR))  # 10-60 ms tras la palabra
    assert abs(_rms_db(out[:, after]) - _rms_db(x[:, after])) < 1.0  # sigue abierta (hold)
    late = slice(int(0.6 * SR) + int(0.15 * SR), int(0.6 * SR) + int(0.25 * SR))
    assert _rms_db(out[:, late]) < _rms_db(x[:, late]) - 20  # luego cierra
    before = slice(int(0.3 * SR) - int(0.05 * SR), int(0.3 * SR) - int(0.01 * SR))
    assert np.max(np.abs(out[:, before])) == 0.0  # no «abre» 100 ms antes de la palabra


@pytest.mark.unit
def test_intensity_zero_still_applies_output_loudness() -> None:
    """Con la restauración a 0 se saltaba la normalización de sonoridad (y la igualación)."""
    from engine.dsp.loudness import integrated_loudness
    from engine.processing_graph import PipelineConfig
    from engine.processing_pipeline import ProcessingPipeline

    cfg = PipelineConfig.from_controller_state({
        "model_id": "deepfilternet3", "ai_enabled": False, "intensity": 0,
        "advanced_params": {"loudnorm_enabled": True, "loudnorm_target": -16.0},
    })
    x = (_tone(3.0, 0.05) * (np.arange(3 * SR) % SR < SR * 0.7))[None].astype(np.float32)
    out = ProcessingPipeline().render(AudioBuffer(samples=x, sample_rate=SR), cfg)
    assert integrated_loudness(out.samples, SR) == pytest.approx(-16.0, abs=0.5)


@pytest.mark.unit
def test_float_params_round_with_their_own_decimals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Todos los parámetros decimales se redondeaban con los decimales del último del panel."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox

    from app.widgets.dynamic_param_panel import DynamicParamPanel, UIParamDefinition

    app = QApplication.instance() or QApplication([])
    panel = DynamicParamPanel()
    schema = [
        UIParamDefinition("a", "A", "G", "float", 0.25, 0.0, 1.0, 0.05, 2, "", ""),
        UIParamDefinition("b", "B", "G", "float", 1.0, -10.0, 10.0, 0.5, 0, "", ""),
    ]
    panel.set_schema(schema, {"a": 0.25, "b": 1.0})
    got: dict[str, float] = {}
    panel.parameter_changed.connect(lambda k, v: got.__setitem__(k, v))
    spin = panel._widgets["a"]  # noqa: SLF001
    assert isinstance(spin, QDoubleSpinBox)
    spin.setValue(0.35)
    assert got["a"] == pytest.approx(0.35)  # antes: round(0.35, 0) = 0.0
    _ = app


@pytest.mark.unit
def test_presets_are_deterministic_and_keep_the_reference_voice(monkeypatch: pytest.MonkeyPatch,
                                                                portable_paths) -> None:
    """Los parámetros que un preset no fija heredaban el valor del preset anterior."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.configuration import ConfigManager
    from core.job_manager import JobManager

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    ctrl = win.controller
    try:
        ctrl._apply_preset_resolution("studio_voice", trigger_render=False)  # noqa: SLF001
        fresh = dict(ctrl._advanced_values)  # noqa: SLF001
        ctrl._apply_preset_resolution("podcast_enhance", trigger_render=False)  # noqa: SLF001
        assert ctrl._advanced_values["loudnorm_enabled"] is True  # noqa: SLF001
        ctrl._advanced_values["gate_enabled"] = True  # noqa: SLF001  ajuste manual
        ctrl._advanced_values["match_enabled"] = True  # noqa: SLF001  voz de referencia elegida
        ctrl._apply_preset_resolution("studio_voice", trigger_render=False)  # noqa: SLF001
        values = ctrl._advanced_values  # noqa: SLF001
        assert values["loudnorm_enabled"] == fresh["loudnorm_enabled"]
        assert values["gate_enabled"] == fresh["gate_enabled"]
        assert values["match_enabled"] is True
    finally:
        win.close()
        jm.shutdown(wait=False)
        app.processEvents()


@pytest.mark.unit
def test_monitor_volume_reaches_125_percent_and_saves_once(monkeypatch: pytest.MonkeyPatch,
                                                          portable_paths) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.configuration import ConfigManager
    from core.job_manager import JobManager

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    ctrl = win.controller
    saves: list[int] = []
    monkeypatch.setattr(cfg, "save", lambda: saves.append(1))
    try:
        for v in (0.9, 1.0, 1.1, 1.2):
            ctrl._on_monitor_volume_changed(v)  # noqa: SLF001
        assert ctrl._playback.monitor_volume == pytest.approx(1.2)  # noqa: SLF001  antes: 1.0
        assert saves == []  # se guarda al soltar, no en cada paso
        ctrl.shutdown()
        assert saves == [1]
    finally:
        win.close()
        jm.shutdown(wait=False)
        app.processEvents()
