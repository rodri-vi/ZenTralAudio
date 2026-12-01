"""Pruebas de los divisores redimensionables y la distribución inicial de la interfaz."""

from __future__ import annotations

import pytest


@pytest.mark.unit
def test_restoration_tab_has_resizable_work_areas_and_waveform_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QSplitter

    from app.restoration_tab import RestorationTab

    app = QApplication.instance() or QApplication([])
    tab = RestorationTab()

    assert isinstance(tab._workspace_splitter, QSplitter)
    assert tab._workspace_splitter.orientation() == Qt.Orientation.Vertical
    assert tab._workspace_splitter.count() == 3
    assert tab._view_mode_combo.currentData() == "waveform"
    assert tab.advanced_panel.isHidden()

    tab._adv_toggle_btn.setChecked(True)
    assert not tab.advanced_panel.isHidden()
    assert tab.advanced_panel.minimumHeight() >= 200

    tab.close()
    app.processEvents()


@pytest.mark.unit
def test_environment_tab_has_resizable_header_acoustics_and_mixer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QSplitter

    from app.environment_tab import EnvironmentTab

    app = QApplication.instance() or QApplication([])
    tab = EnvironmentTab()

    assert isinstance(tab._workspace_splitter, QSplitter)
    assert tab._workspace_splitter.orientation() == Qt.Orientation.Vertical
    assert tab._workspace_splitter.count() == 2
    assert isinstance(tab._panels_splitter, QSplitter)
    # Panel de sala (perillas) arriba y mezclador de capas debajo.
    assert tab._panels_splitter.orientation() == Qt.Orientation.Vertical
    assert tab._panels_splitter.count() == 2
    assert tab._panels_splitter.widget(0).isAncestorOf(tab.reverb_panel)

    tab.close()
    app.processEvents()


@pytest.mark.unit
def test_model_note_stays_compact_and_waveform_gets_free_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.restoration_tab import RestorationTab

    app = QApplication.instance() or QApplication([])
    tab = RestorationTab()
    tab.resize(1200, 900)
    tab.show()
    long_note = "Descripción muy larga del modelo. " * 30
    tab._model_note_lbl.setText(tab._two_line_note(long_note))
    tab._apply_workspace_sizes()
    app.processEvents()

    controls = tab._controls_frame.height()
    waveform_area = tab._workspace_splitter.sizes()[0]
    assert tab._model_note_lbl.height() < 50
    assert len(tab._model_note_lbl.text()) <= 211
    assert waveform_area > controls, "La forma de onda debe recibir el espacio libre"

    tab._adv_toggle_btn.setChecked(True)
    app.processEvents()
    sizes = tab._workspace_splitter.sizes()
    assert sizes[0] < waveform_area, "Al abrir avanzadas la onda se reduce"
    assert sizes[2] >= 240
    assert tab._controls_frame.height() == controls
    tab.close()


@pytest.mark.unit
def test_space_bar_toggles_play_pause(monkeypatch: pytest.MonkeyPatch, portable_paths) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.configuration import ConfigManager
    from core.job_manager import JobManager

    _app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    assert win._play_pause_shortcut.shortcut() == QKeySequence(Qt.Key.Key_Space)

    calls: list[str] = []
    ctrl = win.controller
    monkeypatch.setattr(ctrl, "play", lambda: calls.append("play"))
    monkeypatch.setattr(ctrl, "pause", lambda: calls.append("pause"))
    ctrl.toggle_play_pause()
    assert calls == []  # sin audio cargado no hace nada

    import numpy as np

    ctrl._playback.samples_original = np.zeros((2, 100), np.float32)
    ctrl.toggle_play_pause()
    ctrl._playback.playing = True
    ctrl.toggle_play_pause()
    assert calls == ["play", "pause"]
    ctrl._playback.playing = False
    win.close()
    jm.shutdown(wait=False)


@pytest.mark.unit
def test_clicking_the_timeline_jumps_to_that_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from app.preview_player import PreviewPlayer

    app = QApplication.instance() or QApplication([])
    player = PreviewPlayer()
    player.resize(1000, 120)
    player.show()
    player.set_audio_loaded(100.0)
    app.processEvents()
    seeks: list[float] = []
    player.seek_requested.connect(seeks.append)

    slider = player._seek_slider
    for fraction in (0.75, 0.2):
        point = QPoint(int(slider.width() * fraction), slider.height() // 2)
        QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        app.processEvents()
        assert seeks, "Un clic en la barra debe pedir un salto"
        assert abs(seeks[-1] - fraction * 100.0) < 4.0
    player.close()


@pytest.mark.unit
def test_bypass_button_reads_processed_on_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.preview_player import PreviewPlayer

    app = QApplication.instance() or QApplication([])
    player = PreviewPlayer()
    assert player._bypass_btn.text() == "Procesado: ON"
    player.set_bypass_processed(False)
    assert player._bypass_btn.text() == "Procesado: OFF"
    assert not player._bypass_btn.isChecked()  # estilo naranja del tema (estado no marcado)
    player.set_bypass_processed(True)
    assert player._bypass_btn.text() == "Procesado: ON"
    player.close()
    app.processEvents()


@pytest.mark.unit
def test_knob_behaves_like_a_slider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from app.widgets.knob import DRAG_PIXELS_FULL_RANGE, Knob

    app = QApplication.instance() or QApplication([])
    knob = Knob(diameter=60)
    knob.setRange(0, 100)
    knob.setValue(40)
    knob.setDefaultValue(40)
    seen: list[int] = []
    knob.valueChanged.connect(seen.append)

    def mouse(kind, y):  # noqa: ANN001, ANN202
        return QMouseEvent(kind, QPointF(30, y), QPointF(30, y), Qt.MouseButton.LeftButton,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)

    # Arrastrar hacia arriba la mitad del recorrido sube medio rango.
    knob.mousePressEvent(mouse(QMouseEvent.Type.MouseButtonPress, 200))
    knob.mouseMoveEvent(mouse(QMouseEvent.Type.MouseMove, 200 - DRAG_PIXELS_FULL_RANGE / 2))
    knob.mouseReleaseEvent(mouse(QMouseEvent.Type.MouseButtonRelease, 0))
    assert knob.value() == 90
    # Doble clic: vuelve al valor por defecto.
    knob.mouseDoubleClickEvent(mouse(QMouseEvent.Type.MouseButtonDblClick, 0))
    assert knob.value() == 40
    # Teclado (heredado de QAbstractSlider).
    knob.triggerAction(knob.SliderAction.SliderSingleStepAdd)
    assert knob.value() == 41
    assert seen[-1] == 41
    knob.grab()  # el dibujo no falla
    _ = app


@pytest.mark.unit
def test_reverb_knobs_emit_acoustic_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.environment_tab import EnvironmentTab

    app = QApplication.instance() or QApplication([])
    tab = EnvironmentTab()
    emitted: list[tuple[str, object]] = []
    tab.acoustic_param_changed.connect(lambda k, v: emitted.append((k, v)))
    expected = {"room_size", "reverb_mix", "decay_s", "predelay_ms", "damping", "direct_level",
                "reflected_level", "stereo_width", "apparent_distance", "pan"}
    assert set(tab._acoustic_sliders) == expected

    knob, label, _unit, _scale = tab._acoustic_sliders["decay_s"]
    knob.setValue(250)
    assert emitted[-1] == ("decay_s", 2.5)
    assert label.text() == "2,50 s"

    # Sincronizar desde el controlador no reemite señales.
    emitted.clear()
    tab.set_acoustic_values({"decay_s": 0.7, "pan": -30})
    assert not emitted
    assert tab._acoustic_sliders["pan"][0].value() == -30

    tab.set_ir_status("Catedral (IR real)", builtin=True)
    assert not tab._clear_ir_btn.isEnabled()
    assert "sala real" in tab.reverb_panel.description.text()
    tab.set_ir_status("mi_sala.wav")
    assert tab._clear_ir_btn.isEnabled()
    tab.close()
    _ = app
