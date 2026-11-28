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
    assert tab._panels_splitter.orientation() == Qt.Orientation.Horizontal
    assert tab._panels_splitter.count() == 2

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

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    assert win._play_pause_shortcut.key() == QKeySequence(Qt.Key.Key_Space)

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
