"""Barra de menús nativa: atajos, recientes, título con el archivo y soltar audio en la ventana."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture()
def window(monkeypatch: pytest.MonkeyPatch, portable_paths):  # noqa: ANN201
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
    yield win
    win.close()
    jm.shutdown(wait=False)
    app.processEvents()


def _actions(win) -> dict[str, object]:  # noqa: ANN001
    out = {}
    for menu_action in win.menuBar().actions():
        for action in menu_action.menu().actions():
            if action.text():
                out[action.text()] = action
    return out


@pytest.mark.unit
def test_menus_have_the_standard_shortcuts(window) -> None:  # noqa: ANN001
    from PySide6.QtGui import QKeySequence

    titles = [a.text() for a in window.menuBar().actions()]
    assert titles == ["Archivo", "Editar", "Reproducción", "Ver", "Ayuda"]
    acts = _actions(window)
    assert acts["Abrir audio…"].shortcut() == QKeySequence(QKeySequence.StandardKey.Open)
    assert acts["Exportar…"].shortcut() == QKeySequence("Ctrl+E")
    assert acts["Reproducir / Pausa"].shortcut() == QKeySequence("Space")
    assert acts["Zen Script"].shortcut() == QKeySequence("Ctrl+4")
    # Ningún atajo repetido entre acciones (Qt los ignoraría por ambiguos).
    keys = [a.shortcut().toString() for a in window.actions() if not a.shortcut().isEmpty()]
    assert len(keys) == len(set(keys))


@pytest.mark.unit
def test_view_shortcuts_switch_tabs_and_player_toggles(window) -> None:  # noqa: ANN001
    acts = _actions(window)
    acts["Ambientes acústicos"].trigger()
    assert window.tabs.currentIndex() == 2
    got: list[bool] = []
    window.preview_player.bypass_toggled.connect(got.append)
    acts["Procesado ON / OFF (comparar con el original)"].trigger()
    acts["Procesado ON / OFF (comparar con el original)"].trigger()
    assert got == [False, True]
    slots: list[str] = []
    window.preview_player.ab_slot_changed.connect(slots.append)
    acts["Escuchar A / B"].trigger()
    acts["Escuchar A / B"].trigger()
    assert slots == ["A", "B"]


@pytest.mark.unit
def test_recent_files_menu_lists_existing_files(window, tmp_path: Path) -> None:  # noqa: ANN001
    real = tmp_path / "entrevista.wav"
    sf.write(str(real), np.zeros(4800, np.float32), 48000)
    window.config_manager.settings.recent_files = [str(real), str(tmp_path / "borrado.wav")]
    window.menus._fill_recent()  # noqa: SLF001
    names = [a.text() for a in window.menus.recent_menu.actions() if a.text()]
    assert names == ["entrevista.wav", "Borrar la lista"]


@pytest.mark.unit
def test_window_title_follows_the_open_file(window, tmp_path: Path) -> None:  # noqa: ANN001
    window.controller.source_changed.emit(tmp_path / "podcast.wav")
    assert window.windowTitle().startswith("podcast.wav — ")
    window.controller.source_changed.emit(None)
    assert "podcast.wav" not in window.windowTitle()


@pytest.mark.unit
def test_dropping_audio_anywhere_opens_it(window, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: ANN001
    from PySide6.QtCore import QMimeData, QUrl

    opened: list[str] = []
    monkeypatch.setattr(window.controller, "load_audio_file", opened.append)

    class _Event:
        def __init__(self, files: list[Path]) -> None:
            self._mime = QMimeData()
            self._mime.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
            self.accepted = False

        def mimeData(self):  # noqa: ANN202, N802
            return self._mime

        def acceptProposedAction(self) -> None:  # noqa: N802
            self.accepted = True

        def ignore(self) -> None:
            self.accepted = False

    text = _Event([tmp_path / "notas.txt"])
    window.dragEnterEvent(text)
    assert not text.accepted
    audio = _Event([tmp_path / "notas.txt", tmp_path / "voz.m4a"])
    window.dragEnterEvent(audio)
    window.dropEvent(audio)
    assert audio.accepted and opened == [str(tmp_path / "voz.m4a")]


@pytest.mark.unit
def test_shortcuts_help_lists_every_menu_shortcut(window) -> None:  # noqa: ANN001
    rows = window.menus.shortcut_rows()
    actions = {a for _m, a, keys in rows if keys}
    assert {"Abrir audio", "Exportar", "Reproducir / Pausa", "Bucle"} <= actions
