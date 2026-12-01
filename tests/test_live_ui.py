"""El tema y el idioma cambian con el programa abierto y sin perder nada."""

from __future__ import annotations

import ast
import collections
import time
from pathlib import Path

import numpy as np
import pytest

from core import i18n

ROOT = Path(__file__).resolve().parent.parent
SR = 48000


@pytest.mark.unit
def test_every_text_read_when_loading_a_module_is_listed() -> None:
    from app.live_ui import TEXT_CONSTANTS

    found: dict[str, set[str]] = collections.defaultdict(set)
    for folder in ("app", "core", "engine", "models", "environments", "presets"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    continue
                calls = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                if calls & {"tr", "plural"}:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    found[module].update(t.id for t in targets)
    assert found == {k: set(v) for k, v in TEXT_CONSTANTS.items()}


@pytest.mark.unit
@pytest.mark.parametrize("code", ["en", "ca"])
def test_no_two_texts_share_a_translation(code: str) -> None:
    # Si no, al cambiar de idioma no se sabría cuál de los dos era.
    count = collections.Counter(i18n.catalog(code).values())
    assert [t for t, n in count.items() if n > 1] == []


@pytest.mark.unit
def test_texts_with_data_inside_change_language() -> None:
    to_en, to_ca, back = i18n.retranslator("es", "en"), i18n.retranslator("en", "ca"), i18n.retranslator("ca", "es")
    for text in ("Duración: 3.20 s", "Guardar", "Canales: Mono (canal derecho)", "Exportando mi voz.wav...",
                 "Mono automático: L+R (los dos canales suman bien).",
                 "Audio arreglado: 2 cambios de voz · 1 cosas quitadas"):
        english = to_en(text)
        assert english != text and back(to_ca(english)) == text, (text, english)
    assert to_en("Canales: Mono (canal derecho)") == "Channels: Mono (right channel)"
    for name in ("entrevista_final.wav", "Laura", "", "  ", "12,5 dB", "Buenos días a todos."):
        assert to_en(name) == name


# --------------------------------------------------------------------------- con la ventana abierta


@pytest.fixture()
def env(portable_paths, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from app import live_ui
    from tests.test_mono_input import _Env
    from tests.test_zenscript_engine import SPEECH, make_speech

    x = make_speech(SPEECH)[0][:1]
    e = _Env(portable_paths, tmp_path, np.concatenate([x, 0.5 * x]))
    e.paths = portable_paths
    yield e
    live_ui.apply_language("es")
    live_ui.apply_theme("dark", portable_paths)
    e.close()


def _texts(root) -> list[tuple]:  # noqa: ANN001
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QTabWidget, QWidget

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    out = []
    for w in root.findChildren(QWidget):
        row = [type(w).__name__, w.toolTip(), w.styleSheet().lower()]
        if isinstance(w, QLabel | QPushButton):
            row.append(w.text())
        if isinstance(w, QComboBox):
            row += [w.itemText(i) for i in range(w.count())]
        if isinstance(w, QTabWidget):
            row += [w.tabText(i) for i in range(w.count())]
        out.append(tuple(row))
    return sorted(out) + sorted(("QAction", a.text()) for a in root.findChildren(QAction))


@pytest.mark.integration
def test_language_and_theme_go_and_come_back_without_losing_anything(env) -> None:  # noqa: ANN001
    from app import live_ui
    from app.theme import Palette
    from tests.test_mono_input import _edit, _wait
    from tests.test_zenscript_engine import SPEECH

    e = env
    e.load()
    e.mono("ch1")
    _edit(e, SPEECH)
    e.rendered()
    _wait(e.app, lambda: e.ctrl._last_diagnostics is not None, 15)  # noqa: SLF001
    e.ctrl.hold_preview()
    for _ in range(10):
        e.app.processEvents()
        time.sleep(0.05)
    with e.ctrl._pb_lock:  # noqa: SLF001
        e.ctrl._playback.position_frames = 4321  # noqa: SLF001
    before, state, session = _texts(e.win), e.ctrl.project_state(), e.zs.session
    order, playing = list(session.state.order), e.playing
    assert live_ui.apply_language("en") == "en" and live_ui.apply_theme("forest", e.paths) == "forest"
    english = _texts(e.win)
    assert e.win.tabs.tabText(0) == "AI Restoration" and Palette.NAME == "forest"
    assert "Mono" in e.tab.waveform._labels[0] and "right channel" in e.tab.waveform._labels[0]  # noqa: SLF001
    assert "Bit depth" in e.tab._meta_bits.text() and e.tab._file_name_lbl.text().endswith(".wav")  # noqa: SLF001
    assert e.win.menus._shortcut_rows and "File" in {r[0] for r in e.win.menus._shortcut_rows}  # noqa: SLF001
    shown = {t for row in english for t in row[3:]} | {r[1] for r in english if r[0] == "QAction"}
    spanish = {k for k, v in i18n.catalog("en").items() if v != k} - set(i18n.catalog("en").values())
    assert shown & spanish == set()
    assert not any("#d4af37" in row[2] for row in english if len(row) > 2)  # nada del dorado de antes
    live_ui.apply_theme("sand", e.paths)
    live_ui.apply_language("ca")
    assert e.win.tabs.tabText(0) == "Restauració IA"
    live_ui.apply_theme("dark", e.paths)
    live_ui.apply_language("es")
    assert _texts(e.win) == before
    assert e.ctrl.project_state() == state and e.zs.session is session and list(session.state.order) == order
    assert e.playing is playing and e.ctrl._playback.position_frames == 4321  # noqa: SLF001
    e.win.zen_script_tab.undo_requested.emit()  # el historial sigue ahí
    assert _wait(e.app, lambda: len(e.zs.session.state.order) == len(SPEECH))


@pytest.mark.integration
def test_settings_preview_and_cancel(env, monkeypatch) -> None:  # noqa: ANN001
    from app.dialogs.settings_dialog import SettingsDialog
    from app.theme import Palette
    from core.configuration import ConfigManager

    e = env
    cfg = e.win.config_manager
    d = SettingsDialog(e.paths, cfg, e.win)
    d._theme_combo.setCurrentIndex(d._theme_combo.findData("ocean"))  # noqa: SLF001
    assert Palette.NAME == "ocean"  # se ve al elegirlo
    d._language_combo.setCurrentIndex(d._language_combo.findData("ca"))  # noqa: SLF001
    assert i18n.language() == "ca" and d.windowTitle() == "Ajustos de ZenTralAudio"
    assert [d._language_combo.itemText(i) for i in range(3)] == ["Español", "English", "Català"]  # noqa: SLF001
    assert "Bosc" in d._theme_combo.itemText(2)  # noqa: SLF001
    d.reject()
    assert Palette.NAME == "dark" and i18n.language() == "es" and e.win.tabs.tabText(0) == "Restauración IA"
    assert cfg.settings.ui_theme == "dark" and cfg.settings.ui_language == "es"
    d = SettingsDialog(e.paths, cfg, e.win)
    d._theme_combo.setCurrentIndex(d._theme_combo.findData("wine"))  # noqa: SLF001
    d._language_combo.setCurrentIndex(d._language_combo.findData("en"))  # noqa: SLF001
    d._save_and_accept()  # noqa: SLF001
    assert Palette.NAME == "wine" and i18n.language() == "en"  # sin preguntar ni reiniciar
    again = ConfigManager(e.paths.config_dir).load()
    assert (again.ui_theme, again.ui_language) == ("wine", "en")


@pytest.mark.integration
def test_what_is_opened_afterwards_is_already_changed(env) -> None:  # noqa: ANN001
    from app import live_ui
    from app.dialogs import export_dialog, transcribe_dialog, voice_profiles_dialog
    from app.widgets.diagnostics_bar import SEVERITY_COLORS
    from engine.voice.profile import CONSENT_TEXT as before
    from models.public_names import public_name, scrub

    live_ui.apply_language("en")
    live_ui.apply_theme("forest", env.paths)
    assert export_dialog.DELIVERY_LOUDNESS[0][0] == "As in the preview"
    assert transcribe_dialog.STAGES and all("…" in v[0] for v in transcribe_dialog.STAGES.values())
    assert voice_profiles_dialog.CONSENT_TEXT.startswith("I confirm") and before.startswith("Confirmo")
    assert SEVERITY_COLORS["ok"] == "#6CCB8B"
    assert public_name("gtcrn") == "Model 7" and "transcription engine" in scrub("Whisper small")
    assert env.ctrl.model_registry.get_adapter("deepfilternet3").get_capabilities().display_name == "Model 1"
    live_ui.apply_language("es")
    assert voice_profiles_dialog.CONSENT_TEXT == before and scrub("Whisper small") == "motor de transcripción"
