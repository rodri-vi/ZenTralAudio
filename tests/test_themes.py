"""Tema oscuro (predeterminado) y claro; los ajustes guardan el tema sin perder lo demás."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.theme import THEMES, Palette, light_stylesheet, set_theme

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _restore_dark():
    yield
    set_theme("dark")


@pytest.mark.unit
def test_both_themes_define_the_same_tokens_and_dark_is_default() -> None:
    assert set(THEMES["dark"]) == set(THEMES["light"])
    assert set_theme("no-existe") == "dark"
    assert Palette.BG_MAIN == "#141414" and Palette.IS_DARK
    set_theme("light")
    assert not Palette.IS_DARK and Palette.BG_MAIN == "#E8E8E6"
    from core.configuration import AppSettings

    assert AppSettings().ui_theme == "dark"


@pytest.mark.unit
def test_light_stylesheet_replaces_the_dark_palette() -> None:
    dark = (ROOT / "resources" / "styles" / "zentral_dark.qss").read_text(encoding="utf-8")
    light = light_stylesheet(dark)
    # Solo quedan colores oscuros a propósito: texto sobre botones dorados y transporte verde/rojo.
    leftover = set(re.findall(r"#[0-9A-Fa-f]{6}", light)) & set(re.findall(r"#[0-9A-Fa-f]{6}", dark))
    assert leftover <= {"#0D0D0D", "#1E7A45", "#25934F", "#34C46E", "#8E2A20", "#A8352A", "#FFFFFF"}
    assert "#E8E8E6" in light and "#1C1B19" in light


@pytest.mark.unit
def test_settings_dialog_saves_theme_and_keeps_other_settings(portable_paths, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.dialogs.settings_dialog import SettingsDialog
    from core.configuration import ConfigManager

    app = QApplication.instance() or QApplication([])
    cm = ConfigManager(portable_paths.config_dir)
    cm.load()
    cm.settings.magic_enabled = True
    cm.settings.magic_input_dir = "/tmp/entrada"
    cm.settings.channel_strip = {"enabled": True, "hp_freq": 90.0}
    cm.save()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.No)
    dlg = SettingsDialog(portable_paths, cm)
    dlg._theme_combo.setCurrentIndex(dlg._theme_combo.findData("light"))  # noqa: SLF001
    dlg._save_and_accept()  # noqa: SLF001
    again = ConfigManager(portable_paths.config_dir)
    again.load()
    assert again.settings.ui_theme == "light"
    assert again.settings.magic_enabled and again.settings.magic_input_dir == "/tmp/entrada"  # antes se perdían
    assert again.settings.channel_strip == {}  # el sonido empieza siempre con los valores de serie
    assert Palette.NAME == "light" and not asked  # se aplica al momento, sin reiniciar
    _ = app
