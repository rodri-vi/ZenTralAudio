"""Idiomas (español, inglés y catalán) y temas de la interfaz."""

from __future__ import annotations

import os
import re
import string
import subprocess
import sys
from pathlib import Path

import pytest

from core import i18n
from core.configuration import THEME_NAMES, UI_LANGUAGES, AppSettings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture()
def spanish_after():  # noqa: ANN201
    yield
    i18n.set_language("es")


def _holes(text: str) -> list[tuple]:
    return sorted((a, b, c) for _, a, b, c in string.Formatter().parse(text) if a is not None)


# --------------------------------------------------------------------------- idiomas


@pytest.mark.unit
@pytest.mark.parametrize("code", ["en", "ca"])
def test_every_text_is_translated_and_keeps_its_holes(code: str) -> None:
    from i18n_keys import all_keys

    texts = i18n.catalog(code)
    keys = all_keys()
    assert len(keys) > 1200
    assert [k for k in keys if k not in texts] == []
    assert [k for k in texts if k not in set(keys)] == []
    for key in keys:
        new = texts[key]
        assert _holes(key) == _holes(new), key
        assert (key[0] == " ", key[-1] == " ", key.count("\n"), key.count("<")) == (
            new[0] == " ", new[-1] == " ", new.count("\n"), new.count("<")), key
        if ";;" in key or "(*" in key:  # filtros de archivos: las mismas extensiones
            assert re.findall(r"\*[^ )]*", key) == re.findall(r"\*[^ )]*", new), key


@pytest.mark.unit
def test_tr_falls_back_to_spanish(spanish_after) -> None:  # noqa: ANN001
    assert i18n.set_language("en") == "en" and i18n.tr("Guardar") == "Save" and i18n.decimal_mark() == "."
    assert i18n.tr("algo sin traducir {0}") == "algo sin traducir {0}"
    assert i18n.plural(1, "{0} palabra", "{0} palabras") == "1 word"
    assert i18n.plural(3, "{0} palabra", "{0} palabras") == "3 words"
    assert i18n.set_language("ca") == "ca" and i18n.tr("Guardar") == "Desa" and i18n.decimal_mark() == ","
    assert i18n.set_language("xx") == "es" and i18n.tr("Guardar") == "Guardar"


_SHOW = """
import sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from core.i18n import install_qt_translation, set_language
set_language(sys.argv[2])
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialogButtonBox
app = QApplication([])
install_qt_translation(app)
from core.configuration import ConfigManager
from core.job_manager import JobManager
from core.paths import AppPaths
from app.main_window import MainWindow
from app.dialogs.settings_dialog import SettingsDialog
tmp = Path(tempfile.mkdtemp()); (tmp / "Z.exe").write_bytes(b"")
paths = AppPaths.detect(frozen=True, executable_path=tmp / "Z.exe", meipass_path=tmp / "_internal")
paths.ensure_writable_directories()
cfg = ConfigManager(paths.config_dir); cfg.load()
win = MainWindow(paths=paths, config_manager=cfg, job_manager=JobManager(max_workers=1))
d = SettingsDialog(paths, cfg, win)
box = d.findChild(QDialogButtonBox)
out = [win.tabs.tabText(i) for i in range(win.tabs.count())]
out += [a.text() for a in win.findChildren(QAction) if a.text()]
out += [d.windowTitle(), *(b.text() for b in box.buttons())]
out += [d._theme_combo.itemText(i) for i in range(d._theme_combo.count())]
sys.stdout.buffer.write("\\n".join(out).encode("utf-8")); sys.stdout.flush()
import os; os._exit(0)
"""


@pytest.mark.integration
@pytest.mark.parametrize(("code", "expected"), [
    ("es", ["RESTAURACIÓN IA", "Guardar proyecto", "Ajustes de ZenTralAudio", "Guardar", "Bosque (verdes)"]),
    ("en", ["AI RESTORATION", "Save project", "ZenTralAudio Settings", "Save", "Forest (greens)"]),
    ("ca", ["RESTAURACIÓ IA", "Desa el projecte", "Ajustos de ZenTralAudio", "Desa", "Bosc (verds)"]),
])
def test_the_whole_window_is_in_the_chosen_language(code: str, expected: list[str]) -> None:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    run = subprocess.run([sys.executable, "-c", _SHOW, str(ROOT), code], capture_output=True, env=env, timeout=120)
    lines = run.stdout.decode("utf-8").splitlines()
    assert run.returncode == 0, run.stderr.decode("utf-8")[-2000:]
    for text in expected:
        assert text in [line.replace("&", "") for line in lines], (text, lines)
    if code != "es":
        spanish = {k for k, v in i18n.catalog(code).items() if v != k}
        assert [line for line in lines if line in spanish and line not in set(i18n.catalog(code).values())] == []


@pytest.mark.unit
def test_settings_keep_language_and_theme() -> None:
    s = AppSettings(ui_language="ca", ui_theme="forest")
    s.validate()
    assert (s.ui_language, s.ui_theme) == ("ca", "forest")
    s = AppSettings(ui_language="klingon", ui_theme="nada")
    s.validate()
    assert (s.ui_language, s.ui_theme) == ("es", "dark")
    assert set(UI_LANGUAGES) == set(i18n.LANGUAGES)


@pytest.mark.integration
def test_settings_dialog_saves_the_language(portable_paths, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.dialogs import settings_dialog
    from core.configuration import ConfigManager

    QApplication.instance() or QApplication([])
    asked: list[str] = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    d = settings_dialog.SettingsDialog(portable_paths, cfg)
    assert d._theme_combo.count() == 7 and not d._theme_combo.itemIcon(2).isNull()  # noqa: SLF001
    d._language_combo.setCurrentIndex(d._language_combo.findData("en"))  # noqa: SLF001
    d._theme_combo.setCurrentIndex(d._theme_combo.findData("ocean"))  # noqa: SLF001
    d._save_and_accept()  # noqa: SLF001
    assert len(asked) == 1 and "idioma" in asked[0]
    again = ConfigManager(portable_paths.config_dir).load()
    assert (again.ui_language, again.ui_theme) == ("en", "ocean")


# --------------------------------------------------------------------------- temas


def _luminance(color: str) -> float:
    def channel(v: int) -> float:
        x = v / 255
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.unit
def test_seven_themes_with_the_same_colors_defined() -> None:
    from app.theme import THEME_LABELS, THEMES

    assert set(THEMES) == set(THEME_LABELS) == set(THEME_NAMES) and len(THEMES) == 7
    for name, theme in THEMES.items():
        assert set(theme) == set(THEMES["dark"]) and theme["NAME"] == name


@pytest.mark.unit
@pytest.mark.parametrize("name", ["forest", "ocean", "amethyst", "wine", "sand"])
def test_new_themes_can_be_read_and_leave_no_gold(name: str) -> None:
    from app.theme import THEMES, themed_stylesheet

    t = {k: v for k, v in THEMES[name].items() if isinstance(v, str)}
    for bg in ("BG_MAIN", "PANEL_PRIMARY", "PANEL_SECONDARY"):
        assert _contrast(t["TEXT_PRIMARY"], t[bg]) >= 7
        assert _contrast(t["TEXT_SECONDARY"], t[bg]) >= 4.5
        for accent in ("ACCENT_PRIMARY", "WARNING", "ERROR"):
            assert _contrast(t[accent], t[bg]) >= 4.5, (accent, bg)
        assert _contrast(t["ACCENT_SECONDARY"], t[bg]) >= 4.0
    base = (ROOT / "resources/styles/zentral_dark.qss").read_text(encoding="utf-8")
    sheet = themed_stylesheet(base, name)
    for color in ("#D4AF37", "#C47A3D", "#141414", "#1A1A1A", "#F5EFE1"):
        assert color in base and color not in sheet.upper()
    button = re.search(r"QPushButton#PrimaryButton \{(.*?)\}", sheet, re.S).group(1)
    colors = re.findall(r"(?<!-)color: (#\w{6})|background-color: (#\w{6})", button)
    bg, fg = next(b for _, b in colors if b), next(c for c, _ in colors if c)
    assert _contrast(fg, bg) >= 4.5


@pytest.mark.unit
def test_original_themes_do_not_change() -> None:
    from app.theme import light_stylesheet, themed_stylesheet

    base = (ROOT / "resources/styles/zentral_dark.qss").read_text(encoding="utf-8")
    assert themed_stylesheet(base, "dark") == base and themed_stylesheet(base, "light") == light_stylesheet(base)
