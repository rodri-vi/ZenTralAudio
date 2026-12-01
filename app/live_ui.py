"""Cambia el tema y el idioma con el programa abierto, sin perder nada de lo que se está haciendo.

Casi todo lo mostrado se puede rehacer desde lo que hay en pantalla: cada texto se reconoce en el idioma de antes y se
escribe en el nuevo, y cada color del tema de antes se cambia por el suyo. Lo que se compone a partir de datos (la
transcripción, el diagnóstico, las notas de los modelos) se vuelve a pedir a quien lo hace.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from PySide6.QtCore import QLocale
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMenu,
    QTableWidget,
    QTabWidget,
    QWidget,
)

from app import theme as themes
from app.theme import Palette
from core import i18n

logger = logging.getLogger("zentralaudio.live_ui")

# Textos que se leen al cargar cada módulo (lo comprueba tests/test_live_ui.py).
TEXT_CONSTANTS: dict[str, tuple[str, ...]] = {
    "app.dialogs.export_dialog": ("DELIVERY_LOUDNESS",),
    "app.dialogs.transcribe_dialog": ("STAGES", "LITERAL_STAGES"),
    "app.dialogs.voice_profiles_dialog": ("LANG_NAMES",),
    "app.dynamics_tab": ("SECTIONS", "DYN_SECTIONS"),
    "app.environment_tab": ("BUILTIN_ENVIRONMENT_NAMES",),
    "app.menus": ("TAB_TITLES", "EXTRA_SHORTCUTS"),
    "app.project_controller": ("FILTER",),
    "app.theme": ("THEME_LABELS",),
    "app.widgets.reverb_panel": ("ENVIRONMENT_DESCRIPTIONS", "MAIN_SPECS", "DECAY_SPEC", "SECTIONS"),
    "app.zen_script_tab": ("LANGUAGES", "MODES", "MODE_TIPS", "PAUSE_CHOICES", "MARKS", "VOICE_HINT"),
    "engine.audio_io": ("_FFMPEG_HINT",),
    "engine.voice.profile": ("CONSENT_TEXT",),
    "engine.zenscript.corrections": ("REASONS",),
    "models.public_names": ("_PATTERNS",),
}
COLOR_CONSTANTS: dict[str, tuple[str, ...]] = {
    "app.dynamics_tab": ("DEEP_COPPER", "SECTIONS", "DYN_SECTIONS"),
    "app.widgets.diagnostics_bar": ("SEVERITY_COLORS",),
    "app.widgets.reverb_panel": ("DEEP_COPPER", "SECTIONS"),
}
_PACKAGES = ("app", "core", "engine", "models", "environments", "presets")


def _deep(value: Any, change: Callable[[str], str]) -> Any:
    """``value`` con ``change`` aplicado a todos sus textos. Listas y diccionarios se cambian en el sitio."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, tuple):
        new = [_deep(v, change) for v in value]
        return type(value)(*new) if hasattr(value, "_fields") else tuple(new)
    if isinstance(value, list):
        value[:] = [_deep(v, change) for v in value]
        return value
    if isinstance(value, dict):
        for k in value:
            value[k] = _deep(value[k], change)
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fresh = {f.name: _deep(getattr(value, f.name), change) for f in dataclasses.fields(value) if f.init}
        return dataclasses.replace(value, **fresh)
    return value


def _change_constants(which: dict[str, tuple[str, ...]], change: Callable[[str], str]) -> None:
    for module_name, names in which.items():
        module = sys.modules.get(module_name)
        if module is None:
            continue  # aún no se ha cargado: nacerá ya con lo nuevo
        for name in names:
            old = getattr(module, name)
            # «English» en la lista de idiomas es un nombre; en las demás, una palabra que se traduce.
            keep = (lambda s: s if s in i18n.LANGUAGES.values() else change(s)) if name == "LANGUAGES" else change
            new = _deep(old, keep)
            if new is old:
                continue
            for other_name, other in list(sys.modules.items()):  # también quien lo importó por su nombre
                if other is not None and other_name.split(".")[0] in _PACKAGES and getattr(other, name, None) is old:
                    setattr(other, name, new)


@contextmanager
def _frozen(widgets: list[QWidget]):  # noqa: ANN202
    """Sin repintar a medias mientras se cambia todo."""
    tops = [w for w in widgets if w.isWindow() and w.updatesEnabled()]
    for w in tops:
        w.setUpdatesEnabled(False)
    try:
        yield
    finally:
        for w in tops:
            w.setUpdatesEnabled(True)


def _alive(widgets: list[QWidget]) -> list[QWidget]:
    import shiboken6

    return [w for w in widgets if shiboken6.isValid(w)]


# --------------------------------------------------------------------------- tema


def _color_map(old: str, new: str) -> dict[str, str]:
    a, b = themes.THEMES[old], themes.THEMES[new]
    out: dict[str, str] = {}
    for key, value in a.items():
        if isinstance(value, str) and value.startswith("#"):
            out.setdefault(value.upper(), str(b[key]))
    return out


def _recolor_attributes(widget: QWidget, colors: dict[str, str]) -> None:
    for name, value in list(getattr(widget, "__dict__", {}).items()):
        if isinstance(value, QColor):
            fresh = colors.get(value.name().upper())
            if fresh is not None:
                setattr(widget, name, Palette.qcolor(fresh, value.alpha()))


def apply_theme(name: str, paths: Any) -> str:
    """Pone un tema con el programa abierto. Devuelve el aplicado."""
    app, old = QApplication.instance(), Palette.NAME
    if app is None or name not in themes.THEMES or name == old:
        return old
    colors = _color_map(old, name)
    pattern = re.compile("(?:" + "|".join(map(re.escape, colors)) + r")(?![0-9A-F])", re.I)

    def recolor(text: str) -> str:
        return pattern.sub(lambda m: colors[m.group(0).upper()], text)

    themes.set_theme(name)
    _change_constants(COLOR_CONSTANTS, lambda s: recolor(s) if re.fullmatch(r"#[0-9A-Fa-f]{6}", s) else s)
    widgets = app.allWidgets()
    with _frozen(widgets):
        for w in widgets:
            sheet = w.styleSheet()
            if sheet and (fresh := recolor(sheet)) != sheet:
                w.setStyleSheet(fresh)
            if isinstance(w, QLabel) and "color" in (text := w.text()) and (fresh := recolor(text)) != text:
                w.setText(fresh)
            _recolor_attributes(w, colors)
        app.setStyleSheet(themes.load_stylesheet(paths))
        for w in _alive(widgets):
            hook = getattr(w, "theme_changed", None)
            if callable(hook):
                hook()
            QWidget.update(w)
        _refresh_windows("refresh_theme")
    return name


# --------------------------------------------------------------------------- idioma


def _retranslate_action(action: QAction, change: Callable[[str], str]) -> None:
    for get, put in ((action.text, action.setText), (action.toolTip, action.setToolTip),
                     (action.statusTip, action.setStatusTip)):
        text = get()
        fresh = change(text)
        if fresh != text:
            put(fresh)


def _retranslate_widget(w: QWidget, change: Callable[[str], str]) -> None:
    def swap(get: Callable[[], str], put: Callable[[str], None]) -> None:
        text = get()
        if text and (fresh := change(text)) != text:
            put(fresh)

    swap(w.toolTip, w.setToolTip)
    swap(w.accessibleName, w.setAccessibleName)
    if w.isWindow() and "[*]" not in w.windowTitle():
        swap(w.windowTitle, w.setWindowTitle)
    if w.property("userText"):
        return  # lo que pone es del usuario (el nombre del archivo, por ejemplo)
    if isinstance(w, QLabel | QAbstractButton):
        swap(w.text, w.setText)
    elif isinstance(w, QGroupBox | QMenu):
        swap(w.title, w.setTitle)
    elif isinstance(w, QLineEdit):
        swap(w.placeholderText, w.setPlaceholderText)
    elif isinstance(w, QComboBox):
        blocked = w.blockSignals(True)
        for i in range(w.count()):
            text = w.itemText(i)
            if text not in i18n.LANGUAGES.values() and (fresh := change(text)) != text:
                w.setItemText(i, fresh)
        swap(w.placeholderText, w.setPlaceholderText)
        w.blockSignals(blocked)
    elif isinstance(w, QTabWidget):
        for i in range(w.count()):
            w.setTabText(i, change(w.tabText(i)))
    elif isinstance(w, QTableWidget):
        items = [w.horizontalHeaderItem(c) for c in range(w.columnCount())]
        items += [w.item(r, c) for r in range(w.rowCount()) for c in range(w.columnCount())]
        for item in items:
            if item is not None and (fresh := change(item.text())) != item.text():
                item.setText(fresh)


def apply_language(code: str) -> str:
    """Pone un idioma con el programa abierto. Devuelve el aplicado."""
    app, old = QApplication.instance(), i18n.language()
    if app is None or code not in i18n.LANGUAGES or code == old:
        return old
    change = i18n.retranslator(old, code)
    i18n.set_language(code)
    i18n.install_qt_translation(app)  # Guardar, Cancelar… y lo demás del propio Qt
    _change_constants(TEXT_CONSTANTS, change)
    widgets = app.allWidgets()
    actions: set[QAction] = set()
    with _frozen(widgets):
        for w in widgets:
            if w.isWindow():
                w.setLocale(QLocale())  # la coma o el punto de los decimales; lo heredan sus controles
            _retranslate_widget(w, change)
            actions.update(w.actions())
            actions.update(w.findChildren(QAction) if w.isWindow() else ())
        for action in actions:
            _retranslate_action(action, change)
        _refresh_windows("refresh_language", change)
        for w in _alive(widgets):
            hook = getattr(w, "retranslate", None)
            if callable(hook):
                hook()
            QWidget.update(w)
    return code


def _refresh_windows(method: str, *args: Any) -> None:
    for window in QApplication.topLevelWidgets():
        hook = getattr(window, method, None)
        if callable(hook):
            try:
                hook(*args)
            except Exception:  # lo demás ya está cambiado; no se deja a medias por esto
                logger.exception("No se pudo refrescar la ventana (%s)", method)
