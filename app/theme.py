"""Paleta oficial ZenTralAudio y utilidades de carga de estilos e iconos."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import QApplication

from core.paths import AppPaths

logger = logging.getLogger("zentralaudio.theme")


class Palette:
    """Colores de la identidad visual. Los valores cambian con ``set_theme`` (oscuro por defecto).

    El tema se elige antes de crear la ventana: los widgets leen estos colores al
    construirse y al pintarse, así que cambiar de tema requiere reiniciar la app.
    """

    NAME = "dark"
    IS_DARK = True
    BG_MAIN = "#141414"
    PANEL_PRIMARY = "#1A1A1A"
    PANEL_SECONDARY = "#222222"
    BORDER = "#363636"
    TEXT_PRIMARY = "#F5EFE1"
    TEXT_SECONDARY = "#A89E8A"
    ACCENT_PRIMARY = "#D4AF37"
    ACCENT_SECONDARY = "#C47A3D"
    WARNING = "#F28C28"
    ERROR = "#E5533F"
    DEEP_COPPER = "#9C5A2B"
    # Paneles pintados a mano (reverb, tira de canal, perillas, curvas)
    PLUGIN_TOP = "#3A2411"
    PLUGIN_MID = "#24160B"
    PLUGIN_BOTTOM = "#120C07"
    SECTION_FILL = (0, 0, 0, 70)
    CURVE_FILL = (0, 0, 0, 110)
    GRID = (255, 255, 255, 25)
    GRID_TEXT = (255, 255, 255, 70)
    KNOB_TRACK = (0, 0, 0, 120)
    KNOB_OUTLINE = (0, 0, 0, 170)
    KNOB_LARGE_TOP = "#2A2622"
    KNOB_LARGE_BOTTOM = "#050505"
    KNOB_POINTER = "#0D0D0D"
    POWER_BG = "#111111"

    @staticmethod
    def qcolor(hex_code: str, alpha: int = 255) -> QColor:
        color = QColor(hex_code)
        color.setAlpha(alpha)
        return color

    @staticmethod
    def rgba(values: tuple[int, int, int, int]) -> QColor:
        return QColor(*values)


THEMES: dict[str, dict[str, object]] = {
    "dark": {name: getattr(Palette, name) for name in dir(Palette)
             if name.isupper() and not callable(getattr(Palette, name))},
    "light": {
        "NAME": "light",
        "IS_DARK": False,
        "BG_MAIN": "#E8E8E6",
        "PANEL_PRIMARY": "#F3F3F1",
        "PANEL_SECONDARY": "#FBFBFA",
        "BORDER": "#C9C6C0",
        "TEXT_PRIMARY": "#1C1B19",
        "TEXT_SECONDARY": "#5E5A52",
        "ACCENT_PRIMARY": "#B08A1E",
        "ACCENT_SECONDARY": "#A8612C",
        "WARNING": "#C9670F",
        "ERROR": "#C23A28",
        "DEEP_COPPER": "#8A4F26",
        "PLUGIN_TOP": "#F7EEDF",
        "PLUGIN_MID": "#EFE3D0",
        "PLUGIN_BOTTOM": "#E3D5BF",
        "SECTION_FILL": (255, 255, 255, 110),
        "CURVE_FILL": (255, 255, 255, 150),
        "GRID": (0, 0, 0, 30),
        "GRID_TEXT": (0, 0, 0, 120),
        "KNOB_TRACK": (0, 0, 0, 55),
        "KNOB_OUTLINE": (0, 0, 0, 90),
        "KNOB_LARGE_TOP": "#FFFFFF",
        "KNOB_LARGE_BOTTOM": "#A39C90",
        "KNOB_POINTER": "#1C1B19",
        "POWER_BG": "#FFFFFF",
    },
}
THEME_LABELS = {"dark": "Oscuro (negro y dorado)", "light": "Claro (gris claro y dorado)"}

# Hoja de estilos clara derivada de la oscura (una sola fuente de verdad).
_LIGHT_QSS_MAP = {
    "#141414": "#E8E8E6", "#1A1A1A": "#F3F3F1", "#222222": "#FBFBFA", "#272727": "#DDDCD8",
    "#161616": "#ECECEA", "#171717": "#EFEFED", "#1C1C1C": "#F0F0EE", "#2C2C2C": "#F1ECE3",
    "#363636": "#C9C6C0", "#3A3A3A": "#D3D1CC", "#4A4A4A": "#C2BFB9", "#7A7A7A": "#8A867E",
    "#6E6656": "#9A958B", "#A89E8A": "#5E5A52", "#F5EFE1": "#1C1B19", "#F0F0F0": "#1C1B19",
    "#D4AF37": "#B08A1E", "#CFA63A": "#A47F17", "#B8922B": "#C9A23A", "#C47A3D": "#A8612C",
    "#F28C28": "#C9670F", "#E5533F": "#C23A28", "#4A2F18": "#EAD3BC", "#6B4423": "#E2C9AE",
    "#4D2C10": "#EAD8C4", "#33200E": "#F1E4D4", "#2E1F12": "#F3E8DA", "#2A1A0C": "#F5ECE0",
    "#2B2410": "#F3EBCF", "#3A3013": "#EFE3BD", "#5A2620": "#F2CFC8", "#421E18": "#F6DCD6",
    "#361914": "#F8E4DF",
    "rgba(54, 54, 54, 140)": "rgba(160, 156, 150, 140)", "rgba(34, 34, 34, 225)": "rgba(250, 250, 249, 225)",
    "rgba(26, 26, 26, 215)": "rgba(246, 246, 244, 215)", "rgba(20, 20, 20, 235)": "rgba(240, 240, 238, 235)",
    "rgba(20, 20, 20, 225)": "rgba(240, 240, 238, 225)",
}


def set_theme(name: str) -> str:
    """Activa un tema (``dark`` o ``light``). Devuelve el nombre aplicado."""
    name = name if name in THEMES else "dark"
    for key, value in THEMES[name].items():
        setattr(Palette, key, value)
    return name


def light_stylesheet(dark_qss: str) -> str:
    import re

    pattern = re.compile("|".join(re.escape(k) for k in sorted(_LIGHT_QSS_MAP, key=len, reverse=True)),
                         re.IGNORECASE)
    upper = {k.upper(): v for k, v in _LIGHT_QSS_MAP.items()}
    return pattern.sub(lambda m: upper.get(m.group(0).upper(), m.group(0)), dark_qss)


_FALLBACK_QSS = f"""
QWidget {{ background-color: {Palette.BG_MAIN}; color: {Palette.TEXT_PRIMARY}; font-family: "Segoe UI"; }}
QFrame, QGroupBox {{ background-color: {Palette.PANEL_PRIMARY}; border: 1px solid {Palette.BORDER}; }}
QPushButton {{ background-color: {Palette.PANEL_SECONDARY}; border: 1px solid {Palette.BORDER}; padding: 6px 12px; border-radius: 6px; }}
"""


def _adapt_fonts_for_platform(qss: str) -> str:
    """Sustituye Segoe UI (solo Windows) por la fuente del sistema en macOS/Linux.

    Sin esto Qt registra un aviso y pierde tiempo buscando alias de una
    familia inexistente en cada arranque.
    """
    if sys.platform == "win32" or "Segoe UI" not in qss:
        return qss
    family = "Helvetica Neue" if sys.platform == "darwin" else "sans-serif"
    try:
        from PySide6.QtGui import QFontDatabase, QGuiApplication

        if QGuiApplication.instance() is not None:
            family = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()
    except Exception:
        pass
    return qss.replace('"Segoe UI", ', "").replace('"Segoe UI"', f'"{family}"').replace(
        'font-family: "Inter"', f'font-family: "{family}", "Inter"'
    )


def load_stylesheet(paths: AppPaths) -> str:
    """Carga la hoja de estilos QSS (la del tema activo) con respaldo seguro."""
    qss_path: Path = paths.resolve_resource("styles", "zentral_dark.qss")
    if qss_path.is_file():
        try:
            qss = qss_path.read_text(encoding="utf-8")
            if not Palette.IS_DARK:
                qss = light_stylesheet(qss)
            return _adapt_fonts_for_platform(qss)
        except OSError as exc:
            logger.warning("No se pudo leer %s: %s", qss_path, exc)
    else:
        logger.warning("Hoja de estilos no encontrada en %s; usando tema mínimo.", qss_path)
    return _adapt_fonts_for_platform(_FALLBACK_QSS)


def load_app_icon(paths: AppPaths) -> QIcon:
    """Carga el icono SVG oficial de ZenTralAudio."""
    svg_path = paths.resolve_resource("icons", "zentralaudio.svg")
    if svg_path.is_file():
        return QIcon(str(svg_path))
    return QIcon()


def apply_zentral_theme(app: QApplication, paths: AppPaths, theme: str | None = None) -> None:
    """Aplica el tema (oscuro por defecto o claro), la hoja de estilos y el icono global."""
    if theme is not None:
        set_theme(theme)
    app.setStyle("Fusion")
    app.setStyleSheet(load_stylesheet(paths))
    icon = load_app_icon(paths)
    if not icon.isNull():
        app.setWindowIcon(icon)
