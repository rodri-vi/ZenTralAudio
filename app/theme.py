"""Paleta oficial ZenTralAudio y utilidades de carga de estilos e iconos."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from core.i18n import tr
from core.paths import AppPaths

logger = logging.getLogger("zentralaudio.theme")


class Palette:
    """Colores de la identidad visual. Los valores cambian con ``set_theme`` (oscuro por defecto).

    Los widgets leen estos colores al construirse y al pintarse; ``app.live_ui`` los
    cambia después con todo abierto.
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
    PLUGIN_TOP = "#201D18"
    PLUGIN_MID = "#1C1A17"
    PLUGIN_BOTTOM = "#181716"
    SECTION_FILL = (0, 0, 0, 60)
    CURVE_FILL = (0, 0, 0, 110)
    GRID = (255, 255, 255, 25)
    GRID_TEXT = (255, 255, 255, 70)
    KNOB_TRACK = (0, 0, 0, 120)
    KNOB_OUTLINE = (0, 0, 0, 170)
    KNOB_LARGE_TOP = "#2A2622"
    KNOB_LARGE_BOTTOM = "#050505"
    KNOB_POINTER = "#0D0D0D"
    KNOB_TOP = "#4A4640"
    KNOB_BOTTOM = "#1E1C1A"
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
        "PLUGIN_TOP": "#F7F4EC",
        "PLUGIN_MID": "#F4F1E9",
        "PLUGIN_BOTTOM": "#F0EDE5",
        "SECTION_FILL": (255, 255, 255, 110),
        "CURVE_FILL": (255, 255, 255, 150),
        "GRID": (0, 0, 0, 30),
        "GRID_TEXT": (0, 0, 0, 120),
        "KNOB_TRACK": (0, 0, 0, 55),
        "KNOB_OUTLINE": (0, 0, 0, 90),
        "KNOB_LARGE_TOP": "#FFFFFF",
        "KNOB_LARGE_BOTTOM": "#A39C90",
        "KNOB_POINTER": "#1C1B19",
        "KNOB_TOP": "#FFFFFF",
        "KNOB_BOTTOM": "#CFCAC2",
        "POWER_BG": "#FFFFFF",
    },
}

# Los demás temas: sus colores propios; lo que no digan sale de la base (oscura o clara).
_TONES: dict[str, dict[str, object]] = {
    "forest": {
        "BG_MAIN": "#0F1612", "PANEL_PRIMARY": "#141D18", "PANEL_SECONDARY": "#1B2620", "BORDER": "#31443A",
        "TEXT_PRIMARY": "#ECF4EC", "TEXT_SECONDARY": "#97AD9E", "ACCENT_PRIMARY": "#6CCB8B",
        "ACCENT_SECONDARY": "#A9BF55", "WARNING": "#F2A33C", "ERROR": "#EC6654",
    },
    "ocean": {
        "BG_MAIN": "#0E141B", "PANEL_PRIMARY": "#121A23", "PANEL_SECONDARY": "#19232E", "BORDER": "#2E3E4F",
        "TEXT_PRIMARY": "#E9F1F8", "TEXT_SECONDARY": "#93A7B9", "ACCENT_PRIMARY": "#5BB8F0",
        "ACCENT_SECONDARY": "#45B8AE", "WARNING": "#F2A33C", "ERROR": "#EC6654",
    },
    "amethyst": {
        "BG_MAIN": "#15121B", "PANEL_PRIMARY": "#1A1622", "PANEL_SECONDARY": "#221D2C", "BORDER": "#3D354D",
        "TEXT_PRIMARY": "#F2EDF9", "TEXT_SECONDARY": "#A99DBA", "ACCENT_PRIMARY": "#B79CF5",
        "ACCENT_SECONDARY": "#D97FB4", "WARNING": "#F2A33C", "ERROR": "#EF6A5A",
    },
    "wine": {
        "BG_MAIN": "#181113", "PANEL_PRIMARY": "#1F1619", "PANEL_SECONDARY": "#281C20", "BORDER": "#48343C",
        "TEXT_PRIMARY": "#F8ECEA", "TEXT_SECONDARY": "#B79E9F", "ACCENT_PRIMARY": "#E9A79A",
        "ACCENT_SECONDARY": "#CC6478", "WARNING": "#F2A33C", "ERROR": "#FF6B57",
    },
    "sand": {
        "BASE": "light",
        "BG_MAIN": "#EFE6D8", "PANEL_PRIMARY": "#F7F0E4", "PANEL_SECONDARY": "#FDF9F1", "BORDER": "#D3C5AE",
        "TEXT_PRIMARY": "#2A2118", "TEXT_SECONDARY": "#675945", "ACCENT_PRIMARY": "#A34E26",
        "ACCENT_SECONDARY": "#7C6A1F", "WARNING": "#9C4C00", "ERROR": "#B3261E",
    },
}
THEME_LABELS = {
    "dark": tr("Oscuro (negro y dorado)"),
    "light": tr("Claro (gris claro y dorado)"),
    "forest": tr("Bosque (verdes)"),
    "ocean": tr("Océano (azules)"),
    "amethyst": tr("Amatista (violetas)"),
    "wine": tr("Burdeos (granate y oro rosa)"),
    "sand": tr("Arena (claro, crema y terracota)"),
}
_current = "dark"


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _mix(a: str, b: str, amount: float) -> str:
    """Color a ``amount`` del camino de ``a`` a ``b``."""
    return "#" + "".join(f"{round(x + (y - x) * amount):02X}" for x, y in zip(_rgb(a), _rgb(b), strict=True))


def _full_theme(name: str, tones: dict[str, object]) -> dict[str, object]:
    base = str(tones.get("BASE", "dark"))
    theme = dict(THEMES[base], **{k: v for k, v in tones.items() if k != "BASE"}, NAME=name)
    bg, accent, second = (str(theme[k]) for k in ("BG_MAIN", "ACCENT_PRIMARY", "ACCENT_SECONDARY"))
    theme["DEEP_COPPER"] = _mix(bg, second, 0.75)
    if theme["IS_DARK"]:
        panel = str(theme["PANEL_PRIMARY"])
        theme["PLUGIN_TOP"], theme["PLUGIN_MID"] = _mix(panel, accent, 0.05), _mix(panel, accent, 0.03)
        theme["PLUGIN_BOTTOM"] = panel
        theme["KNOB_TOP"], theme["KNOB_BOTTOM"] = _mix(bg, str(theme["TEXT_PRIMARY"]), 0.26), _mix(bg, str(theme["TEXT_PRIMARY"]), 0.05)
        theme["KNOB_LARGE_TOP"], theme["KNOB_LARGE_BOTTOM"] = _mix(bg, accent, 0.16), _mix(bg, "#000000", 0.65)
        theme["KNOB_POINTER"] = theme["POWER_BG"] = _mix(bg, "#000000", 0.30)
    else:
        theme["PLUGIN_TOP"], theme["PLUGIN_MID"], theme["PLUGIN_BOTTOM"] = (
            _mix(bg, "#FFFFFF", 0.55), _mix(bg, "#FFFFFF", 0.45), _mix(bg, "#FFFFFF", 0.40))
        theme["KNOB_BOTTOM"] = _mix(bg, str(theme["TEXT_PRIMARY"]), 0.14)
    return theme


for _name, _tones in _TONES.items():
    THEMES[_name] = _full_theme(_name, _tones)


def _tone_qss_map(theme: dict[str, object]) -> dict[str, str]:
    """De cada color de la hoja oscura al del tema, según lo que pinta."""
    bg, panel, raised, border, text, dim, accent, second, warning, error = (
        str(theme[k]) for k in ("BG_MAIN", "PANEL_PRIMARY", "PANEL_SECONDARY", "BORDER", "TEXT_PRIMARY",
                                "TEXT_SECONDARY", "ACCENT_PRIMARY", "ACCENT_SECONDARY", "WARNING", "ERROR"))
    dark = bg if theme["IS_DARK"] else text
    out = {
        "#141414": bg, "#161616": _mix(bg, panel, 0.35), "#171717": _mix(bg, panel, 0.55), "#1A1A1A": panel,
        "#1C1C1C": _mix(panel, raised, 0.3), "#222222": raised, "#272727": _mix(raised, border, 0.3),
        "#2C2C2C": _mix(raised, border, 0.5), "#363636": border, "#3A3A3A": _mix(border, text, 0.04),
        "#4A4A4A": _mix(border, text, 0.12), "#7A7A7A": _mix(border, text, 0.40), "#6E6656": _mix(border, dim, 0.6),
        "#0D0D0D": "#0D0D0D" if theme["IS_DARK"] else bg, "#A89E8A": dim, "#F5EFE1": text, "#F0F0F0": text,
        "#D4AF37": accent, "#CFA63A": _mix(accent, dark, 0.06), "#B8922B": _mix(accent, dark, 0.18),
        "#2B2410": _mix(bg, accent, 0.13), "#3A3013": _mix(bg, accent, 0.20),
        "#C47A3D": second, "#2E1F12": _mix(bg, second, 0.14), "#33200E": _mix(bg, second, 0.18),
        "#4A2F18": _mix(bg, second, 0.28), "#6B4423": _mix(bg, second, 0.45),
        "#F28C28": warning, "#2A1A0C": _mix(bg, warning, 0.12), "#4D2C10": _mix(bg, warning, 0.28),
        "#E5533F": error, "#361914": _mix(bg, error, 0.15), "#421E18": _mix(bg, error, 0.20),
        "#5A2620": _mix(bg, error, 0.30),
    }
    for dark, color in (((54, 54, 54, 140), border), ((34, 34, 34, 225), raised), ((26, 26, 26, 215), panel),
                        ((20, 20, 20, 235), bg), ((20, 20, 20, 225), bg)):
        out["rgba({}, {}, {}, {})".format(*dark)] = "rgba({}, {}, {}, {})".format(*_rgb(color), dark[3])
    return out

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
    """Activa un tema de ``THEMES``. Devuelve el nombre aplicado."""
    global _current
    name = _current = name if name in THEMES else "dark"
    for key, value in THEMES[name].items():
        setattr(Palette, key, value)
    return name


def recolor(dark_qss: str, colors: dict[str, str]) -> str:
    import re

    pattern = re.compile("|".join(re.escape(k) for k in sorted(colors, key=len, reverse=True)), re.IGNORECASE)
    upper = {k.upper(): v for k, v in colors.items()}
    return pattern.sub(lambda m: upper.get(m.group(0).upper(), m.group(0)), dark_qss)


def light_stylesheet(dark_qss: str) -> str:
    return recolor(dark_qss, _LIGHT_QSS_MAP)


def themed_stylesheet(dark_qss: str, name: str | None = None) -> str:
    """La hoja de estilos con los colores de un tema (el activo si no se dice cuál)."""
    name = _current if name is None else name
    if name == "light":
        return light_stylesheet(dark_qss)
    return recolor(dark_qss, _tone_qss_map(THEMES[name])) if name in _TONES else dark_qss


def theme_swatch(name: str, width: int = 44, height: int = 16) -> QIcon:
    """Muestra de los colores de un tema para el selector de Ajustes."""
    theme = THEMES[name]
    pixmap = QPixmap(width * 2, height * 2)
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(QColor(str(theme["BG_MAIN"])))
    painter = QPainter(pixmap)
    keys = ("PANEL_SECONDARY", "ACCENT_PRIMARY", "ACCENT_SECONDARY", "TEXT_PRIMARY")
    step = width / (len(keys) + 1)
    for i, key in enumerate(keys):
        painter.fillRect(QRectF(step * (i + 1), 0, step, height), QColor(str(theme[key])))
    painter.setPen(QColor(str(theme["BORDER"])))
    painter.drawRect(QRectF(0.5, 0.5, width - 1, height - 1))
    painter.end()
    return QIcon(pixmap)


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
            icons = paths.resolve_resource("icons", "ui").as_posix()
            qss = themed_stylesheet(qss).replace("url(ICONS/", f"url({icons}/")
            if not Palette.IS_DARK:
                qss = qss.replace("/check.svg", "/check-light.svg")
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
    """Aplica el tema (oscuro por defecto), la hoja de estilos y el icono global."""
    if theme is not None:
        set_theme(theme)
    app.setStyle("Fusion")
    app.setStyleSheet(load_stylesheet(paths))
    icon = load_app_icon(paths)
    if not icon.isNull():
        app.setWindowIcon(icon)


def set_button_look(button, name: str) -> None:  # noqa: ANN001
    """Cambia el aspecto de un botón (los nombres de la hoja de estilos) sobre la marcha."""
    if button.objectName() != name:
        button.setObjectName(name)
        button.style().unpolish(button)
        button.style().polish(button)
