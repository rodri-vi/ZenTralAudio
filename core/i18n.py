"""Idioma de la interfaz. Los textos del código están en español y son la clave de cada traducción.

El idioma se elige antes de importar la interfaz (muchos textos se leen al cargar los módulos), así que cambiarlo
requiere reiniciar la app, igual que el tema. Lo que no tenga traducción se ve en español.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("zentralaudio.i18n")

LANGUAGES = {"es": "Español", "en": "English", "ca": "Català"}

_language = "es"
_texts: dict[str, str] = {}


def catalog_path(code: str) -> Path:
    from core.paths import AppPaths

    return AppPaths.detect().resolve_resource("i18n", f"{code}.json")


@lru_cache(maxsize=4)
def catalog(code: str) -> dict[str, str]:
    """Traducciones de un idioma (vacío para el español o si no se pueden leer)."""
    if code == "es" or code not in LANGUAGES:
        return {}
    try:
        data = json.loads(catalog_path(code).read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items() if v}
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("No se pudo leer el idioma %s: %s", code, exc)
        return {}


def set_language(code: str) -> str:
    """Activa un idioma de ``LANGUAGES``. Devuelve el aplicado."""
    global _language, _texts
    _language = code if code in LANGUAGES else "es"
    _texts = catalog(_language)
    return _language


def language() -> str:
    return _language


def tr(text: str) -> str:
    """El texto en el idioma elegido. Los huecos ({0}, {1}…) se rellenan después con ``format``."""
    return _texts.get(text, text)


def plural(n: int | float, one: str, many: str) -> str:
    """``one`` si es uno y ``many`` si no, ya traducidos y con el número en ``{0}``."""
    return tr(one if n == 1 else many).format(n)


def decimal_mark() -> str:
    return "." if _language == "en" else ","


def install_qt_translation(app) -> bool:  # noqa: ANN001
    """Pone en el idioma elegido los textos del propio Qt (Guardar, Cancelar, Copiar…)."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    QLocale.setDefault(QLocale({"en": "en_GB", "ca": "ca_ES"}.get(_language, "es_ES")))
    translator = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not translator.load(f"qtbase_{_language}", folder):
        return False
    return app.installTranslator(translator)
