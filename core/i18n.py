"""Idioma de la interfaz. Los textos del código están en español y son la clave de cada traducción.

El idioma se elige antes de importar la interfaz; ``app.live_ui`` lo cambia después con todo abierto. Lo que no tenga
traducción se ve en español.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from string import Formatter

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


_qt_translator = None


def install_qt_translation(app) -> bool:  # noqa: ANN001
    """Pone en el idioma elegido los textos del propio Qt (Guardar, Cancelar, Copiar…)."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    QLocale.setDefault(QLocale({"en": "en_GB", "ca": "ca_ES"}.get(_language, "es_ES")))
    global _qt_translator
    if _qt_translator is not None:
        app.removeTranslator(_qt_translator)
    _qt_translator = translator = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not translator.load(f"qtbase_{_language}", folder):
        return False
    return app.installTranslator(translator)


class Retranslator:
    """Pasa textos ya mostrados de un idioma a otro, también los que llevan datos dentro («Duración: 3,20 s»).

    Lo que no se reconoce (nombres de archivos, lo que escribe el usuario) se queda igual.
    """

    def __init__(self, old: str, new: str) -> None:
        self._new = catalog(new)
        known = catalog("en") or catalog("ca")
        source = catalog(old) or {k: k for k in known}
        self._exact = {shown: key for key, shown in source.items()}
        self._patterns: list[tuple[int, str, re.Pattern[str], str]] = []
        for key, shown in source.items():
            pieces = [(literal, hole) for literal, hole, _, _ in Formatter().parse(shown)]
            if all(hole is None for _, hole in pieces):
                continue
            fixed = "".join(literal for literal, _ in pieces)
            if sum(c.isalpha() for c in re.sub("<[^>]*>", "", fixed)) < 3:
                continue  # casi todo son datos: encajaría con cualquier cosa
            regex = "".join(re.escape(literal) + (f"(?P<h{hole}>.*?)" if hole is not None else "")
                            for literal, hole in pieces)
            try:
                self._patterns.append((len(fixed), max((lit for lit, _ in pieces), key=len), re.compile(regex, re.S), key))
            except re.error:  # el mismo hueco dos veces
                continue
        self._patterns.sort(key=lambda p: -p[0])

    def __call__(self, text: str, _depth: int = 0) -> str:
        if not text or not text.strip():
            return text
        key = self._exact.get(text)
        if key is not None:
            return self._new.get(key, key)
        for _, literal, pattern, key in self._patterns:
            if literal not in text:
                continue
            found = pattern.fullmatch(text)
            if found is not None:
                values = {int(name[1:]): self(value, _depth + 1) if _depth < 3 else value
                          for name, value in found.groupdict().items()}
                return self._fill(self._new.get(key, key), values)
        for mark in (" | ", " · ", "\n"):
            if mark in text and _depth < 3:
                return mark.join(self(part, _depth + 1) for part in text.split(mark))
        return text

    @staticmethod
    def _fill(template: str, values: dict[int, str]) -> str:
        out = ""
        for literal, hole, _, _ in Formatter().parse(template):
            out += literal + (values.get(int(hole), "") if hole is not None else "")
        return out


@lru_cache(maxsize=4)
def retranslator(old: str, new: str) -> Retranslator:
    return Retranslator(old, new)


def show(text: str) -> str:
    """Un texto guardado en español (puede llevar datos dentro), en el idioma elegido."""
    return text if _language == "es" else retranslator("es", _language)(text)
