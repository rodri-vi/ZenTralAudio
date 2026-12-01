"""Nombres públicos de los modelos de IA.

La interfaz muestra los modelos como «Modelo 1», «Modelo 2»… La equivalencia
con cada modelo real (origen, licencia y función) está documentada en el
README («Modelos de IA»). Los identificadores internos (``model_id``), las
rutas y los registros técnicos (logs) conservan los nombres reales.

``scrub`` es la red de seguridad para textos que llegan a la interfaz desde
capas técnicas (excepciones, progreso, diagnósticos): sustituye cualquier
nombre real por su nombre público.
"""

from __future__ import annotations

import re

from core.i18n import tr

# Orden estable: no reordenar (los usuarios y el README se refieren a estos números).
MODEL_NUMBERS: dict[str, int] = {
    "deepfilternet3": 1,
    "mossformer2_se_48k": 2,
    "mossformergan_se_16k": 3,
    "frcrn_se_16k": 4,
    "voicefixer": 5,
    "studio_enhance": 6,
    "gtcrn": 7,
}


def public_name(model_id: str) -> str:
    number = MODEL_NUMBERS.get(model_id)
    return tr("Modelo {0}").format(number) if number else tr("Modelo IA")


# (patrón, sustituto). Los más específicos primero.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"Studio\s+Enhance(?:\s*\(estilo Adobe(?: Podcast)?\))?", re.I), public_name("studio_enhance")),
    (re.compile(r"Resemble[\s_-]?Enhance|ResembleAI|resemble[-_]enhance", re.I), public_name("studio_enhance")),
    (re.compile(r"MossFormer[\s_-]?GAN(?:_SE_16K)?", re.I), public_name("mossformergan_se_16k")),
    (re.compile(r"MossFormer[\s_-]?2(?:_SE_48K)?", re.I), public_name("mossformer2_se_48k")),
    (re.compile(r"FRCRN(?:_SE_16K)?", re.I), public_name("frcrn_se_16k")),
    (re.compile(r"DeepFilter[\s_-]?Net[\s_-]?3?", re.I), public_name("deepfilternet3")),
    (re.compile(r"Voice[\s_-]?Fixer", re.I), public_name("voicefixer")),
    (re.compile(r"GTCRN", re.I), public_name("gtcrn")),
    (re.compile(r"ClearerVoice(?:-Studio)?|ClearVoice", re.I), tr("motor IA")),
    (re.compile(r"(?:faster[-_])?Whisper(?:\s+small)?", re.I), tr("motor de transcripción")),
    (re.compile(r"DNSMOS(?:\s+de\s+Microsoft)?", re.I), tr("medidor de calidad")),
    (re.compile(r"\s*\(?estilo Adobe(?: Podcast)?\)?", re.I), ""),
]

TECHNICAL_NAME_PATTERN = re.compile(
    r"deepfilter|mossformer|frcrn|voicefixer|voice fixer|resemble|studio enhance|gtcrn|clearervoice|clearvoice"
    r"|whisper|dnsmos|adobe",
    re.I,
)


def scrub(text: str) -> str:
    """Sustituye nombres reales de modelos por sus nombres públicos."""
    if not text:
        return text
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def contains_technical_name(text: str) -> bool:
    return bool(text and TECHNICAL_NAME_PATTERN.search(text))
