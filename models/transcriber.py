"""Transcripción local y literal: lo que se dice, con repeticiones, atascos y muletillas.

- Mac con chip de Apple: Whisper large-v3 8-bit (MIT) en la GPU, con varias lecturas por bloque que se comprueban
  palabra por palabra con el modelo fonético del idioma (ver ``isolated_runners/literal_check.py``). Los tiempos
  salen ya alineados.
- Si falta algo de eso: faster-whisper con Whisper small (MIT) en la CPU, y la alineación se hace después.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from engine.edit.transcript import Word
from models.isolated_runners.literal_text import STYLE
from models.isolated_runners.subprocess_runner import (
    TRANSCRIBE_RUNTIME_DIRNAME,
    run_isolated_json_task,
    shared_runtime_python,
)

MODEL_DIRNAME = "whisper_small"
REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
LITERAL_DIRNAME = "whisper_large_v3_8bit"
LITERAL_FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
LITERAL_RUNTIME = "voice-mlx-python"


def weights_dir(paths: AppPaths) -> Path:
    return paths.models_dir / MODEL_DIRNAME


def runtime_python(paths: AppPaths) -> Path:
    return shared_runtime_python(paths.data_root or paths.app_root, TRANSCRIBE_RUNTIME_DIRNAME)


def literal_weights(paths: AppPaths) -> Path:
    return paths.models_dir / LITERAL_DIRNAME


def literal_languages(paths: AppPaths) -> list[str]:
    """Idiomas en los que se puede transcribir literalmente (vacío: no está instalado)."""
    from models.aligner import LANGUAGES, REQUIRED
    from models.aligner import weights_dir as aligner_dir

    if sys.platform != "darwin" or platform.machine() != "arm64":
        return []
    if not shared_runtime_python(paths.data_root or paths.app_root, LITERAL_RUNTIME).is_file():
        return []
    if any(not (literal_weights(paths) / f).is_file() for f in LITERAL_FILES):
        return []
    return [lang for lang in LANGUAGES if all((aligner_dir(paths, lang) / f).is_file() for f in REQUIRED)]


def _small_availability(paths: AppPaths) -> tuple[bool, str]:
    if not runtime_python(paths).is_file():
        return False, tr("Falta el motor de transcripción (scripts/setup_macos.sh --with-transcription).")
    missing = [f for f in REQUIRED_FILES if not (weights_dir(paths) / f).is_file()]
    if missing:
        return False, tr("Falta el modelo de transcripción (scripts/setup_macos.sh --with-transcription).")
    return True, tr("Transcripción local, sin conexión.")


def availability(paths: AppPaths) -> tuple[bool, str]:
    if literal_languages(paths):
        return True, tr("Transcripción literal local, sin conexión.")
    return _small_availability(paths)


def transcribe(
    buffer: AudioBuffer,
    paths: AppPaths,
    *,
    language: str | None = None,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[Word], dict[str, Any]]:
    """Palabras e información. ``info["aligned"]``: (inicio, fin, confianza) por palabra si ya están alineadas."""
    ok, detail = availability(paths)
    if not ok:
        raise RuntimeError(detail)
    mono = AudioBuffer(samples=buffer.samples.mean(axis=0, keepdims=True), sample_rate=buffer.sample_rate)
    if mono.sample_rate != 16000:
        mono = resample_audio(mono, 16000)
    languages = literal_languages(paths)
    if languages and (language is None or language in languages):
        return _transcribe_literal(mono, paths, language, languages, cancel_token, progress_cb)
    ok, detail = _small_availability(paths)
    if not ok:
        raise RuntimeError(detail)
    result = run_isolated_json_task(
        runtime_python(paths),
        _worker(),
        mono,
        "transcribe",
        weights_dir(paths),
        {"language": language, "styles": {code: styles[0] for code, styles in STYLE.items()}},
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )
    words = [Word(text=w["text"], start=float(w["start"]), end=float(w["end"]),
                  probability=float(w.get("probability", 1.0))) for w in result.get("words", [])]
    return words, {"language": result.get("language"), "duration": result.get("duration"), "aligned": None}


def _worker() -> Path:
    return Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"


def _transcribe_literal(mono: AudioBuffer, paths: AppPaths, language: str | None, languages: list[str],
                        cancel_token: CancellationToken | None,
                        progress_cb: Callable[[float], None] | None) -> tuple[list[Word], dict[str, Any]]:
    from models.aligner import weights_dir as aligner_dir

    result = run_isolated_json_task(
        shared_runtime_python(paths.data_root or paths.app_root, LITERAL_RUNTIME),
        _worker(),
        mono,
        "transcribe_literal",
        literal_weights(paths),
        {"language": language, "aligners": {code: str(aligner_dir(paths, code)) for code in languages}},
        cancel_token=cancel_token,
        progress_cb=progress_cb,
        timeout_seconds=max(3600.0, 4.0 * mono.duration_seconds),
    )
    words, aligned = [], []
    for w in result.get("words", []):
        words.append(Word(text=w["text"], start=float(w["start"]), end=float(w["end"]),
                          probability=float(w["probability"]), drawn=bool(w.get("drawn"))))
        aligned.append((float(w["start"]), float(w["end"]), float(w["probability"])) if w.get("aligned") else None)
    return words, {"language": result.get("language"), "duration": result.get("duration"), "aligned": aligned}
