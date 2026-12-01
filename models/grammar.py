"""Corrección gramatical local, sin conexión (Mac con chip de Apple).

Qwen3.5-4B de 4 bits (Apache-2.0) en ``models_data/grammar_qwen35_4b_4bit``, en el mismo worker que la voz. El
modelo propone y cada cambio se mide por separado (``isolated_runners/grammar_mlx.py``).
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
from models.isolated_runners.subprocess_runner import run_isolated_files_task, shared_runtime_python

RUNTIME = "voice-mlx-python"
WEIGHTS = "grammar_qwen35_4b_4bit"
REQUIRED = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors")
LANGUAGES = ("es", "ca", "en")


def weights_dir(paths: AppPaths) -> Path:
    return paths.models_dir / WEIGHTS


def availability(paths: AppPaths, language: str | None) -> tuple[bool, str]:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False, tr("La corrección del texto necesita un Mac con chip de Apple.")
    if language is not None and language not in LANGUAGES:
        return False, tr("La corrección del texto no está disponible para el idioma «{0}».").format(language)
    python = shared_runtime_python(paths.data_root or paths.app_root, RUNTIME)
    if not python.is_file() or any(not (weights_dir(paths) / f).is_file() for f in REQUIRED):
        return False, tr("Falta el corrector de texto (scripts/setup_macos.sh --with-transcription).")
    return True, tr("Corrector de texto local.")


def correct(
    paths: AppPaths,
    sentences: list[list[str]],
    language: str,
    *,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[list[dict[str, Any]]]:
    """Cambios de cada frase: ``start``, ``end`` (posiciones), ``words`` (lo nuevo) y ``gain`` (cuánto mejora)."""
    ok, detail = availability(paths, language)
    if not ok:
        raise RuntimeError(detail)
    result, _, _ = run_isolated_files_task(
        shared_runtime_python(paths.data_root or paths.app_root, RUNTIME),
        Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py",
        {}, "correct_text", weights_dir(paths), {"sentences": sentences, "language": language},
        cancel_token=cancel_token, progress_cb=progress_cb, timeout_seconds=max(1800.0, 30.0 * len(sentences)),
    )
    return list(result["edits"])
