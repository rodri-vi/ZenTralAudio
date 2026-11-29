"""Transcripción local con faster-whisper (Whisper small, MIT) en un runtime aislado."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from engine.edit.transcript import Word
from models.isolated_runners.subprocess_runner import (
    TRANSCRIBE_RUNTIME_DIRNAME,
    run_isolated_json_task,
    shared_runtime_python,
)

MODEL_DIRNAME = "whisper_small"
REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def weights_dir(paths: AppPaths) -> Path:
    return paths.models_dir / MODEL_DIRNAME


def runtime_python(paths: AppPaths) -> Path:
    return shared_runtime_python(paths.data_root or paths.app_root, TRANSCRIBE_RUNTIME_DIRNAME)


def availability(paths: AppPaths) -> tuple[bool, str]:
    if not runtime_python(paths).is_file():
        return False, "Falta el motor de transcripción (scripts/setup_macos.sh --with-transcription)."
    missing = [f for f in REQUIRED_FILES if not (weights_dir(paths) / f).is_file()]
    if missing:
        return False, "Falta el modelo Whisper small (scripts/setup_macos.sh --with-transcription)."
    return True, "Whisper small (local, sin conexión)."


def transcribe(
    buffer: AudioBuffer,
    paths: AppPaths,
    *,
    language: str | None = None,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[Word], dict[str, Any]]:
    ok, detail = availability(paths)
    if not ok:
        raise RuntimeError(detail)
    mono = AudioBuffer(samples=buffer.samples.mean(axis=0, keepdims=True), sample_rate=buffer.sample_rate)
    if mono.sample_rate != 16000:
        mono = resample_audio(mono, 16000)
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    result = run_isolated_json_task(
        runtime_python(paths),
        worker,
        mono,
        "transcribe",
        weights_dir(paths),
        {"language": language},
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )
    words = [Word(text=w["text"], start=float(w["start"]), end=float(w["end"]),
                  probability=float(w.get("probability", 1.0))) for w in result.get("words", [])]
    return words, {"language": result.get("language"), "duration": result.get("duration")}
