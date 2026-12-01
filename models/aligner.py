"""Alineación forzada de palabras (wav2vec2 XLS-R CTC) en el runtime IA aislado.

Modelos (Apache-2.0, fijados por commit y verificados con SHA-256 al descargar):
- es: jonatasgrosman/wav2vec2-large-xlsr-53-spanish @ 96d7e9b4
- en: jonatasgrosman/wav2vec2-large-xlsr-53-english @ 569a6236
- ca: softcatala/wav2vec2-large-xlsr-catala @ 4e8ceed1

Se guardan en ``models_data/aligner_<idioma>/`` (pesos convertidos a safetensors).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from models.isolated_runners.subprocess_runner import (
    run_isolated_files_task,
    run_isolated_json_task,
    shared_runtime_python,
)

LANGUAGES = ("es", "en", "ca")
REQUIRED = ("config.json", "preprocessor_config.json", "vocab.json", "model.safetensors")


def weights_dir(paths: AppPaths, language: str) -> Path:
    return paths.models_dir / f"aligner_{language}"


def availability(paths: AppPaths, language: str | None) -> tuple[bool, str]:
    if language not in LANGUAGES:
        return False, tr("Sin alineador para el idioma «{0}».").format(language)
    python = shared_runtime_python(paths.data_root or paths.app_root)
    if not python.is_file():
        return False, tr("Falta el runtime IA (scripts/setup_macos.sh --with-ai).")
    missing = [f for f in REQUIRED if not (weights_dir(paths, language) / f).is_file()]
    if missing:
        return False, tr("Faltan los archivos del alineador ({0}).").format(language)
    return True, tr("Alineación fonética local.")


def align_words(
    buffer: AudioBuffer,
    words: list[Any],
    paths: AppPaths,
    language: str,
    *,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[tuple[float, float, float] | None]:
    """(inicio, fin, confianza) por palabra; None si no se pudo alinear (p. ej. números)."""
    ok, detail = availability(paths, language)
    if not ok:
        raise RuntimeError(detail)
    mono = AudioBuffer(samples=buffer.samples.mean(axis=0, keepdims=True), sample_rate=buffer.sample_rate)
    if mono.sample_rate != 16000:
        mono = resample_audio(mono, 16000)
    from engine.zenscript.numbers import spell_for_alignment

    payload = [{"text": spell_for_alignment(str(w.text), language), "start": float(w.start), "end": float(w.end)}
               for w in words]
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    result = run_isolated_json_task(
        shared_runtime_python(paths.data_root or paths.app_root),
        worker,
        mono,
        "align",
        weights_dir(paths, language),
        {"words": payload},
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )
    out: list[tuple[float, float, float] | None] = []
    for item in result.get("words", []):
        out.append(None if item is None else (float(item["start"]), float(item["end"]), float(item["score"])))
    return out


def check_spoken(
    clips: list[AudioBuffer],
    texts: list[list[str]],
    paths: AppPaths,
    language: str,
    *,
    cancel_token: CancellationToken | None = None,
) -> list[tuple[list[tuple[float, float, float] | None], str]]:
    """Para cada fragmento corto: (inicio, fin, confianza) por palabra y el texto que se oye.

    Sirve para comprobar que una voz generada dice exactamente lo que se pidió y para
    localizar cada palabra dentro de ella. Todo en una sola petición al worker.
    """
    ok, detail = availability(paths, language)
    if not ok:
        raise RuntimeError(detail)
    from engine.zenscript.numbers import spell_for_alignment

    inputs: dict[str, AudioBuffer] = {}
    items = []
    for k, (clip, words) in enumerate(zip(clips, texts, strict=True)):
        mono = AudioBuffer(samples=clip.samples.mean(axis=0, keepdims=True), sample_rate=clip.sample_rate)
        inputs[f"clip_{k}"] = mono if mono.sample_rate == 16000 else resample_audio(mono, 16000)
        items.append({"input": f"clip_{k}", "words": [spell_for_alignment(w, language) for w in words]})
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    result, _, _ = run_isolated_files_task(
        shared_runtime_python(paths.data_root or paths.app_root), worker, inputs, "align_many",
        weights_dir(paths, language), {"items": items}, cancel_token=cancel_token,
    )
    out = []
    for item in result["items"]:
        words = [None if w is None else (float(w["start"]), float(w["end"]), float(w["score"])) for w in item["words"]]
        out.append((words, str(item["heard"])))
    return out
