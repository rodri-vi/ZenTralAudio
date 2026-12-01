"""Voz con IA: VoxCPM2 (OpenBMB, Apache-2.0) en la GPU de Apple, sin conexión.

- Pesos: ``mlx-community/VoxCPM2-8bit`` fijados por commit y SHA-256
  (``scripts/download_voice_ai.py``), en ``models_data/voice_voxcpm2_8bit``.
- Runtime aislado ``runtimes/voice-mlx-python`` (``requirements-voice-ai-runtime.txt``).
- Salida a 48 kHz. Genera varias versiones en un mismo lote; elegir la mejor es cosa de
  ``engine.voice.patcher``.

Idiomas: VoxCPM2 habla 30, pero aquí solo se ofrecen aquellos en los que además se puede
comprobar palabra por palabra lo generado (alineador fonético): castellano e inglés. El
catalán no está entre los idiomas del modelo.
"""

from __future__ import annotations

import logging
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_types import AudioBuffer
from models.isolated_runners.subprocess_runner import (
    run_isolated_files_task,
    shared_runtime_python,
    shutdown_isolated_workers,
)

logger = logging.getLogger("zentralaudio.voice")

RUNTIME = "voice-mlx-python"
WEIGHTS = "voice_voxcpm2_8bit"
REQUIRED = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
LANGUAGES = ("es", "en")
OUTPUT_SR = 48000
ENCODE_SR = 16000
LATENT_S = 0.04  # duración de un latente del códec
ENGINE = "voxcpm2-8bit"


def weights_dir(paths: AppPaths) -> Path:
    return paths.models_dir / WEIGHTS


def runtime_python(paths: AppPaths) -> Path:
    return shared_runtime_python(paths.data_root or paths.app_root, RUNTIME)


def installed(paths: AppPaths) -> tuple[bool, str]:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False, tr("La voz con IA necesita un Mac con chip de Apple.")
    if not runtime_python(paths).is_file():
        return False, tr("Falta el motor de voz con IA (scripts/setup_macos.sh --with-voice-ai).")
    if any(not (weights_dir(paths) / f).is_file() for f in REQUIRED):
        return False, tr("Faltan los pesos de la voz con IA (scripts/setup_macos.sh --with-voice-ai).")
    return True, tr("Voz con IA local (48 kHz).")


def availability(paths: AppPaths, language: str | None) -> tuple[bool, str]:
    if language is not None and language not in LANGUAGES:
        name = {"ca": tr("catalán")}.get(language, tr("el idioma «{0}»").format(language))
        return False, (tr("La voz con IA todavía no está disponible en {0}. Puedes buscar la palabra en la grabación o "
                          "regrabarla.").format(name))
    return installed(paths)


@dataclass(frozen=True)
class SpeechJob:
    """Un texto a decir. Con ``prompt_text`` continúa el audio previo que se pasa a ``generate``."""

    text: str
    seeds: tuple[int, ...]
    prompt_text: str = ""
    max_seconds: float = 12.0
    min_seconds: float = 0.3
    cfg: float = 2.0
    steps: int = 10
    check_words: tuple[str, ...] = ()  # texto que debe oírse (con el del prefijo delante)
    check_prefix_words: int = 0

    def payload(self, check_weights: Path | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"text": self.text, "seeds": list(self.seeds), "prompt_text": self.prompt_text,
                               "max_seconds": self.max_seconds, "min_seconds": self.min_seconds, "cfg": self.cfg,
                               "steps": self.steps}
        if check_weights is not None and self.check_words:
            out["check"] = {"weights": str(check_weights), "words": list(self.check_words),
                            "prefix_words": self.check_prefix_words}
        return out


@dataclass
class Take:
    """Una versión generada (mono, 48 kHz)."""

    audio: np.ndarray
    sample_rate: int
    seed: int
    job: int
    finished: bool  # el modelo terminó la frase por sí mismo
    lead: int = 0  # muestras iniciales que repiten el final del audio previo
    latents: np.ndarray | None = None  # (n, 64), uno cada 40 ms: para empalmar sin volver a generar
    words: list[tuple[float, float, float] | None] | None = None  # comprobación: palabra a palabra
    heard: str = ""  # comprobación: lo que se oye
    left_trim: float = 0.0  # s de resto de la palabra sustituida que se quitaron por la izquierda
    right_trim: float = 0.0  # ídem por la derecha
    prefix_heard: str = ""  # lo que se oye solo en el audio real anterior
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return (self.audio.shape[0] - self.lead) / self.sample_rate


def release_memory(paths: AppPaths) -> None:
    """Cierra los demás motores de IA: en 8 GB no caben dos modelos grandes a la vez."""
    data = paths.data_root or paths.app_root
    for name in ("ai-python", "transcribe-python", "enhance-python", "sidon-python", "voice-python"):
        shutdown_isolated_workers(shared_runtime_python(data, name))


def unload(paths: AppPaths) -> None:
    shutdown_isolated_workers(runtime_python(paths))


def warm(paths: AppPaths, reference: AudioBuffer, language: str, *, cancel_token: CancellationToken | None = None) -> None:
    """Deja cargado el motor con la referencia (mientras el usuario escribe) para que el cambio salga antes."""
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    checker = _checker_weights(paths, language)
    run_isolated_files_task(
        runtime_python(paths), worker, {"reference": reference}, "voxcpm", weights_dir(paths),
        {"op": "warm", "check_weights": str(checker) if checker is not None else ""}, cancel_token=cancel_token,
        timeout_seconds=300.0,
    )


def generate(
    paths: AppPaths,
    jobs: list[SpeechJob],
    *,
    reference: AudioBuffer | None = None,
    prompt: AudioBuffer | None = None,
    check_prefix: AudioBuffer | None = None,
    after: AudioBuffer | None = None,
    trim_left: tuple[str, ...] = (),
    trim_right: tuple[str, ...] = (),
    language: str = "es",
    lead_seconds: float = 0.0,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Take]:
    """``reference``, ``prompt`` y ``check_prefix``: mono a 16 kHz.

    Si el trabajo trae ``check_words``, cada versión vuelve ya comprobada (lo que se oye y
    los tiempos de cada palabra), escuchada a continuación de ``check_prefix``.
    ``trim_left`` / ``trim_right``: palabras reales de cada lado; se recortan los restos de la
    palabra sustituida que hayan quedado en el borde (``Take.left_trim`` / ``right_trim``).
    """
    ok, detail = installed(paths)
    if not ok:
        raise RuntimeError(detail)
    inputs: dict[str, AudioBuffer] = {}
    for name, buf in (("reference", reference), ("prompt", prompt), ("check_prefix", check_prefix), ("after", after)):
        if buf is not None:
            if buf.sample_rate != ENCODE_SR or buf.samples.shape[0] != 1:
                raise ValueError(tr("{0}: hace falta audio mono a {1} Hz.").format(name, ENCODE_SR))
            inputs[name] = buf
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    checker = _checker_weights(paths, language)
    params: dict[str, Any] = {"jobs": [j.payload(checker) for j in jobs], "lead_seconds": lead_seconds}
    if checker is not None and (trim_left or trim_right):
        params["trim"] = {"weights": str(checker), "left_words": list(trim_left), "right_words": list(trim_right)}
    result, audio, arrays = run_isolated_files_task(
        runtime_python(paths), worker, inputs, "voxcpm", weights_dir(paths), params,
        cancel_token=cancel_token, progress_cb=progress_cb, timeout_seconds=1800.0,
    )
    logger.info("Voz con IA: %d versiones, %.1f s en el motor, pico %.2f GB (codificar %.1f, generar %.1f, comprobar %.1f)",
                len(result["candidates"]), result["elapsed_s"], result["peak_gb"], result.get("encode_s", 0.0),
                result.get("generate_s", 0.0), result.get("check_s", 0.0))
    takes = []
    for c in result["candidates"]:
        buf = audio[c["file"]]
        checked = c.get("check")
        takes.append(Take(
            buf.samples.mean(axis=0), buf.sample_rate, int(c["seed"]), int(c["job"]), bool(c["finished"]),
            int(c.get("lead", 0)), arrays.get(c["latents"]),
            None if checked is None else [None if w is None else (w["start"], w["end"], w["score"])
                                          for w in checked["words"]],
            checked["heard"] if checked is not None else "",
            float(result.get("left_trim", 0.0)), float(result.get("right_trim", 0.0)),
            str(result.get("prefix_heard", "")),
        ))
    return takes


def _checker_weights(paths: AppPaths, language: str) -> Path | None:
    """Pesos del alineador fonético de ese idioma, que aquí comprueba la pronunciación."""
    from models import aligner

    if language not in aligner.LANGUAGES:
        return None
    folder = aligner.weights_dir(paths, language)
    return folder if all((folder / f).is_file() for f in aligner.REQUIRED) else None


def splice(
    paths: AppPaths,
    latents: np.ndarray,
    *,
    left: AudioBuffer | None,
    right: AudioBuffer | None,
    right_context_s: float,
    left_s: float,
    right_s: float,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, int, int, int]:
    """Audio real + lo generado + audio real, decodificado de una vez.

    Devuelve (audio mono a 48 kHz, muestras de la izquierda, de lo generado, de la derecha).
    """
    left_frames = int(round(left_s / LATENT_S)) if left is not None else 0
    right_frames = int(round(right_s / LATENT_S)) if right is not None else 0
    inputs = {n: b for n, b in (("left", left), ("right", right)) if b is not None}
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    _, audio, _ = run_isolated_files_task(
        runtime_python(paths), worker, inputs, "voxcpm", weights_dir(paths),
        {"op": "splice", "right_context": int(round(right_context_s / LATENT_S)) * int(LATENT_S * ENCODE_SR),
         "left_frames": left_frames, "right_frames": right_frames},
        arrays={"latents": latents}, cancel_token=cancel_token, timeout_seconds=600.0,
    )
    wav = audio["splice.wav"].samples.mean(axis=0)
    unit = int(round(LATENT_S * OUTPUT_SR))
    return wav, left_frames * unit, latents.shape[0] * unit, right_frames * unit
