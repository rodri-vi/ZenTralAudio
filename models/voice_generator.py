"""Generación de correcciones con un perfil de voz autorizado (Chatterbox Multilingual, MIT).

- Pesos: ResembleAI/chatterbox @ 5bb1f6ee (t3_mtl23ls_v2, s3gen, ve), verificados con SHA-256,
  en ``models_data/voice_chatterbox_mtl``.
- Runtime aislado ``runtimes/voice-python`` (torch 2.6, chatterbox-tts 0.1.7).
- Todo lo generado lleva la marca de agua inaudible Perth del propio modelo y
  queda marcado como sintético en el proyecto.
- Idiomas con generación: castellano e inglés. Catalán NO (el modelo no lo
  soporta y no hay alternativa con licencia comercial verificada).

Para que la entonación encaje, la corrección se genera dentro de su contexto
(palabras de antes y de después de la misma frase) y después se recortan solo
las palabras nuevas con la alineación fonética.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_types import AudioBuffer
from models.isolated_runners.subprocess_runner import (
    run_in_isolated_subprocess,
    shared_runtime_python,
)

RUNTIME = "voice-python"
WEIGHTS = "voice_chatterbox_mtl"
REQUIRED = ("ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json")
LANGUAGES = ("es", "en")
MODEL_SR = 24000
MAX_REFERENCE_S = 15.0


def weights_dir(paths: AppPaths) -> Path:
    return paths.models_dir / WEIGHTS


def availability(paths: AppPaths, language: str | None) -> tuple[bool, str]:
    if language not in LANGUAGES:
        return False, (tr("La generación de voz no está disponible en catalán (no hay modelo local con licencia "
                       "comercial). Puedes regrabar o reutilizar una palabra.")) if language == "ca" else \
            tr("La generación de voz no está disponible para el idioma «{0}».").format(language)
    if not shared_runtime_python(paths.data_root or paths.app_root, RUNTIME).is_file():
        return False, tr("Falta el runtime de voz (runtimes/voice-python).")
    if any(not (weights_dir(paths) / f).is_file() for f in REQUIRED):
        return False, tr("Faltan los pesos del generador de voz.")
    return True, tr("Generación de voz local con perfil autorizado.")


def reference_audio(clip_paths: list[Path]) -> AudioBuffer:
    parts, total = [], 0
    for p in clip_paths:
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr != MODEL_SR:
            from engine.audio_resampler import resample_audio

            x = resample_audio(AudioBuffer(samples=x.T, sample_rate=sr), MODEL_SR).samples.T
        parts.append(x.mean(axis=1))
        total += x.shape[0]
        if total >= MAX_REFERENCE_S * MODEL_SR:
            break
    ref = np.concatenate(parts)[: int(MAX_REFERENCE_S * MODEL_SR)]
    return AudioBuffer(samples=ref[None, :].astype(np.float32), sample_rate=MODEL_SR)


@dataclass(frozen=True)
class Generated:
    audio: np.ndarray  # mono, MODEL_SR, solo las palabras nuevas (con márgenes)
    sample_rate: int
    full_text: str
    cut_by_alignment: bool


def generate_correction(
    paths: AppPaths,
    *,
    clip_paths: list[Path],
    language: str,
    new_text: str,
    before_words: list[str],
    after_words: list[str],
    seed: int = 0,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Generated:
    ok, detail = availability(paths, language)
    if not ok:
        raise RuntimeError(detail)
    full = " ".join([*before_words, new_text, *after_words]).strip()
    if progress_cb:
        progress_cb(0.1, tr("Generando la corrección con el perfil de voz…"))
    worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
    out = run_in_isolated_subprocess(
        shared_runtime_python(paths.data_root or paths.app_root, RUNTIME),
        worker,
        reference_audio(clip_paths),
        "voice_generate",
        weights_dir(paths),
        "cpu",
        {"text": full, "language": language, "seed": int(seed)},
        cancel_token=cancel_token,
        timeout_seconds=600.0,
    )
    audio = out.samples.mean(axis=0)
    sr = out.sample_rate
    if not before_words and not after_words:
        return Generated(audio, sr, full, False)
    # Recortar las palabras nuevas con la alineación fonética.
    from models.aligner import align_words
    from models.aligner import availability as align_ok

    if not align_ok(paths, language)[0]:
        raise RuntimeError(tr("Hace falta la alineación fonética para recortar la corrección de su contexto."))
    if progress_cb:
        progress_cb(0.8, tr("Recortando la corrección de su contexto…"))

    @dataclass
    class _W:
        text: str
        start: float
        end: float

    tokens = full.split()
    dur = audio.shape[0] / sr
    approx = [_W(t, dur * i / len(tokens), dur * (i + 1) / len(tokens)) for i, t in enumerate(tokens)]
    aligned = align_words(AudioBuffer(samples=audio[None, :], sample_rate=sr), approx, paths, language,
                          cancel_token=cancel_token)
    first = len(before_words)
    last = first + len(new_text.split()) - 1
    a = aligned[first] if first < len(aligned) else None
    b = aligned[last] if last < len(aligned) else None
    if a is None or b is None:
        raise RuntimeError(tr("No se pudo localizar la corrección dentro de la frase generada; prueba otra generación."))
    prev_end = aligned[first - 1][1] if first > 0 and aligned[first - 1] else a[0] - 0.04
    next_start = aligned[last + 1][0] if last + 1 < len(aligned) and aligned[last + 1] else b[1] + 0.06
    s0 = max(0.0, (prev_end + a[0]) / 2)
    s1 = min(dur, (b[1] + next_start) / 2)
    return Generated(audio[int(s0 * sr):int(s1 * sr)].astype(np.float32), sr, full, True)


def describe_requirements() -> dict[str, Any]:
    return {"runtime": RUNTIME, "weights": WEIGHTS, "languages": LANGUAGES}
