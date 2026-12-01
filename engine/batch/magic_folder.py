"""Carpeta mágica: procesa automáticamente los audios que aparecen en una carpeta.

- Solo procesa archivos *estables* (su tamaño y fecha no cambian entre dos
  sondeos), para no leer un archivo que todavía se está copiando.
- Un registro (``.zentralaudio_procesados.json`` en la carpeta de salida)
  recuerda lo ya procesado por nombre, tamaño y fecha: reiniciar la app no
  vuelve a procesar nada, y un archivo sustituido por otro con el mismo nombre
  sí se procesa de nuevo.
- Modo ``auto``: cada archivo se diagnostica y se procesa con el modelo y el
  preset recomendados para él. Modo ``current``: usa los ajustes de la app.
- Usa su propia instancia de ProcessingPipeline para no desalojar las cachés
  de la previsualización que el usuario tiene abierta.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.i18n import tr
from core.validation import SUPPORTED_INPUT_EXTENSIONS

logger = logging.getLogger("zentralaudio.magic_folder")

LEDGER_NAME = ".zentralaudio_procesados.json"
OUTPUT_SUFFIX = "_zentral"


def file_key(path: Path) -> str:
    stat = path.stat()
    return f"{path.name}|{stat.st_size}|{int(stat.st_mtime)}"


class ProcessedLedger:
    """Registro persistente de archivos ya procesados."""

    def __init__(self, output_dir: Path) -> None:
        self.path = output_dir / LEDGER_NAME
        self._entries: dict[str, dict[str, Any]] = {}
        try:
            self._entries = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._entries = {}

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def add(self, key: str, info: dict[str, Any]) -> None:
        self._entries[key] = info
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)


class FolderScanner:
    """Detecta archivos de audio nuevos y estables en una carpeta."""

    def __init__(self, input_dir: Path, ledger: ProcessedLedger) -> None:
        self.input_dir = input_dir
        self.ledger = ledger
        self._last_seen: dict[Path, tuple[int, int]] = {}

    def scan(self) -> list[Path]:
        ready: list[Path] = []
        current: dict[Path, tuple[int, int]] = {}
        try:
            entries = sorted(self.input_dir.iterdir())
        except OSError:
            return []
        for path in entries:
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            signature = (stat.st_size, int(stat.st_mtime_ns))
            current[path] = signature
            stable = self._last_seen.get(path) == signature and stat.st_size > 0
            if stable and file_key(path) not in self.ledger:
                ready.append(path)
        self._last_seen = current
        return ready


@dataclass
class MagicResult:
    source: Path
    output: Path
    model_id: str
    preset_id: str
    seconds: float
    quality_before: float | None = None
    quality_after: float | None = None


def build_state_for(model_id: str, preset_id: str, paths: Any) -> dict[str, Any]:
    """Estado de pipeline equivalente al de la app para un modelo + preset."""
    from presets.preset_manager import PresetManager

    resolution = PresetManager(paths).resolve_for_model(preset_id, model_id)
    params = dict(resolution.params)
    params.setdefault("device", "auto")
    return {
        "model_id": model_id,
        "preset_id": preset_id,
        "intensity": resolution.intensity,
        "advanced_params": params,
        "environment": {"enabled": False, "environment_id": "estudio", "ir_path": None,
                        "acoustics": {}, "master_volume": 0.6, "layers": []},
        "output_safety": {"true_peak_ceiling_db": -1.0, "loudness_match_preview": True},
    }


def output_path_for(source: Path, output_dir: Path, export_format: str) -> Path:
    candidate = output_dir / f"{source.stem}{OUTPUT_SUFFIX}.{export_format}"
    counter = 2
    while candidate.exists():
        candidate = output_dir / f"{source.stem}{OUTPUT_SUFFIX}_{counter}.{export_format}"
        counter += 1
    return candidate


def process_file(
    source: Path,
    output_dir: Path,
    *,
    mode: str,
    export_format: str,
    paths: Any,
    settings: Any,
    current_state: dict[str, Any] | None,
    pick_model: Callable[[str], str],
    cancel_token: Any = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> MagicResult:
    """Procesa un archivo y lo escribe en ``output_dir``."""
    from engine.analysis.diagnostics import analyze_recording
    from engine.analysis.quality import score_quality
    from engine.audio_io import load_audio, write_audio
    from engine.processing_graph import PipelineConfig
    from engine.processing_pipeline import ProcessingPipeline

    started = time.time()
    buffer, meta = load_audio(source, paths=paths, config=settings, cancel_token=cancel_token)
    before = None
    if mode == "auto" or current_state is None:
        if progress_cb:
            progress_cb(0.05, tr("Diagnosticando {0}...").format(source.name))
        quality = score_quality(buffer)
        before = quality.overall if quality else None
        report = analyze_recording(buffer, codec_name=meta.codec_name, quality=quality)
        model_id = pick_model(report.recommendation.model_id)
        preset_id = report.recommendation.preset_id
        if model_id == "studio_enhance":
            preset_id = "podcast_enhance"
        state = build_state_for(model_id, preset_id, paths)
    else:
        state = dict(current_state)
        model_id = str(state.get("model_id"))
        preset_id = str(state.get("preset_id"))

    # Pipeline propio, con presupuesto pequeño: no toca las cachés de la vista previa.
    pipeline = ProcessingPipeline(memory_budget_bytes=512 * 1024 * 1024)
    rendered = pipeline.render(
        buffer,
        PipelineConfig.from_controller_state(state),
        paths=paths,
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )
    pipeline.clear_cache()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_path_for(source, output_dir, export_format)
    if export_format == "mp3" and rendered.sample_rate not in (32000, 44100, 48000):
        from engine.audio_resampler import resample_audio

        rendered = resample_audio(rendered, 48000)
    write_audio(
        rendered,
        target,
        export_format=export_format,
        bit_depth=24,
        mp3_bitrate_kbps=320,
        paths=paths,
        config=settings,
        cancel_token=cancel_token,
    )
    after_score = score_quality(rendered)
    return MagicResult(
        source=source,
        output=target,
        model_id=model_id,
        preset_id=preset_id,
        seconds=time.time() - started,
        quality_before=before,
        quality_after=after_score.overall if after_score else None,
    )
