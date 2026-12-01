"""Lectura, validación, decodificación y escritura segura (SoundFile + FFmpeg)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from core.configuration import AppSettings
from core.exceptions import (
    AudioFormatUnsupportedError,
    AudioIOError,
    FFmpegNotFoundError,
)
from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from core.validation import validate_audio_input_path
from engine.audio_types import AudioBuffer, AudioMetadata

logger = logging.getLogger("zentralaudio.audio_io")

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_SOUNDFILE_DIRECT_EXTS = frozenset({".wav", ".flac", ".aiff", ".aif", ".ogg"})


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    return kwargs


def _subtype_to_bit_depth(subtype: str | None) -> int | None:
    if not subtype:
        return None
    mapping = {
        "PCM_S8": 8,
        "PCM_U8": 8,
        "PCM_16": 16,
        "PCM_24": 24,
        "PCM_32": 32,
        "FLOAT": 32,
        "DOUBLE": 64,
    }
    return mapping.get(subtype.upper())


def _bit_depth_to_subtype(bit_depth: int, export_format: str) -> str:
    fmt = export_format.lower()
    if fmt == "flac":
        return "PCM_16" if bit_depth == 16 else "PCM_24"
    if bit_depth == 16:
        return "PCM_16"
    if bit_depth == 24:
        return "PCM_24"
    return "FLOAT"


def probe_audio_info(
    path: str | Path,
    *,
    paths: AppPaths | None = None,
    config: AppSettings | None = None,
) -> AudioMetadata:
    """Inspecciona metadatos de un audio validando que se pueda abrir."""
    resolved = validate_audio_input_path(path)
    if resolved.suffix.lower() in _SOUNDFILE_DIRECT_EXTS:
        try:
            info = sf.info(str(resolved))
            if info.frames <= 0 or info.samplerate <= 0:
                raise AudioFormatUnsupportedError(tr("El archivo '{0}' no contiene tramas válidas.").format(resolved.name))
            return AudioMetadata(
                file_path=str(resolved),
                sample_rate=int(info.samplerate),
                channels=int(info.channels),
                bit_depth=_subtype_to_bit_depth(info.subtype),
                duration_seconds=float(info.duration),
                num_samples=int(info.frames),
                codec_name=str(info.format),
            )
        except Exception as exc:
            logger.debug("sf.info falló para %s, intentando ffprobe: %s", resolved.name, exc)

    app_paths = paths or AppPaths.detect()
    custom = config.ffmpeg_custom_path if config else None
    ffprobe = app_paths.find_ffprobe(custom)
    if ffprobe is None:
        raise FFmpegNotFoundError(
            tr("No se pudo inspeccionar '{0}' sin FFmpeg/FFprobe.").format(resolved.name),
            details=tr("Coloca ffmpeg.exe y ffprobe.exe en la carpeta 'bin/' o en el PATH."),
        )

    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(resolved),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_subprocess_kwargs())
    if proc.returncode != 0:
        raise AudioFormatUnsupportedError(
            tr("No se pudo leer la cabecera de audio de '{0}'.").format(resolved.name),
            details=proc.stderr.strip(),
        )
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise AudioFormatUnsupportedError(tr("El archivo '{0}' no contiene ninguna pista de audio.").format(resolved.name))
    st = streams[0]
    sr = int(st.get("sample_rate") or 0)
    ch = int(st.get("channels") or 0)
    dur = float(st.get("duration") or (data.get("format") or {}).get("duration") or 0.0)
    raw_bits = st.get("bits_per_raw_sample")
    bit_depth = int(raw_bits) if raw_bits and str(raw_bits).isdigit() else None
    if sr <= 0 or ch <= 0:
        raise AudioFormatUnsupportedError(tr("Metadatos de audio inválidos en '{0}'.").format(resolved.name))

    return AudioMetadata(
        file_path=str(resolved),
        sample_rate=sr,
        channels=ch,
        bit_depth=bit_depth,
        duration_seconds=dur,
        num_samples=int(round(dur * sr)),
        codec_name=str(st.get("codec_name") or resolved.suffix.lstrip(".")),
    )


def load_audio(
    path: str | Path,
    *,
    paths: AppPaths | None = None,
    config: AppSettings | None = None,
) -> tuple[AudioBuffer, AudioMetadata]:
    """Carga y decodifica un archivo en float32 preservando su frecuencia original."""
    resolved = validate_audio_input_path(path)
    ext = resolved.suffix.lower()

    if ext in _SOUNDFILE_DIRECT_EXTS:
        try:
            info = sf.info(str(resolved))
            samples, sr = sf.read(str(resolved), dtype="float32", always_2d=True)
            if samples.size == 0:
                raise AudioFormatUnsupportedError(tr("El archivo '{0}' no contiene audio.").format(resolved.name))
            buf = AudioBuffer(samples=samples.T, sample_rate=int(sr))
            meta = AudioMetadata(
                file_path=str(resolved),
                sample_rate=buf.sample_rate,
                channels=buf.channels,
                bit_depth=_subtype_to_bit_depth(info.subtype),
                duration_seconds=buf.duration_seconds,
                num_samples=buf.num_samples,
                codec_name=str(info.format),
            )
            return buf, meta
        except AudioFormatUnsupportedError:
            raise
        except Exception as exc:
            logger.debug("Lectura directa SoundFile falló para %s (%s); probando FFmpeg.", resolved.name, exc)

    return _decode_with_ffmpeg(resolved, paths=paths, config=config)


def _decode_with_ffmpeg(
    resolved: Path,
    *,
    paths: AppPaths | None,
    config: AppSettings | None,
) -> tuple[AudioBuffer, AudioMetadata]:
    app_paths = paths or AppPaths.detect()
    custom = config.ffmpeg_custom_path if config else None
    ffmpeg = app_paths.find_ffmpeg(custom)
    if ffmpeg is None:
        raise FFmpegNotFoundError(
            tr("Se requiere FFmpeg para decodificar el formato '{0}'.").format(resolved.suffix),
            details=tr("Coloca ffmpeg.exe en 'bin/' o configúralo en Ajustes."),
        )

    probed: AudioMetadata | None = None
    try:
        probed = probe_audio_info(resolved, paths=app_paths, config=config)
    except Exception:
        probed = None

    with tempfile.TemporaryDirectory(prefix="zentral_dec_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            str(ffmpeg),
            "-y",
            "-v",
            "error",
            "-i",
            str(resolved),
            "-vn",
            "-c:a",
            "pcm_f32le",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_subprocess_kwargs())
        if proc.returncode != 0 or not tmp_wav.is_file():
            raise AudioFormatUnsupportedError(
                tr("FFmpeg no pudo decodificar '{0}'.").format(resolved.name),
                details=proc.stderr.strip(),
            )

        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        if data.size == 0:
            raise AudioFormatUnsupportedError(tr("El archivo '{0}' decodificado está vacío.").format(resolved.name))

        buf = AudioBuffer(samples=data.T, sample_rate=int(sr))
        meta = AudioMetadata(
            file_path=str(resolved),
            sample_rate=buf.sample_rate,
            channels=buf.channels,
            bit_depth=probed.bit_depth if probed else None,
            duration_seconds=buf.duration_seconds,
            num_samples=buf.num_samples,
            codec_name=probed.codec_name if probed else resolved.suffix.lstrip("."),
        )
        return buf, meta


def write_audio(
    buffer: AudioBuffer,
    output_path: Path,
    *,
    export_format: str,
    bit_depth: int = 24,
    mp3_bitrate_kbps: int = 320,
    paths: AppPaths | None = None,
    config: AppSettings | None = None,
    cancel_token: CancellationToken | None = None,
) -> AudioMetadata:
    """Escribe el audio de forma atómica y verifica que el archivo final se pueda abrir."""
    fmt = export_format.lower().strip()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = output_path.with_name(f".{output_path.stem}.tmp.{fmt}")

    try:
        if cancel_token:
            cancel_token.raise_if_cancelled()

        safe_samples = np.clip(buffer.samples, -1.0, 1.0).astype(np.float32, copy=False)

        if fmt in ("wav", "flac"):
            subtype = _bit_depth_to_subtype(bit_depth, fmt)
            sf_format = "WAV" if fmt == "wav" else "FLAC"
            sf.write(
                str(tmp_target),
                safe_samples.T,
                buffer.sample_rate,
                subtype=subtype,
                format=sf_format,
            )
        elif fmt == "mp3":
            app_paths = paths or AppPaths.detect()
            custom = config.ffmpeg_custom_path if config else None
            ffmpeg = app_paths.find_ffmpeg(custom)
            if ffmpeg is None:
                raise FFmpegNotFoundError(
                    tr("Se requiere FFmpeg para exportar en formato MP3."),
                    details=tr("Configura ffmpeg.exe en Ajustes o exporta en WAV/FLAC."),
                )
            with tempfile.TemporaryDirectory(prefix="zentral_enc_") as tmp_dir:
                wav_in = Path(tmp_dir) / "stage.wav"
                sf.write(str(wav_in), safe_samples.T, buffer.sample_rate, subtype="FLOAT", format="WAV")
                if cancel_token:
                    cancel_token.raise_if_cancelled()
                cmd = [
                    str(ffmpeg),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(wav_in),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    f"{int(mp3_bitrate_kbps)}k",
                    str(tmp_target),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_subprocess_kwargs())
                if proc.returncode != 0 or not tmp_target.is_file():
                    raise AudioIOError(
                        tr("Error al codificar el archivo MP3 con FFmpeg."),
                        details=proc.stderr.strip(),
                    )
        else:
            raise AudioFormatUnsupportedError(tr("Formato de salida no soportado: '{0}'").format(export_format))

        if cancel_token:
            cancel_token.raise_if_cancelled()

        os.replace(tmp_target, output_path)
        verified_buf, verified_meta = load_audio(output_path, paths=paths, config=config)
        if verified_buf.num_samples == 0:
            raise AudioIOError(tr("El archivo exportado resultó vacío: {0}").format(output_path))
        return verified_meta
    except BaseException:
        tmp_target.unlink(missing_ok=True)
        raise
