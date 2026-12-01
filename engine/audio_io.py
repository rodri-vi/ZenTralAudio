"""Lectura, validación, decodificación y escritura segura (SoundFile + FFmpeg)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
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
    JobCancelledError,
)
from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from core.validation import validate_audio_input_path
from engine.audio_types import AudioBuffer, AudioMetadata

logger = logging.getLogger("zentralaudio.audio_io")

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_SOUNDFILE_BASE_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}


def _libsndfile_supports_mp3() -> bool:
    """libsndfile >= 1.1 lee y escribe MP3 sin depender de FFmpeg."""
    try:
        return "MP3" in sf.available_formats()
    except Exception:
        return False


_LIBSNDFILE_MP3 = _libsndfile_supports_mp3()
# MP3 se decodifica con libsndfile cuando está disponible (incluido en las
# ruedas de soundfile >= 0.12 para macOS y Windows). FFmpeg queda como respaldo
# y sigue siendo necesario para M4A/AAC.
_SOUNDFILE_DIRECT_EXTS = frozenset(_SOUNDFILE_BASE_EXTS | ({".mp3"} if _LIBSNDFILE_MP3 else set()))
_FFMPEG_HINT = (
    tr("Coloca ffmpeg en la carpeta 'bin/' de la aplicación, instálalo (p. ej. con Homebrew) "
    "o configúralo en Ajustes.")
)


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    return kwargs


def _run_subprocess_cancellable(
    command: list[str],
    *,
    cancel_token: CancellationToken | None = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta FFmpeg/FFprobe permitiendo terminar el proceso al cancelar."""
    if cancel_token is None:
        return subprocess.run(command, **kwargs)

    cancel_token.raise_if_cancelled()
    process = subprocess.Popen(command, **kwargs)
    try:
        while True:
            if cancel_token.is_cancelled:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.communicate(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                cancel_token.raise_if_cancelled()

            try:
                stdout, stderr = process.communicate(timeout=0.1)
                cancel_token.raise_if_cancelled()
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.communicate(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
        raise


def _read_soundfile_cancellable(
    file_path: str | Path,
    *,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, Any]:
    """Lee audio por bloques para que una carga grande se pueda cancelar."""
    info = sf.info(str(file_path))
    if info.frames <= 0 or info.channels <= 0 or info.samplerate <= 0:
        raise AudioFormatUnsupportedError(tr("El archivo '{0}' no contiene audio válido.").format(Path(file_path).name))

    samples = np.empty((int(info.frames), int(info.channels)), dtype=np.float32)
    offset = 0
    with sf.SoundFile(str(file_path), mode="r") as source:
        while offset < info.frames:
            if cancel_token:
                cancel_token.raise_if_cancelled()
            block = source.read(
                frames=min(65536, int(info.frames) - offset),
                dtype="float32",
                always_2d=True,
            )
            if block.size == 0:
                break
            end = min(int(info.frames), offset + int(block.shape[0]))
            samples[offset:end] = block[: end - offset]
            offset = end

    if cancel_token:
        cancel_token.raise_if_cancelled()
    if offset == 0:
        raise AudioFormatUnsupportedError(tr("El archivo '{0}' está vacío.").format(Path(file_path).name))
    return samples[:offset], info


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
    cancel_token: CancellationToken | None = None,
) -> AudioMetadata:
    """Inspecciona un archivo sin cargarlo entero en memoria cuando es posible."""
    if cancel_token:
        cancel_token.raise_if_cancelled()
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
            details=_FFMPEG_HINT,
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
    proc = _run_subprocess_cancellable(
        cmd, cancel_token=cancel_token, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", **_subprocess_kwargs(),
    )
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
    cancel_token: CancellationToken | None = None,
) -> tuple[AudioBuffer, AudioMetadata]:
    """Carga y decodifica un archivo de audio en float32 conservando su frecuencia original."""
    if cancel_token:
        cancel_token.raise_if_cancelled()
    resolved = validate_audio_input_path(path)
    ext = resolved.suffix.lower()

    if ext in _SOUNDFILE_DIRECT_EXTS:
        try:
            samples, info = _read_soundfile_cancellable(resolved, cancel_token=cancel_token)
            if samples.size == 0:
                raise AudioFormatUnsupportedError(tr("El archivo '{0}' no contiene audio.").format(resolved.name))
            buf = AudioBuffer(samples=samples.T, sample_rate=int(info.samplerate))
            meta = AudioMetadata(
                file_path=str(resolved),
                sample_rate=buf.sample_rate,
                channels=buf.channels,
                bit_depth=_subtype_to_bit_depth(info.subtype),
                duration_seconds=buf.duration_seconds,
                num_samples=buf.num_samples,
                codec_name=str(info.format),
            )
            if cancel_token:
                cancel_token.raise_if_cancelled()
            return buf, meta
        except (AudioFormatUnsupportedError, JobCancelledError):
            raise
        except Exception as exc:
            logger.debug("Lectura directa SoundFile falló para %s (%s); probando FFmpeg.", resolved.name, exc)

    return _decode_with_ffmpeg(resolved, paths=paths, config=config, cancel_token=cancel_token)


def _decode_with_ffmpeg(
    resolved: Path,
    *,
    paths: AppPaths | None,
    config: AppSettings | None,
    cancel_token: CancellationToken | None = None,
) -> tuple[AudioBuffer, AudioMetadata]:
    if cancel_token:
        cancel_token.raise_if_cancelled()
    app_paths = paths or AppPaths.detect()
    custom = config.ffmpeg_custom_path if config else None
    ffmpeg = app_paths.find_ffmpeg(custom)
    if ffmpeg is None:
        raise FFmpegNotFoundError(
            tr("Se requiere FFmpeg para decodificar el formato '{0}'.").format(resolved.suffix),
            details=_FFMPEG_HINT,
        )

    # Intentar obtener metadatos originales primero si ffprobe está disponible
    probed: AudioMetadata | None = None
    try:
        probed = probe_audio_info(
            resolved, paths=app_paths, config=config, cancel_token=cancel_token
        )
    except JobCancelledError:
        raise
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
        proc = _run_subprocess_cancellable(
            cmd, cancel_token=cancel_token, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", **_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not tmp_wav.is_file():
            raise AudioFormatUnsupportedError(
                tr("FFmpeg no pudo decodificar '{0}'.").format(resolved.name),
                details=_describe_ffmpeg_failure(ffmpeg, proc.returncode, proc.stderr),
            )

        data, decoded_info = _read_soundfile_cancellable(tmp_wav, cancel_token=cancel_token)
        if data.size == 0:
            raise AudioFormatUnsupportedError(tr("El archivo '{0}' decodificado está vacío.").format(resolved.name))

        buf = AudioBuffer(samples=data.T, sample_rate=int(decoded_info.samplerate))
        meta = AudioMetadata(
            file_path=str(resolved),
            sample_rate=buf.sample_rate,
            channels=buf.channels,
            bit_depth=probed.bit_depth if probed else None,
            duration_seconds=buf.duration_seconds,
            num_samples=buf.num_samples,
            codec_name=probed.codec_name if probed else resolved.suffix.lstrip("."),
        )
        if cancel_token:
            cancel_token.raise_if_cancelled()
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
    comment: str | None = None,
) -> AudioMetadata:
    """Escribe el audio de forma atómica y verifica la integridad básica del archivo final.

    ``comment`` queda en los metadatos del archivo (p. ej. que contiene voz generada).
    """
    fmt = export_format.lower().strip()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = output_path.with_name(f".{output_path.stem}.tmp.{fmt}")

    try:
        if cancel_token:
            cancel_token.raise_if_cancelled()

        if fmt in ("wav", "flac"):
            subtype = _bit_depth_to_subtype(bit_depth, fmt)
            _write_pcm_in_blocks(buffer, tmp_target, subtype=subtype, sf_format="WAV" if fmt == "wav" else "FLAC",
                                 cancel_token=cancel_token, comment=comment)
        elif fmt == "mp3":
            safe_samples = np.clip(buffer.samples, -1.0, 1.0).astype(np.float32, copy=False)
            app_paths = paths or AppPaths.detect()
            custom = config.ffmpeg_custom_path if config else None
            ffmpeg = app_paths.find_ffmpeg(custom)
            ffmpeg_error: str | None = None
            if ffmpeg is not None:
                ffmpeg_error = _encode_mp3_with_ffmpeg(
                    ffmpeg, safe_samples, buffer.sample_rate, tmp_target, mp3_bitrate_kbps, cancel_token, comment
                )
                if ffmpeg_error is not None:
                    logger.warning("FFmpeg no pudo codificar MP3; usando libsndfile: %s", ffmpeg_error)
            if ffmpeg is None or ffmpeg_error is not None:
                if not _LIBSNDFILE_MP3:
                    raise FFmpegNotFoundError(
                        tr("Se requiere FFmpeg para exportar en formato MP3."),
                        details=ffmpeg_error or _FFMPEG_HINT,
                    )
                tmp_target.unlink(missing_ok=True)
                _encode_mp3_with_libsndfile(safe_samples, buffer.sample_rate, tmp_target, mp3_bitrate_kbps, comment)
        else:
            raise AudioFormatUnsupportedError(tr("Formato de salida no soportado: '{0}'").format(export_format))

        if cancel_token:
            cancel_token.raise_if_cancelled()

        os.replace(tmp_target, output_path)
        return _verify_written_file(output_path, fmt, paths=paths, config=config, cancel_token=cancel_token)
    except BaseException:
        tmp_target.unlink(missing_ok=True)
        raise


WRITE_BLOCK_FRAMES = 1 << 18  # ~5 s a 48 kHz: memoria acotada al exportar grabaciones largas
_DITHER_SEED = 0x5A17  # dither reproducible: exportar dos veces lo mismo da el mismo archivo


def tpdf_dither_to_int16(block: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cuantiza a 16 bits con dither TPDF de ±1 LSB (triangular), el estándar de masterización.

    Sin dither, el redondeo a 16 bits convierte el error de cuantización en
    distorsión armónica audible en fundidos, colas de sala y pasajes suaves; el
    dither lo transforma en un ruido blanco constante a −96 dBFS, inaudible.
    """
    scaled = np.asarray(block, dtype=np.float64) * 32767.0
    noise = rng.random(scaled.shape) - rng.random(scaled.shape)
    return np.clip(np.round(scaled + noise), -32768, 32767).astype(np.int16)


def _write_pcm_in_blocks(buffer: AudioBuffer, target: Path, *, subtype: str, sf_format: str,
                         cancel_token: CancellationToken | None, comment: str | None = None) -> None:
    """Escribe WAV/FLAC por bloques (sin copias completas del audio) con dither a 16 bits."""
    rng = np.random.default_rng(_DITHER_SEED)
    with sf.SoundFile(str(target), mode="w", samplerate=buffer.sample_rate, channels=buffer.channels,
                      subtype=subtype, format=sf_format) as handle:
        if comment:
            handle.comment = comment
        for start in range(0, buffer.num_samples, WRITE_BLOCK_FRAMES):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            block = np.clip(buffer.samples[:, start : start + WRITE_BLOCK_FRAMES], -1.0, 1.0).T
            if subtype == "PCM_16":
                handle.write(np.ascontiguousarray(tpdf_dither_to_int16(block, rng)))
            else:
                handle.write(np.ascontiguousarray(block, dtype=np.float32))


def _verify_written_file(path: Path, fmt: str, *, paths: AppPaths | None, config: AppSettings | None,
                         cancel_token: CancellationToken | None) -> AudioMetadata:
    """Comprueba el archivo escrito sin decodificarlo entero (antes se cargaba completo en memoria)."""
    meta = probe_audio_info(path, paths=paths, config=config, cancel_token=cancel_token)
    if meta.num_samples <= 0:
        raise AudioIOError(tr("El archivo exportado resultó vacío: {0}").format(path))
    if fmt in ("wav", "flac"):
        # Leer el final confirma que los datos están completos y son decodificables.
        with sf.SoundFile(str(path)) as handle:
            handle.seek(max(0, handle.frames - 4096))
            if handle.read(4096, dtype="float32").size == 0:
                raise AudioIOError(tr("El archivo exportado está incompleto: {0}").format(path))
    return meta


def can_encode_mp3(paths: AppPaths | None = None, config: AppSettings | None = None) -> bool:
    """MP3 se puede exportar con FFmpeg o, si falta, con el codificador LAME de libsndfile."""
    if _LIBSNDFILE_MP3:
        return True
    app_paths = paths or AppPaths.detect()
    return app_paths.find_ffmpeg(config.ffmpeg_custom_path if config else None) is not None


def _describe_ffmpeg_failure(ffmpeg: Path, returncode: int, stderr: str | None) -> str:
    """Explica fallos típicos de FFmpeg, incluido el bloqueo de Gatekeeper en macOS."""
    detail = (stderr or "").strip()
    if sys.platform == "darwin" and returncode in (-9, 137):
        return (
            tr("macOS bloqueó la ejecución de {0} (binario descargado en cuarentena o sin firma válida). "
               "Usa el FFmpeg incluido en la app, instala FFmpeg con Homebrew o desbloquéalo en Ajustes del "
               "Sistema > Privacidad y seguridad.").format(ffmpeg)
        )
    return detail or tr("FFmpeg terminó con código {0}.").format(returncode)


def _encode_mp3_with_ffmpeg(
    ffmpeg: Path,
    samples: np.ndarray,
    sample_rate: int,
    target: Path,
    bitrate_kbps: int,
    cancel_token: CancellationToken | None,
    comment: str | None = None,
) -> str | None:
    """Codifica con libmp3lame. Devuelve None si tuvo éxito o el motivo del fallo."""
    with tempfile.TemporaryDirectory(prefix="zentral_enc_") as tmp_dir:
        wav_in = Path(tmp_dir) / "stage.wav"
        sf.write(str(wav_in), samples.T, sample_rate, subtype="FLOAT", format="WAV")
        if cancel_token:
            cancel_token.raise_if_cancelled()
        cmd = [
            str(ffmpeg), "-y", "-v", "error", "-i", str(wav_in),
            "-c:a", "libmp3lame", "-b:a", f"{int(bitrate_kbps)}k",
            *(["-metadata", f"comment={comment}"] if comment else []), "-f", "mp3", str(target),
        ]
        try:
            proc = _run_subprocess_cancellable(
                cmd, cancel_token=cancel_token, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", **_subprocess_kwargs(),
            )
        except OSError as exc:
            return str(exc)
        if proc.returncode != 0 or not target.is_file():
            return _describe_ffmpeg_failure(ffmpeg, proc.returncode, proc.stderr)
    return None


def _encode_mp3_with_libsndfile(samples: np.ndarray, sample_rate: int, target: Path, bitrate_kbps: int,
                                comment: str | None = None) -> None:
    """Codificador MP3 integrado (LAME vía libsndfile), sin procesos externos."""
    if sample_rate not in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000):
        raise AudioFormatUnsupportedError(
            tr("MP3 no admite {0} Hz. Exporta en WAV/FLAC o remuestrea a 44.1/48 kHz.").format(sample_rate)
        )
    # compression_level 0.0 = máxima calidad (320 kbps en CBR); 1.0 = mínima.
    level = max(0.0, min(1.0, (320.0 - float(bitrate_kbps)) / (320.0 - 32.0)))
    with sf.SoundFile(str(target), mode="w", samplerate=sample_rate, channels=samples.shape[0], format="MP3",
                      subtype="MPEG_LAYER_III", compression_level=level, bitrate_mode="CONSTANT") as handle:
        if comment:
            handle.comment = comment
        handle.write(np.ascontiguousarray(samples.T))
