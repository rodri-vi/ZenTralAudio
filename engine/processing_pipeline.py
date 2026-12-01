"""Cadena central única de procesamiento con caché multi-etapa y cancelación."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_io import load_audio
from engine.audio_mixer import dry_wet_mix, mix_ambience_layers, spectral_mix
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from engine.dsp.channel_strip import apply_channel_strip
from engine.dsp.dynamics import apply_compressor, apply_noise_gate
from engine.dsp.equalizer import apply_equalizer
from engine.dsp.loudness import normalize_loudness
from engine.dsp.safety_limiter import apply_safety_limiter
from engine.dsp.spatial import apply_spatial_stage
from engine.dsp.spectral_denoise import apply_spectral_denoise
from engine.dsp.vocal_treatment import apply_vocal_treatment
from engine.processing_graph import PipelineConfig

logger = logging.getLogger("zentralaudio.pipeline")


def fingerprint_audio(buffer: AudioBuffer) -> str:
    """Genera una huella determinista rápida del AudioBuffer de entrada."""
    h = hashlib.sha256()
    h.update(f"{buffer.sample_rate}:{buffer.channels}:{buffer.num_samples}".encode("ascii"))
    arr = buffer.samples
    if arr.size <= 65536:
        h.update(arr.tobytes())
    else:
        step = max(1, arr.shape[1] // 16384)
        h.update(np.ascontiguousarray(arr[:, ::step]).tobytes())
    return h.hexdigest()[:24]


def physical_memory_bytes() -> int:
    """RAM física del equipo (8 GiB si no se puede determinar)."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return 8 * 1024**3


def default_cache_budget_bytes() -> int:
    """Presupuesto total de cachés: 25 % de la RAM, entre 768 MB y 4 GB."""
    return int(min(4 * 1024**3, max(768 * 1024**2, physical_memory_bytes() * 0.25)))


def is_dual_mono(samples: np.ndarray, *, tolerance: float = 1e-6) -> bool:
    """True si todos los canales son (prácticamente) idénticos al primero."""
    if samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1] == 0:
        return False
    reference = samples[0]
    # Comparación por bloques: sale en cuanto encuentra una diferencia y no crea
    # una matriz temporal del tamaño completo de la grabación.
    block = 262_144
    for channel in samples[1:]:
        for start in range(0, reference.shape[0], block):
            if np.max(np.abs(channel[start : start + block] - reference[start : start + block])) > tolerance:
                return False
    return True


class PipelineCache:
    """Caché LRU acotada en memoria para evitar recalcular etapas pesadas sin cambios."""

    def __init__(
        self,
        max_entries: int = 8,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._max_entries = max(1, max_entries)
        self._max_bytes = max(0, int(max_bytes))
        self._current_bytes = 0
        self._lock = threading.Lock()
        self._store: OrderedDict[str, AudioBuffer] = OrderedDict()

    def get(self, key: str, *, copy: bool = True) -> AudioBuffer | None:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            self._store.move_to_end(key)
            if copy:
                return item.copy()
            # The cache stores read-only arrays; a shallow AudioBuffer wrapper is safe
            # for pipeline stages that only consume the samples.
            return AudioBuffer(samples=item.samples, sample_rate=item.sample_rate)

    def put(self, key: str, value: AudioBuffer, *, copy: bool = True) -> None:
        size_bytes = int(value.samples.nbytes)
        if self._max_bytes <= 0 or size_bytes > self._max_bytes:
            return

        if copy:
            stored = value.copy()
            stored.samples.setflags(write=False)
        else:
            # Transferimos la propiedad lógica de este buffer a la caché.
            # Las etapas posteriores solo leen sus muestras; se marca readonly
            # para impedir mutaciones accidentales sin duplicar cientos de MB.
            value.samples.setflags(write=False)
            stored = AudioBuffer(samples=value.samples, sample_rate=value.sample_rate)
        with self._lock:
            previous = self._store.pop(key, None)
            if previous is not None:
                self._current_bytes -= int(previous.samples.nbytes)
            self._store[key] = stored
            self._current_bytes += size_bytes
            self._store.move_to_end(key)
            while (
                len(self._store) > self._max_entries
                or self._current_bytes > self._max_bytes
            ):
                _, oldest = self._store.popitem(last=False)
                self._current_bytes -= int(oldest.samples.nbytes)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._current_bytes = 0


class ProcessingPipeline:
    """Ejecuta de forma coherente IA -> DSP -> Dry/Wet -> Ambiente -> Limitador."""

    def __init__(self, memory_budget_bytes: int | None = None) -> None:
        # Todas las cachés de audio comparten un presupuesto proporcional a la RAM
        # (25 %: ~2 GB en un Mac de 8 GB), para no forzar el uso de swap.
        budget = int(memory_budget_bytes or default_cache_budget_bytes())
        self.memory_budget_bytes = budget
        # Reparto pensado para que un audio estéreo de 10 min a 44,1 kHz (211 MB por
        # buffer) mantenga en un Mac de 8 GB sus dos entradas acústicas (original y
        # procesada); si no, se desalojarían mutuamente y cada cambio reconvolucionaría.
        self._ai_cache = PipelineCache(max_entries=2, max_bytes=int(budget * 0.25))
        self._voice_cache = PipelineCache(max_entries=1, max_bytes=int(budget * 0.20))
        self._full_cache = PipelineCache(max_entries=2, max_bytes=int(budget * 0.05))
        self._match_cache_key: str | None = None
        self._match_cache: AudioBuffer | None = None
        try:
            from environments.acoustic_simulator import configure_acoustic_cache_budget

            # Húmeda y directa: 25 % cada una.
            configure_acoustic_cache_budget(int(budget * 0.25))
        except ImportError:
            pass

    def clear_cache(self) -> None:
        self._match_cache_key, self._match_cache = None, None
        self._ai_cache.clear()
        self._voice_cache.clear()
        self._full_cache.clear()
        try:
            from environments.acoustic_simulator import clear_acoustic_caches

            clear_acoustic_caches()
        except ImportError:
            pass

    def render(
        self,
        source: AudioBuffer,
        config: PipelineConfig,
        *,
        paths: AppPaths | None = None,
        cancel_token: CancellationToken | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> AudioBuffer:
        """Renderiza la cadena completa devolviendo un nuevo AudioBuffer seguro."""
        config.validate()
        if cancel_token:
            cancel_token.raise_if_cancelled()

        src_fp = fingerprint_audio(source)
        full_key = config.full_cache_key(src_fp)
        cached_full = self._full_cache.get(full_key)
        if cached_full is not None:
            return cached_full

        app_paths = paths or AppPaths.detect()

        if progress_cb:
            progress_cb(0.05, tr("Preparando señal..."))

        # Atajo técnico: con intensidad 0 y nada más activo, devolver la señal original segura.
        # «Igualar voces» y la sonoridad de salida no dependen de la intensidad: si están
        # activos hay que pasar por sus etapas aunque la restauración esté a 0.
        adv = config.advanced_params
        match_active = bool(adv.get("match_enabled", False)) and isinstance(adv.get("match_profile"), dict)
        loudness_active = bool(adv.get("loudnorm_enabled", False))
        if (config.intensity == 0 and not config.environment_enabled and not config.strip_enabled
                and not match_active and not loudness_active):
            out = apply_safety_limiter(source, ceiling_db=config.true_peak_ceiling_db)
            self._full_cache.put(full_key, out)
            return out

        # Etapas IA + DSP: la señal vocal procesada al 100 % se calcula una sola vez.
        # La intensidad solo cambia la mezcla Dry/Wet, nunca vuelve a ejecutar los filtros.
        if config.intensity > 0:
            voice_key = config.voice_stage_cache_key(src_fp)
            dsp_voice = self._voice_cache.get(voice_key, copy=False)
            if dsp_voice is None:
                voice_after_ai = self._run_ai_stage(
                    source,
                    config,
                    src_fp=src_fp,
                    paths=app_paths,
                    cancel_token=cancel_token,
                    progress_cb=progress_cb,
                )

                if cancel_token:
                    cancel_token.raise_if_cancelled()

                if progress_cb:
                    progress_cb(0.55, tr("Aplicando cadena DSP vocal al 100 %..."))
                dsp_voice = self._run_dsp_stage(voice_after_ai, config)
                # Aunque el render haya quedado obsoleto por mover el control,
                # este resultado sigue siendo válido para la misma señal y parámetros.
                self._voice_cache.put(voice_key, dsp_voice, copy=False)
            elif progress_cb:
                progress_cb(0.55, tr("Reutilizando voz procesada; ajustando mezcla Dry/Wet..."))

            ratio = config.intensity / 100.0
            coherent = self._phase_coherent(config, app_paths)
            restored_voice = (dry_wet_mix if coherent else spectral_mix)(source, dsp_voice, ratio)
            voice_token = f"{voice_key}:{config.intensity}"
            # La voz restaurada es (1-k)·original + k·procesada: el ambiente reutiliza
            # la convolución de cada parte y la intensidad no obliga a recalcularla.
            voice_components = [
                (source, f"source:{src_fp}", 1.0 - ratio),
                (dsp_voice, f"voice:{voice_key}", ratio),
            ]
            if not coherent:  # la mezcla por espectro no es una suma de las dos
                voice_components = [(restored_voice, voice_token, 1.0)]
        else:
            restored_voice = source.copy()
            voice_token = f"source:{src_fp}"
            voice_components = [(source, voice_token, 1.0)]

        if cancel_token:
            cancel_token.raise_if_cancelled()

        # Etapa 3b: igualar con una voz de referencia (timbre y sala).
        matched = self._apply_voice_match(restored_voice, config, voice_token)
        if matched is not restored_voice:
            restored_voice, voice_token = matched
            voice_components = [(restored_voice, voice_token, 1.0)]

        # Etapa 3c: tira de canal de la voz (EQ, puerta, expansor, compresor, limitador).
        if config.strip_enabled:
            if progress_cb:
                progress_cb(0.75, tr("Aplicando dinámica y ecualización..."))
            restored_voice = apply_channel_strip(restored_voice, config.strip)
            voice_token = f"{voice_token}:strip:{config.strip_token()}"
            voice_components = [(restored_voice, voice_token, 1.0)]

        # Etapa 4: Simulación acústica y mezcla de capas ambientales
        if config.environment_enabled:
            if progress_cb:
                progress_cb(0.80, tr("Simulando ambiente acústico..."))
            final_mix = self._run_environment_stage(
                restored_voice,
                config,
                paths=app_paths,
                cancel_token=cancel_token,
                voice_token=voice_token,
                voice_components=voice_components,
            )
        else:
            final_mix = restored_voice

        # Etapa 5: sonoridad de entrega (p. ej. −16 LUFS para podcast) y control de picos
        final_mix = self._apply_output_loudness(final_mix, config)
        if progress_cb:
            progress_cb(0.95, tr("Control de picos de salida..."))
        safe_out = apply_safety_limiter(final_mix, ceiling_db=config.true_peak_ceiling_db)
        self._full_cache.put(full_key, safe_out)
        if progress_cb:
            progress_cb(1.0, tr("Procesamiento completado"))
        return safe_out

    def render_preview_window(
        self,
        source: AudioBuffer,
        config: PipelineConfig,
        start: int,
        end: int,
        *,
        paths: AppPaths | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> np.ndarray | None:
        """Render rápido y aproximado de ``[start, end)`` para escuchar un cambio al instante.

        Solo merece la pena cuando hay que recalcular la cadena DSP vocal de una
        grabación larga. Reutiliza el resultado de IA ya cacheado del archivo
        completo y procesa únicamente el fragmento (con margen previo para que
        filtros y reverberación se asienten). La reducción de ruido estima el
        perfil de ruido con el fragmento, así que puede diferir ligeramente del
        render completo, que lo sustituye en cuanto termina.

        Devuelve ``None`` si no aporta nada (el render completo será rápido o la
        IA aún no está calculada). Nunca escribe en las cachés.
        """
        config.validate()
        if config.intensity <= 0:
            return None
        sr = source.sample_rate
        total = source.num_samples
        start = max(0, min(total, int(start)))
        end = max(start, min(total, int(end)))
        if end - start < sr:
            return None

        src_fp = fingerprint_audio(source)
        if self._full_cache.get(config.full_cache_key(src_fp), copy=False) is not None:
            return None
        if (self._voice_cache.get(config.voice_stage_cache_key(src_fp), copy=False) is not None
                and not (config.strip_enabled and config.environment_enabled)):
            # Con la voz ya calculada el render completo es rápido, salvo si la tira de canal
            # cambia la voz que entra en la sala (obliga a recalcular la convolución).
            return None

        ai_full: AudioBuffer | None = None
        if config.ai_enabled:
            ai_full = self._ai_cache.get(config.ai_stage_cache_key(src_fp), copy=False)
            if ai_full is None:
                try:
                    from models.model_registry import get_global_registry

                    adapter = get_global_registry(paths or AppPaths.detect()).get_adapter(config.model_id)
                    if adapter is not None and adapter.is_ready_for_inference():
                        return None  # la IA debe procesar el archivo completo primero
                except ImportError:
                    pass

        pre_roll = int(sr * (8.0 if config.environment_enabled else 2.0))
        a = max(0, start - pre_roll)
        segment = AudioBuffer(samples=source.samples[:, a:end], sample_rate=sr)
        voice_in = (
            AudioBuffer(samples=ai_full.samples[:, a:end], sample_rate=sr) if ai_full is not None else segment
        )
        if cancel_token:
            cancel_token.raise_if_cancelled()
        dsp_segment = self._run_dsp_stage(voice_in, config)
        mix = dry_wet_mix if self._phase_coherent(config, paths or AppPaths.detect()) else spectral_mix
        restored = mix(segment, dsp_segment, config.intensity / 100.0)
        matched = self._apply_voice_match(restored, config, None, cacheable=False)
        if matched is not restored:
            restored = matched[0]
        if config.strip_enabled:
            restored = apply_channel_strip(restored, config.strip)
        if cancel_token:
            cancel_token.raise_if_cancelled()
        if config.environment_enabled:
            restored = self._run_environment_stage(
                restored,
                config,
                paths=paths or AppPaths.detect(),
                cancel_token=cancel_token,
                cacheable=False,
            )
        restored = self._apply_output_loudness(restored, config)
        safe = apply_safety_limiter(restored, ceiling_db=config.true_peak_ceiling_db)
        return np.ascontiguousarray(safe.samples[:, start - a : end - a], dtype=np.float32)

    @staticmethod
    def _phase_coherent(config: PipelineConfig, paths: AppPaths) -> bool:
        """¿Se puede sumar lo procesado con el original? (No, si un modelo ha vuelto a generar la voz.)"""
        if not config.ai_enabled:
            return True
        try:
            from models.model_registry import get_global_registry
        except ImportError:
            return True
        adapter = get_global_registry(paths).get_adapter(config.model_id)
        if adapter is None or not adapter.is_ready_for_inference():
            return True
        return adapter.get_capabilities().phase_coherent

    def _run_ai_stage(
        self,
        source: AudioBuffer,
        config: PipelineConfig,
        *,
        src_fp: str,
        paths: AppPaths,
        cancel_token: CancellationToken | None,
        progress_cb: Callable[[float, str], None] | None,
    ) -> AudioBuffer:
        if not config.ai_enabled or config.intensity == 0:
            return source.copy()

        ai_key = config.ai_stage_cache_key(src_fp)
        cached_ai = self._ai_cache.get(ai_key, copy=False)
        if cached_ai is not None:
            return cached_ai

        try:
            from models.model_registry import get_global_registry  # type: ignore[import-not-found]
        except ImportError:
            logger.debug("Módulo de modelos IA aún no instalado; ejecutando cadena DSP directa.")
            return source.copy()

        registry = get_global_registry(paths)
        adapter = registry.get_adapter(config.model_id)
        if adapter is None or not adapter.is_ready_for_inference():
            logger.info("Modelo '%s' no instalado/disponible localmente; continuando con DSP.", config.model_id)
            return source.copy()

        if progress_cb:
            progress_cb(0.15, tr("Ejecutando modelo IA ({0})...").format(config.model_id))

        caps = adapter.get_capabilities()
        req_sr = caps.required_sample_rate
        work_buf = resample_audio(source, req_sr) if source.sample_rate != req_sr else source.copy()

        model_params = {
            k: v for k, v in config.advanced_params.items() if str(k).startswith("model_")
        }
        # Muchas voces llegan como "estéreo" con ambos canales idénticos. En ese caso
        # se procesa un solo canal y se duplica: mitad de tiempo y resultado idéntico.
        dual_mono = is_dual_mono(work_buf.samples)
        model_input = (
            AudioBuffer(samples=work_buf.samples[:1], sample_rate=work_buf.sample_rate)
            if dual_mono
            else work_buf
        )
        processed = adapter.process(
            model_input,
            model_params,
            progress_cb=progress_cb,
            cancel_token=cancel_token,
        )
        if dual_mono:
            mono = processed.samples[:1]
            processed = AudioBuffer(
                samples=np.repeat(mono, work_buf.channels, axis=0), sample_rate=processed.sample_rate
            )
        if processed.sample_rate != source.sample_rate or processed.num_samples != source.num_samples:
            processed = resample_audio(processed, source.sample_rate, target_length=source.num_samples)

        self._ai_cache.put(ai_key, processed, copy=False)
        return processed

    def _apply_voice_match(
        self,
        voice: AudioBuffer,
        config: PipelineConfig,
        voice_token: str | None,
        *,
        cacheable: bool = True,
    ) -> AudioBuffer | tuple[AudioBuffer, str]:
        """Igualación de timbre (y sala, opcional) con la huella de referencia."""
        p = config.advanced_params
        profile = p.get("match_profile")
        if not bool(p.get("match_enabled", False)) or not isinstance(profile, dict):
            return voice
        from engine.dsp.voice_match import apply_tonal_match, room_match_mix
        from environments.acoustic_simulator import simulate_acoustic_space

        amount = float(p.get("match_amount", 1.0))
        use_room = bool(p.get("match_room", False))
        key = hashlib.sha256(
            json.dumps([voice_token, profile, amount, use_room], sort_keys=True, default=str).encode()
        ).hexdigest()[:24]
        if cacheable and voice_token is not None and self._match_cache_key == key and self._match_cache is not None:
            return self._match_cache, f"match:{key}"

        out = apply_tonal_match(voice, profile, amount=amount) if bool(p.get("match_tone", True)) else voice
        if use_room:
            room = room_match_mix(profile, out)
            if room is not None:
                decay, mix = room
                out = simulate_acoustic_space(
                    out,
                    ir_buffer=None,
                    acoustics={"room_size": 50.0, "reverb_mix": mix, "decay_s": decay, "predelay_ms": 8.0,
                               "damping": 40.0, "direct_level": 100.0, "reflected_level": 70.0,
                               "stereo_width": 100.0, "apparent_distance": 10.0, "pan": 0.0},
                    cache_token=f"matchroom:{key}",
                    cacheable=cacheable,
                )
        if cacheable and voice_token is not None:
            self._match_cache_key, self._match_cache = key, out
        return out, f"match:{key}"

    @staticmethod
    def _apply_output_loudness(buffer: AudioBuffer, config: PipelineConfig) -> AudioBuffer:
        p = config.advanced_params
        profile = p.get("match_profile")
        if (
            bool(p.get("match_enabled", False))
            and bool(p.get("match_loudness", True))
            and isinstance(profile, dict)
            and profile.get("lufs") is not None
        ):
            # Igualar también el volumen percibido al de la referencia.
            return normalize_loudness(buffer, target_lufs=float(profile["lufs"]))
        if not bool(p.get("loudnorm_enabled", False)):
            return buffer
        return normalize_loudness(buffer, target_lufs=float(p.get("loudnorm_target", -16.0)))

    @staticmethod
    def _run_dsp_stage(voice: AudioBuffer, config: PipelineConfig) -> AudioBuffer:
        p = config.advanced_params
        current = voice

        if bool(p.get("nr_enabled", True)):
            current = apply_spectral_denoise(
                current,
                amount=float(p.get("nr_amount", 0.50)),
                smoothing=float(p.get("nr_smoothing", 0.40)),
            )

        current = apply_equalizer(
            current,
            hp_freq=float(p.get("eq_hp_freq", 80.0)),
            lp_freq=float(p.get("eq_lp_freq", 18000.0)),
            mid_gain_db=float(p.get("eq_mid_gain", 0.0)),
        )

        if bool(p.get("gate_enabled", False)):
            current = apply_noise_gate(
                current,
                enabled=True,
                threshold_db=float(p.get("gate_threshold", -48.0)),
            )

        if bool(p.get("comp_enabled", True)):
            current = apply_compressor(
                current,
                enabled=True,
                threshold_db=float(p.get("comp_threshold", -18.0)),
                ratio=float(p.get("comp_ratio", 2.5)),
                attack_ms=float(p.get("comp_attack_ms", 12.0)),
                release_ms=float(p.get("comp_release_ms", 140.0)),
            )

        current = apply_vocal_treatment(
            current,
            presence_db=float(p.get("vocal_presence", 1.5)),
            clarity_db=float(p.get("vocal_clarity", 1.0)),
            deesser_amount=float(p.get("deesser_amount", 0.25)),
            saturation=float(p.get("vocal_saturation", 0.0)),
        )

        current = apply_spatial_stage(
            current,
            dereverb_amount=float(p.get("dereverb_amount", 0.0)),
            stereo_width=float(p.get("stereo_width", 1.0)),
            pan=float(p.get("spatial_pan", 0.0)),
        )
        return current

    @staticmethod
    def _run_environment_stage(
        voice: AudioBuffer,
        config: PipelineConfig,
        *,
        paths: AppPaths,
        cancel_token: CancellationToken | None,
        voice_token: str | None = None,
        voice_components: list[tuple[AudioBuffer, str, float]] | None = None,
        cacheable: bool = True,
    ) -> AudioBuffer:
        try:
            from environments.environment_engine import (
                apply_environment_stage,  # type: ignore[import-not-found]
            )

            return apply_environment_stage(
                voice,
                config=config,
                paths=paths,
                cancel_token=cancel_token,
                voice_token=voice_token,
                voice_components=voice_components,
                cacheable=cacheable,
            )
        except ImportError:
            pass

        # Soporte funcional inmediato en Fase 4 para IR local y capas locales antes de Fase 6
        current = voice.copy()
        if config.ir_path and Path(config.ir_path).is_file():
            ir_buf, _ = load_audio(config.ir_path, paths=paths)
            if ir_buf.sample_rate != current.sample_rate:
                ir_buf = resample_audio(ir_buf, current.sample_rate)
            wet_mix = max(0.0, min(1.0, float(config.acoustics.get("reverb_mix", 28.0)) / 100.0))
            current = _convolve_ir_simple(current, ir_buf, wet_mix=wet_mix)

        loaded_layers: list[tuple[AudioBuffer, dict[str, Any]]] = []
        for layer_cfg in config.ambience_layers:
            fp = layer_cfg.get("file_path")
            if fp and Path(str(fp)).is_file():
                try:
                    lbuf, _ = load_audio(str(fp), paths=paths)
                    loaded_layers.append((lbuf, layer_cfg))
                except Exception as exc:
                    logger.warning("No se pudo cargar capa ambiental '%s': %s", fp, exc)

        if loaded_layers:
            current = mix_ambience_layers(
                current,
                loaded_layers,
                master_volume=config.master_ambience_volume,
            )
        return current


def _convolve_ir_simple(voice: AudioBuffer, ir: AudioBuffer, *, wet_mix: float) -> AudioBuffer:
    if wet_mix <= 0.01:
        return voice.copy()
    target_ch = max(voice.channels, ir.channels)
    v = voice.match_channels(target_ch)
    ir_m = ir.match_channels(target_ch)

    # Normalizar energía de la IR para evitar saltos extremos de ganancia
    norm = float(np.sqrt(np.sum(ir_m.samples ** 2) / float(max(1, ir_m.channels))))
    ir_norm = ir_m.samples / max(norm, 1e-6)

    wet_out = np.zeros_like(v.samples, dtype=np.float32)
    n = v.num_samples
    for ch in range(target_ch):
        conv = fftconvolve(v.samples[ch], ir_norm[ch], mode="full")[:n]
        wet_out[ch] = conv.astype(np.float32)

    wet_buf = AudioBuffer(samples=wet_out, sample_rate=v.sample_rate)
    return dry_wet_mix(v, wet_buf, wet_mix)
