"""Studio Enhance: cadena de mejora de voz al estilo de Adobe Podcast Enhance.

1. MossFormerGAN_SE_16K elimina ruido y reverberación (runtime ``ai-python``).
2. Resemble Enhance (MIT) reconstruye la voz con calidad de estudio a 44,1 kHz:
   recupera agudos y cuerpo que un denoiser de 16 kHz no puede devolver
   (runtime ``enhance-python``).

Medido con DNSMOS sobre una grabación real (34 s): original OVRL 2,17; cadena
anterior de la app 2,68; esta cadena 3,08 (P.808 3,48) tras normalizar a −16 LUFS.

La voz se procesa en mono (mezcla de canales) y se duplica a los canales de
entrada: es una herramienta para voz hablada, como la de Adobe.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from core.exceptions import ModelNotInstalledError
from core.i18n import tr
from core.job_manager import CancellationToken
from core.paths import AppPaths
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from models.base_adapter import BaseModelAdapter, ModelCapabilities, ModelStatus, ParameterSpec
from models.chunking import process_in_chunks
from models.isolated_runners.subprocess_runner import (
    ENHANCE_RUNTIME_DIRNAME,
    find_isolated_python,
    run_in_isolated_subprocess,
    shutdown_isolated_workers,
)
from models.model_manager import ModelManager
from models.mossformergan_adapter import MossFormerGANAdapter
from models.public_names import public_name

logger = logging.getLogger("zentralaudio.models.studio_enhance")

ENHANCE_SAMPLE_RATE = 44100
# Resemble Enhance usa ~4-5 GB con segmentos de 6-8 s; 6 s con 1 s de solape
# mantiene el pico dentro de lo que admite un Mac de 8 GB.
CHUNK_SECONDS = 6.0
OVERLAP_SECONDS = 1.0


class StudioEnhanceAdapter(BaseModelAdapter):
    """Denoiser MossFormerGAN + reconstrucción generativa Resemble Enhance."""

    MODEL_ID = "studio_enhance"

    def __init__(self, paths: AppPaths, manager: ModelManager) -> None:
        self.paths = paths
        self.manager = manager
        self._denoiser = MossFormerGANAdapter(paths, manager)

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_id=self.MODEL_ID,
            display_name=public_name("studio_enhance"),
            version="MossFormerGAN + Resemble Enhance",
            required_sample_rate=16000,
            supported_channels=(1, 2),
            supports_cpu=True,
            supports_gpu=False,
            supports_native_wet_dry=False,
            supports_dereverb=True,
            bandwidth_limit_hz=None,
            license_code="Apache-2.0 / MIT",
            license_weights="Apache-2.0 (MossFormerGAN) / MIT (Resemble Enhance)",
            attribution_required=False,
            source_url="https://huggingface.co/ResembleAI/resemble-enhance",
            estimated_ram_mb=5000,
            phase_coherent=False,
            limitations_note=(
                tr("Mejora tipo estudio: elimina ruido y reverberación y reconstruye la voz a 44,1 kHz. "
                "Lento en CPU (~5× la duración del audio en un M1): pensado para el resultado final.")
            ),
        )

    def get_parameter_schema(self) -> list[ParameterSpec]:
        return [
            ParameterSpec(
                key="model_enhance_nfe",
                label=tr("Calidad de reconstrucción (pasos)"),
                param_type="int",
                default=32,
                min_val=16,
                max_val=64,
                step=8,
                decimals=0,
                tooltip=tr("Más pasos = reconstrucción más fina pero más lenta (32 es un buen equilibrio)."),
            ),
            ParameterSpec(
                key="model_enhance_lambd",
                label=tr("Limpieza adicional en la reconstrucción"),
                param_type="float",
                default=0.5,
                min_val=0.0,
                max_val=1.0,
                step=0.05,
                decimals=2,
                tooltip=tr("Cuánto ruido residual elimina además la etapa generativa (0 = nada, 1 = máximo)."),
            ),
        ]

    def _enhance_python(self) -> Path | None:
        return find_isolated_python(self.manager.model_dir(self.MODEL_ID), ENHANCE_RUNTIME_DIRNAME)

    def get_status(self) -> ModelStatus:
        if self.manager.has_incomplete_files(self.MODEL_ID):
            return ModelStatus.ERROR
        if not self.manager.is_weights_present(self.MODEL_ID):
            return ModelStatus.NOT_INSTALLED
        if not self._denoiser.is_ready_for_inference():
            return ModelStatus.INCOMPATIBLE
        if self._enhance_python() is None:
            return ModelStatus.INCOMPATIBLE
        return ModelStatus.AVAILABLE

    def get_status_detail(self) -> str:
        status = self.get_status()
        if status == ModelStatus.NOT_INSTALLED:
            return tr("Pesos de Resemble Enhance (~713 MB, SHA-256 verificado) no descargados.")
        if status == ModelStatus.INCOMPATIBLE:
            if not self._denoiser.is_ready_for_inference():
                return tr("Requiere MossFormerGAN_SE_16K instalado y su runtime IA (scripts/setup_macos.sh --with-ai).")
            return tr("Falta el runtime de Resemble Enhance (scripts/setup_macos.sh --with-enhance).")
        return self.get_capabilities().limitations_note

    def load_model(self, device: str = "auto") -> None:
        if not self.is_ready_for_inference():
            raise ModelNotInstalledError(self.get_status_detail())

    def unload_model(self) -> None:
        self._denoiser.unload_model()

    def process(
        self,
        buffer: AudioBuffer,
        params: dict[str, Any],
        *,
        progress_cb: Any = None,
        cancel_token: CancellationToken | None = None,
    ) -> AudioBuffer:
        self.load_model()
        channels = buffer.channels
        mono = AudioBuffer(samples=buffer.samples.mean(axis=0, keepdims=True), sample_rate=buffer.sample_rate)

        # 1. Limpieza con MossFormerGAN (16 kHz).
        if progress_cb:
            progress_cb(0.15, tr("Studio Enhance 1/2: eliminando ruido (MossFormerGAN)..."))
        denoised = self._denoiser.process(
            mono,
            {"device": "cpu"},
            progress_cb=None,
            cancel_token=cancel_token,
        )
        # Liberar el modelo de limpieza antes de cargar el generativo (~5 GB).
        runtime = find_isolated_python(self._denoiser.manager.model_dir(MossFormerGANAdapter.MODEL_ID))
        if runtime is not None:
            shutdown_isolated_workers(runtime)

        # 2. Reconstrucción generativa a 44,1 kHz, por segmentos solapados.
        upsampled = resample_audio(denoised, ENHANCE_SAMPLE_RATE)
        enhance_python = self._enhance_python()
        assert enhance_python is not None
        worker = Path(__file__).resolve().parent / "isolated_runners" / "worker_entry.py"
        request_params = {
            "model_enhance_nfe": int(params.get("model_enhance_nfe", 32)),
            "model_enhance_lambd": float(params.get("model_enhance_lambd", 0.5)),
            "model_enhance_tau": 0.5,
            "model_enhance_seed": 0,
        }

        def infer(segment: np.ndarray) -> np.ndarray:
            result = run_in_isolated_subprocess(
                python_exe=enhance_python,
                worker_script=worker,
                buffer=AudioBuffer(samples=segment[np.newaxis, :], sample_rate=ENHANCE_SAMPLE_RATE),
                model_id="resemble_enhance",
                weights_dir=self.manager.model_dir(self.MODEL_ID),
                device="cpu",
                params=request_params,
                cancel_token=cancel_token,
                timeout_seconds=900.0,
            )
            if result.sample_rate != ENHANCE_SAMPLE_RATE:
                result = resample_audio(result, ENHANCE_SAMPLE_RATE)
            return result.samples[0]

        try:
            enhanced = process_in_chunks(
                upsampled.samples[0],
                ENHANCE_SAMPLE_RATE,
                chunk_seconds=CHUNK_SECONDS,
                overlap_seconds=OVERLAP_SECONDS,
                infer=infer,
                cancel_token=cancel_token,
                progress=(
                    (lambda f: progress_cb(0.30 + 0.20 * f, tr("Studio Enhance 2/2: reconstruyendo la voz...")))
                    if progress_cb
                    else None
                ),
            )
        finally:
            # El resultado queda en la caché de IA; liberar los ~5 GB del generativo.
            shutdown_isolated_workers(enhance_python)

        out = np.repeat(enhanced[np.newaxis, :].astype(np.float32), channels, axis=0)
        return AudioBuffer(samples=out, sample_rate=ENHANCE_SAMPLE_RATE)
