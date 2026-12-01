"""Controlador central integrado: UI <-> Motor <-> Modelos IA <-> Ambientes <-> Exportación."""

from __future__ import annotations

import logging
import sys
import threading
import uuid
import weakref
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from app.dialogs.export_dialog import ExportDialog, ExportRequest
from app.dialogs.model_manager_dialog import ModelManagerDialog
from app.dialogs.resource_manager_dialog import ResourceManagerDialog
from app.dialogs.settings_dialog import SettingsDialog
from app.environment_tab import EnvironmentTab
from app.preview_player import PreviewPlayer
from app.restoration_tab import RestorationTab
from app.spectrogram_widget import compute_spectrogram_image
from app.widgets.dynamic_param_panel import UIParamDefinition
from app.widgets.voice_strip import peaks as strip_peaks
from core.configuration import ConfigManager
from core.exceptions import ZenTralAudioError
from core.i18n import decimal_mark, tr
from core.job_manager import JobContext, JobManager
from core.macos_audio import default_output_device_id
from core.paths import AppPaths
from core.validation import validate_audio_input_path
from engine.audio_io import load_audio
from engine.audio_types import AudioBuffer
from engine.dsp.downmix import AUTO, MIX, cancels, channel_name, choose_mono, downmix, valid_source
from engine.export_engine import export_with_pipeline
from engine.playback_utils import calculate_loudness_compensation, splice_with_crossfade
from engine.preview_engine import (
    get_shared_pipeline,
    render_preview_from_state,
    render_preview_window_from_state,
)
from environments.ambience_manager import AmbienceManager
from environments.environment_presets import build_environment_ui_state
from models.model_registry import get_global_registry
from models.public_names import scrub
from presets.preset_manager import PresetManager

logger = logging.getLogger("zentralaudio.controller")

# Reproducción: ~100 ms de colchón frente a pausas del GIL; bloque de 1024 frames.
PLAYBACK_LATENCY_S = 0.1
PLAYBACK_BLOCKSIZE = 1024
CROSSFADE_FRAMES = 512
# Modo de mejora tipo Adobe Podcast y su preset recomendado.
ENHANCE_MODEL_ID = "studio_enhance"
ENHANCE_PRESET_ID = "podcast_enhance"
# Previsualización progresiva: solo en audios largos, con ventanas de 20 s.
PROGRESSIVE_MIN_SECONDS = 60
PROGRESSIVE_WINDOW_SECONDS = 20
MAX_MONITOR_VOLUME = 1.25
LIVE_MAX_BYTES = 700_000_000  # por encima (horas de audio) no se guarda la versión sin tira de canal
STRIP_BAKE_MS = 700  # tras dejar de mover un mando de dinámica o EQ se calcula la versión definitiva
_FADE_CACHE: dict[int, np.ndarray] = {}


def build_dsp_parameter_schema() -> list[UIParamDefinition]:
    """Esquema real de parámetros DSP conectados directamente a ProcessingPipeline."""
    return [
        UIParamDefinition("nr_enabled", tr("Activar reducción de ruido DSP"), tr("Reducción de ruido"), "bool", True, tooltip=tr("Aplica reducción espectral complementaria.")),
        UIParamDefinition("nr_amount", tr("Intensidad reducción ruido"), tr("Reducción de ruido"), "float", 0.50, 0.0, 1.0, 0.05, 2, "", tr("Nivel de atenuación del ruido estacionario.")),
        UIParamDefinition("nr_smoothing", tr("Suavizado temporal"), tr("Reducción de ruido"), "float", 0.40, 0.0, 1.0, 0.05, 2, "", tr("Reduce el ruido musical entre tramas.")),
        UIParamDefinition("eq_hp_freq", tr("Filtro paso alto"), tr("Ecualización"), "int", 80, 20, 400, 5, 0, "Hz", tr("Elimina retumbes y ruido subgrave.")),
        UIParamDefinition("eq_lp_freq", tr("Filtro paso bajo"), tr("Ecualización"), "int", 18000, 3000, 22000, 250, 0, "Hz", tr("Recorta siseo ultrasónico o aspereza extrema.")),
        UIParamDefinition("eq_mid_gain", tr("Realce/corte medios (2.5 kHz)"), tr("Ecualización"), "float", 0.0, -12.0, 12.0, 0.5, 1, "dB", tr("Ajusta inteligibilidad en la zona media-alta.")),
        UIParamDefinition("gate_enabled", tr("Activar gate / expansor suave"), tr("Dinámica"), "bool", False, tooltip=tr("Atenúa ruido residual en pausas entre frases.")),
        UIParamDefinition("gate_threshold", tr("Umbral gate"), tr("Dinámica"), "float", -48.0, -70.0, -20.0, 1.0, 0, "dB", tr("Nivel bajo el cual actúa el expansor.")),
        UIParamDefinition("comp_enabled", tr("Activar compresor"), tr("Dinámica"), "bool", True, tooltip=tr("Controla picos y nivela el volumen vocal.")),
        UIParamDefinition("comp_threshold", tr("Threshold"), tr("Dinámica"), "float", -18.0, -45.0, 0.0, 0.5, 1, "dB", tr("Umbral a partir del cual actúa la compresión.")),
        UIParamDefinition("comp_ratio", tr("Ratio"), tr("Dinámica"), "float", 2.5, 1.0, 12.0, 0.2, 1, ":1", tr("Relación de compresión.")),
        UIParamDefinition("comp_attack_ms", tr("Attack"), tr("Dinámica"), "float", 12.0, 1.0, 100.0, 1.0, 1, "ms", tr("Velocidad de respuesta ante transitorios.")),
        UIParamDefinition("comp_release_ms", tr("Release"), tr("Dinámica"), "float", 140.0, 20.0, 600.0, 10.0, 0, "ms", tr("Velocidad de recuperación del compresor.")),
        UIParamDefinition("vocal_presence", tr("Presencia vocal"), tr("Tratamiento vocal"), "float", 1.5, -6.0, 9.0, 0.5, 1, "dB", tr("Realce controlado alrededor de 3.5 kHz.")),
        UIParamDefinition("vocal_clarity", tr("Claridad / aire"), tr("Tratamiento vocal"), "float", 1.0, -6.0, 9.0, 0.5, 1, "dB", tr("Brillo suave en frecuencias altas de voz.")),
        UIParamDefinition("deesser_amount", tr("Control de sibilancia (De-Esser)"), tr("Tratamiento vocal"), "float", 0.25, 0.0, 1.0, 0.05, 2, "", tr("Atenúa eses excesivas (5-9 kHz).")),
        UIParamDefinition("vocal_saturation", tr("Saturación armónica suave"), tr("Tratamiento vocal"), "float", 0.0, 0.0, 1.0, 0.05, 2, "", tr("Añade calidez analógica controlada.")),
        UIParamDefinition("dereverb_amount", tr("Reducción de reverberación DSP"), tr("Tratamiento espacial"), "float", 0.0, 0.0, 1.0, 0.05, 2, "", tr("Reduce cola reverberante leve mediante envolvente.")),
        UIParamDefinition("stereo_width", tr("Anchura estéreo"), tr("Tratamiento espacial"), "float", 1.0, 0.0, 2.0, 0.05, 2, "", tr("0 = mono, 1 = original, >1 = más amplio.")),
        UIParamDefinition("match_enabled", tr("Igualar con la voz de referencia"), tr("Igualar voces"), "bool", False, tooltip=tr("Elige la referencia con «Elegir voz de referencia...» en el panel principal.")),
        UIParamDefinition("match_amount", tr("Cantidad de igualación"), tr("Igualar voces"), "float", 1.0, 0.0, 1.0, 0.05, 2, "", tr("1 = mismo timbre que la referencia; valores menores lo acercan parcialmente.")),
        UIParamDefinition("match_tone", tr("Igualar timbre"), tr("Igualar voces"), "bool", True, tooltip=tr("Ecualización de fase lineal hacia el timbre de la referencia (±12 dB como máximo).")),
        UIParamDefinition("match_loudness", tr("Igualar volumen"), tr("Igualar voces"), "bool", True, tooltip=tr("Misma sonoridad integrada (LUFS) que la referencia.")),
        UIParamDefinition("match_room", tr("Igualar sala (añadir reverberación)"), tr("Igualar voces"), "bool", False, tooltip=tr("Añade sala si la referencia es más reverberante (aproximado; nunca la quita).")),
        UIParamDefinition("loudnorm_enabled", tr("Normalizar sonoridad (LUFS)"), tr("Salida"), "bool", False, tooltip=tr("Ajusta el volumen final a una sonoridad integrada fija (ITU-R BS.1770).")),
        UIParamDefinition("loudnorm_target", tr("Sonoridad objetivo"), tr("Salida"), "float", -16.0, -24.0, -12.0, 1.0, 0, "LUFS", tr("−16 LUFS: estándar de podcast. −14: más fuerte (streaming). −23: broadcast (EBU R128).")),
    ]


def apply_delivery_loudness(pipeline_state: dict[str, Any], target_lufs: float | None) -> None:
    """Sonoridad de entrega elegida al exportar: prevalece sobre «Igualar volumen» con la referencia."""
    if target_lufs is None:
        return
    adv = pipeline_state.setdefault("advanced_params", {})
    adv["loudnorm_enabled"] = True
    adv["loudnorm_target"] = float(target_lufs)
    adv["match_loudness"] = False


@dataclass
class _PlaybackState:
    samples_original: np.ndarray | None = None
    samples_processed: np.ndarray | None = None
    samples_a: np.ndarray | None = None
    sample_rate: int = 48000
    position_frames: int = 0
    playing: bool = False
    loop: bool = False
    bypass_processed: bool = True
    ab_slot: str = "B"
    last_source_tag: str = "B"
    pending_crossfade: bool = False
    loudness_match: bool = True
    gain_comp_processed: float = 1.0
    gain_comp_a: float = 1.0
    monitor_volume: float = 0.85
    selection_frames: tuple[int, int] | None = None
    rms_levels: list[float] = field(default_factory=lambda: [0.0, 0.0])
    peak_levels: list[float] = field(default_factory=lambda: [0.0, 0.0])
    # Buffer saliente cuando llega un render nuevo durante la reproducción: el
    # callback funde ambos durante unos milisegundos para evitar un clic.
    swap_from: np.ndarray | None = None
    swap_gain: float = 1.0
    swap_tag: str = ""
    output_latency_s: float = 0.0
    underflows: int = 0
    # Dinámica y EQ en tiempo real: el sonido sin la tira de canal y el procesador que se la aplica.
    live_base: np.ndarray | None = None
    live: Any = None
    live_on: bool = False
    was_live: bool = False
    live_fade_base: np.ndarray | None = None  # base anterior, para fundir al cambiarla sonando
    live_levels: tuple[list[float], list[float]] | None = None


class AppController(QObject):
    """Coordina la UI, el reproductor de previsualización, el motor, modelos y ambientes."""

    _sig_audio_loaded = Signal(object, dict)
    _sig_spectrogram_ready = Signal(object, float, int)
    _sig_load_failed = Signal(str)
    _sig_render_ready = Signal(object)
    _sig_diagnostics_ready = Signal(object, object, object)  # (report, quality, samples)
    _sig_strip = Signal(object)
    _sig_quality_after = Signal(object, object)  # (score, rendered)
    _sig_loudness_ready = Signal(str, object)  # (resumen, rendered)
    _sig_match_profile_ready = Signal(object)
    _sig_job_progress = Signal(bool, str, float)
    _sig_job_error = Signal(str)
    _sig_export_done = Signal(str, str)  # (ruta, resumen de sonoridad)
    _sig_model_dl_progress = Signal(bool, str, float)
    _sig_model_dl_done = Signal(str)
    _sig_resource_dl_progress = Signal(bool, str, float)
    _sig_resource_dl_done = Signal(str)
    # Archivo de la sesión (Path) o None al quitarlo: título de la ventana, menús…
    source_changed = Signal(object)

    def __init__(
        self,
        *,
        paths: AppPaths,
        config_manager: ConfigManager,
        job_manager: JobManager,
        restoration_tab: RestorationTab,
        environment_tab: EnvironmentTab,
        preview_player: PreviewPlayer,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths
        self.config_manager = config_manager
        self.job_manager = job_manager
        self.restoration_tab = restoration_tab
        self.environment_tab = environment_tab
        self.preview_player = preview_player

        self.preset_manager = PresetManager(paths)
        self.model_registry = get_global_registry(paths)
        self.ambience_manager = AmbienceManager(paths)

        self._source_path: Path | None = None
        self._source_meta: dict[str, Any] = {}
        # Lo primero de la cadena: "" estéreo; si no, lo elegido (automático, L+R o un canal) y lo que da.
        self._mono_mode = ""
        self.mono_source: str | None = None
        self._mono_before: tuple[str, str | None] = ("", None)
        self._full_source: np.ndarray | None = None  # como está en el archivo
        self._selected_model_id: str = config_manager.settings.last_selected_model
        self._selected_preset_id: str = self._preset_for_model(self._selected_model_id, "studio_voice")
        self._intensity: int = 75
        self._advanced_values: dict[str, Any] = {p.key: p.default for p in build_dsp_parameter_schema()}
        self._env_enabled: bool = False
        self._env_id: str = "estudio"
        self._ir_path: Path | None = None
        self._acoustic_params: dict[str, float] = {}
        self._layers: list[dict[str, Any]] = []
        self._master_ambience_vol: float = 0.60

        self._active_model_dlg: ModelManagerDialog | None = None
        self._active_resource_dlg: ResourceManagerDialog | None = None

        self._playback = _PlaybackState(
            loudness_match=config_manager.settings.loudness_match_preview,
            monitor_volume=config_manager.settings.preview_monitor_volume,
        )
        self._pb_lock = threading.Lock()
        self._sd_stream: Any = None
        self._render_generation = 0
        self._last_diagnostics: Any = None
        self._strip_wanted: tuple[int, int] = (0, 0)
        self._strip_peaks: dict[int, tuple[Any, Any]] = {}
        self._match_profile: dict[str, Any] | None = None
        self.zen_script: Any = None
        self.project: Any = None  # ProjectController
        self._factory_state: dict[str, Any] | None = None
        self._applying_edit = False
        self._preview_held = False  # la voz con IA está trabajando
        self._preview_waiting = False
        self._applied_full_generation = -1
        self._strip: dict[str, Any] = {}
        self._base_key: str | None = None  # a qué ajustes (sin la tira) corresponde ``live_base``
        self._strip_baked = True  # ¿``samples_processed`` ya lleva los valores actuales de la tira?

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._on_playback_tick)
        self._strip_timer = QTimer(self)  # la tira de voz sigue a la grabación y al resultado, suenen o no
        self._strip_timer.setInterval(200)
        self._strip_timer.timeout.connect(self._refresh_strip)
        self._strip_timer.start()

        # Vigila cambios de dispositivo de salida (AirPods, interfaces USB...) y
        # streams que CoreAudio ha cerrado al desconectar el dispositivo.
        self._device_watch_timer = QTimer(self)
        self._device_watch_timer.setInterval(1000)
        self._device_watch_timer.timeout.connect(self._check_output_device)
        self._stream_default_device: int | None = None

        # Agrupa cambios rápidos de intensidad, acústica y mezcla ambiental.
        # Los valores UI cambian al instante; el audio solo se vuelve a renderizar
        # cuando el usuario deja de mover los controles durante 300 ms.
        self._preview_render_timer = QTimer(self)
        self._preview_render_timer.setSingleShot(True)
        self._preview_render_timer.setInterval(300)
        self._preview_render_timer.timeout.connect(self._schedule_preview_render)

        self._connect_signals()
        self._initialize_ui_data()

    def _connect_signals(self) -> None:
        self._sig_audio_loaded.connect(self._apply_loaded_audio)
        self._sig_spectrogram_ready.connect(self.restoration_tab.spectrogram.set_spectrogram)
        self._sig_load_failed.connect(self._show_error)
        self._sig_render_ready.connect(self._apply_rendered_audio)
        self._sig_diagnostics_ready.connect(self._apply_diagnostics)
        self._sig_strip.connect(self._show_strip)
        self._sig_quality_after.connect(self._apply_quality_after)
        self._sig_loudness_ready.connect(self._apply_loudness_readout)
        self.restoration_tab.diagnostics.apply_recommendation_requested.connect(self._apply_recommendation)
        self.restoration_tab.match_reference_requested.connect(self._choose_match_reference)
        self.restoration_tab.match_clear_requested.connect(self._clear_match_reference)
        self._sig_match_profile_ready.connect(self._apply_match_profile)
        self._sig_job_progress.connect(self.preview_player.set_processing_state)
        self._sig_job_error.connect(self._on_render_error)
        self._sig_export_done.connect(self._on_export_done)
        self._sig_model_dl_progress.connect(self._on_model_dl_progress)
        self._sig_model_dl_done.connect(self._on_model_dl_done)
        self._sig_resource_dl_progress.connect(self._on_resource_dl_progress)
        self._sig_resource_dl_done.connect(self._on_resource_dl_done)

        rt = self.restoration_tab
        rt.open_file_requested.connect(self.load_audio_file)
        rt.clear_audio_requested.connect(self.clear_audio)
        rt.mono_mode_selected.connect(self.set_mono_mode)
        rt.play_original_requested.connect(self._play_original_shortcut)
        rt.model_selected.connect(self._on_model_selected)
        rt.manage_models_requested.connect(self.open_model_manager)
        rt.preset_selected.connect(self._on_preset_selected)
        rt.save_custom_preset_requested.connect(self._save_custom_preset)
        rt.delete_custom_preset_requested.connect(self._delete_custom_preset)
        rt.intensity_changed.connect(self._on_intensity_changed)
        rt.advanced_param_changed.connect(self._on_advanced_param_changed)
        rt.advanced_reset_requested.connect(self._on_advanced_reset)
        rt.waveform.seek_requested.connect(self.seek)
        rt.spectrogram.seek_requested.connect(self.seek)
        rt.waveform.selection_changed.connect(self._on_selection_changed)
        rt.waveform.selection_cleared.connect(self._on_selection_cleared)

        et = self.environment_tab
        et.environment_enabled_toggled.connect(self._on_env_enabled_toggled)
        et.environment_selected.connect(self._on_env_selected)
        et.acoustic_param_changed.connect(self._on_acoustic_param_changed)
        et.load_local_ir_requested.connect(self._on_load_local_ir)
        et.clear_ir_requested.connect(self._on_clear_ir)
        et.add_local_layer_requested.connect(self._on_add_local_layer)
        et.replace_layer_file_requested.connect(self._on_replace_layer_file)
        et.remove_layer_requested.connect(self._on_remove_layer)
        et.layer_changed.connect(self._on_layer_changed)
        et.layer_solo_toggled.connect(self._on_layer_solo_toggled)
        et.master_ambience_volume_changed.connect(self._on_master_ambience_vol)
        et.manage_resources_requested.connect(self.open_resource_manager)

        pp = self.preview_player
        pp.play_clicked.connect(self.play)
        pp.pause_clicked.connect(self.pause)
        pp.stop_clicked.connect(self.stop)
        pp.seek_requested.connect(self.seek)
        pp.loop_toggled.connect(self._on_loop_toggled)
        pp.bypass_toggled.connect(self._on_bypass_toggled)
        pp.ab_slot_changed.connect(self._on_ab_changed)
        pp.snapshot_a_requested.connect(self._snapshot_current_to_a)
        pp.loudness_match_toggled.connect(self._on_loudness_match_toggled)
        pp.monitor_volume_changed.connect(self._on_monitor_volume_changed)
        pp.clear_selection_requested.connect(self._on_selection_cleared)
        pp.cancel_processing_requested.connect(self.cancel_active_processing)

    def _initialize_ui_data(self) -> None:
        self.preview_player.set_monitor_volume(self.config_manager.settings.preview_monitor_volume)
        self.restoration_tab.browse_start_dir = self.config_manager.settings.last_open_dir or ""
        self.restoration_tab.set_models_list(self.model_registry.list_ui_summaries(), self._selected_model_id)
        self.restoration_tab.set_presets_list(self.preset_manager.list_all(), self._selected_preset_id)
        self._apply_preset_resolution(self._selected_preset_id, trigger_render=False)
        self._refresh_advanced_schema()
        self._load_environment_preset(self._env_id, trigger_render=False)

    def _refresh_advanced_schema(self) -> None:
        model_schema = self.model_registry.get_ui_schema_for_model(self._selected_model_id)
        schema = model_schema + build_dsp_parameter_schema()
        for p in schema:
            self._advanced_values.setdefault(p.key, p.default)
        self.restoration_tab.set_advanced_schema(schema, self._advanced_values)

    def _apply_preset_resolution(self, preset_id: str, *, trigger_render: bool = True) -> None:
        try:
            res = self.preset_manager.resolve_for_model(preset_id, self._selected_model_id)
        except ZenTralAudioError:
            self.restoration_tab.set_preset_notes([])
            return
        self._intensity = res.intensity
        self.restoration_tab.set_intensity(self._intensity)
        # Un preset fija todos los parámetros: lo que no indica vuelve a su valor por
        # defecto (si no, el resultado dependería del preset elegido antes). La voz de
        # referencia («Igualar voces») es del usuario, no del preset, y se conserva.
        schema = self.model_registry.get_ui_schema_for_model(self._selected_model_id) + build_dsp_parameter_schema()
        values: dict[str, Any] = {p.key: p.default for p in schema}
        values.update({k: v for k, v in self._advanced_values.items() if str(k).startswith("match_")})
        values.update({k: v for k, v in res.params.items() if not str(k).startswith("match_")})
        self._advanced_values = values
        self.restoration_tab.advanced_panel.set_values(self._advanced_values)
        self.restoration_tab.set_preset_notes(res.notes)
        if trigger_render:
            self._schedule_preview_render()

    def _load_environment_preset(self, env_id: str, *, trigger_render: bool = True) -> None:
        acoustics, layers, ir_name = build_environment_ui_state(env_id, self.paths)
        if acoustics:
            self._acoustic_params = acoustics
            self.environment_tab.set_acoustic_values(acoustics)
        self._layers = layers
        self.environment_tab.set_layers(self._layers)
        if self._ir_path is None:
            self.environment_tab.set_ir_status(ir_name, builtin=True)
        if trigger_render:
            self._schedule_preview_render()

    def load_audio_file(self, file_path: str, *, project: Any = None) -> None:
        """Valida y decodifica un archivo de entrada en segundo plano (o abre un proyecto).

        ``project``: proyecto al que pertenece el audio; sus ajustes y ediciones se aplican al cargarlo.
        """
        from engine.project import is_project

        if self.zen_script is not None and self.zen_script.transcribing:
            return  # p. ej. un archivo abierto desde el Finder: hasta que acabe no se cambia de audio
        if project is None and self.project is not None:
            if is_project(file_path):
                self.project.open(Path(file_path))
                return
            if not self.project.confirm_discard():
                return
        try:
            validated = validate_audio_input_path(file_path)
        except ZenTralAudioError as exc:
            self._show_error(exc.format_for_user())
            return

        self.stop()
        self._sig_job_progress.emit(True, tr("Cargando {0}...").format(validated.name), -1.0)

        def _load_worker(ctx: JobContext) -> tuple[np.ndarray, dict[str, Any]]:
            ctx.check_cancelled()
            buf, meta_obj = load_audio(
                validated,
                paths=self.paths,
                config=self.config_manager.settings,
                cancel_token=ctx.token,
            )
            ctx.check_cancelled()
            adapter = self.model_registry.get_adapter(self._selected_model_id)
            if adapter is not None:
                val = adapter.validate_input(buf)
                for w in val.warnings:
                    logger.info("Aviso de entrada (%s): %s", self._selected_model_id, w)
            meta = {
                "filename": validated.name,
                "sample_rate": meta_obj.sample_rate,
                "channels": meta_obj.channels,
                "bit_depth": meta_obj.bit_depth,
                "duration_s": meta_obj.duration_seconds,
                "codec_name": meta_obj.codec_name,
                "path": validated,
                "project": project,
            }
            return buf.samples, meta

        self.job_manager.submit(
            f"load_audio:{validated.name}",
            _load_worker,
            group_key="audio_load",
            on_completed=lambda res: self._on_audio_loaded_worker(res[0], res[1]),
            on_failed=lambda exc: self._sig_load_failed.emit(
                exc.format_for_user() if isinstance(exc, ZenTralAudioError) else str(exc)
            ),
            on_cancelled=lambda: self._sig_job_progress.emit(False, tr("Carga cancelada"), 0.0),
        )

    def _on_audio_loaded_worker(self, samples: np.ndarray, meta: dict[str, Any]) -> None:
        self._sig_audio_loaded.emit(samples, meta)
        sr = int(meta["sample_rate"])
        dur = float(meta["duration_s"])
        self.job_manager.submit(
            "compute_spectrogram",
            lambda ctx: compute_spectrogram_image(samples, sr, cancel_token=ctx.token),
            group_key="spectrogram",
            on_completed=lambda img: self._sig_spectrogram_ready.emit(img, dur, sr),
            on_cancelled=lambda: None,
        )

    def browse_and_open(self) -> None:
        """Archivo > Abrir: selector en la última carpeta usada."""
        self.restoration_tab.browse_start_dir = self.config_manager.settings.last_open_dir or str(Path.home())
        self.restoration_tab.browse_for_file()

    def _apply_loaded_audio(self, samples: np.ndarray, meta: dict[str, Any]) -> None:
        meta = dict(meta)
        project = meta.pop("project", None)
        if not self._applying_edit:
            # Cada audio empieza de cero: ni ediciones ni ajustes del que hubiera antes.
            if self._source_path is not None or project is not None:
                self._reset_to_factory()
            if self.project is not None:
                self.project.on_new_source()
            self._full_source = samples
            state = project.state if project is not None and project.state else {}
            self._mono_mode, self.mono_source = self._mono_of_project(state, samples, int(meta["sample_rate"]))
            if self.mono_source is not None:  # antes que nada: Zen Script y toda la cadena parten ya del mono
                samples = downmix(samples, self.mono_source)
                meta["channels"] = 1
        self._source_path = meta["path"]
        self._source_meta = meta
        self.config_manager.add_recent_file(self._source_path)
        self.restoration_tab.browse_start_dir = str(Path(self._source_path).parent)
        self.source_changed.emit(self._source_path)

        if self.zen_script is not None:
            self.zen_script.on_source_loaded(samples, meta, from_edit=self._applying_edit)

        # Detener la reproducción anterior: el stream se abre a la frecuencia del
        # audio y debe recrearse si el nuevo archivo usa otra (si no, sonaría a
        # velocidad y tono incorrectos).
        self.stop()
        # Las cachés del archivo anterior ya no sirven: liberarlas antes de que el
        # nuevo audio empiece a ocupar memoria.
        get_shared_pipeline().clear_cache()

        with self._pb_lock:
            self._playback.playing = False
            self._playback.swap_from = None
            self._drop_live()
            self._playback.samples_original = samples
            self._playback.samples_processed = None
            self._playback.samples_a = None
            self._playback.gain_comp_processed = 1.0
            self._playback.gain_comp_a = 1.0
            self._playback.sample_rate = int(meta["sample_rate"])
            self._playback.position_frames = 0
            self._playback.selection_frames = None

        self.restoration_tab.set_metadata(
            filename=meta["filename"],
            duration_s=float(meta["duration_s"]),
            sample_rate=int(meta["sample_rate"]),
            bit_depth=meta["bit_depth"],
            channels=int(meta["channels"]),
            mono_from=self._mono_name(),
        )
        self._show_mono()
        full = self._full_source.shape[0] if self._full_source is not None else samples.shape[0]
        labels = self._wave_labels(samples.shape[0])
        self.restoration_tab.waveform.set_audio(
            samples, int(meta["sample_rate"]), meta["filename"], labels=labels, lanes=full)
        self.preview_player.set_audio_loaded(float(meta["duration_s"]), enabled=True)
        self.preview_player.set_selection_range(None, None)
        self.preview_player.set_processing_state(False, tr("Listo ({0})").format(meta['filename']), 1.0)
        if not self._applying_edit:  # una edición de Zen Script es la misma grabación: el diagnóstico vale
            self._start_diagnostics(samples, int(meta["sample_rate"]), str(meta.get("codec_name") or ""))
        if project is not None and self.project is not None:
            self.project.attach(project)
        self._schedule_preview_render()

    def _wave_labels(self, channels: int) -> tuple[str, ...]:
        if channels == 1:
            return (tr("Mono · {0}").format(self._mono_name()) if self._mono_name() else tr("Mono"),)
        return ("L", "R") if channels == 2 else (tr("Canal 1"), tr("Canal 2"))

    # ------------------------------------------------------------------ tema e idioma sin reiniciar

    def refresh_theme(self) -> None:
        if self.zen_script is not None:
            self.zen_script.refresh_look()
        self.environment_tab._refresh_description()  # noqa: SLF001

    def refresh_language(self, translate) -> None:  # noqa: ANN001
        """Vuelve a escribir lo que sale de los datos. No cambia ningún ajuste ni recalcula audio."""
        from app.live_ui import _deep

        rt = self.restoration_tab
        for adapter in self.model_registry.list_adapters():
            for name, value in list(vars(adapter).items()):
                if is_dataclass(value) and not isinstance(value, type):
                    setattr(adapter, name, _deep(value, translate))
        self.model_registry.manager.reload_manifest()
        self.preset_manager.reload_builtin()
        rt.set_models_list(self.model_registry.list_ui_summaries(), self._selected_model_id)
        rt.set_presets_list(self.preset_manager.list_all(), self._selected_preset_id)
        self._refresh_advanced_schema()
        try:
            rt.set_preset_notes(self.preset_manager.resolve_for_model(self._selected_preset_id, self._selected_model_id).notes)
        except ZenTralAudioError:
            rt.set_preset_notes([])
        rt.refresh_mono_width()
        self._show_mono()
        with self._pb_lock:
            original = self._playback.samples_original
        if original is not None and self._source_meta:
            meta = self._source_meta
            rt.set_metadata(
                filename=meta["filename"], duration_s=float(meta["duration_s"]), sample_rate=int(meta["sample_rate"]),
                bit_depth=meta["bit_depth"], channels=int(meta["channels"]), mono_from=self._mono_name())
            rt.waveform.set_labels(self._wave_labels(original.shape[0]))
        report = self._last_diagnostics
        if report is not None:
            adapter = self.model_registry.get_adapter(report.recommendation.model_id)
            preset = self.preset_manager.get_by_id(report.recommendation.preset_id) or {}
            rt.diagnostics.refresh(
                lambda r: _deep(r, translate),
                (adapter.get_capabilities().display_name if adapter else report.recommendation.model_id,
                 str(preset.get("name", report.recommendation.preset_id))))
        self.environment_tab.set_layers(self._layers)
        self.environment_tab._refresh_description()  # noqa: SLF001
        if self.zen_script is not None:
            self.zen_script.refresh_look(translate)

    # ------------------------------------------------------------------ estéreo a mono

    @staticmethod
    def _mono_of_project(state: dict[str, Any], samples: np.ndarray, sr: int) -> tuple[str, str | None]:
        """Mono guardado en un proyecto (los antiguos solo sabían juntar los canales)."""
        channels = samples.shape[0]
        if not state.get("mono_input") or channels < 2:
            return "", None
        mode, source = str(state.get("mono_mode") or MIX), state.get("mono_source")
        if mode == AUTO:  # lo que se eligió entonces: las ediciones se hicieron con ese sonido
            return AUTO, source if valid_source(source, channels) else choose_mono(samples, sr).source
        return (mode, mode) if valid_source(mode, channels) else (MIX, MIX)

    def _mono_name(self) -> str:
        if self.mono_source is None or self._full_source is None:
            return ""
        return channel_name(self.mono_source, self._full_source.shape[0])

    def _show_mono(self) -> None:
        full = self._full_source
        self.restoration_tab.set_mono(full.shape[0] if full is not None else 0, self._mono_mode, self.mono_source)

    def set_mono_mode(self, mode: str) -> None:
        """Pasa la grabación a mono (automático, L+R o un canal) o a estéreo, al principio de la cadena.

        El archivo no se toca.
        """
        full, zen = self._full_source, self.zen_script
        if full is None or full.shape[0] < 2 or mode == self._mono_mode:
            self._show_mono()
            return
        busy = zen.busy_reason() if zen is not None else None
        if busy is None and self.project is not None and self.project.opening:
            busy = tr("Espera a que termine de abrirse el proyecto")
        if busy is not None:
            self._show_mono()
            self.preview_player.set_processing_state(False, tr("{0} para cambiar entre estéreo y mono.").format(busy), 1.0)
            return
        sr = int(self._source_meta.get("sample_rate", 48000))
        choice = choose_mono(full, sr) if mode == AUTO else None
        source = choice.source if choice is not None else (mode or None)
        if source is not None and not valid_source(source, full.shape[0]):
            self._show_mono()
            return
        self._mono_before = (self._mono_mode, self.mono_source)
        same = source == self.mono_source
        self._mono_mode, self.mono_source = mode, source
        self._show_mono()
        if source is None:
            message = tr("La grabación vuelve a estar en estéreo.")
        else:
            message = tr("La grabación está en mono: {0}.").format(self._mono_name())
            if choice is not None:
                message = tr("Mono automático: {0} ({1}).").format(self._mono_name(), choice.reason)
        if same:  # solo cambia cómo se ha elegido: suena igual
            self._sig_job_progress.emit(False, message, 1.0)
            return
        samples = full if source is None else downmix(full, source)
        self._start_diagnostics(samples, sr, str(self._source_meta.get("codec_name") or ""))
        if zen is not None:
            zen.set_source_samples(samples)  # con ediciones, el audio editado se rehace desde aquí
        if zen is None or zen.session is None:
            meta = dict(self._source_meta, channels=samples.shape[0])
            with self._pb_lock:
                pb = self._playback
                position, selection, playing = pb.position_frames, pb.selection_frames, pb.playing
            self._load_edited(samples, meta)
            with self._pb_lock:  # la duración es la misma: se sigue donde se estaba
                pb.position_frames, pb.selection_frames = position, selection
            if selection is not None:
                self.preview_player.set_selection_range(selection[0] / sr, selection[1] / sr)
                self.restoration_tab.waveform.set_selection(selection[0] / sr, selection[1] / sr)
            self.restoration_tab.waveform.set_position(position / sr)
            if playing:
                self.play()
        self._sig_job_progress.emit(False, message, 1.0)
        if source == MIX and cancels(full, samples):
            QMessageBox.warning(
                self.restoration_tab.window(), tr("Canales en contrafase"),
                tr("Los dos canales de esta grabación están en contrafase: al juntarlos se anulan casi del todo y la voz "
                "puede no oírse. En el mismo botón puedes elegir «Mono automático» o uno de los dos canales."))

    def revert_mono_input(self) -> None:
        """No se ha podido cambiar (fallo al rehacer las ediciones): se queda como estaba."""
        self._mono_mode, self.mono_source = self._mono_before
        self._show_mono()
        self._show_error(tr("No se ha podido cambiar entre estéreo y mono: las ediciones siguen como estaban."))

    def cancel_active_processing(self) -> None:
        """Cancela carga, análisis, previsualización o exportación desde el botón inferior."""
        active = False
        # El reproductor comparte el botón Cancelar para las operaciones visibles.
        # Cancelamos todos estos grupos para cubrir la transición carga -> espectrograma
        # -> previsualización, sin tocar descargas que tienen sus propios diálogos.
        for group in ("audio_load", "spectrogram", "preview_render", "export_audio"):
            group_cancelled = self.job_manager.cancel_group(group)
            active = group_cancelled or active

        if active:
            # Desbloquear visualmente el reproductor de inmediato. El trabajo que
            # esté dentro de FFmpeg/IA terminará de detenerse en segundo plano.
            self.preview_player.set_processing_state(False, tr("Cancelación solicitada"), 0.0)
        else:
            self.preview_player.set_processing_state(False, tr("No hay ninguna operación activa"), 0.0)

    def clear_audio(self) -> None:
        """Quita el audio de la sesión sin borrar el archivo original del disco."""
        if self.project is not None and not self.project.confirm_discard():
            return
        self._preview_render_timer.stop()
        # Cancelar también una carga o espectrograma que aún esté en segundo plano.
        for group in ("preview_render", "audio_load", "spectrogram"):
            self.job_manager.cancel_group(group)

        self.stop()
        self._source_path = None
        self._source_meta = {}
        self._full_source, self._mono_mode, self.mono_source = None, "", None
        get_shared_pipeline().clear_cache()

        with self._pb_lock:
            self._drop_live()
            self._playback.samples_original = None
            self._playback.samples_processed = None
            self._playback.samples_a = None
            self._playback.gain_comp_processed = 1.0
            self._playback.gain_comp_a = 1.0
            self._playback.sample_rate = 48000
            self._playback.position_frames = 0
            self._playback.selection_frames = None
            self._playback.pending_crossfade = False
            self._playback.last_source_tag = "B"
            self._playback.playing = False

        self.restoration_tab.set_audio_cleared()
        if self.zen_script is not None:
            self.zen_script.on_cleared()
        self.restoration_tab.waveform.set_audio(None, 0, "")
        self.restoration_tab.spectrogram.set_spectrogram(None, 0.0, 0)
        self.preview_player.clear_audio()
        self._reset_to_factory()
        if self.project is not None:
            self.project.on_new_source()
        self.source_changed.emit(None)
        logger.info("Audio quitado de la sesión.")

    def hold_preview(self) -> None:
        """Aplaza el render completo mientras la IA de voz trabaja (compiten por CPU y memoria).

        La previsualización rápida alrededor del cursor sigue funcionando.
        """
        self._preview_held = True
        if self.job_manager.cancel_group("preview_render"):
            self._preview_waiting = True

    def release_preview(self) -> None:
        self._preview_held = False
        if self._preview_waiting:
            self._preview_waiting = False
            self._schedule_preview_render()

    def _schedule_preview_render(self) -> None:
        if self._preview_render_timer.isActive():
            self._preview_render_timer.stop()

        with self._pb_lock:
            original = self._playback.samples_original
            sr = self._playback.sample_rate
        if original is None:
            return

        state_snapshot = self.export_pipeline_dict()
        # Cada solicitud recibe un número de generación; solo se aplica el resultado
        # de la más reciente, aunque un render antiguo termine después.
        self._render_generation += 1
        generation = self._render_generation
        base_key = self._key_without_strip(state_snapshot)
        with self._pb_lock:
            known = self._playback.live_base if self._base_key == base_key else None
        quiet = known is not None  # solo ha cambiado la tira: ya se está oyendo, no hay nada que esperar
        if not quiet:
            self._sig_job_progress.emit(True, tr("Renderizando previsualización..."), 0.05)
            self._submit_preview_window(original, sr, state_snapshot, generation)
        if self._preview_held and original.shape[1] >= PROGRESSIVE_MIN_SECONDS * sr:
            self._preview_waiting = True  # el completo, cuando termine la voz
            self._sig_job_progress.emit(False, tr("Previsualización completa en espera de la voz con IA"), 1.0)
            return
        self.job_manager.submit(
            "preview_render",
            lambda ctx: self._render_with_base(original, sr, state_snapshot, generation, base_key, known, ctx),
            group_key="preview_render",
            resource_key="pipeline_compute",
            on_progress=None if quiet else lambda p, msg: self._sig_job_progress.emit(True, msg, p),
            on_completed=lambda out: self._sig_render_ready.emit(out),
            on_failed=lambda exc: self._sig_job_error.emit(
                exc.format_for_user() if isinstance(exc, ZenTralAudioError) else str(exc)
            ),
            on_cancelled=lambda: self._sig_job_progress.emit(False, tr("Procesamiento cancelado"), 0.0),
        )

    # ------------------------------------------------------------------ dinámica y EQ en tiempo real

    def _drop_live(self) -> None:
        """Olvida lo necesario para el tiempo real (con ``_pb_lock`` tomado)."""
        pb = self._playback
        pb.live_base = pb.live = pb.live_fade_base = pb.live_levels = None
        pb.live_on = pb.was_live = False
        self._base_key = None

    @staticmethod
    def _key_without_strip(state: dict[str, Any]) -> str:
        import hashlib
        import json

        rest = {k: v for k, v in state.items() if k not in ("strip", "output_safety")}
        return hashlib.sha1(json.dumps(rest, sort_keys=True, default=repr).encode()).hexdigest()  # noqa: S324

    def _render_with_base(self, original: np.ndarray, sr: int, state: dict[str, Any], generation: int, base_key: str,
                          known: np.ndarray | None, ctx: JobContext) -> dict[str, Any]:
        """Versión definitiva y, para el tiempo real, la misma sin la tira de canal."""
        from engine.dsp.channel_strip import is_active

        strip = dict(state.get("strip") or {})
        base = known
        if not is_active(strip):
            rendered = known if known is not None else render_preview_from_state(original, sr, state, self.paths, ctx)
            base = rendered
        else:
            if base is None and original.nbytes <= LIVE_MAX_BYTES:
                off = dict(state, strip=dict(strip, enabled=False))
                base = render_preview_from_state(original, sr, off, self.paths, ctx)
            rendered = render_preview_from_state(original, sr, state, self.paths, ctx)
        return {"generation": generation, "rendered": rendered, "base": base, "base_key": base_key, "strip": strip,
                "original": original}

    def _live_exact(self) -> bool:
        """¿Lo que suena en tiempo real es igual que la versión definitiva?

        Con ambiente la tira va antes de la sala, y con sonoridad de entrega el volumen se decide
        después: mientras se mueve un mando se oye una aproximación y luego la versión definitiva.
        """
        return not self._env_enabled and not self._advanced_values.get("loudnorm_enabled")

    def _prepare_live(self, base: np.ndarray, sr: int) -> bool:
        from engine.dsp import realtime_strip

        if not realtime_strip.ready():
            return False
        with self._pb_lock:
            pb = self._playback
            if pb.live is None or pb.live.sr != sr or pb.live.channels != min(2, base.shape[0]):
                pb.live = realtime_strip.RealtimeStrip(sr, min(2, base.shape[0]), self._strip)
        return True

    def _on_strip_changed(self, values: dict[str, Any]) -> None:
        self._strip = dict(values)
        self.config_manager.settings.channel_strip = dict(values)
        self._strip_baked = False
        with self._pb_lock:
            base, sr = self._playback.live_base, self._playback.sample_rate
        if base is None or not self._prepare_live(base, sr):
            self._request_debounced_preview_render()  # sin tiempo real: se recalcula como antes
            return
        with self._pb_lock:
            pb = self._playback
            if pb.live_on:
                pb.live.set_params(self._strip)
            else:  # empieza con lo que estaba sonando y desde ahí avanza hacia lo nuevo
                pb.live.set_params(self._baked_strip)
                pb.live.restart()
                pb.live_on = True
                pb.live.set_params(self._strip, keep_start=True)
        self._strip_bake_timer.start()

    @property
    def _baked_strip(self) -> dict[str, Any]:
        return getattr(self, "_last_baked_strip", None) or {"enabled": False}

    # ------------------------------------------------------------------ diagnóstico

    def _start_diagnostics(self, samples: np.ndarray, sample_rate: int, codec_name: str) -> None:
        from engine.analysis.diagnostics import analyze_recording
        from engine.analysis.quality import score_quality

        self.restoration_tab.diagnostics.set_analyzing()

        def _job(ctx: JobContext) -> tuple[Any, Any, np.ndarray]:
            buffer = AudioBuffer(samples=samples, sample_rate=sample_rate)
            try:
                quality = score_quality(buffer)
            except Exception:
                logger.warning("No se pudo calcular la nota de calidad", exc_info=True)
                quality = None
            ctx.check_cancelled()
            report = analyze_recording(buffer, codec_name=codec_name, quality=quality)
            return report, quality, samples

        self.job_manager.submit(
            "diagnostics",
            _job,
            group_key="diagnostics",
            on_completed=lambda out: self._sig_diagnostics_ready.emit(*out),
            on_failed=lambda exc: logger.warning("Diagnóstico no disponible: %s", exc),
        )

    def _recommendation_available(self, model_id: str) -> str:
        """Si el modelo recomendado no está instalado, usa la mejor alternativa disponible."""
        order = [model_id, "studio_enhance", "voicefixer", "mossformergan_se_16k", "deepfilternet3"]
        for candidate in order:
            adapter = self.model_registry.get_adapter(candidate)
            if adapter is not None and adapter.is_ready_for_inference():
                return candidate
        return model_id

    def _apply_diagnostics(self, report: Any, quality: Any, samples: np.ndarray) -> None:
        with self._pb_lock:
            current = self._playback.samples_original is samples
        # Con ediciones de Zen Script suena otra versión de la misma grabación: el diagnóstico sirve.
        if not current and not (self.zen_script is not None and self.zen_script.is_source(samples)):
            return  # resultado de un audio anterior
        model_id = self._recommendation_available(report.recommendation.model_id)
        if model_id != report.recommendation.model_id:
            report.recommendation.reasons.append(
                tr("El modelo ideal no está instalado; se propone la mejor alternativa disponible.")
            )
            report.recommendation.model_id = model_id
        adapter = self.model_registry.get_adapter(model_id)
        preset = self.preset_manager.get_by_id(report.recommendation.preset_id) or {}
        self.restoration_tab.diagnostics.set_report(
            report,
            quality,
            adapter.get_capabilities().display_name if adapter else model_id,
            str(preset.get("name", report.recommendation.preset_id)),
        )
        self._last_diagnostics = report

    def _start_quality_after(self, rendered: np.ndarray) -> None:
        from engine.analysis.quality import is_available, score_quality

        if not is_available():
            return
        with self._pb_lock:
            sr = self._playback.sample_rate

        self.job_manager.submit(
            "quality_after",
            lambda ctx: (score_quality(AudioBuffer(samples=rendered, sample_rate=sr)), rendered),
            group_key="quality_after",
            on_completed=lambda out: self._sig_quality_after.emit(*out),
            on_failed=lambda exc: logger.debug("Nota posterior no disponible: %s", exc),
        )

    def _start_loudness_readout(self, rendered: np.ndarray) -> None:
        """Mide en segundo plano la sonoridad y el pico real de lo que se exportará."""
        from engine.dsp.loudness_report import describe

        with self._pb_lock:
            sr = self._playback.sample_rate
        self.job_manager.submit(
            "loudness_readout",
            lambda ctx: (describe(rendered, sr), rendered),
            group_key="loudness_readout",
            on_completed=lambda out: self._sig_loudness_ready.emit(*out),
            on_failed=lambda exc: logger.debug("Medición de sonoridad no disponible: %s", exc),
        )

    def _apply_loudness_readout(self, summary: str, rendered: np.ndarray) -> None:
        with self._pb_lock:
            current = self._playback.samples_processed
        if current is rendered:
            self.preview_player.set_loudness_summary(summary)

    def _apply_quality_after(self, score: Any, rendered: np.ndarray) -> None:
        with self._pb_lock:
            current = self._playback.samples_processed
        if score is not None and current is rendered:
            self.restoration_tab.diagnostics.set_quality_after(score)

    def _apply_recommendation(self, model_id: str, preset_id: str) -> None:
        if model_id != self._selected_model_id:
            self.restoration_tab.set_models_list(self.model_registry.list_ui_summaries(), model_id)
            self._on_model_selected(model_id)
        if preset_id != self._selected_preset_id:
            self._selected_preset_id = preset_id
            self.restoration_tab.set_presets_list(self.preset_manager.list_all(), preset_id)
            self._apply_preset_resolution(preset_id)
        self.preview_player.set_processing_state(True, tr("Aplicando la recomendación del diagnóstico..."), 0.05)

    # ------------------------------------------------------------------ igualar voces

    def _choose_match_reference(self) -> None:
        start_dir = self.config_manager.settings.last_open_dir or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self.restoration_tab,
            tr("Elegir la voz de referencia"),
            start_dir,
            tr("Audio (*.wav *.flac *.mp3 *.m4a *.aac *.aif *.aiff *.ogg);;Todos los archivos (*)"),
        )
        if not path:
            return
        self.preview_player.set_processing_state(True, tr("Midiendo la voz de referencia..."), -1.0)

        def _job(ctx: JobContext) -> dict[str, Any]:
            from engine.dsp.voice_match import voice_profile

            buf, _meta = load_audio(path, paths=self.paths, config=self.config_manager.settings,
                                    cancel_token=ctx.token)
            return voice_profile(buf, name=Path(path).name)

        self.job_manager.submit(
            "match_reference",
            _job,
            group_key="match_reference",
            on_completed=lambda profile: self._sig_match_profile_ready.emit(profile),
            on_failed=lambda exc: self._sig_job_error.emit(
                exc.format_for_user() if isinstance(exc, ZenTralAudioError) else str(exc)
            ),
        )

    def _apply_match_profile(self, profile: dict[str, Any]) -> None:
        self._match_profile = profile
        parts = []
        if profile.get("lufs") is not None:
            parts.append(f"{profile['lufs']:.0f} LUFS")
        if profile.get("rt60") is not None:
            parts.append(tr("sala {0:.1f} s").format(profile['rt60']).replace(".", decimal_mark()))
        self.restoration_tab.set_match_reference(str(profile.get("name") or tr("Referencia")), " · ".join(parts))
        self._advanced_values["match_enabled"] = True
        self.restoration_tab.advanced_panel.set_values(self._advanced_values)
        self.preview_player.set_processing_state(False, tr("Voz de referencia lista"), 1.0)
        self._schedule_preview_render()

    def _clear_match_reference(self) -> None:
        self._match_profile = None
        self._advanced_values["match_enabled"] = False
        self.restoration_tab.advanced_panel.set_values(self._advanced_values)
        self.restoration_tab.set_match_reference(None)
        self._schedule_preview_render()

    # ------------------------------------------------------------------ edición por texto

    def attach_dynamics(self, tab: Any) -> None:
        """Pestaña DINÁMICA Y EQ: cada cambio se oye al momento (ver ``realtime_strip``)."""
        from engine.dsp.channel_strip import normalized
        from engine.dsp.realtime_strip import warm_up

        self.dynamics_tab = tab
        self._strip = normalized(self.config_manager.settings.channel_strip)
        tab.set_values(self._strip)
        self._strip_bake_timer = QTimer(self)
        self._strip_bake_timer.setSingleShot(True)
        self._strip_bake_timer.setInterval(STRIP_BAKE_MS)
        self._strip_bake_timer.timeout.connect(self._schedule_preview_render)
        tab.strip_changed.connect(self._on_strip_changed)
        warm_up()
        self._factory_state = self.project_state()

    def attach_zen_script(self, tab: Any) -> None:
        from app.zen_script_controller import ZenScriptController

        self.zen_script = ZenScriptController(self, tab)

    def source_is_edited(self) -> bool:
        """¿Lo que suena es el audio editado desde el texto?"""
        return str(self._source_meta.get("filename", "")).find("(editado)") >= 0

    def _load_edited(self, samples: np.ndarray, meta: dict[str, Any]) -> None:
        self._applying_edit = True
        try:
            self._apply_loaded_audio(samples, meta)
        finally:
            self._applying_edit = False

    def _submit_preview_window(
        self, original: np.ndarray, sr: int, state: dict[str, Any], generation: int
    ) -> None:
        """Previsualización progresiva para grabaciones largas.

        Antes del render completo se procesan ~20 s alrededor del cursor y se
        empalman (con fundidos) en el buffer que está sonando, de modo que el
        cambio se oye en un segundo aunque el archivo dure muchos minutos.
        """
        if original.shape[1] < PROGRESSIVE_MIN_SECONDS * sr:
            return
        with self._pb_lock:
            pb = self._playback
            anchor = pb.position_frames
            if not pb.playing and pb.selection_frames is not None:
                anchor = pb.selection_frames[0]
        start = max(0, int(anchor))
        end = min(original.shape[1], start + int(PROGRESSIVE_WINDOW_SECONDS * sr))

        def _job(ctx: JobContext) -> tuple[int, np.ndarray, str] | None:
            if self._applied_full_generation == generation or self._render_generation != generation:
                return None  # el render completo ya terminó o hay una petición más nueva
            window = render_preview_window_from_state(original, sr, state, self.paths, start, end, ctx)
            if window is None:
                return None
            with self._pb_lock:
                base = self._playback.samples_processed
                if self._playback.samples_original is not original:
                    return None
            if base is None or base.shape != original.shape:
                base = original
            return generation, splice_with_crossfade(base, window, start, int(0.01 * sr)), "window"

        self.job_manager.submit(
            "preview_window",
            _job,
            group_key="preview_window",
            resource_key="pipeline_compute",
            on_completed=lambda out: self._sig_render_ready.emit(out) if out is not None else None,
            on_failed=lambda exc: logger.debug("Previsualización rápida no disponible: %s", exc),
        )

    def _apply_rendered_audio(self, result: Any) -> None:
        from engine.dsp.channel_strip import is_active

        is_window = False
        base: np.ndarray | None = None
        strip: dict[str, Any] = {}
        if isinstance(result, dict):  # render completo
            generation, rendered, base, strip = (result[k] for k in ("generation", "rendered", "base", "strip"))
            if generation != self._render_generation:
                logger.debug("Descartado render obsoleto (generación %s)", generation)
                return
            self._applied_full_generation = generation
        elif isinstance(result, tuple):
            generation, rendered = result[0], result[1]
            is_window = len(result) > 2 and result[2] == "window"
            if generation != self._render_generation:
                logger.debug("Descartado render obsoleto (generación %s)", generation)
                return
            if is_window and self._applied_full_generation == generation:
                return  # el render completo ya llegó; el aproximado sobra
            if not is_window:
                self._applied_full_generation = generation
        else:
            rendered = result
        with self._pb_lock:
            # Ignora resultados tardíos si el usuario ha eliminado el audio.
            original = self._playback.samples_original
            selection = self._playback.selection_frames
            loudness_match = self._playback.loudness_match
            sr = self._playback.sample_rate
        if original is None or (isinstance(result, dict) and result["original"] is not original):
            return

        # Medir la compensación una vez al terminar el render, nunca en el callback
        # de tiempo real que alimenta a sounddevice. Se mide sin la tira de canal: lo que se
        # sube o baja con la ganancia, el compresor o el EQ tiene que oírse.
        gain_comp = (
            calculate_loudness_compensation(original, base if base is not None else rendered, selection)
            if loudness_match
            else 1.0
        )
        strip_on = is_active(strip)
        live_wanted = base is not None and (strip_on or is_active(self._strip)) and self._prepare_live(base, sr)
        with self._pb_lock:
            pb = self._playback
            if pb.samples_original is not original:
                return
            previous = pb.samples_processed
            was_live_on = pb.live_on
            if pb.playing and previous is not None and previous is not rendered:
                pb.swap_from = previous
                pb.swap_gain = pb.gain_comp_processed
                pb.swap_tag = "B"
            pb.samples_processed = rendered
            pb.gain_comp_processed = gain_comp
            if is_window:
                pb.live_on = False  # otro ajuste ha cambiado: la base anterior ya no vale
            elif isinstance(result, dict):
                if base is not pb.live_base:
                    pb.live_fade_base = pb.live_base if was_live_on and pb.playing else None
                    pb.live_base = base
                self._base_key = result["base_key"] if base is not None else None
                self._last_baked_strip = strip
                # ¿Se ha movido la tira mientras se calculaba? Entonces manda lo que se está oyendo.
                self._strip_baked = strip == self._strip
                pb.live_on = live_wanted and (not self._strip_baked or (strip_on and self._live_exact()))
                if pb.live_on and not was_live_on:
                    pb.live.set_params(self._strip)
                    pb.live.restart()
        if not self._strip_baked and isinstance(result, dict):
            self._strip_bake_timer.start()
        if is_window:
            self.preview_player.set_processing_state(
                True, tr("Previsualización rápida aplicada; completando el resto..."), 0.5
            )
        else:
            self.preview_player.set_processing_state(False, tr("Previsualización actualizada"), 1.0)
            self._start_quality_after(rendered)
            self._start_loudness_readout(rendered)

    def _on_render_error(self, message: str) -> None:
        if self._source_path is None:
            return
        self.preview_player.set_error_state(tr("Error de procesamiento: {0}").format(message))

    def export_pipeline_dict(self, *, include_environment: bool | None = None) -> dict[str, Any]:
        """Representación serializable única compartida entre previsualización y exportación."""
        env_flag = self._env_enabled if include_environment is None else include_environment
        adv = dict(self._advanced_values)
        adv["device"] = self.config_manager.settings.preferred_device
        if self._match_profile is not None:
            adv["match_profile"] = self._match_profile
        return {
            "model_id": self._selected_model_id,
            "preset_id": self._selected_preset_id,
            "intensity": self._intensity,
            "advanced_params": adv,
            "environment": {
                "enabled": env_flag,
                "environment_id": self._env_id,
                "ir_path": str(self._ir_path) if self._ir_path else None,
                "acoustics": dict(self._acoustic_params),
                "master_volume": self._master_ambience_vol,
                "layers": [dict(layer) for layer in self._layers],
            },
            "output_safety": {
                "true_peak_ceiling_db": -1.0,
                "loudness_match_preview": self._playback.loudness_match,
            },
            "strip": dict(getattr(self, "_strip", {}) or {}),
        }

    # ------------------------------------------------------------------ estado del proyecto

    def project_state(self) -> dict[str, Any]:
        """Ajustes de todas las pestañas, tal como se guardan en un proyecto."""
        state = self.export_pipeline_dict()
        adv = state["advanced_params"]
        adv.pop("device", None)  # es de este equipo, no del proyecto
        state["match_profile"] = adv.pop("match_profile", None)
        state.pop("output_safety", None)
        state["mono_input"] = bool(self._mono_mode)
        state["mono_mode"], state["mono_source"] = self._mono_mode, self.mono_source
        return state

    def apply_project_state(self, state: dict[str, Any]) -> None:
        """Pone los ajustes de un proyecto (o los de serie) sin lanzar ningún cálculo."""
        from engine.dsp.channel_strip import normalized

        model = str(state.get("model_id") or self._selected_model_id)
        if self.model_registry.get_adapter(model) is not None:
            self._selected_model_id = model
            self.config_manager.settings.last_selected_model = model
            self.restoration_tab.set_models_list(self.model_registry.list_ui_summaries(), model)
        presets = self.preset_manager.list_all()
        preset = str(state.get("preset_id") or self._selected_preset_id)
        if preset in {str(p.get("preset_id")) for p in presets}:
            self._selected_preset_id = preset
        self.restoration_tab.set_presets_list(presets, self._selected_preset_id)
        self._apply_preset_resolution(self._selected_preset_id, trigger_render=False)
        self._refresh_advanced_schema()
        self._intensity = max(0, min(100, int(state.get("intensity", self._intensity))))
        self.restoration_tab.set_intensity(self._intensity)
        self._advanced_values.update(state.get("advanced_params") or {})
        self.restoration_tab.advanced_panel.set_values(self._advanced_values)
        profile = state.get("match_profile")
        self._match_profile = dict(profile) if isinstance(profile, dict) else None
        self.restoration_tab.set_match_reference(
            str(self._match_profile.get("name") or tr("Referencia")) if self._match_profile else None)

        env = state.get("environment") or {}
        self._env_enabled = bool(env.get("enabled", False))
        self._env_id = str(env.get("environment_id") or self._env_id)
        ir = env.get("ir_path")
        self._ir_path = Path(ir) if ir and Path(ir).is_file() else None
        self._master_ambience_vol = max(0.0, min(1.0, float(env.get("master_volume", self._master_ambience_vol))))
        self._load_environment_preset(self._env_id, trigger_render=False)
        if env.get("acoustics"):
            self._acoustic_params = {k: float(v) for k, v in env["acoustics"].items()}
            self.environment_tab.set_acoustic_values(self._acoustic_params)
        if "layers" in env:
            self._layers = [dict(layer) for layer in env["layers"]]
            self.environment_tab.set_layers(self._layers)
        self.environment_tab.set_environment(self._env_enabled, self._env_id, self._master_ambience_vol)
        if self._ir_path is not None:
            self.environment_tab.set_ir_status(self._ir_path.name)

        self._strip = normalized(state.get("strip"))
        self._strip_baked = False
        self.config_manager.settings.channel_strip = dict(self._strip)
        tab = getattr(self, "dynamics_tab", None)
        if tab is not None:
            tab.set_values(self._strip)
        with self._pb_lock:
            if self._playback.live is not None:
                self._playback.live.set_params(self._strip)

    def _reset_to_factory(self) -> None:
        if self._factory_state is not None:
            import copy

            self._advanced_values = {}
            self.apply_project_state(copy.deepcopy(self._factory_state))

    def play(self) -> None:
        with self._pb_lock:
            if self._playback.samples_original is None:
                return
            if self._playback.selection_frames is not None:
                s0, s1 = self._playback.selection_frames
                if not (s0 <= self._playback.position_frames < s1):
                    self._playback.position_frames = s0
            self._playback.playing = True
            sr = self._playback.sample_rate

        try:
            self._ensure_output_stream(sr)
        except Exception as exc:
            with self._pb_lock:
                self._playback.playing = False
            logger.exception("No se pudo abrir la salida de audio")
            self._show_error(tr("No se pudo abrir el dispositivo de salida de audio:\n{0}").format(exc))
            return
        self._ui_timer.start()

    def _resolve_output_device(self, sd: Any) -> int | None:
        """Devuelve el dispositivo configurado si sigue existiendo y tiene salidas."""
        index = self.config_manager.settings.output_device_index
        if index is None:
            return None
        try:
            info = sd.query_devices(int(index))
            if int(info.get("max_output_channels", 0)) >= 1:
                return int(index)
        except Exception:
            pass
        logger.warning("Dispositivo de salida %s no disponible; usando el predeterminado.", index)
        return None

    def _check_output_device(self) -> None:
        """Reabre la salida si cambió el dispositivo predeterminado o el stream murió."""
        stream = self._sd_stream
        if stream is None:
            self._device_watch_timer.stop()
            return
        try:
            active = bool(stream.active)
        except Exception:
            active = False
        reason: str | None = None
        if not active:
            reason = tr("el stream de salida se detuvo (¿dispositivo desconectado?)")
        elif self.config_manager.settings.output_device_index is None:
            current = default_output_device_id()
            previous = self._stream_default_device
            if current is not None and previous is not None and current != previous:
                reason = tr("cambió el dispositivo de salida predeterminado")
        if reason is None:
            return
        self.reopen_output_stream(reason)

    def reopen_output_stream(self, reason: str) -> None:
        """Vuelve a abrir la salida conservando la posición y el estado de reproducción."""
        import sounddevice as sd

        with self._pb_lock:
            sample_rate = self._playback.sample_rate
        logger.info("Reabriendo la salida de audio: %s", reason)
        self._close_output_stream()
        try:
            # PortAudio solo enumera dispositivos al inicializarse.
            sd._terminate()
            sd._initialize()
        except Exception:
            logger.debug("No se pudo reinicializar PortAudio", exc_info=True)
        try:
            self._ensure_output_stream(sample_rate)
        except Exception as exc:
            with self._pb_lock:
                self._playback.playing = False
            logger.exception("No se pudo reabrir la salida de audio")
            self.preview_player.set_error_state(tr("Salida de audio no disponible: {0}").format(exc))

    def _close_output_stream(self) -> None:
        stream, self._sd_stream = self._sd_stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            logger.debug("Error cerrando el stream de audio", exc_info=True)

    def _ensure_output_stream(self, sample_rate: int) -> None:
        """Abre (o reutiliza) un stream de salida estable para la frecuencia actual.

        - Se recrea si cambió la frecuencia del audio cargado o si el stream dejó
          de estar activo (p. ej. se desconectó el dispositivo).
        - Se pide una latencia de ~100 ms: es un reproductor de previsualización,
          no un instrumento, y ese colchón absorbe las pausas del GIL de Python
          provocadas por la interfaz o por los renders en segundo plano. Con la
          latencia "high" por defecto de CoreAudio (~18 ms) cualquier pausa
          mayor producía un corte audible.
        - Si falla, se reinicializa PortAudio (refresca la lista de dispositivos
          tras conectar/desconectar auriculares o interfaces) y se reintenta con
          el dispositivo predeterminado.
        """
        import sounddevice as sd

        stream = self._sd_stream
        if stream is not None:
            try:
                if int(round(stream.samplerate)) == int(sample_rate) and stream.active:
                    return
            except Exception:
                pass
            self._close_output_stream()

        attempts: list[int | None] = [self._resolve_output_device(sd)]
        if attempts[0] is not None:
            attempts.append(None)
        last_error: Exception | None = None
        for attempt, device in enumerate(attempts + [None]):
            if attempt == len(attempts):
                # Último intento tras refrescar PortAudio.
                try:
                    sd._terminate()
                    sd._initialize()
                except Exception:
                    logger.debug("No se pudo reinicializar PortAudio", exc_info=True)
            try:
                new_stream = sd.OutputStream(
                    samplerate=int(sample_rate),
                    channels=2,
                    dtype="float32",
                    device=device,
                    callback=self._audio_callback,
                    blocksize=PLAYBACK_BLOCKSIZE,
                    latency=PLAYBACK_LATENCY_S,
                )
                new_stream.start()
            except Exception as exc:
                last_error = exc
                logger.warning("Fallo abriendo salida de audio (dispositivo=%s): %s", device, exc)
                continue
            self._sd_stream = new_stream
            with self._pb_lock:
                self._playback.output_latency_s = float(new_stream.latency or 0.0)
            self._stream_default_device = default_output_device_id()
            watch = getattr(self, "_device_watch_timer", None)
            if watch is not None and not watch.isActive():
                watch.start()
            logger.info(
                "Salida de audio abierta: dispositivo=%s, %d Hz, bloque=%s, latencia=%.1f ms",
                device if device is not None else "predeterminado",
                int(sample_rate),
                PLAYBACK_BLOCKSIZE,
                float(new_stream.latency or 0.0) * 1000.0,
            )
            return
        raise last_error if last_error is not None else RuntimeError(tr("Sin salida de audio"))

    def toggle_play_pause(self) -> None:
        """Barra espaciadora: pausa si está sonando y reproduce si no."""
        with self._pb_lock:
            playing = self._playback.playing
            loaded = self._playback.samples_original is not None
        if not loaded:
            return
        if playing:
            self.pause()
        else:
            self.play()

    def pause(self) -> None:
        with self._pb_lock:
            self._playback.playing = False

    def stop(self) -> None:
        with self._pb_lock:
            self._playback.playing = False
            self._playback.position_frames = (
                self._playback.selection_frames[0] if self._playback.selection_frames else 0
            )
            pos_s = self._playback.position_frames / float(max(1, self._playback.sample_rate))
        self._ui_timer.stop()
        self._close_output_stream()
        self.preview_player.set_position(pos_s)
        self.restoration_tab.waveform.set_position(pos_s)
        self.restoration_tab.spectrogram.set_position(pos_s)
        self.preview_player.level_meter.reset()

    def seek(self, seconds: float) -> None:
        with self._pb_lock:
            if self._playback.samples_original is None:
                return
            total = self._playback.samples_original.shape[1]
            frame = int(max(0, min(total - 1, round(seconds * self._playback.sample_rate))))
            self._playback.position_frames = frame
        self.preview_player.set_position(seconds)
        self.restoration_tab.waveform.set_position(seconds)
        self.restoration_tab.spectrogram.set_position(seconds)

    def _select_playback_buffer(self) -> tuple[np.ndarray, str, float]:
        pb = self._playback
        orig = pb.samples_original
        assert orig is not None
        if not pb.bypass_processed:
            return orig, "orig", 1.0
        if pb.ab_slot == "A" and pb.samples_a is not None:
            src, tag = pb.samples_a, "A"
        elif pb.samples_processed is not None:
            src, tag = pb.samples_processed, "B"
        else:
            return orig, "orig", 1.0

        # La ganancia de sonoridad se precalcula al cambiar los buffers o el
        # fragmento seleccionado. El callback solo lee un escalar cacheado.
        if tag == "A":
            gain_comp = pb.gain_comp_a
        elif tag == "B":
            gain_comp = pb.gain_comp_processed
        else:
            gain_comp = 1.0
        return src, tag, gain_comp

    @staticmethod
    def _extract_stereo_slice(buf: np.ndarray, start: int, count: int) -> np.ndarray:
        slice_arr = buf[:, start : start + count]
        if slice_arr.shape[0] == 1:
            return np.repeat(slice_arr, 2, axis=0)
        return slice_arr[:2]

    def _buffer_for_tag(self, tag: str) -> tuple[np.ndarray | None, float]:
        pb = self._playback
        if tag == "A":
            return pb.samples_a, pb.gain_comp_a
        if tag == "B":
            return pb.samples_processed, pb.gain_comp_processed
        return pb.samples_original, 1.0

    @staticmethod
    def _write_block(out: np.ndarray, src: np.ndarray, pos: int, count: int, offset: int, gain: float) -> None:
        """Copia ``count`` frames de ``src`` (canales, n) a ``out`` (n, 2) aplicando ganancia.

        Escribe directamente sobre el buffer de PortAudio sin crear arrays
        intermedios del tamaño del bloque.
        """
        right = 1 if src.shape[0] > 1 else 0
        np.multiply(src[0, pos : pos + count], gain, out=out[offset : offset + count, 0])
        np.multiply(src[right, pos : pos + count], gain, out=out[offset : offset + count, 1])

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        """Callback de tiempo real: copia muestras ya renderizadas.

        No se calculan aquí sonoridad ni procesado: todo eso ocurre en el hilo de la
        interfaz o en los workers. La excepción es la tira de dinámica y EQ, que se
        aplica aquí para oír cada mando mientras se mueve: un núcleo compilado que
        suelta el GIL y tarda ~0,1 ms por bloque (de 23 ms).
        """
        pb = self._playback
        with self._pb_lock:
            if status and status.output_underflow:
                pb.underflows += 1
            orig = pb.samples_original
            if not pb.playing or orig is None:
                outdata.fill(0.0)
                return

            source, tag, gain_comp = self._select_playback_buffer()
            live = pb.live if tag == "B" and pb.live_on and pb.live_base is not None else None
            fade_src: np.ndarray | None = None
            fade_gain = 1.0
            fade_base: np.ndarray | None = None  # si lo anterior sonaba en tiempo real, su base
            if pb.was_live and pb.live is not None:
                if live is None:
                    fade_base = pb.live_base
                elif pb.live_fade_base is not None:
                    fade_base = pb.live_fade_base
            live_started = live is not None and not pb.was_live
            pb.live_fade_base = None
            pb.was_live = live is not None
            if pb.pending_crossfade and tag != pb.last_source_tag:
                fade_src, fade_gain = self._buffer_for_tag(pb.last_source_tag)
            elif pb.swap_from is not None and pb.swap_tag == tag:
                fade_src, fade_gain = pb.swap_from, pb.swap_gain
            elif live_started and tag == pb.last_source_tag:
                fade_src, fade_gain = pb.samples_processed, pb.gain_comp_processed
            if live is not None and not live_started and fade_base is None:
                fade_src = None  # sigue sonando lo mismo en tiempo real: no hay nada que fundir
            if fade_base is not None:
                cf = min(frames, CROSSFADE_FRAMES)
                fade_src, fade_gain = pb.live.render(fade_base, pb.position_frames, cf).copy(), pb.gain_comp_processed
                pb.live.restart()
            pb.pending_crossfade = False
            pb.swap_from = None
            pb.last_source_tag = tag

            if live is not None:
                source = pb.live_base
            total_frames = source.shape[1]
            start_bound, end_bound = pb.selection_frames or (0, total_frames)
            end_bound = min(end_bound, total_frames)
            pos = pb.position_frames
            vol = pb.monitor_volume
            gain = float(gain_comp) * float(vol)

            written = 0
            while written < frames:
                if pos >= end_bound:
                    if pb.loop and end_bound > start_bound:
                        pos = start_bound
                    else:
                        pb.playing = False
                        pos = start_bound
                        break
                avail = min(frames - written, end_bound - pos)
                if live is not None:
                    self._write_block(outdata, live.render(source, pos, avail), 0, avail, written, gain)
                else:
                    self._write_block(outdata, source, pos, avail, written, gain)
                if fade_src is not None and written == 0:
                    at = 0 if fade_base is not None else pos  # lo de tiempo real ya viene recortado
                    cf = min(avail, CROSSFADE_FRAMES, max(0, fade_src.shape[1] - at))
                    if cf >= 16:
                        fade_in = _FADE_CACHE.get(cf)
                        if fade_in is None:
                            fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float32)
                            _FADE_CACHE[cf] = fade_in
                        right = 1 if fade_src.shape[0] > 1 else 0
                        prev_gain = float(fade_gain) * float(vol)
                        for ch, src_ch in ((0, 0), (1, right)):
                            seg = outdata[:cf, ch]
                            previous = fade_src[src_ch, at : at + cf] * prev_gain
                            seg *= fade_in
                            seg += previous * (1.0 - fade_in)
                pos += avail
                written += avail

            if written < frames:
                outdata[written:].fill(0.0)
            np.clip(outdata, -0.999, 0.999, out=outdata)
            pb.position_frames = pos
            if live is not None:
                peak, power = np.abs(outdata).max(axis=0), np.mean(np.square(outdata), axis=0)
                pb.live_levels = ([float(power[0]) ** 0.5, float(power[1]) ** 0.5], [float(peak[0]), float(peak[1])])

    def _current_levels(self) -> tuple[list[float], list[float]]:
        """Medidores RMS/pico calculados en el hilo de la UI, no en el callback."""
        with self._pb_lock:
            pb = self._playback
            if not pb.playing or pb.samples_original is None:
                return [0.0, 0.0], [0.0, 0.0]
            if pb.was_live and pb.live_levels is not None:
                return pb.live_levels
            source, _tag, gain_comp = self._select_playback_buffer()
            pos = pb.position_frames
            gain = float(gain_comp) * float(pb.monitor_volume)
            window = max(256, int(pb.sample_rate * 0.05))
        start = max(0, min(source.shape[1], pos) - window)
        block = self._extract_stereo_slice(source, start, max(0, min(source.shape[1], pos) - start))
        if block.shape[1] == 0:
            return [0.0, 0.0], [0.0, 0.0]
        block = np.clip(block * gain, -0.999, 0.999)
        rms = np.sqrt(np.mean(np.square(block, dtype=np.float64), axis=1))
        peaks = np.max(np.abs(block), axis=1)
        return [float(rms[0]), float(rms[1])], [float(peaks[0]), float(peaks[1])]

    def _refresh_strip(self) -> None:
        """Pide los picos de la tira cuando cambia la grabación o el resultado."""
        with self._pb_lock:
            original, result = self._playback.samples_original, self._playback.samples_processed
        want = (id(original) if original is not None else 0, id(result) if result is not None else 0)
        if want == self._strip_wanted:
            return
        self._strip_wanted = want
        if original is None:
            self._strip_peaks.clear()
            self.preview_player.set_waves(None, None)
            return
        pair = [x for x in (original, result) if x is not None]
        # De cada audio se recuerda cuál era sin retenerlo en memoria (otro puede acabar con el mismo id).
        known = {id(x): found for x in pair if (found := self._strip_peaks.get(id(x))) and found[0]() is x}

        def _job(ctx: Any) -> dict[int, tuple[Any, Any]]:
            return {id(x): known.get(id(x)) or (weakref.ref(x), strip_peaks(x)) for x in pair}

        self.job_manager.submit("strip_peaks", _job, group_key="strip_peaks",
                                on_completed=lambda out: self._sig_strip.emit((want, out)),
                                on_failed=lambda exc: logger.debug("Tira de voz no disponible: %s", exc))

    def _show_strip(self, done: tuple[tuple[int, int], dict[int, tuple[Any, Any]]]) -> None:
        want, found = done
        if want != self._strip_wanted:
            return
        self._strip_peaks = found
        original, result = (found[k][1] if k in found else None for k in want)
        self.preview_player.set_waves(original, result)

    def _on_playback_tick(self) -> None:
        with self._pb_lock:
            playing = self._playback.playing
            sr = float(max(1, self._playback.sample_rate))
            frames = self._playback.position_frames
            if playing:
                # Lo que suena ahora salió del callback hace ``latencia`` segundos.
                frames = max(0, frames - int(self._playback.output_latency_s * sr))
                if self._playback.selection_frames is not None:
                    frames = max(frames, self._playback.selection_frames[0])
            pos_s = frames / sr
        rms, peaks = self._current_levels()
        if self.zen_script is not None and playing:
            self.zen_script.set_playhead(pos_s)
        self.preview_player.set_position(pos_s)
        self.restoration_tab.waveform.set_position(pos_s)
        self.restoration_tab.spectrogram.set_position(pos_s)
        self.preview_player.level_meter.set_levels(rms, peaks)
        self._show_reduction(playing)
        if not playing:
            self._ui_timer.stop()
            self.preview_player.level_meter.reset()

    def _show_reduction(self, playing: bool) -> None:
        tab = getattr(self, "dynamics_tab", None)
        if tab is None:
            return
        with self._pb_lock:
            live = self._playback.live if playing and self._playback.was_live else None
            values = live.meters.copy() if live is not None else None
        tab.set_reduction(None if values is None else
                          (values[0], values[1], values[2], 20.0 * float(np.log10(max(values[3], 1e-6)))))

    def _play_original_shortcut(self) -> None:
        self._on_bypass_toggled(False)
        self.preview_player.set_bypass_processed(False)
        self.play()

    def _on_model_selected(self, model_id: str) -> None:
        if model_id == self._selected_model_id:
            return
        self._selected_model_id = model_id
        self.config_manager.settings.last_selected_model = model_id
        self.config_manager.save()
        self._refresh_advanced_schema()
        preset_id = self._preset_for_model(model_id, self._selected_preset_id)
        if preset_id != self._selected_preset_id:
            self._selected_preset_id = preset_id
            self.restoration_tab.set_presets_list(self.preset_manager.list_all(), preset_id)
        self._apply_preset_resolution(self._selected_preset_id, trigger_render=False)
        self._schedule_preview_render()

    @staticmethod
    def _preset_for_model(model_id: str, current: str) -> str:
        """Studio Enhance va con su preset: los demás añaden DSP que degrada la voz
        reconstruida (medido con DNSMOS). Al salir de él se vuelve a Studio Voice."""
        if model_id == ENHANCE_MODEL_ID:
            return ENHANCE_PRESET_ID
        if current == ENHANCE_PRESET_ID:
            return "studio_voice"
        return current

    def _on_preset_selected(self, preset_id: str) -> None:
        self._selected_preset_id = preset_id
        self._apply_preset_resolution(preset_id)

    def _save_custom_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self.restoration_tab,
            tr("Guardar preset personalizado"),
            tr("Nombre del preset:"),
        )
        if not ok or not name.strip():
            return
        try:
            target = self.preset_manager.save_custom(
                name.strip(),
                intensity=self._intensity,
                params=self._advanced_values,
                model_id=self._selected_model_id,
            )
        except Exception as exc:
            self._show_error(tr("No se pudo guardar el preset: {0}").format(exc))
            return
        self._selected_preset_id = f"custom:{target.stem}"
        self.restoration_tab.set_presets_list(
            self.preset_manager.list_all(),
            self._selected_preset_id,
        )

    def _delete_custom_preset(self, preset_id: str) -> None:
        try:
            self.preset_manager.delete_custom(preset_id)
        except Exception as exc:
            self._show_error(tr("No se pudo eliminar el preset: {0}").format(exc))
            return
        presets = self.preset_manager.list_all()
        available_ids = {str(item.get("preset_id")) for item in presets}
        self._selected_preset_id = "studio_voice" if "studio_voice" in available_ids else (
            str(presets[0]["preset_id"]) if presets else ""
        )
        self.restoration_tab.set_presets_list(presets, self._selected_preset_id)
        if self._selected_preset_id:
            self._apply_preset_resolution(self._selected_preset_id)

    def _request_debounced_preview_render(self) -> None:
        """Renderiza solo el último estado tras una pausa breve en controles continuos."""
        if self._source_path is not None:
            # Detener cuanto antes cualquier render que haya quedado obsoleto.
            # La siguiente previsualización se lanzará cuando el usuario haga una pausa.
            self.job_manager.cancel_group("preview_render")
            self._preview_render_timer.start()

    def _on_intensity_changed(self, value: int) -> None:
        self._intensity = max(0, min(100, int(value)))
        # La etiqueta se actualiza en la UI al instante; el cálculo de audio
        # espera 300 ms sin cambios para no saturar CPU mientras se arrastra.
        self._request_debounced_preview_render()

    def _on_advanced_param_changed(self, key: str, value: Any) -> None:
        self._advanced_values[key] = value
        # Igual que Intensidad: agrupa los cambios rápidos y renderiza el último
        # valor solo cuando el usuario deja de ajustar los controles durante 300 ms.
        self._request_debounced_preview_render()

    def _on_advanced_reset(self) -> None:
        schema = self.model_registry.get_ui_schema_for_model(self._selected_model_id)
        schema += build_dsp_parameter_schema()
        self._advanced_values = {param.key: param.default for param in schema}
        self.restoration_tab.advanced_panel.set_values(self._advanced_values)
        self._request_debounced_preview_render()

    def _refresh_loudness_compensation(self) -> None:
        """Actualiza las ganancias A/B fuera del callback de audio en tiempo real."""
        with self._pb_lock:
            original = self._playback.samples_original
            processed = self._playback.samples_processed
            base = self._playback.live_base
            snapshot_a = self._playback.samples_a
            selection = self._playback.selection_frames
            loudness_match = self._playback.loudness_match

        if original is None or not loudness_match:
            gain_processed = 1.0
            gain_a = 1.0
        else:
            gain_processed = (
                calculate_loudness_compensation(original, base if base is not None else processed, selection)
                if processed is not None
                else 1.0
            )
            gain_a = (
                calculate_loudness_compensation(original, snapshot_a, selection)
                if snapshot_a is not None
                else 1.0
            )

        with self._pb_lock:
            # No publicar valores calculados para buffers/selecciones ya obsoletos.
            if (
                self._playback.samples_original is original
                and self._playback.samples_processed is processed
                and self._playback.samples_a is snapshot_a
                and self._playback.selection_frames == selection
                and self._playback.loudness_match == loudness_match
            ):
                self._playback.gain_comp_processed = gain_processed
                self._playback.gain_comp_a = gain_a

    def _on_selection_changed(self, start_s: float, end_s: float) -> None:
        with self._pb_lock:
            sample_rate = self._playback.sample_rate
            total = (
                self._playback.samples_original.shape[1]
                if self._playback.samples_original is not None
                else 0
            )
            first = max(0, min(total, int(round(start_s * sample_rate))))
            last = max(first + 1, min(total, int(round(end_s * sample_rate)))) if total else 0
            self._playback.selection_frames = (first, last) if last > first else None
        self._refresh_loudness_compensation()
        self.preview_player.set_selection_range(start_s, end_s)

    def _on_selection_cleared(self) -> None:
        with self._pb_lock:
            self._playback.selection_frames = None
        self._refresh_loudness_compensation()
        self.restoration_tab.waveform.set_selection(None, None)
        self.preview_player.set_selection_range(None, None)

    def _on_loop_toggled(self, checked: bool) -> None:
        with self._pb_lock:
            self._playback.loop = bool(checked)

    def _on_bypass_toggled(self, processed_on: bool) -> None:
        with self._pb_lock:
            if self._playback.bypass_processed != bool(processed_on):
                self._playback.pending_crossfade = True
            self._playback.bypass_processed = bool(processed_on)

    def _on_ab_changed(self, slot: str) -> None:
        normalized = "A" if str(slot).upper() == "A" else "B"
        with self._pb_lock:
            if self._playback.ab_slot != normalized:
                self._playback.pending_crossfade = True
            self._playback.ab_slot = normalized

    def _snapshot_current_to_a(self) -> None:
        with self._pb_lock:
            if self._playback.live_on and self._playback.live_base is not None and not self._strip_baked:
                from engine.dsp.channel_strip import apply_channel_strip
                from engine.dsp.safety_limiter import apply_safety_limiter

                buf = AudioBuffer(samples=self._playback.live_base, sample_rate=self._playback.sample_rate)
                self._playback.samples_a = apply_safety_limiter(apply_channel_strip(buf, self._strip)).samples.copy()
            elif self._playback.samples_processed is not None:
                self._playback.samples_a = self._playback.samples_processed.copy()
            elif self._playback.samples_original is not None:
                self._playback.samples_a = self._playback.samples_original.copy()
            else:
                return
            self._playback.pending_crossfade = True
        self._refresh_loudness_compensation()
        self.preview_player.set_processing_state(False, tr("Instantánea guardada en A"), 1.0)

    def _on_loudness_match_toggled(self, checked: bool) -> None:
        with self._pb_lock:
            self._playback.loudness_match = bool(checked)
        self._refresh_loudness_compensation()

    def _on_monitor_volume_changed(self, volume: float) -> None:
        # El control llega a 125 %: el callback recorta a ±0,999 como red de seguridad.
        safe_volume = max(0.0, min(MAX_MONITOR_VOLUME, float(volume)))
        with self._pb_lock:
            self._playback.monitor_volume = safe_volume
        self.config_manager.settings.preview_monitor_volume = safe_volume

    def _on_env_enabled_toggled(self, checked: bool) -> None:
        self._env_enabled = bool(checked)
        self._schedule_preview_render()

    def _on_env_selected(self, env_id: str) -> None:
        self._env_id = env_id
        self._load_environment_preset(env_id)

    def _on_acoustic_param_changed(self, key: str, value: Any) -> None:
        self._acoustic_params[key] = float(value)
        self._request_debounced_preview_render()

    def _on_load_local_ir(self, file_path: str) -> None:
        path = Path(file_path).expanduser()
        if not path.is_file():
            self._show_error(tr("No existe el archivo de respuesta impulsional: {0}").format(path))
            return
        self._ir_path = path
        self.environment_tab.set_ir_status(path.name)
        self._schedule_preview_render()

    def _on_clear_ir(self) -> None:
        self._ir_path = None
        _, _, builtin_ir = build_environment_ui_state(self._env_id, self.paths)
        self.environment_tab.set_ir_status(builtin_ir, builtin=True)
        self._schedule_preview_render()

    def _on_add_local_layer(self, file_path: str) -> None:
        path = Path(file_path).expanduser()
        if not path.is_file():
            self._show_error(tr("No existe el archivo de ambiente: {0}").format(path))
            return
        layer = {
            "layer_id": f"local_{uuid.uuid4().hex[:8]}",
            "name": path.stem,
            "filename": path.name,
            "file_path": str(path),
            "status": "Local disponible",
            "license_info": f"Archivo local del usuario: {path}",
            "enabled": True,
            "volume": 0.35,
            "pan": 0.0,
            "solo": False,
        }
        self._layers.append(layer)
        self.environment_tab.set_layers(self._layers)
        self._schedule_preview_render()

    def _on_replace_layer_file(self, layer_id: str, file_path: str) -> None:
        path = Path(file_path).expanduser()
        if not path.is_file():
            self._show_error(tr("No existe el archivo de ambiente: {0}").format(path))
            return
        for layer in self._layers:
            if layer.get("layer_id") == layer_id:
                layer["file_path"] = str(path)
                layer["filename"] = path.name
                layer["status"] = "Local disponible"
                layer["license_info"] = f"Archivo local del usuario: {path}"
                break
        self.environment_tab.set_layers(self._layers)
        self._schedule_preview_render()

    def _on_remove_layer(self, layer_id: str) -> None:
        self._layers = [layer for layer in self._layers if layer.get("layer_id") != layer_id]
        self.environment_tab.set_layers(self._layers)
        self._schedule_preview_render()

    def _on_layer_changed(self, layer_id: str, state: dict[str, Any]) -> None:
        # El widget ya refleja el cambio. No reconstruir todas las filas aquí:
        # hacerlo mientras se arrastra volumen/pan destruye el slider activo.
        for layer in self._layers:
            if layer.get("layer_id") == layer_id:
                layer.update(state)
                break
        self._request_debounced_preview_render()

    def _on_layer_solo_toggled(self, layer_id: str, checked: bool) -> None:
        for layer in self._layers:
            if layer.get("layer_id") == layer_id:
                layer["solo"] = bool(checked)
            elif checked:
                layer["solo"] = False
        # Actualiza solo los botones Solo; evita reconstruir sliders y widgets.
        self.environment_tab.set_layer_solo_states(self._layers)
        self._request_debounced_preview_render()

    def _on_master_ambience_vol(self, volume: float) -> None:
        self._master_ambience_vol = max(0.0, min(1.0, float(volume)))
        # Como el resto de controles continuos: renderizar al dejar de moverlo.
        self._request_debounced_preview_render()

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.paths, self.config_manager, parent=self.restoration_tab.window())
        dlg.exec()

    def open_model_manager(self) -> None:
        dlg = ModelManagerDialog(
            self.paths,
            self.model_registry.list_ui_summaries(),
            parent=self.restoration_tab.window(),
        )
        self._active_model_dlg = dlg
        dlg.download_requested.connect(self._start_model_download)
        dlg.cancel_download_requested.connect(lambda: self.job_manager.cancel_group("model_download"))
        dlg.delete_requested.connect(self._delete_model)
        dlg.refresh_requested.connect(lambda: dlg.populate(self.model_registry.list_ui_summaries()))
        dlg.finished.connect(lambda _result: setattr(self, "_active_model_dlg", None))
        dlg.exec()
        self._active_model_dlg = None
        self.restoration_tab.set_models_list(
            self.model_registry.list_ui_summaries(),
            self._selected_model_id,
        )

    def _start_model_download(self, model_id: str) -> None:
        def _download(ctx: JobContext) -> Any:
            return self.model_registry.manager.download_model(
                model_id,
                user_consented=True,
                progress_cb=lambda fraction, message: self._sig_model_dl_progress.emit(
                    True, message, fraction
                ),
                cancel_token=ctx.token,
            )

        self._sig_model_dl_progress.emit(True, tr("Preparando descarga de {0}...").format(model_id), 0.0)
        self.job_manager.submit(
            f"model_download:{model_id}",
            _download,
            group_key="model_download",
            resource_key=f"model:{model_id}",
            on_completed=lambda result: self._sig_model_dl_done.emit(result.model_id),
            on_failed=lambda exc: self._sig_load_failed.emit(str(exc)),
            on_cancelled=lambda: self._sig_model_dl_progress.emit(False, tr("Descarga cancelada"), 0.0),
        )

    def _on_model_dl_progress(self, busy: bool, message: str, fraction: float) -> None:
        if self._active_model_dlg is not None:
            self._active_model_dlg.set_download_progress(busy, message, fraction)

    def _on_model_dl_done(self, model_id: str) -> None:
        models = self.model_registry.list_ui_summaries()
        self.restoration_tab.set_models_list(models, self._selected_model_id)
        if self._active_model_dlg is not None:
            self._active_model_dlg.set_download_progress(False, tr("Modelo {0} listo").format(model_id), 1.0)
            self._active_model_dlg.populate(models)

    def _delete_model(self, model_id: str) -> None:
        try:
            adapter = self.model_registry.get_adapter(model_id)
            if adapter is not None:
                adapter.unload_model()
            self.model_registry.manager.delete_model(model_id)
            models = self.model_registry.list_ui_summaries()
            self.restoration_tab.set_models_list(models, self._selected_model_id)
            if self._active_model_dlg is not None:
                self._active_model_dlg.populate(models)
                self._active_model_dlg.set_download_progress(False, tr("Archivos de {0} eliminados").format(model_id), 0.0)
        except Exception as exc:
            self._sig_load_failed.emit(str(exc))

    def open_resource_manager(self) -> None:
        resources = self.ambience_manager.list_summaries()
        dlg = ResourceManagerDialog(
            self.paths,
            resources,
            parent=self.restoration_tab.window(),
        )
        self._active_resource_dlg = dlg
        dlg.download_resource_requested.connect(self._start_resource_download)
        dlg.cancel_download_requested.connect(lambda: self.job_manager.cancel_group("resource_download"))
        dlg.delete_resource_requested.connect(self._delete_resource)
        dlg.finished.connect(lambda _result: setattr(self, "_active_resource_dlg", None))
        dlg.exec()
        self._active_resource_dlg = None

    def _start_resource_download(self, resource_id: str) -> None:
        def _download(ctx: JobContext) -> Path:
            return self.ambience_manager.download_resource(
                resource_id,
                user_consented=True,
                progress_cb=lambda fraction, message: self._sig_resource_dl_progress.emit(
                    True, message, fraction
                ),
                cancel_token=ctx.token,
            )

        self._sig_resource_dl_progress.emit(True, tr("Preparando descarga de {0}...").format(resource_id), 0.0)
        self.job_manager.submit(
            f"resource_download:{resource_id}",
            _download,
            group_key="resource_download",
            resource_key=f"resource:{resource_id}",
            on_completed=lambda _path: self._sig_resource_dl_done.emit(resource_id),
            on_failed=lambda exc: self._sig_load_failed.emit(str(exc)),
            on_cancelled=lambda: self._sig_resource_dl_progress.emit(False, tr("Descarga cancelada"), 0.0),
        )

    def _on_resource_dl_progress(self, busy: bool, message: str, fraction: float) -> None:
        if self._active_resource_dlg is not None:
            self._active_resource_dlg.set_download_progress(busy, message, fraction)

    def _on_resource_dl_done(self, resource_id: str) -> None:
        resources = self.ambience_manager.list_summaries()
        if self._active_resource_dlg is not None:
            self._active_resource_dlg.set_download_progress(False, tr("Recurso {0} listo").format(resource_id), 1.0)
            self._active_resource_dlg.populate(resources)

    def _delete_resource(self, resource_id: str) -> None:
        try:
            self.ambience_manager.delete_resource(resource_id)
            if self._active_resource_dlg is not None:
                self._active_resource_dlg.populate(self.ambience_manager.list_summaries())
        except Exception as exc:
            self._sig_load_failed.emit(str(exc))

    def open_export_dialog(self) -> None:
        if self._source_path is None:
            QMessageBox.information(
                self.restoration_tab.window(),
                tr("Exportar audio"),
                tr("Carga primero una grabación de audio antes de exportar."),
            )
            return

        default_dir = Path(self.config_manager.settings.last_export_dir or self.paths.exports_dir)
        from engine.audio_io import can_encode_mp3

        dlg = ExportDialog(
            default_dir=default_dir,
            source_path=self._source_path,
            source_sample_rate=int(self._source_meta.get("sample_rate", 48000)),
            source_channels=int(self._source_meta.get("channels", 1)),
            ffmpeg_available=can_encode_mp3(self.paths, self.config_manager.settings),
            environment_active=self._env_enabled,
            parent=self.restoration_tab.window(),
        )
        if dlg.exec() != ExportDialog.DialogCode.Accepted or dlg.export_request is None:
            return

        request: ExportRequest = dlg.export_request
        self.config_manager.settings.last_export_dir = str(request.output_path.parent)
        self.config_manager.save()
        pipeline_state = self.export_pipeline_dict(include_environment=request.include_environment)
        apply_delivery_loudness(pipeline_state, request.loudness_target)
        with self._pb_lock:
            samples = self._playback.samples_original
            sample_rate = self._playback.sample_rate
        if samples is None:
            return
        source_path = self._source_path  # fijado ahora: el usuario puede abrir otro archivo mientras exporta
        report: dict[str, Any] = {}

        comment = self.zen_script.export_comment() if self.zen_script is not None else None
        self._sig_job_progress.emit(True, tr("Exportando {0}...").format(request.output_path.name), 0.0)
        self.job_manager.submit(
            f"export:{request.output_path.name}",
            lambda ctx: export_with_pipeline(
                samples,
                sample_rate,
                pipeline_state,
                request,
                self.paths,
                self.config_manager.settings,
                ctx,
                source_path=source_path,
                report=report,
                comment=comment,
            ),
            group_key="export_audio",
            resource_key="pipeline_compute",
            on_progress=lambda fraction, message: self._sig_job_progress.emit(True, message, fraction),
            on_completed=lambda path: self._sig_export_done.emit(str(path), str(report.get("summary") or "")),
            on_failed=lambda exc: self._sig_job_error.emit(
                exc.format_for_user() if isinstance(exc, ZenTralAudioError) else str(exc)
            ),
            on_cancelled=lambda: self._sig_job_progress.emit(False, tr("Exportación cancelada"), 0.0),
        )

    def _on_export_done(self, output_path: str, summary: str = "") -> None:
        path = Path(output_path)
        self._sig_job_progress.emit(False, tr("Exportado: {0}").format(path.name) + (f" · {summary}" if summary else ""), 1.0)
        box = QMessageBox(self.restoration_tab.window())
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(tr("Exportación terminada"))
        box.setText(tr("Se ha guardado «{0}».").format(path.name))
        if summary:
            box.setInformativeText(summary)
        reveal = box.addButton(tr("Mostrar en Finder") if sys.platform == "darwin" else tr("Mostrar en la carpeta"),
                               QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is reveal:
            from core.platform_utils import reveal_in_file_manager

            reveal_in_file_manager(path)

    def shutdown(self) -> None:
        self._strip_timer.stop()
        if self.zen_script is not None:
            self.zen_script.shutdown()
        self._preview_render_timer.stop()
        if hasattr(self, "_strip_bake_timer"):
            self._strip_bake_timer.stop()
        self._render_generation += 1  # lo que aún esté terminando ya no se aplica
        self.stop()
        self.job_manager.cancel_all()
        self.model_registry.unload_all()

    def _show_error(self, message: str) -> None:
        self.preview_player.set_error_state("Error")
        QMessageBox.warning(self.restoration_tab.window(), "ZenTralAudio", scrub(message))
