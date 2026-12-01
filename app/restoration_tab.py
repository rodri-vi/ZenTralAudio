"""Pestaña 1: Restauración IA, carga de audio, presets, intensidad y opciones avanzadas."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.spectrogram_widget import SpectrogramWidget
from app.theme import Palette, set_button_look
from app.waveform_widget import WaveformWidget
from app.widgets.diagnostics_bar import DiagnosticsBar
from app.widgets.dynamic_param_panel import DynamicParamPanel, UIParamDefinition
from core.i18n import tr
from engine.dsp.downmix import AUTO, MIX, channel_name
from models.public_names import scrub

_NOTE_MAX_CHARS = 210
_FIELD_WIDTH = 260


class RestorationTab(QWidget):
    """Centro principal de restauración de voz de ZenTralAudio."""

    open_file_requested = Signal(str)
    clear_audio_requested = Signal()
    mono_mode_selected = Signal(str)  # "" = estéreo; si no, de engine.dsp.downmix
    play_original_requested = Signal()
    model_selected = Signal(str)
    manage_models_requested = Signal()
    preset_selected = Signal(str)
    save_custom_preset_requested = Signal()
    delete_custom_preset_requested = Signal(str)
    intensity_changed = Signal(int)
    advanced_param_changed = Signal(str, object)
    advanced_reset_requested = Signal()
    match_reference_requested = Signal()
    match_clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Carpeta en la que se abre el selector (la última usada; la fija el controlador).
        self.browse_start_dir = ""
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 12)
        root.setSpacing(10)

        file_group = QFrame()
        file_group.setObjectName("PanelPrimary")
        file_layout = QVBoxLayout(file_group)
        file_layout.setContentsMargins(16, 12, 16, 14)
        file_layout.setSpacing(8)

        file_top = QHBoxLayout()
        file_top.setSpacing(6)
        self._open_btn = QPushButton(tr("Abrir audio…"))
        self._open_btn.setObjectName("PrimaryButton")
        self._open_btn.setToolTip(tr("Cargar archivo WAV, MP3, FLAC, M4A, AAC u otro compatible."))
        self._open_btn.clicked.connect(self._browse_file)

        self._play_orig_btn = QPushButton(tr("Escuchar original"))
        self._play_orig_btn.setEnabled(False)
        self._play_orig_btn.setToolTip(tr("Reproducir la grabación original sin procesamiento."))
        self._play_orig_btn.clicked.connect(self.play_original_requested.emit)

        self._clear_audio_btn = QPushButton(tr("Quitar audio"))
        self._clear_audio_btn.setObjectName("QuietButton")
        self._clear_audio_btn.setEnabled(False)
        self._clear_audio_btn.setToolTip(
            tr("Quita el audio de esta sesión de ZenTralAudio. No borra el archivo original del disco.")
        )
        self._clear_audio_btn.clicked.connect(self.clear_audio_requested.emit)

        self._mono_btn = QPushButton(tr("Pasar a mono"))
        self._mono_btn.setObjectName("TogglePill")
        self._mono_btn.setCheckable(True)
        self.refresh_mono_width()
        self._mono_menu = QMenu(self._mono_btn)
        self._mono_group = QActionGroup(self._mono_menu)
        self._mono_menu.aboutToShow.connect(self._fill_mono_menu)
        self._mono_btn.setMenu(self._mono_menu)
        self.set_mono(0, "", None)

        self._file_name_lbl = QLabel(tr("Ningún archivo cargado"))
        self._file_name_lbl.setObjectName("FileTitle")
        # Un nombre largo se recorta él en vez de empujar los botones.
        self._file_name_lbl.setMinimumWidth(120)
        self._file_name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self._view_mode_combo = QComboBox()
        self._view_mode_combo.addItem(tr("Forma de onda"), "waveform")
        self._view_mode_combo.addItem(tr("Espectrograma"), "spectrogram")
        self._view_mode_combo.addItem(tr("Vista dividida"), "split")
        # La vista inicial muestra solo la forma de onda para reservar espacio.
        self._view_mode_combo.setCurrentIndex(0)
        self._view_mode_combo.currentIndexChanged.connect(self._update_visualizer_mode)

        file_top.addWidget(self._file_name_lbl, stretch=1)
        file_top.addWidget(self._clear_audio_btn)
        file_top.addWidget(self._play_orig_btn)
        file_top.addWidget(self._mono_btn)
        file_top.addWidget(self._view_mode_combo)
        file_top.addWidget(self._open_btn)
        file_layout.addLayout(file_top)
        self._view_mode_combo.setAccessibleName(tr("Vista"))
        self._view_mode_combo.setToolTip(tr("Vista"))

        meta_row = QHBoxLayout()
        self._meta_duration = QLabel(tr("Duración: —"))
        self._meta_sr = QLabel(tr("Frecuencia: —"))
        self._meta_bits = QLabel(tr("Profundidad: —"))
        self._meta_channels = QLabel(tr("Canales: —"))
        for lbl in (self._meta_duration, self._meta_sr, self._meta_bits, self._meta_channels):
            lbl.setObjectName("SecondaryText")
            meta_row.addWidget(lbl)
            meta_row.addSpacing(16)
        meta_row.addStretch(1)
        file_layout.addLayout(meta_row)

        # Diagnóstico automático: nota de calidad, problemas y recomendación.
        self.diagnostics = DiagnosticsBar()
        file_layout.addWidget(self.diagnostics)

        self._vis_splitter = QSplitter(Qt.Orientation.Vertical)
        self.waveform = WaveformWidget()
        self.spectrogram = SpectrogramWidget()
        self.waveform.file_dropped.connect(self.open_file_requested.emit)
        self.spectrogram.file_dropped.connect(self.open_file_requested.emit)
        self._vis_splitter.addWidget(self.waveform)
        self._vis_splitter.addWidget(self.spectrogram)
        self._vis_splitter.setHandleWidth(8)
        self._vis_splitter.setStyleSheet(f"QSplitter::handle:hover {{ background: {Palette.BORDER}; }}")
        self._vis_splitter.setSizes([180, 110])
        file_layout.addWidget(self._vis_splitter, stretch=1)
        self._update_visualizer_mode()

        # Divisores arrastrables estilo DAW: entrada, controles principales y
        # opciones avanzadas pueden ocupar el espacio que el usuario necesite.
        self._workspace_splitter = QSplitter(Qt.Orientation.Vertical)
        self._workspace_splitter.setObjectName("RestorationWorkspaceSplitter")
        self._workspace_splitter.setHandleWidth(8)
        self._workspace_splitter.setStyleSheet(f"QSplitter::handle:hover {{ background: {Palette.BORDER}; }}")
        self._workspace_splitter.setChildrenCollapsible(False)
        self._workspace_splitter.addWidget(file_group)

        controls_frame = QFrame()
        controls_frame.setObjectName("PanelPrimary")
        controls_layout = QVBoxLayout(controls_frame)
        controls_layout.setContentsMargins(16, 12, 16, 12)
        controls_layout.setSpacing(8)

        model_row = QHBoxLayout()
        model_lbl = QLabel(tr("Modelo"))
        model_lbl.setFixedWidth(95)
        self._model_combo = QComboBox()
        self._model_combo.setToolTip(tr("Selecciona el modelo de inteligencia artificial para restaurar la voz."))
        self._model_combo.currentIndexChanged.connect(self._on_model_combo_changed)

        self._model_status_badge = QLabel(tr("No instalado"))
        self._model_status_badge.setObjectName("StatusBadgeWarn")

        self._manage_models_btn = QPushButton(tr("Gestionar modelos..."))
        self._manage_models_btn.setToolTip(tr("Ver estado, licencias, descargas e integridad de modelos IA."))
        self._manage_models_btn.clicked.connect(self.manage_models_requested.emit)

        self._manage_models_btn.setObjectName("QuietButton")
        self._model_combo.setFixedWidth(_FIELD_WIDTH)

        # Descripción breve del modelo, al lado: letra pequeña y como máximo dos líneas
        # (el texto completo queda en el tooltip), para no robar altura a la onda.
        self._note = ""
        self._model_note_lbl = QLabel("")
        self._model_note_lbl.setObjectName("ModelNoteText")
        self._model_note_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-size: 12px;")
        self._model_note_lbl.setWordWrap(True)
        self._model_note_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._model_note_lbl.setFixedHeight(32)
        model_row.setSpacing(10)
        model_row.addWidget(model_lbl)
        model_row.addWidget(self._model_combo)
        model_row.addWidget(self._model_status_badge)
        model_row.addWidget(self._model_note_lbl, stretch=1)
        model_row.addWidget(self._manage_models_btn)
        controls_layout.addLayout(model_row)

        preset_row = QHBoxLayout()
        preset_lbl = QLabel(tr("Preset"))
        preset_lbl.setFixedWidth(95)
        self._preset_combo = QComboBox()
        self._preset_combo.setToolTip(tr("Perfiles profesionales adaptados al modelo y módulos DSP activos."))
        self._preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)

        self._save_preset_btn = QPushButton(tr("Guardar preset..."))
        self._save_preset_btn.setToolTip(tr("Guarda la configuración actual como preset personalizado."))
        self._save_preset_btn.clicked.connect(self.save_custom_preset_requested.emit)

        self._del_preset_btn = QPushButton(tr("Eliminar"))
        self._del_preset_btn.setEnabled(False)
        self._del_preset_btn.setToolTip(tr("Elimina el preset personalizado seleccionado."))
        self._del_preset_btn.clicked.connect(self._on_delete_preset)

        for quiet in (self._save_preset_btn, self._del_preset_btn):
            quiet.setObjectName("QuietButton")
        self._preset_combo.setFixedWidth(_FIELD_WIDTH)
        preset_row.setSpacing(10)
        preset_row.addWidget(preset_lbl)
        preset_row.addWidget(self._preset_combo)
        preset_row.addWidget(self._save_preset_btn)
        preset_row.addWidget(self._del_preset_btn)
        preset_row.addStretch(1)
        controls_layout.addLayout(preset_row)

        self._preset_note_lbl = QLabel("")
        self._preset_note_lbl.setStyleSheet(f"color: {Palette.WARNING}; font-size: 12px;")
        self._preset_note_lbl.setWordWrap(True)
        self._preset_note_lbl.setVisible(False)
        controls_layout.addWidget(self._preset_note_lbl)

        match_row = QHBoxLayout()
        match_lbl = QLabel(tr("Igualar con"))
        match_lbl.setFixedWidth(95)
        self._match_name_lbl = QLabel(tr("Sin voz de referencia"))
        self._match_name_lbl.setObjectName("SecondaryText")
        self._match_name_lbl.setToolTip(
            tr("Ajusta el timbre, el volumen y (opcionalmente) la sala de esta voz para que suene como "
            "otra grabación: útil para que todos los invitados de un podcast suenen igual.")
        )
        self._match_pick_btn = QPushButton(tr("Elegir voz de referencia..."))
        self._match_pick_btn.clicked.connect(self.match_reference_requested.emit)
        self._match_clear_btn = QPushButton(tr("Quitar"))
        self._match_clear_btn.setEnabled(False)
        self._match_clear_btn.clicked.connect(self.match_clear_requested.emit)
        for quiet in (self._match_pick_btn, self._match_clear_btn):
            quiet.setObjectName("QuietButton")
        self._match_name_lbl.setFixedWidth(_FIELD_WIDTH)
        match_row.setSpacing(10)
        match_row.addWidget(match_lbl)
        match_row.addWidget(self._match_name_lbl)
        match_row.addWidget(self._match_pick_btn)
        match_row.addWidget(self._match_clear_btn)
        match_row.addStretch(1)
        controls_layout.addLayout(match_row)

        intensity_row = QHBoxLayout()
        int_lbl = QLabel(tr("Intensidad"))
        int_lbl.setFixedWidth(95)
        self._intensity_slider = QSlider(Qt.Orientation.Horizontal)
        self._intensity_slider.setRange(0, 100)
        self._intensity_slider.setValue(75)
        self._intensity_slider.setToolTip(
            tr("Control real (0% original a 100% procesamiento completo con mezcla alineada y parámetros del modelo).")
        )
        self._intensity_slider.valueChanged.connect(self._on_intensity_changed)

        self._intensity_val_lbl = QLabel("75 %")
        self._intensity_val_lbl.setFixedWidth(48)
        self._intensity_val_lbl.setStyleSheet(f"color: {Palette.ACCENT_PRIMARY}; font-weight: 700;")

        self._adv_toggle_btn = QPushButton(tr("Opciones avanzadas ▾"))
        self._adv_toggle_btn.setObjectName("SecondaryAccentButton")
        self._adv_toggle_btn.setCheckable(True)
        self._adv_toggle_btn.setFixedHeight(32)  # la flecha puede salir de otra fuente más alta
        self._adv_toggle_btn.setChecked(False)
        self._adv_toggle_btn.setToolTip(tr("Despliega los parámetros reales del modelo IA y módulos DSP."))
        self._adv_toggle_btn.toggled.connect(self._on_advanced_toggled)

        intensity_row.setSpacing(10)
        intensity_row.addWidget(int_lbl)
        intensity_row.addWidget(self._intensity_slider, stretch=1)
        intensity_row.addWidget(self._intensity_val_lbl)
        intensity_row.addSpacing(12)
        intensity_row.addWidget(self._adv_toggle_btn)
        controls_layout.addLayout(intensity_row)

        self._controls_frame = controls_frame
        self._workspace_splitter.addWidget(controls_frame)

        self.advanced_panel = DynamicParamPanel()
        self.advanced_panel.setVisible(False)
        self.advanced_panel.setMinimumHeight(0)
        self.advanced_panel.parameter_changed.connect(self.advanced_param_changed.emit)
        self.advanced_panel.reset_requested.connect(self.advanced_reset_requested.emit)
        self._workspace_splitter.addWidget(self.advanced_panel)
        # La forma de onda absorbe todo el espacio libre; los controles ocupan solo
        # su altura natural y las opciones avanzadas lo que se les asigne al abrirlas.
        self._workspace_splitter.setStretchFactor(0, 1)
        self._workspace_splitter.setStretchFactor(1, 0)
        self._workspace_splitter.setStretchFactor(2, 0)
        root.addWidget(self._workspace_splitter, stretch=1)

    def _fit_controls_height(self) -> int:
        """Fija el panel de controles a su altura natural para el ancho actual."""
        frame = self._controls_frame
        layout = frame.layout()
        width = max(1, frame.width() if frame.width() > 50 else self.width() - 24)
        height = layout.heightForWidth(width) if layout.hasHeightForWidth() else -1
        if height <= 0:
            height = layout.sizeHint().height()
        frame.setFixedHeight(height)
        return height

    @staticmethod
    def _two_line_note(note: str) -> str:
        """Acorta descripciones largas (~2 líneas); el texto completo va en el tooltip."""
        text = " ".join(str(note or "").split())
        if len(text) <= _NOTE_MAX_CHARS:
            return text
        cut = text[:_NOTE_MAX_CHARS].rsplit(" ", 1)[0]
        return cut.rstrip(" ,.;:") + "…"

    def _fit_note(self) -> None:
        """La descripción del modelo, en las dos líneas que caben a su lado."""
        lbl, text = self._model_note_lbl, self._note
        width, line = lbl.width(), lbl.fontMetrics().lineSpacing()
        flags = int(Qt.TextFlag.TextWordWrap)

        def fits(t: str) -> bool:
            return lbl.fontMetrics().boundingRect(0, 0, max(1, width), 1000, flags, t).height() <= 2 * line + 2

        shown = text
        while shown and width > 60 and not fits(shown):
            shown = shown.rstrip("…").rsplit(" ", 1)[0].rstrip(" ,.;:") + "…" if " " in shown else ""
        lbl.setText(shown)

    def _apply_workspace_sizes(self) -> None:
        """Reparte la altura: controles fijos, avanzadas ~45 % si están abiertas y la
        forma de onda con todo lo demás (se reduce al abrir las avanzadas)."""
        controls = self._fit_controls_height()
        total = self._workspace_splitter.height()
        if total <= controls:
            total = max(self.height() - 20, controls + 300)
        free = max(0, total - controls - 2 * self._workspace_splitter.handleWidth())
        if self.advanced_panel.isVisible():
            advanced = max(240, int(free * 0.45))
            self._workspace_splitter.setSizes([max(160, free - advanced), controls, advanced])
        else:
            self._workspace_splitter.setSizes([free, controls, 0])

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        self._fit_note()
        self._fit_controls_height()

    def showEvent(self, event) -> None:  # noqa: ANN001
        super().showEvent(event)
        self._apply_workspace_sizes()

    def set_models_list(self, models: list[dict[str, Any]], selected_id: str | None = None) -> None:
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for m in models:
            self._model_combo.addItem(m["display_name"], m)
        if selected_id:
            for idx in range(self._model_combo.count()):
                data = self._model_combo.itemData(idx)
                if isinstance(data, dict) and data.get("model_id") == selected_id:
                    self._model_combo.setCurrentIndex(idx)
                    break
        self._model_combo.blockSignals(False)
        self._refresh_current_model_badge()

    def set_presets_list(self, presets: list[dict[str, Any]], selected_id: str | None = None) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        for p in presets:
            label = tr("{0} (Personalizado)").format(p["name"]) if p.get("is_custom") else p["name"]
            self._preset_combo.addItem(label, p)
        if selected_id:
            for idx in range(self._preset_combo.count()):
                data = self._preset_combo.itemData(idx)
                if isinstance(data, dict) and data.get("preset_id") == selected_id:
                    self._preset_combo.setCurrentIndex(idx)
                    break
        self._preset_combo.blockSignals(False)
        self._update_delete_preset_state()

    def set_match_reference(self, name: str | None, detail: str = "") -> None:
        if name:
            self._match_name_lbl.setText(f"{name}  ·  {detail}" if detail else name)
        else:
            self._match_name_lbl.setText(tr("Sin voz de referencia"))
        self._match_clear_btn.setEnabled(bool(name))

    def set_preset_notes(self, notes: list[str]) -> None:
        text = scrub(" | ".join(notes).strip())
        self._preset_note_lbl.setText(text)
        self._preset_note_lbl.setVisible(bool(text))
        self._fit_controls_height()

    def set_metadata(
        self,
        *,
        filename: str,
        duration_s: float,
        sample_rate: int,
        bit_depth: int | None,
        channels: int,
        mono_from: str | None = None,
    ) -> None:
        self._file_name_lbl.setText(filename)
        self._file_name_lbl.setProperty("userText", True)
        self._meta_duration.setText(tr("Duración: {0:.2f} s").format(duration_s))
        self._meta_sr.setText(tr("Frecuencia: {0} Hz").format(sample_rate))
        self._meta_bits.setText(tr("Profundidad: {0} bits").format(bit_depth) if bit_depth else tr("Profundidad: Comprimido/N/D"))
        ch_text = tr("Mono (1)") if channels == 1 else tr("Estéreo ({0})").format(channels) if channels == 2 else f"{channels} ch"
        if mono_from:
            ch_text = tr("Mono ({0})").format(mono_from)
        self._meta_channels.setText(tr("Canales: {0}").format(ch_text))
        self._play_orig_btn.setEnabled(True)
        self._clear_audio_btn.setEnabled(True)
        self._set_open_primary(False)

    def refresh_mono_width(self) -> None:
        self._mono_btn.setMinimumWidth(self._mono_btn.fontMetrics().horizontalAdvance(tr("Mono auto: izquierdo")) + 56)

    def set_mono(self, channels: int, mode: str, source: str | None) -> None:
        """Botón de estéreo a mono. ``channels``: los de la grabación; ``mode``: lo elegido; ``source``: lo que suena."""
        available = channels > 1
        self._mono_state = (channels, mode)
        self._mono_btn.setEnabled(available)
        self._mono_btn.setChecked(bool(mode))
        short = channel_name(source, channels, short=True) if source else ""
        self._mono_btn.setText((tr("Mono auto: {0}").format(short) if mode == AUTO else tr("Mono: {0}").format(short)) if mode else tr("Pasar a mono"))
        if mode:
            tip = (tr("La grabación entra en mono ({0}): todo lo demás trabaja sobre él. Pulsa para elegir otro "
                      "canal o volver al estéreo.").format(channel_name(source or MIX, channels)))
        elif available:
            tip = (tr("Pasa la grabación a mono al principio de todo: antes de editar, restaurar, dinámica y ambientes. "
                   "Puedes juntar los canales, quedarte con uno o dejar que se elija el mejor. El archivo no cambia."))
        else:
            tip = tr("Solo para grabaciones en estéreo.")
        self._mono_btn.setToolTip(tip)

    def _fill_mono_menu(self) -> None:
        channels, mode = self._mono_state
        self._mono_menu.clear()
        if channels < 2:
            return
        if channels == 2:
            modes = [(tr("Estéreo (como está en el archivo)"), ""), (tr("Mono automático (lo mejor)"), AUTO),
                     (tr("Mono: L+R (los dos canales)"), MIX), (tr("Mono: canal izquierdo (L)"), "ch0"),
                     (tr("Mono: canal derecho (R)"), "ch1")]
        else:
            modes = [(tr("Como está en el archivo ({0} canales)").format(channels), ""), (tr("Mono automático (lo mejor)"), AUTO),
                     (tr("Mono: todos los canales"), MIX), *((tr("Mono: canal {0}").format(c + 1), f"ch{c}") for c in range(channels))]
        for text, value in modes:
            action = self._mono_menu.addAction(text)
            action.setCheckable(True)
            action.setData(value)
            action.setChecked(value == mode)
            self._mono_group.addAction(action)
            action.triggered.connect(lambda _on=False, v=value: self.mono_mode_selected.emit(v))
            if not value:
                self._mono_menu.addSeparator()

    def set_audio_cleared(self) -> None:
        """Restablece etiquetas y botones cuando se quita el audio de la sesión."""
        self.diagnostics.clear()
        self._file_name_lbl.setText(tr("Ningún archivo cargado"))
        self._file_name_lbl.setProperty("userText", False)
        self._meta_duration.setText(tr("Duración: —"))
        self._meta_sr.setText(tr("Frecuencia: —"))
        self._meta_bits.setText(tr("Profundidad: —"))
        self._meta_channels.setText(tr("Canales: —"))
        self.set_mono(0, "", None)
        self._play_orig_btn.setEnabled(False)
        self._clear_audio_btn.setEnabled(False)
        self._set_open_primary(True)

    def _set_open_primary(self, primary: bool) -> None:
        """Abrir un audio es lo principal solo mientras no hay ninguno."""
        set_button_look(self._open_btn, "PrimaryButton" if primary else "")

    def set_intensity(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self._intensity_slider.blockSignals(True)
        self._intensity_slider.setValue(clamped)
        self._intensity_slider.blockSignals(False)
        self._intensity_val_lbl.setText(f"{clamped} %")

    def set_advanced_schema(self, definitions: list[UIParamDefinition], values: dict[str, Any]) -> None:
        self.advanced_panel.set_schema(definitions, values)

    def _browse_file(self) -> None:
        from core.validation import SUPPORTED_INPUT_EXTENSIONS

        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_INPUT_EXTENSIONS))
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Abrir grabación de audio"),
            self.browse_start_dir,
            tr("Archivos de audio ({0});;Todos (*)").format(patterns),
        )
        if file_path:
            self.open_file_requested.emit(file_path)

    def browse_for_file(self) -> None:
        """Abre el selector de archivos (lo usan el botón y el menú Archivo > Abrir)."""
        self._browse_file()

    def _update_visualizer_mode(self) -> None:
        mode = self._view_mode_combo.currentData()
        self.waveform.setVisible(mode in ("waveform", "split"))
        self.spectrogram.setVisible(mode in ("spectrogram", "split"))

    def _on_model_combo_changed(self) -> None:
        data = self._model_combo.currentData()
        self._refresh_current_model_badge()
        if isinstance(data, dict):
            self.model_selected.emit(str(data["model_id"]))

    def _refresh_current_model_badge(self) -> None:
        data = self._model_combo.currentData()
        if not isinstance(data, dict):
            return
        status = str(data.get("status_label", tr("No instalado")))
        status_code = str(data.get("status_code", "not_installed"))
        note = str(data.get("note", ""))

        self._model_status_badge.setText(status)
        if status_code in ("installed", "available"):
            self._model_status_badge.setObjectName("StatusBadgeOk")
        elif status_code in ("downloading", "preparing"):
            self._model_status_badge.setObjectName("StatusBadgeInfo")
        elif status_code in ("error", "incompatible"):
            self._model_status_badge.setObjectName("StatusBadgeError")
        else:
            self._model_status_badge.setObjectName("StatusBadgeWarn")
        self._model_status_badge.style().unpolish(self._model_status_badge)
        self._model_status_badge.style().polish(self._model_status_badge)
        self._note = self._two_line_note(note)
        self._fit_note()
        self._model_note_lbl.setToolTip(note)
        self._fit_controls_height()

    def _on_preset_combo_changed(self) -> None:
        self._update_delete_preset_state()
        data = self._preset_combo.currentData()
        if isinstance(data, dict):
            self.preset_selected.emit(str(data["preset_id"]))

    def _update_delete_preset_state(self) -> None:
        data = self._preset_combo.currentData()
        self._del_preset_btn.setEnabled(bool(isinstance(data, dict) and data.get("is_custom")))

    def _on_delete_preset(self) -> None:
        data = self._preset_combo.currentData()
        if isinstance(data, dict) and data.get("is_custom"):
            self.delete_custom_preset_requested.emit(str(data["preset_id"]))

    def _on_intensity_changed(self, value: int) -> None:
        self._intensity_val_lbl.setText(f"{value} %")
        self.intensity_changed.emit(value)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.advanced_panel.setVisible(checked)
        self.advanced_panel.setMinimumHeight(240 if checked else 0)
        self._apply_workspace_sizes()
        self._adv_toggle_btn.setText(tr("Opciones avanzadas ▴") if checked else tr("Opciones avanzadas ▾"))
