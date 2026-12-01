"""Pestaña 2: Ambientes Acústicos, simulación IR/algorítmica y mezclador multicapa."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSlider,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from app.widgets.ambience_layer_widget import AmbienceLayerWidget
from app.widgets.knob import KnobControl
from app.widgets.reverb_panel import KnobSection, ReverbPanel
from core.i18n import tr

BUILTIN_ENVIRONMENT_NAMES: list[tuple[str, str]] = [
    ("estudio", tr("Estudio de grabación")),
    ("habitacion", tr("Habitación")),
    ("oficina", tr("Oficina")),
    ("pasillo", tr("Pasillo")),
    ("wc_bano", tr("WC o baño")),
    ("restaurante", tr("Restaurante")),
    ("cafeteria", tr("Cafetería")),
    ("iglesia", tr("Iglesia")),
    ("estacion", tr("Estación")),
    ("calle", tr("Calle")),
    ("exterior_urbano", tr("Exterior urbano")),
    ("bosque", tr("Bosque")),
    ("playa", tr("Playa")),
    ("montana", tr("Montaña")),
]


class EnvironmentTab(QWidget):
    """Configuración acústica del espacio y mezclador de capas sonoras ambientales."""

    environment_enabled_toggled = Signal(bool)
    environment_selected = Signal(str)
    acoustic_param_changed = Signal(str, object)
    load_local_ir_requested = Signal(str)
    clear_ir_requested = Signal()
    layer_changed = Signal(str, dict)
    layer_solo_toggled = Signal(str, bool)
    add_local_layer_requested = Signal(str)
    replace_layer_file_requested = Signal(str, str)
    remove_layer_requested = Signal(str)
    master_ambience_volume_changed = Signal(float)
    manage_resources_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layer_widgets: dict[str, AmbienceLayerWidget] = {}
        self._acoustic_sliders: dict[str, tuple[QAbstractSlider, QLabel, str, float]] = {}
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 12)
        root.setSpacing(10)

        top_group = QFrame()
        top_group.setObjectName("PanelPrimary")
        top_layout = QHBoxLayout(top_group)
        top_layout.setContentsMargins(16, 10, 16, 10)

        self._enable_env_chk = QCheckBox(tr("Simular un ambiente"))
        self._enable_env_chk.setChecked(False)
        self._enable_env_chk.setStyleSheet("font-size: 14px; font-weight: 600;")
        self._enable_env_chk.toggled.connect(self.environment_enabled_toggled.emit)

        self._env_combo = QComboBox()
        for env_id, env_name in BUILTIN_ENVIRONMENT_NAMES:
            self._env_combo.addItem(env_name, env_id)
        self._env_combo.currentIndexChanged.connect(
            lambda: self.environment_selected.emit(str(self._env_combo.currentData()))
        )
        self._env_combo.currentIndexChanged.connect(lambda: self._refresh_description())

        self._resources_btn = QPushButton(tr("Recursos de ambientes…"))
        self._resources_btn.setObjectName("QuietButton")
        self._resources_btn.setToolTip(tr("Descargar bajo consentimiento o gestionar archivos de ambiente e IRs."))
        self._resources_btn.clicked.connect(self.manage_resources_requested.emit)

        top_layout.addWidget(self._enable_env_chk)
        top_layout.addSpacing(24)
        top_layout.addWidget(QLabel(tr("Ambiente")))
        self._env_combo.setMinimumWidth(260)
        top_layout.addWidget(self._env_combo)
        top_layout.addStretch(1)
        top_layout.addWidget(self._resources_btn)
        # Separador horizontal entre cabecera y espacio de trabajo acústico.
        self._workspace_splitter = QSplitter(Qt.Orientation.Vertical)
        self._workspace_splitter.setObjectName("EnvironmentWorkspaceSplitter")
        self._workspace_splitter.setHandleWidth(8)
        self._workspace_splitter.setStyleSheet(
            f"QSplitter::handle:hover {{ background: {Palette.BORDER}; }}"
        )
        self._workspace_splitter.setChildrenCollapsible(False)
        self._workspace_splitter.addWidget(top_group)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self._panels_splitter = splitter
        splitter.setObjectName("AcousticMixerSplitter")
        splitter.setHandleWidth(8)
        splitter.setStyleSheet(
            f"QSplitter::handle:hover {{ background: {Palette.BORDER}; }}"
        )
        splitter.setChildrenCollapsible(False)

        # Panel de sala con perillas (estilo reverb de estudio)
        self.reverb_panel = ReverbPanel(self._on_knob_changed)
        self._ir_status_lbl = QLabel("")
        self._ir_status_lbl.setObjectName("SecondaryText")
        self._load_ir_btn = QPushButton(tr("Cargar IR local..."))
        self._load_ir_btn.setToolTip(tr("Cargar una respuesta impulsional WAV/FLAC real para convolución."))
        self._load_ir_btn.clicked.connect(self._browse_ir_file)
        self._clear_ir_btn = QPushButton(tr("Quitar IR local"))
        self._clear_ir_btn.setEnabled(False)
        self._clear_ir_btn.clicked.connect(self.clear_ir_requested.emit)
        self.reverb_panel.header.addWidget(self._ir_status_lbl)
        self.reverb_panel.header.addSpacing(8)
        self.reverb_panel.header.addWidget(self._load_ir_btn)
        self.reverb_panel.header.addWidget(self._clear_ir_btn)
        for key, (control, unit, scale) in self.reverb_panel.controls.items():
            self._acoustic_sliders[key] = (control.knob, control.value_label, unit, scale)
        self._ir_name: str | None = None
        self._ir_builtin = False
        # Con la ventana baja, las perillas se desplazan en lugar de aplastarse.
        self.reverb_panel.setMinimumHeight(max(280, self.reverb_panel.sizeHint().height()))
        reverb_scroll = QScrollArea()
        reverb_scroll.setWidgetResizable(True)
        reverb_scroll.setFrameShape(QFrame.Shape.NoFrame)
        reverb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        reverb_scroll.setWidget(self.reverb_panel)
        reverb_scroll.setMinimumHeight(150)
        splitter.addWidget(reverb_scroll)

        mixer_group = QGroupBox(tr("Capas de ambiente"))
        mix_layout = QVBoxLayout(mixer_group)
        mix_layout.setSpacing(8)

        mixer_body = QHBoxLayout()
        mixer_body.setSpacing(12)
        master_section = KnobSection("", Palette.ACCENT_PRIMARY)
        self._master_vol_control = KnobControl(
            tr("Level"), minimum=0, maximum=150, value=60, formatter=lambda v: f"{v} %",
            accent=Palette.ACCENT_PRIMARY, diameter=54,
            tooltip=tr("Volumen general de todas las capas de ambiente."),
        )
        self._master_vol_slider = self._master_vol_control.knob
        self._master_vol_lbl = self._master_vol_control.value_label
        self._master_vol_slider.valueChanged.connect(self._on_master_vol_changed)
        self._add_layer_btn = QPushButton(tr("+ Añadir capa..."))
        self._add_layer_btn.setObjectName("SecondaryAccentButton")
        self._add_layer_btn.setToolTip(tr("Añade una grabación ambiental local WAV/FLAC/MP3 como capa."))
        self._add_layer_btn.clicked.connect(self._browse_add_layer)
        master_section.grid.addWidget(self._master_vol_control, 0, 0)
        master_section.grid.addWidget(self._add_layer_btn, 1, 0)
        master_section.setFixedWidth(170)
        mixer_body.addWidget(master_section)
        mix_layout.addLayout(mixer_body, stretch=1)

        self._layers_scroll = QScrollArea()
        self._layers_scroll.setWidgetResizable(True)
        self._layers_container = QWidget()
        self._layers_layout = QVBoxLayout(self._layers_container)
        self._layers_layout.setContentsMargins(0, 0, 4, 0)
        self._layers_layout.setSpacing(8)
        self._layers_layout.addStretch(1)
        self._layers_scroll.setWidget(self._layers_container)
        mixer_body.addWidget(self._layers_scroll, stretch=1)

        mixer_group.setMinimumHeight(210)
        splitter.addWidget(mixer_group)
        splitter.setSizes([self.reverb_panel.minimumHeight() + 4, 260])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self._workspace_splitter.addWidget(splitter)
        self._workspace_splitter.setStretchFactor(0, 0)
        self._workspace_splitter.setStretchFactor(1, 1)
        self._workspace_splitter.setSizes([54, 700])
        root.addWidget(self._workspace_splitter, stretch=1)
        self.set_ir_status(None)

    def set_layers(self, layers: list[dict[str, Any]]) -> None:
        while self._layers_layout.count():
            item = self._layers_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()  # sin esto, el widget viejo se ve a través de los paneles translúcidos
                w.deleteLater()
        self._layer_widgets.clear()

        if not layers:
            empty = QLabel(tr("Este ambiente no tiene capas activas. Puedes añadir grabaciones locales o descargar recursos verificados."))
            empty.setObjectName("SecondaryText")
            empty.setWordWrap(True)
            self._layers_layout.addWidget(empty)
        else:
            for layer_data in layers:
                widget = AmbienceLayerWidget(layer_data)
                widget.layer_changed.connect(self.layer_changed.emit)
                widget.solo_toggled.connect(self.layer_solo_toggled.emit)
                widget.replace_requested.connect(self._browse_replace_layer)
                widget.remove_requested.connect(self.remove_layer_requested.emit)
                self._layers_layout.addWidget(widget)
                self._layer_widgets[widget.layer_id] = widget

        self._layers_layout.addStretch(1)

    def set_layer_solo_states(self, layers: list[dict[str, Any]]) -> None:
        """Actualiza los botones Solo sin reconstruir los widgets de cada capa."""
        for layer in layers:
            layer_id = str(layer.get("layer_id", ""))
            widget = self._layer_widgets.get(layer_id)
            if widget is not None:
                widget.set_solo_checked(bool(layer.get("solo", False)))

    def set_ir_status(self, ir_name: str | None, *, builtin: bool = False) -> None:
        """``builtin``: IR real de serie del ambiente (no se quita; la cola sigue los controles)."""
        self._ir_name = ir_name
        self._ir_builtin = builtin and bool(ir_name)
        if ir_name and not builtin:
            self._ir_status_lbl.setText(tr("IR local: {0}").format(ir_name))
            self._ir_status_lbl.setStyleSheet(f"color: {Palette.ACCENT_PRIMARY}; font-weight: 600;")
            self._clear_ir_btn.setEnabled(True)
        else:
            self._ir_status_lbl.setText(tr("Sala real de serie") if ir_name else tr("Sala simulada"))
            self._ir_status_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY};")
            self._clear_ir_btn.setEnabled(False)
        self._refresh_description()

    def _refresh_description(self) -> None:
        env_id = str(self._env_combo.currentData())
        env_name = self._env_combo.currentText()
        if self._ir_name and not self._ir_builtin:
            room = (tr("Convolución con tu IR «{0}», tal cual. Las perillas de mezcla, niveles, imagen y distancia "
                       "siguen activas.").format(self._ir_name))
        elif self._ir_name:
            room = (tr("Primeras reflexiones de una sala real medida ({0}) + cola ajustable con Decay, Size y HF "
                       "Damping.").format(self._ir_name))
        else:
            room = tr("Sala simulada por el motor: todas las perillas modelan el espacio.")
        self.reverb_panel.set_description(env_name, env_id, room)

    def set_environment(self, enabled: bool, env_id: str, master_volume: float) -> None:
        """Muestra un estado sin avisar de cambios (proyecto abierto o valores de serie)."""
        for widget, apply in (
            (self._enable_env_chk, lambda: self._enable_env_chk.setChecked(enabled)),
            (self._env_combo, lambda: self._env_combo.setCurrentIndex(max(0, self._env_combo.findData(env_id)))),
            (self._master_vol_slider, lambda: self._master_vol_slider.setValue(int(round(master_volume * 100)))),
        ):
            widget.blockSignals(True)
            apply()
            widget.blockSignals(False)
        self._master_vol_lbl.setText(f"{int(round(master_volume * 100))} %")
        self._refresh_description()

    def set_acoustic_values(self, values: dict[str, float]) -> None:
        self._syncing = True
        try:
            for key, (slider, _lbl, _unit, scale) in self._acoustic_sliders.items():
                if key not in values:
                    continue
                iv = int(round(float(values[key]) / scale))
                iv = max(slider.minimum(), min(slider.maximum(), iv))
                slider.setValue(iv)
        finally:
            self._syncing = False

    def _on_knob_changed(self, key: str, iv: int) -> None:
        if self._syncing:
            return
        _knob, _lbl, _unit, scale = self._acoustic_sliders[key]
        self.acoustic_param_changed.emit(key, round(iv * scale, 4))

    def _on_master_vol_changed(self, value: int) -> None:
        self.master_ambience_volume_changed.emit(value / 100.0)

    def _browse_ir_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Seleccionar Respuesta Impulsional (IR)"),
            "",
            tr("Audio IR (*.wav *.flac);;Todos (*.*)"),
        )
        if path:
            self.load_local_ir_requested.emit(path)

    def _browse_add_layer(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Añadir capa de ambiente local"),
            "",
            tr("Archivos de audio (*.wav *.flac *.mp3 *.ogg *.m4a);;Todos (*.*)"),
        )
        if path:
            self.add_local_layer_requested.emit(path)

    def _browse_replace_layer(self, layer_id: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Asignar archivo de audio a la capa"),
            "",
            tr("Archivos de audio (*.wav *.flac *.mp3 *.ogg *.m4a);;Todos (*.*)"),
        )
        if path:
            self.replace_layer_file_requested.emit(layer_id, path)

    @staticmethod
    def _format_acoustic_value(iv: int, scale: float, unit: str) -> str:
        val = iv * scale
        if scale < 1.0:
            return f"{val:.2f} {unit}"
        return f"{int(round(val))} {unit}"
