"""Control de canal individual para una capa de sonido ambiental."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from app.widgets.knob import KnobControl
from core.i18n import show, tr


class AmbienceLayerWidget(QFrame):
    """Fila de mezclador para activar, ajustar volumen, pan, solo y archivo de una capa."""

    layer_changed = Signal(str, dict)  # (layer_id, {"enabled", "volume", "pan", "solo"})
    solo_toggled = Signal(str, bool)
    replace_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, layer_data: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelSecondary")
        self.layer_id = str(layer_data["layer_id"])
        self._syncing = False

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 6, 12, 6)
        root.setSpacing(10)

        info = QVBoxLayout()
        info.setSpacing(2)
        self._enable_chk = QCheckBox(show(str(layer_data.get("name", self.layer_id))))
        self._enable_chk.setChecked(bool(layer_data.get("enabled", True)))
        self._enable_chk.setStyleSheet("font-weight: 600;")
        self._enable_chk.toggled.connect(self._emit_state)

        self._file_lbl = QLabel(self._format_file_label(layer_data))
        self._file_lbl.setObjectName("SecondaryText")
        self._file_lbl.setToolTip(show(str(layer_data.get("license_info", "Sin información de archivo."))))
        info.addWidget(self._enable_chk)
        info.addWidget(self._file_lbl)
        root.addLayout(info, stretch=1)

        self._vol_control = KnobControl(
            "VOL", minimum=0, maximum=150, value=int(round(float(layer_data.get("volume", 0.35)) * 100)),
            formatter=lambda v: f"{v} %", accent=Palette.ACCENT_PRIMARY, diameter=40,
            tooltip=tr("Nivel relativo de mezcla de la capa ambiental (0 a 150 %)."),
        )
        self._vol_slider = self._vol_control.knob
        self._vol_val_lbl = self._vol_control.value_label
        self._vol_slider.valueChanged.connect(self._on_vol_changed)

        self._pan_control = KnobControl(
            "PAN", minimum=-100, maximum=100, value=int(round(float(layer_data.get("pan", 0.0)) * 100)),
            formatter=self._format_pan, accent=Palette.ACCENT_SECONDARY, diameter=40, bipolar=True,
            tooltip=tr("Posición estéreo izquierda (-100) a derecha (+100). Doble clic: centro."),
        )
        self._pan_slider = self._pan_control.knob
        self._pan_val_lbl = self._pan_control.value_label
        self._pan_slider.valueChanged.connect(self._on_pan_changed)
        for control in (self._vol_control, self._pan_control):
            control.title.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-size: 10px;")
            control.value_label.setStyleSheet("font-size: 11px;")
            root.addWidget(control)

        self._solo_btn = QPushButton("S")
        self._solo_btn.setObjectName("SoloButton")
        self._solo_btn.setCheckable(True)
        self._solo_btn.setFixedSize(34, 30)
        self._solo_btn.setStyleSheet("padding: 0px; font-weight: 700;")
        self._solo_btn.setChecked(bool(layer_data.get("solo", False)))
        self._solo_btn.setToolTip(tr("Escuchar esta capa ambiental en Solo."))
        self._solo_btn.toggled.connect(self._on_solo)

        self._replace_btn = QPushButton(tr("Archivo..."))
        self._replace_btn.setToolTip(tr("Asignar o sustituir con un archivo WAV/FLAC/MP3 local."))
        self._replace_btn.clicked.connect(lambda: self.replace_requested.emit(self.layer_id))

        self._remove_btn = QPushButton(tr("Quitar"))
        self._remove_btn.setObjectName("DangerButton")
        self._remove_btn.setToolTip(tr("Eliminar esta capa del mezclador actual."))
        self._remove_btn.clicked.connect(lambda: self.remove_requested.emit(self.layer_id))

        root.addSpacing(6)
        root.addWidget(self._solo_btn)
        root.addWidget(self._replace_btn)
        root.addWidget(self._remove_btn)

    def update_file_info(self, layer_data: dict[str, Any]) -> None:
        self._file_lbl.setText(self._format_file_label(layer_data))
        self._file_lbl.setToolTip(show(str(layer_data.get("license_info", ""))))

    def _on_vol_changed(self, value: int) -> None:
        self._emit_state()

    def _on_pan_changed(self, value: int) -> None:
        self._emit_state()

    def _on_solo(self, checked: bool) -> None:
        if not self._syncing:
            # The controller applies exclusive Solo state to all layer widgets.
            # Emitting a second generic state event here caused duplicate renders.
            self.solo_toggled.emit(self.layer_id, checked)

    def set_solo_checked(self, checked: bool) -> None:
        """Sincroniza el botón Solo sin volver a emitir señales."""
        self._syncing = True
        try:
            self._solo_btn.setChecked(bool(checked))
        finally:
            self._syncing = False

    def _emit_state(self) -> None:
        if self._syncing:
            return
        self.layer_changed.emit(
            self.layer_id,
            {
                "enabled": self._enable_chk.isChecked(),
                "volume": self._vol_slider.value() / 100.0,
                "pan": self._pan_slider.value() / 100.0,
                "solo": self._solo_btn.isChecked(),
            },
        )

    @staticmethod
    def _format_pan(pan_int: int) -> str:
        if pan_int == 0:
            return "C"
        return f"L{abs(pan_int)}" if pan_int < 0 else f"R{pan_int}"

    @staticmethod
    def _format_file_label(layer_data: dict[str, Any]) -> str:
        file_name = layer_data.get("filename")
        status = show(str(layer_data.get("status", "Sin archivo asignado")))
        if file_name:
            return f"[{status}] {file_name}"
        return f"[{status}]"
