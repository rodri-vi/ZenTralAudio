"""Reproductor de previsualización permanente anclado en la parte inferior."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from app.widgets.level_meter_widget import LevelMeterWidget
from core.i18n import decimal_mark, tr
from models.public_names import scrub


class ClickToSeekSlider(QSlider):
    """Barra de tiempo: un clic salta directamente a esa posición (no a pasos).

    Por defecto un QSlider avanza una "página" hacia el clic. Aquí el clic coloca
    el tirador bajo el cursor y empieza el arrastre, como en cualquier reproductor.
    """

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self
            )
            if not handle.contains(event.position().toPoint()):
                groove = self.style().subControlRect(
                    QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderGroove, self
                )
                span = max(1, groove.width() - handle.width())
                x = int(event.position().x()) - groove.x() - handle.width() // 2
                value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), x, span)
                self.setValue(value)
        super().mousePressEvent(event)


def format_timecode(seconds: float) -> str:
    """Formatea segundos como MM:SS.d."""
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


class PreviewPlayer(QFrame):
    """Barra permanente de transporte, comparación ON/OFF, A/B y estado de motor."""

    play_clicked = Signal()
    pause_clicked = Signal()
    stop_clicked = Signal()
    seek_requested = Signal(float)
    loop_toggled = Signal(bool)
    bypass_toggled = Signal(bool)
    ab_slot_changed = Signal(str)
    snapshot_a_requested = Signal()
    loudness_match_toggled = Signal(bool)
    monitor_volume_changed = Signal(float)
    clear_selection_requested = Signal()
    cancel_processing_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PreviewPlayerBar")
        self._duration: float = 0.0
        self._user_scrubbing = False

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 8, 14, 10)
        main_layout.setSpacing(6)

        timeline_row = QHBoxLayout()
        self._current_lbl = QLabel("00:00.0")
        self._current_lbl.setFixedWidth(56)

        self._seek_slider = ClickToSeekSlider(Qt.Orientation.Horizontal)
        self._seek_slider.setRange(0, 1000)
        self._seek_slider.setEnabled(False)
        self._seek_slider.sliderPressed.connect(self._on_scrub_start)
        self._seek_slider.sliderReleased.connect(self._on_scrub_end)
        self._seek_slider.sliderMoved.connect(self._on_scrub_move)

        self._total_lbl = QLabel("00:00.0")
        self._total_lbl.setFixedWidth(56)
        self._total_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._loudness_lbl = QLabel("")
        self._loudness_lbl.setObjectName("SecondaryText")
        self._loudness_lbl.setToolTip(
            tr("Sonoridad integrada (ITU-R BS.1770) y pico real del resultado procesado: lo que se exportará.\n"
            "Referencias: podcast −16 LUFS, streaming −14 LUFS, broadcast EBU R128 −23 LUFS; pico ≤ −1 dBTP.")
        )
        self._selection_lbl = QLabel(tr("Fragmento: Completo"))
        self._selection_lbl.setObjectName("SecondaryText")
        self._clear_sel_btn = QPushButton(tr("Limpiar fragmento"))
        self._clear_sel_btn.setVisible(False)
        self._clear_sel_btn.clicked.connect(self.clear_selection_requested.emit)

        timeline_row.addWidget(self._current_lbl)
        timeline_row.addWidget(self._seek_slider, stretch=1)
        timeline_row.addWidget(self._total_lbl)
        main_layout.addLayout(timeline_row)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)

        # Transporte con colores universales: verde reproducir, gris pausa, rojo parar.
        self._play_btn = QPushButton(tr("Play"))
        self._play_btn.setObjectName("PlayButton")
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self.play_clicked.emit)

        self._pause_btn = QPushButton(tr("Pause"))
        self._pause_btn.setObjectName("PauseButton")
        self._pause_btn.setEnabled(False)
        self._pause_btn.clicked.connect(self.pause_clicked.emit)

        self._stop_btn = QPushButton(tr("Stop"))
        self._stop_btn.setObjectName("StopButton")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self.stop_clicked.emit)

        self._loop_btn = QPushButton(tr("Loop"))
        self._loop_btn.setObjectName("TogglePill")
        self._loop_btn.setCheckable(True)
        self._loop_btn.setToolTip(tr("Repetir continuamente el audio o el fragmento seleccionado."))
        self._loop_btn.toggled.connect(self.loop_toggled.emit)

        controls_row.addWidget(self._play_btn)
        controls_row.addWidget(self._pause_btn)
        controls_row.addWidget(self._stop_btn)
        controls_row.addWidget(self._loop_btn)
        controls_row.addSpacing(10)

        self._bypass_btn = QPushButton(tr("PROCESADO: ON"))
        self._bypass_btn.setObjectName("BypassButton")
        self._bypass_btn.setCheckable(True)
        self._bypass_btn.setChecked(True)
        self._bypass_btn.setToolTip(
            tr("ON: escucha la cadena activa (IA + DSP + Ambiente). OFF: escucha el audio original intacto.")
        )
        self._bypass_btn.toggled.connect(self._on_bypass_toggled)
        # Ancho suficiente para "PROCESADO: ON" / "PROCESADO: OFF" con la fuente de macOS.
        self._bypass_btn.setMinimumWidth(self._bypass_btn.fontMetrics().horizontalAdvance(tr("PROCESADO: OFF")) + 40)
        controls_row.addWidget(self._bypass_btn)

        self._btn_a = QPushButton("A")
        self._btn_a.setObjectName("TogglePill")
        self._btn_a.setCheckable(True)
        self._btn_a.setFixedWidth(46)
        self._btn_a.setToolTip(tr("Escuchar el estado guardado en memoria A."))
        self._btn_a.clicked.connect(lambda: self._select_ab("A"))

        self._btn_b = QPushButton("B")
        self._btn_b.setObjectName("TogglePill")
        self._btn_b.setCheckable(True)
        self._btn_b.setChecked(True)
        self._btn_b.setFixedWidth(46)
        self._btn_b.setToolTip(tr("Escuchar el procesamiento actual (estado B)."))
        self._btn_b.clicked.connect(lambda: self._select_ab("B"))

        self._save_a_btn = QPushButton(tr("Guardar B->A"))
        self._save_a_btn.setToolTip(tr("Guarda una instantánea del procesamiento actual en A para comparar."))
        self._save_a_btn.clicked.connect(self.snapshot_a_requested.emit)

        self._loudness_chk = QCheckBox(tr("Compensar sonoridad"))
        self._loudness_chk.setChecked(True)
        self._loudness_chk.setToolTip(tr("Iguala el volumen percibido al comparar Original y Procesado."))
        self._loudness_chk.toggled.connect(self.loudness_match_toggled.emit)
        self._loudness_chk.setMinimumWidth(self._loudness_chk.sizeHint().width() + 36)

        controls_row.addWidget(self._btn_a)
        controls_row.addWidget(self._btn_b)
        controls_row.addWidget(self._save_a_btn)
        controls_row.addSpacing(12)
        controls_row.addStretch(1)

        vol_lbl = QLabel(tr("Monitor:"))
        vol_lbl.setObjectName("SecondaryText")
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 125)
        self._vol_slider.setValue(85)
        self._vol_slider.setFixedWidth(95)
        self._vol_slider.setToolTip(tr("Volumen de escucha (no altera el archivo exportado)."))
        self._vol_slider.valueChanged.connect(lambda v: self.monitor_volume_changed.emit(v / 100.0))

        self.level_meter = LevelMeterWidget()

        self._status_lbl = QLabel(tr("Sin audio cargado"))
        # El estado puede ser largo; se recorta él en vez de comprimir los botones.
        self._status_lbl.setMinimumWidth(60)
        self._status_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._status_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-size: 12px;")
        self._progress = QProgressBar()
        self._progress.setFixedWidth(120)
        self._progress.setVisible(False)
        self._cancel_btn = QPushButton(tr("Cancelar"))
        self._cancel_btn.setObjectName("DangerButton")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self.cancel_processing_requested.emit)

        controls_row.addWidget(vol_lbl)
        controls_row.addWidget(self._vol_slider)
        controls_row.addWidget(self.level_meter)
        main_layout.addLayout(controls_row)

        # Fila propia para lo que informa: así un mensaje largo o la barra de progreso no aplastan los botones.
        info_row = QHBoxLayout()
        info_row.setSpacing(10)
        info_row.addWidget(self._status_lbl, stretch=1)
        info_row.addWidget(self._progress)
        info_row.addWidget(self._cancel_btn)
        info_row.addWidget(self._loudness_lbl)
        info_row.addWidget(self._selection_lbl)
        info_row.addWidget(self._clear_sel_btn)
        info_row.addWidget(self._loudness_chk)
        for small in (self._cancel_btn, self._clear_sel_btn):
            small.setMaximumHeight(28)
            small.setStyleSheet("padding: 2px 10px;")
        info = QWidget()
        info.setLayout(info_row)
        info_row.setContentsMargins(0, 0, 0, 0)
        info.setMinimumHeight(30)  # la altura no cambia al aparecer el progreso
        main_layout.addWidget(info)

    def set_loudness_summary(self, text: str) -> None:
        """Muestra «Resultado: −16,0 LUFS · −1,0 dBTP» del audio procesado (vacío = sin medida)."""
        self._loudness_lbl.setText(tr("Resultado: {0}").format(text) if text else "")

    def retranslate(self) -> None:
        text = self._loudness_lbl.text()  # solo lleva números: la coma o el punto de los decimales
        self._loudness_lbl.setText(text.replace(",", decimal_mark()).replace(".", decimal_mark()))

    def set_bypass_processed(self, enabled: bool) -> None:
        """Cambia programáticamente el estado ON (procesado) / OFF (original)."""
        self._bypass_btn.setChecked(enabled)

    def set_audio_loaded(self, duration_seconds: float, *, enabled: bool = True) -> None:
        self._duration = max(0.0, duration_seconds)
        self._total_lbl.setText(format_timecode(self._duration))
        self._current_lbl.setText("00:00.0")
        self._seek_slider.setValue(0)
        self._seek_slider.setEnabled(enabled and self._duration > 0)
        self._play_btn.setEnabled(enabled and self._duration > 0)
        self._pause_btn.setEnabled(enabled and self._duration > 0)
        self._stop_btn.setEnabled(enabled and self._duration > 0)
        self._loudness_lbl.setText("")

    def clear_audio(self) -> None:
        """Limpia el transporte y el estado visual cuando no queda audio cargado."""
        self._duration = 0.0
        self._user_scrubbing = False
        self._current_lbl.setText("00:00.0")
        self._total_lbl.setText("00:00.0")
        self._seek_slider.blockSignals(True)
        self._seek_slider.setValue(0)
        self._seek_slider.setEnabled(False)
        self._seek_slider.blockSignals(False)
        self._selection_lbl.setText(tr("Fragmento: Completo"))
        self._clear_sel_btn.setVisible(False)
        for button in (self._play_btn, self._pause_btn, self._stop_btn):
            button.setEnabled(False)
        self.set_processing_state(False, tr("Sin audio cargado"), 0.0)
        self.level_meter.reset()
        self._loudness_lbl.setText("")

    def set_position(self, seconds: float) -> None:
        if self._user_scrubbing or self._duration <= 0:
            return
        clamped = max(0.0, min(self._duration, seconds))
        self._current_lbl.setText(format_timecode(clamped))
        self._seek_slider.blockSignals(True)
        self._seek_slider.setValue(int((clamped / self._duration) * 1000))
        self._seek_slider.blockSignals(False)

    def set_selection_range(self, start_s: float | None, end_s: float | None) -> None:
        if start_s is None or end_s is None:
            self._selection_lbl.setText(tr("Fragmento: Completo"))
            self._clear_sel_btn.setVisible(False)
        else:
            self._selection_lbl.setText(tr("Fragmento: {0} - {1}").format(format_timecode(start_s), format_timecode(end_s)))
            self._clear_sel_btn.setVisible(True)

    def set_processing_state(self, busy: bool, message: str, progress: float = 0.0) -> None:
        message = scrub(message)
        self._status_lbl.setText(message)
        self._status_lbl.setToolTip(message)
        color = Palette.WARNING if busy else Palette.ACCENT_PRIMARY
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        self._progress.setVisible(busy)
        self._cancel_btn.setVisible(busy)
        self._loudness_lbl.setVisible(not busy)  # mientras se calcula es la medida anterior, y deja sitio al mensaje
        if busy:
            if progress < 0:
                self._progress.setRange(0, 0)
            else:
                self._progress.setRange(0, 100)
                self._progress.setValue(int(max(0.0, min(1.0, progress)) * 100))

    def set_error_state(self, message: str) -> None:
        self._status_lbl.setText(message)
        self._status_lbl.setToolTip(message)
        self._status_lbl.setStyleSheet(f"color: {Palette.ERROR}; font-size: 12px; font-weight: 600;")
        self._progress.setVisible(False)
        self._cancel_btn.setVisible(False)
        self._loudness_lbl.setVisible(True)

    def set_monitor_volume(self, volume: float) -> None:
        self._vol_slider.blockSignals(True)
        self._vol_slider.setValue(int(max(0, min(125, round(volume * 100)))))
        self._vol_slider.blockSignals(False)

    def _on_bypass_toggled(self, checked: bool) -> None:
        self._bypass_btn.setText(tr("PROCESADO: ON") if checked else tr("PROCESADO: OFF"))
        self.bypass_toggled.emit(checked)

    def toggle_loop(self) -> None:
        self._loop_btn.toggle()

    def toggle_bypass(self) -> None:
        """Alterna Procesado ON/OFF como si se pulsara el botón."""
        self._bypass_btn.toggle()

    def toggle_ab(self) -> None:
        self._select_ab("B" if self._btn_a.isChecked() else "A")

    def _select_ab(self, slot: str) -> None:
        self._btn_a.blockSignals(True)
        self._btn_b.blockSignals(True)
        self._btn_a.setChecked(slot == "A")
        self._btn_b.setChecked(slot == "B")
        self._btn_a.blockSignals(False)
        self._btn_b.blockSignals(False)
        self.ab_slot_changed.emit(slot)

    def _on_scrub_start(self) -> None:
        self._user_scrubbing = True

    def _on_scrub_move(self, value: int) -> None:
        if self._duration > 0:
            self._current_lbl.setText(format_timecode((value / 1000.0) * self._duration))

    def _on_scrub_end(self) -> None:
        self._user_scrubbing = False
        if self._duration > 0:
            target = (self._seek_slider.value() / 1000.0) * self._duration
            self.seek_requested.emit(target)
