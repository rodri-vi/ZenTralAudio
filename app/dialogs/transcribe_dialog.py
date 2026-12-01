"""Ventana que bloquea la aplicación mientras se transcribe y enseña el porcentaje.

El motor informa por bloques (varias veces en cada uno con la transcripción literal, cada 30 s de audio con
el motor pequeño). Entre dato y dato el porcentaje avanza según lo que tardó el bloque anterior, sin llegar nunca al
siguiente dato real: se mueve, pero no promete nada que no haya pasado.
"""

from __future__ import annotations

import math
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from core.i18n import tr

WINDOW_S = 30.0  # el motor pequeño trabaja en bloques de 30 s
FIRST_SPEED = 1.1  # segundos de cálculo por segundo de audio, hasta medir el primero
LITERAL_WINDOW_S = 8.0  # la transcripción literal informa varias veces por bloque
LITERAL_SPEED = 0.6
STAGES = {  # fase: (texto, dónde empieza, dónde acaba); reparto medido en un M1
    "transcribe": (tr("Escuchando y escribiendo lo que se dice…"), 0.0, 0.88),
    "align": (tr("Ajustando dónde empieza y acaba cada palabra…"), 0.88, 0.99),
    "finish": (tr("Preparando el editor…"), 0.99, 1.0),
}
LITERAL_STAGES = {  # sale ya alineada: casi todo es una sola fase
    "transcribe": (tr("Escuchando y escribiendo lo que se dice, palabra por palabra…"), 0.0, 0.98),
    "align": (tr("Ajustando dónde empieza y acaba cada palabra…"), 0.98, 0.99),
    "finish": (tr("Preparando el editor…"), 0.99, 1.0),
}


class ProgressEstimate:
    """Porcentaje continuo a partir de datos reales espaciados. Nunca retrocede."""

    def __init__(self, duration_s: float, now: float, *, literal: bool = False) -> None:
        window, speed = (LITERAL_WINDOW_S, LITERAL_SPEED) if literal else (WINDOW_S, FIRST_SPEED)
        self._stages = LITERAL_STAGES if literal else STAGES
        self._step = min(1.0, window / max(0.1, duration_s))  # parte del audio de cada bloque
        self._expected = min(window, max(0.1, duration_s)) * speed + (4.0 if literal else 0.0)  # y cargar el motor
        self._stage = "transcribe"
        self._real = 0.0
        self._since = self._started = now
        self._shown = 0.0
        self.measured = False  # ¿ya hay un dato real?

    @property
    def stage(self) -> str:
        return self._stage

    def update(self, stage: str, fraction: float, now: float) -> None:
        fraction = min(1.0, max(0.0, fraction))
        if stage != self._stage:
            self._stage, self._real, self._since = stage, 0.0, now
            self._expected = 8.0
        if fraction > self._real:
            elapsed = now - self._since
            if elapsed > 1.0:  # llegan varios seguidos: solo el primero dice cuánto tardó el bloque
                self._expected = elapsed
                self._since = now
            self._real = fraction
            self.measured = True

    def value(self, now: float) -> float:
        _text, start, end = self._stages[self._stage]
        x = max(0.0, now - self._since) / self._expected
        eased = x * 0.85 if x < 1.0 else 0.85 + 0.14 * (1.0 - math.exp(1.0 - x))
        ahead = self._real + min(self._step, 1.0 - self._real) * eased
        self._shown = max(self._shown, start + (end - start) * min(1.0, ahead))
        return self._shown

    def remaining(self, now: float) -> float | None:
        """Segundos que quedan, cuando ya hay algo medido."""
        p = self.value(now)
        return (now - self._started) * (1.0 - p) / p if self.measured and p > 0.05 else None


def remaining_text(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 10:
        return tr("Casi está.")
    if seconds < 55:
        return tr("Quedan unos {0} segundos.").format(int(round(seconds / 10.0) * 10))
    minutes = max(1, int(round(seconds / 60.0)))
    return tr("Queda alrededor de 1 minuto.") if minutes == 1 else tr("Quedan unos {0} minutos.").format(minutes)


class TranscribeDialog(QDialog):
    """Mientras está abierta no se puede tocar nada más; solo cancelar."""

    cancel_requested = Signal()

    def __init__(self, name: str, duration_s: float, parent: QWidget | None = None, *, literal: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Transcribiendo"))
        # Modal de aplicación (no hoja pegada a la barra de título): sale en el centro y bloquea también los menús.
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint)
        self.setFixedWidth(460)
        self._estimate = ProgressEstimate(duration_s, time.monotonic(), literal=literal)
        self._finished = False
        self._cancelling = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(12)
        title = QLabel(tr("Transcribiendo"))
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        file = QLabel(self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 390))
        file.setObjectName("SecondaryText")
        file.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.percent = QLabel("0 %")
        self.percent.setStyleSheet(f"font-size: 44px; font-weight: 800; color: {Palette.ACCENT_PRIMARY};")
        self.percent.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self._texts = LITERAL_STAGES if literal else STAGES
        self.stage = QLabel(self._texts["transcribe"][0])
        self.stage.setWordWrap(True)
        self.stage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.left = QLabel(" ")
        self.left.setObjectName("SecondaryText")
        self.left.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cancel_btn = QPushButton(tr("Cancelar"))
        self.cancel_btn.setAutoDefault(False)  # Intro o espacio sin querer no cancelan
        self.cancel_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cancel_btn.clicked.connect(self._cancel)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.cancel_btn)
        row.addStretch(1)
        for w in (title, file, self.percent, self.bar, self.stage, self.left):
            layout.addWidget(w)
        layout.addLayout(row)

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def set_progress(self, stage: str, fraction: float) -> None:
        self._estimate.update(stage, fraction, time.monotonic())
        self._refresh()

    def _refresh(self) -> None:
        now = time.monotonic()
        value = self._estimate.value(now)
        self.bar.setValue(int(value * 1000))
        self.percent.setText(f"{int(value * 100)} %")
        if not self._cancelling:
            self.stage.setText(self._texts[self._estimate.stage][0])
            self.left.setText(remaining_text(self._estimate.remaining(now)) or " ")

    def _cancel(self) -> None:
        if self._cancelling:
            return
        self._cancelling = True
        self.cancel_btn.setEnabled(False)
        self.stage.setText(tr("Cancelando…"))
        self.left.setText(" ")
        self.cancel_requested.emit()

    def finish(self) -> None:
        """La transcripción ha terminado (o se ha cancelado): se devuelve el control."""
        self._finished = True
        self._timer.stop()
        self.close()
        self.deleteLater()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        event.accept()  # ni Escape ni Intro hacen nada: solo el botón

    def reject(self) -> None:
        if self._finished:
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._finished:
            event.accept()
        else:
            event.ignore()
