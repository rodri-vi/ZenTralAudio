"""Perillas giratorias al estilo de los plugins de audio.

``Knob`` hereda de QAbstractSlider, así que se usa igual que un QSlider
(rango entero, ``setValue``, señal ``valueChanged``) y conserva el control por
teclado (flechas, RePág/AvPág, Inicio/Fin) y la rueda del ratón.

Interacción:
- arrastrar arriba/abajo (con Mayús: ajuste fino);
- rueda del ratón;
- doble clic: vuelve al valor por defecto.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QConicalGradient, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QAbstractSlider, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.theme import Palette
from app.widgets.safe_paint import safe_paint

START_DEG = 225.0  # posición del mínimo (abajo a la izquierda)
SWEEP_DEG = 270.0  # recorrido total hasta el máximo (abajo a la derecha)
DRAG_PIXELS_FULL_RANGE = 220.0


class Knob(QAbstractSlider):
    """Perilla circular con arco de valor; ``large`` dibuja la variante con anillos (decaimiento)."""

    def __init__(self, *, accent: str | None = None, diameter: int = 52, large: bool = False,
                 bipolar: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent = QColor(accent or Palette.ACCENT_PRIMARY)
        self._diameter = diameter
        self._large = large
        self._bipolar = bipolar
        self._default: int | None = None
        self._drag_origin: QPointF | None = None
        self._drag_value = 0.0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.SizeVerCursor)

    # ------------------------------------------------------------------ API

    def setDefaultValue(self, value: int) -> None:  # noqa: N802 (estilo Qt)
        self._default = int(value)

    def defaultValue(self) -> int:  # noqa: N802
        return self._default if self._default is not None else self.minimum()

    def fraction(self) -> float:
        span = self.maximum() - self.minimum()
        return 0.0 if span <= 0 else (self.value() - self.minimum()) / span

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._diameter, self._diameter)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    # ------------------------------------------------------------------ ratón

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position()
            self._drag_value = float(self.value())
            self.setSliderDown(True)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._drag_origin is None:
            return
        dy = self._drag_origin.y() - event.position().y()
        span = max(1, self.maximum() - self.minimum())
        fine = 0.2 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        target = self._drag_value + dy / DRAG_PIXELS_FULL_RANGE * span * fine
        self.setValue(int(round(max(self.minimum(), min(self.maximum(), target)))))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._drag_origin is not None:
            self._drag_origin = None
            self.setSliderDown(False)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: ANN001, N802
        self.setValue(self.defaultValue())
        event.accept()

    # ------------------------------------------------------------------ dibujo

    def _angle_for(self, fraction: float) -> float:
        return START_DEG - SWEEP_DEG * fraction

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height())
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        center = rect.center()
        track_w = max(3.0, side * (0.07 if self._large else 0.085))
        arc_rect = rect.adjusted(track_w, track_w, -track_w, -track_w)
        enabled = self.isEnabled()
        accent = QColor(self._accent if enabled else QColor(Palette.BORDER))

        if self._large:
            # Anillos concéntricos alrededor de la perilla, como en las reverbs clásicas.
            for i in range(4):
                ring = QColor(accent)
                ring.setAlpha(150 - i * 30)
                p.setPen(QPen(ring, track_w * 0.55))
                inset = track_w * (0.4 + i * 0.9)
                p.drawArc(rect.adjusted(inset, inset, -inset, -inset).toRect(), 0, 360 * 16)

        # Pista completa del recorrido
        p.setPen(QPen(Palette.rgba(Palette.KNOB_TRACK), track_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(arc_rect, int((START_DEG - SWEEP_DEG) * 16), int(SWEEP_DEG * 16))

        # Arco de valor (desde el mínimo o, si es bipolar, desde el centro)
        frac = self.fraction()
        origin = 0.5 if self._bipolar else 0.0
        a0 = self._angle_for(origin)
        a1 = self._angle_for(frac)
        if abs(a1 - a0) > 0.1:
            p.setPen(QPen(accent, track_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc_rect, int(min(a0, a1) * 16), int(abs(a1 - a0) * 16))

        # Cuerpo de la perilla
        body_r = side / 2 - track_w * (5.0 if self._large else 2.2)
        body = QRadialGradient(center + QPointF(-body_r * 0.35, -body_r * 0.45), body_r * 1.6)
        if self._large:
            body.setColorAt(0.0, QColor(Palette.KNOB_LARGE_TOP))
            body.setColorAt(1.0, QColor(Palette.KNOB_LARGE_BOTTOM))
        else:
            light = QColor(accent).lighter(135)
            body.setColorAt(0.0, light)
            body.setColorAt(0.55, accent)
            body.setColorAt(1.0, QColor(accent).darker(220))
        p.setPen(QPen(Palette.rgba(Palette.KNOB_OUTLINE), 1.2))
        p.setBrush(body)
        p.drawEllipse(center, body_r, body_r)
        if self._large:
            sheen = QConicalGradient(center, 90)
            sheen.setColorAt(0.0, QColor(255, 255, 255, 18))
            sheen.setColorAt(0.5, QColor(255, 255, 255, 0))
            sheen.setColorAt(1.0, QColor(255, 255, 255, 18))
            p.setBrush(sheen)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(center, body_r, body_r)

        # Indicador
        ang = math.radians(self._angle_for(frac))
        inner = body_r * (0.35 if not self._large else 0.55)
        outer = body_r * 0.92
        dx, dy = math.cos(ang), -math.sin(ang)
        pointer = QColor("#0D0D0D") if not self._large else QColor(Palette.ACCENT_PRIMARY)  # sobre oro: oscuro en ambos temas
        p.setPen(QPen(pointer, max(2.0, side * (0.035 if self._large else 0.05)), Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawLine(center + QPointF(dx * inner, dy * inner), center + QPointF(dx * outer, dy * outer))

        if self.hasFocus():
            focus = QColor(Palette.TEXT_PRIMARY)
            focus.setAlpha(90)
            p.setPen(QPen(focus, 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(center, side / 2 - 1, side / 2 - 1)
        p.end()


class KnobControl(QWidget):
    """Perilla con título encima y valor debajo (texto formateado con ``formatter``)."""

    value_text_changed = Signal(str)

    def __init__(self, title: str, *, minimum: int, maximum: int, value: int, formatter,
                 accent: str | None = None, diameter: int = 52, large: bool = False,
                 bipolar: bool = False, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._formatter = formatter
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self.title = QLabel(title)
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setObjectName("KnobTitle")
        font = QFont(self.title.font())
        font.setPointSizeF(font.pointSizeF() + (3 if large else 1))
        font.setWeight(QFont.Weight.DemiBold)
        self.title.setFont(font)
        self.knob = Knob(accent=accent, diameter=diameter, large=large, bipolar=bipolar)
        self.knob.setRange(minimum, maximum)
        self.knob.setValue(value)
        self.knob.setDefaultValue(value)
        self.knob.setSingleStep(1)
        self.knob.setPageStep(max(1, (maximum - minimum) // 10))
        self.knob.setAccessibleName(title)
        self.value_label = QLabel(formatter(value))
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setObjectName("KnobValue")
        if tooltip:
            for w in (self, self.title, self.knob):
                w.setToolTip(tooltip)
        layout.addWidget(self.title)
        layout.addWidget(self.knob, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.value_label)
        self.knob.valueChanged.connect(self._refresh)

    def _refresh(self, value: int) -> None:
        text = self._formatter(value)
        self.value_label.setText(text)
        self.knob.setAccessibleDescription(text)
        self.value_text_changed.emit(text)

    def retranslate(self) -> None:
        self._refresh(self.knob.value())  # la coma o el punto de los decimales
