"""La voz antes y después en una sola tira: arriba la grabación, abajo el resultado. También es la barra de tiempo."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSlider, QStyle, QWidget

from app.theme import Palette
from app.widgets.safe_paint import safe_paint

BINS = 900


def peaks(samples: np.ndarray, bins: int = BINS) -> np.ndarray:
    """Pico de cada tramo, con todos los canales."""
    n = samples.shape[1]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    edges = np.linspace(0, n, min(bins, n) + 1).astype(np.int64)
    out = np.empty(len(edges) - 1, dtype=np.float32)
    for i in range(len(out)):  # por tramos: una hora de audio no necesita una copia entera en memoria
        part = samples[:, edges[i] : edges[i + 1]]
        out[i] = max(float(part.max()), -float(part.min()))
    return np.nan_to_num(out, posinf=0.0, neginf=0.0)


class VoiceStrip(QSlider):
    """Un deslizador que enseña la voz: un clic salta a ese punto y arrastrando se recorre."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._original: np.ndarray | None = None
        self._result: np.ndarray | None = None
        self._hearing_result = True
        self._cache: tuple[tuple, tuple[QPixmap, QPixmap]] | None = None
        self._selection: tuple[float, float] | None = None
        self.setMinimumHeight(52)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # con el ratón no hace falta marcarla

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(400, 52)

    # ------------------------------------------------------------------ datos

    def set_waves(self, original: np.ndarray | None, result: np.ndarray | None) -> None:
        self._original, self._result = original, result
        self._cache = None
        self.update()

    def set_hearing_result(self, result: bool) -> None:
        if result != self._hearing_result:
            self._hearing_result = result
            self.update()

    def set_selection(self, start: float | None, end: float | None) -> None:
        """Fragmento elegido, de 0 a 1."""
        self._selection = None if start is None or end is None else (start, end)
        self.update()

    # ------------------------------------------------------------------ ratón

    def _value_at(self, x: float) -> int:
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), int(x), max(1, self.width()))

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setSliderDown(True)
            self.setSliderPosition(self._value_at(event.position().x()))
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self.isSliderDown():
            self.setSliderPosition(self._value_at(event.position().x()))
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            event.accept()

    # ------------------------------------------------------------------ dibujo

    def _half(self, values: np.ndarray, top: bool, scale: float, r: QRectF) -> QPainterPath:
        mid, height = r.center().y(), r.height() / 2 - 2
        sign = -1.0 if top else 1.0
        start = mid + sign * 1.5
        width = int(max(1, r.width()))
        x = np.arange(width)
        cut = np.minimum(len(values) - 1, x * len(values) // width)
        y = np.maximum.reduceat(values, cut) / scale if len(values) >= width else values[cut] / scale
        y = np.power(np.clip(y, 0.0, 1.0), 0.75)  # se ven también los pasajes suaves
        path = QPainterPath(QPointF(r.left(), start))
        for i in range(width):
            path.lineTo(r.left() + i, start + sign * float(y[i]) * height)
        path.lineTo(r.left() + width, start)
        path.closeSubpath()
        return path

    def theme_changed(self) -> None:
        self._cache = None

    def _layers(self) -> tuple[QPixmap, QPixmap]:
        """La onda apagada y la encendida. Se dibujan una vez: al reproducir solo se mueve el corte entre las dos."""
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (self.width(), self.height(), dpr, self._hearing_result)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        r = QRectF(self.rect())
        layers = []
        loud = [float(w.max()) for w in (self._original, self._result) if w is not None and w.size]
        scale = max([1e-4, *loud])
        halves = ((self._original, True, not self._hearing_result or self._result is None),
                  (self._result, False, self._hearing_result))
        shapes = [(self._half(v, top, scale, r), heard) for v, top, heard in halves if v is not None and v.size]
        for bright in (False, True):
            pix = QPixmap(max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
            pix.setDevicePixelRatio(dpr)
            pix.fill(Qt.GlobalColor.transparent)
            p = QPainter(pix)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not bright:
                p.setPen(QPen(Palette.qcolor(Palette.BORDER), 1))
                p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
            for shape, heard in shapes:
                if bright and heard:
                    p.fillPath(shape, Palette.qcolor(Palette.ACCENT_PRIMARY))
                elif not bright:
                    p.fillPath(shape, Palette.qcolor(Palette.ACCENT_PRIMARY, 120) if heard
                               else Palette.qcolor(Palette.TEXT_SECONDARY, 70))
            p.end()
            layers.append(pix)
        self._cache = (key, (layers[0], layers[1]))
        return self._cache[1]

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        back = QPainterPath()
        back.addRoundedRect(r, 6, 6)
        p.fillPath(back, Palette.qcolor(Palette.BG_MAIN))
        p.setClipPath(back)
        span = max(1, self.maximum() - self.minimum())
        x = r.left() + (self.sliderPosition() - self.minimum()) / span * r.width()
        if self._selection is not None:
            a, b = self._selection
            p.fillRect(QRectF(r.width() * a, 0, max(2.0, r.width() * (b - a)), r.height()),
                       Palette.qcolor(Palette.ACCENT_SECONDARY, 50))
        quiet, lit = self._layers()
        p.drawPixmap(0, 0, quiet)
        p.save()
        p.setClipRect(QRectF(r.left(), r.top(), x - r.left(), r.height()), Qt.ClipOperation.IntersectClip)
        p.drawPixmap(0, 0, lit)
        p.restore()
        if self.isEnabled():
            p.setPen(QPen(Palette.qcolor(Palette.TEXT_PRIMARY), 2))
            at = min(max(x, r.left() + 1), r.right() - 1)
            p.drawLine(QPointF(at, r.top()), QPointF(at, r.bottom()))
        if self.hasFocus():
            p.setPen(QPen(Palette.qcolor(Palette.TEXT_SECONDARY), 1))
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        p.end()
