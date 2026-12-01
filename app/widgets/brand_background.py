"""Fondo de la ventana: gris casi negro con el símbolo de ZenTralAudio en marca de agua."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QWidget

from app.theme import Palette
from app.widgets.safe_paint import safe_paint

# Trazo de onda del logotipo (resources/icons/zentralaudio.svg, lienzo de 128 px).
_LOGO_WAVE = [(26, 64), (38, 64), (44, 42), (52, 88), (60, 28), (68, 98), (76, 40), (84, 78), (90, 64), (102, 64)]

TILE_SIZE = 150
GLYPH_SIZE = 64
PATTERN_ALPHA = 0.06  # opacidad del símbolo: apenas perceptible, no compite con el contenido


def logo_glyph(size: int, color: QColor) -> QPixmap:
    """Símbolo del logo (anillo discontinuo + onda) sobre fondo transparente."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = size / 128.0
    p.scale(scale, scale)
    ring = QPen(color, 2.5)
    ring.setDashPattern([8 / 2.5, 6 / 2.5])
    p.setPen(ring)
    p.drawEllipse(QPointF(64, 64), 36, 36)
    p.setPen(QPen(color, 3))
    p.drawEllipse(QPointF(64, 64), 46, 46)
    wave = QPainterPath(QPointF(*_LOGO_WAVE[0]))
    for x, y in _LOGO_WAVE[1:]:
        wave.lineTo(x, y)
    pen = QPen(color, 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPath(wave)
    p.end()
    return pix


def pattern_tile() -> QPixmap:
    """Baldosa repetible: dos símbolos al tresbolillo para que el patrón no forme columnas."""
    tile = QPixmap(TILE_SIZE, TILE_SIZE)
    tile.fill(Qt.GlobalColor.transparent)
    glyph = logo_glyph(GLYPH_SIZE, QColor(Palette.ACCENT_PRIMARY))
    p = QPainter(tile)
    p.setOpacity(PATTERN_ALPHA)
    half = TILE_SIZE // 2
    for cx, cy in ((half // 2, half // 2), (half + half // 2, half + half // 2)):
        p.drawPixmap(cx - GLYPH_SIZE // 2, cy - GLYPH_SIZE // 2, glyph)
    p.end()
    return tile


class BrandBackground(QWidget):
    """Widget central que pinta el fondo de marca; sus hijos dejan ver el patrón."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BrandBackground")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._tile = pattern_tile()

    def theme_changed(self) -> None:
        self._tile = pattern_tile()

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        rect = QRectF(self.rect())
        p.fillRect(rect, QColor(Palette.BG_MAIN))
        # Resplandor cálido muy tenue desde arriba a la izquierda (oro → transparente).
        glow = QRadialGradient(QPointF(rect.width() * 0.15, 0), max(rect.width(), rect.height()) * 0.9)
        glow.setColorAt(0.0, Palette.qcolor(Palette.ACCENT_PRIMARY, 22))
        glow.setColorAt(0.5, Palette.qcolor(Palette.ACCENT_SECONDARY, 8))
        glow.setColorAt(1.0, Palette.qcolor(Palette.BG_MAIN, 0))
        p.fillRect(rect, glow)
        p.drawTiledPixmap(self.rect(), self._tile)
        p.end()
