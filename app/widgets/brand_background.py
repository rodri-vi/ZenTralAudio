"""Fondo de la ventana y símbolo de ZenTralAudio (cabecera y pantallas vacías)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from app.theme import Palette
from app.widgets.safe_paint import safe_paint

# Trazo de onda del logotipo (resources/icons/zentralaudio.svg, lienzo de 128 px).
_LOGO_WAVE = [(26, 64), (38, 64), (44, 42), (52, 88), (60, 28), (68, 98), (76, 40), (84, 78), (90, 64), (102, 64)]


def logo_glyph(size: int, color: QColor, *, bold: bool = False) -> QPixmap:
    """Símbolo del logo (anillo y onda) sobre fondo transparente. ``bold``: más trazo, para tamaños pequeños."""
    pix = QPixmap(size * 2, size * 2)
    pix.setDevicePixelRatio(2.0)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = size / 128.0
    p.scale(scale, scale)
    if not bold:
        ring = QPen(color, 2.5)
        ring.setDashPattern([8 / 2.5, 6 / 2.5])
        p.setPen(ring)
        p.drawEllipse(QPointF(64, 64), 36, 36)
    p.setPen(QPen(color, 7 if bold else 3))
    p.drawEllipse(QPointF(64, 64), 56 if bold else 46, 56 if bold else 46)
    wave = QPainterPath(QPointF(*_LOGO_WAVE[0]))
    for x, y in _LOGO_WAVE[1:]:
        wave.lineTo(x, y)
    pen = QPen(color, 9 if bold else 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPath(wave)
    p.end()
    return pix


class BrandBackground(QWidget):
    """Widget central: el color de fondo del tema."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BrandBackground")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(Palette.BG_MAIN))
        p.end()


def draw_invitation(p: QPainter, rect: QRect, text: str) -> None:
    """Pantalla vacía: el símbolo y qué hacer para empezar."""
    size = max(0, min(112, rect.height() - 70))
    total = size + 34
    top = rect.center().y() - total // 2
    if size >= 40:
        p.setOpacity(0.55)
        p.drawPixmap(rect.center().x() - size // 2, top, logo_glyph(size, QColor(Palette.ACCENT_PRIMARY)))
        p.setOpacity(1.0)
    else:
        top, size = rect.center().y() - 17, 0
    font = p.font()
    font.setPixelSize(15)
    p.setFont(font)
    p.setPen(QColor(Palette.TEXT_SECONDARY))
    p.drawText(QRect(rect.left(), top + size, rect.width(), 34),
               Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, text)
