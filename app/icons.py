"""Iconos del transporte, dibujados para que sigan al tema y a cualquier tamaño."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

from app.theme import Palette

SIZE = 20


def _draw(kind: str, color: QColor) -> QPixmap:
    pix = QPixmap(SIZE * 3, SIZE * 3)
    pix.setDevicePixelRatio(3.0)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    if kind == "play":
        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(6, 3.5), QPointF(16.5, 10), QPointF(6, 16.5)]))
        path.closeSubpath()
        p.setPen(QPen(color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
    elif kind == "pause":
        p.drawRoundedRect(QRectF(5, 4, 3.6, 12), 1.2, 1.2)
        p.drawRoundedRect(QRectF(11.4, 4, 3.6, 12), 1.2, 1.2)
    elif kind == "stop":
        p.drawRoundedRect(QRectF(5, 5, 10, 10), 1.8, 1.8)
    else:  # loop
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawArc(QRectF(4, 4, 12, 12), 55 * 16, 285 * 16)
        p.drawPolyline([QPointF(10.6, 2.4), QPointF(13.6, 5.2), QPointF(10.2, 7.6)])
    p.end()
    return pix


def transport_icon(kind: str) -> QIcon:
    """``play`` (sobre verde), ``pause`` (gris), ``stop`` (rojo) o ``loop``."""
    color = {"play": "#FFFFFF", "stop": Palette.ERROR}.get(kind, Palette.TEXT_PRIMARY)
    icon = QIcon(_draw(kind, QColor(color)))
    icon.addPixmap(_draw(kind, Palette.qcolor(Palette.TEXT_SECONDARY, 90)), QIcon.Mode.Disabled)
    return icon
