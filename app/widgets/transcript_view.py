"""Texto de la transcripción: doble clic (o Intro) para cambiar lo dicho.

- Doble clic en una palabra: se pide cambiar esa palabra.
- Doble clic dentro de lo seleccionado: se pide cambiar toda la selección. Qt borra la
  selección en el primer clic, así que se recuerda al pulsar y se recupera.
- Intro con algo seleccionado hace lo mismo que el doble clic.
- Clic derecho: menú con las acciones sobre lo seleccionado.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent, QPainter, QTextCursor
from PySide6.QtWidgets import QApplication, QTextBrowser, QWidget

from app.widgets.brand_background import draw_invitation
from app.widgets.safe_paint import safe_paint


class TranscriptView(QTextBrowser):
    """Transcripción con enlaces por palabra y edición al hacer doble clic."""

    edit_requested = Signal(int, int)  # caracteres [inicio, fin) que se quieren cambiar
    menu_requested = Signal(QPoint)  # posición global del clic derecho

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                     | Qt.TextInteractionFlag.LinksAccessibleByMouse
                                     | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self._kept: tuple[int, int] | None = None
        self._kept_at = 0.0
        self._invitation = ""

    def set_invitation(self, text: str) -> None:
        """Qué hacer mientras no hay texto."""
        self._invitation = text
        self.viewport().update()

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        # Líneas de unos 80 caracteres: se leen de un vistazo y no cruzan toda la pantalla.
        column = min(event.size().width() + self._side() * 2, int(self.fontMetrics().averageCharWidth() * 92))
        side = max(20, (self.width() - column) // 2)
        if side != self._side():
            self.setViewportMargins(side, 16, side, 8)
        super().resizeEvent(event)

    def _side(self) -> int:
        return self.viewportMargins().left()

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        super().paintEvent(event)
        if self._invitation and not self.toPlainText():
            p = QPainter(self.viewport())
            draw_invitation(p, self.viewport().rect(), self._invitation)
            p.end()

    def selected_range(self) -> tuple[int, int] | None:
        cur = self.textCursor()
        return (cur.selectionStart(), cur.selectionEnd()) if cur.hasSelection() else None

    def select_range(self, start: int, end: int) -> None:
        cur = QTextCursor(self.document())
        cur.setPosition(start)
        cur.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cur)

    # ------------------------------------------------------------------ ratón y teclado

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = self.cursorForPosition(event.position().toPoint()).position()
            sel = self.selected_range()
            self._kept = sel if sel and sel[0] <= pos <= sel[1] else None
            self._kept_at = time.monotonic()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self.toPlainText():
            super().mouseDoubleClickEvent(event)
            return
        point = event.position().toPoint()
        pos = self.cursorForPosition(point).position()
        recent = time.monotonic() - self._kept_at <= QApplication.doubleClickInterval() / 1000.0 + 0.2
        event.accept()
        if self._kept and recent and self._kept[0] <= pos <= self._kept[1]:
            self.select_range(*self._kept)
            self.edit_requested.emit(*self._kept)
        elif self.anchorAt(point):  # encima de una palabra (no en el hueco del final de la línea)
            self.edit_requested.emit(pos, pos)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            sel = self.selected_range()
            if sel:
                event.accept()
                self.edit_requested.emit(*sel)
                return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        if not self.toPlainText():
            return
        if self.selected_range() is None:  # sin selección: actúa sobre la palabra bajo el ratón
            cur = self.cursorForPosition(event.pos())
            cur.select(QTextCursor.SelectionType.WordUnderCursor)
            if cur.hasSelection():
                self.setTextCursor(cur)
        self.menu_requested.emit(event.globalPos())
