"""Barra de diagnóstico: nota de calidad antes/después, problemas y recomendación."""

from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QWidget

from app.theme import Palette
from core.i18n import decimal_mark, tr
from models.public_names import scrub

SEVERITY_COLORS = {
    "problem": Palette.ERROR,
    "warning": Palette.WARNING,
    "info": Palette.TEXT_SECONDARY,
    "ok": Palette.ACCENT_PRIMARY,
}


def _fmt(value: float) -> str:
    return f"{value:.1f}".replace(".", decimal_mark())


def _score_color(value: float) -> str:
    if value >= 3.3:
        return Palette.ACCENT_PRIMARY
    if value >= 2.7:
        return Palette.WARNING
    return Palette.ERROR


class DiagnosticsBar(QFrame):
    """Fila compacta bajo los datos del archivo."""

    apply_recommendation_requested = Signal(str, str)  # model_id, preset_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DiagnosticsBar")
        self.setStyleSheet(
            f"QFrame#DiagnosticsBar {{ background: {Palette.PANEL_SECONDARY}; border: 1px solid {Palette.BORDER};"
            " border-radius: 6px; }"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(10)

        self._quality_lbl = QLabel(tr("Calidad: —"))
        self._quality_lbl.setTextFormat(Qt.TextFormat.RichText)
        # Espacio fijo para "Calidad: 3,2 → 3,5 (+0,3) /5": el texto crece al llegar la nota final.
        self._quality_lbl.setMinimumWidth(self._quality_lbl.fontMetrics().horizontalAdvance(tr("Calidad: 3,2 → 3,5 (+0,3) /5")) + 24)
        self._quality_lbl.setToolTip(
            tr("Nota de 1 a 5 que predice cómo puntuarían la voz oyentes humanos. "
            "Se muestra antes y después de procesar.")
        )
        self._summary_lbl = QLabel(tr("Carga un audio para analizarlo."))
        self._summary_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._summary_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-size: 12px;")
        self._details_btn = QPushButton(tr("Ver diagnóstico"))
        self._details_btn.setEnabled(False)
        self._details_btn.clicked.connect(self._show_details)
        self._apply_btn = QPushButton(tr("Aplicar recomendación"))
        self._apply_btn.setObjectName("PrimaryButton")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._apply)

        row.addWidget(self._quality_lbl)
        row.addWidget(self._summary_lbl, stretch=1)
        row.addWidget(self._details_btn)
        row.addWidget(self._apply_btn)

        self._report: Any = None
        self._recommendation: tuple[str, str] | None = None
        self._before: Any = None
        self._after: Any = None
        self._names: tuple[str, str] = ("", "")

    # ------------------------------------------------------------------ estado

    def clear(self) -> None:
        self._report = None
        self._recommendation = None
        self._before = None
        self._after = None
        self._quality_lbl.setText(tr("Calidad: —"))
        self._summary_lbl.setText(tr("Carga un audio para analizarlo."))
        self._details_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)

    def set_analyzing(self) -> None:
        self.clear()
        self._summary_lbl.setText(tr("Analizando la grabación..."))

    def set_report(self, report: Any, quality: Any, model_name: str, preset_name: str) -> None:
        self._report = report
        self._before = quality
        self._after = None
        rec = report.recommendation
        self._recommendation = (rec.model_id, rec.preset_id)
        self._names = (model_name, preset_name)
        problems = [f for f in report.findings if f.severity in ("problem", "warning")]
        if problems:
            parts = [
                f'<span style="color:{SEVERITY_COLORS[f.severity]}">● {html.escape(scrub(f.title))}</span>'
                for f in problems[:3]
            ]
            if len(problems) > 3:
                parts.append(tr("+{0} más").format(len(problems) - 3))
            self._summary_lbl.setText("  ".join(parts))
        else:
            self._summary_lbl.setText(
                tr("<span style=\"color:{0}\">● Sin problemas importantes</span>").format(Palette.ACCENT_PRIMARY)
            )
        self._details_btn.setEnabled(True)
        self._apply_btn.setEnabled(True)
        self._apply_btn.setToolTip(scrub(tr("Usar {0} con el preset «{1}».").format(model_name, preset_name)))
        self._render_quality()

    def theme_changed(self) -> None:
        self.refresh()

    def refresh(self, translate=None, names: tuple[str, str] | None = None) -> None:  # noqa: ANN001
        """Vuelve a escribir lo mostrado (otro tema u otro idioma)."""
        self._quality_lbl.setMinimumWidth(
            self._quality_lbl.fontMetrics().horizontalAdvance(tr("Calidad: 3,2 → 3,5 (+0,3) /5")) + 24)
        if self._report is None:
            return
        after = self._after
        self.set_report(translate(self._report) if translate else self._report, self._before, *(names or self._names))
        if after is not None:
            self.set_quality_after(after)

    def set_quality_after(self, quality: Any) -> None:
        self._after = quality
        self._render_quality()

    def _render_quality(self) -> None:
        if self._before is None:
            self._quality_lbl.setText(tr("Calidad: —"))
            return
        before = self._before.overall
        text = tr("Calidad: <b style=\"color:{0}\">{1}</b>").format(_score_color(before), _fmt(before))
        if self._after is not None:
            after = self._after.overall
            delta = after - before
            sign = "+" if delta >= 0 else "−"
            text += (
                f' → <b style="color:{_score_color(after)}">{_fmt(after)}</b>'
                f' <span style="color:{Palette.TEXT_SECONDARY}">({sign}{_fmt(abs(delta))})</span>'
            )
        text += f'<span style="color:{Palette.TEXT_SECONDARY}"> /5</span>'
        self._quality_lbl.setText(text)

    # ------------------------------------------------------------------ acciones

    def _apply(self) -> None:
        if self._recommendation:
            self.apply_recommendation_requested.emit(*self._recommendation)

    def details_html(self) -> str:
        if self._report is None:
            return ""
        lines = [tr("<h3>Diagnóstico de la grabación</h3>")]
        if self._before is not None:
            q = self._before
            lines.append(
                tr("<p><b>Nota de calidad:</b> {0:.2f}/5 ({1}) — voz {2:.1f}, fondo {3:.1f}").format(q.overall, html.escape(q.label()), q.speech, q.background)
            )
            if self._after is not None:
                lines.append(tr("<br><b>Tras procesar:</b> {0:.2f}/5 ({1})").format(self._after.overall, html.escape(self._after.label())))
            lines.append("</p>")
        lines.append("<ul>")
        for f in self._report.findings:
            color = SEVERITY_COLORS[f.severity]
            lines.append(
                f'<li><b style="color:{color}">{html.escape(f.title)}</b>: {html.escape(f.detail)}</li>'
            )
        lines.append("</ul>")
        model_name, preset_name = self._names
        lines.append(tr("<p><b>Recomendación:</b> {0} + «{1}»</p><ul>").format(html.escape(model_name), html.escape(preset_name)))
        for reason in self._report.recommendation.reasons:
            lines.append(f"<li>{html.escape(reason)}</li>")
        lines.append("</ul>")
        return "".join(lines)

    def _show_details(self) -> None:
        box = QMessageBox(self.window())
        box.setWindowTitle(tr("Diagnóstico de la grabación"))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(scrub(self.details_html()))
        apply_btn = box.addButton(tr("Aplicar recomendación"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("Cerrar"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is apply_btn:
            self._apply()
