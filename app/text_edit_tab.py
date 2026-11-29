"""Pestaña de edición por texto: transcripción navegable, muletillas y silencios."""

from __future__ import annotations

import bisect
import html
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from engine.edit.transcript import (
    DEFAULT_FILLERS,
    EditPlan,
    Word,
    parse_filler_list,
    plan_edit,
    to_srt,
    to_text,
)
from models.public_names import scrub

LANGUAGES = [("Automático", None), ("Español", "es"), ("Català", "ca"), ("English", "en")]


class TextEditTab(QWidget):
    """Edita el audio editando su texto."""

    transcribe_requested = Signal(object)  # código de idioma o None
    seek_requested = Signal(float)
    apply_edit_requested = Signal(object)  # list[(inicio, fin)] en segundos
    undo_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._words: list[Word] = []
        self._duration = 0.0
        self._language: str | None = None
        self._plan = EditPlan()
        self._spans: list[tuple[int, int]] = []
        self._starts: list[float] = []
        self._current = -1
        self._source_name = "audio"

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        self._transcribe_btn = QPushButton("Transcribir")
        self._transcribe_btn.setObjectName("PrimaryButton")
        self._transcribe_btn.setEnabled(False)
        self._transcribe_btn.clicked.connect(self._request_transcription)
        self._lang_combo = QComboBox()
        for label, code in LANGUAGES:
            self._lang_combo.addItem(label, code)
        self._status_lbl = QLabel("Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión).")
        self._status_lbl.setObjectName("SecondaryText")
        top.addWidget(self._transcribe_btn)
        top.addWidget(QLabel("Idioma:"))
        top.addWidget(self._lang_combo)
        top.addWidget(self._status_lbl, stretch=1)
        root.addLayout(top)

        options = QFrame()
        options.setObjectName("PanelPrimary")
        opt = QHBoxLayout(options)
        opt.setContentsMargins(10, 6, 10, 6)
        self._fillers_chk = QCheckBox("Quitar muletillas:")
        self._fillers_chk.setChecked(True)
        self._fillers_edit = QLineEdit(", ".join(DEFAULT_FILLERS["es"]))
        self._fillers_edit.setToolTip(
            "Lista separada por comas. Puedes añadir expresiones como «o sea», «bueno», «doncs» u «o sigui»."
        )
        self._silence_chk = QCheckBox("Acortar silencios de más de")
        self._silence_chk.setChecked(True)
        self._max_silence = QDoubleSpinBox()
        self._max_silence.setRange(0.3, 10.0)
        self._max_silence.setSingleStep(0.1)
        self._max_silence.setValue(1.0)
        self._max_silence.setSuffix(" s")
        self._keep_silence = QDoubleSpinBox()
        self._keep_silence.setRange(0.1, 5.0)
        self._keep_silence.setSingleStep(0.1)
        self._keep_silence.setValue(0.4)
        self._keep_silence.setSuffix(" s")
        opt.addWidget(self._fillers_chk)
        opt.addWidget(self._fillers_edit, stretch=1)
        opt.addSpacing(12)
        opt.addWidget(self._silence_chk)
        opt.addWidget(self._max_silence)
        opt.addWidget(QLabel("a"))
        opt.addWidget(self._keep_silence)
        root.addWidget(options)
        for widget in (self._fillers_chk, self._silence_chk):
            widget.toggled.connect(self._replan)
        self._fillers_edit.editingFinished.connect(self._replan)
        self._max_silence.valueChanged.connect(self._replan)
        self._keep_silence.valueChanged.connect(self._replan)

        self._text = QTextBrowser()
        self._text.setOpenLinks(False)
        self._text.setOpenExternalLinks(False)
        self._text.anchorClicked.connect(self._on_anchor)
        self._text.setStyleSheet(f"font-size: 16px; line-height: 150%; background: {Palette.BG_MAIN};")
        root.addWidget(self._text, stretch=1)

        bottom = QHBoxLayout()
        self._summary_lbl = QLabel("")
        self._apply_btn = QPushButton("Aplicar edición al audio")
        self._apply_btn.setObjectName("PrimaryButton")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(lambda: self.apply_edit_requested.emit(list(self._plan.cuts)))
        self._undo_btn = QPushButton("Deshacer edición")
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self.undo_requested.emit)
        self._txt_btn = QPushButton("Exportar texto...")
        self._srt_btn = QPushButton("Exportar subtítulos (.srt)...")
        self._txt_btn.clicked.connect(lambda: self._export("txt"))
        self._srt_btn.clicked.connect(lambda: self._export("srt"))
        for btn in (self._txt_btn, self._srt_btn):
            btn.setEnabled(False)
        bottom.addWidget(self._summary_lbl, stretch=1)
        bottom.addWidget(self._txt_btn)
        bottom.addWidget(self._srt_btn)
        bottom.addWidget(self._undo_btn)
        bottom.addWidget(self._apply_btn)
        root.addLayout(bottom)

    # ------------------------------------------------------------------ estado externo

    def set_audio_available(self, available: bool, name: str = "audio", *, keep_transcript: bool = False) -> None:
        self._transcribe_btn.setEnabled(available)
        self._source_name = Path(name).stem or "audio"
        if not keep_transcript:
            self.set_transcript([], 0.0, None)
            self._status_lbl.setText(
                "Pulsa «Transcribir» para editar este audio por texto." if available
                else "Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión)."
            )

    def set_engine_status(self, available: bool, detail: str) -> None:
        if not available:
            self._transcribe_btn.setEnabled(False)
            self._status_lbl.setText(scrub(detail))

    def set_busy(self, message: str) -> None:
        self._status_lbl.setText(scrub(message))
        self._transcribe_btn.setEnabled(False)

    def set_undo_available(self, available: bool) -> None:
        self._undo_btn.setEnabled(available)

    def set_transcript(self, words: list[Word], duration: float, language: str | None) -> None:
        self._words = list(words)
        self._duration = duration
        self._language = language
        self._starts = [w.start for w in self._words]
        self._current = -1
        if language in DEFAULT_FILLERS and self._fillers_edit.text().strip() in {
            ", ".join(v) for v in DEFAULT_FILLERS.values()
        }:
            self._fillers_edit.setText(", ".join(DEFAULT_FILLERS[language]))
        has_words = bool(self._words)
        self._transcribe_btn.setEnabled(True)
        for btn in (self._txt_btn, self._srt_btn):
            btn.setEnabled(has_words)
        if has_words:
            names = {"es": "español", "ca": "catalán", "en": "inglés"}
            self._status_lbl.setText(
                f"{len(self._words)} palabras · idioma: {names.get(language or '', language or '—')}. "
                "Haz clic en una palabra para ir a ese momento."
            )
        self._replan()

    def set_playhead(self, seconds: float) -> None:
        if not self._words:
            return
        idx = bisect.bisect_right(self._starts, seconds) - 1
        if idx == self._current or idx < 0 or idx >= len(self._spans):
            return
        self._current = idx
        start, end = self._spans[idx]
        cursor = QTextCursor(self._text.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        selection = QTextEdit.ExtraSelection()
        selection.cursor = cursor
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(Palette.ACCENT_SECONDARY))
        fmt.setForeground(QColor("#FFFFFF"))
        selection.format = fmt
        self._text.setExtraSelections([selection])
        if self.isVisible():
            self._text.setTextCursor(cursor)
            self._text.ensureCursorVisible()

    # ------------------------------------------------------------------ plan y render

    def current_plan(self) -> EditPlan:
        return self._plan

    def _fillers(self) -> list[str]:
        return parse_filler_list(self._fillers_edit.text())

    def _replan(self) -> None:
        if not self._words:
            self._plan = EditPlan()
            self._text.setHtml("")
            self._spans = []
            self._summary_lbl.setText("")
            self._apply_btn.setEnabled(False)
            return
        self._plan = plan_edit(
            self._words,
            self._duration,
            fillers=self._fillers(),
            remove_fillers=self._fillers_chk.isChecked(),
            shorten_silences=self._silence_chk.isChecked(),
            max_silence=self._max_silence.value(),
            keep_silence=min(self._keep_silence.value(), self._max_silence.value() - 0.05),
        )
        self._render()
        n_fill = len({i for i in self._plan.filler_indices})
        removed = self._plan.removed_seconds
        if self._plan.cuts:
            self._summary_lbl.setText(
                f"Se quitarán {n_fill} palabra(s) de muletilla y {self._plan.silences} silencio(s) largo(s): "
                f"−{removed:.1f} s".replace(".", ",")
            )
        else:
            self._summary_lbl.setText("No hay nada que quitar con estas opciones.")
        self._apply_btn.setEnabled(bool(self._plan.cuts))

    def _render(self) -> None:
        fillers = set(self._plan.filler_indices)
        silence_marks = {round(a, 2) for a, b in self._plan.cuts}
        parts = []
        for i, w in enumerate(self._words):
            text = html.escape(w.text.strip())
            color = Palette.TEXT_PRIMARY
            style = "text-decoration:none;"
            if i in fillers:
                color = Palette.WARNING
                style = "text-decoration:line-through;"
            elif w.probability < 0.5:
                color = Palette.TEXT_SECONDARY  # palabra dudosa
            parts.append(f'<a href="w:{i}" style="color:{color};{style}">{text}</a>')
            nxt = self._words[i + 1].start if i + 1 < len(self._words) else None
            if nxt is not None and any(abs(a - (w.end + self._keep_silence.value() / 2)) < 0.02 for a in silence_marks):
                parts.append(f'<span style="color:{Palette.WARNING}"> ⏸̶ </span>')
        self._text.setHtml(f'<div style="font-size:16px">{" ".join(parts)}</div>')
        # Posiciones de carácter de cada palabra, para resaltar sin regenerar el documento.
        plain = self._text.toPlainText()
        self._spans = []
        cursor = 0
        for w in self._words:
            token = w.text.strip()
            pos = plain.find(token, cursor)
            if pos < 0:
                pos = cursor
            self._spans.append((pos, pos + len(token)))
            cursor = pos + len(token)

    # ------------------------------------------------------------------ acciones

    def _request_transcription(self) -> None:
        self.transcribe_requested.emit(self._lang_combo.currentData())

    def _on_anchor(self, url: QUrl) -> None:
        target = url.toString()
        if target.startswith("w:"):
            idx = int(target[2:])
            if 0 <= idx < len(self._words):
                self.seek_requested.emit(self._words[idx].start)

    def _export(self, kind: str) -> None:
        if not self._words:
            return
        suffix = ".srt" if kind == "srt" else ".txt"
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", str(Path.home() / "Desktop" / f"{self._source_name}{suffix}"),
            "Subtítulos (*.srt)" if kind == "srt" else "Texto (*.txt)",
        )
        if not path:
            return
        content = to_srt(self._words) if kind == "srt" else to_text(self._words) + "\n"
        Path(path).write_text(content, encoding="utf-8")
        self._status_lbl.setText(f"Exportado: {Path(path).name}")
