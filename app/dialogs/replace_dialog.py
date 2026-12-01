"""«Cambiar lo dicho»: se escribe el texto nuevo y se elige cómo conseguirlo.

Tres caminos, en pestañas:
1. con el perfil de voz (automático, el predeterminado): se pulsa «Reemplazar» y el
   controlador genera, comprueba e integra en segundo plano;
2. buscar la misma palabra dicha en otro momento de la grabación;
3. regrabar con el micrófono.

El diálogo solo recoge la intención y, en 2 y 3, el audio candidato; la integración
(nivel, timbre, sala, ruido, uniones) la hace el controlador.
"""

from __future__ import annotations

import html
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QSyntaxHighlighter, QTextCharFormat, QTextDocument
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from core.i18n import plural, tr
from engine.voice.textdiff import TextPlan, plan_changes, tokenize

RECORD_SR = 48000
MAX_RECORD_S = 20.0
METHODS = ("voice", "reuse", "record")


class Recorder:
    """Grabación simple del micrófono por defecto (mono, 48 kHz)."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._stream: Any = None
        self.level = 0.0

    def start(self) -> None:
        import sounddevice as sd

        self._chunks = []

        def cb(indata, frames, t, status):  # noqa: ANN001, ARG001
            self._chunks.append(indata[:, 0].copy())
            self.level = float(np.sqrt(np.mean(indata[:, 0] ** 2)))

        self._stream = sd.InputStream(samplerate=RECORD_SR, channels=1, dtype="float32", callback=cb)
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)

    @property
    def recording(self) -> bool:
        return self._stream is not None


class _ChangeHighlighter(QSyntaxHighlighter):
    """Resalta en el texto nuevo las palabras que se volverán a decir."""

    def __init__(self, document: QTextDocument) -> None:
        super().__init__(document)
        self.spans: list[tuple[int, int]] = []

    def highlightBlock(self, text: str) -> None:  # noqa: N802
        base = self.currentBlock().position()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(Palette.ACCENT_PRIMARY))
        fmt.setFontWeight(700)
        for a, b in self.spans:
            lo, hi = max(a, base), min(b, base + len(text))
            if hi > lo:
                self.setFormat(lo - base, hi - lo, fmt)


class _TextField(QPlainTextEdit):
    """Campo de varias líneas en el que Intro confirma."""

    submitted = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) \
                and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            event.accept()
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class ReplaceDialog(QDialog):
    """Recoge el texto nuevo y el camino elegido."""

    replace_requested = Signal(str)  # con el perfil de voz
    create_profile_requested = Signal(str)  # crear el perfil y después reemplazar por este texto
    change_profile_requested = Signal()
    text_only_requested = Signal(str)  # corregir solo la transcripción
    restore_requested = Signal()  # volver a lo que se dijo
    search_requested = Signal(str)
    accepted_patch = Signal(dict)  # {"kind", "audio" (mono), "sr", "text", "synthetic", "reuse_ids"?}

    def __init__(self, *, original_text: str, language: str | None, profile_name: str | None,
                 generation_status: tuple[bool, str], play: Callable[[np.ndarray, int], None],
                 profile_detail: str = "", can_restore: bool = False, spoken_text: str | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Cambiar lo dicho"))
        self.resize(680, 440)
        self._play = play
        self._candidate: dict[str, Any] | None = None
        self._words = tokenize(original_text) or [original_text]
        self._voice_ok, voice_detail = generation_status
        self._has_profile = profile_name is not None
        root = QVBoxLayout(self)
        root.setSpacing(8)

        said = QLabel(tr("Se dijo: <b>«{0}»</b>").format(html.escape(spoken_text or original_text)))
        said.setWordWrap(True)
        said.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(said)
        root.addWidget(QLabel(tr("Debe decir:")))
        self.text = _TextField(original_text)
        self.text.setTabChangesFocus(True)
        lines = min(5, max(1, (len(original_text) // 60) + 1))
        self.text.setFixedHeight(int(self.text.fontMetrics().lineSpacing() * lines) + 26)
        self._highlighter = _ChangeHighlighter(self.text.document())
        self.text.textChanged.connect(self._refresh)
        self.text.submitted.connect(self._submit)
        root.addWidget(self.text)
        self.plan_lbl = QLabel("")
        self.plan_lbl.setObjectName("SecondaryText")
        self.plan_lbl.setWordWrap(True)
        root.addWidget(self.plan_lbl)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda _i: self._refresh())
        root.addWidget(self.tabs, stretch=1)
        self.tabs.addTab(self._voice_page(profile_name, profile_detail, voice_detail), tr("✦ Con el perfil de voz"))
        self.tabs.addTab(self._reuse_page(), tr("Buscar palabra original"))
        self.tabs.addTab(self._record_page(), tr("Regrabar con micrófono"))
        if language == "ca":
            self.tabs.setTabToolTip(0, tr("Todavía no disponible en catalán."))

        # --- pie
        self.preview_lbl = QLabel("")
        self.preview_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY};")
        root.addWidget(self.preview_lbl)
        foot = QHBoxLayout()
        self.text_only_btn = QPushButton(tr("Solo corregir el texto"))
        self.text_only_btn.setToolTip(tr("Arregla un error de la transcripción. El audio no cambia."))
        self.text_only_btn.clicked.connect(self._text_only)
        self.restore_btn = QPushButton(tr("Volver a lo que se dijo"))
        self.restore_btn.setToolTip(tr("Quita este fragmento y recupera el audio original."))
        self.restore_btn.clicked.connect(self._restore)
        self.restore_btn.setVisible(can_restore)
        self.listen_btn = QPushButton(tr("Escuchar"))
        self.listen_btn.setEnabled(False)
        self.listen_btn.clicked.connect(self._listen)
        self.use_btn = QPushButton(tr("Usar esta corrección"))
        self.use_btn.setObjectName("PrimaryButton")
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self._use)
        self.replace_btn = QPushButton(tr("Reemplazar"))
        self.replace_btn.setObjectName("PrimaryButton")
        self.replace_btn.setDefault(True)
        self.replace_btn.clicked.connect(self._submit)
        cancel = QPushButton(tr("Cancelar"))
        cancel.clicked.connect(self.reject)
        for b in (self.text_only_btn, self.restore_btn, self.listen_btn, self.use_btn, self.replace_btn, cancel):
            b.setAutoDefault(b is self.replace_btn)
        foot.addWidget(self.text_only_btn)
        foot.addWidget(self.restore_btn)
        foot.addStretch(1)
        foot.addWidget(cancel)
        foot.addWidget(self.listen_btn)
        foot.addWidget(self.use_btn)
        foot.addWidget(self.replace_btn)
        root.addLayout(foot)
        self.text.selectAll()
        self.text.setFocus()
        self._refresh()

    # ------------------------------------------------------------------ páginas

    def _voice_page(self, name: str | None, detail: str, status: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.voice_lbl = QLabel()
        self.voice_lbl.setWordWrap(True)
        self.voice_lbl.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.voice_lbl)
        row = QHBoxLayout()
        self.create_btn = QPushButton(tr("Crear perfil de voz y reemplazar"))
        self.create_btn.setObjectName("PrimaryButton")
        self.create_btn.clicked.connect(self._create_profile)
        self.change_profile_btn = QPushButton(tr("Cambiar de perfil…"))
        self.change_profile_btn.clicked.connect(self.change_profile_requested.emit)
        row.addWidget(self.create_btn)
        row.addWidget(self.change_profile_btn)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        self.set_profile(name, detail, status)
        return page

    def set_profile(self, name: str | None, detail: str = "", status: str = "") -> None:
        self._has_profile = name is not None
        if not self._voice_ok:
            self.voice_lbl.setText(html.escape(status))
        elif name is None:
            self.voice_lbl.setText(tr("Todavía no hay un perfil de voz para esta grabación. Se crea con el propio audio, "
                                   "en tu Mac, en un par de minutos; después el cambio se hace solo."))
        else:
            extra = f" · {html.escape(detail)}" if detail else ""
            self.voice_lbl.setText(
                tr("Voz: <b style='color:{0}'>{1}</b>{2}<br>La IA lo dice con esta voz, con la entonación y la "
                   "sala de la frase. Comprueba varias versiones y se queda con la mejor; mientras tanto puedes "
                   "seguir editando.").format(Palette.ACCENT_PRIMARY, html.escape(name), extra))
        self.create_btn.setVisible(self._voice_ok and name is None)
        self.change_profile_btn.setVisible(self._voice_ok and name is not None)
        if hasattr(self, "replace_btn"):
            self._refresh()

    def _reuse_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        hint = QLabel(tr("Busca la misma palabra o expresión dicha en otro momento de la grabación. "
                      "Solo encaja si la entonación es parecida: escúchala antes de usarla. Si la palabra iba "
                      "enganchada a la de al lado, también se buscan las dos juntas."))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        find = QPushButton(tr("Buscar en la grabación"))
        find.setAutoDefault(False)
        find.clicked.connect(lambda: self.search_requested.emit(self.value()))
        self.reuse_list = QListWidget()
        self.reuse_list.currentItemChanged.connect(self._reuse_selected)
        layout.addWidget(find)
        layout.addWidget(self.reuse_list, stretch=1)
        return page

    def _record_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        hint = QLabel(tr("Pulsa «Grabar», di solo la palabra o frase con el mismo tono que en la grabación y "
                      "pulsa «Parar». Se recorta, se iguala el nivel y se adapta a la sala automáticamente."))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.rec_btn = QPushButton(tr("● Grabar"))
        self.rec_btn.setObjectName("StopButton")
        self.rec_btn.setAutoDefault(False)
        self.rec_btn.clicked.connect(self._toggle_record)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.rec_status = QLabel("")
        self.rec_status.setObjectName("SecondaryText")
        for w in (self.rec_btn, self.meter, self.rec_status):
            layout.addWidget(w)
        layout.addStretch(1)
        self._recorder = Recorder()
        self._rec_started = 0.0
        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(80)
        self._meter_timer.timeout.connect(self._tick)
        return page

    # ------------------------------------------------------------------ texto y plan

    def value(self) -> str:
        return " ".join(self.text.toPlainText().split())

    def set_text(self, text: str) -> None:
        self.text.setPlainText(text)

    @property
    def method(self) -> str:
        return METHODS[self.tabs.currentIndex()]

    def set_method(self, method: str) -> None:
        self.tabs.setCurrentIndex(METHODS.index(method) if method in METHODS else 0)

    def plan(self) -> TextPlan:
        return plan_changes(self._words, self.value())

    def _refresh(self) -> None:
        if not hasattr(self, "replace_btn"):
            return
        text = self.value()
        plan = self.plan()
        voice = self.method == "voice"
        said = [c for c in plan.changes if not c.is_delete]
        removed = [c for c in plan.changes if c.is_delete]
        spans = self._spans(said)
        if spans != self._highlighter.spans:
            self._highlighter.spans = spans
            self.text.blockSignals(True)  # repintar también emite textChanged
            self._highlighter.rehighlight()
            self.text.blockSignals(False)
        label = tr("Reemplazar")
        if not text:
            msg = tr("Escribe lo que debería decir.")
        elif plan.empty:
            msg = tr("El texto es el mismo. Cámbialo, o pulsa «Decirlo de nuevo» para que se repita igual.")
            label = tr("Decirlo de nuevo")
        elif not plan.changes:
            msg = tr("Solo cambia cómo se escribe: el audio no se toca.")
            label = tr("Corregir el texto")
        elif not said:
            gone = " ".join(" ".join(self._words[c.start:c.end]) for c in removed)
            msg = tr("Se quitará del audio «{0}». No hace falta generar nada.").format(gone)
            label = tr("Eliminar")
        else:
            parts = tr("», «").join(c.text for c in said)
            n = sum(len(c.words) for c in said)
            rest = tr("El resto sigue siendo el audio original.") if n < len(tokenize(text)) else ""
            msg = tr("Se volverá a decir «{0}» ({1}). {2}").format(
                parts, plural(n, "{0} palabra", "{0} palabras"), rest).strip()
        self.plan_lbl.setText(msg)
        needs_voice = bool(said) or plan.empty
        self.replace_btn.setText(label)
        self.replace_btn.setVisible(voice)
        self.replace_btn.setEnabled(bool(text) and (not needs_voice or (self._voice_ok and self._has_profile)))
        self.create_btn.setEnabled(bool(text) and needs_voice)
        self.listen_btn.setVisible(not voice)
        self.use_btn.setVisible(not voice)
        self.text_only_btn.setEnabled(bool(text) and text != " ".join(self._words))

    def _spans(self, changes: list[Any]) -> list[tuple[int, int]]:
        """Posiciones en el texto escrito de las palabras que cambian (en el mismo orden)."""
        raw, spans, pos = self.text.toPlainText(), [], 0
        for c in changes:
            for w in c.words:
                at = raw.find(w, pos)
                if at >= 0:
                    spans.append((at, at + len(w)))
                    pos = at + len(w)
        return spans

    def _submit(self) -> None:
        if self.method != "voice":
            if self.use_btn.isEnabled():
                self._use()
            return
        if not self.replace_btn.isEnabled():
            if not self.create_btn.isHidden() and self.create_btn.isEnabled():
                self._create_profile()
            return
        self.replace_requested.emit(self.value())
        self.accept()

    def _create_profile(self) -> None:
        self.create_profile_requested.emit(self.value())
        self.accept()

    def _text_only(self) -> None:
        self.text_only_requested.emit(self.value())
        self.accept()

    def _restore(self) -> None:
        self.restore_requested.emit()
        self.accept()

    # ------------------------------------------------------------------ candidato (buscar y regrabar)

    def set_candidate(self, candidate: dict[str, Any], label: str) -> None:
        self._candidate = candidate
        self.preview_lbl.setText(label)
        self.preview_lbl.setStyleSheet(f"color: {Palette.ACCENT_PRIMARY};")
        self.listen_btn.setEnabled(True)
        self.use_btn.setEnabled(True)

    def _listen(self) -> None:
        if self._candidate is not None:
            self._play(self._candidate["audio"], self._candidate["sr"])

    def _use(self) -> None:
        if self._candidate is not None:
            cand = dict(self._candidate)
            cand["text"] = cand.get("full_text") or self.value() or cand.get("text", "")
            self.accepted_patch.emit(cand)
            self.accept()

    # ------------------------------------------------------------------ grabar

    def _toggle_record(self) -> None:
        if not self._recorder.recording:
            try:
                self._recorder.start()
            except Exception as exc:  # p. ej. sin permiso de micrófono
                self.rec_status.setText(tr("No se pudo abrir el micrófono: {0}").format(exc))
                return
            self._rec_started = time.monotonic()
            self.rec_btn.setText(tr("■ Parar"))
            self._meter_timer.start()
            self.rec_status.setText(tr("Grabando…"))
        else:
            self._stop_record()

    def _stop_record(self) -> None:
        audio = self._recorder.stop()
        self._meter_timer.stop()
        self.meter.setValue(0)
        self.rec_btn.setText(tr("● Grabar"))
        if audio.size < RECORD_SR * 0.2:
            self.rec_status.setText(tr("La grabación es demasiado corta."))
            return
        peak = float(np.max(np.abs(audio)))
        if peak < 0.01:
            self.rec_status.setText(tr("No se oye nada: revisa el micrófono y el permiso de micrófono de macOS."))
            return
        self.rec_status.setText(tr("Grabado: {0:.1f} s.").format(audio.size / RECORD_SR).replace(".", ",", 1))
        self.set_candidate({"kind": "recorded", "audio": audio, "sr": RECORD_SR, "synthetic": False},
                           tr("Candidato: tu grabación"))

    def _tick(self) -> None:
        level = self._recorder.level
        self.meter.setValue(int(min(100, max(0, (20 * np.log10(level + 1e-9) + 60) / 60 * 100))))
        if time.monotonic() - self._rec_started > MAX_RECORD_S:
            self._stop_record()

    # ------------------------------------------------------------------ reutilizar

    def set_reuse_candidates(self, items: list[dict[str, Any]]) -> None:
        self.reuse_list.clear()
        if not items:
            self.reuse_list.addItem(tr("No aparece en otra parte de la grabación."))
            return
        for it in items:
            item = QListWidgetItem(f"{it['label']}  ·  {', '.join(it['reasons'])}")
            item.setData(Qt.ItemDataRole.UserRole, it)
            self.reuse_list.addItem(item)

    def _reuse_selected(self) -> None:
        item = self.reuse_list.currentItem()
        it = item.data(Qt.ItemDataRole.UserRole) if item else None
        if it:
            self.set_candidate({"kind": "reused", "audio": it["audio"], "sr": it["sr"], "synthetic": False,
                                "reuse_ids": it["ids"], **{k: it[k] for k in ("i0", "i1", "full_text") if it.get(k) is not None}},
                               tr("Candidato: {0}").format(it['label']))

    def reject(self) -> None:
        if self._recorder.recording:
            self._recorder.stop()
        super().reject()
