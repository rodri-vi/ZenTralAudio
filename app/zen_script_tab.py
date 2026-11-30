"""Zen Script: edición profesional del audio desde su transcripción.

La pestaña solo muestra y recoge intenciones; el motor (engine/zenscript) y su
controlador (app/zen_script_controller.py) hacen el trabajo. Tres tipos de
edición, separados a propósito:
- «Corregir texto»: arregla la transcripción; el audio NO cambia.
- Eliminar / mover / duplicar / pausas: cambian el audio (siempre deshacible).
- «Cambiar lo dicho»: doble clic en una palabra o en lo seleccionado; con el perfil de
  voz creado desde el propio audio, buscando la palabra o regrabándola.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPoint, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QPainter,
    QPen,
    QShortcut,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QSlider,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from app.widgets.safe_paint import safe_paint
from app.widgets.transcript_view import TranscriptView
from engine.edit.transcript import DEFAULT_FILLERS

LANGUAGES = [("Automático", None), ("Español", "es"), ("Català", "ca"), ("English", "en")]
MODES = [("Natural", "natural"), ("Preciso", "precise"), ("Profesional", "professional")]
MODE_TIPS = {
    "precise": "Edita exactamente lo seleccionado, con el mínimo de operaciones añadidas.",
    "natural": "Además ajusta pausas al ritmo del hablante, conserva respiraciones, iguala niveles y mantiene el ambiente.",
    "professional": "Todo lo anterior y además conserva colas de sala, busca mejores límites y revisa cada corte.",
}
PAUSE_CHOICES = [
    ("Adaptar al ritmo del hablante", "adapt"),
    ("Cerrar el espacio", "close"),
    ("Mantener la pausa original", "keep"),
    ("Acortar la pausa", "reduce"),
    ("Pausa personalizada…", "custom"),
]


@dataclass(frozen=True)
class Token:
    """Palabra mostrada: presente (con posición en el resultado) o borrada (posición None)."""

    word_id: int
    position: int | None
    text: str
    moved: bool = False
    fixed: bool = False
    warn: bool = False
    patch: str | None = None  # "recorded" | "reused" | "generated"
    pending: bool = False  # se está generando su sustituto


VOICE_HINT = "Doble clic en una palabra, o en lo seleccionado, para cambiar lo que se dijo."


class VoiceResultBar(QFrame):
    """Resultado del último cambio: escucharlo, probar otra versión, comparar o deshacer."""

    listen_requested = Signal()
    another_requested = Signal()
    original_requested = Signal()
    undo_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelSecondary")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 5, 10, 5)
        self.label = QLabel("")
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        row.addWidget(self.label, stretch=1)
        self.listen_btn = QPushButton("▶ Escuchar")
        self.listen_btn.setToolTip("Reproduce la frase con el cambio.")
        self.original_btn = QPushButton("Original")
        self.original_btn.setToolTip("Reproduce la misma frase tal como se grabó.")
        self.another_btn = QPushButton("Otra versión")
        self.another_btn.setToolTip("Cambia a la siguiente versión ya generada o genera más.")
        self.undo_btn = QPushButton("Deshacer")
        self.close_btn = QToolButton()
        self.close_btn.setText("✕")
        self.close_btn.setToolTip("Cerrar este aviso (el cambio se conserva).")
        for btn, signal in ((self.listen_btn, self.listen_requested), (self.original_btn, self.original_requested),
                            (self.another_btn, self.another_requested), (self.undo_btn, self.undo_requested)):
            btn.clicked.connect(signal.emit)
            row.addWidget(btn)
        self.close_btn.clicked.connect(self.hide)
        row.addWidget(self.close_btn)
        self.hide()

    def show_result(self, text: str, detail: str, *, warn: bool = False, synthetic: bool = True) -> None:
        color = Palette.WARNING if warn else Palette.ACCENT_PRIMARY
        mark = "✦ " if synthetic else ""
        extra = f" <span style='color:{Palette.TEXT_SECONDARY}'>· {html.escape(detail)}</span>" if detail else ""
        self.label.setText(f"<b style='color:{color}'>{mark}«{html.escape(text)}»</b>{extra}")
        self.another_btn.setVisible(synthetic)
        self.show()


class EditTimeline(QWidget):
    """Onda del audio editado con uniones (avisos en naranja) y cursor; clic para saltar."""

    seek_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(90)
        self._env: list[float] = []
        self._duration = 0.0
        self._joins: list[tuple[float, bool]] = []
        self._pos = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Audio editado. Las marcas son uniones; en naranja, las que conviene revisar.")

    def set_data(self, envelope: list[float], duration: float, joins: list[tuple[float, bool]]) -> None:
        self._env, self._duration, self._joins = envelope, duration, joins
        self.update()

    def set_position(self, seconds: float) -> None:
        self._pos = seconds
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._duration > 0:
            self.seek_requested.emit(max(0.0, event.position().x() / max(1, self.width()) * self._duration))

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.fillRect(r, Palette.qcolor(Palette.BG_MAIN, 230))
        p.setPen(QPen(QColor(Palette.BORDER)))
        p.drawRect(r)
        if not self._env or self._duration <= 0:
            p.setPen(QColor(Palette.TEXT_SECONDARY))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Transcribe un audio para editarlo desde el texto")
            return
        mid = r.center().y()
        w = r.width()
        n = len(self._env)
        p.setPen(QPen(Palette.qcolor(Palette.ACCENT_PRIMARY, 200), 1))
        for i, v in enumerate(self._env):
            x = r.left() + i / n * w
            h = min(1.0, v) * (r.height() / 2 - 4) if math.isfinite(v) else 0.0
            p.drawLine(int(x), int(mid - h), int(x), int(mid + h))
        for t, warn in self._joins:
            x = r.left() + t / self._duration * w
            p.setPen(QPen(QColor(Palette.WARNING if warn else Palette.ACCENT_SECONDARY), 2 if warn else 1))
            p.drawLine(int(x), int(r.top()), int(x), int(r.bottom()))
        x = r.left() + min(1.0, self._pos / self._duration) * w
        p.setPen(QPen(QColor(Palette.TEXT_PRIMARY), 1.5))
        p.drawLine(int(x), int(r.top()), int(x), int(r.bottom()))


class ZenScriptTab(QWidget):
    """Editor de audio basado en la transcripción."""

    transcribe_requested = Signal(object)  # idioma o None
    seek_requested = Signal(float)  # segundos en el audio que suena
    seek_word_requested = Signal(int)  # posición de palabra en el resultado
    delete_requested = Signal(int, int)  # posiciones [i0, i1)
    restore_requested = Signal(list)  # ids de palabra
    fix_text_requested = Signal(int, str)  # id, texto
    pause_requested = Signal(int, str, object)  # posición, modo, segundos
    cut_block_requested = Signal(int, int)
    paste_block_requested = Signal(int)  # posición destino
    duplicate_requested = Signal(int, int)
    split_requested = Signal(int)
    join_requested = Signal(int)
    fillers_requested = Signal(list)
    shorten_requested = Signal(float, float)
    undo_requested = Signal()
    redo_requested = Signal()
    compare_toggled = Signal(bool)  # True = escuchar el original
    settings_changed = Signal(dict)
    snapshot_requested = Signal(str)
    export_text_requested = Signal(str)  # "txt" | "srt"
    voice_profiles_requested = Signal()  # gestionar perfiles
    create_profile_requested = Signal()  # crear el perfil con el audio cargado
    profile_sample_requested = Signal()  # escuchar la muestra del perfil
    voice_cancel_requested = Signal()
    replace_requested = Signal(int, int, str)  # posiciones [i0, i1) y camino: "voice" | "reuse" | "record"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: list[Token] = []
        self._spans: list[tuple[int, int]] = []
        self._current = -1
        self._has_clip = False
        self._audio_ok = False
        self._voice_busy = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # --- cabecera
        head = QHBoxLayout()
        title = QLabel(
            f'<span style="font-size:20px;font-weight:800;color:{Palette.TEXT_PRIMARY}">Zen</span>'
            f'<span style="font-size:20px;font-weight:800;color:{Palette.ACCENT_PRIMARY}">Script</span>'
        )
        self._transcribe_btn = QPushButton("Transcribir")
        self._transcribe_btn.setObjectName("PrimaryButton")
        self._transcribe_btn.setEnabled(False)
        self._transcribe_btn.clicked.connect(lambda: self.transcribe_requested.emit(self._lang.currentData()))
        self._lang = QComboBox()
        for label, code in LANGUAGES:
            self._lang.addItem(label, code)
        self._status = QLabel("Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión).")
        self._status.setObjectName("SecondaryText")
        self._status.setWordWrap(True)
        self._mode = QComboBox()
        for label, value in MODES:
            self._mode.addItem(label, value)
        self._mode.setToolTip("\n".join(f"{lbl}: {MODE_TIPS[v]}" for lbl, v in MODES))
        self._mode.currentIndexChanged.connect(self._emit_settings)
        self._adv_btn = QPushButton("Avanzado")
        self._adv_btn.setCheckable(True)
        head.addWidget(title)
        head.addSpacing(10)
        head.addWidget(self._transcribe_btn)
        head.addWidget(self._lang)
        head.addWidget(self._status, stretch=1)
        head.addWidget(QLabel("Modo:"))
        head.addWidget(self._mode)
        head.addWidget(self._adv_btn)
        root.addLayout(head)

        # --- barra de herramientas
        bar = QHBoxLayout()
        bar.setSpacing(6)

        def button(text: str, tip: str, slot, shortcut: str | None = None) -> QPushButton:  # noqa: ANN001
            b = QPushButton(text)
            b.setToolTip(tip + (f"  ({QKeySequence(shortcut).toString(QKeySequence.SequenceFormat.NativeText)})"
                                if shortcut else ""))
            b.clicked.connect(slot)
            if shortcut:
                sc = QShortcut(QKeySequence(shortcut), self)
                sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                sc.activated.connect(slot)
            self._edit_buttons.append(b)
            return b

        self._edit_buttons: list[QPushButton] = []
        self._del_btn = button("Eliminar", "Quita lo seleccionado del audio.", self._delete, "Backspace")
        self._restore_btn = button("Recuperar", "Vuelve a poner en su sitio las palabras borradas seleccionadas.",
                                   self._restore)
        self._fix_btn = button("Corregir texto…", "Arregla un error de la transcripción. El audio no cambia.",
                               self._fix_text)
        self._pause_btn = QToolButton()
        self._pause_btn.setText("Pausa ▾")
        self._pause_btn.setToolTip("Pausa tras la palabra seleccionada (o en el hueco de lo eliminado).")
        self._pause_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self._pause_btn)
        for label, value in PAUSE_CHOICES:
            menu.addAction(label, lambda v=value: self._pause(v))
        self._pause_btn.setMenu(menu)
        self._cut_btn = button("Cortar bloque", "Marca lo seleccionado para moverlo.", self._cut_block, "Ctrl+X")
        self._paste_btn = button("Pegar aquí", "Mueve el bloque cortado delante de la palabra seleccionada.",
                                 self._paste_block, "Ctrl+V")
        self._dup_btn = button("Duplicar", "Repite lo seleccionado justo después.", self._duplicate)
        self._split_btn = button("Dividir", "Separa el fragmento tras la palabra seleccionada.", self._split)
        self._join_btn = button("Unir", "Une la palabra seleccionada con la siguiente (sin pausa).", self._join)
        self._undo_btn = button("Deshacer", "Deshace la última edición.", self.undo_requested.emit, "Ctrl+Z")
        self._redo_btn = button("Rehacer", "Rehace la edición deshecha.", self.redo_requested.emit, "Ctrl+Shift+Z")
        self._compare_btn = QPushButton("Escuchando: editado")
        self._compare_btn.setCheckable(True)
        self._compare_btn.setToolTip("Alterna entre el audio editado y el original para comparar.")
        self._compare_btn.toggled.connect(self._on_compare)
        for w in (self._del_btn, self._restore_btn, self._fix_btn, self._pause_btn, self._cut_btn,
                  self._paste_btn, self._dup_btn, self._split_btn, self._join_btn):
            bar.addWidget(w)
        bar.addStretch(1)
        for w in (self._undo_btn, self._redo_btn, self._compare_btn):
            bar.addWidget(w)
        root.addLayout(bar)

        # --- voz: perfil y cambiar lo dicho
        patch = QHBoxLayout()
        patch.setSpacing(6)
        self._create_profile_btn = QPushButton("Crear perfil de voz")
        self._create_profile_btn.setObjectName("PrimaryButton")
        self._create_profile_btn.setToolTip(
            "Aprende la voz de esta grabación con IA, en tu Mac y sin conexión.\n"
            "Después, doble clic en una palabra para cambiar lo que se dijo con esa misma voz.")
        self._create_profile_btn.clicked.connect(self.create_profile_requested.emit)
        self._profile_btn = QToolButton()
        self._profile_btn.setText("Perfil de voz: ninguno")
        self._profile_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._profile_btn.setToolTip("Perfil de voz que se usa para cambiar lo dicho.")
        profile_menu = QMenu(self._profile_btn)
        self._sample_action = profile_menu.addAction("Escuchar una muestra", self.profile_sample_requested.emit)
        profile_menu.addAction("Crear otra vez con este audio…", self.create_profile_requested.emit)
        profile_menu.addAction("Cambiar o gestionar perfiles…", self.voice_profiles_requested.emit)
        self._profile_btn.setMenu(profile_menu)
        self._profile_btn.setVisible(False)
        self._change_btn = QPushButton("Cambiar lo dicho…")
        self._change_btn.setToolTip("Cambia lo que se dijo en lo seleccionado (también con doble clic o Intro).")
        self._change_btn.clicked.connect(lambda: self._replace("voice"))
        self._voice_progress = QProgressBar()
        self._voice_progress.setFixedWidth(140)
        self._voice_progress.setTextVisible(False)
        self._voice_progress.setVisible(False)
        self._voice_status = QLabel(VOICE_HINT)
        self._voice_status.setObjectName("SecondaryText")
        self._voice_status.setWordWrap(True)
        self._voice_status.setMinimumWidth(80)
        self._voice_task: str | None = None  # lo que se está haciendo
        self._voice_note = VOICE_HINT  # lo último que hay que saber
        self._voice_cancel = QToolButton()
        self._voice_cancel.setText("Cancelar")
        self._voice_cancel.setVisible(False)
        self._voice_cancel.clicked.connect(self.voice_cancel_requested.emit)
        for w in (self._create_profile_btn, self._profile_btn, self._change_btn):
            patch.addWidget(w)
        patch.addStretch(1)
        self._fillers_btn = QPushButton("Quitar muletillas")
        self._fillers_btn.clicked.connect(lambda: self.fillers_requested.emit(self._filler_list()))
        self._silence_btn = QPushButton("Acortar silencios")
        self._silence_btn.clicked.connect(
            lambda: self.shorten_requested.emit(self._max_silence.value(), self._keep_silence.value())
        )
        patch.addWidget(self._fillers_btn)
        patch.addWidget(self._silence_btn)
        self._edit_buttons += [self._fillers_btn, self._silence_btn]
        root.addLayout(patch)

        # --- qué está haciendo la voz: fila propia, con todo el ancho, para que el mensaje se lea entero
        voice = QHBoxLayout()
        voice.setSpacing(8)
        voice.addWidget(self._voice_progress)
        voice.addWidget(self._voice_status, stretch=1)
        voice.addWidget(self._voice_cancel)
        root.addLayout(voice)

        # --- panel avanzado
        self._adv = QFrame()
        self._adv.setObjectName("PanelSecondary")
        adv = QHBoxLayout(self._adv)
        adv.setContentsMargins(10, 6, 10, 6)
        self._leveling = QCheckBox("Nivelar volumen")
        self._leveling.setChecked(True)
        self._breaths = QCheckBox("Conservar respiraciones")
        self._breaths.setChecked(True)
        self._ambience = QCheckBox("Mantener el ambiente")
        self._ambience.setChecked(True)
        self._xfade = QSlider(Qt.Orientation.Horizontal)
        self._xfade.setRange(50, 200)
        self._xfade.setValue(100)
        self._xfade.setToolTip("Duración relativa de los fundidos en pausas (50 %–200 %).")
        self._timing = QSlider(Qt.Orientation.Horizontal)
        self._timing.setRange(0, 100)
        self._timing.setValue(100)
        self._timing.setToolTip("Cuánto se adaptan las pausas al ritmo del hablante.")
        self._fillers = QLineEdit(", ".join(DEFAULT_FILLERS["es"]))
        self._fillers.setToolTip("Muletillas a quitar, separadas por comas.")
        self._max_silence = QDoubleSpinBox()
        self._max_silence.setRange(0.3, 10.0)
        self._max_silence.setValue(1.0)
        self._max_silence.setSuffix(" s")
        self._keep_silence = QDoubleSpinBox()
        self._keep_silence.setRange(0.1, 5.0)
        self._keep_silence.setValue(0.5)
        self._keep_silence.setSuffix(" s")
        for w in (self._leveling, self._breaths, self._ambience):
            w.toggled.connect(self._emit_settings)
        for s in (self._xfade, self._timing):
            s.valueChanged.connect(self._emit_settings)
        adv.addWidget(self._leveling)
        adv.addWidget(self._breaths)
        adv.addWidget(self._ambience)
        adv.addWidget(QLabel("Fundidos:"))
        adv.addWidget(self._xfade)
        adv.addWidget(QLabel("Adaptar pausas:"))
        adv.addWidget(self._timing)
        adv.addWidget(QLabel("Muletillas:"))
        adv.addWidget(self._fillers, stretch=1)
        adv.addWidget(QLabel("Silencios >"))
        adv.addWidget(self._max_silence)
        adv.addWidget(QLabel("→"))
        adv.addWidget(self._keep_silence)
        self._adv.setVisible(False)
        self._adv_btn.toggled.connect(self._adv.setVisible)
        root.addWidget(self._adv)

        # --- resultado del último cambio
        self.result_bar = VoiceResultBar()
        root.addWidget(self.result_bar)

        # --- texto
        self._text = TranscriptView()
        self._text.anchorClicked.connect(self._on_anchor)
        self._text.edit_requested.connect(self._on_edit_requested)
        self._text.menu_requested.connect(self._show_menu)
        self._text.setStyleSheet(f"font-size: 16px; background: {Palette.BG_MAIN};")
        self._text.selectionChanged.connect(self._refresh_buttons)
        root.addWidget(self._text, stretch=1)

        # --- línea de tiempo y avisos
        self.timeline = EditTimeline()
        self.timeline.seek_requested.connect(self.seek_requested.emit)
        root.addWidget(self.timeline)
        foot = QHBoxLayout()
        self._summary = QLabel("")
        self._summary.setObjectName("SecondaryText")
        self._summary.setWordWrap(True)
        self._warnings = QComboBox()
        self._warnings.setMinimumWidth(320)
        self._warnings.setToolTip("Uniones que conviene escuchar. Elige una para ir a ella.")
        self._warnings.activated.connect(self._on_warning)
        self._snapshot_btn = QPushButton("Guardar versión…")
        self._snapshot_btn.clicked.connect(self._snapshot)
        self._txt_btn = QPushButton("Texto…")
        self._txt_btn.clicked.connect(lambda: self.export_text_requested.emit("txt"))
        self._srt_btn = QPushButton("Subtítulos…")
        self._srt_btn.clicked.connect(lambda: self.export_text_requested.emit("srt"))
        foot.addWidget(self._summary, stretch=1)
        foot.addWidget(self._warnings)
        foot.addWidget(self._snapshot_btn)
        foot.addWidget(self._txt_btn)
        foot.addWidget(self._srt_btn)
        root.addLayout(foot)
        self._warning_times: list[float] = []
        self._refresh_buttons()

    # ------------------------------------------------------------------ estado externo

    def set_audio_available(self, available: bool) -> None:
        self._audio_ok = available
        self._transcribe_btn.setEnabled(available)
        if not available:
            self.set_tokens([], "")
            self.timeline.set_data([], 0.0, [])
            self._status.setText("Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión).")
        self._refresh_buttons()

    def set_engine_status(self, available: bool, detail: str) -> None:
        if not available:
            self._transcribe_btn.setEnabled(False)
            self._status.setText(detail)

    def set_status(self, text: str) -> None:
        self._status.setText(text)

    def set_busy(self, message: str) -> None:
        self._status.setText(message)
        self._transcribe_btn.setEnabled(False)

    def set_history(self, can_undo: bool, can_redo: bool) -> None:
        self._undo_btn.setEnabled(can_undo)
        self._redo_btn.setEnabled(can_redo)

    def set_clipboard(self, has_block: bool) -> None:
        self._has_clip = has_block
        self._refresh_buttons()

    def set_warnings(self, items: list[tuple[float, str]]) -> None:
        self._warnings.clear()
        self._warning_times = [t for t, _ in items]
        if items:
            for t, text in items:
                self._warnings.addItem(text, t)
            self._warnings.setPlaceholderText(f"{len(items)} unión(es) a revisar")
            self._warnings.setCurrentIndex(-1)
        else:
            self._warnings.setPlaceholderText("Sin avisos en las uniones")

    def set_profile_name(self, name: str | None, detail: str = "", *, has_sample: bool = False) -> None:
        self._profile_btn.setText(f"✦ Voz: {name} ▾" if name else "Perfil de voz: ninguno")
        self._profile_btn.setToolTip("Perfil de voz que se usa para cambiar lo dicho." + (f"\n{detail}" if detail else ""))
        self._profile_btn.setVisible(name is not None)
        self._create_profile_btn.setVisible(name is None)
        self._sample_action.setEnabled(has_sample)

    def set_voice_progress(self, message: str | None, fraction: float = -1.0) -> None:
        """Trabajo de voz en curso (``None``: terminado). ``fraction`` < 0: sin porcentaje."""
        busy = message is not None
        self._voice_busy = busy
        self._voice_progress.setVisible(busy)
        self._voice_cancel.setVisible(busy)
        if busy and not self._voice_task:
            self._voice_note = ""  # empieza otra cosa: lo anterior ya no interesa
        elif not busy:
            self._voice_note = VOICE_HINT
        self._voice_task = message
        self._show_voice_status()
        if busy:
            self._voice_progress.setRange(0, 0 if fraction < 0 else 100)
            if fraction >= 0:
                self._voice_progress.setValue(int(round(fraction * 100)))
        self._refresh_buttons()

    def set_voice_message(self, message: str) -> None:
        self._voice_note = message
        self._show_voice_status()

    def _show_voice_status(self) -> None:
        """Lo que se está haciendo no lo tapa un aviso: se ven los dos."""
        self._voice_status.setText("  ·  ".join(t for t in (self._voice_task, self._voice_note) if t))

    def set_summary(self, text: str) -> None:
        self._summary.setText(text)

    def settings(self) -> dict[str, Any]:
        return {
            "mode": self._mode.currentData(),
            "leveling": self._leveling.isChecked(),
            "keep_breaths": self._breaths.isChecked(),
            "room_tone": self._ambience.isChecked(),
            "crossfade_scale": self._xfade.value() / 100.0,
            "timing_strength": self._timing.value() / 100.0,
        }

    def apply_settings(self, values: dict[str, Any]) -> None:
        widgets = (self._mode, self._leveling, self._breaths, self._ambience, self._xfade, self._timing)
        for w in widgets:
            w.blockSignals(True)
        try:
            self._mode.setCurrentIndex(max(0, self._mode.findData(values.get("mode", "natural"))))
            self._leveling.setChecked(bool(values.get("leveling", True)))
            self._breaths.setChecked(bool(values.get("keep_breaths", True)))
            self._ambience.setChecked(bool(values.get("room_tone", True)))
            self._xfade.setValue(int(round(float(values.get("crossfade_scale", 1.0)) * 100)))
            self._timing.setValue(int(round(float(values.get("timing_strength", 1.0)) * 100)))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def set_language_fillers(self, language: str | None) -> None:
        defaults = {", ".join(v) for v in DEFAULT_FILLERS.values()}
        if language in DEFAULT_FILLERS and self._fillers.text().strip() in defaults:
            self._fillers.setText(", ".join(DEFAULT_FILLERS[language]))

    # ------------------------------------------------------------------ texto

    def set_tokens(self, tokens: list[Token], status: str) -> None:
        """Pinta la transcripción: presentes, borradas (tachadas), movidas, corregidas y avisos."""
        self._tokens = list(tokens)
        self._current = -1
        parts = []
        for i, tok in enumerate(tokens):
            text = html.escape(tok.text)
            style = f"color:{Palette.TEXT_PRIMARY};text-decoration:none;"
            if tok.position is None:
                style = f"color:{Palette.TEXT_SECONDARY};text-decoration:line-through;"
            elif tok.patch == "generated":
                style = f"color:{Palette.ACCENT_PRIMARY};font-style:italic;text-decoration:none;"
                text = f"✦{text}"
            elif tok.patch:
                style = f"color:{Palette.WARNING};text-decoration:none;"
            elif tok.moved:
                style = f"color:{Palette.ACCENT_SECONDARY};text-decoration:none;"
            if tok.pending:
                style = f"color:{Palette.ACCENT_SECONDARY};font-style:italic;text-decoration:none;"
                text = f"{text}…"
            if tok.fixed:
                style += f"border-bottom:1px solid {Palette.ACCENT_PRIMARY};font-style:italic;"
            if tok.warn:
                style += f"background-color:{Palette.qcolor(Palette.WARNING, 60).name(QColor.NameFormat.HexArgb)};"
            parts.append(f'<a href="t:{i}" style="{style}">{text}</a>')
            if tok.text.endswith((".", "?", "!")) and i + 1 < len(tokens) and tok.position is not None:
                parts.append("<br>")
        self._text.setHtml(f'<div style="font-size:16px; line-height:150%">{" ".join(parts)}</div>')
        plain = self._text.toPlainText()
        self._spans = []
        cursor = 0
        for tok in tokens:
            pos = plain.find(tok.text, cursor)
            if pos < 0:
                pos = cursor
            self._spans.append((pos, pos + len(tok.text)))
            cursor = pos + len(tok.text)
        if status:
            self._status.setText(status)
        self._transcribe_btn.setEnabled(self._audio_ok)
        self._refresh_buttons()

    def highlight_position(self, position: int | None) -> None:
        """Resalta la palabra que suena (``position`` en el orden de salida)."""
        idx = next((i for i, t in enumerate(self._tokens) if t.position == position), -1) if position is not None else -1
        if idx == self._current or idx < 0:
            return
        self._current = idx
        start, end = self._spans[idx]
        cur = QTextCursor(self._text.document())
        cur.setPosition(start)
        cur.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        sel = QTextEdit.ExtraSelection()
        sel.cursor = cur
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(Palette.ACCENT_SECONDARY))
        fmt.setForeground(QColor("#FFFFFF"))
        sel.format = fmt
        self._text.setExtraSelections([sel])
        if self.isVisible() and not self._text.textCursor().hasSelection():
            view = QTextCursor(self._text.document())
            view.setPosition(start)
            self._text.setTextCursor(view)
            self._text.ensureCursorVisible()

    def selected_tokens(self) -> list[int]:
        """Índices de token cubiertos por la selección de texto (o el último clicado)."""
        cur = self._text.textCursor()
        if cur.hasSelection():
            a, b = cur.selectionStart(), cur.selectionEnd()
            return [i for i, (s, e) in enumerate(self._spans) if s < b and e > a]
        return [self._clicked] if getattr(self, "_clicked", None) is not None else []

    def language(self) -> str | None:
        """Idioma elegido para transcribir (``None``: automático)."""
        return self._lang.currentData()

    def selected_positions(self) -> tuple[int, int] | None:
        return self._selected_positions() if self._tokens else None

    def _selected_positions(self) -> tuple[int, int] | None:
        pos = [self._tokens[i].position for i in self.selected_tokens() if self._tokens[i].position is not None]
        return (min(pos), max(pos) + 1) if pos else None

    def _selected_deleted_ids(self) -> list[int]:
        return [self._tokens[i].word_id for i in self.selected_tokens() if self._tokens[i].position is None]

    # ------------------------------------------------------------------ acciones

    def _on_anchor(self, url: QUrl) -> None:
        target = url.toString()
        if not target.startswith("t:"):
            return
        idx = int(target[2:])
        if not 0 <= idx < len(self._tokens):
            return
        self._clicked = idx
        tok = self._tokens[idx]
        if tok.position is not None:
            self.seek_word_requested.emit(tok.position)
        self._refresh_buttons()

    def _delete(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.delete_requested.emit(*sel)

    def _restore(self) -> None:
        ids = self._selected_deleted_ids()
        if ids:
            self.restore_requested.emit(ids)

    def _fix_text(self) -> None:
        idx = self.selected_tokens()
        if not idx:
            return
        tok = self._tokens[idx[0]]
        text, ok = QInputDialog.getText(
            self, "Corregir la transcripción",
            "Texto correcto (solo cambia la transcripción; el audio no se toca):", text=tok.text,
        )
        if ok and text.strip():
            self.fix_text_requested.emit(tok.word_id, text.strip())

    def _pause(self, mode: str) -> None:
        sel = self._selected_positions()
        if not sel:
            return
        seconds = None
        if mode == "custom":
            seconds, ok = QInputDialog.getDouble(self, "Pausa personalizada", "Duración de la pausa (s):", 0.5, 0.0,
                                                 10.0, 2)
            if not ok:
                return
        self.pause_requested.emit(sel[1] - 1, mode, seconds)

    def _cut_block(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.cut_block_requested.emit(*sel)

    def _paste_block(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.paste_block_requested.emit(sel[0])

    def _duplicate(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.duplicate_requested.emit(*sel)

    def _split(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.split_requested.emit(sel[1] - 1)

    def _join(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.join_requested.emit(sel[1] - 1)

    def _replace(self, method: str) -> None:
        sel = self._selected_positions()
        if sel:
            self.replace_requested.emit(sel[0], sel[1], method)

    def _on_edit_requested(self, start: int, end: int) -> None:
        """Doble clic o Intro: cambiar la palabra (``start == end``) o todo lo seleccionado."""
        if start == end:
            idx = [i for i, (a, b) in enumerate(self._spans) if a <= start <= b][:1]
            if not idx and self._spans:  # p. ej. sobre la marca ✦ que precede a lo generado
                near = min(range(len(self._spans)),
                           key=lambda i: min(abs(self._spans[i][0] - start), abs(self._spans[i][1] - start)))
                a, b = self._spans[near]
                idx = [near] if min(abs(a - start), abs(b - start)) <= 2 else []
        else:
            idx = [i for i, (a, b) in enumerate(self._spans) if a < end and b > start]
        if not idx:
            return
        self._clicked = idx[0]
        pos = [self._tokens[i].position for i in idx if self._tokens[i].position is not None]
        if not pos:
            self.set_status("Esa palabra está eliminada: usa «Recuperar» para volver a tenerla.")
            return
        if any(self._tokens[i].pending for i in idx):
            self.set_status("Ese cambio se está generando todavía.")
            return
        self.replace_requested.emit(min(pos), max(pos) + 1, "voice")

    def _show_menu(self, where: QPoint) -> None:
        menu = QMenu(self)
        sel = self._selected_positions()
        change = menu.addAction("Cambiar lo dicho…", lambda: self._replace("voice"))
        reuse = menu.addAction("Buscar palabra original…", lambda: self._replace("reuse"))
        record = menu.addAction("Regrabar con micrófono…", lambda: self._replace("record"))
        for act in (change, reuse, record):
            act.setEnabled(sel is not None)
        menu.addSeparator()
        menu.addAction("Corregir solo el texto…", self._fix_text).setEnabled(bool(self.selected_tokens()))
        menu.addAction("Eliminar", self._delete).setEnabled(sel is not None)
        menu.addAction("Recuperar", self._restore).setEnabled(bool(self._selected_deleted_ids()))
        menu.exec(where)

    def _on_compare(self, original: bool) -> None:
        self._compare_btn.setText("Escuchando: original" if original else "Escuchando: editado")
        self.compare_toggled.emit(original)

    def set_compare(self, original: bool) -> None:
        self._compare_btn.blockSignals(True)
        self._compare_btn.setChecked(original)
        self._compare_btn.setText("Escuchando: original" if original else "Escuchando: editado")
        self._compare_btn.blockSignals(False)

    def _on_warning(self, index: int) -> None:
        if 0 <= index < len(self._warning_times):
            self.seek_requested.emit(max(0.0, self._warning_times[index] - 1.0))

    def _snapshot(self) -> None:
        name, ok = QInputDialog.getText(self, "Guardar versión", "Nombre de la versión:")
        if ok and name.strip():
            self.snapshot_requested.emit(name.strip())

    def _filler_list(self) -> list[str]:
        from engine.edit.transcript import parse_filler_list

        return parse_filler_list(self._fillers.text())

    def _emit_settings(self) -> None:
        self.settings_changed.emit(self.settings())

    def _refresh_buttons(self) -> None:
        has_words = bool(self._tokens)
        sel = self._selected_positions() if has_words else None
        deleted = bool(self._selected_deleted_ids()) if has_words else False
        for b in self._edit_buttons:
            b.setEnabled(has_words)
        self._del_btn.setEnabled(sel is not None)
        self._restore_btn.setEnabled(deleted)
        self._fix_btn.setEnabled(bool(self.selected_tokens()) if has_words else False)
        self._pause_btn.setEnabled(sel is not None)
        self._cut_btn.setEnabled(sel is not None)
        self._paste_btn.setEnabled(sel is not None and self._has_clip)
        self._dup_btn.setEnabled(sel is not None)
        self._split_btn.setEnabled(sel is not None)
        self._join_btn.setEnabled(sel is not None)
        self._compare_btn.setEnabled(has_words)
        self._change_btn.setEnabled(sel is not None)
        self._create_profile_btn.setEnabled(self._audio_ok and not self._voice_busy)
        for b in (self._snapshot_btn, self._txt_btn, self._srt_btn):
            b.setEnabled(has_words)
