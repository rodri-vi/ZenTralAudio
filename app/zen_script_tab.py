"""Zen Script: edición profesional del audio desde su transcripción.

La pestaña solo muestra y recoge intenciones; el motor (engine/zenscript) y su
controlador (app/zen_script_controller.py) hacen el trabajo. Tres tipos de
edición, separados a propósito:
- «Corregir texto»: arregla la transcripción; el audio NO cambia.
- Eliminar / mover / duplicar / pausas: cambian el audio (siempre deshacible).
- «Cambiar lo dicho»: doble clic en una palabra o en lo seleccionado; con el perfil de
  voz creado desde el propio audio, buscando la palabra o regrabándola.

La pestaña enseña el texto y poco más: todas las acciones son comandos (``command``) que
``app.menus`` coloca en el menú Editar, con su atajo, y que también salen con clic derecho.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPoint, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QKeySequence,
    QPainter,
    QPen,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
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

from app.theme import Palette, set_button_look
from app.widgets.safe_paint import safe_paint
from app.widgets.transcript_view import TranscriptView
from core.i18n import plural, tr
from engine.edit.transcript import DEFAULT_FILLERS, DISCOURSE_FILLERS

LANGUAGES = [(tr("Automático"), None), ("Español", "es"), ("Català", "ca"), ("English", "en")]
MODES = [(tr("Natural"), "natural"), (tr("Preciso"), "precise"), (tr("Profesional"), "professional")]
MODE_TIPS = {
    "precise": tr("Edita exactamente lo seleccionado, con el mínimo de operaciones añadidas."),
    "natural": tr("Además ajusta pausas al ritmo del hablante, conserva respiraciones, iguala niveles y mantiene el ambiente."),
    "professional": tr("Todo lo anterior y además conserva colas de sala, busca mejores límites y revisa cada corte."),
}
PAUSE_CHOICES = [
    (tr("Adaptar al ritmo del hablante"), "adapt"),
    (tr("Cerrar el espacio"), "close"),
    (tr("Mantener la pausa original"), "keep"),
    (tr("Acortar la pausa"), "reduce"),
    (tr("Pausa personalizada…"), "custom"),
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
    mark: str | None = None  # titubeo: "filler" | "repeat" | "stutter" | "drawn"
    fix: str | None = None  # corrección propuesta: "change" (cambia) | "drop" (sobra) | "new" (texto nuevo)
    correction: int = -1  # cuál
    reason: str = ""


# Cómo se ve cada titubeo: color del fondo y explicación al pasar el ratón.
MARKS = {
    "filler": ("#2FA39A", tr("Muletilla")),
    "repeat": ("#7C6BD6", tr("Se repite justo después")),
    "stutter": ("#E5533F", tr("Atasco: palabra empezada y no terminada")),
    "drawn": ("#D4AF37", tr("Palabra arrastrada")),
}


def default_fillers(language: str) -> str:
    return ", ".join([*DEFAULT_FILLERS[language], *DISCOURSE_FILLERS.get(language, [])])


VOICE_HINT = (tr("Doble clic en una palabra, o en lo seleccionado, para cambiar lo que se dijo. "
              "Lo demás, en el menú Editar o con clic derecho."))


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
        self.listen_btn = QPushButton(tr("▶ Escuchar"))
        self.listen_btn.setToolTip(tr("Reproduce la frase con el cambio."))
        self.original_btn = QPushButton(tr("Original"))
        self.original_btn.setToolTip(tr("Reproduce la misma frase tal como se grabó."))
        self.another_btn = QPushButton(tr("Otra versión"))
        self.another_btn.setToolTip(tr("Cambia a la siguiente versión ya generada o genera más."))
        self.undo_btn = QPushButton(tr("Deshacer"))
        self.close_btn = QToolButton()
        self.close_btn.setText("✕")
        self.close_btn.setToolTip(tr("Cerrar este aviso (el cambio se conserva)."))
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
        said = tr("«{0}»").format(html.escape(text))
        self.label.setText(f"<b style='color:{color}'>{mark}{said}</b>{extra}")
        self.another_btn.setVisible(synthetic)
        self.show()


NEW_TEXT = "#3DA35D"  # texto que se propone


class CorrectionsBar(QFrame):
    """Correcciones propuestas: arreglar el audio para que las diga, o descartarlas."""

    fix_requested = Signal()
    discard_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelSecondary")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 5, 10, 5)
        self.label = QLabel("")
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        row.addWidget(self.label, stretch=1)
        self.fix_btn = QPushButton(tr("Arreglar el audio"))
        self.fix_btn.setObjectName("PrimaryButton")
        self.fix_btn.setToolTip(tr("Elimina lo que sobra y vuelve a decir lo que cambia, con el perfil de voz.\n"
                                "Después, cada arreglo se puede escuchar, repetir o deshacer."))
        self.fix_btn.clicked.connect(self.fix_requested.emit)
        self.discard_btn = QPushButton(tr("Descartar todo"))
        self.discard_btn.clicked.connect(self.discard_requested.emit)
        row.addWidget(self.fix_btn)
        row.addWidget(self.discard_btn)
        self.hide()

    def set_counts(self, removed: int, said: int) -> None:
        total = removed + said
        self.setVisible(total > 0)
        parts = []
        if said:
            parts.append(plural(said, "{0} se vuelve a decir", "{0} se vuelven a decir"))
        if removed:
            parts.append(plural(removed, "{0} se quita", "{0} se quitan"))
        proposed = plural(total, "{0} corrección propuesta", "{0} correcciones propuestas")
        self.label.setText(f"<b style='color:{NEW_TEXT}'>✎ {proposed}</b> "
                           f"<span style='color:{Palette.TEXT_SECONDARY}'>· {' · '.join(parts)}</span>")


class EditSettingsDialog(QDialog):
    """Opciones del editor: se aplican al momento."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Opciones del editor"))
        self.setMinimumWidth(520)
        self.mode = QComboBox()
        for label, value in MODES:
            self.mode.addItem(label, value)
        self._mode_tip = QLabel("")
        self._mode_tip.setObjectName("SecondaryText")
        self._mode_tip.setWordWrap(True)
        self.leveling = QCheckBox(tr("Nivelar volumen"))
        self.breaths = QCheckBox(tr("Conservar respiraciones"))
        self.ambience = QCheckBox(tr("Mantener el ambiente"))
        for box in (self.leveling, self.breaths, self.ambience):
            box.setChecked(True)
        self.xfade = QSlider(Qt.Orientation.Horizontal)
        self.xfade.setRange(50, 200)
        self.xfade.setValue(100)
        self.xfade.setToolTip(tr("Duración relativa de los fundidos en pausas (50 %–200 %)."))
        self.timing = QSlider(Qt.Orientation.Horizontal)
        self.timing.setRange(0, 100)
        self.timing.setValue(100)
        self.timing.setToolTip(tr("Cuánto se adaptan las pausas al ritmo del hablante."))
        self.fillers = QLineEdit(default_fillers("es"))
        self.fillers.setToolTip(tr("Lo que se marca y se quita, separado por comas. Las que también son palabras normales\n"
                                "(«bueno», «o sea»…) solo cuentan cuando van sueltas, entre comas o pausas."))
        self.fillers.editingFinished.connect(self.changed.emit)
        self.max_silence = QDoubleSpinBox()
        self.max_silence.setRange(0.3, 10.0)
        self.max_silence.setValue(1.0)
        self.max_silence.setSuffix(" s")
        self.keep_silence = QDoubleSpinBox()
        self.keep_silence.setRange(0.1, 5.0)
        self.keep_silence.setValue(0.5)
        self.keep_silence.setSuffix(" s")
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        form = QFormLayout()
        form.setSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.addRow(tr("Modo:"), self.mode)
        form.addRow("", self._mode_tip)
        for box in (self.leveling, self.breaths, self.ambience):
            form.addRow("", box)
        form.addRow(tr("Fundidos:"), self.xfade)
        form.addRow(tr("Adaptar pausas:"), self.timing)
        form.addRow(tr("Muletillas:"), self.fillers)
        silences = QHBoxLayout()
        silences.addWidget(QLabel(tr("los de más de")))
        silences.addWidget(self.max_silence)
        silences.addWidget(QLabel(tr("se dejan en")))
        silences.addWidget(self.keep_silence)
        silences.addStretch(1)
        form.addRow(tr("Silencios:"), silences)
        layout.addLayout(form)
        buttons = QDialogButtonBox()
        done = buttons.addButton(tr("Listo"), QDialogButtonBox.ButtonRole.AcceptRole)
        done.setObjectName("PrimaryButton")
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.mode.currentIndexChanged.connect(self._on_change)
        for w in (self.leveling, self.breaths, self.ambience):
            w.toggled.connect(self._on_change)
        for w in (self.xfade, self.timing):
            w.valueChanged.connect(self._on_change)
        self._show_mode()

    def _show_mode(self) -> None:
        self._mode_tip.setText(MODE_TIPS[self.mode.currentData()])

    def _on_change(self) -> None:
        self._show_mode()
        self.changed.emit()

    def settings(self) -> dict[str, Any]:
        return {
            "mode": self.mode.currentData(),
            "leveling": self.leveling.isChecked(),
            "keep_breaths": self.breaths.isChecked(),
            "room_tone": self.ambience.isChecked(),
            "crossfade_scale": self.xfade.value() / 100.0,
            "timing_strength": self.timing.value() / 100.0,
        }

    def apply(self, values: dict[str, Any]) -> None:
        widgets = (self.mode, self.leveling, self.breaths, self.ambience, self.xfade, self.timing)
        for w in widgets:
            w.blockSignals(True)
        try:
            self.mode.setCurrentIndex(max(0, self.mode.findData(values.get("mode", "natural"))))
            self.leveling.setChecked(bool(values.get("leveling", True)))
            self.breaths.setChecked(bool(values.get("keep_breaths", True)))
            self.ambience.setChecked(bool(values.get("room_tone", True)))
            self.xfade.setValue(int(round(float(values.get("crossfade_scale", 1.0)) * 100)))
            self.timing.setValue(int(round(float(values.get("timing_strength", 1.0)) * 100)))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._show_mode()

    def set_language(self, language: str | None) -> None:
        defaults = {default_fillers(code) for code in DEFAULT_FILLERS}
        if language in DEFAULT_FILLERS and self.fillers.text().strip() in defaults:
            self.fillers.setText(default_fillers(language))

    def silences(self) -> tuple[float, float]:
        return self.max_silence.value(), self.keep_silence.value()

    def filler_list(self) -> list[str]:
        from engine.edit.transcript import parse_filler_list

        return parse_filler_list(self.fillers.text())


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
        self.setToolTip(tr("Audio editado. Las marcas son uniones; en naranja, las que conviene revisar."))

    def set_data(self, envelope: list[float], duration: float, joins: list[tuple[float, bool]]) -> None:
        self._env, self._duration, self._joins = envelope, duration, joins
        self.setVisible(bool(envelope))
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
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(Palette.PANEL_PRIMARY))
        p.drawRoundedRect(r, 8, 8)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if not self._env or self._duration <= 0:
            p.setPen(QColor(Palette.TEXT_SECONDARY))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, tr("Transcribe un audio para editarlo desde el texto"))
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
    slips_requested = Signal()  # quitar repeticiones y atascos
    correct_requested = Signal()  # proponer correcciones del texto
    fix_audio_requested = Signal()  # aplicarlas al audio
    discard_corrections_requested = Signal()
    correction_requested = Signal(str, int)  # "edit" | "drop" | "fix", cuál
    propose_requested = Signal(int, int)  # apuntar otro texto para [i0, i1)
    shorten_requested = Signal(float, float)
    undo_requested = Signal()
    redo_requested = Signal()
    compare_toggled = Signal(bool)  # True = escuchar el original
    settings_changed = Signal(dict)
    snapshot_requested = Signal(str)
    versions_requested = Signal()
    export_text_requested = Signal(str)  # "txt" | "srt"
    voice_profiles_requested = Signal()  # gestionar perfiles
    create_profile_requested = Signal()  # crear el perfil con el audio cargado
    profile_sample_requested = Signal()  # escuchar la muestra del perfil
    voice_cancel_requested = Signal()
    replace_requested = Signal(int, int, str)  # posiciones [i0, i1) y camino: "voice" | "reuse" | "record"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: list[Token] = []
        self._clicked: int | None = None
        self._spans: list[tuple[int, int]] = []
        self._current = -1
        self._has_clip = False
        self._can_undo = self._can_redo = False
        self._active = True
        self._setting_compare = False
        self._has_profile = self._has_sample = False
        self._commands: dict[str, QAction] = {}
        self._shortcuts: dict[str, str] = {}
        self._audio_ok = False
        self._voice_busy = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 12)
        root.setSpacing(8)

        # --- cabecera
        head = QHBoxLayout()
        title = QLabel("ZenScript")
        title.setObjectName("FileTitle")
        self._transcribe_btn = QPushButton(tr("Transcribir"))
        self._transcribe_btn.setObjectName("PrimaryButton")
        self._transcribe_btn.setEnabled(False)
        self._transcribe_btn.clicked.connect(lambda: self.transcribe_requested.emit(self._lang.currentData()))
        self._lang = QComboBox()
        for label, code in LANGUAGES:
            self._lang.addItem(label, code)
        self._correct_btn = QPushButton(tr("Corregir texto"))
        self._correct_btn.setToolTip(tr("Propone correcciones gramaticales y quitar lo que sobra (o solo de lo seleccionado).\n"
                                     "El audio no cambia hasta que pulses «Arreglar el audio»."))
        self._correct_btn.setEnabled(False)
        self._correct_btn.clicked.connect(self.correct_requested.emit)
        self._status = QLabel(tr("Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión)."))
        self._status.setObjectName("SecondaryText")
        self._status.setWordWrap(True)
        self._profile_label = QLabel("")
        self._profile_label.setVisible(False)
        self._original_badge = QToolButton()
        self._original_badge.setText(tr("Escuchando el original · volver al editado"))
        self._original_badge.setToolTip(tr("Suena el audio sin editar. Pulsa para volver a oír tus cambios."))
        self._original_badge.clicked.connect(lambda: self.command("compare").setChecked(False))
        self._original_badge.setVisible(False)
        head.addWidget(title)
        head.addSpacing(10)
        head.addWidget(self._transcribe_btn)
        head.addWidget(self._lang)
        head.addWidget(self._correct_btn)
        head.addWidget(self._status, stretch=1)
        head.addWidget(self._original_badge)
        head.addWidget(self._profile_label)
        root.addLayout(head)

        self._build_commands()

        # --- qué está haciendo la voz: fila propia, con todo el ancho, para que el mensaje se lea entero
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
        self._voice_cancel.setText(tr("Cancelar"))
        self._voice_cancel.setVisible(False)
        self._voice_cancel.clicked.connect(self.voice_cancel_requested.emit)
        voice = QHBoxLayout()
        voice.setSpacing(8)
        voice.addWidget(self._voice_progress)
        voice.addWidget(self._voice_status, stretch=1)
        voice.addWidget(self._voice_cancel)
        root.addLayout(voice)

        self._dialog = EditSettingsDialog(self)
        self._dialog.changed.connect(self._emit_settings)

        # --- resultado del último cambio
        self.result_bar = VoiceResultBar()
        root.addWidget(self.result_bar)
        self.corrections_bar = CorrectionsBar()
        self.corrections_bar.fix_requested.connect(self.fix_audio_requested.emit)
        self.corrections_bar.discard_requested.connect(self.discard_corrections_requested.emit)
        root.addWidget(self.corrections_bar)
        self._corrections = 0

        # --- texto
        self._text = TranscriptView()
        self._text.anchorClicked.connect(self._on_anchor)
        self._text.edit_requested.connect(self._on_edit_requested)
        self._text.menu_requested.connect(self._show_menu)
        self._text.setStyleSheet(
            f"QTextBrowser {{ font-size: 17px; background: {Palette.PANEL_PRIMARY}; border: none; border-radius: 10px; }}")
        self._text.set_invitation(tr("Pulsa «Transcribir» para editar el audio desde el texto"))
        self._text.selectionChanged.connect(self._refresh_buttons)
        root.addWidget(self._text, stretch=1)

        # --- leyenda de titubeos
        self._marks_label = QLabel("")
        self._marks_label.setTextFormat(Qt.TextFormat.RichText)
        self._marks_label.setObjectName("SecondaryText")
        self._marks_label.setToolTip(tr("Titubeos detectados. Se quitan con Editar > Quitar muletillas (⇧⌘M) y\n"
                                     "Editar > Quitar repeticiones y atascos (⇧⌘R)."))
        self._marks_label.setVisible(False)
        root.addWidget(self._marks_label)

        # --- línea de tiempo y avisos
        self.timeline = EditTimeline()
        self.timeline.hide()
        self.timeline.seek_requested.connect(self.seek_requested.emit)
        root.addWidget(self.timeline)
        foot = QHBoxLayout()
        self._summary = QLabel("")
        self._summary.setObjectName("SecondaryText")
        self._summary.setWordWrap(True)
        self._warnings = QComboBox()
        self._warnings.setMinimumWidth(320)
        self._warnings.setToolTip(tr("Uniones que conviene escuchar. Elige una para ir a ella."))
        self._warnings.activated.connect(self._on_warning)
        foot.addWidget(self._summary, stretch=1)
        self._warnings.setVisible(False)
        foot.addWidget(self._warnings)
        root.addLayout(foot)
        self._warning_times: list[float] = []
        self._show_voice_status()
        self._refresh_buttons()

    # ------------------------------------------------------------------ estado externo

    def set_audio_available(self, available: bool) -> None:
        self._audio_ok = available
        self._transcribe_btn.setEnabled(available)
        if not available:
            self.set_tokens([], "")
            self.set_marks({})
            self.timeline.set_data([], 0.0, [])
            self._status.setText(tr("Carga un audio y pulsa «Transcribir» (se hace en tu Mac, sin conexión)."))
        self._refresh_buttons()

    def set_engine_status(self, available: bool, detail: str) -> None:
        if not available:
            self._transcribe_btn.setEnabled(False)
            self._status.setText(detail)
            self._refresh_buttons()

    def set_status(self, text: str) -> None:
        self._status.setText(text)

    def set_busy(self, message: str) -> None:
        self._status.setText(message)
        self._transcribe_btn.setEnabled(False)
        self._refresh_buttons()

    def set_history(self, can_undo: bool, can_redo: bool) -> None:
        self._can_undo, self._can_redo = can_undo, can_redo
        self._refresh_buttons()

    def set_clipboard(self, has_block: bool) -> None:
        self._has_clip = has_block
        self._refresh_buttons()

    def set_warnings(self, items: list[tuple[float, str]]) -> None:
        self._warnings.clear()
        self._warning_times = [t for t, _ in items]
        self._warnings.setVisible(bool(items))
        if items:
            for t, text in items:
                self._warnings.addItem(text, t)
            self._warnings.setPlaceholderText(tr("{0} unión(es) a revisar").format(len(items)))
            self._warnings.setCurrentIndex(-1)

    def set_profile_name(self, name: str | None, detail: str = "", *, has_sample: bool = False) -> None:
        self._has_profile, self._has_sample = name is not None, has_sample
        self._profile_label.setText(tr("✦ Voz: {0}").format(name) if name else "")
        self._profile_label.setToolTip(tr("Perfil de voz que se usa para cambiar lo dicho (Editar > Perfil de voz).")
                                       + (f"\n{detail}" if detail else ""))
        self._profile_label.setVisible(name is not None)
        self._refresh_buttons()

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
        self._voice_status.setVisible(bool(self._tokens) or bool(self._voice_task) or self._voice_note != VOICE_HINT)

    def refresh_language(self, translate) -> None:  # noqa: ANN001
        self._voice_note = translate(self._voice_note)
        self._voice_task = translate(self._voice_task) if self._voice_task else self._voice_task
        self._show_voice_status()

    def set_summary(self, text: str) -> None:
        self._summary.setText(text)

    def settings(self) -> dict[str, Any]:
        return self._dialog.settings()

    def apply_settings(self, values: dict[str, Any]) -> None:
        self._dialog.apply(values)

    def set_language_fillers(self, language: str | None) -> None:
        self._dialog.set_language(language)

    def set_corrections(self, removed: int, said: int) -> None:
        self._corrections = removed + said
        self.corrections_bar.set_counts(removed, said)
        self._refresh_buttons()

    def selected_range_positions(self) -> tuple[int, int] | None:
        """Solo lo seleccionado a propósito (no la última palabra pulsada)."""
        return self._selected_positions() if self._text.textCursor().hasSelection() and self._tokens else None

    def _propose(self) -> None:
        sel = self._selected_positions()
        if sel:
            self.propose_requested.emit(*sel)

    def filler_list(self) -> list[str]:
        return self._dialog.filler_list()

    def set_marks(self, counts: dict[str, int]) -> None:
        """Resumen de titubeos: qué color es cada uno y cuántos hay."""
        from engine.zenscript.disfluency import NAMES

        parts = [f"<span style='color:{MARKS[k][0]}'>■</span> {n} {tr(NAMES[k][n != 1])}" for k, n in counts.items() if n]
        self._marks_label.setText("&nbsp;&nbsp;&nbsp;".join(parts))
        self._marks_label.setVisible(bool(parts))

    def set_active(self, active: bool) -> None:
        """¿Está el editor delante? Sin él, sus comandos (menú y atajos) no actúan."""
        self._active = active
        self._refresh_buttons()

    # ------------------------------------------------------------------ comandos

    def command(self, key: str) -> QAction:
        return self._commands[key]

    def _build_commands(self) -> None:
        def add(key: str, text: str, slot: Any, shortcut: str | None = None, *, checkable: bool = False) -> None:
            action = QAction(text, self)
            action.setMenuRole(QAction.MenuRole.NoRole)  # macOS no lo lleva al menú de la aplicación
            if shortcut:
                self._shortcuts[key] = shortcut
                action.setShortcut(QKeySequence(shortcut))
                action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            if checkable:
                action.setCheckable(True)
                action.toggled.connect(slot)
            else:
                action.triggered.connect(lambda _c=False: slot())
            self._commands[key] = action

        add("undo", tr("Deshacer"), self.undo_requested.emit, "Ctrl+Z")
        add("redo", tr("Rehacer"), self.redo_requested.emit, "Ctrl+Shift+Z")
        add("change", tr("Cambiar lo dicho…"), lambda: self._replace("voice"), "Ctrl+Return")
        add("reuse", tr("Buscar palabra original…"), lambda: self._replace("reuse"), "Ctrl+F")
        add("record", tr("Regrabar con micrófono…"), lambda: self._replace("record"), "Ctrl+R")
        add("fix", tr("Corregir solo el texto…"), self._fix_text, "Ctrl+T")
        add("propose", tr("Proponer otro texto…"), self._propose, "Ctrl+K")
        add("correct", tr("Corregir el texto"), self.correct_requested.emit, "Ctrl+Shift+G")
        add("fix_audio", tr("Arreglar el audio con el texto corregido"), self.fix_audio_requested.emit, "Ctrl+Shift+A")
        add("discard", tr("Descartar las correcciones"), self.discard_corrections_requested.emit)
        add("delete", tr("Eliminar"), self._delete, "Backspace")
        add("restore", tr("Recuperar lo eliminado"), self._restore, "Shift+Backspace")
        add("cut", tr("Cortar bloque"), self._cut_block, "Ctrl+X")
        add("paste", tr("Pegar aquí"), self._paste_block, "Ctrl+V")
        add("duplicate", tr("Duplicar"), self._duplicate, "Ctrl+D")
        add("split", tr("Dividir"), self._split, "Ctrl+Shift+D")
        add("join", tr("Unir con la siguiente"), self._join, "Ctrl+J")
        for n, (label, value) in enumerate(PAUSE_CHOICES, start=1):
            add(f"pause_{value}", label, lambda v=value: self._pause(v), f"Ctrl+Alt+{n}")
        add("fillers", tr("Quitar muletillas"), lambda: self.fillers_requested.emit(self.filler_list()),
            "Ctrl+Shift+M")
        add("slips", tr("Quitar repeticiones y atascos"), self.slips_requested.emit, "Ctrl+Shift+R")
        add("silences", tr("Acortar silencios"), lambda: self.shorten_requested.emit(*self._dialog.silences()),
            "Ctrl+Shift+L")
        add("transcribe", tr("Transcribir"), lambda: self.transcribe_requested.emit(self._lang.currentData()),
            "Ctrl+Shift+T")
        add("create_profile", tr("Crear con este audio…"), self.create_profile_requested.emit, "Ctrl+Shift+P")
        add("sample", tr("Escuchar una muestra"), self.profile_sample_requested.emit)
        add("profiles", tr("Cambiar o gestionar perfiles…"), self.voice_profiles_requested.emit)
        add("snapshot", tr("Guardar versión…"), self._snapshot, "Ctrl+Alt+S")
        add("versions", tr("Volver a una versión…"), self.versions_requested.emit)
        add("settings", tr("Opciones del editor…"), self._dialog_exec, "Ctrl+Alt+E")
        add("compare", tr("Escuchar el original sin editar"), self._on_compare, "Ctrl+Alt+O", checkable=True)
        add("export_txt", tr("Exportar texto…"), lambda: self.export_text_requested.emit("txt"))
        add("export_srt", tr("Exportar subtítulos…"), lambda: self.export_text_requested.emit("srt"), "Ctrl+Shift+E")

    def set_shortcuts_enabled(self, on: bool) -> None:
        """Quita o pone los atajos: en macOS el menú se queda con ⌘X, ⌘V o ⌘Z aunque se esté escribiendo en un campo."""
        for key, action in self._commands.items():
            action.setShortcut(QKeySequence(self._shortcuts[key]) if on and key in self._shortcuts else QKeySequence())

    def _dialog_exec(self) -> None:
        self._dialog.exec()

    def fill_pause_menu(self, menu: QMenu) -> None:
        for _label, value in PAUSE_CHOICES:
            menu.addAction(self._commands[f"pause_{value}"])

    # ------------------------------------------------------------------ texto

    def set_tokens(self, tokens: list[Token], status: str) -> None:
        """Pinta la transcripción: presentes, borradas (tachadas), movidas, corregidas y avisos."""
        before = self._clicked
        chosen = self._tokens[before].word_id if before is not None and before < len(self._tokens) else None
        self._tokens = list(tokens)
        self._show_voice_status()
        set_button_look(self._transcribe_btn, "" if self._tokens else "PrimaryButton")  # ya transcrito, deja de ser lo principal
        # La última palabra pulsada se sigue por lo que es, no por el sitio: el texto puede haber cambiado.
        self._clicked = None if chosen is None or chosen < 0 else next(
            (i for i, t in enumerate(self._tokens) if t.word_id == chosen), None)
        self._current = -1
        parts = []
        for i, tok in enumerate(tokens):
            text = html.escape(tok.text)
            style = f"color:{Palette.TEXT_PRIMARY};text-decoration:none;"
            if tok.fix == "new":
                style = f"color:{NEW_TEXT};font-weight:600;text-decoration:none;"
            elif tok.fix:
                style = f"color:{MARKS['stutter'][0]};text-decoration:line-through;"
            elif tok.position is None:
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
            elif tok.mark in MARKS and tok.position is not None and not tok.fix:
                style += f"background-color:{Palette.qcolor(MARKS[tok.mark][0], 70).name(QColor.NameFormat.HexArgb)};"
            hint = MARKS[tok.mark][1] if tok.mark in MARKS and tok.position is not None else ""
            if tok.fix:
                what = {"new": tr("Debería decir esto"), "change": tr("Se cambia"), "drop": tr("Se quita")}[tok.fix]
                hint = f"{tok.reason}: {what.lower()}" if tok.reason else what
            tip = f' title="{hint}"' if hint else ""
            parts.append(f'<a href="t:{i}"{tip} style="{style}">{text}</a>')
            following = tokens[i + 1] if i + 1 < len(tokens) else None
            shown = tok.position is not None or tok.fix == "new"
            if shown and following is not None and following.fix != "new" and tok.text.endswith((".", "?", "!")) \
                    and not tok.text.endswith("..."):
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
        return [self._clicked] if self._clicked is not None else []

    def language(self) -> str | None:
        """Idioma elegido para transcribir (``None``: automático)."""
        return self._lang.currentData()

    def selected_positions(self) -> tuple[int, int] | None:
        return self._selected_positions() if self._tokens else None

    def _selected_positions(self) -> tuple[int, int] | None:
        pos = [self._tokens[i].position for i in self.selected_tokens() if self._tokens[i].position is not None]
        return (min(pos), max(pos) + 1) if pos else None

    def _selected_deleted_ids(self) -> list[int]:
        return [self._tokens[i].word_id for i in self.selected_tokens()
                if self._tokens[i].position is None and self._tokens[i].word_id >= 0]

    def _selected_correction(self) -> int:
        return next((self._tokens[i].correction for i in self.selected_tokens() if self._tokens[i].correction >= 0), -1)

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
            self, tr("Corregir la transcripción"),
            tr("Texto correcto (solo cambia la transcripción; el audio no se toca):"), text=tok.text,
        )
        if ok and text.strip():
            self.fix_text_requested.emit(tok.word_id, text.strip())

    def _pause(self, mode: str) -> None:
        sel = self._selected_positions()
        if not sel:
            return
        seconds = None
        if mode == "custom":
            seconds, ok = QInputDialog.getDouble(self, tr("Pausa personalizada"), tr("Duración de la pausa (s):"), 0.5, 0.0,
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
        if len({self._tokens[i].correction for i in idx}) == 1 and self._tokens[idx[0]].correction >= 0:
            self.correction_requested.emit("edit", self._tokens[idx[0]].correction)
            return
        pos = [self._tokens[i].position for i in idx if self._tokens[i].position is not None]
        if not pos:
            self.set_status(tr("Esa palabra está eliminada: usa Editar > Recuperar lo eliminado (⇧⌫) para volver a tenerla."))
            return
        if any(self._tokens[i].pending for i in idx):
            self.set_status(tr("Ese cambio se está generando todavía."))
            return
        self.replace_requested.emit(min(pos), max(pos) + 1, "voice")

    def _show_menu(self, where: QPoint) -> None:
        menu = QMenu(self)
        which = self._selected_correction()
        if which >= 0:
            menu.addAction(tr("Arreglar esto en el audio"), lambda: self.correction_requested.emit("fix", which))
            menu.addAction(tr("Cambiar la corrección…"), lambda: self.correction_requested.emit("edit", which))
            menu.addAction(tr("Descartar esta corrección"), lambda: self.correction_requested.emit("drop", which))
            menu.addSeparator()
        for key in ("change", "reuse", "record", "propose", "fix", None, "delete", "restore", None, "cut", "paste", "duplicate",
                    None, "split", "join"):
            if key is None:
                menu.addSeparator()
            else:
                menu.addAction(self._commands[key])
        pauses = menu.addMenu(tr("Pausa"))
        self.fill_pause_menu(pauses)
        pauses.setEnabled(self._selected_positions() is not None)
        menu.exec(where)

    def _on_compare(self, original: bool) -> None:
        self._original_badge.setVisible(original)
        if not self._setting_compare:
            self.compare_toggled.emit(original)

    def set_compare(self, original: bool) -> None:
        self._setting_compare = True
        self._commands["compare"].setChecked(original)
        self._setting_compare = False

    def _on_warning(self, index: int) -> None:
        if 0 <= index < len(self._warning_times):
            self.seek_requested.emit(max(0.0, self._warning_times[index] - 1.0))

    def _snapshot(self) -> None:
        name, ok = QInputDialog.getText(self, tr("Guardar versión"), tr("Nombre de la versión:"))
        if ok and name.strip():
            self.snapshot_requested.emit(name.strip())

    def _emit_settings(self) -> None:
        self.settings_changed.emit(self.settings())

    def _refresh_buttons(self) -> None:
        """Qué comandos se pueden usar ahora mismo (menú Editar, atajos y clic derecho)."""
        words = bool(self._tokens)
        here = self._active and words
        sel = here and self._selected_positions() is not None
        deleted = here and bool(self._selected_deleted_ids())
        state = {
            "undo": self._active and self._can_undo, "redo": self._active and self._can_redo,
            "fix": here and bool(self.selected_tokens()), "delete": sel, "restore": deleted,
            "paste": sel and self._has_clip, "fillers": here, "slips": here, "silences": here, "snapshot": here, "versions": here,
            "transcribe": self._active and self._transcribe_btn.isEnabled(),
            "create_profile": self._active and self._audio_ok and not self._voice_busy,
            "sample": self._has_profile and self._has_sample, "profiles": self._active,
            "correct": here and not self._voice_busy, "fix_audio": here and self._corrections > 0,
            "discard": here and self._corrections > 0,
            "settings": self._active, "compare": words, "export_txt": words, "export_srt": words,
        }
        for key, action in self._commands.items():
            action.setEnabled(bool(state.get(key, sel)))
        self._correct_btn.setEnabled(words and not self._voice_busy)
