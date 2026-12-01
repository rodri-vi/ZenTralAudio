"""Perfiles de voz autorizados: crear (con autorización), elegir la voz, renombrar y eliminar."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from core.i18n import decimal_mark, plural, tr
from engine.voice.profile import CONSENT_TEXT, ProfileStore, VoiceProfile

LANG_NAMES = {"es": tr("castellano"), "ca": tr("catalán"), "en": tr("inglés")}


class ConsentForm(QDialog):
    """Crear un perfil: de quién es la voz y confirmación expresa de autorización (obligatoria)."""

    def __init__(self, default_name: str, parent: QWidget | None = None, *, confirmed_by: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Crear perfil de voz"))
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        intro = QLabel(tr("ZenTralAudio escuchará esta grabación y aprenderá la voz con IA, en tu Mac y sin conexión. "
                       "Tarda un par de minutos y puedes seguir trabajando. Después, doble clic en cualquier palabra "
                       "para cambiar lo que se dijo con esa misma voz."))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.name = QLineEdit(default_name)
        self.speaker = QLineEdit()
        self.speaker.setPlaceholderText(tr("Nombre de la persona que habla"))
        self.mine = QRadioButton(tr("Es mi propia voz"))
        self.authorized = QRadioButton(tr("Es la voz de otra persona que me ha autorizado expresamente"))
        group = QButtonGroup(self)
        group.addButton(self.mine)
        group.addButton(self.authorized)
        self._last_confirmed = confirmed_by
        self.confirmed_by = QLineEdit(confirmed_by)
        self.confirmed_by.setPlaceholderText(tr("Tu nombre"))
        rel = QVBoxLayout()
        rel.addWidget(self.mine)
        rel.addWidget(self.authorized)
        form.addRow(tr("¿De quién es la voz?"), rel)
        form.addRow(tr("Hablante:"), self.speaker)
        form.addRow(tr("Lo confirma:"), self.confirmed_by)
        form.addRow(tr("Nombre del perfil:"), self.name)
        layout.addLayout(form)
        self.consent = QCheckBox(tr("Lo confirmo"))
        text = QLabel(CONSENT_TEXT)
        text.setWordWrap(True)
        text.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; padding: 6px; border: 1px solid {Palette.ACCENT_SECONDARY};"
                           " border-radius: 6px;")
        layout.addWidget(text)
        layout.addWidget(self.consent)
        note = QLabel(tr("No se puede crear un perfil de una voz ajena sin su autorización expresa. "
                      "Todo se guarda en tu Mac; nada se envía a ningún servidor."))
        note.setObjectName("SecondaryText")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        create = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        create.setText(tr("Crear perfil de voz"))
        create.setObjectName("PrimaryButton")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancelar"))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for w in (self.name, self.speaker, self.confirmed_by):
            w.textChanged.connect(self._refresh)
        for w in (self.mine, self.authorized, self.consent):
            w.toggled.connect(self._refresh)
        self.mine.toggled.connect(self._mine_toggled)
        self._refresh()

    def _mine_toggled(self, checked: bool) -> None:
        if not checked:
            return
        if not self.speaker.text().strip() and self.confirmed_by.text().strip():
            self.speaker.setText(self.confirmed_by.text())
        elif not self.confirmed_by.text().strip():
            self.confirmed_by.setText(self.speaker.text())

    def _refresh(self) -> None:
        ok = (self.consent.isChecked() and (self.mine.isChecked() or self.authorized.isChecked())
              and all(w.text().strip() for w in (self.name, self.speaker, self.confirmed_by)))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def values(self) -> dict[str, Any]:
        return {
            "name": self.name.text().strip(),
            "speaker": self.speaker.text().strip(),
            "confirmed_by": self.confirmed_by.text().strip(),
            "relationship": "self" if self.mine.isChecked() else "authorized",
            "consent_given": self.consent.isChecked(),
        }


class ProfilePrompt(QDialog):
    """Nada más transcribir: generar el perfil de voz de esta grabación, cargar uno guardado o seguir sin perfil."""

    def __init__(self, saved: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Perfil de voz"))
        self.setFixedWidth(460)
        self.choice = "cancel"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(10)
        title = QLabel(tr("Transcripción lista"))
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text = QLabel(tr("Con un perfil de voz se puede cambiar lo dicho y arreglar el audio con la misma voz."))
        text.setObjectName("SecondaryText")
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint = QLabel("")
        self.hint.setStyleSheet(f"color: {Palette.ACCENT_PRIMARY}; font-weight: 600;")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.hide()
        self.create_btn = QPushButton(tr("Generar perfil de voz"))
        self.create_btn.setObjectName("PrimaryButton")
        self.create_btn.setToolTip(tr("Aprende la voz de esta grabación con IA, en tu Mac (un par de minutos)."))
        self.load_btn = QPushButton(tr("Cargar perfil de voz…"))
        self.load_btn.setEnabled(saved > 0)
        self.load_btn.setToolTip(tr("Elige uno de los perfiles guardados.") if saved else tr("Todavía no hay perfiles guardados."))
        self.cancel_btn = QPushButton(tr("Cancelar"))
        self.cancel_btn.setToolTip(tr("Seguir sin perfil: se puede crear o cargar después en Editar > Perfil de voz."))
        for w in (title, text, self.hint):
            layout.addWidget(w)
        layout.addSpacing(6)
        for button, choice in ((self.create_btn, "create"), (self.load_btn, "load"), (self.cancel_btn, "cancel")):
            button.setMinimumHeight(38)
            button.clicked.connect(lambda _c=False, c=choice: self._pick(c))
            layout.addWidget(button)
        self.create_btn.setDefault(True)

    def _pick(self, choice: str) -> None:
        self.choice = choice
        self.accept() if choice != "cancel" else self.reject()

    def set_recognised(self, name: str) -> None:
        """Mientras se decide, se ha reconocido la voz: se sugiere cargar su perfil."""
        self.hint.setText(tr("Se ha reconocido la voz: se parece a la del perfil «{0}».").format(name))
        self.hint.show()
        self.load_btn.setDefault(True)
        self.load_btn.setObjectName("PrimaryButton")
        self.create_btn.setObjectName("")
        for b in (self.load_btn, self.create_btn):
            b.style().unpolish(b)
            b.style().polish(b)
        self.adjustSize()


class VoicePickDialog(QDialog):
    """Si en la grabación hablan varias personas: de cuál se quiere el perfil."""

    def __init__(self, seconds: list[float], play: Callable[[int], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("¿De quién es el perfil?"))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        intro = QLabel(tr("En esta grabación hablan {0} personas. Elige de cuál quieres crear el perfil.").format(len(seconds)))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self._group = QButtonGroup(self)
        for k, secs in enumerate(seconds):
            row = QHBoxLayout()
            mins, rest = divmod(int(round(secs)), 60)
            radio = QRadioButton(tr("Voz {0} · {1}{2} s").format(k + 1, f'{mins} min ' if mins else '', rest))
            radio.setChecked(k == 0)
            self._group.addButton(radio, k)
            listen = QPushButton(tr("▶ Escuchar"))
            listen.setAutoDefault(False)
            listen.clicked.connect(lambda _=False, i=k: play(i))
            row.addWidget(radio, stretch=1)
            row.addWidget(listen)
            layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Crear con esta voz"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancelar"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def index(self) -> int:
        return max(0, self._group.checkedId())


def describe(profile: VoiceProfile) -> str:
    s = profile.stats
    c = profile.consent
    rel = tr("su propia voz") if c.relationship == "self" else tr("voz de otra persona con autorización expresa")
    rows = [
        f"<b style='color:{Palette.ACCENT_PRIMARY}'>{html.escape(profile.name)}</b>",
        tr("Hablante: {0} ({1})").format(html.escape(c.speaker), rel),
        tr("Autorización confirmada por {0} el {1}").format(html.escape(c.confirmed_by), c.confirmed_at.replace('T', tr(' a las '))),
        (tr("Referencia: {0:.0f} s de voz limpia en {1}").format(
                profile.reference_seconds, plural(len(profile.clips), "{0} fragmento", "{0} fragmentos"))),
        tr("Idioma: {0}").format(LANG_NAMES.get(profile.language or '', profile.language or '—')),
    ]
    if profile.quality.get("ratio"):
        q = profile.quality
        where = tr("dicho dentro de sus frases") if q.get("in_context") else tr("en una frase de prueba")
        rows.append(tr("Parecido medido: <b>{0:.0f} %</b> ({1}), {2}. El 100 % es lo que se parecen entre sí dos "
                       "frases reales de esta persona.").format(q['ratio'] * 100, html.escape(tr(str(q.get('grade', '')))), where))
    if s.get("f0_median_hz"):
        rows.append(tr("Tono: {0:.0f} Hz (habitual {1:.0f}–{2:.0f} Hz)").format(s['f0_median_hz'], s['f0_p10_hz'], s['f0_p90_hz']))
    if s.get("words_per_second"):
        rows.append(tr("Velocidad: {0:.1f} palabras/s").format(s['words_per_second']).replace(".", decimal_mark()))
    if s.get("loudness_lufs") is not None:
        rows.append(tr("Sonoridad de la referencia: {0:.0f} LUFS").format(s['loudness_lufs']))
    return "<br>".join(rows)


class VoiceProfilesDialog(QDialog):
    """Lista de perfiles y acciones. ``create_from_current`` lo aporta el controlador de Zen Script."""

    profile_selected = Signal(object)  # id o None

    def __init__(self, store: ProfileStore, *, current_id: str | None,
                 create_from_current: Callable[[dict[str, Any]], None] | None,
                 create_from_files: Callable[[list[str], dict[str, Any]], None],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = store
        self._create_current = create_from_current
        self._create_files = create_from_files
        self.setWindowTitle(tr("Perfiles de voz"))
        self.resize(760, 460)
        root = QVBoxLayout(self)
        intro = QLabel(tr("Un perfil de voz se crea con una grabación de la persona (y su autorización) y sirve para "
                       "cambiar lo que dijo con su propia voz. Se guarda en tu Mac."))
        intro.setWordWrap(True)
        intro.setObjectName("SecondaryText")
        root.addWidget(intro)
        body = QHBoxLayout()
        self.list = QListWidget()
        self.list.setMinimumWidth(240)
        self.list.currentItemChanged.connect(self._show)
        self.detail = QLabel("")
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        body.addWidget(self.list)
        body.addWidget(self.detail, stretch=1)
        root.addLayout(body, stretch=1)
        row = QHBoxLayout()
        self.new_current = QPushButton(tr("Nuevo desde el audio cargado…"))
        self.new_current.setEnabled(create_from_current is not None)
        self.new_current.setToolTip(tr("Usa los mejores fragmentos de la grabación transcrita en Zen Script."))
        self.new_files = QPushButton(tr("Nuevo desde archivos…"))
        self.rename_btn = QPushButton(tr("Renombrar…"))
        self.delete_btn = QPushButton(tr("Eliminar…"))
        self.delete_btn.setObjectName("DangerButton")
        self.use_btn = QPushButton(tr("Usar en este proyecto"))
        self.use_btn.setObjectName("PrimaryButton")
        self.none_btn = QPushButton(tr("Sin perfil"))
        for b in (self.new_current, self.new_files, self.rename_btn, self.delete_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.none_btn)
        row.addWidget(self.use_btn)
        root.addLayout(row)
        self.status = QLabel("")
        self.status.setObjectName("SecondaryText")
        root.addWidget(self.status)
        self.new_current.clicked.connect(self._new_current)
        self.new_files.clicked.connect(self._new_files)
        self.rename_btn.clicked.connect(self._rename)
        self.delete_btn.clicked.connect(self._delete)
        self.use_btn.clicked.connect(self._use)
        self.none_btn.clicked.connect(lambda: (self.profile_selected.emit(None), self.accept()))
        self.reload(select=current_id)

    def reload(self, select: str | None = None) -> None:
        self.list.clear()
        for p in self.store.list():
            item = QListWidgetItem(p.name)
            item.setData(Qt.ItemDataRole.UserRole, p.id)
            self.list.addItem(item)
            if p.id == select:
                self.list.setCurrentItem(item)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        if not self.list.count():
            self.detail.setText(tr("Todavía no hay perfiles de voz."))
        for b in (self.rename_btn, self.delete_btn, self.use_btn):
            b.setEnabled(self.list.count() > 0)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def _current(self) -> str | None:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _show(self) -> None:
        pid = self._current()
        p = self.store.get(pid) if pid else None
        self.detail.setText(describe(p) if p else "")

    def _ask_consent(self, default_name: str) -> dict[str, Any] | None:
        form = ConsentForm(default_name, self)
        return form.values() if form.exec() == QDialog.DialogCode.Accepted else None

    def _new_current(self) -> None:
        values = self._ask_consent(tr("Mi voz"))
        if values and self._create_current:
            self._create_current(values)
            self.accept()  # el progreso se ve en Zen Script

    def _new_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, tr("Grabaciones de la voz (autorizadas)"), "",
                                                tr("Audio (*.wav *.flac *.mp3 *.m4a *.aiff *.ogg)"))
        if not files:
            return
        values = self._ask_consent(tr("Mi voz"))
        if values:
            self._create_files(files, values)
            self.accept()

    def _rename(self) -> None:
        pid = self._current()
        p = self.store.get(pid) if pid else None
        if p is None:
            return
        name, ok = QInputDialog.getText(self, tr("Renombrar perfil"), tr("Nuevo nombre:"), text=p.name)
        if ok and name.strip():
            self.store.rename(p.id, name)
            self.reload(select=p.id)

    def _delete(self) -> None:
        pid = self._current()
        p = self.store.get(pid) if pid else None
        if p is None:
            return
        answer = QMessageBox.question(
            self, tr("Eliminar perfil"),
            tr("¿Eliminar el perfil «{0}» y sus {1} fragmentos de voz? No se puede deshacer.").format(p.name, len(p.clips)),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.store.delete(p.id)
            self.reload()

    def _use(self) -> None:
        pid = self._current()
        if pid:
            self.profile_selected.emit(pid)
            self.accept()

    def on_created(self, profile: VoiceProfile) -> None:
        self.reload(select=profile.id)
        self.set_status(tr("Perfil «{0}» creado con {1:.0f} s de voz.").format(profile.name, profile.reference_seconds))

    def on_failed(self, message: str) -> None:
        self.set_status(message)
