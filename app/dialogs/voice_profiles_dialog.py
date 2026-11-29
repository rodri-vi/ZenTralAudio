"""Gestión de perfiles de voz autorizados (crear, elegir, renombrar, eliminar)."""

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
from engine.voice.profile import CONSENT_TEXT, MIN_REFERENCE_S, ProfileStore, VoiceProfile

LANG_NAMES = {"es": "castellano", "ca": "catalán", "en": "inglés"}


class ConsentForm(QDialog):
    """Datos del perfil y confirmación expresa de autorización (obligatoria)."""

    def __init__(self, default_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Nuevo perfil de voz")
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(default_name)
        self.speaker = QLineEdit()
        self.speaker.setPlaceholderText("Nombre de la persona que habla")
        self.mine = QRadioButton("Es mi propia voz")
        self.authorized = QRadioButton("Es la voz de otra persona que me ha autorizado expresamente")
        group = QButtonGroup(self)
        group.addButton(self.mine)
        group.addButton(self.authorized)
        self.confirmed_by = QLineEdit()
        self.confirmed_by.setPlaceholderText("Tu nombre")
        form.addRow("Nombre del perfil:", self.name)
        form.addRow("Hablante:", self.speaker)
        rel = QVBoxLayout()
        rel.addWidget(self.mine)
        rel.addWidget(self.authorized)
        form.addRow("Voz:", rel)
        form.addRow("Confirma:", self.confirmed_by)
        layout.addLayout(form)
        self.consent = QCheckBox("Lo confirmo")
        text = QLabel(CONSENT_TEXT)
        text.setWordWrap(True)
        text.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; padding: 6px; border: 1px solid {Palette.ACCENT_SECONDARY};"
                           " border-radius: 6px;")
        layout.addWidget(text)
        layout.addWidget(self.consent)
        note = QLabel("No se puede crear un perfil de una voz ajena sin su autorización expresa. "
                      "Todo se guarda en tu Mac; nada se envía a ningún servidor.")
        note.setObjectName("SecondaryText")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Crear perfil")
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
        if checked and not self.confirmed_by.text().strip():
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


def describe(profile: VoiceProfile) -> str:
    s = profile.stats
    c = profile.consent
    rel = "su propia voz" if c.relationship == "self" else "voz de otra persona con autorización expresa"
    rows = [
        f"<b style='color:{Palette.ACCENT_PRIMARY}'>{html.escape(profile.name)}</b>",
        f"Hablante: {html.escape(c.speaker)} ({rel})",
        f"Autorización confirmada por {html.escape(c.confirmed_by)} el {c.confirmed_at.replace('T', ' a las ')}",
        (f"Referencia: {profile.reference_seconds:.0f} s de voz limpia en {len(profile.clips)} "
         f"{'fragmento' if len(profile.clips) == 1 else 'fragmentos'}"),
        f"Idioma: {LANG_NAMES.get(profile.language or '', profile.language or '—')}",
    ]
    if s.get("f0_median_hz"):
        rows.append(f"Tono: {s['f0_median_hz']:.0f} Hz (habitual {s['f0_p10_hz']:.0f}–{s['f0_p90_hz']:.0f} Hz)")
    if s.get("words_per_second"):
        rows.append(f"Velocidad: {s['words_per_second']:.1f} palabras/s".replace(".", ","))
    if s.get("loudness_lufs") is not None:
        rows.append(f"Sonoridad de la referencia: {s['loudness_lufs']:.0f} LUFS")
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
        self.setWindowTitle("Perfiles de voz")
        self.resize(760, 460)
        root = QVBoxLayout(self)
        intro = QLabel("Un perfil de voz guarda fragmentos limpios de la voz de un hablante (con su autorización) "
                       "para corregir sus grabaciones: regrabar, reutilizar palabras o generar pequeñas "
                       "correcciones con su voz.")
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
        self.new_current = QPushButton("Nuevo desde el audio cargado…")
        self.new_current.setEnabled(create_from_current is not None)
        self.new_current.setToolTip("Usa los mejores fragmentos de la grabación transcrita en Zen Script.")
        self.new_files = QPushButton("Nuevo desde archivos…")
        self.rename_btn = QPushButton("Renombrar…")
        self.delete_btn = QPushButton("Eliminar…")
        self.delete_btn.setObjectName("DangerButton")
        self.use_btn = QPushButton("Usar en este proyecto")
        self.use_btn.setObjectName("PrimaryButton")
        self.none_btn = QPushButton("Sin perfil")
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
            self.detail.setText("Todavía no hay perfiles de voz.")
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
        values = self._ask_consent("Mi voz")
        if values and self._create_current:
            self.set_status("Eligiendo los mejores fragmentos de voz…")
            self._create_current(values)

    def _new_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Grabaciones de la voz (autorizadas)", "",
                                                "Audio (*.wav *.flac *.mp3 *.m4a *.aiff *.ogg)")
        if not files:
            return
        values = self._ask_consent("Mi voz")
        if values:
            self.set_status(f"Analizando {len(files)} archivo(s)… (hacen falta ≥ {MIN_REFERENCE_S:.0f} s de voz limpia)")
            self._create_files(files, values)

    def _rename(self) -> None:
        pid = self._current()
        p = self.store.get(pid) if pid else None
        if p is None:
            return
        name, ok = QInputDialog.getText(self, "Renombrar perfil", "Nuevo nombre:", text=p.name)
        if ok and name.strip():
            self.store.rename(p.id, name)
            self.reload(select=p.id)

    def _delete(self) -> None:
        pid = self._current()
        p = self.store.get(pid) if pid else None
        if p is None:
            return
        answer = QMessageBox.question(
            self, "Eliminar perfil",
            f"¿Eliminar el perfil «{p.name}» y sus {len(p.clips)} fragmentos de voz? No se puede deshacer.",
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
        self.set_status(f"Perfil «{profile.name}» creado con {profile.reference_seconds:.0f} s de voz.")

    def on_failed(self, message: str) -> None:
        self.set_status(message)
