"""Proyectos: guardar el trabajo a mano y retomarlo otro día. El audio original nunca se modifica.

- Abrir un audio empieza siempre de cero, con los valores de serie.
- Un proyecto (``.zentral``) recupera los ajustes y las ediciones tal como se guardaron.
- Al cerrar, o al abrir otra cosa, se pregunta si hay ediciones sin guardar.
- Por si el programa se cierra de golpe hay una copia de seguridad de la sesión; se borra en cuanto
  se guarda, se descarta o se cierra con normalidad, y solo se ofrece al arrancar si quedó una.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox

from core.i18n import tr
from engine import project as files

logger = logging.getLogger("zentralaudio.project")

POLL_MS = 1000
FILTER = tr("Proyectos de ZenTralAudio (*{0});;Ediciones antiguas (*{1})").format(files.SUFFIX, files.PROJECT_SUFFIX)


def ask_save(parent: Any, name: str) -> str:
    """«Guardar», «No guardar» o «Cancelar» → "save" | "discard" | "cancel"."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(tr("Cambios sin guardar"))
    box.setText(tr("¿Quieres guardar el proyecto «{0}»?").format(name))
    box.setInformativeText(tr("Si no lo guardas, se perderán las ediciones. El audio original no cambia en ningún caso."))
    save = box.addButton(tr("Guardar"), QMessageBox.ButtonRole.AcceptRole)
    discard = box.addButton(tr("No guardar"), QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(tr("Cancelar"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(save)
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    return "save" if clicked is save else "discard" if clicked is discard else "cancel"


class ProjectController(QObject):
    changed = Signal()  # nombre del proyecto o estado de «sin guardar»

    def __init__(self, ctrl: Any, window: Any) -> None:
        super().__init__(ctrl)
        self.ctrl = ctrl
        self.window = window
        self.path: Path | None = None
        self.name: str | None = None
        self._saved_edit: str | None = None
        self._saved_state: str | None = None
        self._last: tuple[Any, bool] = (None, False)
        self._closed = False
        self._opening: files.Project | None = None  # proyecto cuyas ediciones se están cargando
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._notify)
        self._timer.start()

    # ------------------------------------------------------------------ estado

    @property
    def backup_dir(self) -> Path:
        return Path(self.ctrl.paths.projects_dir) / "copia_de_seguridad"

    @property
    def opening(self) -> bool:
        """Se están cargando las ediciones de un proyecto."""
        return self._opening is not None

    def _edit_key(self) -> str | None:
        zen = self.ctrl.zen_script
        s = zen.session if zen is not None else None
        if s is None:
            return None
        return f"{s._key()}:{s.voice_profile_id}"  # noqa: SLF001

    def _state_key(self) -> str:
        data = json.dumps(self.ctrl.project_state(), sort_keys=True, default=str)
        return hashlib.sha1(data.encode()).hexdigest()  # noqa: S324 (no es seguridad)

    def has_changes(self) -> bool:
        """¿Hay ediciones sin guardar? Los ajustes solos cuentan si ya hay un proyecto abierto."""
        if self._closed or self.ctrl._source_path is None or self._opening is not None:  # noqa: SLF001
            return False
        if self._edit_key() != self._saved_edit:
            return True
        return self.path is not None and self._state_key() != self._saved_state

    def _mark_saved(self) -> None:
        self._saved_edit, self._saved_state = self._edit_key(), self._state_key()
        self._notify()

    def _notify(self) -> None:
        now = (self.name, self.has_changes())
        if now != self._last:
            self._last = now
            self.changed.emit()

    # ------------------------------------------------------------------ avisos de la app

    def on_new_source(self) -> None:
        """Se ha cargado un audio: sin proyecto, sin ediciones."""
        files.clear_backup(self.backup_dir)
        self.path = self.name = self._opening = None
        self._saved_edit = self._saved_state = None
        self._notify()

    def on_session_started(self) -> None:
        """Transcripción recién hecha: todavía no hay nada que guardar (salvo en un proyecto abierto)."""
        if self.path is None:
            self._saved_edit = self._edit_key()
        self._notify()

    def on_edited(self) -> None:
        """Tras cada edición: copia de seguridad y aviso de cambios."""
        if self.has_changes():
            try:
                files.save_backup(self.backup_dir, self._source(), self.ctrl.project_state(), self.ctrl.zen_script.session)
            except OSError as exc:
                logger.warning("No se pudo guardar la copia de seguridad: %s", exc)
        else:
            files.clear_backup(self.backup_dir)  # se ha deshecho todo: no queda nada que recuperar
        self._notify()

    def _source(self) -> dict[str, Any]:
        zen = self.ctrl.zen_script
        s = zen.session if zen is not None else None
        path = Path(str(self.ctrl._source_path))  # noqa: SLF001
        sha = s.fingerprint if s is not None else None
        if sha is None:
            from engine.zenscript.session import file_fingerprint

            try:
                sha = file_fingerprint(path)
            except OSError:
                sha = None
        return {"path": str(path), "sha256": sha}

    # ------------------------------------------------------------------ guardar

    def save(self) -> bool:
        return self._write(self.path) if self.path is not None else self.save_as()

    def save_as(self) -> bool:
        if self.ctrl._source_path is None:  # noqa: SLF001
            self._error(tr("Abre un audio antes de guardar un proyecto."))
            return False
        settings = self.ctrl.config_manager.settings
        folder = Path(settings.last_project_dir) if settings.last_project_dir else Path.home() / "Documents"
        if not folder.is_dir():
            folder = Path.home()
        name = self.name or Path(str(self.ctrl._source_path)).stem  # noqa: SLF001
        chosen, _ = QFileDialog.getSaveFileName(self.window, tr("Guardar proyecto"), str(folder / f"{name}{files.SUFFIX}"),
                                                tr("Proyectos de ZenTralAudio (*{0})").format(files.SUFFIX))
        return self._write(Path(chosen)) if chosen else False

    def _write(self, path: Path) -> bool:
        zen = self.ctrl.zen_script
        try:
            self.path = files.save(path, self._source(), self.ctrl.project_state(), zen.session if zen else None)
        except OSError as exc:
            self._error(tr("No se pudo guardar el proyecto: {0}").format(exc))
            return False
        self.name = files.display_name(self.path)
        files.clear_backup(self.backup_dir)
        self._remember(self.path)
        self._mark_saved()
        self.ctrl._sig_job_progress.emit(False, tr("Proyecto «{0}» guardado.").format(self.name), 1.0)  # noqa: SLF001
        return True

    def _remember(self, path: Path) -> None:
        cm = self.ctrl.config_manager
        recent = [str(path), *[p for p in cm.settings.recent_projects if p != str(path)]]
        cm.settings.recent_projects = recent[:10]
        cm.settings.last_project_dir = str(path.parent)
        cm.save()

    # ------------------------------------------------------------------ abrir

    def confirm_discard(self) -> bool:
        """Antes de dejar el trabajo actual. ``False``: el usuario prefiere quedarse."""
        if not self.has_changes():
            return True
        name = self.name or Path(str(self.ctrl._source_path)).stem  # noqa: SLF001
        answer = ask_save(self.window, name)
        if answer == "save":
            return self.save()
        return answer == "discard"

    def open_dialog(self) -> None:
        folder = self.ctrl.config_manager.settings.last_project_dir or str(Path.home() / "Documents")
        chosen, _ = QFileDialog.getOpenFileName(self.window, tr("Abrir proyecto"), folder, FILTER)
        if chosen:
            self.open(Path(chosen))

    def open(self, path: Path) -> None:
        if not self.confirm_discard():
            return
        try:
            self._load(files.read(Path(path)))
        except files.ProjectError as exc:
            self._error(str(exc))

    def _load(self, project: files.Project) -> None:
        if not project.source_path.is_file():
            found = self._locate(project)
            if found is None:
                project.close()
                return
            project.source_path = found
        self.ctrl.load_audio_file(str(project.source_path), project=project)

    def _locate(self, project: files.Project) -> Path | None:
        box = QMessageBox(self.window)
        box.setWindowTitle(tr("No se encuentra el audio original"))
        box.setText(tr("El audio de «{0}» ya no está en:\n{1}").format(project.name, project.source_path))
        box.setInformativeText(tr("El proyecto guarda las ediciones, no el audio. Busca el archivo original para seguir."))
        find = box.addButton(tr("Buscar el audio…"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("Cancelar"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not find:
            return None
        chosen, _ = QFileDialog.getOpenFileName(self.window, tr("Audio original: {0}").format(project.source_path.name),
                                                str(Path.home()))
        return Path(chosen) if chosen else None

    def attach(self, project: files.Project) -> None:
        """El audio del proyecto ya está cargado: se aplican sus ajustes y sus ediciones."""
        self.path, self.name = project.path, project.name
        if project.state:
            self.ctrl.apply_project_state(project.state)
        if project.zen_file is not None and self.ctrl.zen_script is not None:
            self._opening = project
            self.ctrl.zen_script.open_project(project)
        else:
            self._opened(project)

    def on_session(self) -> None:
        """Hay sesión de edición: la de un proyecto que se estaba abriendo o una transcripción nueva."""
        if self._opening is not None:
            self.on_project_session()
        else:
            self.on_session_started()

    def on_project_session(self, error: str | None = None) -> None:
        """Las ediciones del proyecto ya están (o no se han podido cargar)."""
        project, self._opening = self._opening, None
        if project is None:
            return
        if error is not None:
            self.path = self.name = None
            project.close()
            self._notify()
            self._error(tr("Se ha abierto el audio, pero no las ediciones del proyecto: {0}").format(error))
            return
        self._opened(project)

    def _opened(self, project: files.Project) -> None:
        recovered = project.path is None and project.state is not None
        if project.path is not None:
            self._remember(project.path)
        project.close()
        self._mark_saved()
        if recovered:  # nunca se llegó a guardar: sigue contando como trabajo pendiente
            self._saved_edit = None
            self.on_edited()
        self.ctrl._sig_job_progress.emit(False, tr("Proyecto «{0}» abierto.").format(project.name), 1.0)  # noqa: SLF001

    # ------------------------------------------------------------------ copia de seguridad

    def offer_recovery(self) -> None:
        """Al arrancar: si el programa se cerró de golpe, se puede recuperar lo que se estaba haciendo."""
        if not files.has_backup(self.backup_dir):
            return
        try:
            project = files.read_backup(self.backup_dir)
        except (files.ProjectError, OSError) as exc:
            logger.warning("Copia de seguridad no válida: %s", exc)
            files.clear_backup(self.backup_dir)
            return
        box = QMessageBox(self.window)
        box.setWindowTitle(tr("Recuperar el trabajo"))
        box.setText(tr("El programa se cerró sin guardar las ediciones de «{0}».").format(project.source_path.name))
        box.setInformativeText(tr("¿Quieres recuperarlas? Si las descartas, el audio se abrirá como siempre, sin cambios."))
        yes = box.addButton(tr("Recuperar"), QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton(tr("Descartar"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(yes)
        box.setEscapeButton(no)
        box.exec()
        if box.clickedButton() is yes:
            self._load(project)
        else:
            project.close()
            files.clear_backup(self.backup_dir)

    def shutdown(self) -> None:
        """Cierre normal: ya se ha decidido qué hacer con lo no guardado."""
        self._closed = True
        self._timer.stop()
        files.clear_backup(self.backup_dir)

    def old_edits(self) -> list[Path]:
        """Ediciones que versiones anteriores guardaban solas."""
        folder = Path(self.ctrl.paths.projects_dir)
        found = folder.glob(f"*{files.PROJECT_SUFFIX}") if folder.is_dir() else ()
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def _error(self, message: str) -> None:
        self.ctrl._show_error(message)  # noqa: SLF001
