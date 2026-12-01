"""Carpeta mágica: vigilancia en segundo plano, cola de procesamiento y diálogo."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from core.configuration import ConfigManager
from core.i18n import decimal_mark, tr
from core.job_manager import JobContext, JobManager
from core.paths import AppPaths
from core.platform_utils import open_in_file_manager
from engine.batch.magic_folder import (
    FolderScanner,
    MagicResult,
    ProcessedLedger,
    file_key,
    process_file,
)
from models.public_names import public_name, scrub

logger = logging.getLogger("zentralaudio.magic_folder")

POLL_INTERVAL_MS = 3000


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}".replace(".", decimal_mark())


class MagicFolderController(QObject):
    """Sondea la carpeta de entrada y procesa los audios nuevos de uno en uno."""

    activity = Signal(str)
    state_changed = Signal()
    _sig_done = Signal(object, object)  # (Path, MagicResult | Exception)

    def __init__(
        self,
        *,
        paths: AppPaths,
        config_manager: ConfigManager,
        job_manager: JobManager,
        current_state: Callable[[], dict[str, Any]],
        pick_model: Callable[[str], str],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths
        self.config_manager = config_manager
        self.job_manager = job_manager
        self._current_state = current_state
        self._pick_model = pick_model
        self._scanner: FolderScanner | None = None
        self._ledger: ProcessedLedger | None = None
        self._queue: deque[Path] = deque()
        self._queued_keys: set[str] = set()
        self._busy: Path | None = None
        self.history: list[str] = []
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS)
        self._timer.timeout.connect(self.poll)
        self._sig_done.connect(self._on_done)
        self.reconfigure()

    # ------------------------------------------------------------------ estado

    @property
    def settings(self):  # noqa: ANN201
        return self.config_manager.settings

    @property
    def active(self) -> bool:
        return self._timer.isActive()

    @property
    def pending(self) -> int:
        return len(self._queue) + (1 if self._busy else 0)

    def reconfigure(self) -> None:
        s = self.settings
        self._timer.stop()
        self._scanner = None
        self._queue.clear()
        self._queued_keys.clear()
        if not (s.magic_enabled and s.magic_input_dir and s.magic_output_dir):
            self.state_changed.emit()
            return
        input_dir = Path(s.magic_input_dir)
        output_dir = Path(s.magic_output_dir)
        if not input_dir.is_dir():
            self._log(tr("La carpeta de entrada no existe: {0}").format(input_dir))
            self.state_changed.emit()
            return
        if input_dir.resolve() == output_dir.resolve():
            self._log(tr("Las carpetas de entrada y salida deben ser distintas."))
            self.state_changed.emit()
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        self._ledger = ProcessedLedger(output_dir)
        self._scanner = FolderScanner(input_dir, self._ledger)
        self._timer.start()
        self._log(tr("Vigilando {0} → {1}").format(input_dir.name, output_dir.name))
        self.poll()
        self.state_changed.emit()

    def shutdown(self) -> None:
        self._timer.stop()

    def _log(self, message: str) -> None:
        message = scrub(message)
        self.history.insert(0, message)
        del self.history[50:]
        logger.info("Carpeta mágica: %s", message)
        self.activity.emit(message)

    # ------------------------------------------------------------------ cola

    def poll(self) -> None:
        if self._scanner is None:
            return
        for path in self._scanner.scan():
            key = file_key(path)
            if key in self._queued_keys:
                continue
            self._queued_keys.add(key)
            self._queue.append(path)
            self._log(tr("Nuevo archivo en cola: {0}").format(path.name))
        self._start_next()
        self.state_changed.emit()

    def _start_next(self) -> None:
        if self._busy is not None or not self._queue or self._ledger is None:
            return
        source = self._queue.popleft()
        self._busy = source
        s = self.settings
        mode = s.magic_mode
        fmt = s.magic_format
        output_dir = Path(s.magic_output_dir or "")
        state = self._current_state() if mode == "current" else None
        self._log(tr("Procesando {0}...").format(source.name))

        def _job(ctx: JobContext) -> MagicResult:
            return process_file(
                source,
                output_dir,
                mode=mode,
                export_format=fmt,
                paths=self.paths,
                settings=s,
                current_state=state,
                pick_model=self._pick_model,
                cancel_token=ctx.token,
            )

        self.job_manager.submit(
            f"magic:{source.name}",
            _job,
            group_key=f"magic:{source}",
            # Comparte turno con la previsualización: nunca dos modelos IA a la vez.
            resource_key="pipeline_compute",
            on_completed=lambda result: self._sig_done.emit(source, result),
            on_failed=lambda exc: self._sig_done.emit(source, exc),
            on_cancelled=lambda: self._sig_done.emit(source, RuntimeError("cancelado")),
        )
        self.state_changed.emit()

    def _on_done(self, source: Path, outcome: Any) -> None:
        self._busy = None
        try:
            key = file_key(source)
        except OSError:
            key = source.name
        if isinstance(outcome, MagicResult):
            if self._ledger is not None:
                self._ledger.add(key, {"output": outcome.output.name, "model": outcome.model_id,
                                       "preset": outcome.preset_id, "seconds": round(outcome.seconds, 1)})
            self._log(
                tr("✓ {0} → {1} ({2}, calidad {3} → {4}, {5:.0f} s)").format(source.name, outcome.output.name, public_name(outcome.model_id), _fmt(outcome.quality_before), _fmt(outcome.quality_after), outcome.seconds)
            )
        else:
            # Se registra para no reintentarlo en bucle; renombrarlo fuerza un nuevo intento.
            if self._ledger is not None:
                self._ledger.add(key, {"error": str(outcome)[:300]})
            self._log(f"✗ {source.name}: {outcome}")
        self._queued_keys.discard(key)
        self._start_next()
        self.state_changed.emit()


class MagicFolderDialog(QDialog):
    """Configura la carpeta mágica y muestra la actividad reciente."""

    def __init__(self, controller: MagicFolderController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        s = controller.settings
        self.setWindowTitle(tr("Carpeta mágica"))
        self.resize(640, 480)
        layout = QVBoxLayout(self)

        intro = QLabel(
            tr("Deja audios en la carpeta de entrada y ZenTralAudio los procesará solo, "
            "uno a uno, y guardará el resultado en la carpeta de salida. Funciona mientras la app esté abierta.")
        )
        intro.setWordWrap(True)
        intro.setObjectName("SecondaryText")
        layout.addWidget(intro)

        form = QFormLayout()
        self._enabled = QCheckBox(tr("Activar la carpeta mágica"))
        self._enabled.setChecked(s.magic_enabled)
        form.addRow("", self._enabled)
        self._input = self._folder_row(form, tr("Carpeta de entrada:"), s.magic_input_dir)
        self._output = self._folder_row(form, tr("Carpeta de salida:"), s.magic_output_dir)

        self._mode_auto = QRadioButton(tr("Automático: cada archivo con la recomendación de su diagnóstico"))
        self._mode_current = QRadioButton(tr("Usar los ajustes actuales de la app (modelo, preset y ambiente)"))
        group = QButtonGroup(self)
        group.addButton(self._mode_auto)
        group.addButton(self._mode_current)
        (self._mode_auto if s.magic_mode == "auto" else self._mode_current).setChecked(True)
        mode_box = QVBoxLayout()
        mode_box.addWidget(self._mode_auto)
        mode_box.addWidget(self._mode_current)
        form.addRow(tr("Modo:"), mode_box)

        self._format = QComboBox()
        for label, value in ((tr("WAV 24 bits"), "wav"), ("FLAC", "flac"), ("MP3 320 kbps", "mp3")):
            self._format.addItem(label, value)
        self._format.setCurrentIndex(max(0, self._format.findData(s.magic_format)))
        form.addRow(tr("Formato:"), self._format)
        layout.addLayout(form)

        layout.addWidget(QLabel(tr("Actividad reciente:")))
        self._history = QListWidget()
        self._history.addItems(controller.history)
        layout.addWidget(self._history, stretch=1)
        controller.activity.connect(self._on_activity)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Close)
        open_out = buttons.addButton(tr("Abrir carpeta de salida"), QDialogButtonBox.ButtonRole.ActionRole)
        open_out.clicked.connect(lambda: self._output.text() and open_in_file_manager(self._output.text()))
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _folder_row(self, form: QFormLayout, label: str, value: str | None) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit(value or "")
        browse = QPushButton(tr("Elegir..."))
        browse.clicked.connect(lambda: self._browse(edit))
        row.addWidget(edit, stretch=1)
        row.addWidget(browse)
        form.addRow(label, row)
        return edit

    def _browse(self, edit: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Elegir carpeta"), edit.text() or str(Path.home()))
        if folder:
            edit.setText(folder)

    def _on_activity(self, message: str) -> None:
        self._history.insertItem(0, message)

    def _save(self) -> None:
        s = self.controller.settings
        s.magic_enabled = self._enabled.isChecked()
        s.magic_input_dir = self._input.text().strip() or None
        s.magic_output_dir = self._output.text().strip() or None
        s.magic_mode = "auto" if self._mode_auto.isChecked() else "current"
        s.magic_format = str(self._format.currentData())
        self.controller.config_manager.save()
        self.controller.reconfigure()
        self.accept()
