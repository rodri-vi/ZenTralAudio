"""Diálogo de ajustes generales y diagnóstico portable de ZenTralAudio."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.configuration import ConfigManager
from core.i18n import LANGUAGES, tr
from core.i18n import language as i18n_language
from core.paths import AppPaths
from core.platform_utils import IS_MACOS, IS_WINDOWS, open_in_file_manager

logger = logging.getLogger("zentralaudio.settings")


class SettingsDialog(QDialog):
    """Permite configurar dispositivo de cómputo, salida de audio, FFmpeg y rutas portables."""

    def __init__(
        self,
        paths: AppPaths,
        config_manager: ConfigManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Ajustes de ZenTralAudio"))
        self.resize(580, 420)
        self._paths = paths
        self._config_manager = config_manager
        settings = config_manager.settings

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self._device_combo = QComboBox()
        if IS_MACOS:
            # PyTorch no ofrece CUDA en macOS; los modelos se ejecutan en la CPU
            # (nativa arm64 en Apple Silicon).
            self._device_combo.addItem(tr("Automático (CPU en macOS)"), "auto")
            self._device_combo.addItem(tr("Solo CPU"), "cpu")
        else:
            self._device_combo.addItem(tr("Automático (GPU CUDA si existe, si no CPU)"), "auto")
            self._device_combo.addItem(tr("Solo CPU"), "cpu")
            self._device_combo.addItem("GPU NVIDIA (CUDA)", "cuda")
        idx = self._device_combo.findData(settings.preferred_device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)
        form.addRow(tr("Dispositivo IA:"), self._device_combo)

        self._workers_spin = QSpinBox()
        self._workers_spin.setRange(1, 16)
        self._workers_spin.setValue(settings.max_worker_threads)
        form.addRow(tr("Hilos de procesamiento:"), self._workers_spin)

        self._audio_out_combo = QComboBox()
        self._populate_audio_devices(settings.output_device_index)
        form.addRow(tr("Salida de audio:"), self._audio_out_combo)

        ffmpeg_row = QHBoxLayout()
        self._ffmpeg_edit = QLineEdit(settings.ffmpeg_custom_path or "")
        self._ffmpeg_edit.setPlaceholderText(
            tr("Automático (bin/ffmpeg.exe o PATH del sistema)")
            if IS_WINDOWS
            else tr("Automático (incluido en la app, Homebrew o PATH)")
        )
        browse_ffmpeg = QPushButton(tr("Buscar..."))
        browse_ffmpeg.clicked.connect(self._browse_ffmpeg)
        test_ffmpeg = QPushButton(tr("Verificar"))
        test_ffmpeg.clicked.connect(self._check_ffmpeg)
        ffmpeg_row.addWidget(self._ffmpeg_edit, stretch=1)
        ffmpeg_row.addWidget(browse_ffmpeg)
        ffmpeg_row.addWidget(test_ffmpeg)
        form.addRow(tr("Ejecutable FFmpeg:"), ffmpeg_row)

        self._loudness_chk = QCheckBox(tr("Activar compensación de sonoridad en comparación ON/OFF"))
        self._loudness_chk.setChecked(settings.loudness_match_preview)
        form.addRow("", self._loudness_chk)

        self._consent_chk = QCheckBox(tr("Recordar consentimiento para descargas externas autorizadas"))
        self._consent_chk.setChecked(settings.consent_external_downloads)
        form.addRow("", self._consent_chk)

        self._language_combo = QComboBox()
        for code, name in LANGUAGES.items():
            self._language_combo.addItem(name, code)
        self._language_combo.setCurrentIndex(max(0, self._language_combo.findData(i18n_language())))
        form.addRow(tr("Idioma:"), self._language_combo)

        from app.theme import THEME_LABELS, Palette, theme_swatch

        self._theme_combo = QComboBox()
        self._theme_combo.setIconSize(QSize(44, 16))
        for key, label in THEME_LABELS.items():
            self._theme_combo.addItem(theme_swatch(key), label, key)
        self._theme_combo.setCurrentIndex(max(0, self._theme_combo.findData(Palette.NAME)))
        form.addRow(tr("Tema de la interfaz:"), self._theme_combo)

        self._debug_chk = QCheckBox(tr("Activar registro detallado (DEBUG) en logs"))
        self._debug_chk.setChecked(settings.debug_logging)
        form.addRow("", self._debug_chk)

        self._opened_with = (Palette.NAME, i18n_language())
        self._theme_combo.currentIndexChanged.connect(lambda _i: self._preview())
        self._language_combo.currentIndexChanged.connect(lambda _i: self._preview())

        layout.addLayout(form)

        data_root = paths.data_root or paths.app_root
        portable_lbl = QLabel(tr("Carpeta de datos actual: {0}").format(data_root))
        portable_lbl.setObjectName("SecondaryText")
        portable_lbl.setWordWrap(True)
        layout.addWidget(portable_lbl)

        folder_row = QHBoxLayout()
        open_root_btn = QPushButton(tr("Abrir carpeta de datos"))
        open_root_btn.clicked.connect(lambda: self._open_folder(data_root))
        open_logs_btn = QPushButton(tr("Abrir carpeta de registros"))
        open_logs_btn.clicked.connect(lambda: self._open_folder(paths.logs_dir))
        folder_row.addWidget(open_root_btn)
        folder_row.addWidget(open_logs_btn)
        folder_row.addStretch(1)
        layout.addLayout(folder_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_audio_devices(self, current_index: int | None) -> None:
        self._audio_out_combo.addItem(tr("Dispositivo predeterminado del sistema"), None)
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            for idx, dev in enumerate(devices):
                if int(dev.get("max_output_channels", 0)) > 0:
                    self._audio_out_combo.addItem(f"[{idx}] {dev['name']}", idx)
        except Exception:
            pass
        found = self._audio_out_combo.findData(current_index)
        if found >= 0:
            self._audio_out_combo.setCurrentIndex(found)

    def _browse_ffmpeg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Seleccionar ejecutable ffmpeg"),
            "",
            tr("Ejecutables (*.exe);;Todos (*.*)") if IS_WINDOWS else tr("Todos los archivos (*)"),
        )
        if path:
            self._ffmpeg_edit.setText(path)

    def _check_ffmpeg(self) -> None:
        custom = self._ffmpeg_edit.text().strip() or None
        found = self._paths.find_ffmpeg(custom)
        if found is None:
            QMessageBox.warning(
                self,
                tr("FFmpeg no detectado"),
                tr("No se encontró ffmpeg. Colócalo en la carpeta 'bin/' o añade ffmpeg al PATH para habilitar MP3/M4A/AAC."),
            )
        else:
            QMessageBox.information(self, tr("FFmpeg detectado"), tr("FFmpeg válido encontrado en:\n{0}").format(found))

    def _open_folder(self, folder: Path) -> None:
        open_in_file_manager(folder)

    def _save_and_accept(self) -> None:
        from dataclasses import replace

        cur = self._config_manager.settings
        # replace() conserva el resto de ajustes (carpeta mágica, tira de canal…);
        # antes se creaba un AppSettings nuevo y se perdían.
        new_theme = str(self._theme_combo.currentData())
        new_language = str(self._language_combo.currentData())
        updated = replace(
            cur,
            preferred_device=str(self._device_combo.currentData()),
            max_worker_threads=int(self._workers_spin.value()),
            output_device_index=self._audio_out_combo.currentData(),
            loudness_match_preview=self._loudness_chk.isChecked(),
            ffmpeg_custom_path=self._ffmpeg_edit.text().strip() or None,
            consent_external_downloads=self._consent_chk.isChecked(),
            debug_logging=self._debug_chk.isChecked(),
            recent_files=list(cur.recent_files),
            ui_theme=new_theme,
            ui_language=new_language,
        )
        self._config_manager.save(updated)
        self._opened_with = (new_theme, new_language)
        if new_language != cur.ui_language:
            set_system_language(new_language)
        self.accept()

    def _preview(self) -> None:
        """El tema y el idioma se ven al elegirlos; si se cancela, vuelven los de antes."""
        self._apply(str(self._theme_combo.currentData()), str(self._language_combo.currentData()))

    def _apply(self, theme: str, language: str) -> None:
        from app import live_ui

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            live_ui.apply_theme(theme, self._paths)
            live_ui.apply_language(language)
        finally:
            QApplication.restoreOverrideCursor()

    def reject(self) -> None:
        self._apply(*self._opened_with)
        super().reject()


def set_system_language(code: str) -> None:
    """En macOS, los paneles del sistema (abrir, guardar, menú de la app) siguen el idioma elegido para esta app."""
    import subprocess
    import sys

    if not (IS_MACOS and getattr(sys, "frozen", False)):
        return
    try:
        subprocess.run(["/usr/bin/defaults", "write", "com.zentralaudio.desktop", "AppleLanguages", "-array", code],
                       check=False, capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        logger.warning("No se pudo cambiar el idioma de los paneles del sistema")
