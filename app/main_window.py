"""Ventana principal de ZenTralAudio con exactamente 2 pestañas y reproductor inferior permanente."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QColor
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.app_controller import AppController
from app.environment_tab import EnvironmentTab
from app.preview_player import PreviewPlayer
from app.restoration_tab import RestorationTab
from app.theme import Palette, apply_zentral_theme
from app.widgets.brand_background import BrandBackground, logo_glyph
from core.configuration import ConfigManager
from core.i18n import tr
from core.job_manager import JobManager
from core.paths import APP_NAME, APP_VERSION, AppPaths


class MainWindow(QMainWindow):
    """Ventana principal profesional de ZenTralAudio."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        config_manager: ConfigManager,
        job_manager: JobManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths
        self.config_manager = config_manager
        self.job_manager = job_manager

        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_zentral_theme(app, paths, config_manager.settings.ui_theme)

        self._base_title = tr("{0} v{1} — Restauración IA y Ambientes Acústicos").format(APP_NAME, APP_VERSION)
        self.setWindowTitle(self._base_title)
        self.resize(1240, 820)
        self.setMinimumSize(1020, 680)
        # Inicia maximizada en Windows y macOS; el usuario puede restaurarla después.
        self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)

        central = BrandBackground()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 8, 16, 4)
        header_layout.setSpacing(4)

        self._brand_mark = QLabel()
        brand_main = QLabel("ZenTral")
        brand_main.setObjectName("BrandTitle")
        brand_accent = QLabel("Audio")
        brand_accent.setObjectName("BrandAccent")

        self._device_badge = QLabel(self._detect_compute_badge())
        self._device_badge.setObjectName("StatusBadgeInfo")

        self._magic_btn = QPushButton(tr("Carpeta mágica"))
        self._magic_btn.setToolTip(tr("Procesa automáticamente los audios que dejes en una carpeta."))
        self._models_btn = QPushButton(tr("Modelos IA"))
        self._resources_btn = QPushButton(tr("Recursos"))
        self._settings_btn = QPushButton(tr("Ajustes"))
        self._project_btn = QToolButton()
        self._project_btn.setText(tr("Proyecto ▾"))
        self._project_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._project_btn.setToolTip(tr("Guarda el trabajo para seguir otro día. El audio original no se modifica nunca."))
        self._export_btn = QPushButton(tr("Exportar…"))
        self._export_btn.setObjectName("PrimaryButton")
        for quiet in (self._magic_btn, self._models_btn, self._resources_btn, self._settings_btn, self._project_btn):
            quiet.setObjectName("QuietButton")
        self._show_brand_mark()

        header_layout.addWidget(self._brand_mark)
        header_layout.addSpacing(4)
        name = QHBoxLayout()
        name.setSpacing(0)
        name.addWidget(brand_main)
        name.addWidget(brand_accent)
        header_layout.addLayout(name)
        header_layout.addSpacing(14)
        header_layout.addWidget(self._device_badge)
        header_layout.addStretch(1)
        header_layout.addWidget(self._project_btn)
        header_layout.addWidget(self._magic_btn)
        header_layout.addWidget(self._models_btn)
        header_layout.addWidget(self._resources_btn)
        header_layout.addWidget(self._settings_btn)
        header_layout.addSpacing(6)
        header_layout.addWidget(self._export_btn)
        root_layout.addWidget(header)

        # Pestañas principales: restauración, ambientes y edición por texto
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.restoration_tab = RestorationTab()
        self.environment_tab = EnvironmentTab()
        from app.dynamics_tab import DynamicsTab

        self.dynamics_tab = DynamicsTab()
        self.tabs.addTab(self.restoration_tab, tr("Restauración IA"))
        self.tabs.addTab(self.dynamics_tab, tr("Dinámica y EQ"))
        self.tabs.addTab(self.environment_tab, tr("Ambientes acústicos"))
        from app.zen_script_tab import ZenScriptTab

        self.zen_script_tab = ZenScriptTab()
        self._editor_shortcuts = True
        self.tabs.addTab(self.zen_script_tab, "Zen Script")
        # Los comandos de «Editar» solo valen con el editor delante (⌫ no borra palabras desde otra pestaña).
        self.zen_script_tab.set_active(False)
        self.tabs.currentChanged.connect(
            lambda _i: self.zen_script_tab.set_active(self.tabs.currentWidget() is self.zen_script_tab))
        root_layout.addWidget(self.tabs, stretch=1)

        # Reproductor permanente inferior visible en ambas pestañas
        self.preview_player = PreviewPlayer()
        root_layout.addWidget(self.preview_player)

        self.setCentralWidget(central)
        central.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        central.setFocus()  # al abrir no hay ningún botón marcado

        self.controller = AppController(
            paths=paths,
            config_manager=config_manager,
            job_manager=job_manager,
            restoration_tab=self.restoration_tab,
            environment_tab=self.environment_tab,
            preview_player=self.preview_player,
            parent=self,
        )

        self._models_btn.clicked.connect(self.controller.open_model_manager)
        self._resources_btn.clicked.connect(self.controller.open_resource_manager)
        self._settings_btn.clicked.connect(self.controller.open_settings)
        self._export_btn.clicked.connect(self.controller.open_export_dialog)

        self.controller.attach_zen_script(self.zen_script_tab)
        self.controller.attach_dynamics(self.dynamics_tab)

        from app.project_controller import ProjectController

        self.project = ProjectController(self.controller, self)
        self.controller.project = self.project

        from app.magic_folder import MagicFolderController

        self.magic_folder = MagicFolderController(
            paths=paths,
            config_manager=config_manager,
            job_manager=job_manager,
            current_state=self.controller.export_pipeline_dict,
            pick_model=self.controller._recommendation_available,
            parent=self,
        )
        self.magic_folder.state_changed.connect(self._refresh_magic_button)
        self._magic_btn.clicked.connect(self._open_magic_folder)
        self._refresh_magic_button()

        # Menús nativos con atajos. La barra espaciadora (Play/Pausa) actúa en toda la
        # ventana, como en un DAW; los campos de texto siguen recibiendo el espacio
        # (Qt les da prioridad) y los botones con foco no se «pulsan» por accidente.
        from app.menus import MainMenus

        self.menus = MainMenus(self)
        self._project_btn.setMenu(self.menus.project_menu(self._project_btn))
        self.project.changed.connect(self._refresh_title)
        self._play_pause_shortcut = self.menus.play_pause_action

        QApplication.instance().focusChanged.connect(self._on_focus_changed)
        QApplication.instance().focusWindowChanged.connect(self._on_focus_changed)

        # Título con el archivo abierto (y, en macOS, icono del documento en la barra).
        self.controller.source_changed.connect(self._on_source_changed)
        # Soltar un audio en cualquier parte de la ventana lo abre.
        self.setAcceptDrops(True)

    def _on_focus_changed(self, *_args) -> None:  # noqa: ANN002
        """Los atajos del editor solo existen con esta ventana delante y sin estar escribiendo en un campo."""
        focus = QApplication.focusWidget()
        writing = isinstance(focus, QLineEdit | QAbstractSpinBox) or (
            isinstance(focus, QTextEdit | QPlainTextEdit) and not focus.isReadOnly())
        wanted = QApplication.activeWindow() is self and not writing
        if wanted != self._editor_shortcuts:
            self._editor_shortcuts = wanted
            self.zen_script_tab.set_shortcuts_enabled(wanted)

    def _on_source_changed(self, path) -> None:  # noqa: ANN001
        self._title_path = path
        self.setWindowFilePath(str(path) if path else "")
        self._refresh_title()

    def _show_brand_mark(self) -> None:
        self._brand_mark.setPixmap(logo_glyph(26, QColor(Palette.ACCENT_PRIMARY), bold=True))

    def refresh_theme(self) -> None:
        """Otro tema con todo abierto: lo que se pinta a partir de datos."""
        self._show_brand_mark()
        self.controller.refresh_theme()

    def refresh_language(self, translate) -> None:  # noqa: ANN001
        """Otro idioma con todo abierto: lo que se escribe a partir de datos."""
        self._base_title = translate(self._base_title)
        self._refresh_title()
        self.menus.refresh_language(translate)
        self.controller.refresh_language(translate)

    def _refresh_title(self) -> None:
        path = getattr(self, "_title_path", None)
        if path is None:
            self.setWindowTitle(self._base_title)
            self.setWindowModified(False)
            return
        name = self.project.name or Path(path).name
        self.setWindowTitle(f"{name} — {APP_NAME}[*]")  # [*]: Qt muestra ahí la marca de «sin guardar»
        self.setWindowModified(self.project.has_changes())

    @staticmethod
    def _dropped_audio(event) -> str | None:  # noqa: ANN001
        from core.validation import SUPPORTED_INPUT_EXTENSIONS
        from engine.project import is_project

        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            local = url.toLocalFile()
            if local and (Path(local).suffix.lower() in SUPPORTED_INPUT_EXTENSIONS or is_project(local)):
                return local
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self.controller.zen_script.transcribing and self._dropped_audio(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: ANN001, N802
        path = self._dropped_audio(event)
        if path:
            event.acceptProposedAction()
            self.controller.load_audio_file(path)

    @staticmethod
    def _detect_compute_badge() -> str:
        from core.platform_utils import compute_device_label

        return compute_device_label()

    def _open_magic_folder(self) -> None:
        from app.magic_folder import MagicFolderDialog

        MagicFolderDialog(self.magic_folder, self).exec()

    def _refresh_magic_button(self) -> None:
        folder = self.magic_folder
        if folder.active:
            pending = folder.pending
            self._magic_btn.setText(tr("Carpeta mágica ● {0}").format(pending) if pending else tr("Carpeta mágica ●"))
            self._magic_btn.setObjectName("SecondaryAccentButton")
        else:
            self._magic_btn.setText(tr("Carpeta mágica"))
            self._magic_btn.setObjectName("QuietButton")
        self._magic_btn.style().unpolish(self._magic_btn)
        self._magic_btn.style().polish(self._magic_btn)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.project.confirm_discard():
            event.ignore()
            return
        self.project.shutdown()
        self.magic_folder.shutdown()
        self.controller.shutdown()
        super().closeEvent(event)
