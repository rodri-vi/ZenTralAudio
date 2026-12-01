"""Barra de menús nativa (en macOS, la del sistema) con atajos de teclado y archivos recientes."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMenu,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.zen_script_tab import PAUSE_CHOICES
from core.paths import APP_NAME, APP_VERSION

if TYPE_CHECKING:
    from app.main_window import MainWindow

TAB_TITLES = ("Restauración IA", "Dinámica y EQ", "Ambientes acústicos", "Zen Script")

# Atajos que no son acciones de menú (los define la propia pestaña), para la ayuda.
EXTRA_SHORTCUTS: list[tuple[str, str]] = [
    ("Zen Script", "Cambiar lo dicho: doble clic en la palabra o en lo seleccionado (o Intro)"),
    ("Zen Script", "Clic derecho: las acciones sobre lo seleccionado"),
    ("Forma de onda", "Clic: ir a ese punto · arrastrar: seleccionar fragmento"),
]


def _native(seq: QKeySequence | QKeySequence.StandardKey | str) -> str:
    return QKeySequence(seq).toString(QKeySequence.SequenceFormat.NativeText)


class ShortcutsDialog(QDialog):
    """Tabla con todos los atajos de teclado de la aplicación."""

    def __init__(self, rows: list[tuple[str, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Atajos de teclado")
        self.resize(560, 520)
        layout = QVBoxLayout(self)
        intro = QLabel("Los atajos de una sola tecla no se activan mientras escribes en un campo de texto.")
        intro.setObjectName("SecondaryText")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        table = QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["Menú", "Acción", "Atajo"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        for r, (menu, action, keys) in enumerate(rows):
            for c, text in enumerate((menu, action, keys)):
                table.setItem(r, c, QTableWidgetItem(text))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class MainMenus:
    """Construye y mantiene los menús de la ventana principal."""

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        ctrl = window.controller
        bar = window.menuBar()
        self._shortcut_rows: list[tuple[str, str, str]] = []

        # --- Archivo
        file_menu = bar.addMenu("Archivo")
        self.open_action = self._add(file_menu, "Abrir audio…", ctrl.browse_and_open, QKeySequence.StandardKey.Open)
        self.recent_menu = file_menu.addMenu("Abrir reciente")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._fill_recent()
        file_menu.addSeparator()
        self.open_project_action = self._add(file_menu, "Abrir proyecto…", window.project.open_dialog, "Ctrl+Shift+O")
        self.recent_projects_menu = file_menu.addMenu("Abrir proyecto reciente")
        self.recent_projects_menu.aboutToShow.connect(self._fill_recent_projects)
        self._fill_recent_projects()
        self.save_project_action = self._add(file_menu, "Guardar proyecto", window.project.save,
                                             QKeySequence.StandardKey.Save)
        self.save_project_as_action = self._add(file_menu, "Guardar proyecto como…", window.project.save_as,
                                                "Ctrl+Shift+S")
        file_menu.addSeparator()
        self.export_action = self._add(file_menu, "Exportar…", ctrl.open_export_dialog, "Ctrl+E")
        self._add_commands(file_menu, ("export_txt", "export_srt"))
        self.clear_action = self._add(file_menu, "Quitar audio de la sesión", ctrl.clear_audio)
        file_menu.addSeparator()
        self._add(file_menu, "Carpeta mágica…", window._open_magic_folder)  # noqa: SLF001
        self._add(file_menu, "Modelos IA…", ctrl.open_model_manager)
        self._add(file_menu, "Recursos de ambientes…", ctrl.open_resource_manager)
        settings = self._add(file_menu, "Ajustes…", ctrl.open_settings, QKeySequence.StandardKey.Preferences)
        settings.setMenuRole(QAction.MenuRole.PreferencesRole)  # macOS: menú de la aplicación
        quit_action = self._add(file_menu, "Salir", window.close, QKeySequence.StandardKey.Quit)
        quit_action.setMenuRole(QAction.MenuRole.QuitRole)

        # --- Editar: los comandos de Zen Script (la pestaña no tiene botones para ellos)
        self.edit_menu = bar.addMenu("Editar")
        self._add_commands(self.edit_menu, ("undo", "redo", None, "change", "reuse", "record", "fix", None,
                                            "correct", "propose", "fix_audio", "discard", None, "delete",
                                            "restore", None, "cut", "paste", "duplicate", "split", "join"))
        self.pause_menu = self.edit_menu.addMenu("Pausa")
        self._add_commands(self.pause_menu, [f"pause_{value}" for _label, value in PAUSE_CHOICES])
        self._add_commands(self.edit_menu, ("fillers", "slips", "silences", None, "transcribe"))
        self.profile_menu = self.edit_menu.addMenu("Perfil de voz")
        self._add_commands(self.profile_menu, ("create_profile", "sample", "profiles"))
        self._add_commands(self.edit_menu, (None, "snapshot", "versions", "settings"))

        # --- Reproducción
        play_menu = bar.addMenu("Reproducción")
        self.play_pause_action = self._add(play_menu, "Reproducir / Pausa", ctrl.toggle_play_pause, "Space")
        self._add(play_menu, "Detener", ctrl.stop, "Ctrl+.")
        self._add(play_menu, "Ir al inicio", lambda: ctrl.seek(0.0), "Home")
        play_menu.addSeparator()
        player = window.preview_player
        self._add(play_menu, "Bucle", player.toggle_loop, "L")
        self._add(play_menu, "Procesado ON / OFF (comparar con el original)", player.toggle_bypass, "B")
        self._add(play_menu, "Escuchar A / B", player.toggle_ab, "Shift+B")
        self._add(play_menu, "Guardar B → A", player.snapshot_a_requested.emit)
        self._add_commands(play_menu, ("compare",))
        play_menu.addSeparator()
        self._add(play_menu, "Quitar la selección de fragmento", player.clear_selection_requested.emit, "Escape")

        # --- Ver
        view_menu = bar.addMenu("Ver")
        for index, title in enumerate(TAB_TITLES):
            self._add(view_menu, title, lambda i=index: window.tabs.setCurrentIndex(i), f"Ctrl+{index + 1}")

        # --- Ayuda
        help_menu = bar.addMenu("Ayuda")
        self._add(help_menu, "Atajos de teclado…", self.show_shortcuts, "Ctrl+/")
        self._add(help_menu, "Abrir carpeta de registros", self._open_logs)
        about = self._add(help_menu, f"Acerca de {APP_NAME}", self.show_about)
        about.setMenuRole(QAction.MenuRole.AboutRole)

    def _add(self, menu: QMenu, text: str, slot, shortcut=None) -> QAction:  # noqa: ANN001
        action = QAction(text, self.window)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
            # Activos en toda la ventana; los campos de texto conservan sus propias teclas.
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self._shortcut_rows.append((menu.title(), text.rstrip("…"), _native(shortcut)))
        action.triggered.connect(lambda _checked=False: slot())
        menu.addAction(action)
        # QAction necesita estar en la ventana para que su atajo funcione con el menú cerrado.
        self.window.addAction(action)
        return action

    def _add_commands(self, menu: QMenu, keys: Iterable[str | None]) -> None:
        """Comandos de Zen Script en un menú (``None``: separador), con su atajo en toda la ventana."""
        for key in keys:
            if key is None:
                menu.addSeparator()
                continue
            action = self.window.zen_script_tab.command(key)
            menu.addAction(action)
            self.window.addAction(action)
            if not action.shortcut().isEmpty():
                self._shortcut_rows.append((menu.title(), action.text().rstrip("…"), _native(action.shortcut())))

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        cfg = self.window.config_manager
        existing = [p for p in cfg.settings.recent_files if Path(p).is_file()]
        if not existing:
            empty = self.recent_menu.addAction("(ninguno)")
            empty.setEnabled(False)
            return
        for path in existing:
            action = self.recent_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setStatusTip(path)
            action.triggered.connect(lambda _c=False, p=path: self.window.controller.load_audio_file(p))
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Borrar la lista", self._clear_recent)

    def project_menu(self, parent: QWidget) -> QMenu:
        """Menú del botón «Proyecto» de la cabecera (las mismas acciones que Archivo)."""
        menu = QMenu(parent)
        menu.addAction(self.save_project_action)
        menu.addAction(self.save_project_as_action)
        menu.addSeparator()
        menu.addAction(self.open_project_action)
        menu.addMenu(self.recent_projects_menu)
        return menu

    def _fill_recent_projects(self) -> None:
        from engine.project import display_name

        menu = self.recent_projects_menu
        menu.clear()
        project = self.window.project
        existing = [p for p in self.window.config_manager.settings.recent_projects if Path(p).is_file()]
        for path in existing:
            action = menu.addAction(display_name(path))
            action.setToolTip(path)
            action.triggered.connect(lambda _c=False, p=path: project.open(Path(p)))
        old = project.old_edits()
        if old:
            section = menu.addMenu("Ediciones antiguas (guardado automático)")
            for path in old:
                action = section.addAction(display_name(path))
                action.setToolTip(str(path))
                action.triggered.connect(lambda _c=False, p=path: project.open(p))
        if not existing and not old:
            empty = menu.addAction("(ninguno)")
            empty.setEnabled(False)

    def _clear_recent(self) -> None:
        cfg = self.window.config_manager
        cfg.settings.recent_files = []
        cfg.save()

    def shortcut_rows(self) -> list[tuple[str, str, str]]:
        return list(self._shortcut_rows) + [(m, a, "") for m, a in EXTRA_SHORTCUTS]

    def show_shortcuts(self) -> None:
        ShortcutsDialog(self.shortcut_rows(), self.window).exec()

    def _open_logs(self) -> None:
        from core.platform_utils import open_in_file_manager

        open_in_file_manager(self.window.paths.logs_dir)

    def show_about(self) -> None:
        QMessageBox.about(
            self.window,
            f"Acerca de {APP_NAME}",
            f"<b>{APP_NAME}</b> {APP_VERSION}<br>"
            "Restauración de voz con IA, dinámica y ecualización, ambientes acústicos y edición por texto.<br><br>"
            "Entrega a sonoridad estándar (ITU-R BS.1770) con limitador de pico real.<br>"
            "Las licencias de los modelos están en LICENSES_AI.md.",
        )
