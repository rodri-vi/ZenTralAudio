"""Utilidades multiplataforma para integrar la app con el sistema operativo."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from core.i18n import tr

logger = logging.getLogger("zentralaudio.platform")

IS_MACOS = sys.platform == "darwin"
IS_WINDOWS = os.name == "nt"


def open_in_file_manager(folder: str | Path) -> bool:
    """Abre una carpeta en Finder / Explorador / gestor de archivos.

    Usa QDesktopServices (nativo en las tres plataformas) y, si no hay Qt
    disponible, el comando propio del sistema (``open`` en macOS,
    ``os.startfile`` en Windows y ``xdg-open`` en Linux).
    """
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            return True
    except Exception:
        logger.debug("QDesktopServices no pudo abrir %s", target, exc_info=True)

    try:
        if IS_WINDOWS:
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif IS_MACOS:
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return True
    except Exception:
        logger.warning("No se pudo abrir la carpeta %s", target, exc_info=True)
        return False


def reveal_in_file_manager(file_path: str | Path) -> bool:
    """Muestra un archivo seleccionado en Finder / Explorador (o abre su carpeta)."""
    target = Path(file_path)
    if not target.exists():
        return open_in_file_manager(target.parent)
    try:
        if IS_MACOS:
            subprocess.Popen(["open", "-R", str(target)])
            return True
        if IS_WINDOWS:
            subprocess.Popen(["explorer", f"/select,{target}"])
            return True
    except Exception:
        logger.debug("No se pudo seleccionar %s en el gestor de archivos", target, exc_info=True)
    return open_in_file_manager(target.parent)


def compute_device_label() -> str:
    """Descripción del hardware de inferencia para la barra superior."""
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU CUDA: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    if IS_MACOS:
        import platform

        arch = platform.machine()
        return tr("CPU Apple Silicon (arm64)") if arch == "arm64" else tr("CPU Intel ({0})").format(arch)
    return tr("Modo CPU")
