"""Proyecto de ZenTralAudio (``.zentral``): todo el trabajo sobre una grabación, en un solo archivo.

Guarda decisiones, nunca el audio original: de qué archivo se parte (ruta y huella SHA-256), los
ajustes de todas las pestañas y, si se ha editado desde el texto, la sesión de Zen Script con los
fragmentos nuevos. El original no se toca: al abrirlo por su cuenta está siempre como se grabó.

Es un ZIP con ``project.json``, ``zen.zenscript.json`` y ``zen.assets/*.wav``. La copia de
seguridad de la sesión en curso es lo mismo, sin comprimir, en una carpeta.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.i18n import tr
from engine.zenscript.session import PROJECT_SUFFIX, ZenScriptSession, assets_dir_for

SUFFIX = ".zentral"
VERSION = 1
MANIFEST = "project.json"
ZEN = f"zen{PROJECT_SUFFIX}"
MAX_UNPACKED = 4_000_000_000


class ProjectError(ValueError):
    """El proyecto no se puede abrir o guardar (mensaje para el usuario)."""


def is_project(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(SUFFIX) or name.endswith(PROJECT_SUFFIX)


def display_name(path: str | Path) -> str:
    name = Path(path).name
    for suffix in (SUFFIX, PROJECT_SUFFIX):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


@dataclass
class Project:
    """Proyecto leído. ``folder`` contiene la sesión de Zen Script (temporal en los ``.zentral``)."""

    source_path: Path
    sha256: str | None
    state: dict[str, Any] | None
    zen_file: Path | None
    path: Path | None  # dónde guardar; None en las ediciones antiguas y las recuperadas
    name: str
    _temp: Any = field(default=None, repr=False)

    def load_session(self, samples: np.ndarray, sample_rate: int, mono_source: str = "mix") -> ZenScriptSession | None:
        if self.zen_file is None:
            return None
        session = ZenScriptSession.load(self.zen_file, samples, sample_rate, mono_source)
        session.source_path = str(self.source_path)
        return session

    def close(self) -> None:
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None


def _write_folder(folder: Path, source: dict[str, Any], state: dict[str, Any], session: ZenScriptSession | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if session is not None:
        session.save(folder / ZEN)
    manifest = {"format": "zentralaudio-project", "version": VERSION, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "source": source, "state": state, "zen": ZEN if session is not None else None}
    tmp = folder / f"{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(folder / MANIFEST)


def save(path: Path, source: dict[str, Any], state: dict[str, Any], session: ZenScriptSession | None) -> Path:
    """Guarda en ``path`` de una vez: si algo falla, el proyecto anterior queda intacto."""
    path = Path(path)
    if path.suffix.lower() != SUFFIX:
        path = path.with_name(path.name + SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="zentral_project_") as tmp:
        folder = Path(tmp)
        _write_folder(folder, source, state, session)
        target = path.with_name(f".{path.name}.tmp")
        try:
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(folder).as_posix())
            os.replace(target, path)
        finally:
            target.unlink(missing_ok=True)
    return path


def save_backup(folder: Path, source: dict[str, Any], state: dict[str, Any], session: ZenScriptSession | None) -> None:
    _write_folder(Path(folder), source, state, session)


def clear_backup(folder: Path) -> None:
    """Borra la copia de seguridad (solo lo que escribe ``save_backup``)."""
    folder = Path(folder)
    for name in (MANIFEST, f"{MANIFEST}.tmp", ZEN, ZEN.replace(".json", ".tmp")):
        (folder / name).unlink(missing_ok=True)
    shutil.rmtree(assets_dir_for(folder / ZEN), ignore_errors=True)


def has_backup(folder: Path) -> bool:
    return (Path(folder) / MANIFEST).is_file()


def _read_folder(folder: Path, *, path: Path | None, name: str, temp: Any = None) -> Project:
    try:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        if int(data.get("version", 0)) > VERSION:
            raise ProjectError(tr("El proyecto se creó con una versión más nueva de ZenTralAudio."))
        src = data["source"]
        zen = folder / ZEN if data.get("zen") and (folder / ZEN).is_file() else None
        return Project(Path(str(src["path"])), src.get("sha256"), data.get("state"), zen, path, name, temp)
    except ProjectError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ProjectError(tr("El archivo no es un proyecto de ZenTralAudio válido.")) from exc


def read(path: Path) -> Project:
    """Abre un ``.zentral`` o una edición guardada por versiones anteriores (``.zenscript.json``)."""
    path = Path(path)
    if path.name.lower().endswith(PROJECT_SUFFIX):
        return _read_old(path)
    temp = tempfile.TemporaryDirectory(prefix="zentral_project_")
    folder = Path(temp.name)
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
                raise ProjectError(tr("El proyecto es demasiado grande."))
            assets = assets_dir_for(Path(ZEN)).name
            for info in z.infolist():
                parts = info.filename.split("/")
                known = info.filename in (MANIFEST, ZEN) or (
                    len(parts) == 2 and parts[0] == assets and parts[1].startswith("patch_") and parts[1].endswith(".wav"))
                if known:  # nada fuera de su sitio
                    out = folder.joinpath(*parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        return _read_folder(folder, path=path, name=display_name(path), temp=temp)
    except (OSError, zipfile.BadZipFile) as exc:
        temp.cleanup()
        raise ProjectError(tr("El archivo no es un proyecto de ZenTralAudio válido.")) from exc
    except ProjectError:
        temp.cleanup()
        raise


def read_backup(folder: Path) -> Project:
    """Lee la copia de seguridad desde una copia temporal: la original se va a sobrescribir."""
    temp = tempfile.TemporaryDirectory(prefix="zentral_project_")
    target = Path(temp.name) / "copia"
    shutil.copytree(folder, target)
    try:
        return _read_folder(target, path=None, name=tr("Trabajo recuperado"), temp=temp)
    except ProjectError:
        temp.cleanup()
        raise


def _read_old(path: Path) -> Project:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        src = data["source"]
        return Project(Path(str(src["path"])), src.get("sha256"), None, path, None, display_name(path))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ProjectError(tr("El archivo no es un proyecto de ZenTralAudio válido.")) from exc
