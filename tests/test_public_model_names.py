"""La interfaz muestra «Modelo 1, 2, 3…» y nunca los nombres reales de los modelos."""

from __future__ import annotations

import pytest

from core.configuration import ConfigManager
from core.job_manager import JobManager
from core.paths import AppPaths
from models.public_names import MODEL_NUMBERS, contains_technical_name, public_name, scrub


@pytest.mark.unit
def test_public_names_are_stable_and_unique() -> None:
    assert public_name("deepfilternet3") == "Modelo 1"
    assert public_name("studio_enhance") == "Modelo 6"
    assert len(set(MODEL_NUMBERS.values())) == len(MODEL_NUMBERS)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Procesando voz con DeepFilterNet3...", "Procesando voz con Modelo 1..."),
        ("Error en inferencia de MossFormer2_SE_48K.", "Error en inferencia de Modelo 2."),
        ("Studio Enhance 1/2: eliminando ruido (MossFormerGAN)...", "Modelo 6 1/2: eliminando ruido (Modelo 3)..."),
        ("Pesos de Resemble Enhance no descargados", "Pesos de Modelo 6 no descargados"),
        ("FRCRN_SE_16K no está descargado.", "Modelo 4 no está descargado."),
        ("VoiceFixer está entrenado", "Modelo 5 está entrenado"),
        ("Falta el modelo Whisper small", "Falta el modelo motor de transcripción"),
    ],
)
def test_scrub_replaces_technical_names(raw: str, expected: str) -> None:
    assert scrub(raw) == expected
    assert not contains_technical_name(scrub(raw))


def _visible_texts(root) -> list[str]:  # noqa: ANN001
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QTableWidget, QWidget

    texts: list[str] = []
    for w in [root, *root.findChildren(QWidget)]:
        texts.append(w.toolTip())
        texts.append(w.windowTitle())
        if isinstance(w, QLabel | QAbstractButton):
            texts.append(w.text())
        if isinstance(w, QComboBox):
            texts.extend(w.itemText(i) for i in range(w.count()))
        if isinstance(w, QTableWidget):
            for r in range(w.rowCount()):
                for c in range(w.columnCount()):
                    item = w.item(r, c)
                    if item is not None:
                        texts.append(item.text())
    return [t for t in texts if t]


@pytest.mark.integration
def test_no_technical_model_names_in_main_window(portable_paths: AppPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.dialogs.model_manager_dialog import ModelManagerDialog
    from app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    try:
        combo = win.restoration_tab._model_combo
        assert combo.count() >= 6
        assert all(combo.itemText(i).startswith("Modelo ") for i in range(combo.count()))
        leaks: list[str] = []
        for i in range(combo.count()):
            combo.setCurrentIndex(i)  # cambia la nota del modelo y los parámetros avanzados
            app.processEvents()
            leaks += [t for t in _visible_texts(win) if contains_technical_name(t)]
        dialog = ModelManagerDialog(portable_paths, win.controller.model_registry.list_ui_summaries(), parent=win)
        leaks += [t for t in _visible_texts(dialog) if contains_technical_name(t)]
        dialog.close()
        assert not leaks, leaks
    finally:
        win.close()
        jm.shutdown()
