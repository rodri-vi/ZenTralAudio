"""Las pestañas dentro de diálogos («Reemplazar lo dicho») tienen panel sólido en ambos temas."""

from __future__ import annotations

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(("theme", "expected"), [("light", "#f3f3f1"), ("dark", "#1a1a1a")])
def test_replace_dialog_tab_panel_follows_the_theme(monkeypatch: pytest.MonkeyPatch, portable_paths,
                                                    theme: str, expected: str) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.dialogs.replace_dialog import ReplaceDialog
    from app.theme import apply_zentral_theme, set_theme
    from core.paths import AppPaths

    _app = QApplication.instance() or QApplication([])
    previous_qss = _app.styleSheet()
    try:
        apply_zentral_theme(_app, AppPaths.detect(), theme)
        dlg = ReplaceDialog(original_text="casa", language="es", profile_name=None,
                            generation_status=(True, ""), play=lambda *_: None)
        dlg.resize(900, 400)
        dlg.tabs.setCurrentIndex(2)
        dlg.show()
        _app.processEvents()
        img = dlg.grab().toImage()
        page = dlg.tabs.currentWidget()
        corner = page.mapTo(dlg, page.rect().bottomLeft())
        # Antes el panel quedaba sin pintar: negro (#000000) también en el tema claro.
        assert img.pixelColor(corner.x() + 20, corner.y() - 20).name() == expected
        dlg.close()
    finally:
        set_theme("dark")
        _app.setStyleSheet(previous_qss)
