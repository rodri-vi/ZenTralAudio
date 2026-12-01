"""Cada arranque empieza con los parámetros de serie; las preferencias se conservan."""

import json

from core.configuration import SESSION_FIELDS, AppSettings, ConfigManager


def test_sound_settings_do_not_survive_a_restart(portable_paths):
    cm = ConfigManager(portable_paths.config_dir)
    cm.load()
    cm.settings.last_selected_model = "studio_enhance"
    cm.settings.preview_monitor_volume = 1.2
    cm.settings.channel_strip = {"enabled": True, "hp_freq": 400.0}
    cm.settings.ui_theme = "light"
    cm.settings.recent_files = ["/tmp/a.wav"]
    cm.settings.voice_confirmed_by = "Yo"
    cm.save()
    again = ConfigManager(portable_paths.config_dir)
    again.load()
    default = AppSettings()
    for key in SESSION_FIELDS:
        assert getattr(again.settings, key) == getattr(default, key)
    assert again.settings.ui_theme == "light"
    assert again.settings.recent_files == ["/tmp/a.wav"]
    assert again.settings.voice_confirmed_by == "Yo"


def test_old_files_with_saved_sound_are_ignored(portable_paths):
    path = portable_paths.config_dir / "settings.json"
    path.write_text(json.dumps({"schema_version": 1, "last_selected_model": "studio_enhance", "ui_theme": "light",
                                "channel_strip": {"enabled": True, "high_gain": 12.0}, "preview_monitor_volume": 1.0}))
    cm = ConfigManager(portable_paths.config_dir)
    s = cm.load()
    assert s.channel_strip == {} and s.last_selected_model == AppSettings().last_selected_model
    assert s.preview_monitor_volume == AppSettings().preview_monitor_volume
    assert s.ui_theme == "light"


def test_window_opens_with_factory_values(portable_paths, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.job_manager import JobManager
    from engine.dsp.channel_strip import DEFAULTS

    app = QApplication.instance() or QApplication([])
    path = portable_paths.config_dir / "settings.json"
    path.write_text(json.dumps({"schema_version": 1, "channel_strip": {"enabled": True, "hp_freq": 400.0},
                                "last_selected_model": "studio_enhance"}))
    cm = ConfigManager(portable_paths.config_dir)
    cm.load()
    jobs = JobManager(max_workers=1)
    win = MainWindow(paths=portable_paths, config_manager=cm, job_manager=jobs)
    try:
        assert win.dynamics_tab.values() == DEFAULTS
        assert win.dynamics_tab.bypass.text() == "Activo"
        assert win.controller._selected_model_id == AppSettings().last_selected_model  # noqa: SLF001
        win.dynamics_tab._knobs["hp_freq"][0].knob.setValue(300)  # noqa: SLF001
    finally:
        win.close()
        jobs.shutdown(wait=False)
    cm.save()
    assert "channel_strip" not in json.loads(path.read_text())
    _ = app
