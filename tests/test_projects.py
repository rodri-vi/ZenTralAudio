"""Proyectos: se guardan a mano, el original se abre siempre limpio y nada se pierde sin preguntar."""

import json
import time
import zipfile

import numpy as np
import pytest

from core.configuration import ConfigManager
from core.job_manager import JobManager
from engine import project as files
from engine.project import ProjectError, is_project


def _wait(app, cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


class Env:
    def __init__(self, paths, tmp_path):
        from PySide6.QtWidgets import QApplication

        from app.main_window import MainWindow
        from engine.audio_io import write_audio
        from engine.audio_types import AudioBuffer
        from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

        self.app = QApplication.instance() or QApplication([])
        self.paths, self.jm = paths, JobManager(max_workers=2)
        cfg = ConfigManager(paths.config_dir)
        cfg.load()
        self.win = MainWindow(paths=paths, config_manager=cfg, job_manager=self.jm)
        self.ctrl, self.zs, self.project = self.win.controller, self.win.controller.zen_script, self.win.project
        x, self.truth = make_speech(SPEECH)
        self.sr, self.n = SR, len(SPEECH)
        self.wav = tmp_path / "voz.wav"
        if not self.wav.is_file():
            write_audio(AudioBuffer(samples=x, sample_rate=SR), self.wav, export_format="wav", bit_depth=24, paths=paths)
        self._words = whisper_like

    def load(self, path=None):
        self.zs._source_samples = None
        self.ctrl.load_audio_file(str(path or self.wav))
        assert _wait(self.app, lambda: self.zs._source_samples is not None)
        for _ in range(10):
            self.app.processEvents()

    def transcribe(self):
        from engine.zenscript.session import ZenScriptSession, file_fingerprint

        s = ZenScriptSession.from_transcription(self.zs._source_samples, self.sr, self._words(self.truth), language="es",
                                                source_path=str(self.wav), fingerprint=file_fingerprint(self.wav))
        self.zs._sig_session.emit(s, "listo")
        assert _wait(self.app, lambda: self.zs.session is s)
        return s

    def edit(self):
        """Borra una palabra y pone un fragmento en otra."""
        from engine.zenscript.model import JoinSetting, PauseMode
        from engine.zenscript.operations import replace

        s = self.zs.session
        self.win.zen_script_tab.delete_requested.emit(1, 2)
        audio = np.random.default_rng(0).normal(0, 0.05, (s.samples.shape[0], 9600)).astype(np.float32)
        wid = s.add_patch(audio, "nuevo", kind="generated", synthetic=True, details={"replaces": [s.state.order[3]]})
        j = JoinSetting(PauseMode.CLOSE)
        self.zs._edit("cambio", lambda st: replace(st, 3, 4, wid, j, j))
        assert _wait(self.app, lambda: self.zs._result is not None and 1 not in s.state.order)
        return list(s.state.order)

    def close(self):
        self.win.close()
        self.jm.shutdown()
        self.app.processEvents()


@pytest.fixture()
def env(portable_paths, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    made = []

    def make():
        e = Env(portable_paths, tmp_path)
        made.append(e)
        return e

    yield make
    for e in made:
        e.close()


def test_opening_the_original_again_is_always_clean(env):
    e = env()
    before = e.wav.read_bytes()
    e.load()
    e.transcribe()
    e.edit()
    e.ctrl._on_intensity_changed(12)
    e.win.dynamics_tab._knobs["hp_freq"][0].knob.setValue(300)
    assert e.project.has_changes()
    e.load()  # el mismo archivo, en la misma sesión
    assert e.zs.session is None and not e.project.has_changes()
    assert e.ctrl._intensity != 12
    from engine.dsp.channel_strip import DEFAULTS

    assert e.win.dynamics_tab.values() == DEFAULTS
    assert e.wav.read_bytes() == before
    e.close()

    e2 = env()  # y en otra
    e2.load()
    assert not _wait(e2.app, lambda: e2.zs.session is not None, timeout=1.0)


def test_turning_a_knob_right_after_opening_is_heard(env):
    """DINÁMICA Y EQ está activa de serie: el original suena tal cual y el primer mando ya se oye."""
    from engine.dsp import realtime_strip

    realtime_strip.warm_up(background=False)
    e = env()
    e.load()
    tab, pb = e.win.dynamics_tab, e.ctrl._playback
    assert tab.bypass.text() == "ACTIVO"
    assert _wait(e.app, lambda: pb.live_base is not None and pb.samples_processed is not None)
    assert pb.samples_processed is pb.live_base and not pb.live_on  # nada que calcular todavía
    before = pb.live_base.copy()
    control, prm = tab._knobs["output_gain"]
    control.knob.setValue(prm.to_int(-12.0))
    assert pb.live_on  # ya mismo, sin encender nada
    assert _wait(e.app, lambda: e.ctrl._strip_baked and pb.samples_processed is not pb.live_base)
    ratio = np.abs(pb.samples_processed).max() / np.abs(before).max()
    assert 20 * np.log10(ratio) == pytest.approx(-12.0, abs=0.3)


def test_save_close_and_continue_another_day(env, tmp_path, monkeypatch):
    e = env()
    e.load()
    e.transcribe()
    order = e.edit()
    e.ctrl._on_intensity_changed(33)
    e.win.dynamics_tab.set_values({"enabled": True, "hp_freq": 90.0}, emit=True)
    e.ctrl._on_env_enabled_toggled(True)
    e.ctrl._on_acoustic_param_changed("decay_s", 1.7)
    e.ctrl._on_master_ambience_vol(0.25)
    target = tmp_path / "Mi trabajo.zentral"
    monkeypatch.setattr("app.project_controller.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    assert e.project.save()
    assert target.is_file() and not e.project.has_changes()
    assert "Mi trabajo" in e.win.windowTitle()
    assert e.ctrl.config_manager.settings.recent_projects == [str(target)]
    state = e.ctrl.project_state()
    e.close()

    e2 = env()
    e2.ctrl.load_audio_file(str(target))  # doble clic, arrastrar o «Abrir audio»: también vale un proyecto
    assert _wait(e2.app, lambda: e2.zs.session is not None and e2.project.name == "Mi trabajo")
    assert e2.zs.session.state.order == order
    assert len(e2.zs.session.patch_meta) == 1 and e2.zs.session.history.can_undo()
    got = e2.ctrl.project_state()
    assert json.dumps(got, sort_keys=True, default=str) == json.dumps(state, sort_keys=True, default=str)
    assert e2.win.environment_tab._enable_env_chk.isChecked()
    assert e2.win.dynamics_tab.values()["hp_freq"] == 90.0
    assert not e2.project.has_changes()
    e2.ctrl._on_intensity_changed(60)  # con proyecto abierto, un ajuste ya es un cambio
    assert e2.project.has_changes()
    assert e2.project.save() and not e2.project.has_changes()  # ⌘S: sin preguntar


def test_leaving_with_unsaved_edits_asks(env, monkeypatch, tmp_path):
    e = env()
    e.load()
    e.transcribe()
    assert not e.project.has_changes()  # transcribir no es editar
    e.edit()
    answers = []
    monkeypatch.setattr("app.project_controller.ask_save", lambda *_a: answers.append(1) or "cancel")
    session = e.zs.session
    e.ctrl.load_audio_file(str(e.wav))
    e.ctrl.clear_audio()
    e.win.close()
    assert len(answers) == 3 and e.zs.session is session and e.ctrl._source_path is not None
    target = tmp_path / "x.zentral"
    monkeypatch.setattr("app.project_controller.ask_save", lambda *_a: "save")
    monkeypatch.setattr("app.project_controller.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    e.ctrl.clear_audio()
    assert target.is_file() and e.zs.session is None


def test_backup_only_survives_a_crash(env, monkeypatch):
    e = env()
    e.load()
    e.transcribe()
    order = e.edit()
    assert _wait(e.app, lambda: files.has_backup(e.project.backup_dir))
    import shutil

    crash = e.project.backup_dir.with_name("caida")
    shutil.copytree(e.project.backup_dir, crash)
    e.close()
    assert not files.has_backup(e.project.backup_dir)  # cierre normal: nada que ofrecer

    e2 = env()
    shutil.copytree(crash, e2.project.backup_dir, dirs_exist_ok=True)
    project = files.read_backup(e2.project.backup_dir)
    e2.project._load(project)
    assert _wait(e2.app, lambda: e2.zs.session is not None and e2.zs.session.state.order == order)
    assert e2.project.path is None and e2.project.has_changes()  # sigue sin guardar


def test_old_automatic_edits_can_still_be_opened(env):
    e = env()
    e.load()
    s = e.transcribe()
    order = e.edit()
    old = e.paths.projects_dir / "voz-abc.zenscript.json"
    s.save(old)
    e.close()
    e2 = env()
    assert e2.project.old_edits() == [old]
    e2.project.open(old)
    assert _wait(e2.app, lambda: e2.zs.session is not None)
    assert e2.zs.session.state.order == order and e2.project.path is None
    assert not e2.project.has_changes()
    assert old.is_file()


def test_changed_audio_opens_without_the_edits(env, tmp_path, monkeypatch):
    import soundfile as sf

    e = env()
    e.load()
    e.transcribe()
    e.edit()
    target = tmp_path / "p.zentral"
    assert e.project._write(target)
    e.close()
    x, sr = sf.read(str(e.wav))
    sf.write(str(e.wav), x[: len(x) // 2], sr)
    e2 = env()
    errors = []
    monkeypatch.setattr(e2.ctrl, "_show_error", errors.append)
    e2.project.open(target)
    assert _wait(e2.app, lambda: errors)
    assert "no coincide" in errors[0] and e2.zs.session is None and e2.project.path is None


def test_missing_audio_can_be_located(env, tmp_path, monkeypatch):
    e = env()
    e.load()
    e.transcribe()
    e.edit()
    target = tmp_path / "p.zentral"
    assert e.project._write(target)
    e.close()
    moved = tmp_path / "otra" / "voz.wav"
    moved.parent.mkdir()
    e.wav.rename(moved)
    e2 = env()
    e2.wav.unlink()
    monkeypatch.setattr(e2.project, "_locate", lambda p: moved)
    e2.project.open(target)
    assert _wait(e2.app, lambda: e2.zs.session is not None)
    assert e2.zs.session.source_path == str(moved)


def test_files_that_are_not_projects(tmp_path):
    bad = tmp_path / "x.zentral"
    bad.write_bytes(b"no soy un zip")
    with pytest.raises(ProjectError):
        files.read(bad)
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../fuera.txt", "x")
        z.writestr("project.json", "[]")
    with pytest.raises(ProjectError):
        files.read(bad)
    assert not (tmp_path.parent / "fuera.txt").exists()
    assert is_project("a.zentral") and is_project("a.zenscript.json") and not is_project("a.wav")


def test_voice_message_is_shown_whole_and_with_the_task(env):
    e = env()
    tab = e.win.zen_script_tab
    e.win.resize(1280, 800)
    e.win.tabs.setCurrentWidget(tab)
    e.win.show()
    tab.set_voice_progress("Generando «convivencia»…")
    tab.set_voice_message("Se ha reconocido la voz: se usará el perfil «El DISCURSO de SÁNCHEZ tras perder las "
                          "ELECCIONES del 29-N - 20minutos».")
    for _ in range(10):
        e.app.processEvents()
    label = tab._voice_status
    assert "Generando" in label.text() and "Se ha reconocido" in label.text()
    assert label.wordWrap()
    assert label.heightForWidth(label.width()) <= label.height()  # cabe entero
    tab.set_voice_progress(None)
    assert "Doble clic" in label.text()


@pytest.mark.unit
def test_project_files_have_their_own_icon():
    """Negro del tema oscuro con el logo dorado; declarado para los .zentral."""
    from pathlib import Path

    from app.theme import THEMES

    root = Path(__file__).resolve().parent.parent
    for name in ("zentralproject.svg", "zentralproject-small.svg"):
        svg = (root / "resources" / "icons" / name).read_text(encoding="utf-8")
        assert THEMES["dark"]["BG_MAIN"] in svg and THEMES["dark"]["ACCENT_PRIMARY"] in svg
    spec = (root / "packaging" / "ZenTralAudio-macos.spec").read_text(encoding="utf-8")
    assert spec.count('"CFBundleTypeIconFile": PROJECT_ICON') == 1 and spec.count('"UTTypeIconFile": PROJECT_ICON') == 1
