"""Estéreo a mono al principio de la cadena: todo lo demás (ediciones incluidas) parte del mono."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from engine.dsp.downmix import cancels, choose_mono, conform_channels, downmix

SR = 48000


def _wait(app, cond, timeout=20.0):  # noqa: ANN001, ANN202
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- señal


@pytest.mark.unit
def test_downmix_is_the_average_and_warns_about_opposite_phase() -> None:
    t = np.arange(SR) / SR
    x = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    y = (0.2 * np.sin(2 * np.pi * 900 * t)).astype(np.float32)
    st = np.stack([x, y])
    mono = downmix(st)
    assert mono.shape == (1, SR) and mono.dtype == np.float32
    np.testing.assert_allclose(mono[0], (x + y) / 2, atol=1e-6)
    assert downmix(mono) is mono
    assert not cancels(st, mono) and not cancels(np.stack([x, 0 * x]), downmix(np.stack([x, 0 * x])))
    assert cancels(np.stack([x, -x]), downmix(np.stack([x, -x])))
    assert not cancels(np.zeros((2, SR), np.float32), np.zeros((1, SR), np.float32))
    assert conform_channels(mono, 2).shape == (2, SR) and conform_channels(st, 2) is st


@pytest.mark.unit
def test_session_goes_to_mono_and_back_without_losing_anything() -> None:
    from engine.zenscript.model import JoinSetting, PauseMode
    from engine.zenscript.operations import delete, replace
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, make_speech, whisper_like

    x, truth = make_speech(SPEECH)
    st = np.concatenate([x[:1], 0.5 * x[:1]])
    s = ZenScriptSession.from_transcription(st, SR, whisper_like(truth))
    s.apply("Eliminar", delete(s.state, 1, 2))
    t = np.arange(int(0.3 * SR)) / SR
    patch = np.stack([0.2 * np.sin(2 * np.pi * 150 * t), 0.1 * np.sin(2 * np.pi * 300 * t)]).astype(np.float32)
    wid = s.add_patch(patch, "del", kind="recorded", synthetic=False)
    keep = JoinSetting(PauseMode.KEEP)
    s.apply("Corrección", replace(s.state, 3, 4, wid, keep, keep))
    m = s.with_samples(downmix(st))
    m.adopt(s)
    assert m.samples.shape[0] == 1 and m.context.patches[wid].shape[0] == 1
    assert m.state.order == s.state.order and m.history.can_undo() and m.words == s.words
    out = m.render()
    assert out.samples.shape[0] == 1
    assert abs(out.samples.shape[1] - s.render().samples.shape[1]) < 0.05 * SR
    back = m.with_samples(st)
    back.adopt(m)
    np.testing.assert_array_equal(back.context.patches[wid], patch)  # en estéreo, tal como se creó
    np.testing.assert_allclose(back.render().samples, s.render().samples, atol=1e-6)


@pytest.mark.unit
def test_projects_keep_the_stereo_of_the_patches(tmp_path) -> None:  # noqa: ANN001
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, make_speech, whisper_like

    x, truth = make_speech(SPEECH)
    st = np.concatenate([x[:1], 0.5 * x[:1]])
    s = ZenScriptSession.from_transcription(st, SR, whisper_like(truth))
    patch = np.stack([np.full(9600, 0.1), np.full(9600, 0.05)]).astype(np.float32)
    wid = s.add_patch(patch, "x", kind="recorded", synthetic=False)
    mono = downmix(st)
    m = s.with_samples(mono)
    m.adopt(s)
    path = m.save(tmp_path / "zen.zenscript.json")
    again = ZenScriptSession.load(path, mono, SR)  # se abre en mono...
    assert again.context.patches[wid].shape[0] == 1
    np.testing.assert_allclose(again.with_samples(st).context.patches[wid], patch)  # ...y puede volver a estéreo
    assert ZenScriptSession.load(path, st, SR).context.patches[wid].shape[0] == 2


# --------------------------------------------------------------------------- aplicación


class _Env:
    def __init__(self, paths, tmp_path, samples) -> None:  # noqa: ANN001
        from PySide6.QtWidgets import QApplication

        from app.main_window import MainWindow
        from core.configuration import ConfigManager
        from core.job_manager import JobManager
        from engine.audio_io import write_audio
        from engine.audio_types import AudioBuffer

        self.app = QApplication.instance() or QApplication([])
        cfg = ConfigManager(paths.config_dir)
        cfg.load()
        self.jm = JobManager(max_workers=2)
        self.win = MainWindow(paths=paths, config_manager=cfg, job_manager=self.jm)
        self.ctrl, self.zs, self.tab = self.win.controller, self.win.controller.zen_script, self.win.restoration_tab
        self.wav = tmp_path / f"voz{samples.shape[0]}.wav"
        if not self.wav.is_file():
            write_audio(AudioBuffer(samples=samples, sample_rate=SR), self.wav, export_format="wav", bit_depth=24,
                        paths=paths)

    def load(self) -> None:
        before = self.zs._source_samples  # noqa: SLF001
        self.ctrl.load_audio_file(str(self.wav))
        assert _wait(self.app, lambda: self.zs._source_samples is not None  # noqa: SLF001
                     and self.zs._source_samples is not before)  # noqa: SLF001

    def mono(self, mode: str) -> None:
        """Como si se eligiera en el menú del botón."""
        self.tab._fill_mono_menu()  # noqa: SLF001
        next(a for a in self.tab._mono_menu.actions() if a.data() == mode and a.isCheckable()).trigger()  # noqa: SLF001

    @property
    def playing(self) -> np.ndarray:
        return self.ctrl._playback.samples_original  # noqa: SLF001

    def rendered(self) -> np.ndarray:
        assert _wait(self.app, lambda: self.ctrl._playback.samples_processed is not None)  # noqa: SLF001
        return self.ctrl._playback.samples_processed  # noqa: SLF001

    def close(self) -> None:
        self.win.close()
        self.jm.shutdown()


@pytest.fixture()
def env(portable_paths, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from tests.test_zenscript_engine import SPEECH, make_speech

    x = make_speech(SPEECH)[0][:1]
    made: list[_Env] = []

    def make(samples=None):  # noqa: ANN001, ANN202
        made.append(_Env(portable_paths, tmp_path, np.concatenate([x, 0.5 * x]) if samples is None else samples))
        return made[-1]

    make.voice = x
    yield make
    for e in made:
        e.close()


@pytest.mark.integration
def test_button_puts_mono_first_in_the_chain_and_back(env) -> None:  # noqa: ANN001
    e = env()
    assert not e.tab._mono_btn.isEnabled()  # noqa: SLF001
    e.load()
    assert e.tab._mono_btn.isEnabled() and not e.tab._mono_btn.isChecked()  # noqa: SLF001
    stereo = e.playing
    assert stereo.shape[0] == 2 and e.rendered().shape[0] == 2
    original = e.wav.read_bytes()
    with e.ctrl._pb_lock:  # noqa: SLF001
        e.ctrl._playback.position_frames = 12345  # noqa: SLF001
        e.ctrl._playback.selection_frames = (1000, 40000)  # noqa: SLF001
    e.mono("mix")
    assert e.playing.shape[0] == 1
    np.testing.assert_allclose(e.playing, stereo.mean(axis=0, keepdims=True), atol=1e-6)
    assert e.zs._source_samples is e.playing  # Zen Script parte también del mono  # noqa: SLF001
    assert e.rendered().shape[0] == 1
    assert e.ctrl._playback.position_frames == 12345  # noqa: SLF001
    assert e.ctrl._playback.selection_frames == (1000, 40000)  # noqa: SLF001
    assert "L+R" in e.tab._meta_channels.text() and "L+R" in e.tab._mono_btn.text()  # noqa: SLF001
    assert e.ctrl._source_meta["channels"] == 1  # al exportar se propone mono  # noqa: SLF001
    e.mono("")
    assert e.playing is stereo and "Estéreo" in e.tab._meta_channels.text()  # noqa: SLF001
    assert e.rendered().shape[0] == 2 and e.wav.read_bytes() == original


@pytest.mark.integration
def test_each_audio_starts_in_stereo_and_mono_files_have_no_button(env) -> None:  # noqa: ANN001
    e = env()
    e.load()
    e.mono("mix")
    assert e.ctrl.project_state()["mono_input"] is True
    e.load()
    assert e.playing.shape[0] == 2 and not e.tab._mono_btn.isChecked()  # noqa: SLF001
    assert e.ctrl.project_state()["mono_input"] is False
    e.mono("mix")
    e.ctrl.clear_audio()
    assert not e.tab._mono_btn.isEnabled() and not e.tab._mono_btn.isChecked()  # noqa: SLF001
    m = env(env.voice)
    m.load()
    assert not m.tab._mono_btn.isEnabled() and m.playing.shape[0] == 1  # noqa: SLF001


def _edit(e, speech) -> None:  # noqa: ANN001
    from engine.zenscript.session import ZenScriptSession, file_fingerprint
    from tests.test_zenscript_engine import make_speech, whisper_like

    s = ZenScriptSession.from_transcription(e.zs._source_samples, SR, whisper_like(make_speech(speech)[1]),  # noqa: SLF001
                                            source_path=str(e.wav), fingerprint=file_fingerprint(e.wav))
    e.zs._sig_session.emit(s, "listo")  # noqa: SLF001
    assert _wait(e.app, lambda: e.zs.session is s)
    e.win.zen_script_tab.delete_requested.emit(1, 2)
    assert _wait(e.app, lambda: e.zs._result is not None and e.playing is e.zs._result.samples)  # noqa: SLF001


@pytest.mark.integration
def test_edits_survive_and_are_redone_from_the_mono(env) -> None:  # noqa: ANN001
    from tests.test_zenscript_engine import SPEECH

    e = env()
    e.load()
    _edit(e, SPEECH)
    order, frames = list(e.zs.session.state.order), e.playing.shape[1]
    assert e.playing.shape[0] == 2
    e.mono("mix")
    assert _wait(e.app, lambda: e.playing.shape[0] == 1 and e.zs._result is not None)  # noqa: SLF001
    assert e.zs.session.state.order == order and e.zs.session.samples.shape[0] == 1
    assert e.zs._source_samples is e.zs.session.samples  # noqa: SLF001
    assert abs(e.playing.shape[1] - frames) < 0.05 * SR
    e.win.zen_script_tab.undo_requested.emit()
    assert _wait(e.app, lambda: len(e.zs.session.state.order) == len(SPEECH))
    e.win.zen_script_tab.redo_requested.emit()
    e.win.zen_script_tab.compare_toggled.emit(True)  # el «original» es ya la grabación en mono
    assert _wait(e.app, lambda: e.playing is e.zs.session.samples)
    e.win.zen_script_tab.compare_toggled.emit(False)
    e.mono("")
    assert _wait(e.app, lambda: e.playing.shape[0] == 2 and e.zs._result is not None  # noqa: SLF001
                 and e.playing is e.zs._result.samples)  # noqa: SLF001
    assert e.zs.session.state.order == order


@pytest.mark.integration
def test_project_reopens_in_mono(env, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from tests.test_zenscript_engine import SPEECH

    e = env()
    e.load()
    e.mono("mix")
    _edit(e, SPEECH)
    target = tmp_path / "Mono.zentral"
    monkeypatch.setattr("app.project_controller.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    assert e.win.project.save() and not e.win.project.has_changes()
    state, order = e.ctrl.project_state(), list(e.zs.session.state.order)
    e.close()
    e2 = env()
    e2.ctrl.load_audio_file(str(target))
    assert _wait(e2.app, lambda: e2.zs.session is not None and e2.win.project.name == "Mono")
    assert e2.zs.session.samples.shape[0] == 1 and e2.zs.session.state.order == order
    assert e2.tab._mono_btn.isChecked()  # noqa: SLF001
    assert json.dumps(e2.ctrl.project_state(), sort_keys=True, default=str) == json.dumps(state, sort_keys=True, default=str)
    assert _wait(e2.app, lambda: e2.zs._result is not None and e2.playing is e2.zs._result.samples)  # noqa: SLF001
    assert not e2.win.project.has_changes()
    e2.mono("")  # un proyecto en mono puede volver al estéreo del archivo
    assert _wait(e2.app, lambda: e2.playing.shape[0] == 2)
    assert e2.win.project.has_changes()


@pytest.mark.integration
def test_not_while_the_voice_is_working_and_warns_about_phase(env, monkeypatch) -> None:  # noqa: ANN001
    warned: list = []
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *a, **k: warned.append(a[1]))
    e = env(np.concatenate([env.voice, -env.voice]))
    e.load()
    e.zs.voice._creating = True  # noqa: SLF001
    e.mono("mix")
    assert e.playing.shape[0] == 2 and not e.tab._mono_btn.isChecked() and not warned  # noqa: SLF001
    e.zs.voice._creating = False  # noqa: SLF001
    e.mono("mix")
    assert e.playing.shape[0] == 1 and warned == ["Canales en contrafase"]


# --------------------------------------------------------------------------- qué canal


def _voice() -> np.ndarray:
    from tests.test_zenscript_engine import SPEECH, make_speech

    v = make_speech(SPEECH)[0][0]
    return (0.5 * v / np.abs(v).max()).astype(np.float32)


@pytest.mark.unit
def test_downmix_can_take_one_channel() -> None:
    st = np.stack([np.full(100, 0.1), np.full(100, 0.3)]).astype(np.float32)
    np.testing.assert_array_equal(downmix(st, "ch0"), st[:1])
    np.testing.assert_array_equal(downmix(st, "ch1"), st[1:])
    np.testing.assert_allclose(downmix(st, "mix"), 0.2, atol=1e-6)
    np.testing.assert_array_equal(conform_channels(st, 1, "ch1"), st[1:])


@pytest.mark.unit
def test_automatic_mono_takes_what_sounds_best() -> None:
    rng = np.random.default_rng(1)
    v = _voice()

    def noise(level: float) -> np.ndarray:
        return (level * rng.standard_normal(v.size)).astype(np.float32)

    def auto(left: np.ndarray, right: np.ndarray) -> str:
        return choose_mono(np.stack([left, right]).astype(np.float32), SR).source

    assert auto(v, v) == "mix" and auto(v + noise(1e-3), 0.3 * v + noise(1e-3)) == "mix"
    assert auto(v, 0 * v) == "ch0" and auto(noise(2e-5), v) == "ch1"  # un canal vacío
    assert auto(v + noise(1e-3), noise(3e-2)) == "ch0"  # solo ruido
    assert auto(v + noise(2e-2), v + noise(1e-3)) == "ch1"  # mucho más ruido
    assert auto(np.clip(6 * v, -1, 1), v) == "ch1"  # saturado
    assert auto(v + noise(1e-3), -v + noise(1e-3)) != "mix"  # contrafase
    wide = (0.2 * np.repeat(rng.random(v.size // 4800 + 1) > 0.5, 4800)[: v.size] * rng.standard_normal(v.size)).astype(np.float32)
    for ms in (0.3, 2, 8):  # el mismo sonido con retardo: al juntarlos se anulan tonos
        assert auto(wide + noise(1e-3), np.roll(wide, int(ms * SR / 1000)) + noise(1e-3)) != "mix"
    assert auto(wide + noise(1e-3), 0.8 * wide + noise(1e-3)) == "mix"
    half = v.size // 2
    a, b = v.copy(), v.copy()
    a[half:] *= 0.05
    b[:half] *= 0.05
    assert auto(a + noise(1e-3), b + noise(1e-3)) == "mix"  # una persona en cada canal: no se pierde a nadie
    assert choose_mono(np.zeros((2, SR), np.float32), SR).source == "mix"
    assert choose_mono(np.zeros((2, 10), np.float32), SR).source == "mix"


@pytest.mark.unit
def test_patches_follow_the_chosen_channel() -> None:
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, make_speech, whisper_like

    x, truth = make_speech(SPEECH)
    st = np.concatenate([x[:1], 0.5 * x[:1]])
    s = ZenScriptSession.from_transcription(st, SR, whisper_like(truth))
    patch = np.stack([np.full(9600, 0.1), np.full(9600, 0.05)]).astype(np.float32)
    wid = s.add_patch(patch, "x", kind="recorded", synthetic=False)
    right = s.with_samples(downmix(st, "ch1"), "ch1")
    np.testing.assert_array_equal(right.context.patches[wid], patch[1:])
    left = right.with_samples(downmix(st, "ch0"), "ch0")  # de un canal a otro, sin pasar por el estéreo
    np.testing.assert_array_equal(left.context.patches[wid], patch[:1])
    np.testing.assert_array_equal(left.with_samples(st).context.patches[wid], patch)


@pytest.mark.integration
def test_menu_chooses_the_channel_and_the_waveform_shows_only_that_one(env) -> None:  # noqa: ANN001
    e = env()
    e.load()
    wave = e.tab.waveform
    stereo = e.playing
    assert wave._labels == ("L", "R") and wave._peaks_max.shape[0] == 2  # noqa: SLF001
    for mode, want, name in (("ch1", stereo[1:], "canal derecho"), ("ch0", stereo[:1], "canal izquierdo"),
                             ("mix", stereo.mean(axis=0, keepdims=True), "L+R")):
        e.mono(mode)
        np.testing.assert_allclose(e.playing, want, atol=1e-6)
        assert wave._labels == (f"Mono · {name}",) and wave._peaks_max.shape[0] == 1  # noqa: SLF001
        assert wave._lanes == 2  # a la escala de un canal del estéreo  # noqa: SLF001
        np.testing.assert_allclose(wave._peaks_max.max(), want.max(), atol=1e-6)  # noqa: SLF001
        assert name in e.tab._meta_channels.text()  # noqa: SLF001
        e.tab._fill_mono_menu()  # noqa: SLF001
        assert [a.data() for a in e.tab._mono_menu.actions() if a.isChecked()] == [mode]  # noqa: SLF001
    sounding = e.playing
    e.mono("auto")  # da lo mismo que ya sonaba: no se rehace nada
    assert e.playing is sounding and "auto" in e.tab._mono_btn.text()  # noqa: SLF001
    assert e.ctrl.project_state()["mono_source"] == "mix"
    wave.resize(400, 200)
    assert not wave.grab().isNull()
    e.mono("")
    assert e.playing is stereo and wave._labels == ("L", "R")  # noqa: SLF001


@pytest.mark.integration
def test_one_channel_with_edits_and_project(env, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from tests.test_zenscript_engine import SPEECH

    e = env()
    e.load()
    _edit(e, SPEECH)
    e.mono("ch1")
    assert _wait(e.app, lambda: e.playing.shape[0] == 1 and e.zs._result is not None)  # noqa: SLF001
    assert e.tab.waveform._labels == ("Mono · canal derecho",)  # noqa: SLF001
    right = e.zs.session.samples
    e.mono("ch0")
    assert _wait(e.app, lambda: e.zs.session.samples is not right and e.zs._result is not None  # noqa: SLF001
                 and e.playing is e.zs._result.samples)  # noqa: SLF001
    np.testing.assert_allclose(e.zs.session.samples, 2 * right, atol=1e-4)
    target = tmp_path / "Canal.zentral"
    monkeypatch.setattr("app.project_controller.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    assert e.win.project.save()
    left = e.zs.session.samples
    e.close()
    e2 = env()
    e2.ctrl.load_audio_file(str(target))
    assert _wait(e2.app, lambda: e2.zs.session is not None and e2.win.project.name == "Canal")
    np.testing.assert_array_equal(e2.zs.session.samples, left)
    assert e2.ctrl._mono_mode == "ch0" and not e2.win.project.has_changes()  # noqa: SLF001


@pytest.mark.integration
def test_if_the_edits_cannot_be_redone_it_stays_as_it_was(env, monkeypatch) -> None:  # noqa: ANN001
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH

    e = env()
    e.load()
    e.mono("ch1")
    _edit(e, SPEECH)
    errors: list = []
    monkeypatch.setattr(e.ctrl, "_show_error", lambda text, *a: errors.append(text))
    monkeypatch.setattr(ZenScriptSession, "with_samples", lambda *a, **k: 1 / 0)
    e.mono("ch0")
    assert _wait(e.app, lambda: bool(errors))
    assert e.ctrl._mono_mode == "ch1" and "derecho" in e.tab._mono_btn.text()  # noqa: SLF001


@pytest.mark.unit
def test_old_projects_keep_the_average() -> None:
    from app.app_controller import AppController

    st = np.zeros((2, SR), np.float32)
    of = AppController._mono_of_project  # noqa: SLF001
    assert of({"mono_input": True}, st, SR) == ("mix", "mix") and of({"mono_input": False}, st, SR) == ("", None)
    assert of({"mono_input": True, "mono_mode": "auto", "mono_source": "ch1"}, st, SR) == ("auto", "ch1")
    assert of({"mono_input": True, "mono_mode": "ch7"}, st, SR) == ("mix", "mix")
    assert of({"mono_input": True, "mono_mode": "ch1"}, st[:1], SR) == ("", None)
