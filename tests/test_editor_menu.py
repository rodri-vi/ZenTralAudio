"""Los comandos de Zen Script están en el menú Editar (no en botones) y transcribir bloquea la aplicación."""

from __future__ import annotations

import threading
import time

import pytest

from core.exceptions import JobCancelledError


def _wait(app, cond, timeout=10.0):  # noqa: ANN001, ANN202
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture()
def window(monkeypatch: pytest.MonkeyPatch, portable_paths):  # noqa: ANN001, ANN201
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.configuration import ConfigManager
    from core.job_manager import JobManager

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=2)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    win.show()
    win.activateWindow()
    win.app = app
    yield win
    win.close()
    jm.shutdown(wait=False)
    app.processEvents()


def _words(win):  # noqa: ANN001, ANN202
    from app.zen_script_tab import Token

    tab = win.zen_script_tab
    win.tabs.setCurrentWidget(tab)
    tab.set_audio_available(True)
    tab.set_tokens([Token(i, i, w) for i, w in enumerate("Hola a todos los que venís".split())]
                   + [Token(9, None, "borrada")], "")
    win.app.processEvents()
    return tab


def _select(tab, a, b):  # noqa: ANN001, ANN202
    tab._text.select_range(tab._spans[a][0], tab._spans[b - 1][1])  # noqa: SLF001


# --------------------------------------------------------------------------- menú Editar


@pytest.mark.unit
def test_every_editor_command_is_in_a_menu_and_the_tab_has_no_toolbar(window) -> None:  # noqa: ANN001
    from PySide6.QtWidgets import QMenu, QPushButton

    tab, menus = window.zen_script_tab, window.menus
    for key, action in tab._commands.items():  # noqa: SLF001
        assert any(isinstance(o, QMenu) for o in action.associatedObjects()), key
    edit = {a.text() for m in (menus.edit_menu, menus.pause_menu, menus.profile_menu) for a in m.actions()}
    assert {"Deshacer", "Eliminar", "Cortar bloque", "Dividir", "Pausa personalizada…", "Quitar muletillas",
            "Crear con este audio…", "Opciones del editor…"} <= edit
    buttons = [b.text() for b in tab.findChildren(QPushButton)
               if b.window() is tab.window() and not tab.result_bar.isAncestorOf(b)
               and not tab.corrections_bar.isAncestorOf(b)]
    assert buttons == ["Transcribir", "Corregir texto"]


@pytest.mark.unit
def test_shortcuts_do_not_collide_and_are_in_the_help(window) -> None:  # noqa: ANN001
    tab = window.zen_script_tab
    keys = [a.shortcut().toString() for a in window.actions() if not a.shortcut().isEmpty()]
    assert len(keys) == len(set(keys))
    listed = {(menu, action) for menu, action, k in window.menus.shortcut_rows() if k}
    assert ("Editar", "Eliminar") in listed and ("Pausa", "Cerrar el espacio") in listed
    assert tab.command("undo").shortcut().toString() == "Ctrl+Z"


@pytest.mark.unit
def test_commands_follow_the_selection_and_only_work_with_the_editor_in_front(window) -> None:  # noqa: ANN001
    tab = window.zen_script_tab
    assert not any(a.isEnabled() for k, a in tab._commands.items() if k not in ("settings",))  # noqa: SLF001
    tab = _words(window)
    assert tab.command("fillers").isEnabled() and not tab.command("delete").isEnabled()
    _select(tab, 1, 3)
    assert tab.command("delete").isEnabled() and tab.command("pause_close").isEnabled()
    assert not tab.command("paste").isEnabled() and not tab.command("restore").isEnabled()
    tab.set_clipboard(True)
    tab.set_history(True, False)
    assert tab.command("paste").isEnabled() and tab.command("undo").isEnabled()
    assert not tab.command("redo").isEnabled()
    window.tabs.setCurrentIndex(0)  # en otra pestaña, ⌫ o ⌘Z no tocan el texto
    assert not tab.command("delete").isEnabled() and not tab.command("undo").isEnabled()
    window.tabs.setCurrentWidget(tab)
    assert tab.command("delete").isEnabled()
    _select(tab, 6, 7)  # la palabra eliminada
    assert tab.command("restore").isEnabled() and not tab.command("delete").isEnabled()


@pytest.mark.unit
def test_keyboard_runs_the_commands(window) -> None:  # noqa: ANN001
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab = _words(window)
    got: list = []
    tab.delete_requested.connect(lambda a, b: got.append(("del", a, b)))
    tab.duplicate_requested.connect(lambda a, b: got.append(("dup", a, b)))
    tab.cut_block_requested.connect(lambda a, b: got.append(("cut", a, b)))
    tab.pause_requested.connect(lambda p, m, s: got.append(("pause", p, m, s)))
    tab.undo_requested.connect(lambda: got.append("undo"))
    tab.set_history(True, False)
    _select(tab, 1, 3)
    tab._text.setFocus()  # noqa: SLF001
    ctrl = Qt.KeyboardModifier.ControlModifier
    QTest.keyClick(tab._text, Qt.Key.Key_Backspace)  # noqa: SLF001
    QTest.keyClick(tab._text, Qt.Key.Key_D, ctrl)  # noqa: SLF001
    QTest.keyClick(tab._text, Qt.Key.Key_X, ctrl)  # noqa: SLF001
    QTest.keyClick(tab._text, Qt.Key.Key_2, ctrl | Qt.KeyboardModifier.AltModifier)  # noqa: SLF001
    QTest.keyClick(tab._text, Qt.Key.Key_Z, ctrl)  # noqa: SLF001
    assert got == [("del", 1, 3), ("dup", 1, 3), ("cut", 1, 3), ("pause", 2, "close", None), "undo"]


@pytest.mark.unit
def test_compare_shows_a_notice_to_come_back(window) -> None:  # noqa: ANN001
    tab = _words(window)
    got: list[bool] = []
    tab.compare_toggled.connect(got.append)
    tab.command("compare").trigger()
    assert got == [True] and tab._original_badge.isVisibleTo(tab)  # noqa: SLF001
    tab._original_badge.click()  # noqa: SLF001
    assert got == [True, False] and not tab._original_badge.isVisibleTo(tab)  # noqa: SLF001
    tab.set_compare(True)  # desde el controlador: no vuelve a avisar
    assert got == [True, False] and tab.command("compare").isChecked()


@pytest.mark.unit
def test_editor_options_apply_at_once(window) -> None:  # noqa: ANN001
    tab = window.zen_script_tab
    got: list[dict] = []
    tab.settings_changed.connect(got.append)
    tab.apply_settings({"mode": "precise", "leveling": False, "timing_strength": 0.4})
    assert got == [] and tab.settings()["mode"] == "precise" and tab.settings()["timing_strength"] == 0.4
    tab._dialog.leveling.setChecked(True)  # noqa: SLF001
    assert got[-1]["leveling"] is True


# --------------------------------------------------------------------------- ventana de transcripción


class _Engine:
    """Sustituye a la transcripción real: se queda esperando hasta que se le deja seguir."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.go = threading.Event()
        self.error: str | None = None
        monkeypatch.setattr("models.transcriber.transcribe", self.transcribe)
        monkeypatch.setattr("models.aligner.availability", lambda *_a: (False, "sin alineador."))

    def transcribe(self, buffer, _paths, *, language, cancel_token, progress_cb):  # noqa: ANN001, ANN201
        from tests.test_zenscript_engine import SPEECH, make_speech, whisper_like

        progress_cb(0.5)
        while not self.go.wait(0.02):
            if cancel_token.is_cancelled:
                raise JobCancelledError("cancelado")
        if self.error:
            raise RuntimeError(self.error)
        return whisper_like(make_speech(SPEECH)[1]), {"language": "es"}


@pytest.fixture()
def loaded(window, tmp_path, portable_paths, monkeypatch):  # noqa: ANN001, ANN201
    from engine.audio_io import write_audio
    from engine.audio_types import AudioBuffer
    from tests.test_zenscript_engine import SPEECH, SR, make_speech

    wav = tmp_path / "voz.wav"
    write_audio(AudioBuffer(samples=make_speech(SPEECH)[0], sample_rate=SR), wav, export_format="wav", bit_depth=24,
                paths=portable_paths)
    window.controller.load_audio_file(str(wav))
    zs = window.controller.zen_script
    assert _wait(window.app, lambda: zs._source_samples is not None)  # noqa: SLF001
    window.engine, window.wav = _Engine(monkeypatch), wav
    return window


@pytest.mark.integration
def test_transcribing_blocks_the_app_and_shows_the_percentage(loaded) -> None:  # noqa: ANN001
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win, app = loaded, loaded.app
    zs = win.controller.zen_script
    zs.transcribe("es")
    dlg = zs._transcribe_dialog  # noqa: SLF001
    assert dlg.isVisible() and app.activeModalWidget() is dlg
    assert dlg.windowModality() == Qt.WindowModality.ApplicationModal
    assert _wait(app, lambda: int(dlg.percent.text().split()[0]) >= 44)  # la mitad del 88 % de esa fase
    assert int(dlg.percent.text().split()[0]) < 88
    center = dlg.frameGeometry().center() - win.frameGeometry().center()
    assert abs(center.x()) < 40 and abs(center.y()) < 40
    # Nada de esto hace nada: Escape, Intro, cerrar la ventanita, otro archivo, otra transcripción.
    QTest.keyClick(dlg, Qt.Key.Key_Escape)
    QTest.keyClick(dlg, Qt.Key.Key_Return)
    dlg.close()
    source = win.controller._source_path  # noqa: SLF001
    win.controller.load_audio_file("/tmp/otro.wav")
    zs.transcribe("ca")
    assert zs._transcribe_dialog is dlg and dlg.isVisible() and zs.transcribing  # noqa: SLF001
    assert win.controller._source_path == source  # noqa: SLF001
    win.engine.go.set()
    assert _wait(app, lambda: zs.session is not None)
    assert not zs.transcribing and app.activeModalWidget() is None
    assert win.zen_script_tab._transcribe_btn.isEnabled()  # noqa: SLF001


@pytest.mark.integration
def test_cancel_gives_the_app_back(loaded) -> None:  # noqa: ANN001
    win, app = loaded, loaded.app
    zs = win.controller.zen_script
    zs.transcribe("es")
    zs._transcribe_dialog.cancel_btn.click()  # noqa: SLF001
    assert _wait(app, lambda: not zs.transcribing)
    assert zs.session is None and app.activeModalWidget() is None
    assert win.zen_script_tab._status.text() == "Transcripción cancelada."  # noqa: SLF001
    assert win.zen_script_tab._transcribe_btn.isEnabled()  # noqa: SLF001
    win.engine.go.set()  # y se puede volver a empezar
    zs.transcribe("es")
    assert _wait(app, lambda: zs.session is not None and not zs.transcribing)


@pytest.mark.integration
def test_an_error_gives_the_app_back(loaded, monkeypatch) -> None:  # noqa: ANN001
    win, app = loaded, loaded.app
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *_a, **_k: None)
    win.engine.error = "se ha roto"
    win.engine.go.set()
    zs = win.controller.zen_script
    zs.transcribe("es")
    assert _wait(app, lambda: not zs.transcribing)
    assert app.activeModalWidget() is None and "se ha roto" in win.zen_script_tab._status.text()  # noqa: SLF001


@pytest.mark.integration
def test_cancelling_also_stops_a_profile_that_was_waiting(loaded) -> None:  # noqa: ANN001
    win, app = loaded, loaded.app
    zs = win.controller.zen_script
    zs.voice.start_profile({"name": "x", "speaker": "x", "confirmed_by": "x", "relationship": "self",
                            "consent_given": True})
    assert zs.transcribing
    zs._transcribe_dialog.cancel_btn.click()  # noqa: SLF001
    assert _wait(app, lambda: not zs.transcribing and not zs.voice._creating)  # noqa: SLF001


@pytest.mark.unit
def test_percentage_never_goes_back_nor_past_the_next_real_data() -> None:
    from app.dialogs.transcribe_dialog import ProgressEstimate

    est = ProgressEstimate(120.0, 0.0)  # 4 bloques de 30 s
    seen = []
    for t in range(0, 400):
        if t == 200:  # el primer bloque tarda muchísimo más de lo previsto
            for f in (0.05, 0.15, 0.25):
                est.update("transcribe", f, t)
        seen.append(est.value(t))
        assert seen[-1] < (0.25 if t < 200 else 0.5) * 0.88 + 1e-9
    assert seen == sorted(seen)
    est.update("align", 0.0, 400)
    assert 0.88 <= est.value(400) < 0.99
    est.update("finish", 0.0, 410)
    assert 0.99 <= est.value(500) <= 1.0


@pytest.mark.unit
def test_percentage_follows_the_measured_engine() -> None:
    """Con los tiempos medidos en un M1 (108 s de audio), la barra y lo que queda son razonables."""
    from app.dialogs.transcribe_dialog import ProgressEstimate

    events = [(t, "transcribe", f) for t, f in ((34.1, 0.25), (68.9, 0.51), (102.0, 0.75), (133.3, 1.0))]
    events += [(133.5, "align", 0.0), (138.4, "align", 0.07), (141.0, "align", 0.36), (148.0, "align", 1.0)]
    est, i = ProgressEstimate(108.6, 0.0), 0
    for tick in range(1480):
        t = tick / 10
        while i < len(events) and events[i][0] <= t:
            est.update(events[i][1], events[i][2], t)
            i += 1
        assert abs(est.value(t) - t / 148.8) < 0.07, t
        if t > 40:
            assert abs(est.remaining(t) - (148.8 - t)) < 30, t


@pytest.mark.unit
def test_text_fields_keep_their_own_keys(window) -> None:  # noqa: ANN001
    """En macOS el menú nativo se queda con ⌘X, ⌘V o ⌘Z: al escribir en un campo, esos atajos no existen."""
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QDialog, QLineEdit, QVBoxLayout

    tab = _words(window)
    cut = tab.command("cut")
    tab._text.setFocus()  # noqa: SLF001
    assert _wait(window.app, lambda: cut.shortcut() == QKeySequence("Ctrl+X"))
    dlg = QDialog(window)
    field = QLineEdit("hola")
    QVBoxLayout(dlg).addWidget(field)
    dlg.show()
    dlg.activateWindow()
    field.setFocus()
    assert _wait(window.app, lambda: all(a.shortcut().isEmpty() for a in tab._commands.values()))  # noqa: SLF001
    dlg.close()
    window.activateWindow()
    tab._text.setFocus()  # noqa: SLF001
    assert _wait(window.app, lambda: cut.shortcut() == QKeySequence("Ctrl+X"))
    assert tab.command("delete").shortcut() == QKeySequence("Backspace")


# --------------------------------------------------------------------------- perfil de voz tras transcribir


class _Prompt:
    """Sustituye a la ventana: responde lo que toque y apunta cuántas veces sale."""

    answers: list[str] = []
    shown: list[int] = []

    def __init__(self, saved, _parent) -> None:  # noqa: ANN001
        _Prompt.shown.append(saved)
        self.choice = "cancel"
        self.hinted = None

    def set_recognised(self, name) -> None:  # noqa: ANN001
        self.hinted = name

    def exec(self) -> None:
        self.choice = _Prompt.answers.pop(0)


def _transcribe(win):  # noqa: ANN001, ANN202
    zs = win.controller.zen_script
    win.engine.go.set()
    zs.transcribe("es")
    assert _wait(win.app, lambda: zs.session is not None and not zs.transcribing)
    for _ in range(5):
        win.app.processEvents()
    return zs


@pytest.fixture()
def prompted(loaded, monkeypatch):  # noqa: ANN001, ANN201
    _Prompt.answers, _Prompt.shown = [], []
    monkeypatch.setattr("app.dialogs.voice_profiles_dialog.ProfilePrompt", _Prompt)
    monkeypatch.setattr(loaded.controller.zen_script.voice, "uses_new_engine", lambda: True)
    return loaded


@pytest.mark.integration
def test_after_transcribing_the_voice_profile_is_asked_first(prompted, monkeypatch) -> None:  # noqa: ANN001
    _Prompt.answers = ["create"]
    made: list[int] = []
    voice = prompted.controller.zen_script.voice

    def create() -> None:
        made.append(1)
        voice._creating = True  # noqa: SLF001

    monkeypatch.setattr(voice, "create_profile", create)
    zs = _transcribe(prompted)
    assert _Prompt.shown == [0] and made == [1]
    voice._creating = False  # noqa: SLF001
    _Prompt.shown.clear()  # un proyecto o una sesión ya hecha no pregunta
    zs._sig_session.emit(zs.session, "proyecto")  # noqa: SLF001
    prompted.app.processEvents()
    prompted.app.processEvents()
    assert _Prompt.shown == []


@pytest.mark.integration
def test_loading_a_profile_or_continuing_without_one(prompted, monkeypatch) -> None:  # noqa: ANN001
    zs = prompted.controller.zen_script
    opened: list = []

    def choose(select=None) -> None:  # noqa: ANN001
        opened.append(select)
        if len(opened) == 2:
            zs.session.voice_profile_id = "ana"

    monkeypatch.setattr(zs, "open_voice_profiles", choose)
    _Prompt.answers = ["load", "load"]  # la primera vez se cierra la lista sin elegir: se vuelve a preguntar
    _transcribe(prompted)
    assert len(_Prompt.shown) == 2 and zs.session.voice_profile_id == "ana"
    _Prompt.answers, _Prompt.shown = ["cancel"], []
    zs.session = None
    _transcribe(prompted)
    assert len(_Prompt.shown) == 1 and zs.session.voice_profile_id is None
    # Cancelar es cancelar: aunque después se reconozca la voz, no se pone sola.
    zs.voice._on_recognised((zs.session, "ana"))  # noqa: SLF001
    assert zs.session.voice_profile_id is None


@pytest.mark.unit
def test_profile_prompt_buttons(window) -> None:  # noqa: ANN001
    from app.dialogs.voice_profiles_dialog import ProfilePrompt

    dlg = ProfilePrompt(0, window)
    assert [b.text() for b in (dlg.create_btn, dlg.load_btn, dlg.cancel_btn)] == [
        "Generar perfil de voz", "Cargar perfil de voz…", "Cancelar"]
    assert not dlg.load_btn.isEnabled()  # no hay ninguno guardado
    dlg = ProfilePrompt(2, window)
    dlg.set_recognised("Ana")
    assert "Ana" in dlg.hint.text() and dlg.load_btn.isDefault()
    for button, choice in ((dlg.load_btn, "load"), (dlg.create_btn, "create"), (dlg.cancel_btn, "cancel")):
        button.click()
        assert dlg.choice == choice
    dlg.reject()  # Escape: lo mismo que cancelar
    assert dlg.choice == "cancel"
