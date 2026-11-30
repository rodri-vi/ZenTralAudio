"""Cambiar lo dicho: qué cambia en el texto, doble clic, diálogo y cola de cambios."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from engine.voice.textdiff import distribute, plan_changes, sounds_same, tokenize

SENTENCE = "La casa de mi abuela estaba en el centro del pueblo.".split()


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- texto


@pytest.mark.unit
@pytest.mark.parametrize(("new", "changes", "fixes"), [
    ("La mesa de mi abuela estaba en el centro del pueblo.", [(1, 2, "mesa")], []),
    ("La casa vieja de mi abuela estaba en el centro del pueblo.", [(2, 2, "vieja")], []),
    ("La casa de abuela estaba en el centro del pueblo.", [(3, 4, "")], []),
    ("La casa de mi abuela está en el centro, del pueblo.", [(5, 6, "está")], [(8, "centro,")]),
    ("La casa de mí abuela estaba en el centro del pueblo.", [], [(3, "mí")]),  # «mí» suena igual
    ("La casa de mi abuelo, estuvo en el centro del pueblo.", [(4, 6, "abuelo, estuvo")], []),
])
def test_only_what_sounds_different_is_said_again(new: str, changes: list, fixes: list) -> None:
    plan = plan_changes(SENTENCE, new)
    assert [(c.start, c.end, c.text) for c in plan.changes] == changes
    assert plan.text_fixes == fixes


@pytest.mark.unit
def test_text_helpers() -> None:
    assert tokenize("¿ Qué tal ? Bien , gracias .") == ["¿Qué", "tal?", "Bien,", "gracias."]
    assert sounds_same("Qué", "que") and sounds_same("casa,", "Casa")
    assert not sounds_same("esta", "está") and not sounds_same("año", "ano")
    assert distribute(["al", "borozada"], "alborozada") == ["al", "alborozada"] or \
        "alborozada" in distribute(["al", "borozada"], "alborozada")
    assert distribute(["hola", "mundo"], "Hola, mundo.") == ["Hola,", "mundo."]
    assert len(distribute(["uno", "dos", "tres"], "uno dos tres cuatro")) == 3


# --------------------------------------------------------------------------- doble clic


def _tab(app):  # noqa: ANN001, ANN202
    from app.zen_script_tab import Token, ZenScriptTab

    tab = ZenScriptTab()
    tab.resize(1100, 700)
    words = "Hola a todos los que hoy queríais venir".split()
    tab.set_audio_available(True)
    tab.set_tokens([Token(i, i, w) for i, w in enumerate(words)] + [Token(99, None, "borrada")], "")
    tab.show()
    app.processEvents()
    return tab


def _point(tab, char: int):  # noqa: ANN001, ANN202
    from PySide6.QtGui import QTextCursor

    cur = QTextCursor(tab._text.document())  # noqa: SLF001
    cur.setPosition(char)
    return tab._text.cursorRect(cur).center()  # noqa: SLF001


@pytest.mark.unit
def test_double_click_on_a_word_asks_to_change_that_word(app) -> None:  # noqa: ANN001
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab = _tab(app)
    got: list = []
    tab.replace_requested.connect(lambda a, b, m: got.append((a, b, m)))
    start, end = tab._spans[2]  # «todos»  # noqa: SLF001
    QTest.mouseDClick(tab._text.viewport(), Qt.MouseButton.LeftButton, pos=_point(tab, (start + end) // 2))  # noqa: SLF001
    assert got == [(2, 3, "voice")]
    tab.close()


@pytest.mark.unit
def test_double_click_inside_a_selection_changes_the_whole_selection(app) -> None:  # noqa: ANN001
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab = _tab(app)
    got: list = []
    tab.replace_requested.connect(lambda a, b, m: got.append((a, b, m)))
    view = tab._text  # noqa: SLF001
    view.select_range(tab._spans[3][0], tab._spans[5][1])  # «los que hoy»  # noqa: SLF001
    middle = _point(tab, tab._spans[4][0] + 1)  # noqa: SLF001
    # Como un doble clic real: pulsar, soltar (Qt borra la selección) y doble clic.
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=middle)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=middle)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=middle)
    assert got[-1] == (3, 6, "voice")
    assert view.selected_range() is not None  # la selección se ve mientras se edita
    tab.close()


@pytest.mark.unit
def test_enter_edits_the_selection_and_deleted_words_are_not_editable(app) -> None:  # noqa: ANN001
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab = _tab(app)
    got: list = []
    tab.replace_requested.connect(lambda a, b, m: got.append((a, b, m)))
    tab._text.select_range(tab._spans[0][0], tab._spans[1][1])  # noqa: SLF001
    QTest.keyClick(tab._text, Qt.Key.Key_Return)  # noqa: SLF001
    assert got == [(0, 2, "voice")]
    start, end = tab._spans[-1]  # noqa: SLF001
    tab._on_edit_requested((start + end) // 2, (start + end) // 2)  # noqa: SLF001
    assert len(got) == 1 and "eliminada" in tab._status.text()  # noqa: SLF001
    tab.close()


@pytest.mark.unit
def test_profile_is_created_from_the_menu_and_the_active_one_is_shown(app) -> None:  # noqa: ANN001
    tab = _tab(app)
    asked: list = []
    tab.create_profile_requested.connect(lambda: asked.append(1))
    assert not tab._profile_label.isVisibleTo(tab) and not tab.command("sample").isEnabled()  # noqa: SLF001
    tab.command("create_profile").trigger()
    assert asked == [1]
    tab.set_profile_name("Ana", "parecido 96 % (excelente)", has_sample=True)
    assert tab._profile_label.isVisibleTo(tab) and "Ana" in tab._profile_label.text()  # noqa: SLF001
    assert tab.command("sample").isEnabled()
    tab.set_voice_progress("Generando…", 0.4)
    assert tab._voice_progress.isVisibleTo(tab) and tab._voice_progress.value() == 40  # noqa: SLF001
    assert not tab.command("create_profile").isEnabled()  # ya hay algo en marcha
    tab.set_voice_progress(None)
    assert not tab._voice_progress.isVisibleTo(tab)  # noqa: SLF001
    tab.close()


# --------------------------------------------------------------------------- diálogo


def _dialog(**over):  # noqa: ANN003, ANN202
    from app.dialogs.replace_dialog import ReplaceDialog

    args = {"original_text": " ".join(SENTENCE), "language": "es", "profile_name": "Ana",
            "profile_detail": "parecido 96 %", "generation_status": (True, ""), "play": lambda *_: None}
    args.update(over)
    return ReplaceDialog(**args)


@pytest.mark.unit
def test_dialog_explains_what_will_happen(app) -> None:  # noqa: ANN001
    dlg = _dialog()
    assert dlg.method == "voice" and dlg.replace_btn.text() == "Decirlo de nuevo"
    dlg.set_text("La mesa de mi abuela estaba en el centro del pueblo.")
    assert "«mesa»" in dlg.plan_lbl.text() and dlg.replace_btn.text() == "Reemplazar" and dlg.replace_btn.isEnabled()
    dlg.set_text("La casa de abuela estaba en el centro del pueblo.")
    assert dlg.replace_btn.text() == "Eliminar" and "No hace falta generar" in dlg.plan_lbl.text()
    dlg.set_text("la casa de mi abuela estaba en el centro del pueblo")
    assert dlg.replace_btn.text() == "Corregir el texto"
    got: list = []
    dlg.replace_requested.connect(got.append)
    dlg.set_text("La mesa de mi abuela estaba en el centro del pueblo.")
    dlg._submit()  # Intro  # noqa: SLF001
    assert got == ["La mesa de mi abuela estaba en el centro del pueblo."]


@pytest.mark.unit
def test_dialog_without_profile_offers_to_create_it(app) -> None:  # noqa: ANN001
    dlg = _dialog(profile_name=None)
    dlg.set_text("La mesa de mi abuela estaba en el centro del pueblo.")
    assert not dlg.replace_btn.isEnabled() and not dlg.create_btn.isHidden() and dlg.create_btn.isEnabled()
    got: list = []
    dlg.create_profile_requested.connect(got.append)
    dlg._submit()  # noqa: SLF001
    assert got == ["La mesa de mi abuela estaba en el centro del pueblo."]
    # Borrar palabras no necesita voz.
    dlg2 = _dialog(profile_name=None)
    dlg2.set_text("La casa de abuela estaba en el centro del pueblo.")
    assert dlg2.replace_btn.isEnabled()


@pytest.mark.unit
def test_dialog_in_catalan_keeps_the_other_ways(app) -> None:  # noqa: ANN001
    dlg = _dialog(language="ca", generation_status=(False, "Todavía no en catalán."))
    dlg.set_text("La taula")
    assert not dlg.replace_btn.isEnabled() and dlg.create_btn.isHidden()
    assert "catalán" in dlg.voice_lbl.text()
    assert [dlg.tabs.tabText(i) for i in (1, 2)] == ["Buscar palabra original", "Regrabar con micrófono"]


@pytest.mark.unit
def test_voice_pick_dialog_and_prefilled_consent(app) -> None:  # noqa: ANN001
    from app.dialogs.voice_profiles_dialog import ConsentForm, VoicePickDialog

    played: list = []
    dlg = VoicePickDialog([200.0, 70.0], played.append)
    assert dlg.index() == 0
    dlg._group.button(1).setChecked(True)  # noqa: SLF001
    assert dlg.index() == 1
    form = ConsentForm("entrevista", confirmed_by="Ana")
    form.mine.setChecked(True)
    assert form.speaker.text() == "Ana"  # no hay que escribirlo dos veces
    form.consent.setChecked(True)
    assert form.values()["name"] == "entrevista" and form.values()["consent_given"]


# --------------------------------------------------------------------------- cola de cambios


class _FakeTab:
    def __init__(self) -> None:
        self.result_bar = SimpleNamespace(
            listen_requested=_Sig(), original_requested=_Sig(), another_requested=_Sig(), undo_requested=_Sig(),
            hide=lambda: None, show_result=lambda *a, **k: None)
        self.messages: list[str] = []

    def set_voice_progress(self, message, fraction=-1.0) -> None:  # noqa: ANN001
        if message:
            self.messages.append(message)

    def set_voice_message(self, message: str) -> None:
        self.messages.append(message)

    def set_status(self, message: str) -> None:
        self.messages.append(message)

    def set_profile_name(self, *a, **k) -> None:  # noqa: ANN002, ANN003
        return None

    def selected_positions(self):  # noqa: ANN201
        return None


class _Sig:
    def connect(self, _slot) -> None:  # noqa: ANN001
        return None


@pytest.fixture()
def voice(app, portable_paths, monkeypatch):  # noqa: ANN001, ANN201
    from PySide6.QtCore import QObject

    from app.voice_controller import VoiceController
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

    x, truth = make_speech(SPEECH)
    session = ZenScriptSession.from_transcription(x, SR, whisper_like(truth), language="es")

    class _Zen(QObject):
        def __init__(self) -> None:
            super().__init__()
            self.session = session
            self.tab = _FakeTab()
            self.ctrl = SimpleNamespace(paths=portable_paths, hold_preview=lambda: None, release_preview=lambda: None)
            self._result = None
            self.edits: list[str] = []

        def _edit(self, label, op, *, audio_changes=True) -> None:  # noqa: ANN001
            self.edits.append(label)
            session.apply(label, op(session.state))

        def _refresh_view(self, _m) -> None:  # noqa: ANN001
            return None

        def _autosave(self) -> None:
            return None

    zen = _Zen()
    vc = VoiceController(zen)
    monkeypatch.setattr(vc, "profile", lambda: SimpleNamespace(name="Ana", embedding=[], language="es"))
    started: list = []
    monkeypatch.setattr(vc, "_start_change", started.append)
    vc.started = started
    vc.keep = zen
    yield vc
    vc.shutdown()


@pytest.mark.unit
def test_a_text_edit_becomes_deletes_fixes_and_voice_changes(voice) -> None:  # noqa: ANN001
    s = voice.session
    # «Hola, eh... buenos días.» → sin «eh...», «buenas tardes.»
    voice.request_change(0, 4, "Hola, buenas tardes.")
    assert voice.keep.edits == []  # «eh...» y el cambio están seguidos: se rehace el bloque entero
    assert [r.text for r in voice.started] == ["buenas tardes."]
    assert voice.started[0].units == (1, 2, 3) and voice.pending_ids() == {1, 2, 3}
    # Una eliminación limpia no genera nada y dos cambios separados van a la cola.
    voice._active = None  # noqa: SLF001
    voice.request_change(4, 10, "Ayer quería contaros sobre el proyecto.")
    assert s.state.order == list(range(10))
    assert [r.text for r in [voice.started[1], *voice._queue]] == ["Ayer", "contaros"] or \
        voice.started[1].text == "Ayer quería contaros"


@pytest.mark.unit
def test_deleting_words_by_text_needs_no_voice(voice) -> None:  # noqa: ANN001
    voice.request_change(7, 10, "sobre proyecto.")
    assert voice.keep.edits == ["Eliminar"] and 8 not in voice.session.state.order and voice.started == []


@pytest.mark.unit
def test_pending_changes_follow_the_words_not_the_positions(voice) -> None:  # noqa: ANN001
    from engine.zenscript.operations import delete

    s = voice.session
    voice.request_change(7, 8, "acerca")
    request = voice.started[0]
    s.apply("Eliminar", delete(s.state, 0, 2))  # mientras tanto se borra algo anterior
    assert voice._locate(request, s.state.order) == (5, 6)  # noqa: SLF001
    s.apply("Eliminar", delete(s.state, 5, 6))  # y ahora la propia palabra
    assert voice._locate(request, s.state.order) is None  # noqa: SLF001


@pytest.mark.unit
def test_editing_a_generated_fragment_again_uses_the_original_words(voice) -> None:  # noqa: ANN001
    from engine.zenscript.model import JoinSetting, PauseMode
    from engine.zenscript.operations import replace

    s = voice.session
    keep = JoinSetting(PauseMode.KEEP)
    wid = s.add_patch(np.zeros((1, 24000), np.float32) + 0.01, "un plan nuevo.", kind="generated", synthetic=True,
                      details={"replaces": [8, 9]})
    s.apply("x", replace(s.state, 8, 10, wid, keep, keep))
    voice.request_change(8, 9, "un plan distinto.")
    request = voice.started[0]
    assert request.units == (wid,) and request.base_ids == (8, 9) and request.text == "un plan distinto."
    base, a, b = voice._base_state(request)  # noqa: SLF001
    assert base.order[a:b] == [8, 9] and wid not in base.order
    voice.restore(8, 9)
    assert s.state.order == list(range(10))


@pytest.mark.unit
def test_undo_of_a_change_survives_later_edits(voice) -> None:  # noqa: ANN001
    from app.voice_controller import ChangeResult, VoiceRequest
    from engine.zenscript.model import JoinSetting, PauseMode
    from engine.zenscript.operations import delete, replace

    s = voice.session
    keep = JoinSetting(PauseMode.KEEP)
    wid = s.add_patch(np.zeros((1, 24000), np.float32) + 0.01, "plan", kind="generated", synthetic=True,
                      details={"replaces": [9]})
    s.apply("cambio", replace(s.state, 9, 10, wid, keep, keep))
    voice.last = ChangeResult(VoiceRequest("plan", (9,), (9,), 8), wid, None, [], 0, s.state)
    s.apply("otra cosa", delete(s.state, 0, 2))
    voice._undo()  # noqa: SLF001
    assert s.state.order == [2, 3, 4, 5, 6, 7, 8, 9]  # vuelve «proyecto.», y lo borrado después sigue borrado


@pytest.mark.unit
def test_insertion_goes_after_its_neighbour(voice) -> None:  # noqa: ANN001
    voice.request_change(8, 10, "el gran proyecto.")
    request = voice.started[0]
    assert request.units == () and request.after == 8 and request.text == "gran"
    assert voice._locate(request, voice.session.state.order) == (9, 9)  # noqa: SLF001


@pytest.mark.unit
def test_without_profile_the_change_waits(voice, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(voice, "profile", lambda: None)
    voice.request_change(7, 8, "acerca")
    assert voice.started == [] and len(voice._queue) == 1  # noqa: SLF001
    monkeypatch.setattr(voice, "profile", lambda: SimpleNamespace(name="Ana"))
    voice._next()  # noqa: SLF001  (lo que ocurre al terminar de crear el perfil)
    assert [r.text for r in voice.started] == ["acerca"]
