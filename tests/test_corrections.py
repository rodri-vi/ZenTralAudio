"""Corregir el texto (propuestas) y arreglar después el audio; cada arreglo queda como una edición normal."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RUNNERS = Path(__file__).resolve().parent.parent / "models" / "isolated_runners"
if str(RUNNERS) not in sys.path:
    sys.path.insert(0, str(RUNNERS))

import grammar_mlx  # noqa: E402
import grammar_rules as rules  # noqa: E402

from engine.zenscript import corrections as fixes  # noqa: E402
from engine.zenscript import disfluency  # noqa: E402
from engine.zenscript.model import Correction, EditState  # noqa: E402


def _wait(app, cond, timeout=20.0):  # noqa: ANN001, ANN202
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- qué cambios se admiten


@pytest.mark.unit
@pytest.mark.parametrize(("old", "new", "ok"), [
    ("la colegio nuevo", "el colegio nuevo", True),
    ("los niños estaba jugando", "los niños estaban jugando", True),
    ("ayer voy al mercado", "ayer fui al mercado", True),
    ("pienso de que sí", "pienso que sí", True),
    ("me di cuenta que no", "me di cuenta de que no", True),
    ("fuimos a la a la playa", "fuimos a la playa", True),
    ("no me ha hizo caso", "no me ha hecho caso", True),
    ("la colegio nuevo", "la escuela nueva", False),  # otra palabra
    ("quiero una aula grande", "quiero una sala grande", False),
    ("el edificio es bastante grande", "el edificio es grande", False),  # quita contenido
    ("hemos llegado tarde", "llegamos tarde", False),  # otro tiempo
    ("tiene 25 años", "tiene 26 años", False),
    ("vino el alcalde", "vino el alcalde de la ciudad", False),  # añade ideas
])
def test_only_corrections_are_admitted(old: str, new: str, ok: bool) -> None:
    words = old.split()
    edits = rules.split(words, new.split())
    assert edits and all(rules.admissible(words, e, "es") for e in edits) is ok


@pytest.mark.unit
def test_spanish_rules_without_doubt() -> None:
    def fixed(text: str) -> str:
        words = text.split()
        return " ".join(rules.apply(words, [rules.with_marks(words, e) for e in rules.sure_edits(words, "es")]))

    assert fixed("Tiene una aula de música.") == "Tiene un aula de música."
    assert fixed("Vamos a la aula, ¿vale?") == "Vamos al aula, ¿vale?"
    assert fixed("Andé mucho y ella es más mejor que tú.") == "Anduve mucho y ella es mejor que tú."
    assert fixed("Contra más lo pienso, peor.") == "Cuanto más lo pienso, peor."
    assert fixed("Detrás mío había gente y tú lo dijistes.") == "Detrás de mí había gente y tú lo dijiste."
    assert fixed("El agua del aula está fría.") == "El agua del aula está fría."
    assert rules.sure_edits("una aula".split(), "en") == []


@pytest.mark.unit
def test_marks_and_capitals_survive() -> None:
    words = "El directora, ¿está sucios?".split()
    assert rules.with_marks(words, rules.Edit(0, 1, ("la",))).words == ("La",)
    assert rules.with_marks(words, rules.Edit(3, 4, ("sucia",))).words == ("sucia?",)


@pytest.mark.unit
def test_only_plausible_alternatives_are_tried() -> None:
    def tried(text: str) -> set[str]:
        words = text.split()
        return {" ".join(e.words) for e in rules.candidates(words, "es")}

    assert tried("la colegio abre") == {"el"}
    assert tried("el instalaciones cierran") == {"los", "las"}
    assert "el nuevo" in tried("la nueva gimnasio abre")
    assert tried("la casa blanca") == set() == tried("los niños juegan")


class _Model:
    """Sustituye al modelo de lenguaje: propone lo que se le diga y puntúa por una lista de aciertos."""

    def __init__(self, proposal: str, good: dict[str, float]) -> None:
        self.worker = grammar_mlx.Corrector.__new__(grammar_mlx.Corrector)
        self.worker.language = "es"
        self.worker.propose = lambda _s: proposal
        self.worker.natural = lambda _c, rows, **_k: [sum(v for k, v in good.items() if k in r) for r in rows]


@pytest.mark.unit
def test_each_change_has_to_improve_the_sentence() -> None:
    worker = _Model("Vamos a ver qué pasará mañana en el colegio.", {"el colegio": 7.0, "pasará": -0.7}).worker
    got = worker.correct("Vamos a ver qué pasa mañana en la colegio.".split())
    assert [(e["start"], e["words"]) for e in got] == [(7, ["el"])]  # «pasa» se queda
    same = _Model("Todo está bien.", {}).worker
    assert same.correct("Todo está bien.".split()) == []


# --------------------------------------------------------------------------- de frases a propuestas


def _words(text: str) -> tuple[list[int], list[disfluency.Said], dict[int, str]]:
    said = [disfluency.Said(i, w) for i, w in enumerate(text.split())]
    return list(range(len(said))), said, disfluency.find(said, "es")


@pytest.mark.unit
def test_sentences_are_clean_and_remember_their_words() -> None:
    order, said, marks = _words("Y acabamos. Es que, mmm, que la colegio… abre. Fin.")
    found = fixes.sentences(said, marks)
    assert [f.words for f in found] == [["Y", "acabamos."], ["Es", "que", "la", "colegio", "abre."], ["Fin."]]
    assert found[1].owner == [2, 5, 6, 7, 8]
    edits = [[], [{"start": 2, "end": 3, "words": ["el"]}], []]
    got = fixes.propose(order, said, marks, found, edits)
    assert Correction((6,), 5, "el", "grammar") in got
    assert {(c.units, c.kind) for c in got if not c.text} == {((3,), "repeat"), ((4,), "filler")}
    long = [disfluency.Said(i, "palabra," if i % 12 == 11 else "palabra") for i in range(100)]
    assert max(len(f.words) for f in fixes.sentences(long, {})) <= fixes.MAX_SENTENCE


@pytest.mark.unit
def test_repeats_that_show_up_after_correcting_are_removed_too() -> None:
    order, said, marks = _words("el nuevo gimnasio y el instecciones en, el instalaciones deportivas.")
    found = fixes.sentences(said, marks)
    edits = [[{"start": 4, "end": 6, "words": ["las", "instalaciones"]}, {"start": 7, "end": 8, "words": ["las"]}]]
    got = fixes.propose(order, said, marks, found, edits)
    state = EditState(order=order, corrections=tuple(got))
    removed, changes = fixes.plan(state, lambda w: said[w].text)
    final = fixes.remove(state, removed).order
    text = []
    for k in final:
        c = next((c for c in changes if k in order[c.start : c.end]), None)
        text += [c.text] if c is not None and k == order[c.start] else [] if c is not None else [said[k].text]
    assert " ".join(text) == "el nuevo gimnasio y las instalaciones deportivas."


# --------------------------------------------------------------------------- estado


def _state(text: str, corrections: list[Correction]) -> tuple[EditState, list[str]]:
    words = text.split()
    return fixes.add(EditState(order=list(range(len(words)))), corrections), words


@pytest.mark.unit
def test_corrections_are_undone_saved_and_never_change_the_audio() -> None:
    state, _w = _state("hemos visitado la colegio", [Correction((2,), 1, "el")])
    assert EditState.from_dict(state.to_dict()).corrections == state.corrections
    assert state.audio_dict() == EditState(order=state.order).audio_dict()
    assert "corrections" not in EditState(order=[1]).to_dict()  # los proyectos de antes no cambian
    assert fixes.counts(state) == (0, 1)
    again = fixes.add(state, [Correction((2, 3), 1, "el instituto", "manual")])  # la nueva manda
    assert [c.text for c in again.corrections] == ["el instituto"]
    assert fixes.change_text(state, state.corrections[0], "un").corrections[0].text == "un"
    assert fixes.drop(state, state.corrections).corrections == ()
    cut = state.copy()
    cut.order.remove(2)
    assert fixes.prune(cut).corrections == ()  # esa palabra ya no está


@pytest.mark.unit
def test_nearby_changes_are_said_together() -> None:
    text = "vemos la nueva gimnasio y el pistas con, con todo"
    state, words = _state(text, [Correction((1, 2), 0, "el nuevo"), Correction((5,), 4, "las"),
                                 Correction((7,), 6, "", "repeat"), Correction((), 8, "el")])
    removed, changes = fixes.plan(state, lambda w: words[w])
    assert [(c.start, c.end, c.text) for c in changes] == [(1, 3, "el nuevo"), (5, 6, "las"), (9, 9, "el")]
    assert [(p.start, p.end) for p in removed] == [(7, 8)]
    # Pegadas o con una palabra en medio: un solo empalme, con lo que sobra al lado incluido.
    state, words = _state("y mmm, la colegio grandes abre", [Correction((1,), 0, "", "filler"), Correction((2,), 1, "el"),
                                                             Correction((4,), 3, "grande")])
    removed, changes = fixes.plan(state, lambda w: words[w])
    assert removed == [] and [(c.start, c.end, c.text) for c in changes] == [(1, 5, "el colegio grande")]
    assert len(changes[0].corrections) == 3


# --------------------------------------------------------------------------- aplicación


@pytest.fixture()
def env(portable_paths, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from core.configuration import ConfigManager
    from core.job_manager import JobManager
    from engine.audio_io import write_audio
    from engine.audio_types import AudioBuffer
    from engine.zenscript.session import ZenScriptSession, file_fingerprint
    from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=2)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    x, truth = make_speech(SPEECH)
    wav = tmp_path / "voz.wav"
    write_audio(AudioBuffer(samples=x, sample_rate=SR), wav, export_format="wav", bit_depth=24, paths=portable_paths)
    win.controller.load_audio_file(str(wav))
    zs = win.controller.zen_script
    assert _wait(app, lambda: zs._source_samples is not None)  # noqa: SLF001
    s = ZenScriptSession.from_transcription(zs._source_samples, SR, whisper_like(truth), language="es",  # noqa: SLF001
                                            source_path=str(wav), fingerprint=file_fingerprint(wav))
    zs._sig_session.emit(s, "listo")  # noqa: SLF001
    assert _wait(app, lambda: zs.session is s)
    win.tabs.setCurrentWidget(win.zen_script_tab)
    yield SimpleNamespace(app=app, win=win, zs=zs, tab=win.zen_script_tab, s=s, monkeypatch=monkeypatch)
    win.close()
    jm.shutdown()


def _grammar(e, edits_for):  # noqa: ANN001, ANN202
    from models import grammar

    e.monkeypatch.setattr(grammar, "availability", lambda *_a: (True, ""))
    e.monkeypatch.setattr("models.voice_ai.release_memory", lambda *_a: None)

    def correct(_paths, sentences, _language, *, cancel_token, progress_cb):  # noqa: ANN001, ANN202
        progress_cb(0.5)
        return [edits_for(words) for words in sentences]

    e.monkeypatch.setattr(grammar, "correct", correct)


@pytest.mark.integration
def test_proposals_show_up_and_the_audio_stays_until_asked(env) -> None:  # noqa: ANN001
    e = env
    e.zs.voice.reset()
    first = e.s.words[2].text

    def edits(words):  # noqa: ANN001, ANN202
        return [{"start": k, "end": k + 1, "words": ["OTRO"]} for k, w in enumerate(words) if w == first][:1]

    _grammar(e, edits)
    order = list(e.s.state.order)
    key = e.s.audio_key()
    e.tab._correct_btn.click()  # noqa: SLF001
    assert _wait(e.app, lambda: not e.zs.voice.busy and e.tab.corrections_bar.isVisibleTo(e.tab))
    assert e.s.state.order == order and e.s.audio_key() == key  # nada de audio todavía
    shown = [(t.text, t.fix) for t in e.tab._tokens if t.fix]  # noqa: SLF001
    assert (first, "change") in shown and ("OTRO", "new") in shown
    assert any(t.fix == "drop" for t in e.tab._tokens)  # el «eh» de la frase sobra  # noqa: SLF001
    # Doble clic en una propuesta: cambiarla; «descartar»: se va; ⌘Z la devuelve.
    e.monkeypatch.setattr("app.corrections_controller.QInputDialog.getText", lambda *a, **k: ("MÁS", True))
    idx = next(i for i, t in enumerate(e.tab._tokens) if t.fix == "new")  # noqa: SLF001
    a, b = e.tab._spans[idx]  # noqa: SLF001
    e.tab._on_edit_requested(a + 1, a + 1)  # noqa: SLF001
    assert any(t.text == "MÁS" and t.fix == "new" for t in e.tab._tokens)  # noqa: SLF001
    k = next(t.correction for t in e.tab._tokens if t.fix == "new")  # noqa: SLF001
    e.tab.correction_requested.emit("drop", k)
    assert not any(t.fix == "new" for t in e.tab._tokens)  # noqa: SLF001
    e.zs.undo()
    assert any(t.text == "MÁS" for t in e.tab._tokens)  # noqa: SLF001
    e.tab.command("discard").trigger()
    assert not e.tab.corrections_bar.isVisibleTo(e.tab) and not e.tab.command("fix_audio").isEnabled()


@pytest.mark.integration
def test_fixing_the_audio_leaves_normal_edits(env) -> None:  # noqa: ANN001
    """Con un generador de mentira: se quita lo que sobra, se dice lo que cambia y todo se deshace de uno en uno."""
    e = env
    s, zs, voice = e.s, e.zs, e.zs.voice
    words = list(s.state.order)
    e.monkeypatch.setattr(voice, "availability", lambda: (True, ""))
    e.monkeypatch.setattr(voice, "uses_new_engine", lambda: True)
    e.monkeypatch.setattr(voice, "profile", lambda: SimpleNamespace(name="Voz", embedding=None, language="es", summary=""))

    def start(request) -> None:  # noqa: ANN001
        audio = np.full((s.samples.shape[0], 9600), 0.1, np.float32)
        patch = SimpleNamespace(audio=audio, details={"replaces": list(request.base_ids)}, edges=None, start=0.0, end=0.2)
        report = SimpleNamespace(problems=[], cer=0.0)
        voice._sig_change_done.emit({"request": request, "spot": None, "reports": [report, report], "patch": patch,  # noqa: SLF001
                                     "session": s, "base": s.state, "warning": ""})

    e.monkeypatch.setattr(voice, "_start_change", start)
    c = [Correction((words[0],), None, "", "filler"), Correction((words[3],), words[2], "nuevo"),
         Correction((), words[6], "que")]
    zs._edit("Corregir el texto", lambda st: fixes.add(st, c), audio_changes=False)  # noqa: SLF001
    assert fixes.counts(s.state) == (1, 2)
    e.tab.corrections_bar.fix_btn.click()
    assert _wait(e.app, lambda: not voice.busy and voice._batch is None)  # noqa: SLF001
    assert words[0] not in s.state.order and words[3] not in s.state.order and not zs.corrections.placed()
    made = [w for w in s.state.order if s.is_synthetic(w)]
    assert [s.text_of(w) for w in made] == ["nuevo", "que"]
    assert "2 cambios de voz" in e.tab._voice_status.text() and "1 cosas quitadas" in e.tab._voice_status.text()  # noqa: SLF001
    labels = [label for label, _ in s.history._undo]  # noqa: SLF001
    assert labels == ["Corregir el texto", "Corregir: quitar 1", "Cambiar por «nuevo»", "Cambiar por «que»"]
    # Clic en cualquiera de los cambios: su barra, con sus versiones.
    zs._seek_word(s.state.order.index(made[0]))  # noqa: SLF001
    assert voice.last is voice.results[made[0]] and "nuevo" in e.tab.result_bar.label.text()
    voice._undo()  # noqa: SLF001  (solo ese)
    assert words[3] in s.state.order and made[1] in s.state.order
    zs.undo()
    zs.undo()  # se deshace el último arreglo: vuelve a quedar propuesto
    assert made[1] not in s.state.order and [p.correction.text for p in zs.corrections.placed()] == ["que"]
    while s.history.can_undo():
        zs.undo()
    assert s.state.order == words


@pytest.mark.integration
def test_without_a_voice_profile_nothing_is_lost(env) -> None:  # noqa: ANN001
    e = env
    s, zs, voice = e.s, e.zs, e.zs.voice
    words = list(s.state.order)
    c = [Correction((words[0],), None, "", "filler"), Correction((words[3],), words[2], "nuevo")]
    zs._edit("Corregir el texto", lambda st: fixes.add(st, c), audio_changes=False)  # noqa: SLF001
    e.monkeypatch.setattr(voice, "availability", lambda: (False, "No disponible."))
    zs.corrections.fix_audio()
    assert words[0] not in s.state.order and [p.correction.text for p in zs.corrections.placed()] == ["nuevo"]
    e.monkeypatch.setattr(voice, "availability", lambda: (True, ""))
    e.monkeypatch.setattr(voice, "profile", lambda: None)
    e.monkeypatch.setattr(voice, "create_profile", lambda *_a: voice._queue.clear())  # no se autoriza  # noqa: SLF001
    zs.corrections.fix_audio()
    assert [p.correction.text for p in zs.corrections.placed()] == ["nuevo"] and not voice.busy
    assert "Sin perfil de voz" in e.tab._voice_status.text()  # noqa: SLF001


@pytest.mark.integration
def test_cancelling_keeps_the_proposals(env) -> None:  # noqa: ANN001
    from core.exceptions import JobCancelledError

    e = env
    s, zs, voice = e.s, e.zs, e.zs.voice
    words = list(s.state.order)
    e.monkeypatch.setattr(voice, "availability", lambda: (True, ""))
    e.monkeypatch.setattr(voice, "profile", lambda: SimpleNamespace(name="Voz", embedding=None, language="es", summary=""))
    e.monkeypatch.setattr(voice, "_start_change", lambda _r: None)
    c = [Correction((words[3],), words[2], "nuevo"), Correction((words[8],), words[7], "otro")]
    zs._edit("Corregir el texto", lambda st: fixes.add(st, c), audio_changes=False)  # noqa: SLF001
    zs.corrections.fix_audio()
    assert voice.busy and len(voice.pending_ids()) == 2
    zs.corrections.fix_audio()  # otra vez: lo que ya está en marcha no se repite
    assert len(voice.pending_ids()) == 2 and voice._batch["total"] == 2  # noqa: SLF001
    voice.cancel()
    voice._sig_change_done.emit(JobCancelledError("x"))  # noqa: SLF001
    assert _wait(e.app, lambda: not voice.busy)
    assert len(zs.corrections.placed()) == 2 and voice._batch is None  # noqa: SLF001
    assert "siguen" in e.tab._voice_status.text() or "sigue" in e.tab._voice_status.text()  # noqa: SLF001


@pytest.mark.integration
def test_proposing_by_hand(env) -> None:  # noqa: ANN001
    e = env
    e.monkeypatch.setattr("app.corrections_controller.QInputDialog.getText", lambda *a, **k: ("otra cosa", True))
    e.tab._text.select_range(e.tab._spans[2][0], e.tab._spans[3][1])  # noqa: SLF001
    e.tab.command("propose").trigger()
    items = e.zs.corrections.placed()
    assert [(p.start, p.end, p.correction.text, p.correction.kind) for p in items] == [(2, 4, "otra cosa", "manual")]
    assert e.tab._tokens[2].fix == "change" and e.tab._tokens[4].fix == "new"  # noqa: SLF001


# --------------------------------------------------------------------------- fallos encontrados probando al azar


@pytest.mark.integration
def test_the_last_clicked_word_is_followed_when_the_text_shrinks(env) -> None:  # noqa: ANN001
    e = env
    last = len(e.tab._tokens) - 1  # noqa: SLF001
    e.tab._clicked = last  # noqa: SLF001
    e.zs._edit("Eliminar", lambda st: __import__("engine.zenscript.operations", fromlist=["delete"]).delete(st, 0, 2))  # noqa: SLF001
    assert e.tab.selected_tokens() and e.tab._tokens[e.tab._clicked].word_id == e.s.words[-1].id  # noqa: SLF001
    e.tab.set_tokens([], "")
    assert e.tab.selected_tokens() == []


def _voice_ready(e, monkeypatch=None):  # noqa: ANN001, ANN202
    voice = e.zs.voice
    e.monkeypatch.setattr(voice, "availability", lambda: (True, ""))
    e.monkeypatch.setattr(voice, "uses_new_engine", lambda: True)
    e.monkeypatch.setattr(voice, "profile", lambda: SimpleNamespace(name="Voz", embedding=None, language="es", summary="",
                                                                    sample=None))
    return voice


def _patch_for(e, request):  # noqa: ANN001, ANN202
    audio = np.full((e.s.samples.shape[0], 9600), 0.1, np.float32)
    report = SimpleNamespace(problems=[], cer=0.0)
    return {"request": request, "spot": None, "reports": [report, report], "session": e.s, "base": e.s.state, "warning": "",
            "patch": SimpleNamespace(audio=audio, details={"replaces": list(request.base_ids)}, edges=None, start=0.0, end=0.2)}


@pytest.mark.integration
def test_a_failure_placing_a_change_does_not_hang_the_voice(env) -> None:  # noqa: ANN001
    e = env
    voice = _voice_ready(e)
    e.monkeypatch.setattr(voice, "_start_change", lambda _r: None)
    e.monkeypatch.setattr(voice, "_apply_new", lambda _o: 1 / 0)
    voice.request_change(3, 4, "algo nuevo")
    assert voice.busy
    voice._sig_change_done.emit(_patch_for(e, voice._active))  # noqa: SLF001
    assert not voice.busy and "No se pudo colocar" in e.tab._voice_status.text()  # noqa: SLF001


@pytest.mark.integration
def test_listening_to_an_undone_change_is_harmless(env) -> None:  # noqa: ANN001
    e = env
    voice = _voice_ready(e)
    e.monkeypatch.setattr(voice, "_start_change", lambda r: voice._sig_change_done.emit(_patch_for(e, r)))  # noqa: SLF001
    voice.request_change(3, 4, "algo nuevo")
    assert _wait(e.app, lambda: e.zs.up_to_date())
    e.zs.undo()
    assert _wait(e.app, lambda: e.zs.up_to_date())
    voice.listen()  # antes: recursión sin fin
    assert "deshecho" in e.tab._voice_status.text()  # noqa: SLF001


@pytest.mark.integration
def test_waiting_changes_do_not_block_when_there_is_no_profile(env) -> None:  # noqa: ANN001
    e = env
    voice = _voice_ready(e)
    e.monkeypatch.setattr(voice, "profile", lambda: None)
    voice.request_change(3, 4, "algo nuevo")
    assert _wait(e.app, lambda: not voice.busy)
    assert "Sin perfil de voz" in e.tab._voice_status.text() and not any(t.pending for t in e.tab._tokens)  # noqa: SLF001


@pytest.mark.integration
def test_late_results_of_a_forgotten_job_change_nothing(env) -> None:  # noqa: ANN001
    import threading

    e = env
    voice = _voice_ready(e)
    go = threading.Event()
    got: list = []
    e.monkeypatch.setattr(voice, "_on_change_done", got.append)
    voice._submit("voice_change", lambda _ctx: go.wait(5), voice._sig_change_done)  # noqa: SLF001
    voice.reset()  # otro audio
    go.set()
    time.sleep(0.2)
    e.app.processEvents()
    assert got == [] and not voice.busy


@pytest.mark.integration
def test_a_new_transcription_forgets_the_previous_one(env) -> None:  # noqa: ANN001
    from engine.zenscript.operations import delete
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

    e = env
    voice = _voice_ready(e)
    e.monkeypatch.setattr(voice, "_start_change", lambda _r: None)
    e.zs._edit("Eliminar", lambda st: delete(st, 1, 2))  # noqa: SLF001
    assert _wait(e.app, lambda: e.zs.up_to_date() and e.win.controller.source_is_edited())
    voice.request_change(3, 4, "algo nuevo")
    again = ZenScriptSession.from_transcription(e.zs._source_samples, SR, whisper_like(make_speech(SPEECH)[1]), language="es")  # noqa: SLF001
    e.zs._sig_session.emit(again, "otra vez")  # noqa: SLF001
    assert e.zs.session is again and e.zs._result is None and not voice.busy  # noqa: SLF001
    assert not e.win.controller.source_is_edited()  # vuelve a sonar la grabación, no lo editado antes
    e.monkeypatch.setattr("app.zen_script_controller.QFileDialog.getSaveFileName", lambda *a, **k: ("", ""))
    e.zs._export_text("txt")  # antes: KeyError  # noqa: SLF001


@pytest.mark.integration
def test_transcribing_again_asks_and_versions_come_back(env) -> None:  # noqa: ANN001
    from engine.zenscript.operations import delete

    e = env
    order = list(e.s.state.order)
    e.tab.snapshot_requested.emit("primera")
    e.zs._edit("Eliminar", lambda st: delete(st, 1, 3))  # noqa: SLF001
    asked: list[int] = []
    e.monkeypatch.setattr(e.zs, "_confirm_again", lambda _s: asked.append(1) or False)
    e.zs.transcribe("es")
    assert asked == [1] and not e.zs.transcribing and e.zs.session is e.s
    e.monkeypatch.setattr("app.zen_script_controller.QInputDialog.getItem", lambda *a, **k: ("primera", True))
    e.tab.command("versions").trigger()
    assert e.s.state.order == order
    e.zs.undo()
    assert len(e.s.state.order) == len(order) - 2
