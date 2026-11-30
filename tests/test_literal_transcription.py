"""Transcripción literal: se escribe lo que se dice (repeticiones, atascos, arrastres y muletillas) y se marca."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RUNNERS = Path(__file__).resolve().parent.parent / "models" / "isolated_runners"
if str(RUNNERS) not in sys.path:  # el worker los importa por su nombre
    sys.path.insert(0, str(RUNNERS))

import literal_audio as la  # noqa: E402
import literal_check as lc  # noqa: E402
import literal_text as lt  # noqa: E402

from engine.zenscript import disfluency as dis  # noqa: E402
from engine.zenscript.model import EditState, ZWord  # noqa: E402
from engine.zenscript.operations import remove_fillers, remove_slips  # noqa: E402

SR = la.SR
VOCAB = {ch: i for i, ch in enumerate(["<pad>", "|", *"abcdefghijklmnopqrstuvwxyzáéíóúñ"])}


# --------------------------------------------------------------------------- señal


def _voice(seconds: float, f0: float = 120.0, formants=(500.0, 1500.0), level: float = 0.2) -> np.ndarray:
    """Voz sintética sencilla: armónicos con dos formantes."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for k in range(1, 30):
        f = k * f0
        gain = sum(np.exp(-((f - c) ** 2) / (2 * 150.0**2)) for c in formants) + 0.02
        x += gain * np.sin(2 * np.pi * f * t)
    x *= level / np.sqrt(np.mean(x**2))
    return x.astype(np.float32)


def _quiet(seconds: float) -> np.ndarray:
    return (1e-4 * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.mark.unit
def test_blocks_are_cut_at_the_longest_pauses() -> None:
    x = np.concatenate([_voice(6), _quiet(0.3), _voice(5), _quiet(1.0), _voice(4), _quiet(0.3), _voice(6)])
    cuts = la.blocks(la.energy_db(x), x.shape[0] / SR, max_s=18.0)
    assert len(cuts) == 2 and 11.3 < cuts[0][1] < 12.3  # la pausa larga, no la última
    assert cuts[0][0] == 0.0 and cuts[-1][1] == pytest.approx(x.shape[0] / SR)
    endless = _voice(50)
    assert all(b - a <= 18.1 for a, b in la.blocks(la.energy_db(endless), 50.0))


@pytest.mark.unit
def test_voice_noise_and_held_sounds_are_told_apart() -> None:
    noise = (0.05 * np.random.default_rng(1).standard_normal(SR // 2)).astype(np.float32)
    assert la.voiced_seconds(_voice(0.3)) > 0.2 and la.voiced_seconds(noise) < 0.07
    assert la.steady_core(_voice(0.5)) is not None and la.steady_core(noise) is None
    held = _voice(0.6)
    assert la.change_point(held) is None
    moved = np.concatenate([held, _voice(0.4, formants=(250.0, 2600.0))])
    assert la.change_point(moved) == pytest.approx(0.6, abs=0.06)


# --------------------------------------------------------------------------- texto


@pytest.mark.unit
def test_readings_become_words_and_loops_are_dropped() -> None:
    assert lt.split_words("Pero… un - una , ¿vale?") == ["Pero...", "un-", "una,", "¿vale?"] or \
        lt.split_words("Pero… un- una, ¿vale?") == ["Pero...", "un-", "una,", "¿vale?"]
    assert lt.split_words("-¿Puedo hablar? -preguntó. Es lo natural —decía Elena— entre parientes.") == \
        "¿Puedo hablar? preguntó. Es lo natural decía Elena entre parientes.".split()
    assert [w for w in "de- gra-, hablar?- cara-. eso.- co-ro".split() if lt.is_fragment(w)] == ["de-", "gra-,", "cara-."]
    assert lt.drop_loops(["y", "que"] * 9) == ["y", "que"]
    assert lt.drop_loops("con con con varios".split()) == "con con con varios".split()


@pytest.mark.unit
def test_blocks_join_with_coherent_capitals_and_punctuation() -> None:
    assert lt.join_blocks([["Hola", "con..."], ["Con", "varios"]])[1] == ["con", "varios"]
    assert lt.join_blocks([["se", "acabó."], ["de-", "decíamos"]]) == [["Se", "acabó."], ["De-", "decíamos"]]
    assert lt.join_blocks([["Vino", "Ana", "con"], ["Ana", "y"]])[1] == ["Ana", "y"]  # nombre propio
    assert lt.settle_case(["la", "Colegio", "Nuevo,"], ["la", "colegio", "nuevo"]) == ["la", "colegio", "nuevo,"]
    assert lt.settle_case(["vino", "roberto", "ayer"], ["Vino", "Roberto", "ayer"]) == ["vino", "Roberto", "ayer"]
    assert lt.settle_case(["fin.", "Nuevo"], ["fin", "nuevo"]) == ["fin.", "Nuevo"]
    plain = "Entró el viajero al patio, donde estaba la flor. Salimos todos a verlo, gritando mucho.".split()
    bare = [w.strip(".,").lower() for w in plain]
    assert lt.borrow_punctuation(bare, plain) == plain


# --------------------------------------------------------------------------- comprobación fonética


class _Speaker:
    """Audio y emisiones a medida: cada letra es un pico; lo que se oye aislado se decide en la prueba."""

    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []
        self.peaks: list[tuple[float, str]] = []
        self.clock = 0.0
        self.alone: str = ""

    def say(self, letters: str, step: float = 0.08, level: float = 0.2) -> None:
        for ch in letters:
            self.peaks.append((self.clock + 0.03, ch))
            self.parts.append(_voice(step, level=level))
            self.clock += step
        self.peaks.append((self.clock - 0.01, "|"))

    def hold(self, seconds: float, formants=(500.0, 1500.0)) -> None:
        self.parts.append(_voice(seconds, formants=formants))
        self.clock += seconds

    def rest(self, seconds: float) -> None:
        self.parts.append(_quiet(seconds))
        self.clock += seconds

    @staticmethod
    def _emit(frames: int, peaks: list[tuple[float, str]]) -> np.ndarray:
        p = np.full((frames, len(VOCAB)), 1e-4)
        p[:, 0] = 1.0
        for t, ch in peaks:
            f = int(t / lc.FRAME_S)
            if 0 <= f < frames:
                p[f, :] = 1e-4
                p[f, VOCAB[ch]] = 1.0
        return np.log(p / p.sum(axis=1, keepdims=True))

    def hear(self, clips: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for c in clips:
            n = int(c.shape[0] / SR / lc.FRAME_S)
            out.append(self._emit(n, [(0.12 + 0.04 * k, ch) for k, ch in enumerate(self.alone)]))
        return out

    def block(self) -> lc.Block:
        x = np.concatenate(self.parts)
        db = la.energy_db(x)
        return lc.Block(x, self._emit(int(self.clock / lc.FRAME_S), self.peaks), db, la.speech_threshold(db), VOCAB, 0,
                        lambda w: "".join(c for c in w.lower() if c in VOCAB and c != "|"), self.hear, "es")


def _texts(items: list[lc.Item]) -> list[str]:
    return [it.text for it in items]


@pytest.mark.unit
def test_a_false_start_heard_alone_is_written() -> None:
    s = _Speaker()
    s.say("hola")
    s.rest(0.4)
    s.hold(0.22)  # «de» que el modelo, en contexto, calla
    s.rest(0.06)
    s.say("decíamos")
    s.alone = "de"
    items = lc.check_block(s.block(), ["hola decíamos".split()], "hola decíamos".split())
    assert _texts(items) == ["hola", "de-", "decíamos"] and items[1].added
    assert items[1].end <= items[2].start + 0.1


@pytest.mark.unit
def test_breath_and_noise_are_not_words() -> None:
    s = _Speaker()
    s.say("hola")
    s.rest(0.4)
    s.parts.append((0.05 * np.random.default_rng(2).standard_normal(int(0.3 * SR))).astype(np.float32))
    s.clock += 0.3
    s.rest(0.3)
    s.say("amigos")
    items = lc.check_block(s.block(), ["hola amigos".split()], "hola amigos".split())
    assert _texts(items) == ["hola", "amigos"]


@pytest.mark.unit
def test_words_the_engine_invents_in_silence_disappear() -> None:
    s = _Speaker()
    s.say("hola")
    s.rest(1.2)
    s.say("amigos")
    items = lc.check_block(s.block(), ["hola gracias amigos".split()], "hola amigos".split())
    assert "gracias" not in _texts(items)


@pytest.mark.unit
def test_repeated_words_heard_by_the_phonetic_model_are_written() -> None:
    s = _Speaker()
    s.say("hablado")
    s.say("con")
    s.rest(0.2)
    s.say("con")
    s.say("varios")
    items = lc.check_block(s.block(), ["hablado con varios".split()], "hablado con varios".split())
    assert _texts(items) == ["hablado", "con", "con", "varios"]


@pytest.mark.unit
def test_dropped_sentence_is_recovered_from_the_plain_reading() -> None:
    s = _Speaker()
    s.say("hola")
    s.say("pretende")
    s.say("mejorar")
    s.say("todo")
    plain = "hola pretende mejorar todo".split()
    items = lc.check_block(s.block(), [["hola", "todo"]], plain)
    assert _texts(items) == plain
    # Pero la lectura normal no quita lo que la literal oyó dos veces.
    s2 = _Speaker()
    for w in ("hola", "que", "que", "tal"):
        s2.say(w)
    items = lc.check_block(s2.block(), ["hola que que tal".split()], "hola que tal".split())
    assert _texts(items) == "hola que que tal".split()


@pytest.mark.unit
def test_drawn_out_words_are_measured() -> None:
    s = _Speaker()
    s.say("pero")
    s.parts[-1] = _voice(0.08)
    s.hold(0.6)
    s.rest(0.3)
    s.say("hay")
    items = lc.check_block(s.block(), ["pero hay".split()], "pero hay".split())
    assert [(it.text, it.drawn) for it in items] == [("pero", True), ("hay", False)]
    assert items[0].end > 0.7  # el arrastre es parte de la palabra


@pytest.mark.unit
def test_small_words_follow_the_sound() -> None:
    s = _Speaker()
    s.say("y")
    s.say("el")
    s.say("instalaciones")
    items = lc.check_block(s.block(), ["y en instalaciones".split()], "y en instalaciones".split())
    assert _texts(items) == ["y", "el", "instalaciones"]


# --------------------------------------------------------------------------- titubeos en el texto


def _said(text: str, drawn: tuple[str, ...] = ()) -> list[dis.Said]:
    return [dis.Said(i, w, w in drawn) for i, w in enumerate(text.split())]


def _marked(text: str, kind: str, drawn: tuple[str, ...] = ()) -> str:
    words = _said(text, drawn)
    marks = dis.find(words, "es")
    return " ".join(w.text for i, w in enumerate(words) if marks.get(i) == kind)


@pytest.mark.unit
@pytest.mark.parametrize(("text", "kind", "expected"), [
    ("Lo que digo, eh, es que mmm, quizá.", dis.FILLER, "eh, mmm,"),
    ("La verdad es que, bueno, que el edificio es grande.", dis.FILLER, "bueno,"),
    ("Bueno, y también hemos grabado. Y nada, eso sería todo.", dis.FILLER, "Bueno, Y nada,"),
    ("Es un trabajo bueno y este edificio no está mal.", dis.FILLER, ""),
    ("No, el retrato será para ti, ¿no?", dis.FILLER, "¿no?"),
    ("hemos hablado con, con varios profesores", dis.REPEAT, "con,"),
    ("que nos ha contado… que nos ha contado algunas", dis.REPEAT, "que nos ha contado…"),
    ("es que, mmm, que el proyecto… eh, que el proyecto tiene", dis.REPEAT, "que, que el proyecto…"),
    ("Pe- pero hay. De- decíamos", dis.STUTTER, "Pe- De-"),
    ("una biblioteca y un… una sala", dis.STUTTER, "un…"),
    ("excelente, excelente, chico. Sí, sí, muy muy bien. ¡Roberto! ¡Roberto!", dis.REPEAT, ""),
    ("Muchas gracias, gra- muchas gracias", dis.REPEAT, "Muchas gracias,"),
    ("¿Quieres la verdad? La verdad es que hablaba, hablaba por hablar.", dis.REPEAT, ""),
    ("Ah, ¿pero ahora vienes? Eso, ah, vamos.", dis.FILLER, "ah,"),
    ("¿Puedo hablar?- preguntó Elena.", dis.STUTTER, ""),
])
def test_kinds_of_slips(text: str, kind: str, expected: str) -> None:
    assert _marked(text, kind) == expected


@pytest.mark.unit
def test_drawn_words_get_an_ellipsis_and_are_counted() -> None:
    assert dis.tidy_text("pero...", True, False) == "pero…" and dis.tidy_text("bueno,", True, True) == "bueno…"
    assert dis.tidy_text("con...", False, True) == "con…"  # se queda en el aire
    assert dis.tidy_text("con...", False, False) == "con,"  # el motor lo suponía
    assert dis.tidy_text("fin.", False, True) == "fin." and dis.tidy_text("¿qué?", True, True) == "¿qué?"
    words = [dis.Said(0, "que…", True), dis.Said(1, "que"), dis.Said(2, "pero…", True)]
    counts = dis.count(dis.find(words, "es"), words)
    assert counts[dis.DRAWN] == 2 and counts[dis.REPEAT] == 1


@pytest.mark.unit
def test_ellipsis_does_not_end_the_sentence() -> None:
    assert not ZWord(0, "pero…", 0, 1).ends_sentence and not ZWord(0, "pero...", 0, 1).ends_sentence
    assert ZWord(0, "fin.", 0, 1).ends_sentence


def _state(text: str) -> tuple[EditState, dict[int, ZWord]]:
    words = {i: ZWord(i, w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(text.split())}
    return EditState(order=list(words)), words


@pytest.mark.unit
def test_removing_slips_and_fillers_leaves_the_intended_sentence() -> None:
    state, words = _state("Y acabamos. Bueno, lo que quería decir es que, mmm, que el proyecto… eh, que el proyecto "
                          "tiene un… una sala de- decente.")
    state, n = remove_slips(state, words, "es")
    assert n == 6
    state, _n = remove_fillers(state, words, dis_fillers(), "es")
    spoken = dis.said(state.order, words)
    text = " ".join(dis.shown_text(spoken, k) for k in range(len(spoken)))
    assert text == "Y acabamos. Lo que quería decir es que el proyecto tiene una sala decente."
    assert remove_slips(state, words, "es")[1] == 0


def dis_fillers() -> list[str]:
    from app.zen_script_tab import default_fillers
    from engine.edit.transcript import parse_filler_list

    return parse_filler_list(default_fillers("es"))


@pytest.mark.unit
def test_filler_list_is_the_users_choice() -> None:
    words = _said("Bueno, eh, digamos, verdad que sí")
    assert set(dis.find(words, "es", ["eh"])) == {1}
    assert set(dis.find(words, "es", ["verdad"])) == {3}  # lo que añade el usuario cuenta siempre


# --------------------------------------------------------------------------- aplicación


@pytest.mark.unit
def test_marks_are_shown_in_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QTextCursor
    from PySide6.QtWidgets import QApplication

    from app.zen_script_tab import MARKS, Token, ZenScriptTab

    app = QApplication.instance() or QApplication([])
    tab = ZenScriptTab()
    tab.set_tokens([Token(0, 0, "con,", mark="repeat"), Token(1, 1, "con"), Token(2, 2, "pero…", mark="drawn"),
                    Token(3, 3, "hay")], "")
    cur = QTextCursor(tab._text.document())  # noqa: SLF001
    cur.setPosition(tab._spans[0][0] + 1)  # noqa: SLF001
    assert cur.charFormat().toolTip() == MARKS["repeat"][1]
    assert cur.charFormat().background().color().name().lower() == MARKS["repeat"][0].lower()
    assert "\n" not in tab._text.toPlainText().strip()  # «pero…» no abre línea  # noqa: SLF001
    tab.set_marks({"filler": 5, "repeat": 1, "stutter": 0, "drawn": 2})
    text = tab._marks_label.text()  # noqa: SLF001
    assert "5 muletillas" in text and "1 repetición" in text and "atasco" not in text
    got: list = []
    tab.slips_requested.connect(lambda: got.append(1))
    tab.command("slips").trigger()
    assert got == [1] and tab.command("slips").shortcut().toString() == "Ctrl+Shift+R"
    _ = app


@pytest.mark.unit
def test_engine_choice(monkeypatch: pytest.MonkeyPatch, portable_paths) -> None:  # noqa: ANN001
    from engine.audio_types import AudioBuffer
    from models import transcriber

    buf = AudioBuffer(samples=np.zeros((1, 16000), np.float32), sample_rate=16000)
    assert transcriber.literal_languages(portable_paths) == []  # nada instalado
    calls: list[tuple[str, dict]] = []

    def fake(_py, _worker, _buf, model_id, _weights, params, **_k):  # noqa: ANN001, ANN202
        calls.append((model_id, params))
        return {"language": "es", "duration": 1.0, "words": [
            {"text": "pero", "start": 0.1, "end": 0.9, "probability": 0.9, "aligned": True, "drawn": True}]}

    monkeypatch.setattr(transcriber, "run_isolated_json_task", fake)
    monkeypatch.setattr(transcriber, "_small_availability", lambda _p: (True, ""))
    words, info = transcriber.transcribe(buf, portable_paths, language="es")
    assert calls[-1][0] == "transcribe" and info["aligned"] is None and calls[-1][1]["styles"]["es"]
    monkeypatch.setattr(transcriber, "literal_languages", lambda _p: ["es", "en"])
    words, info = transcriber.transcribe(buf, portable_paths, language=None)
    assert calls[-1][0] == "transcribe_literal" and set(calls[-1][1]["aligners"]) == {"es", "en"}
    assert words[0].drawn and info["aligned"] == [(0.1, 0.9, 0.9)]
    transcriber.transcribe(buf, portable_paths, language="ca")  # sin modelo fonético de ese idioma
    assert calls[-1][0] == "transcribe"
