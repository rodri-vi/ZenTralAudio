"""Uniones sin restos: elección del corte, palabras enganchadas y encaje de lo reutilizado."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.voice_controller import VoiceRequest, _widen
from engine.voice import edges
from engine.voice.patch import find_reuse_options, shares_sound
from engine.zenscript.model import EditSettings, JoinSetting, PauseMode
from engine.zenscript.operations import replace
from engine.zenscript.render import render
from models.isolated_runners import edge_search as es
from tests.test_voice_patch import _session


def test_letters_next_to_the_cut_are_what_counts():
    assert es.edge_distance("sobre la mesa", "xxbre la mesa", "end") == 0  # lo lejano no cuenta
    assert es.edge_distance("sobre la mesa", "sobre la mesam", "end") == 1  # resto de la siguiente
    assert es.edge_distance("sobre la mesa", "sobre la mes", "end") == 1  # letra propia perdida
    assert es.edge_distance("del desayuno", "o del desayuno", "start") == 1
    assert es.edge_distance("del desayuno", "del desayyy", "start") == 0
    assert es.substring_distance("mesaroja", "una mesa roja y") == 0


def test_the_middle_of_the_widest_clean_stretch_wins():
    assert es.choose([3, 2, 1, 0, 0, 0, 1, 2], keep=0.5, prefer=7) == 4
    assert es.choose([0, 3, 0, 0, 0, 3], keep=0.5, prefer=0) == 3  # un acierto suelto no gana a un tramo


def test_an_isolated_lucky_join_does_not_win():
    costs = np.array([[1, 5, 5], [5, 1, 1], [5, 1, 1]])  # igual de buenas: gana la que tiene apoyo alrededor
    assert es.pick_join(costs, [-0.06, -0.03, 0.0], [-0.02, 0.01, 0.04], (-0.03, 0.01)) != (0, 0)


def test_search_finds_the_cut_without_the_neighbour():
    """Señal de mentira: el «oído» devuelve una letra por cada 0,1 s."""
    text = "abcdefghij"
    x = np.arange(int(1.0 * es.SR), dtype=np.float32) + 1.0

    def hear(clips):
        out = []
        for c in clips:
            v = c[c > 0]
            lo, hi = v.min() / es.SR, v.max() / es.SR
            out.append("".join(ch for k, ch in enumerate(text) if lo < k * 0.1 + 0.05 < hi))
        return out

    item = {"input": "x", "side": "end", "words": ["abc", "de"], "center": 0.60, "lo": -0.16, "hi": 0.02}
    r = es.search([item], lambda _n: x, hear)[0]
    assert r["cost"] == 0 and r["before"] == 1
    assert 0.45 <= 0.60 + r["offset"] <= 0.55  # tras la «e» y antes de la «f»


@pytest.mark.parametrize(("a", "b", "expected"), [
    ("la", "agua", True), ("que", "el", True), ("echa", "estatua", True), ("se", "habían", True),
    ("los", "santos", True), ("el", "perro", False), ("la", "casa", False), ("muy", "extrañas", True),
])
def test_shared_sounds(a, b, expected):
    assert shares_sound(a, b) is expected


def _linked_pair(s):
    """Dos palabras dichas de corrido, con otra detrás también de corrido."""
    o = s.state.order
    for i in range(1, len(o) - 1):
        if edges.is_linked(s.context, o[i - 1], o[i]) and edges.is_linked(s.context, o[i], o[i + 1]):
            return i
    pytest.skip("la voz sintética no tiene tres palabras seguidas")


def test_fit_leaves_linked_edges_with_fades_inside_speech():
    s = _session()
    o = list(s.state.order)
    i = _linked_pair(s)
    donor = next(w for w in o if abs(w - o[i]) > 3)
    f = edges.fit(None, s, o, i, i + 1, edges.Source(s.text_of(donor), donor, donor))
    assert f.left_linked and f.right_linked
    e = f.edges
    assert e.left_id == o[i - 1] and e.right_id == o[i + 1]
    assert 0 < e.lead <= edges.FADE_S and 0 < e.tail <= edges.FADE_S
    w = s.by_id[o[i]]
    assert e.left_src_end < w.start + edges.FADE_S  # nada de lo que se sustituye
    assert e.right_src_start > w.end - edges.FADE_S
    wid = s.add_patch(f.audio, s.text_of(donor), kind="reused", synthetic=False, details={"replaces": [o[i]]},
                      edges=e, span=f.span)
    keep = JoinSetting(PauseMode.KEEP)
    res = render(s.context, replace(s.state, i, i + 1, wid, keep, keep), EditSettings(leveling=False))
    assert np.all(np.isfinite(res.samples))
    assert wid in [x for x, _a, _b in res.word_times]


def test_fit_uses_what_the_ear_prefers(monkeypatch):
    s = _session()
    o = list(s.state.order)
    i = _linked_pair(s)
    donor = next(w for w in o if abs(w - o[i]) > 3)
    asked = {}

    def fake(paths, language, inputs, params, sr, cancel):
        asked.update(params=params, inputs=inputs)
        return {"joins": [{"off_a": min(j["off_a"]), "off_b": max(j["off_b"]), "cost": 4, "base": 0, "best": 4}
                          for j in params["joins"]]}

    monkeypatch.setattr(edges, "_run", fake)
    f = edges.fit(object(), s, o, i, i + 1, edges.Source(s.text_of(donor), donor, donor))
    left, right = asked["params"]["joins"]
    assert left["words_b"] == right["words_a"]  # la palabra nueva, en las dos uniones
    assert f.edges.left_src_end == pytest.approx(s.by_id[o[i - 1]].end + min(left["off_a"]) + edges.FADE_S / 2, abs=1e-6)
    assert f.left_dirty and f.right_dirty
    half = 0.4 * (s.by_id[o[i - 1]].end - s.by_id[o[i - 1]].start)
    assert min(left["off_a"]) >= -half - 1e-9  # nunca se come más de media palabra


def test_recorded_audio_fits_too():
    s = _session()
    o = list(s.state.order)
    i = _linked_pair(s)
    audio = np.random.default_rng(0).normal(0, 0.05, (s.samples.shape[0], 14400)).astype(np.float32)
    f = edges.fit(None, s, o, i, i + 1, edges.Source("hola", audio=audio))
    assert f.edges is not None and f.audio.shape[1] > 0.8 * audio.shape[1]


def test_stuck_word_pulls_in_its_neighbour(monkeypatch):
    s = _session()
    o = list(s.state.order)
    i = _linked_pair(s)
    monkeypatch.setattr(edges, "_ends", lambda t: False)
    calls = []

    def stuck(paths, session, asks, *, cancel_token=None):
        calls.append([a.side for a in asks])
        return [3 if a.side == "end" else 0 for a in asks] if len(calls) == 1 else [0] * len(asks)

    monkeypatch.setattr(edges, "stuck", stuck)
    p = edges.plan(None, s, o, s.text_of, i, i + 1)
    assert (p.i0, p.i1, p.before, p.after) == (i - 1, i + 1, s.text_of(o[i - 1]), "")
    calls.clear()
    monkeypatch.setattr(edges, "stuck", lambda *a, **k: [0] * len(a[2]))
    p = edges.plan(None, s, o, s.text_of, i, i + 1)
    assert (p.i0, p.i1) == (i, i + 1)  # si se separa bien, no se toca nada más


def test_widened_request_keeps_track_of_the_words():
    r = VoiceRequest("montaña", (5,), (5,), 4, number=1)
    plan = SimpleNamespace(i0=3, i1=5, before="la", after="")
    out = _widen(r, plan, 4, 5, [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], set())
    assert out.text == "la montaña" and out.units == (4, 5) and out.base_ids == (4, 5) and out.after == 3
    assert _widen(r, plan, 4, 5, [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], {4}) is r  # la va a cambiar otro
    same = SimpleNamespace(i0=4, i1=5, before="", after="")
    assert _widen(r, same, 4, 5, [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], set()) is r


def test_reuse_also_offers_the_word_with_its_neighbour(monkeypatch):
    s = _session()
    o = list(s.state.order)
    i = _linked_pair(s)
    texts = {w: s.by_id[w].text for w in o}
    # En otro sitio se dijo la vecina de la izquierda seguida de la palabra nueva.
    j = next(k for k in range(len(o) - 1) if k not in range(i - 2, i + 3) and k + 1 not in range(i - 2, i + 3))
    from dataclasses import replace as rep

    words = {w.id: w for w in s.words}
    words[o[j]] = rep(words[o[j]], text=texts[o[i - 1]])
    words[o[j + 1]] = rep(words[o[j + 1]], text="montaña")
    s.words = [words[w.id] for w in s.words]
    s.by_id.update(words)
    opts = find_reuse_options(s, o, i, i + 1, "montaña", sentence_final=False, level_db=None)
    assert {(x.i0, x.i1) for x in opts} >= {(i, i + 1), (i - 1, i + 1)}
    both = next(x for x in opts if x.with_words)
    assert both.candidate.word_ids == (o[j], o[j + 1]) and both.text.endswith("montaña")


def test_trim_only_when_there_is_a_leftover_and_then_with_margin():
    import sys

    sys.path.insert(0, "models/isolated_runners")
    from ctc_check_mlx import trim_from

    steps = [round(k * 0.02, 2) for k in range(11)]
    assert trim_from(steps, [0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 2]) == 0.0  # limpio tal cual: no se toca
    # «echa | estatua»: un acierto suelto cerca del borde no vale; se corta dentro del tramo limpio.
    assert trim_from(steps, [3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 1]) == pytest.approx(0.13)
    assert trim_from(steps, [2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2]) == pytest.approx(0.06)


def test_every_worker_module_is_packaged():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = (root / "packaging" / "ZenTralAudio-macos.spec").read_text(encoding="utf-8")
    for name in ("worker_entry", "voxcpm_infer", "ctc_check_mlx", "edge_search", "whisper_mlx", "literal_audio",
                 "literal_text", "literal_check", "spell_numbers", "grammar_mlx", "grammar_rules"):
        assert f'"{name}.py"' in spec
