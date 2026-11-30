"""Cierres inesperados que ya ocurrieron: no deben volver."""

import json

import numpy as np
import pytest

from engine.voice.patcher import _Cut, _to_channels, plan_cut
from engine.zenscript.model import JoinSetting, PauseMode
from engine.zenscript.operations import replace
from engine.zenscript.session import ZenScriptSession
from tests.test_voice_patch import _session

SR = 48000


def _stereo(session: ZenScriptSession) -> ZenScriptSession:
    x = np.repeat(session.samples[:1], 2, axis=0)
    return ZenScriptSession(x, session.sample_rate, session.words, language="es")


def test_channels_next_to_another_fragment_are_finite():
    """El vecino de la derecha era un fragmento: su tiempo propio se tomó por tiempo del original."""
    s = _stereo(_session())
    out = _to_channels(np.ones(1000, np.float32), s, _Cut(0, 5, 10.0, 0.25))
    assert out.shape == (2, 1000)
    assert np.all(np.isfinite(out))


def test_damaged_fragments_are_rejected():
    s = _session()
    bad = np.full((s.samples.shape[0], 4800), np.nan, np.float32)
    with pytest.raises(ValueError, match="dañado"):
        s.add_patch(bad, "x", kind="generated", synthetic=True)


def test_project_with_damaged_fragment_recovers_what_was_said(tmp_path):
    import soundfile as sf

    s = _session()
    ids = [s.state.order[1]]
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.05, (s.samples.shape[0], 9600)).astype(np.float32)
    wid = s.add_patch(audio, "nuevo", kind="generated", synthetic=True, details={"replaces": ids})
    close = JoinSetting(PauseMode.CLOSE)
    s.apply("cambio", replace(s.state, 1, 2, wid, close, close))
    path = s.save(tmp_path / "p.zenscript.json")
    wav = next(tmp_path.glob("*.assets/*.wav"))
    sf.write(str(wav), np.full((9600, s.samples.shape[0]), np.nan, np.float32), s.sample_rate, subtype="FLOAT")

    again = ZenScriptSession.load(path, s.samples, s.sample_rate)
    assert again.recovered == ["nuevo"]
    assert not again.is_synthetic(wid)
    w = s.by_id[ids[0]]
    n = int(w.end * s.sample_rate) - int(w.start * s.sample_rate)
    assert again.context.patches[wid].shape[1] == n
    assert np.all(np.isfinite(again.render().samples))
    again.save(path)  # al guardar, el archivo dañado se sustituye
    assert ZenScriptSession.load(path, s.samples, s.sample_rate).recovered == []
    wav.unlink()  # y si falta, tampoco se pierde el proyecto
    assert ZenScriptSession.load(path, s.samples, s.sample_rate).recovered == ["nuevo"]
    assert json.loads(path.read_text())["version"] >= 1


def test_paint_error_does_not_leave_the_painter_open():
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    from app.widgets.safe_paint import safe_paint

    QApplication.instance() or QApplication([])
    opened = []

    class Bad(QWidget):
        @safe_paint
        def paintEvent(self, event):  # noqa: N802
            p = QPainter(self)
            opened.append(p.isActive())
            raise ValueError("NaN")

    w = Bad()
    w.resize(50, 20)
    for _ in range(3):
        assert not w.grab().isNull()
    assert opened == [True, True, True]  # si el anterior siguiera abierto, este no empezaría


def test_every_custom_paint_is_protected():
    import re
    from pathlib import Path

    for f in Path(__file__).resolve().parent.parent.joinpath("app").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for m in re.finditer(r"\n( +)def paintEvent\(", text):
            assert text[: m.start()].endswith("@safe_paint"), f


def test_timeline_survives_invalid_values():
    from PySide6.QtWidgets import QApplication

    from app.zen_script_controller import _envelope
    from app.zen_script_tab import EditTimeline

    QApplication.instance() or QApplication([])
    assert all(np.isfinite(_envelope(np.array([[0.1, np.nan, np.inf, 0.2] * 300], np.float32))))
    t = EditTimeline()
    t.set_data([0.5, float("nan"), 0.2], 1.0, [])
    assert not t.grab().isNull()


def test_plan_cut_ignores_fragment_times():
    from types import SimpleNamespace

    s = _stereo(_session())
    order = s.state.order
    other = s.add_patch(np.full((2, 9600), 0.01, np.float32), "otra", kind="generated", synthetic=True)
    spot = SimpleNamespace(ids=(order[1],), left_id=order[0], right_id=other, gap_before=0.0, gap_after=0.0,
                           right_words=[], prompt_times=[])
    take = SimpleNamespace(audio=np.zeros(48000, np.float32), lead=0, sample_rate=48000, left_trim=0.0, right_trim=0.0,
                           latents=np.zeros((25, 64), np.float32))
    rep = SimpleNamespace(take=take, words=[(0.1, 0.4, 1.0)], n_new=1, onset=0.1, end_new=0.4)
    cut = plan_cut(s, spot, rep)
    assert cut.right_start >= s.by_id[order[1]].end - 0.05
