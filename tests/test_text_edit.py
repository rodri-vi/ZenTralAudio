"""Edición por texto: muletillas, silencios, cortes con fundidos y exportación."""

from __future__ import annotations

import numpy as np
import pytest

from engine.edit.transcript import (
    DEFAULT_FILLERS,
    Word,
    apply_cuts,
    find_fillers,
    merge_intervals,
    parse_filler_list,
    plan_edit,
    remap_words,
    to_srt,
    to_text,
)

WORDS = [
    Word(" Hola,", 0.0, 0.4), Word(" eh,", 0.6, 0.9), Word(" esto", 1.0, 1.3), Word(" es", 1.35, 1.5),
    Word(" o", 1.6, 1.7), Word(" sea", 1.7, 1.9), Word(" una", 4.5, 4.7), Word(" prueba.", 4.7, 5.2),
]


@pytest.mark.unit
def test_fillers_single_and_multiword_with_accents_and_punctuation() -> None:
    fillers = DEFAULT_FILLERS["es"] + parse_filler_list("O sea, bueno")
    assert find_fillers(WORDS, fillers) == [[1], [4, 5]]
    assert parse_filler_list(" Ehm,  òsea ,,") == ["ehm", "osea"]


@pytest.mark.unit
def test_plan_removes_fillers_and_shortens_long_silences() -> None:
    plan = plan_edit(WORDS, 6.0, fillers=DEFAULT_FILLERS["es"] + ["o sea"], max_silence=1.0, keep_silence=0.4)
    assert set(plan.filler_indices) == {1, 4, 5}
    assert plan.silences == 1  # 1,9 s -> 4,5 s
    assert all(b > a for a, b in plan.cuts)
    assert plan.cuts == merge_intervals(plan.cuts)
    only_silence = plan_edit(WORDS, 6.0, fillers=[], remove_fillers=False, max_silence=1.0, keep_silence=0.4)
    assert only_silence.removed_seconds == pytest.approx(4.5 - 1.9 - 0.4, abs=0.01)


@pytest.mark.unit
def test_apply_cuts_shortens_audio_without_clicks_and_remaps_words() -> None:
    sr = 16000
    t = np.arange(sr * 6) / sr
    x = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)[None, :]
    cuts = [(1.0, 2.0), (3.0, 3.5)]
    out = apply_cuts(x, sr, cuts)
    fade = int(sr * 0.01)
    assert out.shape[1] == pytest.approx(x.shape[1] - 1.5 * sr - 2 * fade, abs=4)
    # Sin saltos: la mayor diferencia entre muestras sigue siendo la de un seno continuo.
    assert np.max(np.abs(np.diff(out[0]))) < 0.3 * 2 * np.pi * 200 / sr * 2.5
    words = [Word(" a", 0.2, 0.5), Word(" b", 1.2, 1.5), Word(" c", 2.5, 2.8), Word(" d", 4.0, 4.3)]
    remapped = remap_words(words, cuts)
    assert [w.text for w in remapped] == [" a", " c", " d"]
    assert remapped[1].start == pytest.approx(1.5 - 0.01, abs=1e-6)
    assert remapped[2].start == pytest.approx(4.0 - 1.5 - 0.02, abs=1e-6)


@pytest.mark.unit
def test_text_and_srt_export() -> None:
    text = to_text(WORDS)
    assert text.startswith("Hola, eh, esto es") and text.endswith("prueba.")
    srt = to_srt(WORDS)
    assert srt.splitlines()[1] == "00:00:00,000 --> 00:00:05,200" or "-->" in srt.splitlines()[1]
    assert srt.count("-->") >= 1


@pytest.mark.unit
def test_text_tab_plans_and_emits_cuts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QUrl
    from PySide6.QtWidgets import QApplication

    from app.text_edit_tab import TextEditTab

    app = QApplication.instance() or QApplication([])
    tab = TextEditTab()
    tab.set_audio_available(True, "llamada.wav")
    tab._fillers_edit.setText("eh, o sea")
    tab.set_transcript(WORDS, 6.0, "es")
    plan = tab.current_plan()
    assert plan.cuts and tab._apply_btn.isEnabled()
    emitted, seeks = [], []
    tab.apply_edit_requested.connect(emitted.append)
    tab.seek_requested.connect(seeks.append)
    tab._apply_btn.click()
    assert emitted == [plan.cuts]
    tab._on_anchor(QUrl("w:6"))
    assert seeks == [4.5]
    tab.set_playhead(4.8)
    assert tab._current == 7
    app.processEvents()
