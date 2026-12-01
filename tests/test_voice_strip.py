"""La tira de voz: antes y después en la barra de tiempo."""

from __future__ import annotations

import time

import numpy as np
import pytest


@pytest.mark.unit
def test_peaks_keep_the_loudest_of_each_stretch() -> None:
    from app.widgets.voice_strip import BINS, peaks

    x = np.zeros((2, 90000), np.float32)
    x[1, 45000] = -0.8
    p = peaks(x)
    assert p.shape == (BINS,) and p.max() == pytest.approx(0.8) and int(p.argmax()) == BINS // 2
    assert peaks(np.zeros((1, 0), np.float32)).size == 0
    assert peaks(np.full((1, 10), np.inf, np.float32)).max() == 0.0


@pytest.mark.unit
def test_strip_paints_with_any_data_and_seeks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from app.widgets.voice_strip import VoiceStrip

    _app = QApplication.instance() or QApplication([])
    s = VoiceStrip()
    s.setRange(0, 1000)
    wave = np.abs(np.sin(np.arange(900))).astype(np.float32)
    for width, height in ((700, 52), (1500, 52), (40, 12), (1, 1)):
        s.resize(width, height)
        for original, result in ((None, None), (wave, None), (wave, wave), (wave[:3], wave[:0]), (wave * 0, wave * 0)):
            s.set_waves(original, result)
            s.set_selection(0.2, 0.6)
            s.set_hearing_result(result is not None)
            assert not s.grab().isNull()
    s.resize(600, 52)
    seen: list[int] = []
    s.sliderReleased.connect(lambda: seen.append(s.value()))
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(450, 20))
    assert seen and abs(seen[0] - 750) < 5
    s.setEnabled(False)
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 20))
    assert len(seen) == 1


@pytest.mark.integration
def test_strip_follows_the_recording_and_the_result(portable_paths, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from tests.test_mono_input import _Env, _wait

    t = np.arange(48000 * 3) / 48000
    e = _Env(portable_paths, tmp_path, np.stack([0.3 * np.sin(2 * np.pi * 200 * t)] * 2).astype(np.float32))
    try:
        strip = e.win.preview_player._seek_slider  # noqa: SLF001
        assert strip._original is None  # noqa: SLF001
        e.load()
        assert _wait(e.app, lambda: strip._original is not None)  # noqa: SLF001
        e.rendered()
        assert _wait(e.app, lambda: strip._result is not None)  # noqa: SLF001
        first = strip._original  # noqa: SLF001
        e.win.preview_player.set_bypass_processed(False)
        assert strip._hearing_result is False and strip._original is first  # noqa: SLF001
        time.sleep(0.3)
        e.app.processEvents()
        assert strip._original is first  # nada ha cambiado: no se recalcula  # noqa: SLF001
        e.ctrl.clear_audio()
        assert strip._original is None and strip._result is None  # noqa: SLF001
    finally:
        e.close()
