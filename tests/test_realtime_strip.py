"""Dinámica y EQ en tiempo real: igual que la versión exportada, sin saltos y dentro del callback."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.app_controller import AppController, _PlaybackState
from engine.audio_types import AudioBuffer
from engine.dsp import realtime_strip
from engine.dsp.channel_strip import DEFAULTS, PRESETS, apply_channel_strip, preset_params
from engine.dsp.realtime_strip import RealtimeStrip
from engine.dsp.safety_limiter import apply_safety_limiter

pytest.importorskip("numba")
SR = 44100
BLOCK = 1024


@pytest.fixture(scope="module", autouse=True)
def _kernel():
    realtime_strip.warm_up(background=False)
    assert realtime_strip.ready()


def _speech(seconds=4.0, channels=2):
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * SR)) / SR
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * 0.12
    env = np.clip(np.sin(2 * np.pi * 1.3 * t) * 1.5, 0, 1) ** 2
    x = (voice * env + rng.normal(0, 0.0015, t.size)).astype(np.float32)
    return np.stack([x, x * 0.7])[:channels]


def _play(strip, x, start=0, blocks=None):
    out, pos = [], start
    while pos + BLOCK <= x.shape[1] and (blocks is None or len(out) < blocks):
        out.append(strip.render(x, pos, BLOCK).copy())
        pos += BLOCK
    return np.concatenate(out, axis=1)


def _offline(x, p):
    return apply_safety_limiter(apply_channel_strip(AudioBuffer(samples=x, sample_rate=SR), p), ceiling_db=-1.0).samples


@pytest.mark.parametrize("name", list(PRESETS))
def test_matches_the_exported_version(name):
    x, p = _speech(), preset_params(name)
    live = _play(RealtimeStrip(SR, 2, p), x)
    ref = _offline(x, p)[:, : live.shape[1]]
    err = 10 * np.log10(np.mean((live - ref) ** 2) / np.mean(ref**2))
    assert err < -35.0
    assert np.abs(live).max() <= 10 ** (-1 / 20) + 1e-3


def test_everything_on_matches_too():
    x = _speech()
    p = dict(DEFAULTS, enabled=True, hp_freq=90.0, low_gain=3.0, mid1_gain=-4.0, mid2_gain=4.0, high_gain=3.0,
             lp_freq=14000.0, gate_enabled=True, gate_threshold=-45.0, exp_enabled=True, exp_threshold=-38.0,
             comp_threshold=-26.0, comp_ratio=5.0, comp_makeup=6.0, lim_drive=3.0, lim_ceiling=-3.0, output_gain=-2.0)
    live = _play(RealtimeStrip(SR, 2, p), x)
    ref = _offline(x, p)[:, : live.shape[1]]
    assert 10 * np.log10(np.mean((live - ref) ** 2) / np.mean(ref**2)) < -30.0


def test_jumping_to_any_position_sounds_the_same():
    x, p = _speech(), preset_params("Voz de podcast")
    whole = _play(RealtimeStrip(SR, 2, p), x)
    at = 2 * SR + 137
    part = _play(RealtimeStrip(SR, 2, p), x, start=at, blocks=10)
    ref = whole[:, at : at + part.shape[1]]
    assert 10 * np.log10(np.mean((part - ref) ** 2) / np.mean(ref**2)) < -40.0


def test_moving_a_knob_is_heard_in_the_next_block_without_clicks():
    t = np.arange(3 * SR) / SR
    x = (0.1 * np.sin(2 * np.pi * 3000 * t))[None].astype(np.float32)
    p = dict(DEFAULTS, enabled=True, comp_enabled=False, lim_enabled=False)
    s = RealtimeStrip(SR, 1, p)
    before = _play(s, x, blocks=20)
    s.set_params(dict(p, mid2_gain=9.0, mid2_freq=3000.0))
    after = _play(s, x, start=20 * BLOCK, blocks=20)
    rms = lambda y: float(np.sqrt(np.mean(y**2)))  # noqa: E731
    assert rms(after[:, 2 * BLOCK : 3 * BLOCK]) / rms(before[:, -BLOCK:]) > 2.4  # +9 dB ya en 2 bloques
    step = np.abs(np.diff(np.concatenate([before, after], axis=1)[0], 2))
    assert step.max() < 1.3 * step[-5 * BLOCK :].max()  # nada más brusco que la propia señal ya realzada


def test_it_is_cheap_enough_for_the_audio_thread():
    x = _speech(8.0)
    s = RealtimeStrip(SR, 2, preset_params("Radio"))
    _play(s, x, blocks=3)
    t0 = time.perf_counter()
    _play(s, x, start=3 * BLOCK, blocks=200)
    assert (time.perf_counter() - t0) / 200 < 0.25 * BLOCK / SR


class _Flags:
    output_underflow = False

    def __bool__(self):
        return False


class _Timer:
    def __init__(self):
        self.started = 0

    def start(self):
        self.started += 1


def _controller(x, strip):
    ctrl = AppController.__new__(AppController)
    ctrl._pb_lock = threading.Lock()
    ctrl._playback = _PlaybackState(monitor_volume=1.0, loudness_match=False)
    pb = ctrl._playback
    pb.samples_original, pb.samples_processed, pb.live_base = x, x, x
    pb.sample_rate, pb.playing = SR, True
    ctrl._strip, ctrl._strip_baked, ctrl._last_baked_strip = dict(strip), True, dict(strip)
    ctrl._strip_bake_timer = _Timer()
    ctrl.config_manager = SimpleNamespace(settings=SimpleNamespace(channel_strip={}))
    return ctrl


def _pull(ctrl, n=BLOCK):
    out = np.zeros((n, 2), np.float32)
    ctrl._audio_callback(out, n, None, _Flags())
    return out


def test_callback_goes_live_when_a_parameter_changes_and_back():
    t = np.arange(4 * SR) / SR
    x = (0.1 * np.sin(2 * np.pi * 3000 * t))[None].astype(np.float32)
    off = dict(DEFAULTS)
    ctrl = _controller(x, off)
    first = np.concatenate([_pull(ctrl) for _ in range(5)])
    np.testing.assert_allclose(first[:, 0], x[0, : 5 * BLOCK], atol=1e-7)
    ctrl._on_strip_changed(dict(off, enabled=True, comp_enabled=False, mid2_gain=9.0, mid2_freq=3000.0))
    assert ctrl._strip_bake_timer.started == 1  # la versión definitiva se calcula después, sin prisa
    live = np.concatenate([_pull(ctrl) for _ in range(6)])
    assert ctrl._playback.was_live
    assert np.abs(live[-BLOCK:]).max() > 0.25  # +9 dB
    both = np.concatenate([first, live])[:, 0]
    assert np.abs(np.diff(both, 2)).max() < 1.3 * np.abs(np.diff(live[-BLOCK:, 0], 2)).max()
    assert ctrl._current_levels()[1][0] == pytest.approx(float(np.abs(live[-BLOCK:]).max()), rel=0.05)
    # Bypass: vuelve a oírse la señal sin tratar, también al momento.
    ctrl._on_strip_changed(off)
    tail = np.concatenate([_pull(ctrl) for _ in range(6)])
    assert np.abs(tail[-BLOCK:]).max() == pytest.approx(0.1, rel=0.03)
    ctrl._playback.live_on = False  # llega la versión definitiva
    end = np.concatenate([_pull(ctrl) for _ in range(2)])
    joined = np.concatenate([tail[-BLOCK:], end])[:, 0]
    assert np.abs(np.diff(joined, 2)).max() < 1.2 * np.abs(np.diff(x[0], 2)).max()


def test_loop_and_seek_work_live():
    x = _speech(3.0)
    strip = preset_params("Radio")
    ctrl = _controller(x, strip)
    ctrl._on_strip_changed(strip)
    ctrl._playback.loop = True
    ctrl._playback.selection_frames = (SR, SR + 3000)
    ctrl._playback.position_frames = SR
    ref = _offline(x, strip)
    out = np.concatenate([_pull(ctrl) for _ in range(8)]).T
    assert np.all(np.isfinite(out))
    err = out[:, 3000:6000] - ref[:, SR : SR + 3000]
    assert 10 * np.log10(np.mean(err**2) / np.mean(ref[:, SR : SR + 3000] ** 2)) < -25.0


def test_loudness_match_does_not_hide_the_strip():
    """Subir la salida tiene que oírse aunque la escucha iguale el volumen con el original."""
    x = _speech(3.0)
    ctrl = _controller(x, dict(DEFAULTS))
    ctrl._playback.loudness_match = True
    ctrl._playback.samples_processed = x * 2.0  # versión definitiva con +6 dB de salida
    ctrl._refresh_loudness_compensation()
    assert ctrl._playback.gain_comp_processed == pytest.approx(1.0, abs=0.02)
