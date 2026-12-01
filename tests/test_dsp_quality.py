"""Calidad medida de la cadena: sin armónicos falsos, sin ataques comidos, curvas fieles y mezcla sin cancelaciones."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, sosfilt, sosfiltfilt, sosfreqz

from engine.audio_types import AudioBuffer

SR = 48000


def _buf(x: np.ndarray) -> AudioBuffer:
    return AudioBuffer(samples=np.atleast_2d(x).astype(np.float32), sample_rate=SR)


def _sine(freq: float, amp: float, seconds: float = 2.0) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(int(SR * seconds)) / SR)


def _spectrum(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = y[SR // 2 : SR // 2 + SR]
    w = np.blackman(len(y))
    return np.fft.rfftfreq(len(y), 1 / SR), np.abs(np.fft.rfft(y * w)) / w.sum() * 2


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def _bursts(rng: np.random.Generator, seconds: float = 6.0) -> tuple[np.ndarray, list[int]]:
    """Algo parecido al habla: golpes de ruido con forma de vocal, con pausas."""
    n = int(SR * seconds)
    voice = sosfilt(butter(2, [150, 3500], fs=SR, btype="band", output="sos"), rng.standard_normal(n))
    env, starts = np.zeros(n), list(range(SR // 2, n - SR // 2, int(SR * 0.6)))
    for s in starts:
        env[s : s + int(SR * 0.3)] = 1.0
    return 0.1 * voice / voice.std() * env, starts


@pytest.mark.unit
@pytest.mark.parametrize("freq", [5003, 9007])
def test_saturation_adds_harmonics_but_no_aliasing_nor_volume(freq: int) -> None:
    from engine.dsp.vocal_treatment import apply_vocal_treatment

    y = apply_vocal_treatment(_buf(_sine(freq, 0.5)), saturation=0.6).samples[0]
    f, s = _spectrum(y)
    peak = s[np.abs(f - freq) < 4].max()
    other = (f > 30) & np.all([np.abs(f - freq * k) > 8 for k in range(1, 6)], axis=0)
    assert _db(s[other].max() / peak) < -90  # antes: −39 a 5 kHz y −20 a 9 kHz
    x = _bursts(np.random.default_rng(1))[0]
    out = apply_vocal_treatment(_buf(x), saturation=1.0).samples[0]
    assert abs(_db(out.std() / x.std())) < 0.1  # antes subía más de 9 dB
    if freq == 5003:
        assert _db(s[np.abs(f - 3 * freq) < 8].max() / peak) > -40  # el armónico de verdad sí está


@pytest.mark.unit
def test_deesser_works_the_same_at_any_level_and_leaves_vowels_alone() -> None:
    from engine.dsp.vocal_treatment import apply_vocal_treatment

    rng = np.random.default_rng(2)
    vowels, starts = _bursts(rng)
    vowels = sosfilt(butter(6, 2500, fs=SR, output="sos"), vowels)
    hiss = sosfiltfilt(butter(4, [5200, 9200], fs=SR, btype="band", output="sos"), rng.standard_normal(len(vowels)))
    env = np.zeros(len(vowels))
    for s in starts:
        env[s + int(SR * 0.3) : s + int(SR * 0.42)] = 1.0
    x = vowels + 0.16 * hiss / hiss.std() * env
    cuts = []
    for gain in (0.05, 0.3, 1.5):
        y = apply_vocal_treatment(_buf(x * gain), deesser_amount=0.5).samples[0] / gain
        cuts.append(_db(y[env > 0].std() / x[env > 0].std()))
        quiet = (env == 0) & (np.convolve(env, np.ones(2400), "same") == 0)
        assert _db((y - x)[quiet].std() / x[quiet].std()) < -60
    assert max(cuts) - min(cuts) < 0.1 and -10 < cuts[0] < -2  # antes: 0 dB con la voz floja


@pytest.mark.unit
def test_denoiser_keeps_attacks_clean_voice_and_stereo_image() -> None:
    from engine.dsp.spectral_denoise import apply_spectral_denoise

    rng = np.random.default_rng(3)
    x, starts = _bursts(rng)
    noisy = x + 0.02 * rng.standard_normal(len(x))
    y = apply_spectral_denoise(_buf(noisy), amount=0.5, smoothing=0.4).samples[0]
    attack = np.mean([_db(np.sqrt(np.sum(y[s : s + 1920] ** 2) / np.sum(x[s : s + 1920] ** 2))) for s in starts])
    assert attack > -0.6
    pause = slice(starts[0] + int(SR * 0.4), starts[1] - int(SR * 0.05))
    assert _db(y[pause].std() / noisy[pause].std()) < -4
    clean = apply_spectral_denoise(_buf(x + 1e-4 * rng.standard_normal(len(x))), amount=0.5).samples[0]
    assert _db((clean - x).std() / x.std()) < -32
    stereo = np.stack([x, 0.5 * x]) + 0.01 * rng.standard_normal((2, len(x)))
    out = apply_spectral_denoise(AudioBuffer(samples=stereo.astype(np.float32), sample_rate=SR), amount=0.8).samples
    from engine.dsp.stft import iter_spectra, pad_for_frames

    win = np.sqrt(np.hanning(1024)).astype(np.float32)
    a, b = (next(iter_spectra(pad_for_frames(c, 1024, 256)[0], win, 256))[1] for c in out)
    p, q = (next(iter_spectra(pad_for_frames(c.astype(np.float32), 1024, 256)[0], win, 256))[1] for c in stereo)
    strong = np.abs(p) > 2.0
    assert np.median(np.abs(20 * np.log10(np.abs(a / b)[strong] / np.abs(p / q)[strong]))) < 0.5


@pytest.mark.unit
def test_denoiser_is_the_same_by_blocks_and_without_numba(monkeypatch: pytest.MonkeyPatch) -> None:
    from engine.dsp import kernels, spectral_denoise

    rng = np.random.default_rng(4)
    x = _bursts(rng, 8.0)[0] + 0.01 * rng.standard_normal(SR * 8)
    whole = spectral_denoise.apply_spectral_denoise(_buf(x), amount=0.6).samples
    monkeypatch.setattr(spectral_denoise, "_CHUNK", 400)
    parts = spectral_denoise.apply_spectral_denoise(_buf(x), amount=0.6).samples
    assert _db((whole - parts).std() / whole.std()) < -60
    monkeypatch.setattr(kernels, "_NUMBA_DECISION", None)
    plain = spectral_denoise.apply_spectral_denoise(_buf(x), amount=0.6).samples
    assert _db((plain - parts).std() / parts.std()) < -80


@pytest.mark.unit
@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_equalizer_follows_the_analog_curve_up_to_the_top(sr: int) -> None:
    from engine.dsp.equalizer import _highshelf_sos, _peaking_sos

    f = np.geomspace(100, 19000, 300)
    for f0, q in ((300, 1.0), (3000, 1.0), (8000, 0.7), (12000, 1.5), (16000, 1.0)):
        for gain in (-12.0, -3.0, 0.5, 6.0, 12.0):
            sos = _peaking_sos(f0, gain, q, sr)
            a, s = 10 ** (gain / 40), 1j * f / f0
            wanted = 20 * np.log10(np.abs((s * s + s * a / q + 1) / (s * s + s / (a * q) + 1)))
            got = 20 * np.log10(np.abs(sosfreqz(sos, worN=f, fs=sr)[1]))
            assert np.max(np.abs(got - wanted)) < 0.25 * abs(gain) + 0.05, (f0, gain)
            at = np.abs(sosfreqz(sos, worN=[f0], fs=sr)[1][0])
            assert abs(20 * np.log10(at) - gain) < 0.05
            assert np.all(np.abs(np.roots(sos[0, 3:])) < 1) and np.all(np.abs(np.roots(sos[0, :3])) < 1)
    for gain in (-9.0, 3.0, 9.0):
        for f0 in (4000, 9500, 12000):
            sos = _highshelf_sos(f0, gain, 0.707, sr)
            a, s = 10 ** (gain / 40), 1j * f / f0
            k = np.sqrt(a) / 0.707 * s
            wanted = 20 * np.log10(np.abs(a * (a * s * s + k + 1) / (s * s + k + a)))
            got = 20 * np.log10(np.abs(sosfreqz(sos, worN=f, fs=sr)[1]))
            assert np.max(np.abs(got - wanted)) < 0.7 and np.all(np.abs(np.roots(sos[0, 3:])) < 1)


@pytest.mark.unit
def test_fast_compressor_does_not_distort_low_voices() -> None:
    from engine.dsp.dynamics import apply_compressor

    for freq in (70, 80, 120):
        y = apply_compressor(_buf(_sine(freq, 0.7)), threshold_db=-24, ratio=4, attack_ms=1, release_ms=20).samples[0]
        f, s = _spectrum(y)
        harmonics = np.sqrt(sum(s[np.abs(f - freq * k) < 4].max() ** 2 for k in range(2, 9)))
        assert _db(harmonics / s[np.abs(f - freq) < 4].max()) < -70  # antes: −36 a 80 Hz


@pytest.mark.unit
def test_realtime_strip_still_matches_the_export() -> None:
    from engine.dsp import realtime_strip as rt
    from engine.dsp.channel_strip import apply_channel_strip, preset_params
    from engine.dsp.safety_limiter import apply_safety_limiter

    rt.warm_up(background=False)
    x = _bursts(np.random.default_rng(5))[0] * 3
    for name in ("Voz de podcast", "Radio"):
        p = preset_params(name)
        full = apply_safety_limiter(apply_channel_strip(_buf(x), p)).samples[0]
        strip = rt.RealtimeStrip(SR, 1, p)
        base = x[None].astype(np.float32)
        live = np.concatenate([strip.render(base, i, 1024)[0] for i in range(0, len(x) - 1024, 1024)])
        assert _db((live - full[: len(live)]).std() / full.std()) < -42


@pytest.mark.unit
def test_rebuilt_voices_are_mixed_without_cancelling() -> None:
    from engine.audio_mixer import dry_wet_mix, spectral_mix

    rng = np.random.default_rng(6)
    x = _bursts(rng)[0]
    # La misma voz con otra fase en cada frecuencia: lo que devuelve un modelo que la vuelve a generar.
    spec = np.fft.rfft(x)
    other = np.fft.irfft(spec * np.exp(1j * np.cumsum(rng.uniform(-0.02, 0.02, len(spec)))), len(x))
    for ratio in (0.3, 0.5, 0.75):
        straight = dry_wet_mix(_buf(x), _buf(other), ratio).samples[0]
        blended = spectral_mix(_buf(x), _buf(other), ratio).samples[0]
        assert _db(blended.std() / x.std()) > _db(straight.std() / x.std()) + 0.3
        assert abs(_db(blended.std() / x.std())) < 1.5
    same = spectral_mix(_buf(x), _buf(x), 0.6).samples[0]
    assert _db((same - x).std() / x.std()) < -90  # con la misma onda no cambia nada
    assert np.array_equal(spectral_mix(_buf(x), _buf(other), 1.0).samples, _buf(other).samples)


@pytest.mark.unit
def test_generative_models_are_marked_and_never_summed(portable_paths) -> None:  # noqa: ANN001
    from engine.processing_graph import PipelineConfig
    from engine.processing_pipeline import ProcessingPipeline
    from models.model_registry import ModelRegistry

    coherent = {a.get_capabilities().model_id: a.get_capabilities().phase_coherent
                for a in ModelRegistry(portable_paths).list_adapters()}
    assert {m for m, ok in coherent.items() if not ok} == {"voicefixer", "studio_enhance"}
    config = PipelineConfig(model_id="voicefixer", ai_enabled=False)
    assert ProcessingPipeline._phase_coherent(config, portable_paths)  # sin IA se suma como siempre  # noqa: SLF001
