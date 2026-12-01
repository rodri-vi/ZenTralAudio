"""Motor de la voz con IA: uniones enlazadas, contexto, puntuación, empalme, creación del perfil y marca de agua."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from engine.audio_types import AudioBuffer
from engine.voice import creator, patcher, prosody, speaker, watermark
from engine.voice.spot import build_spot
from engine.zenscript.model import EditSettings, EditState, JoinSetting, PauseMode
from engine.zenscript.operations import (
    delete,
    insert_patch,
    replace,
    restore_original,
    swap_patch,
)
from engine.zenscript.render import PatchEdges, render
from engine.zenscript.session import ZenScriptSession
from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

KEEP = JoinSetting(PauseMode.KEEP)


def _session(**kw) -> ZenScriptSession:  # noqa: ANN003
    x, truth = make_speech(SPEECH, noise_db=-55.0, **kw)
    return ZenScriptSession.from_transcription(x, SR, whisper_like(truth), language="es")


def _identity_patch(s: ZenScriptSession, pos: int, lead: float = 0.08, tail: float = 0.08) -> int:
    """Fragmento que es el propio original (con sus extremos): al sustituir no debe cambiar nada."""
    w = s.words[pos]
    a, b = w.start - lead, w.end + 0.04 + tail
    audio = s.samples[:, int(round(a * SR)) : int(round(b * SR))].copy()
    edges = PatchEdges(left_id=pos - 1, left_src_end=w.start, lead=lead, right_id=pos + 1,
                       right_src_start=w.end + 0.04, tail=tail)
    return s.add_patch(audio, w.text, kind="generated", synthetic=True, details={"replaces": [pos]}, edges=edges,
                       span=(lead, lead + w.end - w.start))


# --------------------------------------------------------------------------- uniones enlazadas


@pytest.mark.unit
@pytest.mark.parametrize("stereo", [False, True])
def test_a_linked_patch_made_of_the_original_changes_nothing(stereo: bool) -> None:
    s = _session(stereo=stereo)
    before = s.render()
    wid = _identity_patch(s, 5)
    s.apply("x", replace(s.state, 5, 6, wid, KEEP, KEEP))
    after = s.render()
    assert after.samples.shape == before.samples.shape
    assert np.max(np.abs(after.samples - before.samples)) < 2e-3
    old = {w: (a, b) for w, a, b in before.word_times}
    new = {w: (a, b) for w, a, b in after.word_times}
    assert new[wid][0] == pytest.approx(old[5][0], abs=0.002)
    for k in (4, 6, 9):  # lo de antes y lo de después no se mueve
        assert new[k][0] == pytest.approx(old[k][0], abs=0.002)
    assert not after.warnings


@pytest.mark.unit
def test_if_a_neighbour_changes_the_shared_edge_is_dropped() -> None:
    s = _session()
    wid = _identity_patch(s, 5)
    s.apply("x", replace(s.state, 5, 6, wid, KEEP, KEEP))
    full = s.render().samples.shape[1]
    s.apply("y", delete(s.state, 4, 5))  # se borra «Hoy»: el fragmento ya no puede repetir su final
    res = s.render()
    removed = (full - res.samples.shape[1]) / SR
    assert removed > s.words[4].end - s.words[4].start - 0.1
    times = {w: (a, b) for w, a, b in res.word_times}
    assert times[wid][0] >= times[3][1] - 0.001
    assert 4 not in times


@pytest.mark.unit
def test_patch_gets_the_same_levelling_as_its_phrase_and_survives_saving(tmp_path: Path) -> None:
    s = _session()
    wid = _identity_patch(s, 5)
    assert s.context.phrase_of[wid] == s.context.phrase_of[5]
    s.apply("x", replace(s.state, 5, 6, wid, KEEP, KEEP))
    path = s.save(tmp_path / "p.zenscript.json")
    again = ZenScriptSession.load(path, s.samples, SR)
    assert again.context.edges[wid] == s.context.edges[wid]
    np.testing.assert_allclose(again.render().samples, s.render().samples, atol=1e-6)


@pytest.mark.unit
def test_insert_swap_and_restore_are_undoable() -> None:
    s = _session()
    original = s.render().samples.copy()
    audio = s.samples[:, SR : SR + 9600].copy()
    a = s.add_patch(audio, "nuevo", kind="generated", synthetic=True, details={"replaces": []})
    b = s.add_patch(audio * 0.5, "nuevo", kind="generated", synthetic=True, details={"replaces": []})
    s.apply("insertar", insert_patch(s.state, 9, a, KEEP, KEEP))
    assert s.state.order[8:11] == [8, a, 9]
    s.apply("otra", swap_patch(s.state, a, b))
    assert s.state.order[9] == b and (8, b) in s.state.joins and (8, a) not in s.state.joins
    s.apply("volver", restore_original(s.state, b, []))
    assert s.state.order == list(range(10))
    for _ in range(3):
        s.history.undo()
    np.testing.assert_allclose(s.render().samples, original, atol=1e-6)


# --------------------------------------------------------------------------- contexto


@pytest.mark.unit
def test_spot_collects_what_surrounds_the_change() -> None:
    s = _session()
    spot = build_spot(s, 5, 6)  # «quería», en habla continua
    assert spot.ids == (5,) and spot.left_id == 4 and spot.right_id == 6
    assert spot.prompt_text.endswith("Hoy") and spot.prompt_words[-1] == "Hoy"
    end = int(s.words[5].start * SR)
    np.testing.assert_allclose(spot.prompt[-2400:], s.context.mono[end - 2400 : end], atol=2e-3)
    assert spot.right_words[0] == "hablaros" and spot.right_audio is not None
    assert spot.gap_before == 0 and not spot.ends_sentence and spot.has_prompt
    last = build_spot(s, 9, 10)  # «proyecto.»: final de frase
    assert last.ends_sentence and last.right_words == []
    first = build_spot(s, 0, 1)
    assert not first.has_prompt and first.right_words
    after_pause = build_spot(s, 2, 3)  # «buenos», tras una pausa
    assert after_pause.gap_before > 0.3
    assert spot.expected_seconds("una palabra") == pytest.approx(10 / spot.chars_per_second)


@pytest.mark.unit
def test_spot_can_be_built_on_another_state_and_for_insertions() -> None:
    s = _session()
    wid = _identity_patch(s, 5)
    s.apply("x", replace(s.state, 5, 6, wid, KEEP, KEEP))
    base = s.state.copy()
    base.order[5:6] = [5]
    assert build_spot(s, 5, 6, base).ids == (5,)
    ins = build_spot(s, 9, 9, base)
    assert ins.ids == () and ins.left_id == 8 and ins.right_id == 9


# --------------------------------------------------------------------------- texto y puntuación


@pytest.mark.unit
def test_speech_text_keeps_pauses_numbers_and_sentence_ends() -> None:
    s = _session()
    spot = build_spot(s, 6, 7)  # «hablaros», con pausa después
    assert spot.gap_after > 0.12
    assert patcher.speech_text("contaros", spot, "es").startswith("contaros, sobre")
    assert patcher.speech_text("plan", build_spot(s, 9, 10), "es") == "plan."
    assert patcher.speech_text("25 cosas", build_spot(s, 9, 10), "es") == "veinticinco cosas."


@pytest.mark.unit
def test_letter_errors_ignore_spelling_details() -> None:
    assert patcher.char_error("¡Hola, mundo!", "hola mundo") == 0
    assert patcher.letter_distance("la casa", "la cas") == 1
    assert patcher.char_error("", "algo") == 0


def _take(audio: np.ndarray, words, heard: str, **kw):  # noqa: ANN001, ANN003, ANN202
    from models.voice_ai import Take

    latents = np.zeros((int(np.ceil(audio.shape[0] / 48000 / 0.04)), 64), np.float32)
    return Take(audio.astype(np.float32), 48000, 1, 0, True, 0, latents, words, heard, **kw)


@pytest.mark.unit
def test_wrong_words_unfinished_and_odd_rhythm_are_reported() -> None:
    s = _session()
    spot = build_spot(s, 9, 10)
    voice = patcher.VoiceReference(np.zeros(16000, np.float32), None, "es")
    tone = np.sin(2 * np.pi * 150 * np.arange(28800) / 48000) * 0.2
    good = _take(tone, [(0.05, 0.5, 0.99)], "plan")
    rep = patcher.assess(spot, "plan.", good, good.words, good.heard, voice, None)
    assert rep.ok and rep.cer == 0
    bad = _take(tone, [(0.05, 0.5, 0.99)], "pan duro")
    worse = patcher.assess(spot, "plan.", bad, bad.words, bad.heard, voice, None)
    assert not worse.ok and worse.rough and worse.score < rep.score
    slow = _take(np.tile(tone, 6), [(0.05, 3.4, 0.99)], "plan")
    assert any("ritmo" in p for p in patcher.assess(spot, "plan.", slow, slow.words, slow.heard, voice, None).problems)
    # Los fallos que ya estaban en la transcripción de lo anterior no cuentan.
    ctx = _take(tone, [(0.05, 0.5, 0.99)], "sobre er plan", prefix_heard="sobre er")
    assert patcher.assess(spot, "plan.", ctx, ctx.words, ctx.heard, voice, None, "sobre el").cer == 0


@pytest.mark.unit
def test_prosody_measures() -> None:
    t = np.arange(16000) / 16000
    for f in (95.0, 180.0, 300.0):
        f0 = prosody.f0_track((sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6)) * 0.2).astype(np.float32))
        assert np.median(f0[f0 > 0]) == pytest.approx(f, rel=0.02)
    noise = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.05
    assert (prosody.f0_track(noise) > 0).mean() < 0.15
    x = np.concatenate([np.zeros(8000), np.sin(2 * np.pi * 200 * t[:8000]) * 0.3, np.zeros(8000)]).astype(np.float32)
    a, b = prosody.active_region(x, 0.0, 1.5)
    assert a == pytest.approx(0.5, abs=0.02) and b == pytest.approx(1.0, abs=0.02)
    m = prosody.mel_db(x)
    assert prosody.mel_dtw_distance(m, m) == 0 and prosody.mel_dtw_distance(m, m[::2]) < 3


# --------------------------------------------------------------------------- empalme


@pytest.mark.unit
def test_splicing_the_original_back_reproduces_the_recording(monkeypatch, portable_paths) -> None:  # noqa: ANN001
    """Con un códec perfecto y una «toma» idéntica a lo dicho, el resultado debe ser el original."""
    import models.voice_ai as voice_ai

    s = _session()
    spot = build_spot(s, 5, 6)
    w, nxt = s.words[5], s.words[6]
    end = nxt.end + 0.1
    audio = s.context.mono[int(w.start * SR) : int(end * SR)]
    words = [(0.05, w.end - w.start, 0.99), (nxt.start - w.start, nxt.end - w.start, 0.99)]
    take = _take(audio, words, "quería hablaros")
    rep = patcher.TakeReport(take, words, 1, "quería hablaros", 0.0, 0.99, 0.9, 0.05, w.end - w.start, 1.0)

    def fake_splice(paths, latents, *, left, right, right_context_s, left_s, right_s, cancel_token=None):  # noqa: ANN001, ANN202
        cut = patcher.plan_cut(s, spot, rep)
        unit = 0.04
        a = cut.left_end - left_s
        b = cut.left_end + latents.shape[0] * unit
        gen = s.context.mono[int(round(cut.left_end * SR)) : int(round(b * SR))]
        lead = s.context.mono[int(round(a * SR)) : int(round(cut.left_end * SR))]
        tail = s.context.mono[int(round(cut.right_start * SR)) : int(round((cut.right_start + right_s) * SR))]
        _, gain = patcher.to_model_level(spot.prompt, SR)
        wav = np.concatenate([lead, gen, tail]) * np.float32(gain)
        return wav, lead.shape[0], gen.shape[0], tail.shape[0]

    monkeypatch.setattr(voice_ai, "splice", fake_splice)
    patch = patcher.build_patch(portable_paths, s, spot, rep)
    assert patch.edges.left_id == 4 and patch.edges.right_id == 6
    wid = s.add_patch(patch.audio, "quería", kind="generated", synthetic=True, details=patch.details,
                      edges=patch.edges, span=(patch.start, patch.end))
    settings = EditSettings(leveling=False)
    before = render(s.context, s.state, settings).samples
    after = render(s.context, replace(s.state, 5, 6, wid, KEEP, KEEP), settings).samples
    n = min(before.shape[1], after.shape[1])
    assert abs(before.shape[1] - after.shape[1]) < 0.045 * SR  # como mucho un latente
    a = int((w.start - 0.3) * SR)
    ref, got = before[0, :a], after[0, :a]
    np.testing.assert_allclose(got, ref, atol=2e-3)  # lo anterior, intacto
    level = lambda x: 10 * np.log10(np.mean(x**2) + 1e-12)  # noqa: E731
    k0, k1 = int(w.start * SR), min(n, int(w.end * SR))
    assert abs(level(after[0, k0:k1]) - level(before[0, k0:k1])) < 1.0
    assert patch.details["replaces"] == [5] and patch.details["watermark"] is None


@pytest.mark.unit
def test_level_correction_only_touches_outliers() -> None:
    s = _session()
    spot = build_spot(s, 5, 6)
    word = s.context.mono[int(s.words[5].start * SR) : int(s.words[5].end * SR)]
    assert patcher._level_fix(s, spot, word) == 0  # noqa: SLF001
    assert patcher._level_fix(s, spot, word * 1.2) == 0  # noqa: SLF001
    fix = patcher._level_fix(s, spot, word * 2.5)  # +8 dB  # noqa: SLF001
    assert -5.0 <= fix <= -3.0
    ramp = patcher._inside(SR, SR, 0.3, 0.7)  # noqa: SLF001
    assert ramp[0] == 0 and ramp[-1] == 0 and ramp[SR // 2] == 1


@pytest.mark.unit
def test_background_is_added_only_when_it_is_missing() -> None:
    rng = np.random.default_rng(4)
    hiss = rng.standard_normal(4 * SR).astype(np.float32) * 0.004
    t = np.arange(2 * SR) / SR
    gate = (np.sin(2 * np.pi * 2 * t) > 0).astype(np.float32)
    voice = (np.sin(2 * np.pi * 180 * t) * 0.2 * gate).astype(np.float32)
    original = voice + hiss[: voice.shape[0]]
    noise = patcher._background(hiss, original, voice + rng.standard_normal(voice.shape[0]).astype(np.float32) * 2e-5, SR)  # noqa: SLF001
    assert noise is not None and noise.shape == voice.shape
    assert abs(prosody.level_db(noise) - prosody.level_db(hiss)) < 3.0  # el fondo de la grabación, ni más ni menos
    assert patcher._background(hiss, original, original, SR) is None  # ya lo trae  # noqa: SLF001


# --------------------------------------------------------------------------- huella de hablante y creación


@pytest.mark.unit
def test_kaldi_filterbank_shape_and_peak() -> None:
    t = np.arange(16000) / 16000
    feats = speaker.fbank((0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
    assert feats.shape == (98, 80)
    edges = 700 * (np.exp((20 + (np.arange(82) / 81) * 0) / 1127) - 1)  # solo comprobación de tipo
    assert np.isfinite(edges).all()
    mel = lambda f: 1127 * np.log(1 + f / 700)  # noqa: E731
    expected = (mel(1000) - mel(20)) / ((mel(8000) - mel(20)) / 81) - 1
    assert abs(float(np.argmax(feats.mean(axis=0))) - expected) <= 1
    assert speaker.fbank(np.zeros(100, np.float32)).shape == (1, 80)


class _FakeEncoder:
    """Huella inventada: depende solo del tono, para probar la lógica sin el modelo."""

    def embed(self, samples: np.ndarray, sr: int) -> np.ndarray:
        x = speaker.to_mono16(samples, sr)
        f0 = prosody.f0_track(x)
        v = f0[f0 > 0]
        high = float(np.median(v)) > 220 if v.size else False
        e = np.zeros(8, np.float32)
        e[0 if not high else 1] = 1.0
        e[2] = 0.15
        return e / np.linalg.norm(e)


def _two_people(seconds: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(5)
    parts = []
    t = 0.0
    k = 0
    while t < seconds:
        f0 = 120.0 if (k // 4) % 3 else 300.0  # dos tercios del tiempo, la voz grave
        n = int(3.0 * SR)
        tt = np.arange(n) / SR
        syll = 0.7 + 0.3 * np.sin(2 * np.pi * 2.2 * tt)
        x = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 7)) * 0.12 * syll
        parts += [x, np.zeros(int(0.5 * SR))]
        t += 3.5
        k += 1
    y = np.concatenate(parts)
    return (y + rng.standard_normal(y.shape[0]) * 3e-4).astype(np.float32)[None, :]


@pytest.mark.unit
def test_analysis_separates_people_and_asks_for_enough_voice(monkeypatch, portable_paths) -> None:  # noqa: ANN001
    monkeypatch.setattr(creator.speaker, "get_encoder", lambda _p: _FakeEncoder())
    found = creator.analyse(_two_people(60.0), SR, None, portable_paths)
    assert len(found.voices) == 2
    assert found.voices[0].seconds > found.voices[1].seconds
    b = found.voices[1].blocks[0]
    assert creator.voice_at(found, b.start, b.end) == 1
    with pytest.raises(creator.VoiceTooShortError):
        creator.analyse(_two_people(60.0)[:, : 4 * SR], SR, None, portable_paths)


@pytest.mark.unit
def test_analysis_needs_the_speaker_model(portable_paths) -> None:  # noqa: ANN001
    with pytest.raises(RuntimeError, match="medidor de voces"):
        creator.analyse(_two_people(30.0), SR, None, portable_paths)


@pytest.mark.unit
def test_reference_prefers_clean_typical_blocks() -> None:
    e = np.zeros(8, np.float32)
    e[0] = 1
    odd = np.zeros(8, np.float32)
    odd[0], odd[1] = 0.6, 0.8
    blocks = [creator.Block(0, 6, snr_db=50, embedding=e), creator.Block(10, 16, snr_db=20, embedding=e),
              creator.Block(20, 26, snr_db=50, embedding=odd), creator.Block(30, 36, snr_db=49, embedding=e)]
    group = creator.VoiceGroup(blocks, speaker.centroid([b.embedding for b in blocks]), 0.9)
    ordered = creator.score_blocks(group)
    assert {ordered[0].start, ordered[1].start} == {0, 30}
    assert sum(b.seconds for b in creator.pick_reference(ordered, 12.0)) == 12
    assert creator.grade(0.97) == "excelente" and creator.grade(0.7) == "mejorable"
    assert 0.5 < creator.natural_similarity(group) <= 1.0
    audio = creator.reference_audio(np.random.default_rng(1).standard_normal((1, 40 * SR)).astype(np.float32) * 0.1, SR,
                                    ordered, limit_s=10.0)
    assert 11.9 * 16000 <= audio.shape[0] <= 12.1 * 16000


@pytest.mark.unit
def test_profile_keeps_quality_sample_and_gives_audio_to_the_model(tmp_path: Path) -> None:
    from engine.voice.profile import ProfileStore

    store = ProfileStore(tmp_path / "voice_profiles")
    x = _two_people(30.0)
    emb = np.linspace(0, 1, 256, dtype=np.float32)
    p = store.create(name="Ana", speaker="Ana", confirmed_by="Ana", relationship="self", consent_given=True,
                     segments=[(x, SR, "voz.wav")], language="es", engine="voxcpm2-8bit", embedding=emb,
                     quality={"ratio": 0.96, "grade": "excelente"}, sample=(np.zeros(4800, np.float32), 48000),
                     max_seconds=25.0)
    again = store.get(p.id)
    assert again.summary == "parecido 96 % (excelente)" and len(again.embedding) == 256
    assert store.sample_path(again).is_file() and oct(os.stat(store.sample_path(again)).st_mode)[-3:] == "600"
    audio = store.voice_audio(again)
    assert 24.5 * 16000 < audio.shape[0] < 25.5 * 16000
    assert prosody.active_level_db(audio, 16000) == pytest.approx(patcher.MODEL_LEVEL_DB, abs=1.5)
    old = store.create(name="Antiguo", speaker="Ana", confirmed_by="Ana", relationship="self", consent_given=True,
                       segments=[(x, SR, "voz.wav")])
    assert "s de referencia" in old.summary  # los perfiles de antes siguen sirviendo


# --------------------------------------------------------------------------- motor


@pytest.mark.unit
def test_engine_says_what_is_missing_and_catalan_is_not_offered(portable_paths) -> None:  # noqa: ANN001
    from models import voice_ai

    ok, detail = voice_ai.availability(portable_paths, "ca")
    assert not ok and "catalán" in detail
    ok, detail = voice_ai.availability(portable_paths, "es")
    assert not ok and ("--with-voice-ai" in detail or "chip de Apple" in detail)
    job = voice_ai.SpeechJob("hola", (1, 2), check_words=("hola",))
    assert "check" not in job.payload() and job.payload(Path("/x"))["check"]["words"] == ["hola"]
    with pytest.raises(RuntimeError):
        voice_ai.generate(portable_paths, [job])


@pytest.mark.unit
def test_ctc_alignment_finds_each_symbol() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "isolated_runners"))
    import ctc_check_mlx as ctc

    vocab, blank = 5, 0
    path = [0, 0, 1, 1, 0, 2, 2, 2, 0, 2, 0, 3, 3, 0]  # «1 2 2 3» con un blanco entre los dos «2»
    logp = np.full((len(path), vocab), np.log(0.01))
    for t, k in enumerate(path):
        logp[t, k] = np.log(0.96)
    spans = ctc.forced_align(logp, [1, 2, 2, 3], blank)
    assert [(a, b) for a, b, _ in spans] == [(2, 4), (5, 8), (9, 10), (11, 13)]
    assert all(p > 0.9 for *_, p in spans)
    assert ctc.forced_align(logp[:2], [1, 2, 3], blank) is None
    assert ctc.tokens_of("Sí", {"s": 1, "í": 2}) == [1, 2]


@pytest.mark.unit
def test_linked_fade_keeps_energy_when_highs_are_out_of_phase() -> None:
    from engine.zenscript.render import _linked_fade

    rng = np.random.default_rng(2)
    n = 4800
    t = np.arange(n) / SR
    low = np.sin(2 * np.pi * 180 * t) * 0.3
    a = (low + rng.standard_normal(n) * 0.02).astype(np.float32)[None]
    b = (low + rng.standard_normal(n) * 0.02).astype(np.float32)[None]
    out = _linked_fade(a, b, SR)
    mid = slice(n // 2 - 600, n // 2 + 600)
    assert abs(10 * np.log10(np.mean(out[0, mid] ** 2) / np.mean(a[0, mid] ** 2))) < 0.3
    assert out[0, 0] == pytest.approx(a[0, 0], abs=0.02) and out[0, -1] == pytest.approx(b[0, -1], abs=0.02)


@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
def test_exports_declare_the_generated_voice_in_the_file(tmp_path: Path, portable_paths, fmt: str) -> None:  # noqa: ANN001
    import soundfile as sf

    from engine.audio_io import write_audio

    x = (np.sin(2 * np.pi * 220 * np.arange(SR) / SR) * 0.2).astype(np.float32)[None]
    note = "Contiene 2 fragmento(s) de voz generados con IA (ZenTralAudio)."
    target = tmp_path / f"a.{fmt}"
    write_audio(AudioBuffer(samples=x, sample_rate=SR), target, export_format=fmt, bit_depth=24, paths=portable_paths,
                comment=note)
    if fmt == "mp3":  # FFmpeg y libsndfile lo guardan en campos ID3 distintos
        raw = target.read_bytes()
        assert b"generados con IA" in raw or "generados con IA".encode("utf-16-le") in raw
    else:
        with sf.SoundFile(str(target)) as handle:
            assert handle.comment == note
    write_audio(AudioBuffer(samples=x, sample_rate=SR), tmp_path / f"b.{fmt}", export_format=fmt, bit_depth=24,
                paths=portable_paths)
    assert b"generados con IA" not in (tmp_path / f"b.{fmt}").read_bytes()


# --------------------------------------------------------------------------- marca de agua


@pytest.mark.unit
def test_watermark_without_weights_leaves_audio_alone(portable_paths) -> None:  # noqa: ANN001
    x = np.random.default_rng(0).standard_normal(48000).astype(np.float32) * 0.1
    assert watermark.embed(portable_paths, x, 48000) is x
    spec = watermark._stft(x)  # noqa: SLF001
    np.testing.assert_allclose(watermark._istft(spec, x.shape[0]), x, atol=1e-5)  # noqa: SLF001


# --------------------------------------------------------------------------- de principio a fin, con los modelos reales


def _real_paths():  # noqa: ANN202
    from core.paths import AppPaths

    os.environ.setdefault("ZENTRALAUDIO_MACOS_USER_DIRS", "1")
    return AppPaths.detect(frozen=False)


def _system_voice(tmp_path: Path, text: str) -> np.ndarray:
    """Voz sintética de macOS (no es la de ninguna persona) a 48 kHz, mono."""
    import shutil
    import subprocess

    import soundfile as sf

    from engine.audio_resampler import resample_audio

    if shutil.which("say") is None:
        pytest.skip("Hace falta la voz de macOS.")
    wav = tmp_path / "voz.aiff"
    subprocess.run(["say", "-v", "Mónica", "-o", str(wav), text], check=True)
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return resample_audio(AudioBuffer(samples=x.T[:1], sample_rate=sr), SR).samples


@pytest.mark.real_models
def test_real_watermark_is_detected_only_where_it_was_put(tmp_path: Path) -> None:
    paths = _real_paths()
    if not watermark.available(paths):
        pytest.skip("Marca de agua no instalada.")
    x = _system_voice(tmp_path, "Esta frase sirve para comprobar la marca de agua de las voces generadas.")[0]
    y = watermark.embed(paths, x, SR)
    assert watermark.detect(paths, y, SR) > 0.9 and watermark.detect(paths, x, SR) < 0.3
    assert np.sqrt(np.mean((y - x) ** 2)) < 0.3 * np.sqrt(np.mean(x**2))


@pytest.mark.real_models
def test_real_voice_profile_and_word_change(tmp_path: Path) -> None:
    """Voz sintética de macOS (de nadie): perfil, cambio de una palabra y comprobación de lo que se oye."""
    from models import voice_ai
    from models.aligner import align_words, check_spoken
    from models.transcriber import transcribe

    paths = _real_paths()
    if not voice_ai.installed(paths)[0]:
        pytest.skip("Voz con IA no instalada.")
    text = ("Esta mañana he salido a caminar por el parque antes de ir a trabajar. Hacía un poco de frío, pero el cielo "
            "estaba completamente despejado. Al volver he preparado un café y he leído las noticias. Después he "
            "llamado a mi hermana para contarle los planes del fin de semana. Queremos visitar un pueblo pequeño "
            "que está cerca de la montaña. Dicen que allí se come muy bien y que las vistas son preciosas.")
    buf = AudioBuffer(samples=_system_voice(tmp_path, text), sample_rate=SR)
    raw, _ = transcribe(buf, paths, language="es")
    session = ZenScriptSession.from_transcription(buf.samples, SR, raw, aligned=align_words(buf, raw, paths, "es"),
                                                  language="es")
    found = creator.analyse(buf.samples, SR, session.words, paths, features=session.context.features)
    assert len(found.voices) == 1
    built = creator.build(paths, buf.samples, SR, found, 0, "es", session=session)
    assert built.quality["ratio"] > 0.75 and built.sample is not None
    voice = patcher.VoiceReference(creator.reference_audio(buf.samples, SR, built.reference), built.embedding, "es")
    pos = next(i for i, w in enumerate(session.words) if w.text.strip(".,").lower() == "café")
    spot = build_spot(session, pos, pos + 1)
    takes = patcher.generate_takes(paths, spot, "zumo de naranja", voice, seeds=(1, 2, 3))
    reports = patcher.rank_takes(paths, spot, "zumo de naranja", takes, voice)
    assert reports[0].ok
    patch = patcher.build_patch(paths, session, spot, reports[0])
    wid = session.add_patch(patch.audio, "zumo de naranja", kind="generated", synthetic=True, details=patch.details,
                            edges=patch.edges, span=(patch.start, patch.end))
    state = replace(session.state, pos, pos + 1, wid, KEEP, KEEP)
    sub = EditState(order=state.order[max(0, pos - 6) : pos + 6], joins=dict(state.joins))
    out = render(session.context, sub, EditSettings(leveling=False))
    words = [w for i in sub.order for w in (session.by_id[i].text if i != wid else "zumo de naranja").split()]
    heard = check_spoken([AudioBuffer(samples=out.samples, sample_rate=SR)], [words], paths, "es")[0][1]
    assert patcher.char_error(" ".join(words), heard) < 0.1
    assert patch.details["watermark"] == "PerTh"
    assert watermark.detect(paths, patch.audio[0], SR) > 0.8 > watermark.detect(paths, buf.samples[0, : 10 * SR], SR)
    assert patch.details["similarity"] is None or patch.details["similarity"] > 0.5


@pytest.mark.real_models
def test_real_literal_transcription(tmp_path: Path) -> None:
    """Voz sintética de macOS (de nadie) que repite, se atasca y duda: queda escrito y marcado."""
    from engine.zenscript import disfluency
    from models import transcriber

    paths = _real_paths()
    if "es" not in transcriber.literal_languages(paths):
        pytest.skip("Transcripción literal no instalada.")
    text = ("Buenos días a todos. Hoy hemos hablado con, con varios profesores del centro. La verdad es que, bueno, que el "
            "proyecto, eh, que el proyecto tiene un objetivo muy claro. Muchas gracias y hasta la próxima.")
    buf = AudioBuffer(samples=_system_voice(tmp_path, text), sample_rate=SR)
    words, info = transcriber.transcribe(buf, paths, language="es")
    session = ZenScriptSession.from_transcription(buf.samples, SR, words, aligned=info["aligned"], language="es")
    spoken = disfluency.said(session.state.order, session.by_id)
    marks = disfluency.find(spoken, "es")
    written = " ".join(w.text for w in spoken).lower()
    assert "con, con" in written and "bueno" in written and "eh" in written
    counts = disfluency.count(marks, spoken)
    assert counts[disfluency.REPEAT] >= 2 and counts[disfluency.FILLER] >= 2
    fluent = "El tren llegó a la estación a las cinco de la tarde y los viajeros bajaron despacio con sus maletas."
    buf = AudioBuffer(samples=_system_voice(tmp_path, fluent), sample_rate=SR)
    words, _info = transcriber.transcribe(buf, paths, language="es")
    assert not disfluency.find(disfluency.said(range(len(words)), {i: ZWordLike(i, w) for i, w in enumerate(words)}), "es")


class ZWordLike:
    def __init__(self, i, w) -> None:  # noqa: ANN001
        self.id, self.text, self.start, self.end, self.drawn = i, w.text, w.start, w.end, w.drawn


@pytest.mark.real_models
def test_real_grammar_correction() -> None:
    from models import grammar

    paths = _real_paths()
    if not grammar.availability(paths, "es")[0]:
        pytest.skip("Corrector no instalado.")
    sys_path = str(Path(grammar.__file__).parent / "isolated_runners")
    import sys

    sys.path.insert(0, sys_path)
    import grammar_rules as rules

    def fix(language: str, *texts: str) -> list[str]:
        lists = [t.split() for t in texts]
        out = grammar.correct(paths, lists, language)
        return [" ".join(rules.apply(w, [rules.Edit(e["start"], e["end"], tuple(e["words"])) for e in edits]))
                for w, edits in zip(lists, out, strict=True)]

    assert fix("es", "Hoy hemos visitado la colegio nuevo.", "El directora nos ha recibido.", "Los niños estaba jugando.",
               "Había muchas personas en la sala.", "Pues nada, mañana seguimos.") == [
        "Hoy hemos visitado el colegio nuevo.", "La directora nos ha recibido.", "Los niños estaban jugando.",
        "Había muchas personas en la sala.", "Pues nada, mañana seguimos."]
    assert fix("en", "She have two cars.", "We went home early.") == ["She has two cars.", "We went home early."]
    assert fix("ca", "Els nens jugava al parc.", "Demà anirem a la platja.") == [
        "Els nens jugaven al parc.", "Demà anirem a la platja."]
