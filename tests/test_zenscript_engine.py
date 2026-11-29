"""Motor de Zen Script con señales sintéticas de límites conocidos.

Cada «palabra» es una vocal armónica con envolvente (y, si se pide, una
fricativa de ruido al principio) sobre un ruido de sala constante. Los tiempos
que recibe el motor imitan los errores medidos en la transcripción real:
inicios adelantados que se comen la pausa anterior y finales recortados.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from engine.zenscript.analysis import compute_features
from engine.zenscript.model import EditMode, JoinSetting, PauseMode
from engine.zenscript.operations import (
    delete,
    duplicate,
    join_at,
    move,
    remove_fillers,
    restore,
    set_pause,
    split_after,
)
from engine.zenscript.session import ZenScriptSession

SR = 48000


@dataclass
class Raw:
    text: str
    start: float
    end: float
    probability: float = 0.9


def _word(rng: np.random.Generator, dur: float, f0: float, level: float, fricative: float = 0.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    voiced = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6)) / h for h in range(1, 8))
    env = np.minimum(1.0, np.minimum(t / 0.015, (dur - t) / 0.03)).clip(0, 1)
    sig = voiced * env * level
    if fricative > 0:
        k = int(fricative * SR)
        noise = rng.standard_normal(k) * level * 0.35
        noise *= np.minimum(1.0, np.arange(k) / (0.005 * SR))
        sig = np.concatenate([noise, sig])
    return sig.astype(np.float32)


def make_speech(spec: list[tuple[str, float, float, float, float]], *, noise_db: float = -60.0,
                stereo: bool = False, seed: int = 1) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """spec: (texto, pausa_antes_s, duración_s, nivel, fricativa_s). Devuelve audio y verdad (texto, ini, fin)."""
    rng = np.random.default_rng(seed)
    parts, truth, t = [], [], 0.0
    for i, (text, gap, dur, level, fric) in enumerate(spec):
        if gap > 0:
            parts.append(np.zeros(int(gap * SR), dtype=np.float32))
            t += int(gap * SR) / SR
        w = _word(rng, dur, 110 + 20 * (i % 5), level, fric)
        truth.append((text, t, t + w.shape[0] / SR))
        parts.append(w)
        t += w.shape[0] / SR
    parts.append(np.zeros(int(0.5 * SR), dtype=np.float32))
    x = np.concatenate(parts)
    x = x + rng.standard_normal(x.shape[0]).astype(np.float32) * 10 ** (noise_db / 20)
    x = np.stack([x, x * 0.9]) if stereo else x[None, :]
    return x.astype(np.float32), truth


def whisper_like(truth: list[tuple[str, float, float]]) -> list[Raw]:
    """Errores típicos: el inicio se adelanta hasta el fin anterior (se come la pausa) y el fin se recorta."""
    out = []
    for i, (text, s, e) in enumerate(truth):
        prev_end = truth[i - 1][2] if i else 0.0
        out.append(Raw(text, max(prev_end, s - 0.25), e - 0.08))
    return out


SPEECH = [
    ("Hola,", 0.4, 0.35, 0.3, 0.0),
    ("eh...", 0.35, 0.30, 0.25, 0.0),
    ("buenos", 0.45, 0.32, 0.3, 0.0),
    ("días.", 0.0, 0.40, 0.3, 0.06),
    ("Hoy", 0.6, 0.25, 0.3, 0.0),
    ("quería", 0.0, 0.40, 0.3, 0.0),
    ("hablaros", 0.0, 0.45, 0.3, 0.0),
    ("sobre", 0.4, 0.30, 0.3, 0.07),
    ("el", 0.0, 0.15, 0.3, 0.0),
    ("proyecto.", 0.0, 0.55, 0.3, 0.0),
]


def _session(spec=SPEECH, **kw) -> tuple[ZenScriptSession, list[tuple[str, float, float]]]:  # noqa: ANN001
    x, truth = make_speech(spec, **kw)
    return ZenScriptSession.from_transcription(x, SR, whisper_like(truth)), truth


def _energy(x: np.ndarray, a: float, b: float) -> float:
    seg = x[:, int(a * SR) : int(b * SR)]
    return float(10 * np.log10(np.mean(seg.astype(np.float64) ** 2) + 1e-12))


@pytest.mark.unit
def test_boundaries_next_to_pauses_are_refined_to_the_signal() -> None:
    session, truth = _session()
    errors = []
    for w, (_text, s, e) in zip(session.words, truth, strict=True):
        if w.pause_before and w.id > 0:
            errors.append(abs(w.start - s))
        if w.pause_after and w.id < len(truth) - 1:
            errors.append(abs(w.end - e))
    assert errors
    raw = whisper_like(truth)
    raw_err = [abs(r.start - s) for r, (_t, s, _e), sp in zip(raw, truth, SPEECH, strict=True) if sp[1] > 0]
    assert np.median(raw_err) > 0.15  # el punto de partida es tan malo como el real
    assert max(errors) < 0.03, errors  # y tras refinar queda por debajo de 30 ms


@pytest.mark.unit
def test_delete_filler_removes_it_and_keeps_neighbours_intact() -> None:
    session, truth = _session()
    out = session.render()
    full_dur = out.samples.shape[1] / SR
    state = delete(session.state, 1, 2)  # «eh...»
    session.apply("Borrar muletilla", state)
    res = session.render()
    times = {wid: (a, b) for wid, a, b in res.word_times}
    assert 1 not in times
    assert res.samples.shape[1] / SR < full_dur - 0.3
    # Las palabras vecinas conservan su energía completa (no se ha cortado ningún sonido suyo).
    for wid in (0, 2):
        a, b = times[wid]
        src_a, src_b = truth[wid][1], truth[wid][2]
        assert abs((b - a) - (src_b - src_a)) < 0.09
        assert _energy(res.samples, a + 0.02, b - 0.02) > -25
    # Pausa adaptada al ritmo del hablante tras «Hola,» (coma): ni pegada ni enorme.
    gap = times[2][0] - times[0][1]
    assert 0.15 < gap < 0.6
    assert not any(j.click for j in res.joins)


@pytest.mark.unit
def test_consonant_onset_survives_deleting_the_previous_word() -> None:
    session, truth = _session()
    # «sobre» empieza con fricativa (ruido de 70 ms, más débil que la vocal)
    pos = session.state.order.index(7)
    session.apply("Borrar", delete(session.state, pos - 1, pos))  # borra «hablaros»
    res = session.render()
    a, _b = {wid: (s, e) for wid, s, e in res.word_times}[7]
    fric = _energy(res.samples, a, a + 0.05)
    assert fric > -40, fric  # la fricativa sigue ahí (el ruido de sala está a -60 dB)


@pytest.mark.unit
def test_pause_modes() -> None:
    session, _ = _session()
    base = delete(session.state, 1, 2)

    def gap_for(setting: JoinSetting) -> float:
        session.apply("pausa", set_pause(base, 0, setting))
        t = {wid: (a, b) for wid, a, b in session.render().word_times}
        return t[2][0] - t[0][1]

    closed = gap_for(JoinSetting(PauseMode.CLOSE))
    custom = gap_for(JoinSetting(PauseMode.CUSTOM, 1.0))
    keep = gap_for(JoinSetting(PauseMode.KEEP))
    assert closed < 0.12
    assert abs(custom - 1.0) < 0.12
    assert keep > closed


@pytest.mark.unit
def test_room_tone_fills_long_pauses_without_digital_silence() -> None:
    session, _ = _session(noise_db=-50.0)
    session.apply("pausa", set_pause(session.state, 0, JoinSetting(PauseMode.CUSTOM, 2.0)))
    res = session.render()
    t = {wid: (a, b) for wid, a, b in res.word_times}
    mid0, mid1 = t[0][1] + 0.6, t[1][0] - 0.6
    level = _energy(res.samples, mid0, mid1)
    assert -54 < level < -46, level  # el ruido de sala continúa (-50 dB), sin silencio digital ni saltos


@pytest.mark.unit
def test_move_and_level_matching_between_fragments() -> None:
    spec = [(f"w{i}", 0.35, 0.35, 0.3 if i < 4 else 0.3 * 10 ** (-8 / 20), 0.0) for i in range(8)]
    session, _ = _session(spec)
    session.apply("Mover", move(session.state, 4, 8, 0))  # los 4 últimos (8 dB más bajos) delante
    assert session.state.order[:4] == [4, 5, 6, 7]
    session.settings.leveling = False
    raw = session.render()
    session.settings.leveling = True
    leveled = session.render()
    t_raw = {w: (a, b) for w, a, b in raw.word_times}
    t_lev = {w: (a, b) for w, a, b in leveled.word_times}
    jump_raw = _energy(raw.samples, *t_raw[0]) - _energy(raw.samples, *t_raw[7])
    jump_lev = _energy(leveled.samples, *t_lev[0]) - _energy(leveled.samples, *t_lev[7])
    assert jump_raw > 7
    assert abs(jump_lev) < 3.0, jump_lev
    assert np.max(np.abs(leveled.samples)) < 1.0


@pytest.mark.unit
def test_no_clicks_at_joins_mono_and_stereo() -> None:
    for stereo in (False, True):
        session, _ = _session(stereo=stereo)
        st = session.state
        for pos in (8, 5, 1):  # varios cortes, algunos dentro de habla continua
            st = delete(st, pos, pos + 1)
        session.apply("cortes", st)
        res = session.render()
        assert res.samples.shape[0] == (2 if stereo else 1)
        d = np.abs(np.diff(res.samples, axis=1))
        src_d = np.abs(np.diff(session.samples, axis=1))
        assert float(d.max()) <= float(src_d.max()) * 1.05  # ningún escalón más brusco que el propio audio
        for j in res.joins:  # y en cada unión, nada fuera de lo normal alrededor
            at = int(j.position_s * SR)
            local = d[:, max(0, at - 96) : at + 96].max()
            around = np.percentile(d[:, max(0, at - 4800) : at + 4800], 99.5)
            assert local <= around * 1.5 + 1e-3
        assert not any(j.click for j in res.joins)


@pytest.mark.unit
def test_continuous_speech_cut_is_flagged_for_review() -> None:
    session, _ = _session()
    pos = session.state.order.index(8)  # «el» entre «sobre» y «proyecto» sin pausas
    session.apply("Borrar", delete(session.state, pos, pos + 1))
    res = session.render()
    assert any(j.continuous_cut for j in res.joins)
    assert any("habla continua" in w for w in res.warnings)


@pytest.mark.unit
def test_edit_operations_undo_redo_and_restore() -> None:
    session, _ = _session()
    original = list(session.state.order)
    session.apply("dup", duplicate(session.state, 0, 1, 3))
    assert session.state.order[3] == 0
    session.apply("split", split_after(session.state, 5, JoinSetting(PauseMode.CUSTOM, 0.8)))
    session.apply("join", join_at(session.state, 5))
    session.apply("del", delete(session.state, 1, 3))
    assert session.history.undo() == "del"
    assert session.history.undo() == "join"
    assert session.history.redo() == "join"
    session.apply("restore", restore(delete(session.state, 1, 2), [session.state.order[1]]))
    while session.history.can_undo():
        session.history.undo()
    assert session.state.order == original
    new, n = remove_fillers(session.state, session.by_id, ["eh"])
    assert n == 1 and 1 not in new.order


@pytest.mark.unit
def test_transcript_correction_does_not_touch_audio() -> None:
    from engine.zenscript.operations import fix_text

    session, _ = _session()
    before = session.render().samples.copy()
    session.apply("Corregir", fix_text(session.state, 4, "Hoy,"))
    assert session.text_of(4) == "Hoy,"
    np.testing.assert_array_equal(session.render().samples, before)


@pytest.mark.unit
def test_project_save_and_reload(tmp_path) -> None:  # noqa: ANN001
    session, _ = _session()
    session.apply("del", delete(session.state, 1, 2))
    session.settings.mode = EditMode.PROFESSIONAL
    session.history.snapshot("v1")
    path = session.save(tmp_path / "p.zenscript.json")
    again = ZenScriptSession.load(path, session.samples, SR)
    assert again.state.order == session.state.order
    assert again.settings.mode == EditMode.PROFESSIONAL
    assert again.history.can_undo() and "v1" in again.history.snapshots
    np.testing.assert_allclose(again.render().samples, session.render().samples, atol=1e-6)
    with pytest.raises(ValueError):
        ZenScriptSession.load(path, session.samples[:, :-100], SR)


@pytest.mark.unit
def test_features_are_memory_bounded_for_long_audio() -> None:
    x = np.random.default_rng(0).standard_normal((1, SR * 120)).astype(np.float32) * 0.01
    feat = compute_features(x, SR)
    assert feat.frames == pytest.approx(120 / 0.005, rel=0.01)


@pytest.mark.unit
def test_aligned_times_drive_continuous_cuts() -> None:
    from engine.zenscript.analysis import compute_features, refine_boundaries

    x, truth = make_speech(SPEECH)
    feat = compute_features(x, SR)
    raw = whisper_like(truth)
    starts = np.array([r.start for r in raw])
    ends = np.array([r.end for r in raw])
    # «sobre el proyecto»: límites continuos. Con alineación (verdad ±10 ms) el corte cae en el límite real.
    aligned = [(s + 0.01, e - 0.01) for _t, s, e in truth]
    with_al = refine_boundaries(starts, ends, feat, x.shape[1] / SR, aligned)
    without = refine_boundaries(starts, ends, feat, x.shape[1] / SR)
    k = 8  # «el»
    err_al = abs(with_al[k].start - truth[k][1]) + abs(with_al[k].end - truth[k][2])
    err_no = abs(without[k].start - truth[k][1]) + abs(without[k].end - truth[k][2])
    assert err_al < 0.05
    assert err_al <= err_no


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "lang", "spoken"),
    [("3", "es", "tres"), ("300", "es", "trescientos"), (".000", "es", "mil"), ("1.500", "es", "mil quinientos"),
     ("21", "es", "veintiuno"), ("27", "ca", "vint i set"), ("42", "en", "forty two"), ("hola", "es", "hola")],
)
def test_numbers_are_spelled_for_alignment(text: str, lang: str, spoken: str) -> None:
    from engine.zenscript.numbers import spell_for_alignment

    assert spell_for_alignment(text, lang) == spoken
