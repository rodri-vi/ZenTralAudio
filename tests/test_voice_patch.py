"""Voice Patch: integración acústica, sustitución no destructiva, reutilización y generación real."""

from __future__ import annotations

import os

import numpy as np
import pytest

from engine.voice.patch import find_reuse_candidates, integrate
from engine.zenscript.model import JoinSetting, PauseMode
from engine.zenscript.operations import replace
from engine.zenscript.session import ZenScriptSession
from tests.test_zenscript_engine import SPEECH, SR, _energy, make_speech, whisper_like


def _session(noise_db: float = -50.0) -> ZenScriptSession:
    x, truth = make_speech(SPEECH, noise_db=noise_db)
    return ZenScriptSession.from_transcription(x, SR, whisper_like(truth))


def _tone(seconds: float, level: float, f0: float = 150.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6)) * level
    env = np.minimum(1.0, np.minimum(t / 0.02, (seconds - t) / 0.03)).clip(0, 1)
    return (x * env)[None, :].astype(np.float32)


@pytest.mark.unit
def test_integration_matches_level_and_adds_room_tone() -> None:
    s = _session(noise_db=-50.0)
    ctx = s.samples[:, : int(4 * SR)]
    clean_quiet = np.pad(_tone(0.4, 0.06), ((0, 0), (int(0.2 * SR), int(0.2 * SR))))  # más bajo y sin ruido
    out, rep = integrate(clean_quiet, ctx, SR, kind="generated", room_tone=s.context.room_tone)
    assert rep.gain_db > 6
    assert rep.noise_added_db is not None  # ya no suena «demasiado limpio»
    from engine.voice.patch import _speech_level_db

    assert abs(_speech_level_db(out, SR) - _speech_level_db(ctx, SR)) < 2.0
    assert np.max(np.abs(out)) <= 0.98
    # Un fragmento reutilizado de la propia grabación no recibe timbre, sala ni ruido extra.
    _, rep2 = integrate(s.samples[:, int(1.1 * SR):int(1.4 * SR)], ctx, SR, kind="reused",
                        room_tone=s.context.room_tone)
    assert not rep2.tonal_match and rep2.room_added is None and rep2.noise_added_db is None


@pytest.mark.unit
def test_replace_is_non_destructive_renders_and_persists(tmp_path) -> None:  # noqa: ANN001
    s = _session()
    original = s.render().samples.copy()
    patch_audio, _ = integrate(np.pad(_tone(0.3, 0.2), ((0, 0), (2400, 2400))), s.samples[:, : 4 * SR], SR,
                               kind="generated", room_tone=s.context.room_tone)
    wid = s.add_patch(patch_audio, "del", kind="generated", synthetic=True, profile_id="perfil-1")
    pos = s.state.order.index(8)  # «el» → «del»
    s.apply("Corrección generada", replace(s.state, pos, pos + 1, wid, JoinSetting(PauseMode.CLOSE),
                                           JoinSetting(PauseMode.CLOSE)))
    res = s.render()
    times = {w: (a, b) for w, a, b in res.word_times}
    assert wid in times and 8 not in times
    a, b = times[wid]
    assert _energy(res.samples, a, b) > -30  # el fragmento suena en su sitio
    assert times[7][1] <= a + 0.02 and b <= times[9][0] + 0.02  # entre «sobre» y «proyecto»
    assert s.is_synthetic(wid)
    path = s.save(tmp_path / "p.zenscript.json")
    again = ZenScriptSession.load(path, s.samples, SR)
    assert again.patch_meta[wid]["synthetic"] and again.patch_meta[wid]["profile_id"] == "perfil-1"
    np.testing.assert_allclose(again.render().samples, res.samples, atol=1e-6)
    s.history.undo()
    np.testing.assert_allclose(s.render().samples, original, atol=1e-6)  # el original sigue intacto


@pytest.mark.unit
def test_reuse_finds_the_same_word_elsewhere() -> None:
    s = _session()
    words = s.words
    cands = find_reuse_candidates(words, "de", exclude=set(), context_level_db=None, features=None,
                                  sentence_final=False)
    assert cands == []  # «de» no está en el texto sintético
    target = words[2].text  # «buenos»
    found = find_reuse_candidates(words, target, exclude={2}, context_level_db=None, features=None,
                                  sentence_final=False)
    assert found == []  # solo aparece una vez y está excluida
    found = find_reuse_candidates(words, target, exclude=set(), context_level_db=-20.0,
                                  features=s.context.features, sentence_final=False)
    assert found and found[0].word_ids == (2,)


@pytest.mark.unit
def test_replace_dialog_hands_over_the_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.dialogs.replace_dialog import ReplaceDialog

    app = QApplication.instance() or QApplication([])
    played = []
    dlg = ReplaceDialog(original_text="de el", language="es", profile_name=None,
                        generation_status=(True, "ok"), play=lambda a, sr: played.append(sr))
    assert not dlg.replace_btn.isEnabled()  # sin perfil no se puede generar…
    assert not dlg.create_btn.isHidden()  # …pero se ofrece crearlo
    got = []
    dlg.accepted_patch.connect(got.append)
    dlg.set_method("record")
    dlg.set_text("del")
    dlg.set_candidate({"kind": "recorded", "audio": np.zeros(4800, np.float32), "sr": 48000, "synthetic": False},
                      "Candidato: tu grabación")
    dlg.listen_btn.click()
    dlg.use_btn.click()
    assert played == [48000] and got[0]["text"] == "del" and got[0]["kind"] == "recorded"
    _ = app


@pytest.mark.real_models
def test_real_generation_in_context_is_cut_by_alignment() -> None:
    """Chatterbox + alineador reales. Referencia: la voz incorporada del modelo (no es de nadie)."""
    from core.paths import AppPaths
    from models.aligner import availability as align_ok
    from models.voice_generator import availability, generate_correction

    os.environ.setdefault("ZENTRALAUDIO_MACOS_USER_DIRS", "1")
    paths = AppPaths.detect(frozen=False)
    if not (availability(paths, "es")[0] and align_ok(paths, "es")[0]):
        pytest.skip("Generador de voz o alineador no instalados.")
    from pathlib import Path

    import soundfile as sf

    from models.isolated_runners.subprocess_runner import (
        run_in_isolated_subprocess,
        shared_runtime_python,
    )
    from models.voice_generator import RUNTIME, weights_dir

    # Referencia generada con la voz incorporada (conds.pt): sin perfil de una persona real.
    worker = Path("models/isolated_runners/worker_entry.py").resolve()
    from engine.audio_types import AudioBuffer

    ref_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "zentral_voice_ref.wav"
    if not ref_dir.is_file():
        silence = AudioBuffer(samples=np.zeros((1, 24000), np.float32), sample_rate=24000)
        out = run_in_isolated_subprocess(shared_runtime_python(paths.data_root, RUNTIME), worker, silence,
                                         "voice_generate", weights_dir(paths), "cpu",
                                         {"text": "Esta es una voz de referencia de prueba para el perfil.",
                                          "language": "es", "seed": 0}, timeout_seconds=600)
        sf.write(str(ref_dir), out.samples.T, out.sample_rate)
    g = generate_correction(paths, clip_paths=[ref_dir], language="es", new_text="del",
                            before_words=["entregar", "el", "documento"], after_words=["proyecto", "antes"])
    dur = g.audio.shape[0] / g.sample_rate
    assert g.cut_by_alignment and 0.08 < dur < 0.8
