"""Voice Profile: autorización obligatoria, selección de referencia, medidas y almacén."""

from __future__ import annotations

import os
import stat

import numpy as np
import pytest

from engine.voice.profile import ProfileStore, estimate_f0, select_reference_segments
from tests.test_zenscript_engine import SR, make_speech


def _long_speech(seconds_target: float = 40.0, level: float = 0.3) -> np.ndarray:
    spec = []
    t = 0.0
    i = 0
    while t < seconds_target:
        gap = 0.5 if i % 6 == 0 else 0.0
        spec.append((f"w{i}", gap, 0.3, level, 0.0))
        t += gap + 0.3
        i += 1
    x, _ = make_speech(spec, noise_db=-65.0)
    return x


def _create(store: ProfileStore, x: np.ndarray, **over):  # noqa: ANN003, ANN202
    args = {"name": "Mi voz", "speaker": "Ana", "confirmed_by": "Ana", "relationship": "self",
            "consent_given": True, "segments": [(x, SR, "prueba.wav")], "language": "es"}
    args.update(over)
    return store.create(**args)


@pytest.mark.unit
def test_profile_requires_explicit_authorization(tmp_path) -> None:  # noqa: ANN001
    store = ProfileStore(tmp_path / "voice_profiles")
    x = _long_speech()
    with pytest.raises(PermissionError):
        _create(store, x, consent_given=False)
    with pytest.raises(ValueError):
        _create(store, x, relationship="unknown")
    with pytest.raises(ValueError):
        _create(store, x, speaker=" ")
    with pytest.raises(ValueError):  # muy poca voz
        _create(store, x[:, : SR * 3])
    assert store.list() == []


@pytest.mark.unit
def test_create_list_rename_delete_and_private_files(tmp_path) -> None:  # noqa: ANN001
    store = ProfileStore(tmp_path / "voice_profiles")
    p = _create(store, _long_speech(), words=120, speech_seconds=36.0)
    assert p.consent.relationship == "self" and p.consent.confirmed_by == "Ana"
    assert 10 <= p.reference_seconds <= 45
    assert p.stats["words_per_second"] == pytest.approx(120 / 36, rel=0.01)
    assert 100 <= p.stats["f0_median_hz"] <= 200  # las «palabras» sintéticas están entre 110 y 190 Hz
    for path in store.clip_paths(p):
        assert path.is_file()
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(store.root / p.id).st_mode) == 0o700
    assert [q.id for q in store.list()] == [p.id]
    assert store.rename(p.id, "Voz de Ana").name == "Voz de Ana"
    store.delete(p.id)
    assert store.list() == []


@pytest.mark.unit
def test_reference_selection_prefers_clean_speech_and_skips_clipping() -> None:
    clean = _long_speech(25.0)
    loud = np.clip(_long_speech(15.0, level=1.5), -1.0, 1.0)  # saturado
    silence = np.zeros((1, SR * 3), dtype=np.float32)
    x = np.concatenate([loud, silence, clean], axis=1)
    segs = select_reference_segments(x, SR)
    assert segs
    start_clean = (loud.shape[1] + silence.shape[1]) / SR
    assert all(a >= start_clean - 0.2 for a, _b in segs)  # nada de la parte saturada
    assert sum(b - a for a, b in segs) >= 10


@pytest.mark.unit
def test_f0_estimate_on_a_pure_voiced_tone() -> None:
    t = np.arange(SR) / SR
    x = sum(np.sin(2 * np.pi * 140 * h * t) / h for h in range(1, 6))
    f0 = estimate_f0(x, SR)
    assert np.median(f0[f0 > 0]) == pytest.approx(140, rel=0.03)


@pytest.mark.unit
def test_project_remembers_the_profile(tmp_path) -> None:  # noqa: ANN001
    from engine.zenscript.session import ZenScriptSession
    from tests.test_zenscript_engine import SPEECH, whisper_like

    x, truth = make_speech(SPEECH)
    s = ZenScriptSession.from_transcription(x, SR, whisper_like(truth))
    s.voice_profile_id = "mi_voz-1234"
    path = s.save(tmp_path / "p.zenscript.json")
    assert ZenScriptSession.load(path, x, SR).voice_profile_id == "mi_voz-1234"


@pytest.mark.unit
def test_consent_form_blocks_until_confirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QDialogButtonBox

    from app.dialogs.voice_profiles_dialog import ConsentForm

    app = QApplication.instance() or QApplication([])
    form = ConsentForm("Mi voz")
    ok = form.buttons.button(QDialogButtonBox.StandardButton.Ok)
    form.speaker.setText("Ana")
    form.mine.setChecked(True)
    assert not ok.isEnabled()  # falta la confirmación expresa
    form.consent.setChecked(True)
    assert ok.isEnabled()
    assert form.values()["relationship"] == "self" and form.values()["confirmed_by"] == "Ana"
    form.close()
    _ = app
