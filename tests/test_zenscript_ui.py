"""Zen Script en la ventana real: transcripción inyectada, edición, render, deshacer y proyecto."""

from __future__ import annotations

import time

import pytest

from core.configuration import ConfigManager
from core.job_manager import JobManager
from core.paths import AppPaths


def _wait(app, cond, timeout=20.0):  # noqa: ANN001, ANN202
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.integration
def test_zen_script_edit_flow_in_main_window(portable_paths: AppPaths, monkeypatch: pytest.MonkeyPatch,
                                            tmp_path) -> None:  # noqa: ANN001
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from engine.audio_io import write_audio
    from engine.audio_types import AudioBuffer
    from engine.zenscript.session import ZenScriptSession, file_fingerprint
    from tests.test_zenscript_engine import SPEECH, SR, make_speech, whisper_like

    app = QApplication.instance() or QApplication([])
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    jm = JobManager(max_workers=2)
    win = MainWindow(paths=portable_paths, config_manager=cfg, job_manager=jm)
    try:
        x, truth = make_speech(SPEECH)
        wav = tmp_path / "voz.wav"
        write_audio(AudioBuffer(samples=x, sample_rate=SR), wav, export_format="wav", bit_depth=24,
                    paths=portable_paths)
        ctrl = win.controller
        ctrl.load_audio_file(str(wav))
        zs = ctrl.zen_script
        assert _wait(app, lambda: zs._source_samples is not None)  # noqa: SLF001
        samples = zs._source_samples  # noqa: SLF001
        session = ZenScriptSession.from_transcription(samples, SR, whisper_like(truth),
                                                      source_path=str(wav), fingerprint=file_fingerprint(wav))
        zs._sig_session.emit(session, "listo")  # noqa: SLF001  (sustituye a la transcripción real)
        assert _wait(app, lambda: zs.session is session)
        tab = win.zen_script_tab
        assert len(tab._tokens) == len(SPEECH)  # noqa: SLF001

        tab.delete_requested.emit(1, 2)  # «eh...»
        assert _wait(app, lambda: zs._result is not None and 1 not in zs.session.state.order)  # noqa: SLF001
        assert _wait(app, lambda: "(editado)" in str(ctrl._source_meta.get("filename")))  # noqa: SLF001
        with ctrl._pb_lock:  # noqa: SLF001
            loaded = ctrl._playback.samples_original.shape[1]  # noqa: SLF001
        assert loaded == zs._result.samples.shape[1] < samples.shape[1]  # noqa: SLF001
        deleted = [t for t in tab._tokens if t.position is None]  # noqa: SLF001
        assert [t.word_id for t in deleted] == [1]

        # Nada se guarda solo: solo hay copia de seguridad por si el programa se cierra de golpe.
        assert _wait(app, lambda: (win.project.backup_dir / "project.json").is_file())
        assert win.project.has_changes() and not list(portable_paths.projects_dir.glob("*.zenscript.json"))

        tab.undo_requested.emit()
        assert _wait(app, lambda: zs.session.state.order == list(range(len(SPEECH))))
        tab.redo_requested.emit()
        assert _wait(app, lambda: 1 not in zs.session.state.order)

        # Perfil de voz desde el audio cargado: sin el medidor de voces instalado se informa y no se bloquea nada.
        zs.voice.start_profile({"name": "Mi voz", "speaker": "Ana", "confirmed_by": "Ana",
                                "relationship": "self", "consent_given": True})
        assert _wait(app, lambda: not zs.voice._creating)  # noqa: SLF001
        assert "medidor de voces" in tab._voice_status.text()  # noqa: SLF001
        zs._use_profile("perfil-inexistente")  # noqa: SLF001
        assert zs.session.voice_profile_id == "perfil-inexistente"
        assert tab._profile_btn.text() == "Perfil de voz: ninguno"  # noqa: SLF001  (no existe: no se muestra)

        # Voice Patch: una corrección «regrabada» sustituye a «el» y se integra en el audio.
        import numpy as np

        pos = zs.session.state.order.index(8)
        t = np.arange(int(0.3 * 48000)) / 48000
        rec = (0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
        zs.apply_patch({"kind": "recorded", "audio": np.pad(rec, (4800, 4800)), "sr": 48000, "synthetic": False,
                        "text": "del"}, pos, pos + 1)
        assert _wait(app, lambda: any(w >= 1_000_000 for w in zs.session.state.order))
        patch_ids = [w for w in zs.session.state.order if w >= 1_000_000]
        assert len(patch_ids) == 1 and 8 not in zs.session.state.order
        assert _wait(app, lambda: zs._result is not None  # noqa: SLF001
                     and any(w == patch_ids[0] for w, _a, _b in zs._result.word_times))  # noqa: SLF001
        assert any(t.patch == "recorded" for t in tab._tokens)  # noqa: SLF001
        assert not zs.session.is_synthetic(patch_ids[0])
        tab.undo_requested.emit()
        assert _wait(app, lambda: 8 in zs.session.state.order)

        # Comparar: el original vuelve a sonar sin perder la edición.
        tab.compare_toggled.emit(True)
        assert _wait(app, lambda: ctrl._playback.samples_original is samples)  # noqa: SLF001
        tab.compare_toggled.emit(False)
        assert 1 not in zs.session.state.order
    finally:
        win.close()
        jm.shutdown()
