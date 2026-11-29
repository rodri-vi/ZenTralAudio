"""Carpeta mágica: detección estable, registro persistente y procesamiento automático."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine.batch.magic_folder import (
    LEDGER_NAME,
    FolderScanner,
    ProcessedLedger,
    file_key,
    output_path_for,
    process_file,
)


def _write_voice(path: Path, seconds: float = 2.0, sr: int = 48000) -> None:
    t = np.arange(int(seconds * sr)) / sr
    x = 0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 1.3 * t) > 0)
    x += np.random.default_rng(0).standard_normal(t.size) * 0.005
    sf.write(path, np.stack([x, x], 1).astype(np.float32), sr, subtype="PCM_16")


@pytest.mark.unit
def test_scanner_waits_until_file_is_stable_and_skips_processed(tmp_path: Path) -> None:
    inbox, out = tmp_path / "entrada", tmp_path / "salida"
    inbox.mkdir()
    ledger = ProcessedLedger(out)
    scanner = FolderScanner(inbox, ledger)
    audio = inbox / "voz.wav"
    _write_voice(audio)
    (inbox / "notas.txt").write_text("no es audio")
    (inbox / ".oculto.wav").write_bytes(b"")

    assert scanner.scan() == []  # primera vez: aún podría estar copiándose
    assert scanner.scan() == [audio]  # sin cambios entre sondeos => estable

    with audio.open("ab") as handle:  # sigue creciendo => no está listo
        handle.write(b"\0" * 100)
    assert scanner.scan() == []

    ledger.add(file_key(audio), {"output": "x"})
    assert scanner.scan() == []
    # El registro sobrevive a un reinicio de la app.
    assert file_key(audio) in ProcessedLedger(out)
    assert (out / LEDGER_NAME).is_file()


@pytest.mark.unit
def test_output_names_never_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "entrevista.mp3"
    first = output_path_for(src, tmp_path, "wav")
    assert first.name == "entrevista_zentral.wav"
    first.write_bytes(b"x")
    assert output_path_for(src, tmp_path, "wav").name == "entrevista_zentral_2.wav"


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["auto", "current"])
def test_process_file_writes_result_in_both_modes(tmp_path: Path, portable_paths, default_settings, mode: str) -> None:
    src = tmp_path / "voz.wav"
    _write_voice(src)
    state = {
        "model_id": "deepfilternet3",
        "preset_id": "natural_voice",
        "intensity": 100,
        "advanced_params": {"comp_enabled": False, "loudnorm_enabled": True, "loudnorm_target": -16.0},
        "environment": {"enabled": False},
    }
    picked: list[str] = []
    result = process_file(
        src,
        tmp_path / "salida",
        mode=mode,
        export_format="flac",
        paths=portable_paths,
        settings=default_settings,
        current_state=state,
        pick_model=lambda m: picked.append(m) or "deepfilternet3",
    )
    assert result.output.is_file() and result.output.suffix == ".flac"
    data, sr = sf.read(result.output)
    assert abs(data.shape[0] / sr - 2.0) < 0.05
    if mode == "auto":
        assert picked, "el modo automático usa la recomendación del diagnóstico"
    else:
        assert not picked and result.preset_id == "natural_voice"


@pytest.mark.unit
def test_controller_processes_dropped_file_end_to_end(tmp_path: Path, portable_paths, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from app.magic_folder import MagicFolderController
    from core.configuration import ConfigManager
    from core.job_manager import JobManager

    app = QApplication.instance() or QApplication([])
    inbox, out = tmp_path / "entrada", tmp_path / "salida"
    inbox.mkdir()
    cfg = ConfigManager(portable_paths.config_dir)
    cfg.load()
    s = cfg.settings
    s.magic_enabled, s.magic_input_dir, s.magic_output_dir = True, str(inbox), str(out)
    s.magic_mode, s.magic_format = "auto", "wav"
    jm = JobManager(max_workers=1)
    ctrl = MagicFolderController(
        paths=portable_paths, config_manager=cfg, job_manager=jm,
        current_state=lambda: {}, pick_model=lambda m: "deepfilternet3",
    )
    assert ctrl.active
    _write_voice(inbox / "llamada.wav")
    deadline = time.time() + 60
    while time.time() < deadline and not any(line.startswith("✓") for line in ctrl.history):
        ctrl.poll()
        app.processEvents()
        time.sleep(0.1)
    assert (out / "llamada_zentral.wav").is_file()
    assert any(line.startswith("✓ llamada.wav") for line in ctrl.history)
    # Reiniciar no vuelve a procesarlo.
    ctrl.reconfigure()
    for _ in range(3):
        ctrl.poll()
        app.processEvents()
    assert ctrl.pending == 0 and len(list(out.glob("*.wav"))) == 1
    ctrl.shutdown()
    jm.shutdown(wait=True)
