"""Paquete de ambientes de serie: catálogo coherente y reverberación híbrida con IR real."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from environments.acoustic_simulator import (
    HYBRID_CROSSOVER_S,
    build_algorithmic_room_ir,
    hybrid_room_ir,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


@pytest.mark.unit
def test_every_layer_points_to_a_documented_cc0_resource() -> None:
    resources = {r["id"]: r for r in _load("resources/manifests/ambience_manifest.json")["resources"]}
    envs = _load("presets/environments/builtin_environments.json")["environments"]
    layers = [layer for env in envs for layer in env.get("default_layers", [])]
    assert layers
    for layer in layers:
        res = resources.get(layer["resource_id"])
        assert res is not None, f"capa sin recurso: {layer['layer_id']}"
    for res in resources.values():
        assert res["license"] == "CC0-1.0"
        assert res["source_url"].startswith("https://freesound.org/s/")
        assert len(res["sha256"]) == 64
        assert res["filename"].endswith(".flac")


@pytest.mark.unit
def test_impulse_responses_match_their_environment() -> None:
    env_ids = {e["environment_id"] for e in _load("presets/environments/builtin_environments.json")["environments"]}
    irs = _load("resources/manifests/ir_manifest.json")["impulse_responses"]
    assert irs
    for ir in irs:
        assert ir["license"] == "CC0-1.0"
        assert ir["environment_id"] in env_ids
        # El motor elige la IR de un ambiente por el sufijo del identificador.
        assert ir["id"].endswith(ir["environment_id"])


def _fake_real_ir(sr: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(int(0.6 * sr)) / sr
    ir = rng.standard_normal((2, t.size)).astype(np.float32) * np.exp(-t / 0.05).astype(np.float32)
    ir[:, 0] = 1.0
    return ir


@pytest.mark.unit
def test_hybrid_ir_uses_real_early_reflections_without_direct_sound() -> None:
    sr = 48000
    real = _fake_real_ir(sr)
    alg = build_algorithmic_room_ir(sr, room_size=45.0, decay_s=1.2, damping=45.0).samples
    out = hybrid_room_ir(real, alg, sr)

    # El sonido directo lo aporta la señal seca: la IR híbrida empieza en silencio.
    assert np.max(np.abs(out[:, : int(0.002 * sr)])) < 1e-3 * np.max(np.abs(out))
    # Las primeras reflexiones vienen de la IR real, no de la algorítmica.
    early = slice(int(0.005 * sr), int((HYBRID_CROSSOVER_S - 0.03) * sr))
    corr_real = abs(np.corrcoef(out[0, early], real[0, early])[0, 1])
    corr_alg = abs(np.corrcoef(out[0, early], alg[0, early])[0, 1])
    assert corr_real > 0.5 > corr_alg
    # Misma energía que la simulación algorítmica: el nivel de reverberación no salta.
    assert np.isclose(np.sum(out.astype(np.float64) ** 2), np.sum(alg.astype(np.float64) ** 2), rtol=1e-3)


@pytest.mark.unit
def test_decay_control_still_changes_the_tail_with_a_real_ir() -> None:
    sr = 48000
    real = _fake_real_ir(sr)
    short = hybrid_room_ir(real, build_algorithmic_room_ir(sr, decay_s=0.6).samples, sr)
    long = hybrid_room_ir(real, build_algorithmic_room_ir(sr, decay_s=2.5).samples, sr)
    tail = int(0.5 * sr)

    def tail_share(ir: np.ndarray) -> float:
        e = np.sum(ir.astype(np.float64) ** 2, axis=0)
        return float(e[tail:].sum() / e.sum())

    assert tail_share(long) > 2 * tail_share(short)
