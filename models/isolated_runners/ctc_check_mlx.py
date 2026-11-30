"""Comprobador de pronunciación en Apple Silicon (MLX), para el runtime ``voice-mlx-python``.

Usa los mismos pesos que el alineador de la app (wav2vec2 XLS-R CTC, Apache-2.0,
``models_data/aligner_<idioma>``), con las capas lineales en 8 bits: ~0,35 GB en lugar de
1,3 GB, en la GPU y dentro del mismo proceso que genera la voz. Así cada versión se
comprueba nada más generarse, sin cargar otro motor.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
FRAME_S = 0.02


def load(weights_dir: Path) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_audio.stt.models.mms.mms import Model
    from mlx_audio.stt.models.wav2vec.wav2vec import ModelConfig

    weights_dir = Path(weights_dir)
    config = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    model = Model(ModelConfig.from_dict(config))
    weights = model.sanitize(dict(mx.load(str(weights_dir / "model.safetensors"))))
    expected = {k for k, _ in _flatten(model.parameters())}
    model.load_weights([(k, v) for k, v in weights.items() if k in expected], strict=True)
    nn.quantize(model, group_size=64, bits=8, class_predicate=_quantizable)
    model.eval()
    mx.eval(model.parameters())
    vocab = json.loads((weights_dir / "vocab.json").read_text(encoding="utf-8"))
    blank = vocab.get("<pad>", int(config.get("pad_token_id") or 0))
    return {"model": model, "vocab": vocab, "blank": blank, "text": {i: t for t, i in vocab.items()}}


def _flatten(tree: Any) -> list[tuple[str, Any]]:
    from mlx.utils import tree_flatten

    return tree_flatten(tree)


def _quantizable(path: str, module: Any) -> bool:
    import mlx.nn as nn

    return isinstance(module, nn.Linear) and module.weight.shape[-1] % 64 == 0 and "lm_head" not in path


def emissions(bundle: dict[str, Any], mono16: np.ndarray) -> np.ndarray:
    """Log-probabilidades (tramas de 20 ms, vocabulario)."""
    import mlx.core as mx

    x = np.asarray(mono16, dtype=np.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    logits = bundle["model"](mx.array(x)[None, :])[0].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(logp)
    return np.array(logp)


def tokens_of(text: str, vocab: dict[str, int]) -> list[int]:
    out = []
    for ch in unicodedata.normalize("NFC", text.lower()):
        if ch in vocab:
            out.append(vocab[ch])
        elif ch == "’" and "'" in vocab:
            out.append(vocab["'"])
    return out


def forced_align(logp: np.ndarray, targets: list[int], blank: int) -> list[tuple[int, int, float]] | None:
    """Viterbi CTC: (trama inicial, final exclusiva, probabilidad media) de cada símbolo."""
    frames, n = logp.shape[0], len(targets)
    if n == 0 or frames < n:
        return None
    labels = np.full(2 * n + 1, blank)
    labels[1::2] = targets
    s = labels.shape[0]
    score = np.full(s, -np.inf)
    score[0], score[1] = logp[0, labels[0]], logp[0, labels[1]]
    back = np.zeros((frames, s), dtype=np.int8)
    can_skip = np.zeros(s, dtype=bool)  # saltar el blanco entre dos símbolos distintos
    can_skip[3::2] = labels[3::2] != labels[1:-2:2]
    for t in range(1, frames):
        prev1 = np.r_[-np.inf, score[:-1]]
        prev2 = np.where(can_skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)
        options = np.stack([score, prev1, prev2])
        pick = np.argmax(options, axis=0)
        score = options[pick, np.arange(s)] + logp[t, labels]
        back[t] = pick
    state = s - 1 if score[s - 1] >= score[s - 2] else s - 2
    if not np.isfinite(score[state]):
        return None
    path = np.zeros(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    out = []
    for k in range(n):
        idx = np.flatnonzero(path == 2 * k + 1)
        if idx.size == 0:
            return None
        out.append((int(idx[0]), int(idx[-1]) + 1, float(np.mean(np.exp(logp[idx, targets[k]])))))
    return out


def check(bundle: dict[str, Any], mono16: np.ndarray, words: list[str]) -> tuple[list[dict[str, float] | None], str]:
    """Alinea ``words`` en el audio. Devuelve tiempos y confianza por palabra, y lo que se oye."""
    vocab, blank = bundle["vocab"], bundle["blank"]
    sep = vocab.get("|")
    out: list[dict[str, float] | None] = [None] * len(words)
    if mono16.shape[0] < int(0.1 * SR):
        return out, ""
    logp = emissions(bundle, mono16)
    best = logp.argmax(axis=1)
    keep = np.r_[True, best[1:] != best[:-1]] & (best != blank)
    heard = "".join(bundle["text"].get(int(i), "") for i in best[keep]).replace("|", " ").strip()
    targets: list[int] = []
    owner: list[int] = []
    for k, word in enumerate(words):
        toks = tokens_of(word, vocab)
        if not toks:
            continue
        if targets and sep is not None:
            targets.append(sep)
            owner.append(-1)
        targets += toks
        owner += [k] * len(toks)
    spans = forced_align(logp, targets, blank)
    if spans is None:
        return out, heard
    ratio = (mono16.shape[0] / SR) / logp.shape[0]
    grouped: dict[int, list[tuple[int, int, float]]] = {}
    for span, k in zip(spans, owner, strict=True):
        if k >= 0:
            grouped.setdefault(k, []).append(span)
    for k, parts in grouped.items():
        out[k] = {"start": round(parts[0][0] * ratio, 4), "end": round(parts[-1][1] * ratio, 4),
                  "score": round(float(np.mean([p[2] for p in parts])), 4)}
    return out, heard


# --------------------------------------------------------------------------- límites limpios

TRIM_STEP_S = 0.02
TRIM_MAX_S = 0.20
TRIM_MARGIN_S = 0.05


def best_trim(bundle: dict[str, Any], mono16: np.ndarray, words: list[str], *, side: str) -> float:
    """Cuántos segundos quitar del borde para que no quede rastro de la palabra vecina.

    ``side="end"``: el borde es el final (lo anterior al cambio); ``"start"``: el principio (lo que
    sigue). Se oye el tramo con varios recortes. Si tal cual ya se entiende igual de bien, no se
    quita nada; si hay resto, se corta con margen dentro del tramo limpio: justo en su borde aún
    queda un hilo de la vecina que el modelo continúa («echa es…» por «echa | estatua»).
    """
    import edge_search

    expected = " ".join(words)
    if not edge_search.letters(expected) or mono16.shape[0] < int(0.4 * SR):
        return 0.0
    pad = np.zeros(int(0.2 * SR), dtype=np.float32)
    steps, clips = [], []
    for k in range(int(round(TRIM_MAX_S / TRIM_STEP_S)) + 1):
        n = int(k * TRIM_STEP_S * SR)
        if mono16.shape[0] - n < int(0.3 * SR):
            break
        x = mono16[: mono16.shape[0] - n] if side == "end" else mono16[n:]
        clips.append(np.concatenate([x, pad]) if side == "end" else np.concatenate([pad, x]))
        steps.append(k * TRIM_STEP_S)
    costs = [edge_search.edge_distance(expected, h, side) for h in hear(bundle, clips)]
    return trim_from(steps, costs)


def trim_from(steps: list[float], costs: list[int]) -> float:
    """Recorte elegido: el principio del tramo limpio más largo, más un margen si da para ello."""
    best = min(costs)
    if costs[0] == best:
        return 0.0
    runs: list[list[int]] = []
    for k, c in enumerate(costs):
        if c != best:
            continue
        if runs and runs[-1][1] == k - 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    first, last = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    return float(round(steps[first] + min(TRIM_MARGIN_S, 0.5 * (steps[last] - steps[first])), 3))


# --------------------------------------------------------------------------- varios a la vez


def hear(bundle: dict[str, Any], clips: list[np.ndarray], batch: int = 6) -> list[str]:
    """Lo que se oye en cada fragmento (en lotes: es mucho más rápido que de uno en uno)."""
    import mlx.core as mx

    out: list[str] = []
    for k in range(0, len(clips), batch):
        part = [np.asarray(c, dtype=np.float32) for c in clips[k : k + batch]]
        size = max(c.shape[0] for c in part)
        x = np.zeros((len(part), size), dtype=np.float32)
        for row, c in zip(x, part, strict=True):
            row[: c.shape[0]] = (c - c.mean()) / (c.std() + 1e-7)
        logits = bundle["model"](mx.array(x)).astype(mx.float32)
        best = np.array(mx.argmax(logits, axis=-1))
        for row in best:
            keep = np.r_[True, row[1:] != row[:-1]] & (row != bundle["blank"])
            out.append("".join(bundle["text"].get(int(i), "") for i in row[keep]).replace("|", " ").strip())
    mx.clear_cache()
    return out
