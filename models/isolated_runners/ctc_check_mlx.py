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

TRIM_STEPS = (0.0, 0.03, 0.06, 0.09, 0.12, 0.16)


def _letters(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFC", text.lower()) if ch.isalnum())


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def best_trim(bundle: dict[str, Any], mono16: np.ndarray, words: list[str], *, side: str) -> float:
    """Cuántos segundos quitar del borde para que no quede rastro de la palabra vecina.

    ``side="end"``: el borde es el final (lo anterior al cambio); ``"start"``: el principio (lo que
    sigue). Se oye el tramo con varios recortes y gana el que mejor coincide con ``words``; a
    igualdad, el menor. Recortar de más se come letras propias y por eso empeora.
    """
    expected = _letters(" ".join(words))
    if not expected or mono16.shape[0] < int(0.4 * SR):
        return 0.0
    pad = np.zeros(int(0.2 * SR), dtype=np.float32)
    best: tuple[int, float] | None = None
    for step in TRIM_STEPS:
        n = int(step * SR)
        if mono16.shape[0] - n < int(0.3 * SR):
            break
        x = mono16[: mono16.shape[0] - n] if side == "end" else mono16[n:]
        x = np.concatenate([x, pad]) if side == "end" else np.concatenate([pad, x])
        logp = emissions(bundle, x)
        idx = logp.argmax(axis=1)
        keep = np.r_[True, idx[1:] != idx[:-1]] & (idx != bundle["blank"])
        heard = _letters("".join(bundle["text"].get(int(i), "") for i in idx[keep]).replace("|", " "))
        cost = _distance(expected, heard)
        if best is None or cost < best[0]:
            best = (cost, step)
        if cost == 0:
            break
    return best[1] if best is not None else 0.0
