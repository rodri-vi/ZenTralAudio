"""Generación de voz con VoxCPM2 en Apple Silicon (MLX), para el runtime ``voice-mlx-python``.

Se ejecuta solo dentro del worker aislado. El modelo (pesos 8-bit, Apache-2.0) lo carga
``mlx-audio`` (MIT); aquí está el bucle de generación propio, que aporta lo que la
corrección de palabras necesita y la biblioteca no da:

- **Referencia + continuación a la vez**: la referencia fija el timbre (perfil de voz) y
  el audio original anterior al cambio fija la entonación, el ritmo y la sala.
- **Varias versiones en un solo lote**: comparten el paso por el contexto y la lectura de
  los pesos, así que N versiones cuestan mucho menos que N generaciones sueltas.
- **Semilla por versión**: una versión se puede repetir exactamente.
- **Duración acotada** al texto: si el modelo no para solo, no se alarga sin fin.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

ENCODE_SR = 16000
# El códec es causal: con este contexto a la izquierda, procesar por trozos da lo mismo que
# hacerlo de una vez, y la memoria no crece con la duración (de una vez, 11 s piden > 2 GB).
ENCODE_CONTEXT = 8  # fragmentos (1,28 s); el campo receptivo del codificador es de ~0,65 s
DECODE_CONTEXT = 8  # ídem para el decodificador (~0,75 s); también «calienta» la continuación
CODEC_CHUNK = 16  # fragmentos por trozo (2,56 s)
TAKE_CONTEXT = 3  # contexto al decodificar cada versión (solo para comprobarla; el empalme usa más)
MEMORY_LIMIT_BYTES = int(5.0e9)
CACHE_LIMIT_BYTES = int(128e6)
# Mientras se genera, el modelo se fija en RAM: si macOS lo comprime a mitad, todo va 2–3 veces más lento.
WIRED_LIMIT_BYTES = int(4.2e9)


_REFERENCES: dict[str, Any] = {}  # última referencia codificada (es la misma en todo un perfil)


def load(weights_dir: Path) -> Any:
    """Carga el modelo en ~2,6 GB (los pesos publicados piden 3,2).

    El códec pasa a media precisión y el difusor y el codificador de audio a 8 bits. Medido: los
    latentes cambian un 5–15 % respecto al original, frente a más de un 100 % entre dos semillas.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from mlx_audio.tts.utils import load_model

    _REFERENCES.clear()
    _CHECKER.update({"key": None, "bundle": None})
    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    mx.set_cache_limit(CACHE_LIMIT_BYTES)
    model = load_model(Path(weights_dir))

    def half(x: Any) -> Any:
        return x.astype(mx.float16) if isinstance(x, mx.array) and x.dtype == mx.float32 else x

    def linear(_path: str, module: Any) -> bool:
        return isinstance(module, nn.Linear) and module.weight.shape[-1] % 64 == 0

    model.audio_vae.update(tree_map(half, model.audio_vae.parameters()))
    for part in (model.feat_decoder, model.feat_encoder):
        nn.quantize(part, group_size=64, bits=8, class_predicate=linear)
    model.compile_model()
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def patch_seconds(model: Any) -> float:
    return model.patch_size * model.audio_vae.chunk_size / ENCODE_SR


def _vae_encode(model: Any, x: Any) -> Any:
    """Codificador evaluado capa a capa: de una vez, MLX mantiene vivas todas las capas a la vez."""
    import mlx.core as mx

    enc = model.audio_vae.encoder
    x = enc.conv_in(x)
    for block in enc.blocks.layers:
        for res in (block.res1, block.res2, block.res3):
            x = res(x)
            mx.eval(x)
        x = block.conv(block.snake(x))
        mx.eval(x)
    return enc.fc_mu(x)


def _vae_decode(model: Any, z: Any) -> Any:
    import mlx.core as mx

    dec = model.audio_vae.decoder
    x = dec.conv_in(z)
    sr_idx = dec.get_sr_idx(mx.array([model.audio_vae.out_sample_rate], dtype=mx.int32))
    for block, cond in zip(dec.blocks.layers, dec.sr_cond_layers, strict=True):
        if cond is not None:
            x = cond(x, sr_idx)
        x = block.conv_t(block.snake(x))
        if block.noise:
            x = block.noise(x)
        mx.eval(x)
        for res in (block.res1, block.res2, block.res3):
            x = res(x)
            mx.eval(x)
    return mx.tanh(dec.conv_out(dec.snake_out(x)))


def encode(model: Any, mono16: np.ndarray, *, align: str) -> Any:
    """Audio mono a 16 kHz → latentes (fragmentos, 4, 64). ``align``: lado que se rellena."""
    import mlx.core as mx

    x = np.asarray(mono16, dtype=np.float32).reshape(-1)
    step = model.patch_size * model.audio_vae.chunk_size
    rest = x.shape[0] % step
    if rest:
        pad = step - rest
        x = np.pad(x, (pad, 0) if align == "left" else (0, pad))
    total = x.shape[0] // step
    parts = []
    for start in range(0, total, CODEC_CHUNK):
        lead = min(start, ENCODE_CONTEXT)
        end = min(total, start + CODEC_CHUNK)
        seg = x[(start - lead) * step : end * step]
        feat = _vae_encode(model, mx.array(seg)[None, :, None]).squeeze(0)
        feat = feat[lead * model.patch_size : (lead + end - start) * model.patch_size]
        mx.eval(feat)
        parts.append(feat)
        mx.clear_cache()
    return mx.concatenate(parts, axis=0).reshape(total, model.patch_size, -1)


def decode(model: Any, latents: Any) -> np.ndarray:
    """Latentes (fragmentos, 4, 64) → audio mono a 48 kHz, por trozos."""
    import mlx.core as mx

    step = model.patch_size * model.audio_vae.decode_chunk_size
    total = latents.shape[0]
    parts = []
    for start in range(0, total, CODEC_CHUNK):
        lead = min(start, DECODE_CONTEXT)
        end = min(total, start + CODEC_CHUNK)
        seg = latents[start - lead : end].reshape(1, -1, model.feat_dim)
        wav = _vae_decode(model, seg).flatten().astype(mx.float32)
        mx.eval(wav)
        # Cada llamada añade unas muestras de cola (relleno de las convoluciones): se recortan.
        parts.append(np.array(wav)[lead * step : (lead + end - start) * step])
        mx.clear_cache()
    return np.concatenate(parts)


def encode_reference(model: Any, mono16: np.ndarray) -> Any:
    key = hashlib.sha1(np.ascontiguousarray(mono16).tobytes()).hexdigest()  # noqa: S324 (no es seguridad)
    if key not in _REFERENCES:
        _REFERENCES.clear()
        _REFERENCES[key] = encode(model, mono16, align="right")
    return _REFERENCES[key]


def _prefix(model: Any, text_ids: list[int], ref_feat: Any, prompt_feat: Any) -> tuple[Any, Any, Any, Any]:
    """Secuencia de entrada: [referencia] + texto + [audio previo] con sus máscaras."""
    import mlx.core as mx

    dim = model.audio_vae.latent_dim
    tokens, feats, text_mask, audio_mask = [], [], [], []

    def add(ids: list[int], feat: Any, is_text: float) -> None:
        tokens.append(mx.array(ids, dtype=mx.int32))
        feats.append(feat)
        text_mask.append(mx.full((len(ids),), is_text))
        audio_mask.append(mx.full((len(ids),), 1.0 - is_text))

    def blank(n: int) -> Any:
        return mx.zeros((n, model.patch_size, dim))

    if ref_feat is not None:
        add([model.ref_audio_start_token], blank(1), 1.0)
        add([0] * ref_feat.shape[0], ref_feat, 0.0)
        add([model.ref_audio_end_token], blank(1), 1.0)
    ids = [*text_ids, model.audio_start_token]
    add(ids, blank(len(ids)), 1.0)
    if prompt_feat is not None:
        add([0] * prompt_feat.shape[0], prompt_feat, 0.0)
    return (mx.concatenate(tokens)[None], mx.concatenate(feats, axis=0)[None],
            mx.concatenate(text_mask)[None], mx.concatenate(audio_mask)[None])


def generate_batch(
    model: Any,
    *,
    text: str,
    prompt_text: str = "",
    ref_feat: Any = None,
    prompt_feat: Any = None,
    seeds: list[int],
    cfg: float = 2.0,
    steps: int = 10,
    max_seconds: float = 12.0,
    min_seconds: float = 0.3,
    lead_seconds: float = 0.0,
    progress: Any = None,
) -> list[dict[str, Any]]:
    """Genera una versión por semilla. Devuelve audio a 48 kHz y si el modelo terminó por sí mismo.

    ``lead_seconds``: cuánto del audio previo, tal como lo reconstruye el decodificador, se
    deja delante. Es el mismo sonido que el final del original, así que el empalme se puede
    fundir ahí dentro en lugar de entre dos sonidos distintos.
    """
    import mlx.core as mx
    import mlx.nn as nn

    b = len(seeds)
    full = f"{prompt_text.strip()} {text.strip()}".strip() if prompt_feat is not None else text.strip()
    text_ids = model._tokenize(full)  # noqa: SLF001
    tokens, audio_feat, t_mask, a_mask = _prefix(model, text_ids, ref_feat, prompt_feat)

    scale = model.args.lm_config.scale_emb if model.args.lm_config.use_mup else 1.0
    embed = model.base_lm.embed_tokens(tokens) * scale
    dtype = embed.dtype
    t_mask, a_mask = t_mask[:, :, None].astype(dtype), a_mask[:, :, None].astype(dtype)
    feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feat.astype(dtype)))
    enc, lm_cache = model.base_lm(t_mask * embed + a_mask * feat_embed)
    enc = model.fsq_layer(enc) * a_mask + enc * t_mask
    residual_in = model.fusion_concat_proj(mx.concatenate([enc, a_mask * feat_embed], axis=-1))
    res, res_cache = model.residual_lm(residual_in)
    mx.eval(enc, res)

    def spread(x: Any) -> Any:
        return mx.broadcast_to(x, (b, *x.shape[1:]))

    lm_hidden, res_hidden = spread(enc[:, -1, :]), spread(res[:, -1, :])
    lm_cache = [(spread(k), spread(v)) for k, v in lm_cache]
    res_cache = [(spread(k), spread(v)) for k, v in res_cache]
    cond = spread(audio_feat[:, -1].astype(dtype))

    max_patches = max(2, int(math.ceil(max_seconds / patch_seconds(model))))
    min_patches = max(1, int(min_seconds / patch_seconds(model)))
    t_span = mx.linspace(1, 0, steps + 1)
    t_span = (t_span + (mx.cos(math.pi / 2 * t_span) - 1 + t_span)).astype(dtype)
    keys = [mx.random.split(mx.random.key(int(s)), max_patches) for s in seeds]

    out: list[Any] = []
    done = [None] * b  # nº de fragmentos de cada versión al terminar
    for i in range(max_patches):
        mu = mx.concatenate([model.lm_to_dit_proj(lm_hidden), model.res_to_dit_proj(res_hidden)], axis=-1)
        z = mx.concatenate([mx.random.normal((1, model.feat_decoder.in_channels, model.patch_size), key=k[i])
                            for k in keys], axis=0).astype(dtype)
        pred = model.feat_decoder.solve_euler(z, t_span, mu, cond.transpose(0, 2, 1), cfg_value=cfg)
        pred = pred.transpose(0, 2, 1)
        stop = mx.argmax(model.stop_head(nn.silu(model.stop_proj(lm_hidden))), axis=-1)
        cur = model.enc_to_lm_proj(model.feat_encoder(pred[:, None].astype(dtype)))
        mx.eval(pred, stop, cur)
        out.append(pred)
        for j, flag in enumerate(np.array(stop).tolist()):
            if flag == 1 and done[j] is None and i + 1 >= min_patches:
                done[j] = i + 1
        if progress is not None and i % 4 == 0:
            progress(min(0.98, (i + 1) / max_patches))
        if all(d is not None for d in done):
            break
        lm_out, lm_cache = model.base_lm(inputs_embeds=cur, cache=lm_cache)
        lm_hidden = model.fsq_layer(lm_out[:, -1, :])
        res_in = model.fusion_concat_proj(mx.concatenate([lm_hidden[:, None, :], cur], axis=-1))
        res_out, res_cache = model.residual_lm(inputs_embeds=res_in, cache=res_cache)
        res_hidden = res_out[:, -1, :]
        cond = pred

    feats = mx.stack(out, axis=1)  # (versiones, fragmentos, 4, 64)
    context = None
    if prompt_feat is not None:
        context = prompt_feat[-TAKE_CONTEXT:].astype(feats.dtype)
    decoded = []
    for j in range(b):
        n = done[j] or len(out)
        seq = feats[j, :n]
        lead = 0
        if context is not None:
            seq = mx.concatenate([context, seq], axis=0)
            lead = context.shape[0] * model.patch_size * model.audio_vae.decode_chunk_size
        wav = decode(model, seq)
        keep = min(lead, int(round(lead_seconds * model.sample_rate)))
        decoded.append({"seed": int(seeds[j]), "audio": wav[lead - keep:], "finished": done[j] is not None,
                        "lead": keep, "seconds": (wav.shape[0] - lead) / model.sample_rate,
                        "latents": np.array(feats[j, :n].astype(mx.float32)).reshape(-1, model.feat_dim)})
    return decoded


def splice(model: Any, left: np.ndarray, latents: np.ndarray, right: np.ndarray, right_context: int,
           *, left_frames: int, right_frames: int) -> np.ndarray:
    """Une audio real + latentes generados + audio real y decodifica todo seguido (48 kHz).

    ``left``: audio real que termina donde empieza lo generado. ``right``: audio real cuyo
    primer ``right_context`` (muestras a 16 kHz) es solo contexto para el codificador; a partir
    de ahí sigue a lo generado. El decodificador pasa de uno a otro como si fuera una sola toma.
    Devuelve ``left_frames`` + generado + ``right_frames`` (de 40 ms cada uno).
    """
    import mlx.core as mx

    step = model.audio_vae.chunk_size  # muestras a 16 kHz por latente (40 ms)
    parts = []
    if left_frames > 0:
        feat = encode(model, left, align="left").reshape(-1, model.feat_dim)
        parts.append(feat[-left_frames:])
    parts.append(mx.array(latents.astype(np.float32)))
    if right_frames > 0:
        feat = encode(model, right, align="right").reshape(-1, model.feat_dim)
        skip = right_context // step
        parts.append(feat[skip : skip + right_frames])
    seq = mx.concatenate(parts, axis=0)
    rest = seq.shape[0] % model.patch_size  # el decodificador trabaja por fragmentos de 4 latentes
    if rest:
        seq = mx.concatenate([seq, mx.repeat(seq[-1:], model.patch_size - rest, axis=0)], axis=0)
    total = sum(p.shape[0] for p in parts)
    wav = decode(model, seq.reshape(-1, model.patch_size, model.feat_dim))
    return wav[: total * model.audio_vae.decode_chunk_size]


_CHECKER: dict[str, Any] = {"key": None, "bundle": None}


def _checker(weights_dir: str) -> Any:
    import ctc_check_mlx

    if _CHECKER["key"] != weights_dir:
        _CHECKER.update({"key": None, "bundle": None})
        _CHECKER.update({"bundle": ctc_check_mlx.load(Path(weights_dir)), "key": weights_dir})
    return _CHECKER["bundle"]


def check_take(spec: dict[str, Any], prefix: np.ndarray | None, wav48: np.ndarray) -> dict[str, Any]:
    """¿Qué se oye y dónde está cada palabra? ``prefix``: audio real anterior, para oírlo seguido."""
    import ctc_check_mlx
    from scipy.signal import resample_poly

    x = resample_poly(wav48.astype(np.float64), 1, 3).astype(np.float32)
    offset = 0.0
    if prefix is not None and prefix.size:
        offset = prefix.shape[0] / ENCODE_SR
        x = np.concatenate([prefix, x])
    words, heard = ctc_check_mlx.check(_checker(spec["weights"]), x, list(spec["words"]))
    skip = int(spec.get("prefix_words", 0)) if offset else 0
    own = [None if w is None else {"start": max(0.0, w["start"] - offset), "end": max(0.0, w["end"] - offset),
                                   "score": w["score"]} for w in words[skip:]]
    return {"words": own, "heard": heard}


def run(model: Any, req: dict[str, Any], progress: Any = None) -> dict[str, Any]:
    """Atiende una petición con el modelo fijado en RAM (y lo suelta al terminar)."""
    import mlx.core as mx

    previous = mx.set_wired_limit(min(WIRED_LIMIT_BYTES, int(mx.device_info()["max_recommended_working_set_size"])))
    try:
        return _run(model, req, progress)
    finally:
        mx.synchronize()
        mx.set_wired_limit(previous)
        mx.clear_cache()


def _run(model: Any, req: dict[str, Any], progress: Any = None) -> dict[str, Any]:
    """Peticiones del worker: ``generate`` (por defecto) o ``splice``. Las salidas van a ``out_dir``."""
    import mlx.core as mx
    from scipy.io import wavfile  # el runtime MLX no necesita soundfile

    params = req["params"]
    out_dir = Path(params["out_dir"])
    started = time.perf_counter()
    mx.reset_peak_memory()

    def read(name: str) -> np.ndarray | None:
        path = (params.get("inputs") or {}).get(name)
        if not path:
            return None
        sr, x = wavfile.read(path)
        if sr != ENCODE_SR or x.dtype != np.float32:
            raise ValueError(f"{name}: se esperaba audio float32 a {ENCODE_SR} Hz")
        return x if x.ndim == 1 else x.mean(axis=1)

    def stats() -> dict[str, Any]:
        return {"sample_rate": model.sample_rate, "elapsed_s": round(time.perf_counter() - started, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}

    if params.get("op") == "warm":
        ref = read("reference")
        if ref is not None and ref.size:
            mx.eval(encode_reference(model, ref))
        if params.get("check_weights"):
            _checker(params["check_weights"])
        return stats()

    if params.get("op") == "splice":
        left, right = read("left"), read("right")
        wav = splice(model, left if left is not None else np.zeros(0, np.float32),
                     np.load(params["arrays"]["latents"]),
                     right if right is not None else np.zeros(0, np.float32),
                     int(params.get("right_context", 0)),
                     left_frames=int(params.get("left_frames", 0)), right_frames=int(params.get("right_frames", 0)))
        wavfile.write(str(out_dir / "splice.wav"), model.sample_rate, wav.astype(np.float32))
        return stats()

    ref, prompt = read("reference"), read("prompt")
    prefix = read("check_prefix")
    left_trim = right_trim = 0.0
    trim = params.get("trim")
    if trim:
        import ctc_check_mlx

        bundle = _checker(trim["weights"])
        if prefix is not None and prefix.size and trim.get("left_words"):
            left_trim = ctc_check_mlx.best_trim(bundle, prefix, list(trim["left_words"]), side="end")
            n = int(left_trim * ENCODE_SR)
            if n:
                prefix = prefix[:-n]
                prompt = prompt[:-n] if prompt is not None else None
        after = read("after")
        if after is not None and after.size and trim.get("right_words"):
            right_trim = ctc_check_mlx.best_trim(bundle, after, list(trim["right_words"]), side="start")
    ref_feat = encode_reference(model, ref) if ref is not None and ref.size else None
    prompt_feat = encode(model, prompt, align="left") if prompt is not None and prompt.size else None
    times = {"encode_s": time.perf_counter() - started, "generate_s": 0.0, "check_s": 0.0}
    jobs = params.get("jobs") or [params]
    prefix_heard = ""
    first = next((j["check"] for j in jobs if j.get("check")), None)
    if first is not None and prefix is not None and prefix.size:
        import ctc_check_mlx

        prefix_heard = ctc_check_mlx.check(_checker(first["weights"]), prefix, [])[1]
    results = []
    for n, job in enumerate(jobs):
        def step(frac: float, n: int = n) -> None:
            if progress is not None:
                progress((n + frac) / len(jobs))

        mark = time.perf_counter()
        cands = generate_batch(
            model,
            text=str(job["text"]),
            prompt_text=str(job.get("prompt_text") or ""),
            ref_feat=ref_feat,
            prompt_feat=prompt_feat,
            seeds=[int(x) for x in job["seeds"]],
            cfg=float(job.get("cfg", 2.0)),
            steps=int(job.get("steps", 10)),
            max_seconds=float(job.get("max_seconds", 12.0)),
            min_seconds=float(job.get("min_seconds", 0.3)),
            lead_seconds=float(params.get("lead_seconds", 0.0)),
            progress=step,
        )
        times["generate_s"] += time.perf_counter() - mark
        for c in cands:
            name = f"cand_{len(results)}"
            audio = c.pop("audio").astype(np.float32)
            if job.get("check"):
                mark = time.perf_counter()
                c["check"] = check_take(job["check"], prefix, audio[c["lead"]:])
                times["check_s"] += time.perf_counter() - mark
            wavfile.write(str(out_dir / f"{name}.wav"), model.sample_rate, audio)
            np.save(str(out_dir / f"{name}.npy"), c.pop("latents").astype(np.float32))
            results.append({"file": f"{name}.wav", "latents": f"{name}.npy", "job": n, **c})
    return {"candidates": results, "left_trim": left_trim, "right_trim": right_trim, "prefix_heard": prefix_heard, **stats(),
            **{k: round(v, 2) for k, v in times.items()}}
