"""Whisper large-v3 en la GPU de Apple (MLX), para el runtime ``voice-mlx-python``.

Pesos: ``mlx-community/whisper-large-v3-asr-8bit`` (OpenAI Whisper, MIT), 1,3 GB, en
``models_data/whisper_large_v3_8bit``. Por bloques cortados en pausas, con varias lecturas por bloque:
el codificador (lo caro) se calcula una sola vez.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def load(weights_dir: Path) -> Any:
    from mlx_audio.stt import load as load_stt

    return load_stt(str(weights_dir))


def features(model: Any, mono16: np.ndarray) -> Any:
    import mlx.core as mx
    from mlx_audio.stt.models.whisper.audio import (
        N_FRAMES,
        N_SAMPLES,
        log_mel_spectrogram,
        pad_or_trim,
    )

    mel = log_mel_spectrogram(mx.array(mono16.astype(np.float32)), n_mels=model.dims.n_mels, padding=N_SAMPLES)
    out = model.encoder(pad_or_trim(mel, N_FRAMES, axis=-2)[None].astype(model.dtype))
    mx.eval(out)
    return out[0]


def detect_language(model: Any, feats: Any, allowed: list[str]) -> str:
    """Idioma más probable entre los que tienen modelo fonético."""
    from mlx_audio.stt.models.whisper.decoding import detect_language as detect

    _tokens, probs = detect(model, feats, model.get_tokenizer(language="en", task="transcribe"))
    table = probs[0] if isinstance(probs, list) else probs
    return max(allowed, key=lambda code: table.get(code, 0.0))


def read(model: Any, feats: Any, language: str, prompt: str | None) -> str:
    """Una lectura del bloque. ``prompt``: ejemplo de estilo (``None``: la normal, que limpia lo que se dice)."""
    from mlx_audio.stt.models.whisper.decoding import DecodingOptions, decode

    options = DecodingOptions(language=language, prompt=prompt, without_timestamps=True, temperature=0.0, fp16=True)
    result = decode(model, feats, options)
    if result.compression_ratio > 2.6 and prompt is not None:  # bucle: esta lectura no vale
        return ""
    return str(result.text).strip()


def transcribe(model: Any, load_checker: Callable[[str], dict[str, Any]], mono16: np.ndarray, language: str | None,
               allowed: list[str], progress: Callable[[float], None]) -> dict[str, Any]:
    """Transcripción literal con tiempos por palabra."""
    import ctc_check_mlx as ctc
    import literal_audio as la
    import literal_check as lc
    import literal_text as lt
    import mlx.core as mx
    from spell_numbers import spell_for_alignment

    db = la.energy_db(mono16)
    threshold = la.speech_threshold(db)
    duration = mono16.shape[0] / la.SR
    parts = [(a, b) for a, b in la.blocks(db, duration)
             if la.islands(db[int(a / la.HOP_S) : int(b / la.HOP_S)], threshold)]
    out: list[list[dict[str, Any]]] = []
    for k, (a, b) in enumerate(parts):
        audio = mono16[int(a * la.SR) : int(b * la.SR)]
        feats = features(model, audio)
        progress((k + 0.3) / len(parts))
        if language is None:
            language = detect_language(model, feats, allowed)
        lang = language
        checker = load_checker(lang)
        vocab, blank = checker["vocab"], checker["blank"]

        def letters_of(word: str, lang: str = lang, vocab: dict[str, int] = vocab) -> str:
            text = spell_for_alignment(lt.base_form(word), lang).lower()
            return " ".join("".join(c for c in w if c in vocab and c != "|") for w in text.split()).strip()

        plain = lt.drop_loops(lt.split_words(read(model, feats, lang, None)))
        readings = []
        for n, style in enumerate(lt.STYLE.get(lang, ())):
            words = lt.drop_loops(lt.split_words(read(model, feats, lang, style)))
            # Con muy poco audio el ejemplo a veces lo deja mudo: entonces no cuenta.
            if len(words) * 2 >= len(plain):
                readings.append(words)
            progress((k + 0.5 + 0.15 * n) / len(parts))
        del feats

        def reread(t0: float, t1: float, audio: np.ndarray = audio, lang: str = lang) -> list[str]:
            part = features(model, audio[int(t0 * la.SR) : int(t1 * la.SR)])
            literal = lt.drop_loops(lt.split_words(read(model, part, lang, lt.STYLE[lang][0]))) if lang in lt.STYLE else []
            normal = lt.drop_loops(lt.split_words(read(model, part, lang, None)))
            return literal if len(literal) >= len(normal) else normal

        if not readings:
            readings = [plain]
        block = lc.Block(audio, ctc.emissions(checker, audio), db[int(a / la.HOP_S) : int(b / la.HOP_S)], threshold,
                         vocab, blank, letters_of, lambda clips, checker=checker: [ctc.emissions(checker, c) for c in clips], lang, reread)
        items = lc.check_block(block, readings, plain)
        words = lt.borrow_punctuation([it.text for it in items], plain)
        words = lt.settle_case(words, plain)
        for it, text in zip(items, words, strict=True):
            it.text = text
        out.append(lc.to_words(items, a))
        mx.clear_cache()
        progress((k + 1) / len(parts))
    for words, texts in zip(out, lt.join_blocks([[w["text"] for w in ws] for ws in out]), strict=True):
        for w, text in zip(words, texts, strict=True):
            w["text"] = text
    return {"language": language, "duration": duration, "words": [w for ws in out for w in ws]}
