"""Descarga y verifica los motores de texto de Zen Script (Mac con chip de Apple).

Uso: .venv/bin/python scripts/download_transcription.py <datos>/models_data

- Transcripción literal: Whisper large-v3 (MIT, OpenAI), conversión MLX de 8 bits, 1,3 GB.
- Corrección gramatical: Qwen3.5-4B (Apache-2.0, Qwen), conversión MLX de 4 bits, 3,1 GB.

Fijados a un commit; los pesos, además, por SHA-256. La descarga se reanuda si se interrumpe.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_voice_ai import Source, download  # noqa: E402

WHISPER = Source(
    "whisper_large_v3_8bit",
    "mlx-community/whisper-large-v3-asr-8bit",
    "312652b62e45bb72b92e30270e9593f681a3b774",
    {
        "config.json": None,
        "generation_config.json": None,
        "preprocessor_config.json": None,
        "tokenizer_config.json": None,
        "special_tokens_map.json": None,
        "added_tokens.json": None,
        "normalizer.json": None,
        "merges.txt": None,
        "vocab.json": None,
        "tokenizer.json": None,
        "model.safetensors.index.json": None,
        "model.safetensors": "d58c595290b277bd7e5f3ac8922aa9275cd8bdf1de903e8448daab5a93dbdefd",
    },
)

GRAMMAR = Source(
    "grammar_qwen35_4b_4bit",
    "mlx-community/Qwen3.5-4B-MLX-4bit",
    "32f3e8ecf65426fc3306969496342d504bfa13f3",
    {
        "config.json": None,
        "chat_template.jinja": None,
        "tokenizer_config.json": None,
        "vocab.json": None,
        "model.safetensors.index.json": None,
        "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
        "model.safetensors": "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db",
    },
)

if __name__ == "__main__":
    for source in (WHISPER, GRAMMAR):
        download(source, Path(sys.argv[1]))
