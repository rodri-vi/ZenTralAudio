"""Descarga y verifica el motor de transcripción literal (Mac con chip de Apple).

Uso: .venv/bin/python scripts/download_transcription.py <datos>/models_data

- Whisper large-v3 (MIT, OpenAI), conversión MLX de 8 bits, 1,3 GB. Fijado a un commit; los pesos, además, por
  SHA-256. La descarga se reanuda si se interrumpe.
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

if __name__ == "__main__":
    download(WHISPER, Path(sys.argv[1]))
