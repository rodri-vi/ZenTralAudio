"""Descarga y verifica los modelos del perfil de voz con IA.

Uso: python scripts/download_voice_ai.py <datos>/models_data

- VoxCPM2 8-bit para Apple Silicon (Apache-2.0, OpenBMB; conversión MLX), 3,2 GB.
- WeSpeaker ResNet34-LM (CC-BY-4.0), 27 MB: mide cuánto se parecen dos voces.

Cada repositorio está fijado a un commit y los archivos grandes se comprueban con
su SHA-256. La descarga se reanuda si se interrumpe. Solo usa la biblioteca estándar.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    folder: str  # carpeta dentro de models_data
    repo: str
    revision: str
    files: dict[str, str | None]  # nombre → SHA-256 (None: archivo pequeño de configuración)


SOURCES = (
    Source(
        "voice_voxcpm2_8bit",
        "mlx-community/VoxCPM2-8bit",
        "d52725898a0675703f7f9ddc5a4d1a3cdbb99032",
        {
            "config.json": None,
            "tokenizer_config.json": None,
            "special_tokens_map.json": None,
            "tokenizer.json": None,
            "model.safetensors": "c07c59aca742fe8f53384a3da4d8a3b3fd98ddc77066dd4bd35b51e08c34a72f",
        },
    ),
    Source(
        "speaker_resnet34",
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "f0c48c298fd835726c27956a5d617bad7115627e",
        {"voxceleb_resnet34_LM.onnx": "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"},
    ),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path, *, attempts: int = 8) -> None:
    """Descarga con reanudación (``.part`` + cabecera Range)."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (URL fija)
                if have and resp.status != 206:  # el servidor no reanuda: se empieza de cero
                    have = 0
                total = have + int(resp.headers.get("Content-Length") or 0)
                with part.open("ab" if have else "wb") as fh:
                    done, last = have, 0.0
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        if total > 50_000_000 and time.monotonic() - last > 5:
                            last = time.monotonic()
                            print(f"   {done / 1e6:7.0f} / {total / 1e6:.0f} MB", flush=True)
            part.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # ya estaba completo
                part.replace(dest)
                return
            if attempt == attempts:
                raise
        except (OSError, urllib.error.URLError):
            if attempt == attempts:
                raise
        time.sleep(min(30, 2**attempt))


def download(source: Source, models_dir: Path) -> None:
    target = models_dir / source.folder
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in source.files.items():
        dest = target / name
        if not dest.is_file():
            print(f"▶ {source.repo}/{name}", flush=True)
            _fetch(f"https://huggingface.co/{source.repo}/resolve/{source.revision}/{name}", dest)
        # Los archivos de texto van fijados por el commit; los binarios, además, por SHA-256.
        if digest and len(digest) == 64 and _sha256(dest) != digest:
            dest.unlink()
            raise SystemExit(f"SHA-256 incorrecto: {name} (se ha borrado; vuelve a ejecutar)")
    print(f"✓ {source.folder} listo", flush=True)


def main(models_dir: Path) -> None:
    for source in SOURCES:
        download(source, models_dir)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
