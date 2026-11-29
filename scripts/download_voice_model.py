"""Descarga y verifica el generador de voz de Voice Patch (Chatterbox Multilingual, MIT).

Uso: python scripts/download_voice_model.py <datos>/models_data
Fijado al commit 5bb1f6ee de ResembleAI/chatterbox; cada archivo grande se
comprueba con su SHA-256 publicado.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "ResembleAI/chatterbox"
SHA = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
FILES = {
    "ve.pt": None,
    "t3_mtl23ls_v2.safetensors": None,
    "s3gen.pt": None,
    "grapheme_mtl_merged_expanded_v1.json": None,
    "conds.pt": None,
    "Cangjie5_TC.json": None,
}


def _expected() -> dict[str, str]:
    import json

    url = f"https://huggingface.co/api/models/{REPO}/revision/{SHA}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (URL fija)
        data = json.load(resp)
    return {s["rfilename"]: s["lfs"]["sha256"] for s in data["siblings"] if s.get("lfs")}


def main(models_dir: Path) -> None:
    target = models_dir / "voice_chatterbox_mtl"
    target.mkdir(parents=True, exist_ok=True)
    digests = _expected()
    for name in FILES:
        dest = target / name
        if not dest.is_file():
            print(f"▶ {name}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{SHA}/{name}", timeout=60) as r, \
                    tmp.open("wb") as fh:  # noqa: S310
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
        if name in digests:
            h = hashlib.sha256()
            with dest.open("rb") as fh:
                while block := fh.read(1 << 20):
                    h.update(block)
            if h.hexdigest() != digests[name]:
                dest.unlink()
                raise SystemExit(f"SHA-256 incorrecto: {name}")
    print(f"✓ Generador de voz listo en {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
