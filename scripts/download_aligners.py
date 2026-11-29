"""Descarga y verifica los modelos de alineación fonética de Zen Script (Apache-2.0).

Uso (con el intérprete del runtime IA, que tiene torch + safetensors):
    <datos>/runtimes/ai-python/bin/python scripts/download_aligners.py <datos>/models_data [es en ca]

Cada modelo se fija a un commit y se comprueba su SHA-256; los pesos .bin se
convierten a safetensors (carga sin pickle) y se borra el .bin.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "es": ("jonatasgrosman/wav2vec2-large-xlsr-53-spanish", "96d7e9b4e4a78af515a3c6d3cee7c0826045d276",
           "pytorch_model.bin", "41c110e55d2eac8c79486ad87dbe8f9527ed034fe087a6adf03c891eeba914c1"),
    "en": ("jonatasgrosman/wav2vec2-large-xlsr-53-english", "569a6236e92bd5f7652a0420bfe9bb94c5664080",
           "model.safetensors", "6144f8464c6aaa220dd57c5a2ad4039b5710dcf8ee6e67057675f76597c19875"),
    "ca": ("softcatala/wav2vec2-large-xlsr-catala", "4e8ceed125344298e04a2a5d9ce1645f7fc3d4b9",
           "pytorch_model.bin", "fa55a8433c1933d7f6f4a4aa2ef62a943a2dd39523f47d40d956301b28894b4d"),
}
SMALL = ("config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json")
EXTRA = {"ca": ("tokenizer_config.json", "LICENSE")}


def _get(repo: str, sha: str, name: str, dest: Path) -> None:
    url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:  # noqa: S310 (URL fija)
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def install(models_dir: Path, lang: str) -> None:
    repo, sha, weights, digest = MODELS[lang]
    target = models_dir / f"aligner_{lang}"
    if (target / "model.safetensors").is_file():
        print(f"✓ {lang}: ya instalado")
        return
    target.mkdir(parents=True, exist_ok=True)
    for name in SMALL + EXTRA.get(lang, ()):
        _get(repo, sha, name, target / name)
    print(f"▶ {lang}: descargando {weights} (~1,3 GB)")
    _get(repo, sha, weights, target / weights)
    if _sha256(target / weights) != digest:
        (target / weights).unlink()
        raise SystemExit(f"SHA-256 incorrecto para {repo}/{weights}")
    if weights.endswith(".bin"):
        import torch
        from safetensors.torch import save_file

        state = torch.load(target / weights, map_location="cpu", weights_only=True)
        save_file({k: v.contiguous() for k, v in state.items()}, target / "model.safetensors", metadata={"format": "pt"})
        (target / weights).unlink()
    print(f"✓ {lang}: listo en {target}")


if __name__ == "__main__":
    models = Path(sys.argv[1])
    for code in sys.argv[2:] or list(MODELS):
        install(models, code)
