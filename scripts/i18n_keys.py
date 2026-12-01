"""Textos de la interfaz que hay que traducir (``resources/i18n/*.json``).

Uso: ``python scripts/i18n_keys.py`` dice qué falta o sobra en cada idioma; ``--write`` añade los que faltan (vacíos)
y quita los que ya no se usan.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYER_TEXTS = (  # capas de ambiente: se guardan en español en el proyecto
    "Sin archivo asignado", "Sin información de archivo.", "Local disponible", "Archivo local del usuario: {0}",
    "Asigna un archivo WAV/FLAC/MP3 local con 'Archivo...'.", "Disponible", "No descargado", "Descargando",
)
FOLDERS = ("app", "core", "engine", "models", "presets", "environments")


def _literals(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        args = {"tr": node.args[:1], "plural": node.args[1:3]}.get(node.func.id, [])
        # tr(a if b else c) también vale
        for arg in args:
            options = [arg.body, arg.orelse] if isinstance(arg, ast.IfExp) else [arg]
            found += [n.value for n in options if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return found


def code_keys() -> list[str]:
    files = [ROOT / "main.py", *(p for folder in FOLDERS for p in sorted((ROOT / folder).rglob("*.py")))]
    keys: list[str] = []
    for path in files:
        if path.name != "i18n.py":
            keys += _literals(ast.parse(path.read_text(encoding="utf-8")))
    return keys


def data_keys() -> list[str]:
    """Textos que vienen de datos: presets, ambientes, recursos y nombres del código que se traducen al mostrarse."""
    sys.path.insert(0, str(ROOT))
    from engine.dsp.channel_strip import PRESETS
    from engine.zenscript.disfluency import NAMES

    keys = ["excelente", "muy bueno", "bueno", "mejorable", *LAYER_TEXTS, *PRESETS, *(name for pair in NAMES.values() for name in pair)]
    presets = json.loads((ROOT / "presets/restoration/builtin_presets.json").read_text(encoding="utf-8"))
    keys += [str(p["description"]) for p in presets["presets"]]
    envs = json.loads((ROOT / "presets/environments/builtin_environments.json").read_text(encoding="utf-8"))

    def names(node: object) -> None:
        if isinstance(node, dict):
            if "layer_id" in node:
                keys.append(str(node["name"]))
            for child in node.values():
                names(child)
        elif isinstance(node, list):
            for child in node:
                names(child)

    names(envs)
    for manifest in ("ambience_manifest.json", "ir_manifest.json"):
        data = json.loads((ROOT / "resources/manifests" / manifest).read_text(encoding="utf-8"))
        for items in data.values():
            for item in items if isinstance(items, list) else []:
                keys += [str(item["name"]), str(item.get("restrictions", ""))]
    return keys


def all_keys() -> list[str]:
    return [k for k in dict.fromkeys([*code_keys(), *data_keys()]) if k.strip()]


def main() -> int:
    keys, write, missing_any = all_keys(), "--write" in sys.argv, False
    for path in sorted((ROOT / "resources" / "i18n").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        missing = [k for k in keys if not data.get(k)]
        unused = [k for k in data if k not in set(keys)]
        print(f"{path.name}: {len(keys)} textos, {len(missing)} sin traducir, {len(unused)} sin uso")
        for k in missing:
            print("  falta:", repr(k))
        for k in unused:
            print("  sobra:", repr(k))
        missing_any |= bool(missing)
        if write:
            path.write_text(json.dumps({k: data.get(k, "") for k in keys}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 1 if missing_any else 0


if __name__ == "__main__":
    raise SystemExit(main())
