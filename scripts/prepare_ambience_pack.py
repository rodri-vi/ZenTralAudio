"""Prepara el paquete de ambientes de serie a partir de los originales de Freesound (CC0).

Uso:
    python scripts/prepare_ambience_pack.py <carpeta_originales> [<ambience_data>] [--update-manifests]

- Capas ambientales: 48 kHz, bucle sin costura de hasta 90 s (se elige el tramo
  más estable de la grabación), sonoridad normalizada (BS.1770) y pico ≤ -1 dBFS,
  guardadas en FLAC de 16 bits.
- Respuestas impulsionales: 48 kHz, sin silencio inicial ni cola por debajo de
  -70 dB, WAV de 24 bits.
- Con ``--update-manifests`` rellena tamaño y SHA-256 de cada archivo en los
  manifiestos del repositorio.

Los originales se descargan a mano desde Freesound (requiere sesión); los
enlaces de cada sonido están en ``PACK`` y en los manifiestos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.audio_resampler import resample_audio  # noqa: E402
from engine.audio_types import AudioBuffer  # noqa: E402
from engine.dsp.loudness import integrated_loudness  # noqa: E402

TARGET_SR = 48000
LOOP_SECONDS = 90.0
LOOP_XFADE_S = 3.0
BED_LUFS = -20.0
TONE_LUFS = -26.0  # tonos de sala, ventilación: fondos que deben quedar muy bajos
PEAK_DBFS = -1.0
MAX_LIMIT_DB = 6.0


@dataclass(frozen=True)
class Item:
    freesound_id: int
    author: str
    title: str
    resource_id: str
    environment_id: str
    name: str
    kind: str = "ambience"  # "ambience" | "ir"
    tone: bool = False  # normalizar a TONE_LUFS
    whole: bool = False  # sonido con eventos: no recortar al tramo más estable


PACK: list[Item] = [
    Item(385280, "bajko", "sfx_amb_forest_spring_afternoon-01", "amb_bosque_pajaros", "bosque", "Pájaros en bosque"),
    Item(335889, "Yoyodaman234", "Wind Through Trees", "amb_bosque_viento", "bosque", "Viento entre árboles"),
    Item(276294, "Sandermotions", "Leaves in wind", "amb_bosque_hojas", "bosque", "Hojas al viento"),
    Item(241824, "haldigital97", "waves_1", "amb_playa_olas", "playa", "Olas en la orilla"),
    Item(181801, "keweldog", "breeze", "amb_playa_brisa", "playa", "Brisa"),
    Item(517678, "TeTeNoise", "Seagulls by the sea", "amb_playa_gaviotas", "playa", "Gaviotas junto al mar"),
    Item(495302, "tosha73", "Big City - 001", "amb_calle_trafico", "calle", "Tráfico urbano"),
    Item(252699, "blaukreuz", "140802_London_OxfordStSide_F", "amb_calle_peatones", "calle", "Peatones (Oxford Street)"),
    Item(330427, "janbezouska", "Downtown LA, Little Tokyo, late night semi distant traffic",
         "amb_exterior_urbano_lejano", "exterior_urbano", "Ciudad de noche, tráfico lejano"),
    Item(708021, "Soup_UnderScore", "Empty Office Space Room Tone with Aircon SFX",
         "amb_oficina_ventilacion", "oficina", "Oficina vacía con climatización", tone=True),
    Item(426872, "katfolker", "Keyboard Typing", "amb_oficina_teclados", "oficina", "Teclados"),
    Item(541117, "Chelly01", "Office ambience", "amb_oficina_conversaciones", "oficina", "Actividad de oficina"),
    Item(641306, "aleclubin", "House Room Tone", "amb_habitacion_interior", "habitacion", "Tono de sala doméstico", tone=True),
    Item(452146, "keng-wai-chane-chick-te", "HOME_BATHROOM_VENTILATION_FAN",
         "amb_bano_extractor", "wc_bano", "Extractor de baño", tone=True),
    Item(381650, "BeeProductive", "dripping tap", "amb_bano_agua", "wc_bano", "Grifo goteando"),
    Item(422097, "felix.blume", "Restaurant Atmosphere (crowded)", "amb_restaurante_murmullo", "restaurante",
         "Murmullo de restaurante"),
    Item(455727, "kyles", "crowd int medium murmur restaurant busy buffet dishes cutlery tinkling Montreal, Canada",
         "amb_restaurante_cubiertos", "restaurante", "Platos y cubiertos"),
    Item(370973, "waweee", "coffee shop ambience", "amb_cafeteria_murmullo", "cafeteria", "Murmullo de cafetería"),
    Item(624512, "TheWAVLab", "Making a Cappuccino", "amb_cafeteria_cafetera", "cafeteria", "Cafetera", whole=True),
    Item(841923, "JW_Audio", "AMBPubl_Lichfield Catherdral, Interior_Recording_02",
         "amb_iglesia_ambiente", "iglesia", "Interior de catedral", tone=True),
    Item(237999, "eaglechopper", "Train Station ambience", "amb_estacion_transito", "estacion", "Estación de tren"),
    Item(213892, "peridactyloptrix", "London Underground: train arriving at station, then leaving",
         "amb_estacion_trenes", "estacion", "Tren que llega y sale", whole=True),
    Item(165526, "felix.blume", "Wind singing in the mountain, some night cricket in background",
         "amb_montana_viento", "montana", "Viento en la montaña"),
    # Respuestas impulsionales (pack «IR - Impulse_Response» de Nox_Sound, CC0)
    Item(648945, "Nox_Sound", "IR_Cathedral_5m_Stereo", "ir_iglesia", "iglesia", "Catedral (IR real)", kind="ir"),
    Item(585738, "Nox_Sound", "IR_Garage_Stairs_Stereo", "ir_pasillo", "pasillo", "Escalera / pasillo (IR real)", kind="ir"),
    Item(585743, "Nox_Sound", "IR_LivingRoom_5m_Stereo", "ir_habitacion", "habitacion", "Salón (IR real)", kind="ir"),
    Item(585741, "Nox_Sound", "IR_Bathroom_Stereo", "ir_wc_bano", "wc_bano", "Cuarto de baño (IR real)", kind="ir"),
    Item(558824, "Nox_Sound", "IR_Forest_10m_Stereo", "ir_bosque", "bosque", "Bosque a 10 m (IR real)", kind="ir"),
]


def filename_for(item: Item) -> str:
    stem = item.resource_id.removeprefix("amb_").removeprefix("ir_")
    return f"{stem}.flac" if item.kind == "ambience" else f"{stem}_ir.wav"


def local_path(item: Item, data_dir: Path) -> Path:
    if item.kind == "ir":
        return data_dir / "ir" / filename_for(item)
    return data_dir / item.environment_id / filename_for(item)


def _load(path: Path) -> AudioBuffer:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    buf = AudioBuffer(samples=np.ascontiguousarray(data.T), sample_rate=int(sr))
    if buf.sample_rate != TARGET_SR:
        buf = resample_audio(buf, TARGET_SR)
    return buf


def _steadiest_start(x: np.ndarray, sr: int, length: int) -> int:
    """Inicio del tramo de ``length`` muestras con el nivel más uniforme (evita golpes y sirenas)."""
    mono = x.mean(axis=0)
    hop = sr // 2
    frames = len(mono) // hop
    db = 10 * np.log10(np.array([np.mean(mono[i * hop:(i + 1) * hop] ** 2) for i in range(frames)]) + 1e-12)
    win = max(1, length // hop)
    if frames <= win:
        return 0
    best, best_cost = 0, np.inf
    for start in range(0, frames - win + 1):
        seg = db[start:start + win]
        cost = float(np.std(seg)) + 0.25 * float(np.max(seg) - np.median(seg))
        if cost < best_cost:
            best, best_cost = start, cost
    return best * hop


def make_loop(buf: AudioBuffer, *, whole: bool) -> np.ndarray:
    sr = buf.sample_rate
    x = buf.samples
    xf = int(LOOP_XFADE_S * sr)
    max_len = int((120.0 if whole else LOOP_SECONDS) * sr)
    length = min(max_len, x.shape[1] - xf)
    start = 0 if whole else _steadiest_start(x[:, : x.shape[1] - xf], sr, length)
    seg = x[:, start:start + length + xf].copy()
    loop = seg[:, :length].copy()
    # Bucle sin costura: el principio se funde con lo que seguía al final del tramo.
    t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
    loop[:, :xf] = seg[:, :xf] * np.sin(t) + seg[:, length:length + xf] * np.cos(t)
    return loop


def normalize(x: np.ndarray, target_lufs: float) -> np.ndarray:
    """Lleva a ``target_lufs`` sin aplastar transitorios (gotas, teclas, gaviotas).

    Se permite como mucho ``MAX_LIMIT_DB`` de limitación sobre los picos; los
    sonidos muy impulsivos quedan algo por debajo del objetivo y su volumen por
    defecto se compensa en ``builtin_environments.json``.
    """
    from engine.dsp.safety_limiter import apply_safety_limiter

    lufs = integrated_loudness(x, TARGET_SR)
    if not np.isfinite(lufs):
        return x.astype(np.float32)
    peak_db = 20 * np.log10(float(np.max(np.abs(x))) + 1e-12)
    gain_db = min(target_lufs - lufs, PEAK_DBFS + MAX_LIMIT_DB - peak_db)
    x = (x * 10 ** (gain_db / 20)).astype(np.float32)
    return apply_safety_limiter(AudioBuffer(samples=x, sample_rate=TARGET_SR), ceiling_db=PEAK_DBFS).samples


def prepare_ir(buf: AudioBuffer) -> np.ndarray:
    x = buf.samples
    env = np.max(np.abs(x), axis=0)
    peak_idx = int(np.argmax(env))
    pre = int(0.001 * TARGET_SR)
    onset = np.flatnonzero(env[:peak_idx + 1] > env[peak_idx] * 10 ** (-40 / 20))
    start = max(0, (int(onset[0]) if onset.size else peak_idx) - pre)
    x = x[:, start:]
    env = np.max(np.abs(x), axis=0)
    above = np.flatnonzero(env > env.max() * 10 ** (-70 / 20))
    end = min(x.shape[1], int(above[-1]) + 1 if above.size else x.shape[1])
    x = x[:, :end].copy()
    fade = min(int(0.05 * TARGET_SR), x.shape[1] // 4)
    if fade > 0:
        x[:, -fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (x / np.max(np.abs(x)) * 10 ** (PEAK_DBFS / 20)).astype(np.float32)


def find_original(raw_dir: Path, item: Item) -> Path:
    matches = sorted(raw_dir.glob(f"{item.freesound_id}__*"))
    if not matches:
        raise FileNotFoundError(f"Falta el original de Freesound {item.freesound_id} ({item.title})")
    return matches[0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest_entry(item: Item, path: Path) -> dict:
    where = "ambience_data/ir/" if item.kind == "ir" else f"ambience_data/{item.environment_id}/"
    return {
        "id": item.resource_id,
        "environment_id": item.environment_id,
        "name": item.name,
        "filename": path.name,
        "source": f"Freesound #{item.freesound_id} «{item.title}»",
        "author": item.author,
        "license": "CC0-1.0",
        "source_url": f"https://freesound.org/s/{item.freesound_id}/",
        "download_url": None,
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        "restrictions": (
            f"Incluido en el paquete de ambientes de serie (ya preparado: 48 kHz, bucle, nivel normalizado). "
            f"Se instala en {where}. Sin restricciones (dominio público CC0)."
        ),
    }


def update_manifests(entries: list[tuple[Item, Path]]) -> None:
    amb_path = ROOT / "resources" / "manifests" / "ambience_manifest.json"
    ir_path = ROOT / "resources" / "manifests" / "ir_manifest.json"
    amb = json.loads(amb_path.read_text(encoding="utf-8"))
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    amb["notice"] = (
        "Paquete de ambientes de serie: grabaciones reales de Freesound con licencia CC0 (dominio público), "
        "preparadas con scripts/prepare_ambience_pack.py. También puedes asignar tus propios archivos."
    )
    ir["notice"] = (
        "Respuestas impulsionales reales CC0 (pack «IR - Impulse_Response» de Nox_Sound en Freesound). "
        "Si un ambiente no tiene IR disponible, el motor usa simulación acústica algorítmica."
    )
    amb["resources"] = [manifest_entry(i, p) for i, p in entries if i.kind == "ambience"]
    ir["impulse_responses"] = [manifest_entry(i, p) for i, p in entries if i.kind == "ir"]
    for path, data in ((amb_path, amb), (ir_path, ir)):
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("data_dir", type=Path, nargs="?")
    parser.add_argument("--update-manifests", action="store_true")
    args = parser.parse_args()
    if args.data_dir is None:
        from core.paths import AppPaths

        args.data_dir = AppPaths.detect(frozen=False).ambience_dir

    done: list[tuple[Item, Path]] = []
    for item in PACK:
        src = find_original(args.raw_dir, item)
        buf = _load(src)
        dest = local_path(item, args.data_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if item.kind == "ir":
            out = prepare_ir(buf)
            sf.write(str(dest), out.T, TARGET_SR, subtype="PCM_24")
        else:
            out = normalize(make_loop(buf, whole=item.whole), TONE_LUFS if item.tone else BED_LUFS)
            sf.write(str(dest), out.T, TARGET_SR, subtype="PCM_16", format="FLAC")
        lufs = integrated_loudness(out, TARGET_SR)
        peak = 20 * np.log10(float(np.max(np.abs(out))) + 1e-12)
        print(f"{item.resource_id:30s} {out.shape[1] / TARGET_SR:6.1f} s  {lufs:6.1f} LUFS  pico {peak:5.1f} dB  "
              f"{dest.stat().st_size / 1e6:5.1f} MB  {dest}")
        done.append((item, dest))
    if args.update_manifests:
        update_manifests(done)
        print("Manifiestos actualizados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
