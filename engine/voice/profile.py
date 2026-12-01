"""Voice Profile: perfil de voz AUTORIZADO de un hablante.

Qué guarda (y por qué):
- Fragmentos de referencia de su voz real (habla activa, sin saturación, poco
  ruido). Son lo que necesita cualquier modelo generativo: calcula su propia
  representación de la voz a partir de audio; un «embedding» sin modelo
  generativo no sirve para sintetizar nada. Los perfiles creados con IA
  (``engine.voice.creator``) traen la referencia que mejor resultado dio al probarla.
- Huella de hablante (256 números): no genera nada, solo mide parecido. Sirve para
  puntuar lo generado y avisar si en ese punto habla otra persona.
- Calidad medida al crearlo y una muestra para escucharlo.
- Medidas de la voz: timbre (curva por tercios de octava), tono (F0 mediano y
  rango), velocidad (palabras/s), sonoridad y sala. Sirven para integrar las
  correcciones (nivel, timbre, ritmo) y para elegir palabras reutilizables.
- Registro de autorización: quién es el hablante, quién confirma y cuándo.
  Sin esa confirmación expresa no se crea el perfil.

Se guarda en ``<datos>/voice_profiles/<id>/`` con permisos solo para el
usuario (0700/0600). No se envía nada a ningún servidor.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from core.i18n import tr

PROFILE_VERSION = 1
TARGET_SR = 24000  # suficiente para voz y es lo que usan los modelos de clonación habituales
MIN_REFERENCE_S = 10.0
IDEAL_REFERENCE_S = 30.0
MAX_REFERENCE_S = 45.0
MAX_AI_REFERENCE_S = 90.0
SAMPLE_FILE = "muestra.wav"
CONSENT_TEXT = (
    tr("Confirmo que esta voz es la mía o que su titular me ha autorizado expresamente a crear y usar "
    "un perfil de voz para corregir sus propias grabaciones. Las partes generadas quedarán marcadas "
    "como sintéticas.")
)


@dataclass
class Consent:
    statement: str
    speaker: str
    confirmed_by: str
    confirmed_at: str
    relationship: str  # "self" (mi voz) | "authorized" (autorización expresa)


@dataclass
class VoiceProfile:
    id: str
    name: str
    language: str | None
    consent: Consent
    clips: list[dict[str, Any]] = field(default_factory=list)  # {"file", "seconds", "source"}
    stats: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    version: int = PROFILE_VERSION
    engine: str = ""  # modelo con el que se creó y probó (vacío: perfil antiguo, sin optimizar)
    quality: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)
    sample: str | None = None

    @property
    def summary(self) -> str:
        """Frase corta para la interfaz: parecido medido."""
        q = self.quality
        if not q.get("ratio"):
            return tr("{0:.0f} s de referencia").format(self.reference_seconds)
        return tr("parecido {0:.0f} % ({1})").format(q['ratio'] * 100, tr(q.get('grade', '')))

    @property
    def reference_seconds(self) -> float:
        return float(sum(c["seconds"] for c in self.clips))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VoiceProfile:
        d = dict(d)
        d["consent"] = Consent(**d["consent"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# --------------------------------------------------------------------------- medidas


def estimate_f0(mono: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 400.0) -> np.ndarray:
    """F0 por tramas de 40 ms (autocorrelación normalizada); 0 donde no hay sonoridad clara."""
    win = int(0.04 * sr)
    hop = int(0.01 * sr)
    if mono.shape[0] < win:
        return np.zeros(0)
    lo, hi = int(sr / fmax), int(sr / fmin)
    n = 1 + (mono.shape[0] - win) // hop
    out = np.zeros(n)
    energy = np.array([np.mean(mono[i * hop : i * hop + win] ** 2) for i in range(n)])
    gate = np.percentile(energy, 40)
    w = np.hanning(win)
    for i in range(n):
        if energy[i] < gate:
            continue
        x = mono[i * hop : i * hop + win] * w
        x = x - x.mean()
        spec = np.fft.rfft(x, 2 * win)
        ac = np.fft.irfft(np.abs(spec) ** 2)[: win]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.45:
            out[i] = sr / lag
    return out


def voice_stats(samples: np.ndarray, sr: int, *, words: int | None = None, speech_seconds: float | None = None) -> dict[str, Any]:
    from engine.analysis.diagnostics import estimate_rt60
    from engine.audio_types import AudioBuffer
    from engine.dsp.loudness import integrated_loudness
    from engine.dsp.voice_match import voice_profile

    mono = samples.mean(axis=0) if samples.ndim == 2 else samples
    f0 = estimate_f0(mono.astype(np.float64), sr)
    voiced = f0[f0 > 0]
    timbre = voice_profile(AudioBuffer(samples=np.atleast_2d(samples).astype(np.float32), sample_rate=sr))
    lufs = integrated_loudness(np.atleast_2d(samples), sr)
    rt60 = estimate_rt60(mono, sr)
    stats: dict[str, Any] = {
        "f0_median_hz": round(float(np.median(voiced)), 1) if voiced.size else None,
        "f0_p10_hz": round(float(np.percentile(voiced, 10)), 1) if voiced.size else None,
        "f0_p90_hz": round(float(np.percentile(voiced, 90)), 1) if voiced.size else None,
        "loudness_lufs": round(float(lufs), 1) if math.isfinite(lufs) else None,
        "rt60_s": round(float(rt60), 2) if math.isfinite(rt60) else None,
        "timbre": {"centers": timbre["centers"], "levels": timbre["levels"]},
    }
    if words and speech_seconds:
        stats["words_per_second"] = round(words / speech_seconds, 2)
    return stats


# --------------------------------------------------------------------------- selección de referencia


def select_reference_segments(samples: np.ndarray, sr: int, words: list[Any] | None = None,
                              target_s: float = IDEAL_REFERENCE_S) -> list[tuple[float, float]]:
    """Elige los mejores tramos de habla continua (3–12 s) hasta ``target_s`` segundos.

    Puntuación: proporción de habla activa, relación voz/ruido y ausencia de
    saturación. Con palabras (Zen Script) los tramos empiezan y acaban en
    pausas reales; sin ellas, en silencios detectados por energía.
    """
    from engine.zenscript.analysis import compute_features

    feat = compute_features(samples, sr)
    dur = samples.shape[1] / sr
    # Candidatos: tramos entre silencios de ≥ 150 ms.
    sil = feat.silences(0.15)
    edges = [0.0] + [t for s0, s1 in sil for t in (s0, s1)] + [dur]
    phrases = [(a, b) for a, b in zip(edges[0::2], edges[1::2], strict=False) if b - a > 0.6]
    # Agrupar frases contiguas en bloques de 3–12 s.
    blocks: list[tuple[float, float]] = []
    cur: list[float] | None = None
    for a, b in phrases:
        if cur is None:
            cur = [a, b]
        elif b - cur[0] <= 12.0 and a - cur[1] < 0.8:
            cur[1] = b
        else:
            if cur[1] - cur[0] >= 3.0:
                blocks.append((cur[0], cur[1]))
            cur = [a, b]
    if cur is not None and cur[1] - cur[0] >= 3.0:
        blocks.append((cur[0], cur[1]))
    scored = []
    peak_ok = 10 ** (-0.5 / 20)
    for a, b in blocks:
        fa, fb = feat.frame(a), feat.frame(b)
        act = feat.active[fa:fb]
        if act.size == 0:
            continue
        e = feat.energy_db[fa:fb]
        speech = float(np.percentile(e[act], 70)) if act.any() else feat.floor_db
        snr = speech - feat.floor_db
        seg = samples[:, int(a * sr) : int(b * sr)]
        clipped = float(np.mean(np.abs(seg) >= peak_ok))
        score = act.mean() * min(1.0, snr / 40.0) * (0.0 if clipped > 1e-4 else 1.0)
        scored.append((score, a, b))
    scored.sort(reverse=True)
    chosen, total = [], 0.0
    for score, a, b in scored:
        if score <= 0.2 or total >= target_s:
            break
        a0, b0 = max(0.0, a - 0.05), min(dur, b + 0.1)
        chosen.append((a0, b0))
        total += b0 - a0
    return sorted(chosen)


# --------------------------------------------------------------------------- almacén


def profiles_dir(paths: Any) -> Path:
    return Path(paths.data_root or paths.app_root) / "voice_profiles"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _safe(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name.strip())[:40] or "perfil"


class ProfileStore:
    """Crear, listar, renombrar y eliminar perfiles de voz."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)

    def list(self) -> list[VoiceProfile]:
        out = []
        if not self.root.is_dir():
            return out
        for meta in sorted(self.root.glob("*/profile.json")):
            try:
                out.append(VoiceProfile.from_dict(json.loads(meta.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return sorted(out, key=lambda p: p.created_at)

    def get(self, profile_id: str) -> VoiceProfile | None:
        meta = self.root / profile_id / "profile.json"
        if not meta.is_file():
            return None
        return VoiceProfile.from_dict(json.loads(meta.read_text(encoding="utf-8")))

    def clip_paths(self, profile: VoiceProfile) -> list[Path]:
        return [self.root / profile.id / c["file"] for c in profile.clips]

    def create(self, *, name: str, speaker: str, confirmed_by: str, relationship: str, consent_given: bool,
               segments: list[tuple[np.ndarray, int, str]], language: str | None = None,
               words: int | None = None, speech_seconds: float | None = None, engine: str = "",
               quality: dict[str, Any] | None = None, embedding: np.ndarray | None = None,
               sample: tuple[np.ndarray, int] | None = None,
               max_seconds: float = MAX_REFERENCE_S) -> VoiceProfile:
        """``segments``: (audio [canales, muestras], frecuencia, origen). Exige autorización expresa."""
        if not consent_given:
            raise PermissionError(tr("Sin la confirmación expresa de autorización no se puede crear un perfil de voz."))
        if relationship not in ("self", "authorized"):
            raise ValueError(tr("Indica si la voz es tuya o si tienes autorización expresa del hablante."))
        if not name.strip() or not speaker.strip() or not confirmed_by.strip():
            raise ValueError(tr("Faltan el nombre del perfil, el hablante o quién confirma la autorización."))
        from engine.audio_resampler import resample_audio
        from engine.audio_types import AudioBuffer

        clips_audio = []
        for audio, sr, source in segments:
            buf = AudioBuffer(samples=np.atleast_2d(audio).mean(axis=0, keepdims=True).astype(np.float32),
                              sample_rate=sr)
            if sr != TARGET_SR:
                buf = resample_audio(buf, TARGET_SR)
            clips_audio.append((buf.samples, source))
        total = sum(a.shape[1] for a, _ in clips_audio) / TARGET_SR
        if total < MIN_REFERENCE_S:
            raise ValueError(tr("Hacen falta al menos {0:.0f} s de voz limpia; hay {1:.1f} s.").format(MIN_REFERENCE_S, total))

        self._ensure_root()
        pid = f"{_safe(name)}-{uuid.uuid4().hex[:8]}"
        folder = self.root / pid
        folder.mkdir()
        os.chmod(folder, 0o700)
        clips = []
        budget = max_seconds * TARGET_SR
        for i, (audio, source) in enumerate(clips_audio):
            if budget <= 0:
                break
            audio = audio[:, : int(budget)]
            budget -= audio.shape[1]
            fname = f"ref_{i:02d}.wav"
            sf.write(str(folder / fname), audio.T, TARGET_SR, subtype="PCM_16")
            os.chmod(folder / fname, 0o600)
            clips.append({"file": fname, "seconds": round(audio.shape[1] / TARGET_SR, 2), "source": source})
        all_audio = np.concatenate([sf.read(str(folder / c["file"]), dtype="float32", always_2d=True)[0].T
                                    for c in clips], axis=1)
        now = _now()
        profile = VoiceProfile(
            id=pid, name=name.strip(), language=language,
            consent=Consent(CONSENT_TEXT, speaker.strip(), confirmed_by.strip(), now, relationship),
            clips=clips, stats=voice_stats(all_audio, TARGET_SR, words=words, speech_seconds=speech_seconds),
            created_at=now, updated_at=now, engine=engine, quality=dict(quality or {}),
            embedding=[round(float(v), 5) for v in embedding] if embedding is not None else [],
        )
        if sample is not None:
            target = folder / SAMPLE_FILE
            sf.write(str(target), np.asarray(sample[0], dtype=np.float32), int(sample[1]), subtype="PCM_16")
            os.chmod(target, 0o600)
            profile.sample = SAMPLE_FILE
        self._write(profile)
        return profile

    def sample_path(self, profile: VoiceProfile) -> Path | None:
        if not profile.sample:
            return None
        path = self.root / profile.id / profile.sample
        return path if path.is_file() else None

    def voice_audio(self, profile: VoiceProfile) -> np.ndarray:
        """Referencia del perfil para el modelo: mono a 16 kHz, nivel fijo, tramos unidos con fundidos."""
        from engine.voice.patcher import mono16, to_model_level

        fade = int(0.01 * TARGET_SR)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        parts = []
        for path in self.clip_paths(profile):
            x = sf.read(str(path), dtype="float32", always_2d=True)[0].mean(axis=1)
            if x.shape[0] > 4 * fade:
                x[:fade] *= ramp
                x[-fade:] *= ramp[::-1]
                parts.append(x)
        if not parts:
            raise ValueError(tr("El perfil de voz no tiene audio de referencia."))
        joined, _ = to_model_level(np.concatenate(parts), TARGET_SR)
        return mono16(joined[None, :], TARGET_SR).samples[0]

    def rename(self, profile_id: str, new_name: str) -> VoiceProfile:
        profile = self.get(profile_id)
        if profile is None:
            raise KeyError(profile_id)
        if not new_name.strip():
            raise ValueError(tr("El nombre no puede estar vacío."))
        profile.name = new_name.strip()
        profile.updated_at = _now()
        self._write(profile)
        return profile

    def delete(self, profile_id: str) -> None:
        folder = self.root / profile_id
        if folder.is_dir() and folder.parent == self.root:
            shutil.rmtree(folder)

    def _write(self, profile: VoiceProfile) -> None:
        meta = self.root / profile.id / "profile.json"
        tmp = meta.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(meta)
