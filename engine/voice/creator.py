"""Crear el perfil de voz a partir de una grabación, con IA y midiendo el resultado.

1. **Escuchar**: se parte la grabación en tramos de habla entre pausas y se mide cada uno
   (relación voz/ruido, saturación, seguridad de la transcripción, huella de hablante).
2. **Separar voces**: si hablan varias personas, cada una por su lado.
3. **Elegir referencia**: los tramos más limpios y más representativos de esa voz.
4. **Optimizar**: se prueban varias referencias diciendo frases de la propia grabación y se
   compara cada resultado con la voz real. Se queda la que más se parece.
5. **Informar**: el parecido que se enseña es el medido, comparado con cuánto se parecen entre
   sí dos frases reales de la misma persona.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from engine.voice import speaker
from engine.voice.patcher import VoiceReference, char_error, mono16, spoken, to_model_level

MIN_VOICE_S = 10.0
BLOCK_MIN_S = 2.2
BLOCK_MAX_S = 11.0
MAX_BLOCKS = 90  # tramos que se analizan (repartidos por toda la grabación)
REFERENCE_S = 30.0
REFERENCE_LONG_S = 60.0
VOICE_THRESHOLD = 0.38
LENGTH_COST = 0.0006  # parecido que debe ganar cada segundo de referencia de más
CHECK_SENTENCES = 2
SAMPLE_TEXT = {
    "es": "Hola. Así suena esta voz. A partir de ahora puedes cambiar cualquier palabra de la grabación.",
    "en": "Hello. This is how this voice sounds. From now on you can change any word in the recording.",
}
Progress = Callable[[float, str], None]


@dataclass
class Block:
    """Tramo de habla entre pausas. ``i0``/``i1``: palabras que lo forman (−1 si no hay texto)."""

    start: float
    end: float
    i0: int = -1
    i1: int = -1
    snr_db: float = 0.0
    clipped: bool = False
    confidence: float = 1.0
    embedding: np.ndarray | None = None
    score: float = 0.0

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class VoiceGroup:
    blocks: list[Block]
    embedding: np.ndarray
    cohesion: float

    @property
    def seconds(self) -> float:
        return float(sum(b.seconds for b in self.blocks))


@dataclass
class Analysis:
    blocks: list[Block]
    voices: list[VoiceGroup]
    speech_seconds: float
    notes: list[str] = field(default_factory=list)


@dataclass
class BuiltVoice:
    """Resultado de la creación, antes de guardarse."""

    reference: list[Block]
    embedding: np.ndarray
    quality: dict[str, Any]
    sample: np.ndarray | None  # 48 kHz mono
    sample_rate: int = 48000


class VoiceTooShortError(ValueError):
    """No hay bastante voz limpia."""


# --------------------------------------------------------------------------- 1-2. escuchar y separar


def blocks_from_words(words: list[Any], lo: float = BLOCK_MIN_S, hi: float = BLOCK_MAX_S) -> list[Block]:
    """Tramos que empiezan y acaban en pausas reales, de ``lo`` a ``hi`` segundos."""
    out: list[Block] = []
    i = 0
    while i < len(words):
        best = None
        j = i
        while j < len(words) and words[j].end - words[i].start <= hi:
            if j > i and words[j].start - words[j - 1].end > 0.9:
                break  # una pausa larga dentro del tramo: mejor separarlo
            if words[j].pause_after and words[j].end - words[i].start >= lo:
                best = j
            j += 1
        if best is None:
            i += 1
            continue
        conf = float(np.mean([w.confidence for w in words[i : best + 1]]))
        out.append(Block(words[i].start - 0.06, words[best].end + 0.12, i, best, confidence=conf))
        i = best + 1
    return out


def blocks_from_audio(samples: np.ndarray, sr: int) -> list[Block]:
    """Sin transcripción: tramos entre silencios detectados por energía."""
    from engine.voice.profile import select_reference_segments

    return [Block(a, b) for a, b in select_reference_segments(samples, sr, target_s=10_000.0)]


def analyse(samples: np.ndarray, sr: int, words: list[Any] | None, paths: Any, *, features: Any = None,
            cancel: Any = None, progress: Progress | None = None) -> Analysis:
    """Mide los tramos de habla y separa las voces."""
    from engine.zenscript.analysis import compute_features

    encoder = speaker.get_encoder(paths)
    if encoder is None:
        raise RuntimeError("Falta el medidor de voces (scripts/setup_macos.sh --with-voice-ai).")
    feat = features if features is not None else compute_features(samples, sr)
    blocks = blocks_from_words(words) if words else []
    if sum(b.seconds for b in blocks) < MIN_VOICE_S:  # p. ej. habla sin pausas: por energía
        blocks = blocks_from_audio(samples, sr) or blocks
    dur = samples.shape[1] / sr
    usable: list[Block] = []
    peak_ok = 10 ** (-0.3 / 20)
    for b in blocks:
        b.start, b.end = max(0.0, b.start), min(dur, b.end)
        fa, fb = feat.frame(b.start), feat.frame(b.end)
        act = feat.active[fa:fb]
        if act.size == 0 or act.mean() < 0.35:
            continue
        e = feat.energy_db[fa:fb]
        quiet = e[~act]
        floor = float(np.median(quiet)) if quiet.size >= 8 else feat.floor_db
        b.snr_db = float(np.percentile(e[act], 70)) - floor
        seg = samples[:, int(b.start * sr) : int(b.end * sr)]
        b.clipped = bool(np.mean(np.abs(seg) >= peak_ok) > 1e-4)
        if not b.clipped and b.snr_db > 8.0:
            usable.append(b)
    total = sum(b.seconds for b in usable)
    if total < MIN_VOICE_S:
        raise VoiceTooShortError(
            f"Hacen falta al menos {MIN_VOICE_S:.0f} s de voz limpia y en esta grabación hay {total:.0f} s.")
    if len(usable) > MAX_BLOCKS:
        usable = [usable[i] for i in np.linspace(0, len(usable) - 1, MAX_BLOCKS).round().astype(int)]
    for k, b in enumerate(usable):
        if cancel is not None:
            cancel.raise_if_cancelled()
        b.embedding = encoder.embed(samples[:, int(b.start * sr) : int(b.end * sr)], sr)
        if progress is not None and k % 4 == 0:
            progress(k / len(usable), "Escuchando la voz…")
    voices = _group(usable)
    return Analysis(usable, voices, total)


def _group(blocks: list[Block]) -> list[VoiceGroup]:
    embs = np.stack([b.embedding for b in blocks])
    if len(blocks) == 1:
        labels = np.array([1])
    else:
        from scipy.cluster.hierarchy import fcluster, linkage

        iu = np.triu_indices(len(blocks), 1)
        dist = np.clip(1.0 - (embs @ embs.T)[iu], 0.0, 2.0)
        labels = fcluster(linkage(dist, method="average"), t=1.0 - VOICE_THRESHOLD, criterion="distance")
    groups = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        mean = speaker.centroid(embs[idx])
        groups.append(VoiceGroup([blocks[i] for i in idx], mean, float(np.mean(embs[idx] @ mean))))
    groups.sort(key=lambda g: -g.seconds)
    total = sum(g.seconds for g in groups)
    # Grupos mínimos (risas, músicas, solapes) no son otra persona.
    return [g for g in groups if g.seconds >= max(4.0, 0.06 * total)] or groups[:1]


def voice_at(analysis: Analysis, start: float, end: float) -> int | None:
    """Qué voz habla en un instante (para crear el perfil de quien dice lo seleccionado)."""
    mid = (start + end) / 2
    for k, g in enumerate(analysis.voices):
        if any(b.start <= mid <= b.end for b in g.blocks):
            return k
    return None


# --------------------------------------------------------------------------- 3. referencia


def score_blocks(group: VoiceGroup) -> list[Block]:
    """Ordena los tramos por lo útiles que son como referencia."""
    snrs = np.array([b.snr_db for b in group.blocks])
    top = float(np.percentile(snrs, 90))
    for b in group.blocks:
        like = float(b.embedding @ group.embedding)
        clean = float(np.clip((b.snr_db - top + 18.0) / 18.0, 0.0, 1.0))
        length = float(np.clip(b.seconds / 5.0, 0.4, 1.0))
        b.score = 1.6 * like + 0.5 * clean + 0.3 * length + 0.3 * float(np.clip(b.confidence, 0.0, 1.0))
    return sorted(group.blocks, key=lambda b: -b.score)


def pick_reference(ordered: list[Block], seconds: float, *, skip: set[int] | None = None) -> list[Block]:
    out, total = [], 0.0
    for k, b in enumerate(ordered):
        if skip and k in skip:
            continue
        if total >= seconds:
            break
        out.append(b)
        total += b.seconds
    return out


def reference_audio(samples: np.ndarray, sr: int, blocks: list[Block], *, limit_s: float = 90.0) -> np.ndarray:
    """Referencia que se da al modelo: mono a 16 kHz, nivel fijo, tramos unidos con fundidos cortos."""
    parts = []
    total = 0.0
    n_fade = int(0.01 * sr)
    for b in blocks:
        x = samples[:, int(b.start * sr) : int(b.end * sr)].mean(axis=0).astype(np.float32)
        if x.shape[0] < 4 * n_fade:
            continue
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        x[:n_fade] *= ramp
        x[-n_fade:] *= ramp[::-1]
        parts.append(x)
        total += x.shape[0] / sr
        if total >= limit_s:
            break
    joined, _ = to_model_level(np.concatenate(parts), sr)
    return mono16(joined[None, :], sr).samples[0]


# --------------------------------------------------------------------------- 4-5. optimizar e informar


def natural_similarity(group: VoiceGroup) -> float:
    """Cuánto se parece cada frase real a la media de las demás (dejando fuera la propia)."""
    if len(group.blocks) < 3:
        return float(group.cohesion)
    embs = np.stack([b.embedding for b in group.blocks])
    total = embs.sum(axis=0)
    sims = [speaker.similarity(e, total - e) for e in embs]
    return float(np.mean(sims))


def grade(ratio: float) -> str:
    if ratio >= 0.95:
        return "excelente"
    if ratio >= 0.90:
        return "muy bueno"
    if ratio >= 0.82:
        return "bueno"
    return "mejorable"


@dataclass
class _Probe:
    """Frase real de la grabación que se vuelve a decir para medir el parecido."""

    text: str
    prompt: Any  # AudioBuffer 16 kHz o None
    prompt_text: str
    seconds: float


def _probes(session: Any, group: VoiceGroup, ordered: list[Block], language: str) -> tuple[list[_Probe], set[int]]:
    """Frases de prueba (con su contexto real) y los índices de ``ordered`` que no pueden ser referencia."""
    from engine.voice.spot import build_spot

    if session is None:
        return [], set()
    probes, used = [], set()
    candidates = [k for k, b in enumerate(ordered) if b.i0 > 0 and 2.2 <= b.seconds <= 6.5 and b.confidence > 0.6]
    # No las mejores ni las peores: frases corrientes, repartidas.
    middle = candidates[len(candidates) // 4 :] or candidates
    step = max(1, len(middle) // max(1, CHECK_SENTENCES))
    for k in middle[::step][:CHECK_SENTENCES]:
        b = ordered[k]
        spot = build_spot(session, b.i0, b.i1 + 1)
        level, _ = to_model_level(spot.prompt, session.sample_rate) if spot.has_prompt else (None, 1.0)
        prompt = mono16(level[None, :], session.sample_rate) if level is not None else None
        text = " ".join(session.text_of(w.id) for w in session.words[b.i0 : b.i1 + 1])
        probes.append(_Probe(spoken(text, language), prompt, spoken(spot.prompt_text, language) if prompt else "",
                             b.seconds))
        used.add(k)
    return probes, used


def build(paths: Any, samples: np.ndarray, sr: int, analysis: Analysis, voice_index: int, language: str, *,
          session: Any = None, cancel: Any = None, progress: Progress | None = None) -> BuiltVoice:
    """Elige la mejor referencia midiendo, y prepara una muestra."""
    from engine.audio_types import AudioBuffer
    from models.voice_ai import SpeechJob, generate, release_memory

    def report(frac: float, msg: str) -> None:
        if progress is not None:
            progress(frac, msg)
        if cancel is not None:
            cancel.raise_if_cancelled()

    group = analysis.voices[voice_index]
    if group.seconds < MIN_VOICE_S:
        raise VoiceTooShortError(
            f"De esta voz solo hay {group.seconds:.0f} s limpios; hacen falta al menos {MIN_VOICE_S:.0f} s.")
    ordered = score_blocks(group)
    natural = natural_similarity(group)
    probes, held = _probes(session, group, ordered, language)
    if group.seconds - sum(ordered[k].seconds for k in held) < MIN_VOICE_S:
        probes, held = [], set()  # grabación corta: todo hace falta como referencia

    options: list[tuple[str, list[Block]]] = [("base", pick_reference(ordered, REFERENCE_S, skip=held))]
    if group.seconds > REFERENCE_S * 1.5:
        options.append(("larga", pick_reference(ordered, REFERENCE_LONG_S, skip=held)))
        varied = sorted(ordered, key=lambda b: b.start)
        step = max(1, int(len(varied) * 6.0 / max(6.0, REFERENCE_S)))
        spread = [b for k, b in enumerate(varied) if k % max(1, step) == 0 and ordered.index(b) not in held]
        options.append(("repartida", pick_reference(sorted(spread, key=lambda b: -b.score), REFERENCE_S)))
    release_memory(paths)

    encoder = speaker.get_encoder(paths)
    results: list[tuple[float, float, str, list[Block], list[float]]] = []
    for n, (label, blocks) in enumerate(options):
        report(0.08 + 0.72 * n / len(options), f"Aprendiendo la voz… ({n + 1} de {len(options)})")
        ref = AudioBuffer(samples=reference_audio(samples, sr, blocks)[None, :], sample_rate=16000)
        sims: list[float] = []
        errors: list[float] = []
        tests = [(p.text, p.prompt, p.prompt_text, p.seconds * 1.9 + 1.5) for p in probes] or \
            [(SAMPLE_TEXT.get(language, SAMPLE_TEXT["es"]), None, "", 14.0)]
        for text, prompt, prompt_text, limit in tests:
            takes = generate(paths, [SpeechJob(text, (11, 12), prompt_text, max_seconds=limit,
                                               check_words=tuple(text.split()))],
                             reference=ref, prompt=prompt, language=language, cancel_token=cancel)
            for t in takes:
                sims.append(speaker.similarity(encoder.embed(t.audio, t.sample_rate), group.embedding))
                if t.words is not None:
                    errors.append(char_error(text, t.heard))
        results.append((float(np.mean(sims)), float(np.min(sims)), label, blocks, errors))
    # A igualdad, gana la referencia corta: cada segundo de referencia se paga en cada cambio.
    results.sort(key=lambda r: -(r[0] + 0.3 * r[1] - LENGTH_COST * sum(b.seconds for b in r[3])))
    best = results[0]

    report(0.82, "Preparando una muestra…")
    text = SAMPLE_TEXT.get(language, SAMPLE_TEXT["es"])
    ref = AudioBuffer(samples=reference_audio(samples, sr, best[3])[None, :], sample_rate=16000)
    takes = generate(paths, [SpeechJob(text, (21, 22), max_seconds=14.0)], reference=ref, cancel_token=cancel)
    takes.sort(key=lambda t: -speaker.similarity(encoder.embed(t.audio, t.sample_rate), group.embedding))
    sample = takes[0].audio if takes else None

    errors = best[4]
    ratio = float(np.clip(best[0] / max(0.2, natural), 0.0, 1.0))
    quality = {
        "similarity": round(best[0], 4),
        "natural": round(natural, 4),
        "ratio": round(ratio, 4),
        "grade": grade(ratio),
        "reference": best[2],
        "tested": [{"reference": r[2], "similarity": round(r[0], 4)} for r in results],
        "pronunciation_error": round(float(np.mean(errors)), 4) if errors else None,
        "in_context": bool(probes),
        "voice_seconds": round(group.seconds, 1),
        "snr_db": round(float(np.median([b.snr_db for b in best[3]])), 1),
        "voices_found": len(analysis.voices),
    }
    report(1.0, "Perfil listo")
    return BuiltVoice(best[3], group.embedding, quality, sample)


def voice_reference(samples16: np.ndarray, embedding: np.ndarray | None, language: str, cfg: float = 2.0) -> VoiceReference:
    return VoiceReference(audio=np.asarray(samples16, dtype=np.float32), embedding=embedding, language=language, cfg=cfg)
