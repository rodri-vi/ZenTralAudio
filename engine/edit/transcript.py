"""Edición por texto: transcripción con tiempos, muletillas, silencios y cortes.

Los cortes se aplican sobre el audio original con fundidos cortos (10 ms) en
cada unión para que no se oigan clics, y los tiempos de las palabras se
recalculan para que la transcripción siga sincronizada tras editar.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

import numpy as np

# Muletillas por defecto: solo sonidos de duda, que nunca son palabras con
# significado. El usuario puede añadir otras ("o sea", "bueno", "doncs"...).
DEFAULT_FILLERS = {
    "es": ["eh", "ehm", "em", "emm", "mm", "mmm", "hmm", "ah", "uh", "um"],
    "ca": ["eh", "ehm", "em", "emm", "mm", "mmm", "hmm", "ah", "uh", "um"],
    "en": ["uh", "um", "umm", "er", "erm", "hmm", "mm", "mmm", "ah", "eh"],
}

# Muletillas que también son palabras normales: solo cuentan cuando van sueltas (ver zenscript/disfluency.py).
DISCOURSE_FILLERS = {
    "es": ["bueno", "pues", "o sea", "este", "vale", "en plan", "digamos", "y nada", "y bueno", "pues nada", "pues eso",
           "a ver", "sabes", "no", "como te digo", "y tal"],
    "ca": ["bueno", "doncs", "o sigui", "vale", "en plan", "diguem", "i res", "i bueno", "a veure", "saps", "oi"],
    "en": ["like", "you know", "I mean", "well", "so", "right", "okay", "basically", "actually"],
}


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0
    drawn: bool = False  # arrastrada: se sostiene más de lo normal


@dataclass
class EditPlan:
    cuts: list[tuple[float, float]] = field(default_factory=list)
    filler_indices: list[int] = field(default_factory=list)
    silences: int = 0

    @property
    def removed_seconds(self) -> float:
        return float(sum(b - a for a, b in self.cuts))


def normalize_token(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w\s]", "", text).strip()


def parse_filler_list(text: str) -> list[str]:
    return [normalize_token(item) for item in text.split(",") if normalize_token(item)]


def find_fillers(words: list[Word], fillers: list[str]) -> list[list[int]]:
    """Grupos de índices de palabra que forman una muletilla (admite varias palabras)."""
    phrases = sorted({tuple(f.split()) for f in fillers if f}, key=len, reverse=True)
    tokens = [normalize_token(w.text) for w in words]
    found: list[list[int]] = []
    i = 0
    while i < len(tokens):
        for phrase in phrases:
            n = len(phrase)
            if tuple(tokens[i : i + n]) == phrase:
                found.append(list(range(i, i + n)))
                i += n
                break
        else:
            i += 1
    return found


def plan_edit(
    words: list[Word],
    duration: float,
    *,
    fillers: list[str],
    remove_fillers: bool = True,
    shorten_silences: bool = True,
    max_silence: float = 1.0,
    keep_silence: float = 0.4,
) -> EditPlan:
    plan = EditPlan()
    cuts: list[tuple[float, float]] = []
    if remove_fillers:
        for group in find_fillers(words, fillers):
            first, last = words[group[0]], words[group[-1]]
            # Se corta desde el final de la palabra anterior para no dejar un hueco doble.
            prev_end = words[group[0] - 1].end if group[0] > 0 else 0.0
            start = max(prev_end, first.start - 0.05)
            end = min(last.end + 0.05, words[group[-1] + 1].start if group[-1] + 1 < len(words) else duration)
            if end > start:
                cuts.append((start, end))
                plan.filler_indices.extend(group)
    if shorten_silences and keep_silence < max_silence:
        edges = [0.0] + [t for w in words for t in (w.start, w.end)] + [duration]
        for gap_start, gap_end in zip(edges[0::2], edges[1::2], strict=False):
            if gap_end - gap_start > max_silence:
                half = keep_silence / 2.0
                cuts.append((gap_start + half, gap_end - half))
                plan.silences += 1
    plan.cuts = merge_intervals(cuts)
    return plan


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def apply_cuts(samples: np.ndarray, sample_rate: int, cuts: list[tuple[float, float]],
               fade_ms: float = 10.0) -> np.ndarray:
    """Elimina los intervalos y une los trozos con fundidos de igual potencia."""
    if not cuts:
        return samples.copy()
    total = samples.shape[1]
    fade = max(1, int(sample_rate * fade_ms / 1000.0))
    keep: list[tuple[int, int]] = []
    cursor = 0
    for start, end in merge_intervals(cuts):
        a, b = int(round(start * sample_rate)), int(round(end * sample_rate))
        a, b = max(cursor, min(a, total)), max(cursor, min(b, total))
        if a > cursor:
            keep.append((cursor, a))
        cursor = b
    if cursor < total:
        keep.append((cursor, total))
    if not keep:
        return samples[:, :0].copy()
    out = samples[:, keep[0][0] : keep[0][1]].astype(np.float32, copy=True)
    t = np.linspace(0.0, np.pi / 2, fade, dtype=np.float32)
    fade_out, fade_in = np.cos(t), np.sin(t)
    for a, b in keep[1:]:
        piece = samples[:, a:b].astype(np.float32, copy=True)
        n = min(fade, out.shape[1], piece.shape[1])
        if n > 0:
            out[:, -n:] = out[:, -n:] * fade_out[-n:] + piece[:, :n] * fade_in[:n]
            piece = piece[:, n:]
        out = np.concatenate([out, piece], axis=1)
    return out


def remap_words(words: list[Word], cuts: list[tuple[float, float]], fade_ms: float = 10.0) -> list[Word]:
    """Tiempos de las palabras que siguen en el audio editado (las cortadas desaparecen)."""
    cuts = merge_intervals(cuts)
    overlap = fade_ms / 1000.0
    result = []
    for w in words:
        if any(a <= (w.start + w.end) / 2 < b for a, b in cuts):
            continue
        shift_start = sum(b - a for a, b in cuts if b <= w.start)
        shift_end = sum(b - a for a, b in cuts if b <= w.end)
        joins_before = sum(1 for a, b in cuts if b <= w.start)
        result.append(replace(w, start=max(0.0, w.start - shift_start - overlap * joins_before),
                              end=max(0.0, w.end - shift_end - overlap * joins_before)))
    return result


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_text(words: list[Word]) -> str:
    text = "".join(w.text if w.text.startswith((" ", "'")) else " " + w.text for w in words).strip()
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


def to_srt(words: list[Word], max_chars: int = 42, max_seconds: float = 4.0) -> str:
    """Subtítulos agrupando palabras en líneas cortas (≤ 42 caracteres, ≤ 4 s)."""
    blocks, current = [], []
    for w in words:
        candidate = to_text(current + [w])
        if current and (len(candidate) > max_chars or w.end - current[0].start > max_seconds):
            blocks.append(current)
            current = []
        current.append(w)
        if w.text.strip().endswith((".", "?", "!")):
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    lines = []
    for i, block in enumerate(blocks, 1):
        lines += [str(i), f"{_srt_time(block[0].start)} --> {_srt_time(block[-1].end)}", to_text(block), ""]
    return "\n".join(lines)
