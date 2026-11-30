"""Comprueba palabra por palabra una transcripción literal y completa lo que falte, oyendo el audio.

Trabaja sobre un bloque corto con un modelo fonético (CTC). El motor de transcripción entiende bien pero tiende
a escribir lo que se quiso decir; el fonético no entiende nada, pero da el instante de cada letra. Con él:
- se elige entre las distintas lecturas del motor lo que mejor casa con el audio;
- se quita lo que cae en silencio (invenciones del motor);
- se buscan tramos con voz que ninguna palabra explica (principios de palabra repetidos, muletillas) y se
  oyen **aislados**: dentro de la frase, el modelo los calla porque espera la palabra entera;
- se mide cuánto se sostiene cada sonido (palabras arrastradas) y si a mitad cambia a un «eh» o un «mmm».

NumPy puro: ``hear(clips)`` da las emisiones (log-probabilidades cada 20 ms).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import literal_audio as la
import literal_text as lt
import numpy as np

FRAME_S = 0.02
LEAD_S = 0.14  # voz sin letras antes de la primera: el pico de una letra llega tarde
GAP_S = 0.20  # voz sin letras entre dos: más que esto no lo explica una sílaba normal
TAIL_S = 0.16  # voz tras la última letra antes de pensar que se sostiene
MIN_STRETCH_S = 0.12
DRAWN_S = 0.30  # vocal (o nasal) final sostenida
DRAWN_END_S = 0.42  # a final de frase es normal alargar algo más
DRAWN_INSIDE_S = 0.34
MIN_SCORE = 0.30
SOUNDS = "aeiouáéíóúàèòïüy"
NASALS = "mn"
PLAIN = {**dict(zip("áéíóúàèòïüy", "aeiouaeoiui", strict=True)), "n": "m"}


@dataclass
class Item:
    """Una palabra de la transcripción con sus letras en el tiempo (s dentro del bloque)."""

    text: str
    start: float = 0.0
    end: float = 0.0
    score: float = 0.0
    letters: list[tuple[str, float, float]] = field(default_factory=list)  # (letra, instante, probabilidad)
    drawn: bool = False
    added: bool = False  # no estaba en la lectura del motor


@dataclass
class Block:
    audio: np.ndarray
    emissions: np.ndarray
    db: np.ndarray
    threshold: float
    vocab: dict[str, int]
    blank: int
    letters_of: Callable[[str], str]  # texto que se alinea (números en letra, minúsculas)
    hear: Callable[[list[np.ndarray]], list[np.ndarray]]
    language: str
    reread: Callable[[float, float], list[str]] | None = None  # volver a transcribir un tramo

    @property
    def duration(self) -> float:
        return self.audio.shape[0] / la.SR

    def loud(self, t: float) -> bool:
        k = int(round(t / la.HOP_S))
        a, b = max(0, k - 2), min(self.db.size, k + 3)
        return bool(b > a and self.db[a:b].max() > self.threshold)


# --------------------------------------------------------------------------- alineación


def forced_align(logp: np.ndarray, targets: list[int], blank: int) -> list[tuple[int, int, float]] | None:
    from ctc_check_mlx import forced_align as align

    return align(logp, targets, blank)


def align(block: Block, words: list[str]) -> list[Item]:
    """Instante de cada letra de ``words`` en el bloque."""
    sep = block.vocab.get("|")
    targets: list[int] = []
    owner: list[tuple[int, str] | None] = []
    for i, word in enumerate(words):
        chars = [ch for ch in block.letters_of(word) if ch in block.vocab or ch == " "]
        if not any(ch != " " for ch in chars):
            continue
        if targets and sep is not None:
            targets.append(sep)
            owner.append(None)
        for ch in chars:
            if ch == " ":
                if sep is not None:
                    targets.append(sep)
                    owner.append(None)
                continue
            targets.append(block.vocab[ch])
            owner.append((i, ch))
    items = [Item(w) for w in words]
    spans = forced_align(block.emissions, targets, block.blank) if targets else None
    if spans is None:
        return items
    ratio = block.duration / max(1, block.emissions.shape[0])
    for (a, _b, p), own in zip(spans, owner, strict=True):
        if own is not None:
            items[own[0]].letters.append((own[1], a * ratio, p))
    for it in items:
        if it.letters:
            it.start = max(0.0, it.letters[0][1] - 0.04)
            it.end = it.letters[-1][1] + 0.06
            it.score = float(np.mean([p for _c, _t, p in it.letters]))
    return items


def worth(items: list[Item]) -> float:
    """Cuánto casa una lectura con el audio: letras que suenan, menos las que no."""
    return float(sum((it.score - 0.35) * max(1, len(it.letters)) for it in items))


def best_reading(block: Block, readings: list[list[str]], plain: list[str], *, rounds: int = 2) -> list[Item]:
    """Mezcla de lecturas que mejor casa: se parte de la mejor y se prueban los cambios de las demás.

    ``plain`` es la lectura sin ejemplos de estilo: entiende igual de bien pero se come lo repetido, así que
    puede cambiar o añadir palabras (a veces las literales se saltan una frase), nunca quitarlas.
    """
    readings = [r for r in readings if r]
    if not readings:
        return align(block, plain)
    aligned = [align(block, r) for r in readings]
    k = int(np.argmax([worth(a) for a in aligned]))
    words, items, value = list(readings[k]), aligned[k], worth(aligned[k])
    for _ in range(rounds):
        changed = False
        for other in [*readings, plain]:
            for i0, i1, new in reversed(lt.variants(words, other)):
                if other is plain and len(new) < i1 - i0:
                    continue
                trial = words[:i0] + new + words[i1:]
                got = align(block, trial)
                v = worth(got)
                if v > value + 0.2:
                    words, items, value, changed = trial, got, v, True
        if not changed:
            break
    return items


# --------------------------------------------------------------------------- palabras cortas mal oídas

SMALL = {
    "es": "el la los las un una en de a y o que se es no lo le me te su mi al del con por si ya",
    "ca": "el la els les un una en de a i o que es no ho li em et al del amb per si ja",
    "en": "the a an in of to and or that is it he she we i you on at for by as so no my",
}


def small_words(block: Block, items: list[Item]) -> list[Item]:
    """«en» por «el» y parecidos: el motor los deduce del sentido; si otra palabra corta suena mucho mejor, es esa."""
    words = [it.text for it in items]
    n = block.emissions.shape[0]
    ratio = block.duration / max(1, n)
    known = set(SMALL.get(block.language, "").split())
    changed = False
    for k, it in enumerate(items):
        if lt.normal(it.text) not in known or not it.letters or it.score >= 0.65:
            continue
        lo, hi = max(0, k - 2), min(len(items), k + 3)
        f0 = max(0, int((min(items[j].start for j in range(lo, hi) if items[j].letters) - 0.1) / ratio))
        f1 = min(n, int((max(items[j].end for j in range(lo, hi) if items[j].letters) + 0.15) / ratio) + 1)
        base = _local(block, words[lo:hi], f0, f1, range(k - lo, k - lo + 1))
        if base is None:
            continue
        best = (base[0] + 0.6, "")
        for other in known:
            if other == lt.normal(it.text):
                continue
            got = _local(block, [*words[lo:k], other, *words[k + 1 : hi]], f0, f1, range(k - lo, k - lo + 1))
            if got is not None and got[1] >= 0.8 and got[0] > best[0]:
                best = (got[0], other)
        if best[1]:
            tail = it.text[len(it.text.rstrip(".,;:!?")):]
            words[k] = best[1] + tail
            changed = True
    return align(block, words) if changed else items


# --------------------------------------------------------------------------- lo que se dijo dos veces


def _targets(block: Block, words: list[str]) -> tuple[list[int], list[int | None]]:
    sep = block.vocab.get("|")
    targets: list[int] = []
    owner: list[int | None] = []
    for i, word in enumerate(words):
        chars = [c for c in block.letters_of(word) if c in block.vocab]
        if not chars:
            continue
        if targets and sep is not None:
            targets.append(sep)
            owner.append(None)
        targets += [block.vocab[c] for c in chars]
        owner += [i] * len(chars)
    return targets, owner


def _local(block: Block, words: list[str], f0: int, f1: int, new: range) -> tuple[float, float] | None:
    """(valor de todas, confianza de las nuevas) alineando ``words`` en las tramas ``[f0, f1)``."""
    targets, owner = _targets(block, words)
    spans = forced_align(block.emissions[f0:f1], targets, block.blank)
    if spans is None:
        return None
    score: dict[int, list[float]] = {}
    for (_a, _b, p), k in zip(spans, owner, strict=True):
        if k is not None:
            score.setdefault(k, []).append(p)
    value = sum((np.mean(v) - 0.35) * len(v) for v in score.values())
    fresh = [p for k in new for p in score.get(k, [])]
    return float(value), float(np.mean(fresh)) if fresh else 0.0


def said_twice(block: Block, items: list[Item]) -> list[Item]:
    """Repeticiones y palabras empezadas dos veces que el modelo fonético oye y el motor no ha escrito."""
    n = block.emissions.shape[0]
    ratio = block.duration / max(1, n)
    words = [it.text for it in items]
    k = 0
    while k < len(items):
        here = items[k]
        letters = block.letters_of(words[k]).split(" ")[0]
        if not here.letters or not letters:
            k += 1
            continue
        lo, hi = max(0, k - 2), min(len(items), k + 3)
        t0 = min((items[j].start for j in range(lo, hi) if items[j].letters), default=here.start)
        t1 = max((items[j].end for j in range(lo, hi) if items[j].letters), default=here.end)
        f0, f1 = max(0, int((t0 - 0.1) / ratio)), min(n, int((t1 + 0.15) / ratio) + 1)
        around = words[lo:hi]
        base = _local(block, around, f0, f1, range(0))
        if base is None:
            k += 1
            continue
        best: tuple[float, list[str]] | None = None
        options = [[f"{letters[:m]}-"] for m in range(2, min(5, len(letters)))] + [[words[k]]]
        if k + 1 < len(items):
            options.append([words[k], words[k + 1]])
        same = [lt.normal(w) for w in words]
        options = [o for o in options if same[max(0, k - len(o)) : k] != [lt.normal(w) for w in o]
                   and same[k + len(o) : k + 2 * len(o)] != [lt.normal(w) for w in o]]  # ya está repetido
        for new in options:
            at = k - lo
            got = _local(block, around[:at] + new + around[at:], f0, f1, range(at, at + len(new)))
            size = sum(len(block.letters_of(w)) for w in new)
            if got is None or got[1] < 0.5 or got[0] < base[0] + 0.3 * size:
                continue
            if best is None or got[0] > best[0]:
                best = (got[0], new)
        if best is None:
            k += 1
            continue
        new = [lt.base_form(w).strip(".;:!?¿¡\"") for w in best[1]]
        words[k:k] = new
        items = align(block, words)
        for j in range(k, k + len(new)):
            items[j].added = True
        k += len(new) + len(best[1])
    return items


# --------------------------------------------------------------------------- oír un tramo aislado


def _pad(x: np.ndarray) -> np.ndarray:
    z = np.zeros(int(0.1 * la.SR), dtype=np.float32)
    return np.concatenate([z, x.astype(np.float32), z])


def log_likelihood(logp: np.ndarray, targets: list[int], blank: int) -> float:
    """log P(texto | audio) sumando todos los alineamientos CTC."""
    if not targets:
        return float(logp[:, blank].sum())
    labels = np.full(2 * len(targets) + 1, blank)
    labels[1::2] = targets
    s = labels.size
    a = np.full(s, -np.inf)
    a[0], a[1] = logp[0, labels[0]], logp[0, labels[1]]
    skip = np.zeros(s, dtype=bool)
    skip[3::2] = labels[3::2] != labels[1:-2:2]
    for t in range(1, logp.shape[0]):
        p1 = np.r_[-np.inf, a[:-1]]
        p2 = np.where(skip, np.r_[-np.inf, -np.inf, a[:-2]], -np.inf)
        a = np.logaddexp(np.logaddexp(a, p1), p2) + logp[t, labels]
    return float(np.logaddexp(a[-1], a[-2]))


def greedy(block: Block, logp: np.ndarray) -> str:
    names = {i: t for t, i in block.vocab.items()}
    best = logp.argmax(axis=1)
    keep = np.r_[True, best[1:] != best[:-1]] & (best != block.blank)
    return "".join(names.get(int(i), "") for i in best[keep]).replace("|", " ").strip()


def sound_class(block: Block, logp: np.ndarray) -> str:
    """Qué sonido sostenido es: una vocal o «m»."""
    n = np.log(max(1, logp.shape[0]))
    score: dict[str, float] = {}
    for ch, idx in block.vocab.items():
        if len(ch) == 1 and (ch in SOUNDS or ch in NASALS):
            key = PLAIN.get(ch, ch)
            v = float(np.logaddexp.reduce(logp[:, idx]) - n)
            score[key] = np.logaddexp(score.get(key, -np.inf), v)
    return max(score, key=score.get) if score else ""


def filler_for(sound: str, language: str) -> str:
    if sound == "m":
        return "mmm"
    if language == "en":
        return "uh"
    return {"e": "eh", "a": "ah"}.get(sound, "eh")


# --------------------------------------------------------------------------- tramos que nada explica


@dataclass
class Stretch:
    """Voz que ninguna letra explica. ``carry``: letra anterior que puede seguir sonando al principio."""

    start: float
    end: float
    carry: str = ""


def unexplained(block: Block, items: list[Item]) -> list[Stretch]:
    marks = sorted((t, c) for it in items for c, t, p in it.letters if p >= MIN_SCORE or it.score >= MIN_SCORE)
    isl = la.islands(block.db, block.threshold)
    out: list[Stretch] = []
    for a, b in isl:
        inside = [m for m in marks if a - 0.06 <= m[0] <= b + 0.06]
        if not inside:
            if b - a >= MIN_STRETCH_S:
                out.append(Stretch(a, b))
            continue
        if inside[0][0] - a >= LEAD_S + 0.04:  # antes de la primera letra
            out.append(Stretch(a, inside[0][0] - 0.02))
        ends = [(t0, c0, t1) for (t0, c0), (t1, _c1) in zip(inside, inside[1:], strict=False)] + [(*inside[-1], b)]
        for k, (t0, c0, t1) in enumerate(ends):
            last = k == len(ends) - 1
            if t1 - t0 < (TAIL_S + 0.06 if last else GAP_S + 0.06):
                continue
            start, end = t0 + 0.06, t1 if last else t1 - 0.05
            x = block.audio[int(t0 * la.SR) : int(end * la.SR)]
            if c0 in SOUNDS or c0 in NASALS:
                change = la.change_point(x, hold=4)
                if change is None:
                    continue  # el mismo sonido, sostenido: ya se mide aparte
                start = max(start, t0 + change - 0.04)
            if end - start >= MIN_STRETCH_S - 0.02:
                out.append(Stretch(start, end, c0))
    return out


def restarts(block: Block, items: list[Item]) -> None:
    """Palabra que se corta, se calla un instante y vuelve a empezar: «de- decíamos».

    El alineador reparte sus letras entre los dos intentos. Se comprueba oyendo aislado el segundo: si ahí se
    entiende la palabra entera, lo de antes era un comienzo fallido.
    """
    isl = la.islands(block.db, block.threshold)
    k = 0
    while k < len(items):
        it = items[k]
        for j in range(1, len(it.letters)):
            (_c0, t0, _p0), (_c1, t1, _p1) = it.letters[j - 1], it.letters[j]
            gap = next(((a, b) for (_x, a), (b, _y) in zip(isl, isl[1:], strict=False)
                        if t0 - 0.05 <= a <= t1 and a < b <= t1 + 0.02 and b - a >= 0.05), None)
            if t1 - t0 < 0.14 or gap is None:
                continue
            end = min(block.duration, it.end + 0.06)
            clip = block.audio[int(max(0.0, gap[1] - 0.03) * la.SR) : int(end * la.SR)]
            if clip.shape[0] < int(0.12 * la.SR):
                continue
            logp = block.hear([_pad(clip)])[0]
            word = block.letters_of(it.text).split(" ")[0]
            whole = log_likelihood(logp, [block.vocab[c] for c in word if c in block.vocab], block.blank)
            rest = log_likelihood(logp, [block.vocab[c] for c in word[j:] if c in block.vocab], block.blank)
            if whole < rest + 1.0 or j >= len(word):
                continue
            part = Item(f"{word[:j]}-", it.start, gap[0], it.score, it.letters[:j], added=True)
            it.letters = [(c, max(t, gap[1] + 0.04), p) for c, t, p in it.letters]
            it.start = gap[1]
            items.insert(k, part)
            k += 1
            break
        k += 1


CROPS = ((0.0, 0.0), (0.03, 0.03), (0.06, 0.0), (0.0, 0.05))  # márgenes con que se oye un tramo


def letter_score(logp: np.ndarray, targets: list[int], blank: int) -> float:
    spans = forced_align(logp, targets, blank)
    return float(np.mean([p for _a, _b, p in spans])) if spans else 0.0


def _piece_prior(piece: str) -> float:
    """Ventaja de un trozo de palabra: cuanto más corto, mejor; suele acabar en vocal («de-», «gra-»)."""
    if len(piece) < 2:
        return -2.0
    return -0.2 - 1.6 * (len(piece) - 2) + (1.2 if piece[-1] in SOUNDS else 0.0)


@dataclass
class Heard:
    text: str
    kind: str  # "word" (la de antes o la de después), "fragment", "filler"


def explain(block: Block, items: list[Item], stretch: Stretch, nxt: int) -> Heard | None:
    """Qué se dice en un tramo suelto, oyéndolo aislado. ``None``: nada (respiración, golpe, ruido).

    Se oye con varios recortes y se suman: con uno solo, 20 ms de la palabra vecina cambian lo que se entiende.
    """
    a, b = stretch.start, stretch.end
    carry = [block.vocab[c] for c in stretch.carry if c in block.vocab]
    clips = []
    for before_s, after_s in CROPS:
        x = block.audio[int(max(0.0, a - before_s) * la.SR) : int(min(block.duration, b + after_s) * la.SR)]
        if x.shape[0] >= int(0.08 * la.SR):
            clips.append(x)
    if not clips:
        return None
    if la.voiced_seconds(clips[0]) < (0.12 if carry else 0.07):
        return None
    heard = block.hear([_pad(x) for x in clips])
    fillers = {block.letters_of(f): f for f in lt.FILLERS.get(block.language, ())}
    options: dict[str, tuple[Heard, float]] = {}

    def add(letters: str, what: Heard, prior: float) -> None:
        if letters and (letters not in options or options[letters][1] < prior):
            options[letters] = (what, prior)

    for letters, f in fillers.items():
        add(letters, Heard(f, "filler"), -0.5 if len(letters) <= 3 else -3.0)
    add("m", Heard("mmm", "filler"), 0.0)
    if nxt < len(items):
        follow = block.letters_of(items[nxt].text).split(" ")[0]
        for n in range(1, min(6, len(follow))):
            # Media palabra: al menos una sílaba empezada; una letra sola es poca prueba, y cuanto más corta, mejor.
            add(follow[:n], Heard(f"{follow[:n]}-", "fragment"), _piece_prior(follow[:n]))
        add(follow, Heard(follow, "word"), 0.0)
    if nxt > 0:
        before = block.letters_of(items[nxt - 1].text).split(" ")[-1]
        add(before, Heard(before, "word"), -0.5)
        for n in range(2, min(6, len(before))):  # vuelve a empezar la palabra que acaba de decir
            add(before[:n], Heard(f"{before[:n]}-", "fragment"), _piece_prior(before[:n]) - 0.6)
    scale = 1.0 / len(heard)

    def likely(targets: list[int]) -> float:
        v = [log_likelihood(lp, targets, block.blank) for lp in heard]
        if carry:
            v = [max(p, log_likelihood(lp, carry + targets, block.blank)) for p, lp in zip(v, heard, strict=True)]
        return scale * sum(v)

    nothing = likely([])
    best: Heard | None = None
    value, kept = -np.inf, 0.0
    for letters, (what, prior) in options.items():
        targets = [block.vocab[c] for c in letters if c in block.vocab]
        v = likely(targets) + prior
        if v > value:
            best, value = what, v
            kept = scale * sum(letter_score(lp, targets, block.blank) for lp in heard)
    # Detrás de una letra que aún suena hace falta más prueba: su cola se parece a casi cualquier cosa.
    margin, least = (1.5, 0.4) if carry else (-1.0, 0.22)
    if best is not None and value > nothing + margin and kept >= least:
        return best
    core = la.steady_core(clips[0])  # voz clara y sostenida que no llega a ser palabra
    if core is not None:
        x = clips[0][int(core[0] * la.SR) : int(core[1] * la.SR)]
        sound = sound_class(block, block.hear([_pad(x)])[0][5:-5])
        if sound != PLAIN.get(stretch.carry, stretch.carry):
            return Heard(filler_for(sound, block.language), "filler")
    return None


# --------------------------------------------------------------------------- sonidos sostenidos


def _sound_end(block: Block, t: float, limit: float) -> float:
    """Dónde acaba la voz que empieza en ``t`` (primeros 40 ms por debajo del umbral)."""
    k, stop = int(t / la.HOP_S) + 3, min(block.db.size, int(limit / la.HOP_S))
    while k < stop and not np.all(block.db[k : k + 4] < block.threshold):
        k += 1
    return min(k, stop) * la.HOP_S


def sustained(block: Block, items: list[Item]) -> list[tuple[int, str]]:
    """Marca las palabras arrastradas. Devuelve muletillas pegadas a ellas: ``(posición, texto)``."""
    extra: list[tuple[int, str, float, float]] = []
    flat = [(i, j, ch, t) for i, it in enumerate(items) for j, (ch, t, _p) in enumerate(it.letters)]
    for q, (i, j, ch, t) in enumerate(flat):
        if not ch or (ch not in SOUNDS and ch not in NASALS):
            continue
        it = items[i]
        last = j == len(it.letters) - 1
        limit = flat[q + 1][3] - 0.04 if q + 1 < len(flat) else block.duration
        end = _sound_end(block, t, limit)
        length = end - t
        if length < DRAWN_S - 0.02:
            continue
        x = block.audio[int(t * la.SR) : int(end * la.SR)]
        if la.voiced_fraction(x) < 0.5:
            continue
        change = la.change_point(x) if last else None
        own = length if change is None else change
        if change is not None and length - change >= 0.14:
            rest = x[int(change * la.SR) :]
            sound = sound_class(block, block.hear([_pad(rest)])[0][5:-5])
            if sound in ("m", "e", "a") and sound != PLAIN.get(ch, ch):
                extra.append((i + 1, filler_for(sound, block.language), t + change, end))
            else:
                own = length
        need = (DRAWN_END_S if lt.ends_sentence(it.text) else DRAWN_S) if last else DRAWN_INSIDE_S
        if own >= need:
            it.drawn = True
        if last:
            it.end = max(it.end, t + own)
    for pos, text, a, b in sorted(extra, reverse=True):
        follow = items[pos] if pos < len(items) else None
        if follow is not None and lt.normal(follow.text) in {lt.normal(f) for f in lt.FILLERS.get(block.language, ())} \
                and follow.letters and follow.letters[0][1] < b + 0.5:
            follow.start = min(follow.start, a)  # el motor ya lo había oído
            continue
        items.insert(pos, Item(text, a, b, 1.0, [("e", a, 1.0)], added=True))
    return [(p, text) for p, text, _a, _b in extra]


# --------------------------------------------------------------------------- todo junto


def _invented(block: Block, it: Item) -> bool:
    """¿Cae en silencio? O sus letras, o un hueco en medio que ninguna palabra tiene."""
    if not it.letters or it.score >= 0.5:
        return False
    if np.mean([block.loud(t) for _c, t, _p in it.letters]) < 0.5:
        return True
    times = [t for _c, t, _p in it.letters]
    return any(b - a > 0.35 and not block.loud((a + b) / 2) for a, b in zip(times, times[1:], strict=False))


def _place(items: list[Item], nxt: int, heard: Heard, a: float, b: float) -> bool:
    """Si el motor ya había escrito lo que se oye en el tramo (pero casado en otro sitio), se le da su sitio."""
    want = lt.normal(heard.text)
    for k in (nxt, nxt - 1, nxt + 1):
        if 0 <= k < len(items) and items[k].score < MIN_SCORE and lt.normal(items[k].text) == want:
            it = items[k]
            it.start, it.end, it.score, it.letters = a, b, max(it.score, 0.5), [("", a, 1.0)]
            return True
    return False


MISSED_S = 1.0  # voz seguida sin texto: aquí falta algo más que una muletilla


def recover(block: Block, items: list[Item]) -> list[Item]:
    """Si queda un buen rato de voz sin ninguna palabra, se vuelve a transcribir solo ese tramo."""
    if block.reread is None:
        return items
    for gap in unexplained(block, items):
        if gap.end - gap.start < MISSED_S:
            continue
        x = block.audio[int(gap.start * la.SR) : int(gap.end * la.SR)]
        if la.voiced_seconds(x) < 0.5 * (gap.end - gap.start) or la.steady_core(x, min_s=0.8 * (gap.end - gap.start)):
            continue
        new = block.reread(max(0.0, gap.start - 0.15), min(block.duration, gap.end + 0.15))
        if not new:
            continue
        at = next((i for i, it in enumerate(items) if it.letters and it.letters[0][1] >= gap.start - 0.02), len(items))
        words = [it.text for it in items]
        trial = align(block, words[:at] + new + words[at:])
        if worth(trial) > worth(items) + 0.2 * sum(len(block.letters_of(w)) for w in new):
            items = trial
    return items


def check_block(block: Block, readings: list[list[str]], plain: list[str]) -> list[Item]:
    """De las lecturas del motor a la transcripción literal del bloque."""
    items = recover(block, best_reading(block, readings, plain))
    fillers = {lt.normal(f) for f in lt.FILLERS.get(block.language, ())}
    # Invenciones: caen en silencio.
    items = [it for it in items if not _invented(block, it)]
    # Muletillas que el motor escribe pero que no suenan como tales: se decide oyendo.
    doubtful = [it for it in items if lt.normal(it.text) in fillers and it.letters and it.score < MIN_SCORE]
    firm = [it for it in items if it not in doubtful]
    firm = said_twice(block, small_words(block, firm))
    for gap in reversed(unexplained(block, firm)):
        a, b = gap.start, gap.end
        nxt = next((i for i, it in enumerate(firm) if it.letters and it.letters[0][1] >= a - 0.02), len(firm))
        heard = explain(block, firm, gap, nxt)
        if heard is None:
            near = [d for d in doubtful if a - 0.3 < d.letters[0][1] < b + 0.3]
            x = block.audio[int(a * la.SR) : int(b * la.SR)]
            if not near or la.voiced_fraction(x) < 0.5:
                continue
            heard = Heard(lt.base_form(near[0].text).strip(",.;").lower(), "filler")
        inside = next((i for i, it in enumerate(firm) if it.letters and it.letters[0][1] < a and it.letters[-1][1] > b), None)
        if inside is not None:  # a media palabra: solo si vuelve a empezar (lo resuelve ``restarts``)
            continue
        if not _place(firm, nxt, heard, a, b):
            firm.insert(nxt, Item(heard.text, a, b, 1.0, [("", a, 1.0)], added=True))
    restarts(block, firm)
    sustained(block, firm)
    return firm


def to_words(items: list[Item], offset: float) -> list[dict[str, Any]]:
    out = []
    for k, it in enumerate(items):
        if it.added and k + 1 < len(items) and not it.text.endswith((",", "-")) \
                and (it.text in lt.FILLERS.get("es", ()) or it.text in lt.FILLERS.get("en", ())):
            it.text += ","
        out.append({"text": it.text, "start": round(offset + it.start, 3), "end": round(offset + max(it.end, it.start + 0.04), 3),
                    "probability": round(float(np.clip(it.score, 0.0, 1.0)), 3), "aligned": bool(it.letters),
                    "drawn": it.drawn, "added": it.added})
    return out
