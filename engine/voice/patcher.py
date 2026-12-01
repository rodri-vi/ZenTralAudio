"""Cambiar lo dicho con el perfil de voz: generar, comprobar, elegir y empalmar.

1. **Generar** varias versiones continuando la frase real (``models.voice_ai``): la referencia
   del perfil fija el timbre y el audio anterior fija entonación, ritmo, micrófono y sala.
2. **Comprobar** cada una con el alineador fonético: ¿dice exactamente el texto?, ¿dónde
   empieza y acaba cada palabra? Además se mide parecido con la voz, ritmo, tono y cuánto
   se parecen las palabras siguientes a como se dijeron de verdad.
3. **Elegir** la mejor (``score``); lo que no supera los mínimos se avisa.
4. **Empalmar** dentro del propio códec del modelo: audio real + generado + audio real se
   decodifican como una sola toma. Los extremos repiten sonidos del original, y ahí se funde
   (``PatchEdges``): no se unen dos sonidos distintos.
5. **Calibrar**: como el códec también reconstruye audio que ya se conoce, la diferencia de
   timbre y nivel entre esa reconstrucción y el original se mide y se corrige en el fragmento.
6. **Marcar**: lo nuevo lleva una marca de agua inaudible y queda registrado como sintético.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.i18n import tr
from engine.audio_types import AudioBuffer
from engine.voice import prosody, watermark
from engine.voice.spot import EditSpot
from engine.zenscript.render import PatchEdges

MODEL_LEVEL_DB = -20.0  # nivel de voz con el que trabaja el modelo
DEFAULT_TAKES = 3
LEFT_FADE_S = 0.10
RIGHT_FADE_S = 0.10
RIGHT_SETTLE_S = 0.04  # se deja asentar el decodificador antes de empezar a fundir con el original
SPLICE_LEFT_S = 1.92  # audio real reconstruido a la izquierda (también sirve para calibrar)
SPLICE_RIGHT_S = 1.0
SPLICE_CONTEXT_S = 1.28
MAX_CER = 0.16
MIN_ALIGN = 0.35
MIN_SIMILARITY = 0.45
MIN_SIMILARITY_S = 0.8  # en menos audio, la huella de voz no es fiable
CHECK_LEFT_WORDS = 3  # palabras anteriores que entran en la comprobación (es lo que se oirá seguido)
MAX_EQ_DB = 9.0
LEVEL_TOLERANCE_DB = 3.0  # diferencia de nivel natural entre una palabra y las de alrededor
NATURAL_JUMP_ST = 1.5  # salto de tono habitual entre dos palabras seguidas (medido en habla real)
ROUGH_JUMP_ST = 4.0
LEVEL_MAX_FIX_DB = 5.0


@dataclass
class VoiceReference:
    """Lo que hace falta del perfil para generar."""

    audio: np.ndarray  # mono 16 kHz, a MODEL_LEVEL_DB
    embedding: np.ndarray | None = None
    language: str = "es"
    cfg: float = 2.0


@dataclass
class TakeReport:
    """Una versión generada y sus medidas."""

    take: Any  # models.voice_ai.Take
    words: list[tuple[float, float, float] | None]
    n_new: int
    heard: str
    cer: float
    align: float
    similarity: float | None
    onset: float  # s de silencio antes de la primera palabra
    end_new: float  # s en que acaba lo nuevo
    rate: float  # duración de lo nuevo / la esperada
    right_shape: float = 0.0  # dB: cómo difieren las palabras siguientes de las reales
    right_pitch: float = 0.0  # semitonos
    right_time: float = 0.0  # |log| de la razón de duraciones
    left_jump: float | None = None  # salto de tono en la unión con lo anterior (semitonos)
    right_jump: float | None = None  # ídem con lo que sigue de verdad
    pitch_shift: float | None = None  # semitonos respecto a como se dijo lo que se sustituye
    score: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def rough(self) -> bool:
        """¿Conviene probar más versiones? Hay un problema o una unión con un salto poco natural."""
        return bool(self.problems) or max(self.left_jump or 0.0, self.right_jump or 0.0) > ROUGH_JUMP_ST


@dataclass
class Patch:
    """Fragmento listo para la sesión (canales y frecuencia de la grabación)."""

    audio: np.ndarray
    edges: PatchEdges
    start: float  # dónde suena lo nuevo dentro del fragmento
    end: float
    report: TakeReport
    details: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- texto


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    return " ".join(re.sub(r"[^\w\s']", " ", text).split())


def letter_distance(expected: str, heard: str) -> int:
    """Letras que sobran, faltan o cambian (sin contar espacios ni puntuación)."""
    a, b = normalized(expected).replace(" ", ""), normalized(heard).replace(" ", "")
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def char_error(expected: str, heard: str) -> float:
    n = len(normalized(expected).replace(" ", ""))
    return letter_distance(expected, heard) / n if n else 0.0


def spoken(text: str, language: str) -> str:
    """Texto tal como se dice (cifras en palabras), que es lo que hay que darle al modelo."""
    from engine.zenscript.numbers import spell_for_alignment

    return " ".join(spell_for_alignment(w, language) if any(c.isdigit() for c in w) else w for w in text.split())


def speech_text(new_text: str, spot: EditSpot, language: str) -> str:
    """Lo nuevo + lo que sigue en la frase. Si ahí había una pausa, se pide con una coma."""
    new = new_text.strip()
    if spot.right_words and spot.gap_after > 0.12 and new and new[-1].isalnum():
        new += ","
    if not spot.right_words and spot.ends_sentence and new and new[-1].isalnum():
        new += "."
    return spoken(" ".join([new, *spot.right_words]), language)


def to_model_level(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Lleva la voz al nivel del modelo sin saturar. Devuelve también la ganancia aplicada."""
    level = prosody.active_level_db(x, sr)
    gain = 10 ** ((MODEL_LEVEL_DB - level) / 20) if level is not None else 1.0
    peak = float(np.max(np.abs(x))) * gain if x.size else 0.0
    if peak > 0.97:
        gain *= 0.97 / peak
    return (x * np.float32(gain)).astype(np.float32), float(gain)


def mono16(x: np.ndarray, sr: int) -> AudioBuffer:
    return AudioBuffer(samples=prosody.to_mono16(x, sr)[None, :].astype(np.float32), sample_rate=prosody.SR)


# --------------------------------------------------------------------------- generar


def generate_takes(paths: Any, spot: EditSpot, new_text: str, voice: VoiceReference, *, seeds: tuple[int, ...],
                   cancel_token: Any = None, progress_cb: Any = None) -> list[Any]:
    from models.voice_ai import ENCODE_SR, SpeechJob, generate

    text = speech_text(new_text, spot, voice.language)
    expected = spot.expected_seconds(text)
    prompt = None
    prompt_text = ""
    if spot.has_prompt:
        level, _ = to_model_level(spot.prompt, spot.sample_rate)
        prompt = mono16(level[None], spot.sample_rate)
        prompt_text = spoken(spot.prompt_text, voice.language)
    prefix, prefix_words = _check_prefix(spot, voice.language)
    job = SpeechJob(text=text, seeds=seeds, prompt_text=prompt_text, cfg=voice.cfg,
                    max_seconds=min(30.0, expected * 1.9 + 1.2), min_seconds=max(0.2, expected * 0.3),
                    check_words=(*prefix_words, *text.split()), check_prefix_words=len(prefix_words))
    reference = AudioBuffer(samples=voice.audio[None, :], sample_rate=ENCODE_SR)
    before = AudioBuffer(samples=prefix[None, :], sample_rate=prosody.SR) if prefix.size else None
    # En habla continua el límite entre dos palabras es impreciso: se quitan los restos de la sustituida.
    trim_left = tuple(prefix_words) if prefix.size and spot.gap_before <= 0 and spot.ids else ()
    after, trim_right = None, ()
    if spot.right_audio is not None and spot.right_times and spot.gap_after <= 0 and spot.ids:
        k = min(CHECK_LEFT_WORDS, len(spot.right_times))
        end = min(spot.right_audio.shape[0], int((spot.right_times[k - 1][1] + 0.02) * spot.sample_rate))
        level, _ = to_model_level(spot.right_audio[:end], spot.sample_rate)
        after = mono16(level[None], spot.sample_rate)
        trim_right = tuple(p for w in spot.right_words[:k] for p in spoken(w, voice.language).split())
    return generate(paths, [job], reference=reference, prompt=prompt, check_prefix=before, after=after,
                    trim_left=trim_left, trim_right=trim_right, language=voice.language, cancel_token=cancel_token,
                    progress_cb=progress_cb)


# --------------------------------------------------------------------------- comprobar y elegir


def assess(spot: EditSpot, new_text: str, take: Any, words: list[tuple[float, float, float] | None], heard: str,
           voice: VoiceReference, encoder: Any, prefix_text: str = "") -> TakeReport:
    """Mide una versión. ``words``: alineación de «lo nuevo + lo que sigue» dentro de la toma.

    ``heard`` incluye lo oído en las palabras reales anteriores (``prefix_text``); los fallos que
    ya estuvieran ahí (transcripción imprecisa) no cuentan.
    """
    text = speech_text(new_text, spot, voice.language)
    n_new = len(speech_text(new_text, _without_right(spot), voice.language).split())
    audio = take.audio[take.lead :]
    sr = take.sample_rate
    m16 = prosody.to_mono16(audio, sr)
    new = [w for w in words[:n_new] if w is not None]
    problems: list[str] = []
    own = letter_distance(f"{prefix_text} {text}", heard)
    if prefix_text:
        own = max(0, own - letter_distance(prefix_text, take.prefix_heard)) if take.prefix_heard else own
    cer = own / max(1, len(normalized(text).replace(" ", "")))
    align = float(min(w[2] for w in new)) if new else 0.0
    onset = new[0][0] if new else 0.0
    end_new = new[-1][1] if new else audio.shape[0] / sr
    expected = spot.expected_seconds(speech_text(new_text, _without_right(spot), voice.language))
    rate = max(0.05, end_new - onset) / max(0.08, expected)
    sim = None
    if encoder is not None and voice.embedding is not None and audio.shape[0] > MIN_SIMILARITY_S * sr:
        from engine.voice.speaker import similarity

        sim = similarity(encoder.embed(audio, sr), voice.embedding)
    rep = TakeReport(take, words, n_new, heard, cer, align, sim, onset, end_new, rate)

    # Tono en la unión izquierda: cuánto salta respecto a lo que venía diciendo.
    f0 = prosody.f0_track(m16)
    if spot.has_prompt and spot.gap_before <= 0.0:
        tail = prosody.f0_track(prosody.to_mono16(spot.prompt[-int(0.6 * spot.sample_rate):], spot.sample_rate))
        a, b = prosody.edge_f0(tail, last=True), prosody.edge_f0(f0[int(onset / prosody.HOP_S):], last=False)
        if a and b:
            rep.left_jump = abs(prosody.semitones(b, a))
    if spot.old_pitch:
        v = f0[int(onset / prosody.HOP_S) : int(end_new / prosody.HOP_S)]
        v = v[v > 0]
        if v.size >= 6:
            rep.pitch_shift = abs(prosody.semitones(float(np.median(v)), spot.old_pitch))
    if spot.right_audio is not None and spot.right_times and spot.gap_after <= 0.0:
        o0 = spot.right_times[0][0]
        seg = spot.right_audio[int(o0 * spot.sample_rate) : int((o0 + 0.5) * spot.sample_rate)]
        nxt = prosody.edge_f0(prosody.f0_track(prosody.to_mono16(seg, spot.sample_rate)), last=False)
        cur = prosody.edge_f0(f0[: int(end_new / prosody.HOP_S)], last=True)
        if nxt and cur:
            rep.right_jump = abs(prosody.semitones(nxt, cur))
    # Las palabras siguientes, comparadas con las reales.
    right = words[n_new:]
    if spot.right_audio is not None and right and all(w is not None for w in right[:2]) and spot.right_times:
        k = min(len(right), len(spot.right_times), 3)
        if all(w is not None for w in right[:k]):
            g0, g1 = right[0][0], right[k - 1][1]
            o0, o1 = spot.right_times[0][0], spot.right_times[k - 1][1]
            o16 = prosody.to_mono16(spot.right_audio, spot.sample_rate)
            g0, g1 = prosody.active_region(m16, g0 - 0.04, g1 + 0.06)
            o0, o1 = prosody.active_region(o16, o0 - 0.02, o1 + 0.04)
            rep.right_time = abs(float(np.log(max(0.05, g1 - g0) / max(0.05, o1 - o0))))
            ga = m16[int(g0 * prosody.SR) : int(g1 * prosody.SR)]
            oa = o16[int(o0 * prosody.SR) : int(o1 * prosody.SR)]
            if min(ga.shape[0], oa.shape[0]) > 0.15 * prosody.SR:
                rep.right_shape = prosody.mel_dtw_distance(prosody.mel_db(ga), prosody.mel_db(oa))
                fg, fo = prosody.f0_track(ga), prosody.f0_track(oa)
                vg, vo = fg[fg > 0], fo[fo > 0]
                if vg.size >= 5 and vo.size >= 5:
                    rep.right_pitch = abs(prosody.semitones(float(np.median(vg)), float(np.median(vo))))

    if not new or cer > MAX_CER:
        problems.append(tr("no se entiende bien (se oye «{0}»)").format(heard))
    elif align < MIN_ALIGN:
        problems.append(tr("pronunciación dudosa"))
    if not take.finished:
        problems.append(tr("la frase no termina sola"))
    if sim is not None and sim < MIN_SIMILARITY:
        problems.append(tr("la voz se parece poco"))
    if not 0.45 <= rate <= 2.2:
        problems.append(tr("ritmo poco natural"))
    rep.problems = problems
    rep.score = (
        -6.0 * max(0.0, cer - 0.02)
        + 1.2 * min(align, 0.98)
        + 2.5 * (sim if sim is not None else 0.75)
        - 0.5 * abs(float(np.log(rate)))
        - 0.10 * max(0.0, (rep.left_jump or 0.0) - NATURAL_JUMP_ST)
        - 0.12 * max(0.0, (rep.right_jump or 0.0) - NATURAL_JUMP_ST)
        - 0.10 * max(0.0, (rep.pitch_shift or 0.0) - 1.0)
        - 0.05 * rep.right_pitch
        - 0.06 * rep.right_shape
        - 0.6 * rep.right_time
        - 0.6 * max(0.0, onset - 0.12) * (1.0 if spot.gap_before <= 0 else 0.3)
        - 1.5 * len(problems)
    )
    return rep


def _without_right(spot: EditSpot) -> EditSpot:
    from dataclasses import replace

    return replace(spot, right_words=[], ends_sentence=False if spot.right_words else spot.ends_sentence)


def _check_prefix(spot: EditSpot, language: str) -> tuple[np.ndarray, list[str]]:
    """Últimas palabras reales antes del cambio (16 kHz): lo nuevo se comprueba tal como se oirá."""
    if not spot.has_prompt or not spot.prompt_times:
        return np.zeros(0, np.float32), []
    k = max(0, len(spot.prompt_times) - CHECK_LEFT_WORDS)
    start = max(0.0, spot.prompt_times[k][0] - 0.05)
    audio, _ = to_model_level(spot.prompt, spot.sample_rate)
    tail = prosody.to_mono16(audio[int(start * spot.sample_rate) :], spot.sample_rate)
    words = [spoken(w, language) for w in spot.prompt_words[k:]]
    return tail, [p for w in words for p in w.split()]


def rank_takes(paths: Any, spot: EditSpot, new_text: str, takes: list[Any], voice: VoiceReference, *,
               cancel_token: Any = None) -> list[TakeReport]:
    """Mide y ordena las versiones (la mejor, primero)."""
    from engine.voice.speaker import get_encoder
    from models.aligner import check_spoken

    words = speech_text(new_text, spot, voice.language).split()
    prefix, prefix_words = _check_prefix(spot, voice.language)
    full = " ".join([*prefix_words, *words])
    missing = [t for t in takes if t.words is None]
    if missing:  # el motor de voz no ha podido comprobarlas: se hace con el alineador de la app
        offset = prefix.shape[0] / prosody.SR
        clips = [AudioBuffer(samples=np.concatenate([prefix, prosody.to_mono16(t.audio[t.lead :], t.sample_rate)])[None],
                             sample_rate=prosody.SR) for t in missing]
        checked = check_spoken(clips, [full.split()] * len(clips), paths, voice.language, cancel_token=cancel_token)
        for take, (aligned, heard) in zip(missing, checked, strict=True):
            take.heard = heard
            take.words = [None if w is None else (max(0.0, w[0] - offset), max(0.0, w[1] - offset), w[2])
                          for w in aligned[len(prefix_words) :]]
    encoder = get_encoder(paths)
    before = " ".join(prefix_words)
    reports = [assess(spot, new_text, t, t.words, t.heard, voice, encoder, before) for t in takes]
    return sorted(reports, key=lambda r: -r.score)


# --------------------------------------------------------------------------- empalmar


def _valley(x: np.ndarray, sr: int, t0: float, t1: float) -> float:
    """Instante de menor energía entre ``t0`` y ``t1`` (ventana de 10 ms)."""
    a, b = int(max(0.0, t0) * sr), int(max(t0 + 0.01, t1) * sr)
    seg = x[a : min(b, x.shape[0])]
    win = max(1, int(0.01 * sr))
    if seg.shape[0] <= win:
        return (t0 + t1) / 2
    e = np.convolve(seg.astype(np.float64) ** 2, np.ones(win) / win, mode="same")
    mid = np.abs(np.linspace(-1, 1, e.shape[0]))
    cost = np.log10(e + 1e-9) + 0.4 * mid
    return float(t0 + int(np.argmin(cost)) / sr)


@dataclass(frozen=True)
class _Cut:
    f0: int  # latentes [f0, f1) de la toma que se usan
    f1: int
    left_end: float  # s del original donde acaba el audio de la izquierda
    right_start: float  # s del original donde sigue el audio de la derecha


def _original(ctx: Any, wid: int | None) -> Any:
    return ctx.words.get(wid) if wid is not None and not ctx.is_patch(wid) else None


def plan_cut(session: Any, spot: EditSpot, rep: TakeReport) -> _Cut:
    """Qué parte de la toma se usa y con qué instantes del original se corresponde."""
    from models.voice_ai import LATENT_S

    ctx = session.context
    take = rep.take
    audio, sr = take.audio[take.lead :], take.sample_rate
    total = take.latents.shape[0]
    dur = total * LATENT_S
    right = [w for w in rep.words[rep.n_new :]]
    first = ctx.words[spot.ids[0]] if spot.ids else None
    last = ctx.words[spot.ids[-1]] if spot.ids else None
    # Los tiempos de un fragmento son los suyos, no los del original: como vecino no sirven de referencia.
    left_w = _original(ctx, spot.left_id)
    right_w = _original(ctx, spot.right_id)
    dur_src = ctx.duration

    # --- por la izquierda
    onset = max(0.0, rep.onset - 0.05)  # el alineador marca el pico de la primera letra, no su ataque
    if spot.gap_before > 0 or left_w is None:
        f0 = int(max(0, np.floor((onset - 0.12) / LATENT_S)))
        onset_src = first.start if first is not None else (
            (left_w.end + min(0.15, spot.gap_before * 0.5)) if left_w is not None else 0.0)
        left_end = max(left_w.end if left_w is not None else 0.0, onset_src - (onset - f0 * LATENT_S))
    else:
        f0 = int(max(0, np.floor((onset - 0.08) / LATENT_S))) if onset > 0.16 else 0
        left_end = (first.start if first is not None else left_w.end) - take.left_trim

    # --- por la derecha
    end_new = rep.end_new
    nxt = right[0] if right else None
    if spot.gap_after > 0.08 or not right or nxt is None:
        # Hay una pausa: se deja caer lo nuevo y se vuelve al original dentro de su propia pausa.
        limit = nxt[0] - 0.02 if nxt is not None else dur
        post = min(0.14, max(0.04, spot.gap_after * 0.45) if spot.gap_after > 0 else 0.14)
        cut = min(max(end_new + 0.03, end_new + post), max(end_new + 0.02, limit))
        f1 = int(np.clip(round(cut / LATENT_S), f0 + 1, total))
        end_src = last.end if last is not None else left_end
        right_start = min(end_src + max(0.0, f1 * LATENT_S - end_new), dur_src)
        if right_w is not None:
            right_start = min(right_start, right_w.start)
    else:
        # Habla continua: el corte va en el valle entre la última palabra nueva y la siguiente.
        cut = _valley(audio, sr, end_new - 0.03, nxt[0] + 0.03)
        f1 = int(np.clip(round(cut / LATENT_S), f0 + 1, total))
        boundary = last.end if last is not None else (right_w.start if right_w is not None else left_end)
        right_start = boundary + take.right_trim + (f1 * LATENT_S - cut)
    return _Cut(f0, f1, float(np.clip(left_end, 0.0, dur_src)), float(np.clip(right_start, 0.0, dur_src)))


def _calibration(original: np.ndarray, rebuilt: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """FIR que lleva la reconstrucción del códec al timbre del original, y la ganancia global (dB)."""
    from scipy.signal import firwin2

    from engine.dsp.voice_match import tonal_curve

    n = min(original.shape[0], rebuilt.shape[0])
    a, b = original[:n], rebuilt[:n]
    la, lb = prosody.active_level_db(a, sr), prosody.active_level_db(b, sr)
    gain = (la - lb) if la is not None and lb is not None else 0.0
    if n < int(0.6 * sr):
        return np.ones(1), float(np.clip(gain, -6, 6))
    centers, ca = tonal_curve(a[None, :], sr)
    _, cb = tonal_curve(b[None, :], sr)
    diff = np.convolve(np.pad(ca - cb, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    # Donde el original no tiene nada (p. ej. grabación con los agudos cortados) se puede bajar mucho,
    # pero nunca se sube lo que el códec no ha generado.
    diff = np.clip(diff, -30.0, MAX_EQ_DB)
    diff[cb < -75.0] = np.minimum(diff[cb < -75.0], 0.0)
    freqs = np.linspace(0, sr / 2, 1024)
    logf = np.log2(np.maximum(freqs, 20.0))
    gdb = np.interp(logf, np.log2(centers), diff)
    fir = firwin2(1023, freqs / (sr / 2), 10 ** (gdb / 20))
    return fir, float(np.clip(gain, -6, 6))


def _quiet_spectrum(x: np.ndarray, sr: int, share: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """(frecuencias, potencia) del fondo: las tramas más flojas de la señal."""
    n_fft = 2048
    hop = n_fft // 2
    if x.shape[0] < 4 * n_fft:
        x = np.pad(x, (0, 4 * n_fft - x.shape[0]))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    power = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2
    k = max(2, int(share * power.shape[0]))
    quiet = np.argsort(power.sum(axis=1))[:k]
    # El mínimo por banda (estadística de mínimos) no se deja engañar por restos de voz.
    return np.fft.rfftfreq(n_fft, 1 / sr), np.median(power[quiet], axis=0) / (np.hanning(n_fft) ** 2).sum()


def _background(tone: np.ndarray, original: np.ndarray, patch: np.ndarray, sr: int) -> np.ndarray | None:
    """Ruido de fondo que le falta al fragmento: el de la propia grabación, filtrado a lo que falta.

    El códec está hecho para voz y no reproduce el siseo del micrófono ni el ambiente; sin él, la
    palabra nueva «corta» el fondo. Si ya lo trae (o la grabación está limpia), no se añade nada.
    """
    from scipy.signal import firwin2

    if tone.shape[0] < int(0.3 * sr):
        return None
    freqs, want = _quiet_spectrum(tone, sr, share=0.6)
    _, have = _quiet_spectrum(patch, sr)
    _, speech = _quiet_spectrum(original, sr)
    want = np.minimum(want, speech * 4.0)  # nunca más fondo del que hay justo alrededor
    kernel = np.ones(9) / 9
    want, have = np.convolve(want, kernel, mode="same"), np.convolve(have, kernel, mode="same")
    lack = np.sqrt(np.clip(1.0 - have / (want + 1e-20), 0.0, 1.0))
    if float(np.sum(want * lack**2)) < 0.15 * float(np.sum(want)):
        return None
    grid = np.linspace(0, sr / 2, 512)
    fir = firwin2(511, grid / (sr / 2), np.interp(grid, freqs, lack))
    rng = np.random.default_rng(int(patch.shape[0]))
    need = patch.shape[0] + 2 * sr
    pieces, total, fade = [], 0, int(0.05 * sr)
    while total < need:  # trozos en orden aleatorio, con fundidos: sin bucles audibles
        size = min(tone.shape[0], int(rng.uniform(0.3, 0.8) * sr))
        start = int(rng.integers(0, max(1, tone.shape[0] - size)))
        seg = tone[start : start + size].astype(np.float32).copy()
        if pieces and size > 2 * fade:
            t = np.linspace(0, np.pi / 2, fade, dtype=np.float32)
            pieces[-1][-fade:] = pieces[-1][-fade:] * np.cos(t) + seg[:fade] * np.sin(t)
            seg = seg[fade:]
        pieces.append(seg)
        total += seg.shape[0]
    noise = _filter(np.concatenate(pieces)[:need], fir)
    a = sr // 2
    return noise[a : a + patch.shape[0]].astype(np.float32)


def _filter(x: np.ndarray, fir: np.ndarray) -> np.ndarray:
    if fir.shape[0] <= 1:
        return x
    from scipy.signal import oaconvolve

    d = (fir.shape[0] - 1) // 2
    return oaconvolve(np.pad(x, (d, d), mode="edge"), fir)[2 * d : 2 * d + x.shape[0]].astype(np.float32)


def build_patch(paths: Any, session: Any, spot: EditSpot, rep: TakeReport, *, cancel_token: Any = None) -> Patch:
    """Empalma la versión elegida con el audio real y la deja lista para la sesión."""
    from engine.audio_resampler import resample_audio
    from models.voice_ai import LATENT_S, splice

    ctx, sr = session.context, session.sample_rate
    cut = plan_cut(session, spot, rep)
    mono = ctx.mono
    left_ok = spot.left_id is not None and not ctx.is_patch(spot.left_id)
    right_ok = spot.right_id is not None and not ctx.is_patch(spot.right_id)
    if left_ok and not spot.ids:
        left_ok = True
    _, gain = to_model_level(spot.prompt, sr) if spot.has_prompt else (None, 1.0)
    if not spot.has_prompt and spot.right_audio is not None:
        _, gain = to_model_level(spot.right_audio, sr)

    def source(t0: float, t1: float) -> np.ndarray:
        a, b = int(round(max(0.0, t0) * sr)), int(round(min(ctx.duration, t1) * sr))
        return mono[a : max(a, b)].astype(np.float32)

    left_s = right_s = right_ctx = 0.0
    left_buf = right_buf = None
    if left_ok:
        have = min(cut.left_end, SPLICE_LEFT_S)
        left_s = np.floor(have / LATENT_S) * LATENT_S
        if left_s >= 0.2:
            extra = min(cut.left_end, left_s + SPLICE_CONTEXT_S)
            left_buf = mono16(source(cut.left_end - extra, cut.left_end)[None] * np.float32(gain), sr)
        else:
            left_s = 0.0
    if right_ok:
        have = min(ctx.duration - cut.right_start, SPLICE_RIGHT_S)
        right_s = np.floor(have / LATENT_S) * LATENT_S
        if right_s >= 0.2:
            right_ctx = np.floor(min(cut.right_start, SPLICE_CONTEXT_S) / LATENT_S) * LATENT_S
            right_buf = mono16(source(cut.right_start - right_ctx, cut.right_start + right_s)[None] * np.float32(gain), sr)
        else:
            right_s = 0.0
    wav, n_left, n_gen, n_right = splice(
        paths, rep.take.latents[cut.f0 : cut.f1], left=left_buf, right=right_buf, right_context_s=float(right_ctx),
        left_s=float(left_s), right_s=float(right_s), cancel_token=cancel_token,
    )
    wav = wav / np.float32(gain)
    out_sr = rep.take.sample_rate
    if out_sr != sr:
        wav = resample_audio(AudioBuffer(samples=wav[None, :], sample_rate=out_sr), sr).samples[0]
    scale = sr / out_sr
    n_left, n_gen, n_right = (int(round(v * scale)) for v in (n_left, n_gen, n_right))
    wav = wav[: n_left + n_gen + n_right]

    # --- calibración con lo que el códec reconstruyó y ya se conoce
    known_src, known_rec = [], []
    if n_left:
        ref = source(cut.left_end - n_left / sr, cut.left_end)[-n_left:]
        known_src.append(ref)
        known_rec.append(wav[n_left - ref.shape[0] : n_left])
    if n_right:
        ref = source(cut.right_start, cut.right_start + n_right / sr)[:n_right]
        known_src.append(ref)
        known_rec.append(wav[n_left + n_gen : n_left + n_gen + ref.shape[0]])
    eq_gain = 0.0
    if known_src:
        fir, eq_gain = _calibration(np.concatenate(known_src), np.concatenate(known_rec), sr)
        wav = _filter(wav, fir) * np.float32(10 ** (eq_gain / 20))

    noise_db = 0.0
    if known_src and ctx.room_tone is not None:
        noise = _background(ctx.room_tone.mean(axis=0), np.concatenate(known_src), wav, sr)
        if noise is not None:
            wav = wav + noise
            noise_db = prosody.level_db(noise)

    lead = min(LEFT_FADE_S, n_left / sr) if n_left else 0.0
    if n_left and spot.gap_before <= 0 and spot.left_id is not None:
        w = ctx.words[spot.left_id]
        lead = min(lead, max(0.03, (w.end - w.start) * 0.5))
    settle = RIGHT_SETTLE_S if n_right else 0.0
    tail = min(RIGHT_FADE_S, max(0.0, n_right / sr - settle)) if n_right else 0.0
    a = n_left - int(round(lead * sr))
    b = n_left + n_gen + int(round((settle + tail) * sr))
    audio = wav[a:b]
    edges = PatchEdges(
        left_id=spot.left_id if lead > 0 else None, left_src_end=cut.left_end, lead=round(lead * sr) / sr,
        right_id=spot.right_id if tail > 0 else None, right_src_start=cut.right_start + settle,
        tail=round(tail * sr) / sr,
    )
    pre = max(0.0, rep.onset - 0.05 - cut.f0 * LATENT_S)
    start = edges.lead + pre
    end = edges.lead + min((rep.end_new - cut.f0 * LATENT_S) + 0.03, n_gen / sr)
    level_fix = _level_fix(session, spot, audio[int(start * sr) : int(end * sr)])
    if level_fix:
        audio = audio * (10 ** (level_fix * _inside(audio.shape[0], sr, start, end) / 20)).astype(np.float32)
    # Marca de agua inaudible solo en lo nuevo: los extremos son audio de las vecinas.
    marked = watermark.embed(paths, audio, sr)
    has_mark = marked is not audio
    if has_mark:
        audio = audio + (marked - audio) * _inside(audio.shape[0], sr, start, end)
    audio = _to_channels(audio, session, cut)
    if not np.all(np.isfinite(audio)):
        raise RuntimeError(tr("El fragmento generado no es válido. Prueba otra vez."))
    details = {
        "calibration_db": round(eq_gain, 2), "background_db": round(noise_db, 1) or None, "level_fix_db": round(level_fix, 2), "lead_s": round(edges.lead, 3), "tail_s": round(edges.tail, 3),
        "similarity": None if rep.similarity is None else round(rep.similarity, 3), "heard": rep.heard,
        "pronunciation": round(rep.align, 3), "score": round(rep.score, 3), "seed": rep.take.seed,
        "duration_s": round(audio.shape[1] / sr, 3), "replaces": list(spot.ids),
        "watermark": "PerTh" if has_mark else None,
    }
    return Patch(audio, edges, start, max(end, start + 0.05), rep, details)


def _level_fix(session: Any, spot: EditSpot, new: np.ndarray) -> float:
    """Corrección de nivel (dB) de lo nuevo, solo por lo que se sale de lo normal en esa frase.

    Se compara con las palabras de alrededor y con lo que se sustituye, en conjunto: comparar
    solo con la palabra sustituida engaña (una «y» átona es mucho más floja que un nombre).
    """
    sr, ctx = session.sample_rate, session.context
    near = [w for w in spot.ids if not ctx.is_patch(w)]
    for wid, step in ((spot.left_id, ctx._prev), (spot.right_id, ctx._next)):  # noqa: SLF001
        for _ in range(2):
            if wid is None or ctx.is_patch(wid):
                break
            near.append(wid)
            wid = step.get(wid)
    if not near:
        return 0.0
    old = np.concatenate([ctx.mono[int(ctx.words[w].start * sr) : int(ctx.words[w].end * sr)] for w in near])
    a, b = prosody.active_level_db(old, sr), prosody.active_level_db(new, sr)
    if a is None or b is None:
        return 0.0
    diff = a - b
    if not spot.has_prompt and spot.right_audio is None:
        return float(np.clip(diff, -30.0, 30.0))  # sin audio alrededor, el nivel no lo ha fijado nada
    extra = max(0.0, abs(diff) - LEVEL_TOLERANCE_DB)
    return float(np.clip(np.sign(diff) * extra, -LEVEL_MAX_FIX_DB, LEVEL_MAX_FIX_DB))


def _inside(n: int, sr: int, start: float, end: float, ramp_s: float = 0.06) -> np.ndarray:
    """1 en lo nuevo y 0 en los extremos (audio de las vecinas), con rampas suaves."""
    t = np.arange(n) / sr
    up = np.clip((t - (start - ramp_s)) / ramp_s, 0.0, 1.0)
    down = np.clip(((end + ramp_s) - t) / ramp_s, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))).astype(np.float32)


def _to_channels(x: np.ndarray, session: Any, cut: _Cut) -> np.ndarray:
    """Mono → canales de la grabación, con el mismo equilibrio entre canales que hay alrededor."""
    ch = session.samples.shape[0]
    if ch == 1:
        return x[None, :].astype(np.float32)
    sr = session.sample_rate
    a = max(0, int((cut.left_end - 2.0) * sr))
    b = int((max(cut.right_start, cut.left_end) + 2.0) * sr)
    ctx = session.samples[:, a:b]
    if ctx.shape[1] < int(0.1 * sr):  # sin audio de alrededor: todos los canales iguales
        return np.repeat(x[None, :], ch, axis=0).astype(np.float32)
    mono_rms = float(np.sqrt(np.mean(ctx.mean(axis=0) ** 2))) + 1e-9
    gains = np.clip(np.sqrt(np.mean(ctx**2, axis=1)) / mono_rms, 0.1, 4.0)
    return (x[None, :] * gains[:, None]).astype(np.float32)
