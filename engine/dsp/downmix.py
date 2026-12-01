"""Estéreo a mono: lo primero de la cadena, antes de cualquier edición o proceso."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.i18n import tr

CANCEL_RATIO = 0.25  # por debajo de esto, sumar los canales se lleva casi toda la señal

# Qué se coge para el mono. «mix» es la media de los canales y «chN» un canal tal cual.
MIX, AUTO = "mix", "auto"

_FRAME = 4096
_LEVEL = 1024  # tramo de nivel (~20 ms): cabe entre palabras, donde se ve el ruido de fondo
_MAX_FRAMES = 1500  # repartidos por toda la grabación: basta y no tarda
_COMB_RATIO = 0.16  # ~-8 dB: en ese tono los canales se anulan al sumarlos
_COMB_SHARE = 0.12  # parte del espectro de la voz que se puede perder sin que se note
_SNR_GAIN_DB = 2.5  # un canal tiene que ser claramente más limpio que la media para preferirlo
_MISSING_DB = 10.0  # una voz que en el otro canal suena esto más fuerte no se puede perder
_MISSING_SHARE = 0.03
_CLIP = 0.995


def channel_of(source: str) -> int | None:
    """Número de canal de ``chN`` (``None``: la media)."""
    return int(source[2:]) if source.startswith("ch") and source[2:].isdigit() else None


def valid_source(source: str | None, channels: int) -> bool:
    """¿Se puede sacar ``source`` de una grabación con esos canales?"""
    if source == MIX:
        return True
    ch = channel_of(source or "")
    return ch is not None and ch < channels


def channel_name(source: str, channels: int = 2, *, short: bool = False) -> str:
    ch = channel_of(source)
    if ch is None:
        return "L+R" if channels <= 2 else tr("todos los canales")
    if channels <= 2 and short:
        return (tr("izquierdo"), tr("derecho"))[ch]
    if channels <= 2:
        return (tr("canal izquierdo"), tr("canal derecho"))[ch]
    return str(ch + 1) if short else tr("canal {0}").format(ch + 1)


def downmix(samples: np.ndarray, source: str = MIX) -> np.ndarray:
    """Mono en forma ``(1, n)``: la media de los canales (no puede saturar) o uno de ellos."""
    if samples.shape[0] == 1:
        return samples
    ch = channel_of(source)
    if ch is not None and ch < samples.shape[0]:
        return samples[ch : ch + 1]
    return np.mean(samples, axis=0, keepdims=True, dtype=np.float32)


def conform_channels(samples: np.ndarray, channels: int, source: str = MIX) -> np.ndarray:
    """Fragmento con los canales pedidos: hacia mono como la grabación, copia hacia estéreo."""
    if samples.shape[0] == channels:
        return samples
    mono = downmix(samples, source)
    return mono if channels == 1 else np.repeat(mono, channels, axis=0)


def cancels(samples: np.ndarray, mono: np.ndarray) -> bool:
    """¿Están los canales en contrafase (al sumarlos se anula la voz)?"""
    if samples.shape[0] < 2 or samples.shape[1] == 0:
        return False
    power = float(np.mean([np.mean(np.square(ch, dtype=np.float32), dtype=np.float64) for ch in samples]))
    mixed = float(np.mean(np.square(mono), dtype=np.float64))
    return power > 1e-10 and mixed < power * CANCEL_RATIO**2


# --------------------------------------------------------------------------- elección automática


@dataclass(frozen=True)
class MonoChoice:
    source: str
    reason: str  # para el usuario


def _frames_of(samples: np.ndarray) -> np.ndarray:
    """``(canales, tramos, muestras)`` repartidos por toda la grabación."""
    n = samples.shape[1]
    if n < _FRAME:
        return np.pad(samples, ((0, 0), (0, _FRAME - n)))[:, None, :].astype(np.float32)
    count = min(n // _FRAME, _MAX_FRAMES)
    starts = np.linspace(0, n - _FRAME, count).astype(int)
    return np.stack([samples[:, s : s + _FRAME] for s in starts], axis=1).astype(np.float32)


def _db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, 1e-10))


def _levels(frames: np.ndarray) -> np.ndarray:
    """Nivel en dB de cada tramo corto: ``(canales, tramos)``."""
    short = frames.reshape(frames.shape[0], -1, _LEVEL)
    return _db(np.mean(np.square(short, dtype=np.float32), axis=2, dtype=np.float64))


def _snr(levels: np.ndarray) -> float:
    """Voz (tramos fuertes) frente a ruido de fondo (tramos flojos), en dB."""
    return float(np.percentile(levels, 90) - np.percentile(levels, 10))


def _phase_loss(frames: np.ndarray, sample_rate: int) -> float:
    """Parte del espectro de la voz que se anula al sumar los canales (0 = nada, 1 = toda)."""
    window = np.hanning(_FRAME).astype(np.float32)
    each = np.zeros(_FRAME // 2 + 1)
    mixed = np.zeros_like(each)
    for k in range(0, frames.shape[1], 100):  # por bloques: no hace falta tener todos los espectros a la vez
        spec = np.fft.rfft(frames[:, k : k + 100] * window, axis=2)
        each += np.mean(np.abs(spec) ** 2, axis=0).sum(axis=0)
        mixed += (np.abs(np.mean(spec, axis=0)) ** 2).sum(axis=0)
    freqs = np.fft.rfftfreq(_FRAME, 1.0 / sample_rate)
    voice = (freqs >= 100) & (freqs <= 6000)
    strong = voice & (each > 1e-4 * each[voice].max(initial=0.0)) & (each > 1e-9)
    if not strong.any():
        return 0.0
    return float(np.mean(mixed[strong] < _COMB_RATIO * each[strong]))


def choose_mono(samples: np.ndarray, sample_rate: int) -> MonoChoice:
    """El mejor mono de una grabación: L+R, salvo que junte mal o que un canal sea claramente mejor.

    Un canal solo se descarta si no se pierde a nadie: con dos micros, uno por persona, se junta.
    """
    channels = samples.shape[0]
    frames = _frames_of(samples)
    levels = _levels(frames)
    loud = np.percentile(levels, 95, axis=1)
    best_loud = float(loud.max())
    if best_loud < -80.0:
        return MonoChoice(MIX, tr("no hay sonido que comparar"))
    alive = [c for c in range(channels) if loud[c] > best_loud - 30.0]
    if len(alive) == 1:
        return MonoChoice(f"ch{alive[0]}", tr("el otro canal está vacío") if channels == 2 else tr("los demás están vacíos"))

    snr = np.array([_snr(levels[c]) for c in range(channels)])
    clipped = np.mean(np.abs(frames) >= _CLIP, axis=(1, 2))
    floor = np.percentile(levels, 10, axis=1)
    speaking = levels > np.maximum(floor + 10.0, loud - 25.0)[:, None]  # voz de cada canal

    def missing(c: int) -> float:
        """Parte de la voz de los otros canales que en este apenas está."""
        others = [o for o in alive if o != c]
        there = np.any(speaking[others], axis=0)
        if not there.any():
            return 0.0
        less = levels[others].max(axis=0) - levels[c]
        usual = max(0.0, float(np.percentile(less[there | speaking[c]], 15)))  # grabado más flojo no es que le falte voz
        return float(np.mean(less[there] - usual > _MISSING_DB))

    whole = [c for c in alive if missing(c) <= _MISSING_SHARE]
    broken = [c for c in alive if clipped[c] > 1e-4 and clipped[c] > 10 * clipped.min()]
    ranked = sorted(whole or alive, key=lambda c: (c in broken, -snr[c]))
    best = ranked[0]
    loss = _phase_loss(frames[alive], sample_rate)
    if loss > 0.5 or (loss > _COMB_SHARE and whole):
        return MonoChoice(f"ch{best}", tr("al juntar los canales se anula parte de la voz"))
    if best in whole:
        if best not in broken and any(c in broken for c in alive):
            return MonoChoice(f"ch{best}", tr("el otro canal está saturado") if channels == 2 else tr("hay canales saturados"))
        mixed = _levels(np.mean(frames, axis=0, keepdims=True))[0]
        if snr[best] - _snr(mixed) >= _SNR_GAIN_DB:
            return MonoChoice(f"ch{best}", tr("es el canal más limpio"))
    return MonoChoice(MIX, tr("los dos canales suman bien") if channels == 2 else tr("los canales suman bien"))
