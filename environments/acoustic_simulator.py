"""Simulacion acustica mediante convolucion IR real y sintesis geometrica algoritmica."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.signal import butter, oaconvolve, sosfilt

from engine.audio_mixer import apply_pan
from engine.audio_types import AudioBuffer
from engine.dsp.spatial import apply_stereo_width


def _apply_air_damping(samples: np.ndarray, sample_rate: int, damping_pct: float) -> np.ndarray:
    """Atenúa progresivamente agudos en la cola reflejada según el parámetro damping (0..100)."""
    d = max(0.0, min(100.0, float(damping_pct))) / 100.0
    if d <= 0.02 or samples.shape[1] < 16:
        return samples
    cutoff = max(1200.0, (sample_rate * 0.45) * (1.0 - 0.82 * d))
    nyq = sample_rate * 0.5
    if cutoff >= nyq * 0.94:
        return samples
    sos = butter(2, cutoff / nyq, btype="lowpass", output="sos")
    return np.asarray(sosfilt(sos, samples, axis=1), dtype=np.float32)


def _apply_predelay(samples: np.ndarray, sample_rate: int, predelay_ms: float) -> np.ndarray:
    delay_frames = max(0, int(round((max(0.0, float(predelay_ms)) / 1000.0) * sample_rate)))
    if delay_frames == 0:
        return samples
    n = samples.shape[1]
    if delay_frames >= n:
        return np.zeros_like(samples, dtype=np.float32)
    out = np.zeros_like(samples, dtype=np.float32)
    out[:, delay_frames:] = samples[:, : n - delay_frames]
    return out


@lru_cache(maxsize=12)
def _build_algorithmic_room_ir_cached(
    sample_rate: int,
    *,
    room_size: float = 45.0,
    decay_s: float = 1.2,
    damping: float = 45.0,
) -> np.ndarray:
    """Genera una respuesta acústica determinista de sala (reflexiones tempranas + cola difusa).

    No pretende sustituir una IR real medida, sino ofrecer una simulación geométrica
    paramétrica real y reproducible cuando no se ha cargado un archivo IR externo.
    """
    rt60 = max(0.10, min(6.0, float(decay_s)))
    size_norm = max(0.05, min(1.0, float(room_size) / 100.0))
    ir_len = max(256, min(sample_rate * 5, int(round(rt60 * sample_rate * 1.15))))
    ir = np.zeros((2, ir_len), dtype=np.float32)

    # 1. Reflexiones tempranas con tiempos primos escalados por tamaño aparente del espacio
    early_base_ms = np.array([7.3, 11.7, 17.9, 23.3, 31.1, 41.9, 53.7, 67.3], dtype=np.float64)
    early_times_ms = early_base_ms * (0.4 + 1.1 * size_norm)
    for idx, t_ms in enumerate(early_times_ms):
        pos = int(round((t_ms / 1000.0) * sample_rate))
        if 0 < pos < ir_len:
            amp = 0.55 * (0.78 ** idx)
            # Decorrelación izquierda/derecha realista
            ir[0, pos] += amp * (1.0 if idx % 2 == 0 else 0.65)
            ir[1, pos] += amp * (0.65 if idx % 2 == 0 else 1.0)

    # 2. Cola difusa densa determinista (suma de pulsos escalonados + envolvente RT60)
    rng = np.random.default_rng(seed=int(round(size_norm * 1000 + rt60 * 100)))
    t_sec = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    decay_env = np.exp(-6.907755 * t_sec / rt60)
    tail_onset = int(round((early_times_ms[1] / 1000.0) * sample_rate))
    tail = rng.standard_normal((2, ir_len)).astype(np.float64) * decay_env[np.newaxis, :] * 0.25
    if tail_onset > 0:
        ramp = np.minimum(1.0, np.arange(ir_len, dtype=np.float64) / float(max(1, tail_onset)))
        tail *= ramp[np.newaxis, :]

    ir_raw = (ir.astype(np.float64) + tail).astype(np.float32)
    ir_damped = _apply_air_damping(ir_raw, sample_rate, damping)

    # Normalizar energía total para mantener coherencia de nivel
    energy = float(np.sqrt(np.mean(np.sum(ir_damped ** 2, axis=1))))
    if energy > 1e-6:
        ir_damped /= energy
    return ir_damped


def build_algorithmic_room_ir(
    sample_rate: int,
    *,
    room_size: float = 45.0,
    decay_s: float = 1.2,
    damping: float = 45.0,
) -> AudioBuffer:
    """Obtiene la IR paramétrica desde una caché LRU y devuelve una copia segura."""
    cached = _build_algorithmic_room_ir_cached(
        int(sample_rate),
        room_size=float(room_size),
        decay_s=float(decay_s),
        damping=float(damping),
    )
    return AudioBuffer(samples=cached.copy(), sample_rate=int(sample_rate))


HYBRID_CROSSOVER_S = 0.08
HYBRID_FADE_S = 0.04


def _smoothed_band_gain(real: np.ndarray, reference: np.ndarray, n_fft: int, sample_rate: int) -> np.ndarray:
    """Ganancia (lineal, por bin) que lleva el espectro medio de ``real`` al de ``reference`` en tercios de octava."""
    r = np.mean(np.abs(np.fft.rfft(real, n=n_fft, axis=1)) ** 2, axis=0)
    a = np.mean(np.abs(np.fft.rfft(reference, n=n_fft, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    centers = 31.25 * 2 ** (np.arange(0, 30) / 3)
    centers = centers[centers < sample_rate / 2]
    gains_db = []
    for c in centers:
        band = (freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))
        if not band.any():
            gains_db.append(0.0)
            continue
        gains_db.append(10 * np.log10((a[band].mean() + 1e-20) / (r[band].mean() + 1e-20)))
    gains_db = np.clip(np.array(gains_db), -24.0, 24.0)
    curve = np.interp(np.log2(np.maximum(freqs, 20.0)), np.log2(centers), gains_db)
    return (10 ** (curve / 20)).astype(np.float32)


def hybrid_room_ir(real: np.ndarray, algorithmic: np.ndarray, sample_rate: int) -> np.ndarray:
    """Primeras reflexiones de la IR real + cola algorítmica (tamaño, decaimiento, absorción).

    Una IR real aporta el carácter de la sala (baño, pasillo, catedral) en sus
    primeros ~80 ms; la cola la genera el motor para que los controles de
    decaimiento y tamaño sigan funcionando. Para que el nivel y el timbre no
    cambien respecto a la simulación algorítmica:
    - se quita el sonido directo de la IR real (ya lo aporta la señal seca);
    - se ecualiza su espectro medio al de la IR algorítmica (las IR medidas
      llevan la coloración del altavoz o la palmada con que se grabaron);
    - el resultado conserva la energía de la IR algorítmica.
    """
    real = np.asarray(real, dtype=np.float32)
    alg = np.asarray(algorithmic, dtype=np.float32)
    channels = max(real.shape[0], alg.shape[0])
    if real.shape[0] != channels:
        real = np.repeat(real[:1], channels, axis=0)
    if alg.shape[0] != channels:
        alg = np.repeat(alg[:1], channels, axis=0)
    a = max(1, int(round((HYBRID_CROSSOVER_S - HYBRID_FADE_S / 2) * sample_rate)))
    b = int(round((HYBRID_CROSSOVER_S + HYBRID_FADE_S / 2) * sample_rate))
    length = max(real.shape[1], alg.shape[1], b + 1)

    # Sin sonido directo: silencio hasta 2,5 ms después del pico, con entrada suave de 1 ms.
    real = real.copy()
    peak = int(np.argmax(np.max(np.abs(real), axis=0)))
    cut = min(real.shape[1], peak + int(0.0025 * sample_rate))
    ramp = min(real.shape[1] - cut, max(1, int(0.001 * sample_rate)))
    real[:, :cut] = 0.0
    real[:, cut:cut + ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)

    n_fft = 1 << int(math.ceil(math.log2(length * 2)))
    gain = _smoothed_band_gain(real[:, :b], alg[:, :b] if alg.shape[1] >= b else alg, n_fft, sample_rate)
    real = np.fft.irfft(np.fft.rfft(real, n=n_fft, axis=1) * gain, n=n_fft, axis=1)[:, :length].astype(np.float32)

    real_p = np.zeros((channels, length), dtype=np.float32)
    real_p[:, : real.shape[1]] = real[:, :length]
    alg_p = np.zeros((channels, length), dtype=np.float32)
    alg_p[:, : alg.shape[1]] = alg

    w_real = np.zeros(length, dtype=np.float32)
    w_real[:a] = 1.0
    phase = np.linspace(0.0, np.pi / 2, b - a, dtype=np.float32)
    w_real[a:b] = np.cos(phase)
    w_alg = np.zeros(length, dtype=np.float32)
    w_alg[a:b] = np.sin(phase)
    w_alg[b:] = 1.0

    rms_real = float(np.sqrt(np.mean(real_p[:, a:b] ** 2)))
    rms_alg = float(np.sqrt(np.mean(alg_p[:, a:b] ** 2)))
    tail_gain = rms_real / rms_alg if rms_alg > 1e-12 and rms_real > 1e-12 else 1.0
    out = real_p * w_real + alg_p * (w_alg * np.float32(tail_gain))

    e_alg = float(np.sum(alg.astype(np.float64) ** 2))
    e_out = float(np.sum(out.astype(np.float64) ** 2))
    if e_alg > 0 and e_out > 0:
        out *= np.float32(math.sqrt(e_alg / e_out))
    return out


class _ArrayLRU:
    """Caché LRU de arrays de solo lectura acotada por número de entradas y bytes.

    Siempre conserva al menos la entrada más reciente, aunque supere el
    presupuesto, para no perder la reutilización en grabaciones muy largas.
    """

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            value = self._store.get(key)
            if value is not None:
                self._store.move_to_end(key)
            return value

    def put(self, key: str, value: np.ndarray) -> None:
        value.setflags(write=False)
        with self._lock:
            self._store.pop(key, None)
            self._store[key] = value
            total = sum(int(v.nbytes) for v in self._store.values())
            while len(self._store) > 1 and (
                len(self._store) > self.max_entries or total > self.max_bytes
            ):
                _, oldest = self._store.popitem(last=False)
                total -= int(oldest.nbytes)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    @property
    def nbytes(self) -> int:
        with self._lock:
            return sum(int(v.nbytes) for v in self._store.values())


# Dos entradas: la voz original y la procesada (ver ``components`` más abajo).
_WET_CACHE = _ArrayLRU(max_entries=2, max_bytes=512 * 1024 * 1024)
_DIRECT_CACHE = _ArrayLRU(max_entries=2, max_bytes=512 * 1024 * 1024)
_CONVOLUTION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ZenTralConv")


def configure_acoustic_cache_budget(max_bytes: int) -> None:
    """Ajusta el presupuesto de memoria de las cachés acústicas (por caché)."""
    _WET_CACHE.max_bytes = max(0, int(max_bytes))
    _DIRECT_CACHE.max_bytes = max(0, int(max_bytes))


def acoustic_cache_bytes() -> int:
    return _WET_CACHE.nbytes + _DIRECT_CACHE.nbytes


def clear_acoustic_caches() -> None:
    """Libera las señales húmeda y directa retenidas para reutilización."""
    _WET_CACHE.clear()
    _DIRECT_CACHE.clear()


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _cached_wet_convolution(
    audio_key: str,
    ir_key: str,
    audio: np.ndarray,
    impulse: np.ndarray,
    *,
    cacheable: bool = True,
) -> np.ndarray:
    """Convolución IR reutilizable sin retener copias de los WAV como claves.

    Devuelve un array de solo lectura compartido con la caché: los consumidores
    deben crear nuevos arrays en lugar de modificarlo (se fuerza con ``write=False``).
    Los dos canales se convolucionan en paralelo; la FFT de SciPy libera el GIL.
    """
    key = f"{audio_key}:{ir_key}:{audio.shape}:{impulse.shape}"
    cached = _WET_CACHE.get(key)
    if cached is not None:
        return cached

    n = audio.shape[1]
    channels = audio.shape[0]

    def convolve_channel(channel: int) -> np.ndarray:
        conv = oaconvolve(audio[channel], impulse[channel], mode="full")[:n]
        return conv.astype(np.float32, copy=False)

    out = np.empty((channels, n), dtype=np.float32)
    for channel, result in enumerate(_CONVOLUTION_POOL.map(convolve_channel, range(channels))):
        out[channel] = result
    if cacheable:
        _WET_CACHE.put(key, out)
    return out


def _cached_direct_damping(
    token: str, samples: np.ndarray, sample_rate: int, damping_pct: float, *, cacheable: bool = True
) -> np.ndarray:
    """Absorción aérea de la voz directa; solo depende de la voz y de la distancia."""
    key = f"{token}:{samples.shape}:{sample_rate}:{damping_pct:.6f}"
    cached = _DIRECT_CACHE.get(key)
    if cached is not None:
        return cached
    damped = _apply_air_damping(samples, sample_rate, damping_pct)
    if damped is samples:
        return samples
    if cacheable:
        _DIRECT_CACHE.put(key, damped)
    return damped


def _content_key(samples: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(samples, dtype=np.float32)
    return hashlib.blake2b(contiguous.view(np.uint8), digest_size=12).hexdigest()


def simulate_acoustic_space(
    voice: AudioBuffer,
    *,
    ir_buffer: AudioBuffer | None,
    acoustics: dict[str, float],
    cache_token: str | None = None,
    components: list[tuple[AudioBuffer, str, float]] | None = None,
    cacheable: bool = True,
    hybrid_ir: bool = False,
) -> AudioBuffer:
    """Aplica convolución IR o simulación algorítmica más distancia aparente, anchura y pan.

    Con ``hybrid_ir`` la IR real solo aporta las primeras reflexiones y la cola
    es algorítmica (IRs de serie: los controles de decaimiento siguen activos).
    Sin él, una IR cargada por el usuario se usa tal cual.

    ``cache_token`` identifica de forma determinista el contenido de ``voice``
    (lo proporciona el pipeline a partir de sus claves de caché). Si se omite, se
    calcula un hash del contenido. Con él se reutilizan la señal húmeda (la
    convolución, la parte cara) y la voz directa filtrada cuando solo cambian
    mezcla, niveles, predelay, anchura o panorámica.

    ``components`` describe ``voice`` como combinación lineal ``Σ peso·señal``
    (p. ej. original y voz procesada según la intensidad). Como la convolución y
    el filtrado son lineales, se reutilizan sus resultados por separado y un
    cambio de intensidad ya no requiere volver a convolucionar.
    """
    sr = voice.sample_rate
    room_size = float(acoustics.get("room_size", 45.0))
    reverb_mix = max(0.0, min(1.0, float(acoustics.get("reverb_mix", 28.0)) / 100.0))
    decay_s = float(acoustics.get("decay_s", 1.2))
    predelay_ms = float(acoustics.get("predelay_ms", 14.0))
    damping = float(acoustics.get("damping", 45.0))
    direct_level = max(0.0, min(1.5, float(acoustics.get("direct_level", 100.0)) / 100.0))
    reflected_level = max(0.0, min(1.5, float(acoustics.get("reflected_level", 40.0)) / 100.0))
    stereo_width = max(0.0, min(1.5, float(acoustics.get("stereo_width", 100.0)) / 100.0))
    distance = max(0.0, min(1.0, float(acoustics.get("apparent_distance", 20.0)) / 100.0))
    pan = max(-1.0, min(1.0, float(acoustics.get("pan", 0.0)) / 100.0))

    # Convertir voz a estéreo para imagen espacial consistente. Cada parte es
    # (muestras estéreo, clave de caché, peso).
    if components:
        parts = [
            (np.ascontiguousarray(buf.to_stereo().samples, dtype=np.float32), key, float(weight))
            for buf, key, weight in components
            if abs(float(weight)) > 1e-9
        ]
    else:
        voice_samples = np.ascontiguousarray(voice.to_stereo().samples, dtype=np.float32)
        parts = [(voice_samples, cache_token or ("nocache" if not cacheable else _content_key(voice_samples)), 1.0)]
    n = parts[0][0].shape[1] if parts else voice.num_samples

    def _weighted_sum(arrays: list[tuple[np.ndarray, float]]) -> np.ndarray:
        total = np.multiply(arrays[0][0], np.float32(arrays[0][1]), dtype=np.float32)
        for array, weight in arrays[1:]:
            total += array * np.float32(weight)
        return total

    # Simulación de absorción aérea en voz directa según distancia aparente
    if distance > 0.05:
        direct_parts = [
            (_cached_direct_damping(key, samples, sr, distance * 65.0, cacheable=cacheable), weight)
            for samples, key, weight in parts
        ]
    else:
        direct_parts = [(samples, weight) for samples, _key, weight in parts]
    if not direct_parts:
        return AudioBuffer(samples=np.zeros((2, n), dtype=np.float32), sample_rate=sr)
    direct_sig = (
        direct_parts[0][0]
        if len(direct_parts) == 1 and direct_parts[0][1] == 1.0
        else _weighted_sum(direct_parts)
    )

    # Nivel efectivo directo vs reflejado ajustado por distancia aparente
    eff_direct = direct_level * (1.0 - 0.45 * distance)
    eff_reflected = reflected_level * (1.0 + 0.65 * distance)

    if reverb_mix <= 0.005 or eff_reflected <= 0.005:
        out = AudioBuffer(samples=direct_sig * np.float32(eff_direct), sample_rate=sr)
        out = apply_stereo_width(out, width=stereo_width)
        return apply_pan(out, pan) if abs(pan) > 1e-4 else out

    if ir_buffer is not None and not hybrid_ir:
        ir_samples = _apply_air_damping(ir_buffer.to_stereo().samples, sr, damping * 0.6)
    else:
        ir_samples = build_algorithmic_room_ir(sr, room_size=room_size, decay_s=decay_s, damping=damping).samples
        if ir_buffer is not None:
            real = _apply_air_damping(ir_buffer.to_stereo().samples, sr, damping * 0.6)
            ir_samples = hybrid_room_ir(real, ir_samples, sr)

    # Overlap-add es más eficiente que una FFT global para voz larga + IR de varios segundos.
    ir_contiguous = np.ascontiguousarray(ir_samples, dtype=np.float32)
    ir_key = _content_key(ir_contiguous)
    wet_parts = [
        (_cached_wet_convolution(key, ir_key, samples, ir_contiguous, cacheable=cacheable), weight)
        for samples, key, weight in parts
    ]
    wet = wet_parts[0][0] if len(wet_parts) == 1 and wet_parts[0][1] == 1.0 else _weighted_sum(wet_parts)

    # Mezcla dry/wet equivalente a dry_wet_mix(directo, húmedo con predelay) seguida de
    # la compensación de nivel, calculada en un único array de salida.
    compensation = 1.0 / max(0.8, math.sqrt(1.0 - reverb_mix * 0.25))
    dry_gain = np.float32(eff_direct * (1.0 - reverb_mix) * compensation)
    wet_gain = np.float32(eff_reflected * reverb_mix * compensation)
    mixed = np.multiply(direct_sig, dry_gain, dtype=np.float32)
    delay_frames = max(0, int(round((max(0.0, predelay_ms) / 1000.0) * sr)))
    if delay_frames < n:
        scratch = np.multiply(wet[:, : n - delay_frames], wet_gain, dtype=np.float32)
        mixed[:, delay_frames:] += scratch
        del scratch

    if abs(stereo_width - 1.0) >= 1e-4:
        _stereo_width_inplace(mixed, stereo_width)
    if abs(pan) > 1e-4:
        angle = (pan + 1.0) * (math.pi / 4.0)
        mixed[0] *= np.float32(math.cos(angle) * math.sqrt(2.0))
        mixed[1] *= np.float32(math.sin(angle) * math.sqrt(2.0))
    return AudioBuffer(samples=mixed, sample_rate=sr)


def _stereo_width_inplace(samples: np.ndarray, width: float) -> None:
    """Matriz Mid/Side idéntica a ``apply_stereo_width`` sin copias completas extra."""
    w = np.float32(max(0.0, min(2.0, float(width))))
    left = samples[0]
    right = samples[1]
    mid = (left + right) * np.float32(0.5)
    side = (left - right) * np.float32(0.5 * w)
    np.add(mid, side, out=left)
    np.subtract(mid, side, out=right)
