"""Huella de hablante: cuánto se parecen dos voces, y qué tramos de una grabación son de la misma persona.

Modelo: WeSpeaker ResNet34-LM (VoxCeleb, CC-BY-4.0), 256 dimensiones, en CPU con
ONNX Runtime (27 MB). No genera nada: solo mide. Se usa para
- elegir los fragmentos más representativos al crear un perfil de voz,
- separar las voces si en la grabación habla más de una persona,
- puntuar cada versión generada y quedarse con la que más se parece.

La entrada es un banco de filtros idéntico al de Kaldi (80 bandas, 25/10 ms,
ventana de Hamming, media restada), que es con lo que se entrenó el modelo.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

WEIGHTS = "speaker_resnet34"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
SR = 16000
MIN_SECONDS = 0.6  # por debajo, la huella no es fiable
_N_FFT, _FRAME, _HOP, _MELS = 512, 400, 160, 80


def model_path(paths: Any) -> Path:
    return Path(paths.models_dir) / WEIGHTS / MODEL_FILE


def available(paths: Any) -> bool:
    return model_path(paths).is_file()


# --------------------------------------------------------------------------- rasgos (Kaldi fbank)


@lru_cache(maxsize=1)
def _mel_banks() -> np.ndarray:
    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    low, high = mel(20.0), mel(SR / 2)
    delta = (high - low) / (_MELS + 1)
    centers = low + delta * np.arange(1, _MELS + 1)
    freqs = mel(np.arange(_N_FFT // 2) * SR / _N_FFT)
    up = (freqs[None, :] - (centers - delta)[:, None]) / delta
    down = ((centers + delta)[:, None] - freqs[None, :]) / delta
    banks = np.maximum(0.0, np.minimum(up, down))
    return np.pad(banks, ((0, 0), (0, 1)))  # la banda de Nyquist no se usa


def fbank(mono16: np.ndarray) -> np.ndarray:
    """Log-mel de Kaldi (tramas, 80) de una señal mono a 16 kHz en [-1, 1]."""
    x = np.asarray(mono16, dtype=np.float64) * 32768.0
    if x.shape[0] < _FRAME:
        x = np.pad(x, (0, _FRAME - x.shape[0]))
    n = 1 + (x.shape[0] - _FRAME) // _HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, _FRAME)[:: _HOP][:n].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    pre = frames.copy()
    pre[:, 1:] -= 0.97 * frames[:, :-1]
    pre[:, 0] -= 0.97 * frames[:, 0]
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(_FRAME) / (_FRAME - 1))
    power = np.abs(np.fft.rfft(pre * window, _N_FFT, axis=1)) ** 2
    mels = power @ _mel_banks().T
    return np.log(np.maximum(mels, np.finfo(np.float32).eps)).astype(np.float32)


def to_mono16(samples: np.ndarray, sr: int) -> np.ndarray:
    x = np.atleast_2d(np.asarray(samples, dtype=np.float32)).mean(axis=0)
    if sr == SR:
        return x
    from engine.audio_resampler import resample_audio
    from engine.audio_types import AudioBuffer

    return resample_audio(AudioBuffer(samples=x[None, :], sample_rate=sr), SR).samples[0]


# --------------------------------------------------------------------------- codificador


class SpeakerEncoder:
    """Calcula huellas de 256 dimensiones normalizadas (la similitud es el producto escalar)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._lock = threading.Lock()

    def embed(self, samples: np.ndarray, sr: int) -> np.ndarray:
        feats = fbank(to_mono16(samples, sr))
        feats = feats - feats.mean(axis=0, keepdims=True)
        with self._lock:
            out = self._session.run(None, {self._input: feats[None].astype(np.float32)})[0]
        v = np.asarray(out, dtype=np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-9)


_ENCODERS: dict[str, SpeakerEncoder] = {}
_ENCODERS_LOCK = threading.Lock()


def get_encoder(paths: Any) -> SpeakerEncoder | None:
    """Codificador compartido (se carga una vez), o ``None`` si el modelo no está instalado."""
    path = model_path(paths)
    if not path.is_file():
        return None
    key = str(path)
    with _ENCODERS_LOCK:
        if key not in _ENCODERS:
            _ENCODERS[key] = SpeakerEncoder(path)
        return _ENCODERS[key]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


def centroid(embeddings: list[np.ndarray] | np.ndarray) -> np.ndarray:
    m = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
    return m / (np.linalg.norm(m) + 1e-9)


# --------------------------------------------------------------------------- voces de una grabación


@dataclass
class Voice:
    """Una voz de la grabación: sus tramos y su huella media."""

    segments: list[tuple[float, float]]
    embedding: np.ndarray
    cohesion: float  # parecido medio de sus tramos con la huella media

    @property
    def seconds(self) -> float:
        return float(sum(b - a for a, b in self.segments))


def split_voices(samples: np.ndarray, sr: int, segments: list[tuple[float, float]], encoder: SpeakerEncoder, *,
                 threshold: float = 0.42, min_share: float = 0.06, max_segments: int = 160) -> list[Voice]:
    """Agrupa tramos de habla por hablante (enlace medio, coseno). La voz con más tiempo va primero.

    ``threshold``: parecido medio mínimo entre dos grupos para considerarlos la misma persona.
    Los grupos con menos de ``min_share`` del tiempo (ruidos, risas, solapes) se descartan.
    """
    usable = [(a, b) for a, b in segments if b - a >= MIN_SECONDS]
    if not usable:
        return []
    if len(usable) > max_segments:  # en grabaciones largas basta una muestra repartida
        usable = [usable[i] for i in np.linspace(0, len(usable) - 1, max_segments).round().astype(int)]
    embs = np.stack([encoder.embed(samples[:, int(a * sr) : int(b * sr)], sr) for a, b in usable])
    if len(usable) == 1:
        labels = np.array([1])
    else:
        from scipy.cluster.hierarchy import fcluster, linkage

        sim = np.clip(embs @ embs.T, -1.0, 1.0)
        iu = np.triu_indices(len(usable), 1)
        labels = fcluster(linkage(1.0 - sim[iu], method="average"), t=1.0 - threshold, criterion="distance")
    total = sum(b - a for a, b in usable)
    voices = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        seconds = sum(usable[i][1] - usable[i][0] for i in idx)
        if seconds < min_share * total and len(voices) + 1 < len(np.unique(labels)):
            continue
        mean = centroid(embs[idx])
        voices.append(Voice([usable[i] for i in idx], mean, float(np.mean(embs[idx] @ mean))))
    voices.sort(key=lambda v: -v.seconds)
    return voices
