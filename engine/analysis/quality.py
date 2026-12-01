"""Nota de calidad de voz (1-5) con DNSMOS P.835 de Microsoft, sin referencia.

DNSMOS predice cómo puntuarían oyentes humanos la voz (SIG), el fondo (BAK) y
la calidad global (OVRL). Se usa el modelo ``sig_bak_ovr.onnx`` del DNS
Challenge (CC BY 4.0, Microsoft), que trabaja directamente sobre la onda a
16 kHz en ventanas de 9,01 s, igual que ``dnsmos_local.py`` (modo no
personalizado).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.i18n import tr
from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer

_SR = 16000
_WINDOW = 9.01
_MODEL_LOCK = threading.Lock()
_SESSION = None
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


@dataclass(frozen=True)
class QualityScore:
    overall: float
    speech: float
    background: float

    def label(self) -> str:
        if self.overall >= 3.5:
            return tr("Muy buena")
        if self.overall >= 3.1:
            return tr("Buena")
        if self.overall >= 2.6:
            return tr("Aceptable")
        if self.overall >= 2.0:
            return tr("Pobre")
        return tr("Muy pobre")


def model_path() -> Path:
    from core.paths import AppPaths

    return AppPaths.detect().resolve_resource("models", "dnsmos", "sig_bak_ovr.onnx")


def is_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return model_path().is_file()


def _session():
    global _SESSION
    with _MODEL_LOCK:
        if _SESSION is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            _SESSION = ort.InferenceSession(
                str(model_path()), options, providers=["CPUExecutionProvider"]
            )
        return _SESSION


def score_quality(buffer: AudioBuffer, *, max_windows: int = 8) -> QualityScore | None:
    """Puntúa la voz. En audios largos promedia ``max_windows`` ventanas repartidas."""
    if not is_available() or buffer.num_samples == 0:
        return None
    mono = AudioBuffer(samples=buffer.samples.mean(axis=0, keepdims=True), sample_rate=buffer.sample_rate)
    x = resample_audio(mono, _SR).samples[0].astype(np.float32)
    need = int(_WINDOW * _SR)
    while x.shape[0] < need:
        x = np.concatenate([x, x])
    hops = int(np.floor(x.shape[0] / _SR - _WINDOW)) + 1
    starts = np.arange(hops) * _SR
    if starts.size > max_windows:
        starts = starts[np.linspace(0, starts.size - 1, max_windows).round().astype(int)]
    session = _session()
    sig, bak, ovr = [], [], []
    for start in starts:
        segment = x[start : start + need]
        if segment.shape[0] < need:
            continue
        raw = session.run(None, {"input_1": segment[np.newaxis, :]})[0][0]
        sig.append(_P_SIG(raw[0]))
        bak.append(_P_BAK(raw[1]))
        ovr.append(_P_OVR(raw[2]))
    if not ovr:
        return None
    return QualityScore(overall=float(np.mean(ovr)), speech=float(np.mean(sig)), background=float(np.mean(bak)))
