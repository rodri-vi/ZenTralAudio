"""Diagnóstico automático de una grabación de voz.

Detecta los problemas más habituales y explica cada uno en lenguaje llano:
ancho de banda (teléfono, compresión), ruido de fondo, saturación, zumbido
eléctrico, reverberación, nivel, estéreo falso y códec de origen. Con ello
recomienda el modelo y el preset adecuados. Todas las medidas son rápidas
(numpy, sin IA) salvo la nota de calidad opcional (DNSMOS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.i18n import tr
from engine.audio_types import AudioBuffer
from engine.dsp.loudness import integrated_loudness

RT60_HIGH = 0.9
RT60_MEDIUM = 0.55
SEVERITY_ORDER = {"ok": 0, "info": 1, "warning": 2, "problem": 3}


@dataclass
class Finding:
    key: str
    title: str
    detail: str
    severity: str = "info"  # ok | info | warning | problem


@dataclass
class Recommendation:
    model_id: str
    preset_id: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class DiagnosticReport:
    findings: list[Finding]
    recommendation: Recommendation
    metrics: dict[str, float]

    def worst_severity(self) -> str:
        return max((f.severity for f in self.findings), key=SEVERITY_ORDER.get, default="ok")


# ---------------------------------------------------------------------------------
# Medidas
# ---------------------------------------------------------------------------------


def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if x.shape[0] < size:
        x = np.pad(x, (0, size - x.shape[0]))
    count = 1 + (x.shape[0] - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return x[idx]


def frame_levels_db(mono: np.ndarray, sr: int, frame_s: float = 0.02) -> np.ndarray:
    size = max(16, int(sr * frame_s))
    rms = np.sqrt(np.mean(np.square(_frames(mono, size, size), dtype=np.float64), axis=1))
    return 20.0 * np.log10(rms + 1e-9)


def _active_spectrum(mono: np.ndarray, sr: int, n_fft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Espectro medio de potencia de las tramas con voz (40 % más energéticas)."""
    hop = n_fft // 2
    frames = _frames(mono, n_fft, hop)
    if frames.shape[0] > 3000:  # audios muy largos: muestreo uniforme
        frames = frames[np.linspace(0, frames.shape[0] - 1, 3000).round().astype(int)]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2
    energy = spec.sum(axis=1)
    active = spec[energy >= np.percentile(energy, 60)]
    return np.fft.rfftfreq(n_fft, 1.0 / sr), active.mean(axis=0)


def effective_bandwidth(mono: np.ndarray, sr: int, drop_db: float = 42.0) -> float:
    """Frecuencia a partir de la cual el espectro de la voz cae ``drop_db`` bajo los medios."""
    freqs, power = _active_spectrum(mono, sr)
    centers = []
    f = 100.0
    while f < sr / 2 * 0.95:
        centers.append(f)
        f *= 2 ** (1 / 6)
    levels = []
    for c in centers:
        band = (freqs >= c / 2 ** (1 / 12)) & (freqs < c * 2 ** (1 / 12))
        levels.append(10 * np.log10(power[band].mean() + 1e-20) if band.any() else -200.0)
    levels = np.array(levels)
    centers_arr = np.array(centers)
    ref = levels[(centers_arr > 400) & (centers_arr < 2500)].mean()
    above = np.flatnonzero(levels > ref - drop_db)
    return float(centers_arr[above[-1]] * 2 ** (1 / 12)) if above.size else float(sr / 2)


def clipping_events(samples: np.ndarray, threshold: float = 0.999, min_run: int = 3) -> int:
    """Número de tramos de ``min_run`` o más muestras consecutivas en el techo digital."""
    hot = (np.abs(samples) >= threshold).any(axis=0).astype(np.int8)
    if not hot.any():
        return 0
    edges = np.diff(np.concatenate([[0], hot, [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.count_nonzero((ends - starts) >= min_run))


def hum_frequency(mono: np.ndarray, sr: int) -> float | None:
    """50 o 60 Hz si hay un zumbido eléctrico con armónicos claramente marcados."""
    n_fft = int(sr)  # resolución de 1 Hz
    frames = _frames(mono, n_fft, n_fft // 2)
    if frames.shape[0] > 120:
        frames = frames[np.linspace(0, frames.shape[0] - 1, 120).round().astype(int)]
    power = (np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    best = None
    for base in (50.0, 60.0):
        prominences = []
        for k in (1, 2, 3):
            f0 = base * k
            peak = power[(freqs > f0 - 1.5) & (freqs < f0 + 1.5)].max()
            ring = power[((freqs > f0 - 12) & (freqs < f0 - 4)) | ((freqs > f0 + 4) & (freqs < f0 + 12))]
            prominences.append(10 * np.log10(peak / (np.median(ring) + 1e-20) + 1e-20))
        score = float(np.mean(sorted(prominences)[1:]))  # las dos más marcadas
        if score > 12.0 and (best is None or score > best[1]):
            best = (base, score)
    return best[0] if best else None


def estimate_rt60(mono: np.ndarray, sr: int) -> float:
    """Estimación ciega aproximada del tiempo de reverberación (s).

    Busca finales de palabra (caídas de energía tras un pico) y ajusta por
    regresión la pendiente de la caída entre −5 y −25 dB respecto al pico, con
    resolución de 5 ms. La sala reverberante alarga esas caídas. Devuelve la
    mediana; NaN si no hay suficientes finales claros. Sirve para clasificar
    (seca / media / reverberante), no como medida acústica precisa.
    """
    hop = max(1, int(sr * 0.005))
    size = hop * 4
    frames = _frames(mono, size, hop)
    level = 10.0 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
    loud = np.percentile(level, 90)
    rts = []
    n = level.shape[0]
    i = 1
    max_len = int(1.2 / 0.005)
    while i < n - 10:
        is_peak = level[i] >= level[i - 1] and level[i] >= level[i + 1] and level[i] > loud - 15
        if not is_peak:
            i += 1
            continue
        seg = level[i : min(n, i + max_len)]
        # La caída debe ser continua: se corta si la energía vuelve a subir 3 dB.
        running_min = np.minimum.accumulate(seg)
        rebound = np.flatnonzero(seg > running_min + 3.0)
        if rebound.size:
            seg = seg[: rebound[0]]
        rel = seg - seg[0]
        # Salas muy reverberantes no caen 25 dB antes de la siguiente palabra:
        # en ese caso basta una caída de 15 dB (rango más corto, algo menos preciso).
        if rel.size < 6 or rel.min() > -15.0:
            i += 1
            continue
        depth = -25.0 if rel.min() <= -25.0 else -15.0
        a = int(np.argmax(rel <= -5.0))
        b = int(np.argmax(rel <= depth))
        if b - a >= 3:
            t = np.arange(a, b + 1) * 0.005
            slope = np.polyfit(t, rel[a : b + 1], 1)[0]  # dB/s (negativa)
            if slope < 0:
                rts.append(-60.0 / slope)
        i += max(b, 1)
    return float(np.median(rts)) if len(rts) >= 5 else float("nan")


# ---------------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------------


def analyze_recording(buffer: AudioBuffer, *, codec_name: str = "", quality=None) -> DiagnosticReport:  # noqa: ANN001
    """Analiza la grabación. ``quality`` (QualityScore, opcional) aporta la nota DNSMOS,
    que detecta ruido mezclado con la voz que las medidas por pausas no ven."""
    sr = buffer.sample_rate
    samples = buffer.samples
    mono = samples.mean(axis=0)
    findings: list[Finding] = []
    metrics: dict[str, float] = {}

    # Ancho de banda
    bandwidth = effective_bandwidth(mono, sr)
    metrics["bandwidth_hz"] = bandwidth
    if bandwidth < 5000:
        findings.append(Finding("bandwidth", tr("Calidad telefónica"),
            tr("La voz solo llega a {0:.1f} kHz: grabación de teléfono o videollamada. Falta brillo y "
               "presencia; la IA generativa puede reconstruirlos.").format(bandwidth / 1000), "problem"))
    elif bandwidth < 10000:
        findings.append(Finding("bandwidth", tr("Ancho de banda limitado"),
            tr("La voz llega a {0:.1f} kHz (compresión o micrófono modesto). Suena algo apagada.").format(bandwidth / 1000), "warning"))
    else:
        findings.append(Finding("bandwidth", tr("Banda completa"),
            tr("La voz conserva frecuencias hasta {0:.1f} kHz.").format(bandwidth / 1000), "ok"))

    # Ruido de fondo (diferencia entre voz y pausas)
    levels = frame_levels_db(mono, sr)
    # El silencio digital absoluto (p. ej. relleno de MP3) no es ruido de fondo.
    audible = levels[levels > -100.0]
    if audible.size == 0:
        audible = levels
    voice = float(np.percentile(audible, 90))
    floor = float(np.percentile(audible, 10))
    snr = voice - floor
    metrics["snr_db"] = snr
    if snr < 20:
        findings.append(Finding("noise", tr("Mucho ruido de fondo"),
            tr("El ruido está solo {0:.0f} dB por debajo de la voz.").format(snr), "problem"))
    elif snr < 32:
        findings.append(Finding("noise", tr("Ruido de fondo audible"),
            tr("El ruido está {0:.0f} dB por debajo de la voz; se nota en las pausas.").format(snr), "warning"))
    else:
        findings.append(Finding("noise", tr("Fondo limpio"), tr("El ruido está {0:.0f} dB por debajo de la voz.").format(snr), "ok"))

    if quality is not None:
        metrics["quality_overall"] = quality.overall
        metrics["quality_background"] = quality.background
        metrics["quality_speech"] = quality.speech
        noise_ok = next((f for f in findings if f.key == "noise" and f.severity == "ok"), None)
        if quality.background < 3.0 and noise_ok is not None:
            findings.remove(noise_ok)
            findings.append(Finding("noise", tr("Ruido mezclado con la voz"),
                tr("Las pausas están limpias, pero hay ruido o artefactos mientras se habla (nota del fondo "
                   "{0:.1f}/5).").format(quality.background), "problem"))
        if quality.speech < 3.0:
            findings.append(Finding("degraded", tr("Voz degradada"),
                tr("La propia voz suena distorsionada o pobre (nota de la voz {0:.1f}/5).").format(quality.speech), "warning"))

    # Saturación
    clips = clipping_events(samples)
    metrics["clipping_events"] = float(clips)
    if clips >= 10:
        findings.append(Finding("clipping", tr("Voz saturada"),
            tr("{0} tramos llegan al techo digital (distorsión). El Modelo 5 está entrenado para repararla.").format(clips), "problem"))
    elif clips > 0:
        findings.append(Finding("clipping", tr("Algún pico saturado"), tr("{0} tramo(s) recortados.").format(clips), "warning"))

    # Zumbido eléctrico
    hum = hum_frequency(mono, sr)
    if hum:
        metrics["hum_hz"] = hum
        findings.append(Finding("hum", tr("Zumbido eléctrico de {0:.0f} Hz").format(hum),
            tr("Hay un zumbido de red ({0:.0f} Hz y armónicos), típico de cables o masa.").format(hum), "warning"))

    # Reverberación
    rt60 = estimate_rt60(mono, sr)
    metrics["rt60_s"] = rt60
    if math.isfinite(rt60):
        if rt60 > RT60_HIGH:
            findings.append(Finding("reverb", tr("Mucha reverberación"),
                tr("La voz tarda en apagarse: sala con eco o micrófono lejano."), "problem"))
        elif rt60 > RT60_MEDIUM:
            findings.append(Finding("reverb", tr("Algo de reverberación"), tr("Se percibe la sala."), "warning"))

    # Nivel
    lufs = integrated_loudness(samples, sr)
    peak_db = 20 * math.log10(float(np.abs(samples).max()) + 1e-12)
    metrics["lufs"] = lufs
    metrics["peak_db"] = peak_db
    if math.isfinite(lufs):
        if lufs < -30:
            findings.append(Finding("level", tr("Volumen muy bajo"), tr("{0:.0f} LUFS (lo habitual en podcast es −16).").format(lufs), "warning"))
        else:
            findings.append(Finding("level", tr("Volumen"), tr("{0:.0f} LUFS, pico {1:.1f} dBFS.").format(lufs, peak_db), "info"))

    # Estéreo falso
    if samples.shape[0] == 2 and np.allclose(samples[0], samples[1], atol=1e-6):
        findings.append(Finding("dual_mono", tr("Estéreo falso"),
            tr("Los dos canales son idénticos: se procesa como mono (la mitad de tiempo)."), "info"))

    # Códec de origen
    codec = (codec_name or "").upper()
    lossy = next((c for c in ("MP2", "MP3", "AAC", "OPUS", "VORBIS", "AMR", "GSM") if c in codec), None)
    if lossy:
        findings.append(Finding("codec", tr("Audio comprimido ({0})").format(lossy),
            tr("El original viene de un formato con pérdida; los artefactos de compresión no se pueden "
            "eliminar con filtros, pero sí regenerando la voz."), "info"))

    findings.sort(key=lambda f: -SEVERITY_ORDER[f.severity])
    return DiagnosticReport(findings=findings, recommendation=recommend(metrics, findings), metrics=metrics)


def recommend(metrics: dict[str, float], findings: list[Finding]) -> Recommendation:
    keys = {f.key: f.severity for f in findings}
    reasons: list[str] = []
    if keys.get("clipping") == "problem":
        return Recommendation("voicefixer", "maximum_recovery",
            [tr("La saturación solo se repara regenerando la voz; el Modelo 5 está entrenado para ello.")])
    if keys.get("bandwidth") in ("problem", "warning") or keys.get("codec"):
        reasons.append(tr("Falta ancho de banda o hay compresión: hay que reconstruir la voz, no filtrarla."))
        if keys.get("noise") == "problem" or keys.get("reverb") == "problem":
            reasons.append(tr("Además se eliminará el ruido y la reverberación."))
        return Recommendation("studio_enhance", "podcast_enhance", reasons)
    if keys.get("reverb") == "problem":
        return Recommendation("mossformer2_se_48k", "echo_removal",
            [tr("La reverberación es el problema principal: el Modelo 2 la reduce manteniendo 48 kHz.")])
    if keys.get("noise") == "problem":
        return Recommendation("deepfilternet3", "heavy_noise",
            [tr("Banda completa con mucho ruido: el Modelo 1 lo elimina rápido sin perder agudos.")])
    if keys.get("noise") == "warning":
        return Recommendation("deepfilternet3", "noise_removal",
            [tr("Ruido moderado: limpieza rápida conservando la voz original.")])
    return Recommendation("deepfilternet3", "natural_voice",
        [tr("La grabación ya es buena: basta un retoque suave para no alterar la voz.")])
