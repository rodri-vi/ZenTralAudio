"""Mezclador alineado dry/wet, panorámica de potencia constante y mezcla de capas ambientales."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from engine.audio_resampler import resample_audio
from engine.audio_types import AudioBuffer
from engine.dsp.stft import (
    frame_count,
    inverse_chunk,
    iter_spectra,
    overlap_add_chunk,
    overlap_add_norm,
    pad_for_frames,
)


def dry_wet_mix(dry: AudioBuffer, wet: AudioBuffer, wet_ratio: float) -> AudioBuffer:
    """Mezcla lineal compensada entre señal original (dry) y procesada (wet)."""
    ratio = max(0.0, min(1.0, float(wet_ratio)))
    if ratio <= 0.0:
        return dry.copy()

    aligned_wet = wet
    if aligned_wet.sample_rate != dry.sample_rate or aligned_wet.num_samples != dry.num_samples:
        aligned_wet = resample_audio(aligned_wet, dry.sample_rate, target_length=dry.num_samples)

    target_ch = max(dry.channels, aligned_wet.channels)
    # Do not duplicate full-length buffers when they already have the target layout.
    # This matters for long recordings and for repeated intensity adjustments.
    dry_samples = (
        dry.samples if dry.channels == target_ch else dry.match_channels(target_ch).samples
    )
    wet_samples = (
        aligned_wet.samples
        if aligned_wet.channels == target_ch
        else aligned_wet.match_channels(target_ch).samples
    )

    if ratio >= 1.0:
        return AudioBuffer(samples=wet_samples.copy(), sample_rate=dry.sample_rate)

    # Mezcla por bloques para no crear varias matrices temporales del tamaño
    # completo de la grabación (que pueden ocupar cientos de MB en audios largos).
    mixed = np.empty_like(dry_samples, dtype=np.float32)
    dry_flat = dry_samples.reshape(-1)
    wet_flat = wet_samples.reshape(-1)
    mixed_flat = mixed.reshape(-1)
    chunk_samples = 1_048_576
    scratch = np.empty(min(chunk_samples, dry_flat.size), dtype=np.float32)

    for start in range(0, dry_flat.size, chunk_samples):
        end = min(start + chunk_samples, dry_flat.size)
        scratch_view = scratch[: end - start]
        np.multiply(dry_flat[start:end], 1.0 - ratio, out=mixed_flat[start:end])
        np.multiply(wet_flat[start:end], ratio, out=scratch_view)
        np.add(mixed_flat[start:end], scratch_view, out=mixed_flat[start:end])

    return AudioBuffer(samples=mixed, sample_rate=dry.sample_rate)


def apply_pan(buffer: AudioBuffer, pan: float) -> AudioBuffer:
    """Aplica panorámica estéreo (-1.0 izquierda .. 0.0 centro .. +1.0 derecha)."""
    p = max(-1.0, min(1.0, float(pan)))
    stereo = buffer.to_stereo()
    angle = (p + 1.0) * (math.pi / 4.0)  # [0 .. pi/2]
    gain_l = math.cos(angle) * math.sqrt(2.0)
    gain_r = math.sin(angle) * math.sqrt(2.0)

    out = stereo.samples.copy()
    if abs(p) > 1e-4:
        out[0] *= gain_l
        out[1] *= gain_r
    return AudioBuffer(samples=out, sample_rate=stereo.sample_rate)


def tile_with_crossfade(layer: AudioBuffer, target_samples: int, crossfade_samples: int = 2048) -> AudioBuffer:
    """Repite suavemente una grabación ambiental para cubrir la duración objetivo sin clics."""
    if layer.num_samples >= target_samples:
        return AudioBuffer(samples=layer.samples[:, :target_samples].copy(), sample_rate=layer.sample_rate)

    src = layer.samples
    src_len = src.shape[1]
    cf = min(crossfade_samples, max(0, src_len // 4))
    out = np.zeros((src.shape[0], target_samples), dtype=np.float32)

    if cf < 16:
        reps = (target_samples // src_len) + 1
        tiled = np.tile(src, (1, reps))[:, :target_samples]
        return AudioBuffer(samples=tiled, sample_rate=layer.sample_rate)

    step = src_len - cf
    pos = 0
    fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float32)[np.newaxis, :]
    fade_out = 1.0 - fade_in

    first = True
    while pos < target_samples:
        remain = target_samples - pos
        take = min(src_len, remain)
        chunk = src[:, :take].copy()
        if not first and take >= cf:
            chunk[:, :cf] *= fade_in
            out[:, pos : pos + cf] *= fade_out
        out[:, pos : pos + take] += chunk
        pos += step
        first = False

    return AudioBuffer(samples=out, sample_rate=layer.sample_rate)


def mix_ambience_layers(
    voice: AudioBuffer,
    layer_items: list[tuple[AudioBuffer, dict[str, Any]]],
    *,
    master_volume: float = 0.6,
) -> AudioBuffer:
    """Combina capas ambientales con solo, volumen, pan y suma segura sobre la voz."""
    master = max(0.0, min(1.5, float(master_volume)))
    any_solo = any(bool(cfg.get("solo", False)) for _, cfg in layer_items)

    voice_st = voice.to_stereo() if any(buf.channels > 1 or abs(float(cfg.get("pan", 0.0))) > 1e-4 for buf, cfg in layer_items) else voice.copy()
    target_ch = voice_st.channels
    target_sr = voice_st.sample_rate
    target_len = voice_st.num_samples

    amb_mix = np.zeros((target_ch, target_len), dtype=np.float32)
    active_count = 0

    for raw_buf, cfg in layer_items:
        enabled = bool(cfg.get("enabled", True))
        is_solo = bool(cfg.get("solo", False))
        if not enabled or (any_solo and not is_solo):
            continue

        vol = max(0.0, min(1.5, float(cfg.get("volume", 0.35))))
        pan = max(-1.0, min(1.0, float(cfg.get("pan", 0.0))))

        aligned = raw_buf
        if aligned.sample_rate != target_sr:
            aligned = resample_audio(aligned, target_sr)
        looped = tile_with_crossfade(aligned, target_len)
        panned = apply_pan(looped, pan) if target_ch == 2 else looped.to_mono()
        amb_mix += panned.samples * vol
        active_count += 1

    if active_count > 1:
        # Compensación suave para evitar acumulación excesiva con muchas capas
        amb_mix /= math.sqrt(float(active_count)) * 0.85

    combined = voice_st.samples + amb_mix * master
    return AudioBuffer(samples=combined, sample_rate=target_sr)


def spectral_mix(dry: AudioBuffer, wet: AudioBuffer, wet_ratio: float) -> AudioBuffer:
    """Mezcla para los modelos que vuelven a generar la voz, cuya onda no coincide en fase con la original.

    Sumar las dos ondas las cancela a trozos (hasta −6 dB) y suena metálico. Aquí se mezcla cuánto hay de cada
    frecuencia y la onda la pone la que más pesa.
    """
    ratio = max(0.0, min(1.0, float(wet_ratio)))
    if ratio <= 0.0 or ratio >= 1.0:
        return dry_wet_mix(dry, wet, ratio)
    if wet.sample_rate != dry.sample_rate or wet.num_samples != dry.num_samples:
        wet = resample_audio(wet, dry.sample_rate, target_length=dry.num_samples)
    channels = max(dry.channels, wet.channels)
    d, w = dry.match_channels(channels).samples, wet.match_channels(channels).samples
    n_fft, hop = 2048, 512
    win = np.sqrt(np.hanning(n_fft)).astype(np.float32)
    out = np.zeros_like(d, dtype=np.float32)
    for ch in range(channels):
        dp, lead = pad_for_frames(d[ch], n_fft, hop)
        wp, _lead = pad_for_frames(w[ch], n_fft, hop)
        y = np.zeros(dp.shape[0], dtype=np.float32)
        frames = frame_count(dp.shape[0], n_fft, hop)
        for (first, a), (_f, b) in zip(iter_spectra(dp, win, hop, chunk_frames=1024),
                                       iter_spectra(wp, win, hop, chunk_frames=1024), strict=True):
            base = b if ratio >= 0.5 else a
            mag_a, mag_b = np.abs(a), np.abs(b)
            own = mag_b if ratio >= 0.5 else mag_a
            recon = inverse_chunk(base * (((1.0 - ratio) * mag_a + ratio * mag_b) / np.maximum(own, 1e-9)), n_fft)
            recon *= win
            overlap_add_chunk(y, recon, first, hop)
        y /= np.maximum(overlap_add_norm(dp.shape[0], win * win, hop, frames), 1e-6)
        out[ch] = y[lead : lead + dry.num_samples]
    return AudioBuffer(samples=out, sample_rate=dry.sample_rate)
