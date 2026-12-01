"""Tira de canal en tiempo real: la misma cadena que ``channel_strip``, bloque a bloque.

``apply_channel_strip`` procesa la grabación entera; es lo que se exporta. Aquí está la misma
cadena (EQ → puerta → expansor → compresor → limitador → salida) como procesador con estado,
para oír cada mando mientras se mueve. Trabaja por saltos de 1 ms, como la versión completa.

- **Sin retardo añadido.** Los procesos necesitan ver 13 ms por delante; como la grabación ya
  está en memoria, se lee por adelantado y lo que sale está en su sitio.
- **Sin chasquidos.** Los filtros pasan de unos valores a otros de forma gradual (el triángulo
  de estabilidad de un filtro de 2.º orden es convexo: cualquier valor intermedio es estable),
  y las ganancias se suavizan.
- **Sin frenar la interfaz.** Un único núcleo compilado que suelta el GIL: ~1 % de un núcleo.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import numpy as np
from scipy.signal import butter

from engine.dsp.channel_strip import _lowshelf_sos, is_active, normalized
from engine.dsp.dynamics import HOLD_MS
from engine.dsp.equalizer import _highshelf_sos, _peaking_sos

logger = logging.getLogger("zentralaudio.dsp.realtime")

SECTIONS = 6
GATE_DELAY, EXP_DELAY, COMP_DELAY, LIM_DELAY = 3, 1, 1, 4  # en saltos de 1 ms
DELAY_HOPS = GATE_DELAY + EXP_DELAY + COMP_DELAY + 2 * LIM_DELAY
PRE_ROLL_HOPS = 600  # al saltar de posición, los detectores se preparan con lo anterior
RING = 1024
COMP_HOLD = HOLD_MS  # saltos de 1 ms
SHORT = 8
SAFETY_CEILING_DB = -1.05
SMOOTH_S = 0.015
_IDENTITY = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])

# Posiciones del vector de parámetros del núcleo.
(G_ON, G_THR, G_RANGE, G_OPEN, G_CLOSE, G_HOLD, E_ON, E_THR, E_RATIO, E_OPEN, E_CLOSE, C_ON, C_THR, C_SLOPE, C_KNEE,
 C_ATT, C_REL, C_MAKEUP, L_DRIVE, L_CEIL, OUT_GAIN, SAFETY, L_REL, SMOOTH) = range(24)
N_PARAMS = 24


def eq_matrix(params: dict[str, Any], sr: int) -> np.ndarray:
    """Ecualizador como 6 secciones fijas (identidad las apagadas) para poder pasar de unas a otras."""
    p = normalized(params)
    nyq = sr / 2
    out = np.tile(_IDENTITY, (SECTIONS, 1))
    if not (p["enabled"] and p["eq_enabled"]):
        return out
    if 22.0 < p["hp_freq"] < nyq * 0.9:
        out[0] = butter(2, p["hp_freq"] / nyq, btype="highpass", output="sos")[0]
    if abs(p["low_gain"]) > 0.05:
        out[1] = _lowshelf_sos(p["low_freq"], p["low_gain"], sr)[0]
    for k, band in ((2, "mid1"), (3, "mid2")):
        if abs(p[f"{band}_gain"]) > 0.05:
            out[k] = _peaking_sos(p[f"{band}_freq"], p[f"{band}_gain"], p[f"{band}_q"], sr)[0]
    if abs(p["high_gain"]) > 0.05:
        out[4] = _highshelf_sos(p["high_freq"], p["high_gain"], 0.707, sr)[0]
    if p["lp_freq"] < min(19900.0, nyq * 0.95):
        out[5] = butter(2, p["lp_freq"] / nyq, btype="lowpass", output="sos")[0]
    return out


def parameter_vector(params: dict[str, Any], sr: int, hop: int) -> np.ndarray:
    p = normalized(params)
    on = is_active(p)
    block_s = hop / sr

    def coef(ms: float) -> float:
        return math.exp(-1.0 / max(1e-4, float(ms) / 1000.0 / block_s))

    v = np.zeros(N_PARAMS, dtype=np.float64)
    v[G_ON], v[G_THR], v[G_RANGE] = float(on and p["gate_enabled"]), p["gate_threshold"], abs(p["gate_range"])
    v[G_OPEN], v[G_CLOSE] = coef(p["gate_attack"]), coef(p["gate_release"])
    v[G_HOLD] = min(RING - 8, max(0, round(p["gate_hold"] / 1000.0 / block_s)))
    v[E_ON], v[E_THR], v[E_RATIO] = float(on and p["exp_enabled"]), p["exp_threshold"], max(1.0, p["exp_ratio"])
    v[E_OPEN], v[E_CLOSE] = coef(p["exp_attack"]), coef(p["exp_release"])
    comp = on and p["comp_enabled"] and p["comp_ratio"] > 1.01
    v[C_ON], v[C_THR], v[C_SLOPE] = float(comp), p["comp_threshold"], 1.0 - 1.0 / max(1.01, p["comp_ratio"])
    v[C_KNEE] = max(0.0, p["comp_knee"]) * 0.5
    v[C_ATT], v[C_REL] = coef(p["comp_attack"]), coef(p["comp_release"])
    v[C_MAKEUP] = p["comp_makeup"] if comp else 0.0
    lim = on and p["lim_enabled"]
    v[L_DRIVE] = 10 ** (p["lim_drive"] / 20) if lim else 1.0
    v[L_CEIL] = 10 ** ((min(-0.1, p["lim_ceiling"]) - 0.05) / 20) if lim else 1e9
    v[OUT_GAIN] = 10 ** (p["output_gain"] / 20) if on else 1.0
    v[SAFETY] = 10 ** (SAFETY_CEILING_DB / 20)
    v[L_REL] = math.exp(-block_s / 0.05)
    v[SMOOTH] = math.exp(-block_s / SMOOTH_S)
    return v


def _ramp(buf, hop, a, b, c):  # noqa: ANN001, ANN202
    """Multiplica un salto por la ganancia (dB) interpolada entre los centros de tres saltos."""
    for i in range(hop):
        f = (i - 0.5 * hop) / hop
        g = b + (a - b) * (-f) if f < 0.0 else b + (c - b) * f
        lin = 10.0 ** (g / 20.0)
        for ch in range(buf.shape[0]):
            buf[ch, i] *= lin


def _peak(buf, hop):  # noqa: ANN001, ANN202
    best = 0.0
    for ch in range(buf.shape[0]):
        for i in range(hop):
            v = abs(buf[ch, i])
            if v > best:
                best = v
    return best


def _limit(buf, hop, peak, ceiling, rel, gains, held, avg, delay, st, k, c):  # noqa: ANN001, ANN202
    """Limitador con anticipación: la ganancia baja en rampa y llega a tiempo al pico."""
    short = gains.shape[0]
    g = 1.0 if peak <= ceiling else ceiling / peak
    gains[c % short] = g
    low = 1.0
    for j in range(5):
        v = gains[(c - j) % short]
        if v < low:
            low = v
    cur = st[k]
    cur = low if low < cur else min(low, rel * cur + (1.0 - rel) * low)
    st[k] = cur
    held[c % short] = cur
    avg[c % short] = (held[c % short] + held[(c - 1) % short] + held[(c - 2) % short]) / 3.0
    a0, a1, a2 = avg[(c - 2) % short], avg[(c - 1) % short], avg[c % short]
    for ch in range(buf.shape[0]):
        for i in range(hop):
            v = buf[ch, i]
            buf[ch, i] = delay[(c - 4) % short, ch, i]
            delay[c % short, ch, i] = v
    for i in range(hop):
        f = (i - 0.5 * hop) / hop
        gain = a1 + (a0 - a1) * (-f) if f < 0.0 else a1 + (a2 - a1) * f
        for ch in range(buf.shape[0]):
            buf[ch, i] *= gain
    return a1


def _process(x, out, hop, hops, c0, sos0, sos1, par0, par, z, env, e_comp, d_gate, d_exp, d_comp, d_lim, d_safe,  # noqa: ANN001, ANN202
             s_gate, s_exp, s_comp, g_lim, h_lim, a_lim, g_safe, h_safe, a_safe, st, meters):
    ch_n = x.shape[0]
    buf = np.zeros((ch_n, hop))
    for n in range(hops):
        c = c0 + n
        # --- ecualizador (los coeficientes avanzan hacia los nuevos a lo largo del bloque)
        f0 = n / hops
        for ch in range(ch_n):
            for i in range(hop):
                buf[ch, i] = x[ch, n * hop + i]
        for s in range(sos1.shape[0]):
            w = f0 + 1.0 / hops
            b0 = sos0[s, 0] + (sos1[s, 0] - sos0[s, 0]) * w
            b1 = sos0[s, 1] + (sos1[s, 1] - sos0[s, 1]) * w
            b2 = sos0[s, 2] + (sos1[s, 2] - sos0[s, 2]) * w
            a1 = sos0[s, 4] + (sos1[s, 4] - sos0[s, 4]) * w
            a2 = sos0[s, 5] + (sos1[s, 5] - sos0[s, 5]) * w
            for ch in range(ch_n):
                z0, z1 = z[ch, s, 0], z[ch, s, 1]
                for i in range(hop):
                    v = buf[ch, i]
                    y = b0 * v + z0
                    z0 = b1 * v - a1 * y + z1
                    z1 = b2 * v - a2 * y
                    buf[ch, i] = y
                z[ch, s, 0], z[ch, s, 1] = z0, z1

        # --- puerta: ve 2 ms por delante y se mantiene abierta ``hold``
        peak = _peak(buf, hop)
        env[c % env.shape[0]] = 20.0 * math.log10(max(peak, 1e-6))
        target = 0.0
        if par[G_ON] > 0.5:
            level = -240.0
            for j in range(int(par[G_HOLD]) + 3):
                v = env[(c - j) % env.shape[0]]
                if v > level:
                    level = v
            target = max(min(0.0, level - par[G_THR]) * 9.0, -par[G_RANGE])
        k = par[G_CLOSE] if target < st[0] else par[G_OPEN]
        st[0] = k * st[0] + (1.0 - k) * target
        s_gate[0], s_gate[1], s_gate[2] = s_gate[1], s_gate[2], st[0]
        for ch in range(ch_n):
            for i in range(hop):
                v = buf[ch, i]
                buf[ch, i] = d_gate[(c - 3) % 8, ch, i]
                d_gate[c % 8, ch, i] = v
        # st[0] es el valor del salto c−2; el que sale es el c−3.
        _ramp(buf, hop, s_gate[0], s_gate[1], s_gate[2])
        meters[0] = s_gate[1]

        # --- expansor
        target = 0.0
        if par[E_ON] > 0.5:
            level = 20.0 * math.log10(max(_peak(buf, hop), 1e-6))
            target = max(min(0.0, level - par[E_THR]) * (par[E_RATIO] - 1.0), -30.0)
        k = par[E_CLOSE] if target < st[1] else par[E_OPEN]
        st[1] = k * st[1] + (1.0 - k) * target
        s_exp[0], s_exp[1], s_exp[2] = s_exp[1], s_exp[2], st[1]
        for ch in range(ch_n):
            for i in range(hop):
                v = buf[ch, i]
                buf[ch, i] = d_exp[(c - 1) % 8, ch, i]
                d_exp[c % 8, ch, i] = v
        _ramp(buf, hop, s_exp[0], s_exp[1], s_exp[2])
        meters[1] = s_exp[1]

        # --- compresor
        target = 0.0
        e_comp[c % e_comp.shape[0]] = 20.0 * math.log10(max(_peak(buf, hop), 1e-6))
        if par[C_ON] > 0.5:
            over = -240.0  # con la misma retención que ``apply_compressor``
            for j in range(COMP_HOLD + 1):
                v = e_comp[(c - j) % e_comp.shape[0]]
                if v > over:
                    over = v
            over -= par[C_THR]
            knee = par[C_KNEE]
            if knee > 0.01 and -knee < over < knee:
                target = -par[C_SLOPE] * (over + knee) ** 2 / (4.0 * knee)
            elif over >= knee and over > 0.0:
                target = -par[C_SLOPE] * over
        k = par[C_ATT] if target < st[2] else par[C_REL]
        st[2] = k * st[2] + (1.0 - k) * target
        st[3] = par[SMOOTH] * st[3] + (1.0 - par[SMOOTH]) * par[C_MAKEUP]
        s_comp[0], s_comp[1], s_comp[2] = s_comp[1], s_comp[2], st[2] + st[3]
        meters[2] = st[2]
        for ch in range(ch_n):
            for i in range(hop):
                v = buf[ch, i]
                buf[ch, i] = d_comp[(c - 1) % 8, ch, i]
                d_comp[c % 8, ch, i] = v
        _ramp(buf, hop, s_comp[0], s_comp[1], s_comp[2])

        # --- limitador, salida y seguridad
        old = st[4]
        st[4] = par[SMOOTH] * old + (1.0 - par[SMOOTH]) * par[L_DRIVE]
        for i in range(hop):
            g = old + (st[4] - old) * (i + 1) / hop
            for ch in range(ch_n):
                buf[ch, i] *= g
        meters[3] = _limit(buf, hop, _peak(buf, hop), par[L_CEIL], par[L_REL], g_lim, h_lim, a_lim, d_lim, st, 6, c)
        old = st[5]
        st[5] = par[SMOOTH] * old + (1.0 - par[SMOOTH]) * par[OUT_GAIN]
        for i in range(hop):
            g = old + (st[5] - old) * (i + 1) / hop
            for ch in range(ch_n):
                buf[ch, i] *= g
        _limit(buf, hop, _peak(buf, hop), par[SAFETY], par[L_REL], g_safe, h_safe, a_safe, d_safe, st, 7, c)
        for ch in range(ch_n):
            for i in range(hop):
                out[ch, n * hop + i] = buf[ch, i]


_LOCK = threading.Lock()
_KERNEL: Any = None
_TRIED = False


def _compile() -> Any:
    """Compila el núcleo (unos segundos la primera vez). ``None`` si Numba no está."""
    global _KERNEL, _TRIED, _ramp, _peak, _limit
    with _LOCK:
        if _TRIED:
            return _KERNEL
        try:
            from numba import njit

            opts = {"nogil": True, "fastmath": False, "cache": False}
            _ramp, _peak, _limit = (njit(**opts)(f) for f in (_ramp, _peak, _limit))
            kernel = njit(**opts)(_process)
            probe = RealtimeStrip(48000, 1, _kernel=kernel)
            probe.render(np.zeros((1, 4800), np.float32), 0, 1024)
            _KERNEL = kernel
        except Exception as exc:  # pragma: no cover - depende del entorno
            logger.warning("Dinámica en tiempo real no disponible: %s", exc)
            _KERNEL = None
        _TRIED = True
        return _KERNEL


def ready() -> bool:
    return _KERNEL is not None


def warm_up(background: bool = True) -> None:
    if _TRIED:
        return
    if background:
        threading.Thread(target=_compile, name="realtime-strip", daemon=True).start()
    else:
        _compile()


class RealtimeStrip:
    """Procesa la grabación a partir de cualquier posición. ``render`` va en el hilo de audio."""

    def __init__(self, sample_rate: int, channels: int, params: dict[str, Any] | None = None, *,
                 _kernel: Any = None) -> None:
        self.sr = int(sample_rate)
        self.channels = max(1, int(channels))
        self.hop = max(1, int(self.sr * 0.001))
        self.meters = np.zeros(4)  # dB de puerta, expansor y compresor; ganancia lineal del limitador
        self._kernel = _kernel
        self._target = (eq_matrix(params or {}, self.sr), parameter_vector(params or {}, self.sr, self.hop))
        self._current = self._target
        self._start: Any = None
        self._fifo = np.zeros((self.channels, 0), dtype=np.float32)
        self._out_pos = -1
        self._reset()

    def set_params(self, params: dict[str, Any], *, keep_start: bool = False) -> None:
        """Se puede llamar desde la interfaz mientras suena: el cambio entra en el siguiente bloque.

        ``keep_start``: los valores anteriores preparan los detectores al (re)empezar, y desde ahí
        se avanza hacia los nuevos: al tocar el primer mando no hay salto.
        """
        start = self._target if keep_start else None
        self._start = start
        self._target = (eq_matrix(params, self.sr), parameter_vector(params, self.sr, self.hop))

    def restart(self) -> None:
        self._out_pos = -1

    def _reset(self) -> None:
        ch, hop = self.channels, self.hop
        self._hops = 0
        self._z = np.zeros((ch, SECTIONS, 2))
        self._env = np.full(RING, -120.0)
        self._env_comp = np.full(16, -120.0)
        self._delays = [np.zeros((SHORT, ch, hop)) for _ in range(5)]
        self._ramps = [np.zeros(3) for _ in range(3)]
        self._lims = [np.ones(SHORT) for _ in range(6)]
        first = self._start or self._target
        par = first[1]
        self._st = np.array([0.0, 0.0, 0.0, par[C_MAKEUP], par[L_DRIVE], par[OUT_GAIN], 1.0, 1.0])
        self._current = first

    def _run(self, x: np.ndarray, target: Any = None) -> np.ndarray:
        hops = x.shape[1] // self.hop
        out = np.empty((self.channels, hops * self.hop), dtype=np.float32)
        kernel = self._kernel or _KERNEL or _process
        (sos0, par0), target = self._current, target or self._target
        kernel(x, out, self.hop, hops, self._hops, sos0, target[0], par0, target[1], self._z, self._env, self._env_comp, *self._delays,
               *self._ramps, *self._lims, self._st, self.meters)
        self._current = target
        self._hops += hops
        return out

    def _input(self, base: np.ndarray, start: int, count: int) -> np.ndarray:
        x = np.zeros((self.channels, count), dtype=np.float32)
        a, b = max(0, start), min(base.shape[1], start + count)
        if b > a:
            for ch in range(self.channels):
                x[ch, a - start : b - start] = base[min(ch, base.shape[0] - 1), a:b]
        return x

    def render(self, base: np.ndarray, pos: int, count: int) -> np.ndarray:
        """``count`` muestras ya procesadas que corresponden a ``base[:, pos:]``."""
        hop = self.hop
        if pos != self._out_pos:  # principio, salto o bucle: preparar los detectores con lo anterior
            self._reset()
            first = max(0, pos // hop - PRE_ROLL_HOPS)
            self._in_pos = first * hop
            lead = pos - first * hop + DELAY_HOPS * hop
            hops = -(-lead // hop)
            done = self._run(self._input(base, self._in_pos, hops * hop), self._start)
            self._start = None
            self._in_pos += hops * hop
            self._fifo = done[:, lead:]
            self._out_pos = pos
        need = count - self._fifo.shape[1]
        if need > 0:
            hops = -(-need // hop)
            new = self._run(self._input(base, self._in_pos, hops * hop))
            self._in_pos += hops * hop
            self._fifo = np.concatenate([self._fifo, new], axis=1)
        out, self._fifo = self._fifo[:, :count], self._fifo[:, count:]
        self._out_pos = pos + count
        return out
