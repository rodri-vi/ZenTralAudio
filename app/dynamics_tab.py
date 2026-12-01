"""Pestaña DINÁMICA Y EQ: tira de canal de la voz con aspecto de plugin.

Secciones (cada una con su interruptor) y bypass general. Las frecuencias usan
perillas logarítmicas. La curva del ecualizador se dibuja en tiempo real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette
from app.widgets.knob import KnobControl
from app.widgets.safe_paint import safe_paint
from core.i18n import decimal_mark, tr
from engine.dsp.channel_strip import DEFAULTS, PRESETS, eq_response, normalized, preset_params

DEEP_COPPER = Palette.DEEP_COPPER
STEPS = 1000  # resolución de las perillas logarítmicas


@dataclass(frozen=True)
class Param:
    key: str
    title: str
    lo: float
    hi: float
    unit: str
    log: bool = False
    decimals: int = 0
    tip: str = ""

    def to_int(self, value: float) -> int:
        v = min(self.hi, max(self.lo, float(value)))
        if self.log:
            return int(round(math.log(v / self.lo) / math.log(self.hi / self.lo) * STEPS))
        return int(round(v * 10 ** self.decimals))

    def to_value(self, i: int) -> float:
        if self.log:
            return float(self.lo * (self.hi / self.lo) ** (i / STEPS))
        return i / 10 ** self.decimals

    def int_range(self) -> tuple[int, int]:
        return (0, STEPS) if self.log else (int(round(self.lo * 10 ** self.decimals)),
                                            int(round(self.hi * 10 ** self.decimals)))

    def text(self, i: int) -> str:
        v = self.to_value(i)
        if self.unit == "Hz":
            if self.key == "hp_freq" and v <= 20.5:
                return tr("Off")
            if self.key == "lp_freq" and v >= 19900:
                return tr("Off")
            return f"{v / 1000:.1f} kHz".replace(".", decimal_mark()) if v >= 1000 else tr("{0:.0f} Hz").format(v)
        if self.unit == ":1":
            return f"{v:.1f}:1".replace(".", decimal_mark())
        fmt = f"{{:+.{self.decimals}f}}" if self.unit == "dB" and self.lo < 0 < self.hi else f"{{:.{self.decimals}f}}"
        return f"{fmt.format(v)} {self.unit}".replace(".", decimal_mark()).strip()


SECTIONS: list[tuple[str, str, str | None, list[Param]]] = [
    ("FILTERS", Palette.ACCENT_SECONDARY, None, [
        Param("hp_freq", "HPF", 20, 400, "Hz", log=True, tip=tr("Quita graves por debajo (golpes, zumbido).")),
        Param("lp_freq", "LPF", 3000, 20000, "Hz", log=True, tip=tr("Quita agudos por encima (siseo).")),
    ]),
    (tr("LOW SHELF"), Palette.ACCENT_PRIMARY, None, [
        Param("low_freq", tr("Freq"), 40, 500, "Hz", log=True),
        Param("low_gain", tr("Gain"), -12, 12, "dB", decimals=1),
    ]),
    (tr("BELL 1"), Palette.ACCENT_PRIMARY, None, [
        Param("mid1_freq", tr("Freq"), 100, 2000, "Hz", log=True),
        Param("mid1_gain", tr("Gain"), -12, 12, "dB", decimals=1),
        Param("mid1_q", "Q", 0.3, 6, "", decimals=1),
    ]),
    (tr("BELL 2"), Palette.ACCENT_PRIMARY, None, [
        Param("mid2_freq", tr("Freq"), 800, 10000, "Hz", log=True),
        Param("mid2_gain", tr("Gain"), -12, 12, "dB", decimals=1),
        Param("mid2_q", "Q", 0.3, 6, "", decimals=1),
    ]),
    (tr("HIGH SHELF"), Palette.ACCENT_PRIMARY, None, [
        Param("high_freq", tr("Freq"), 3000, 16000, "Hz", log=True),
        Param("high_gain", tr("Gain"), -12, 12, "dB", decimals=1),
    ]),
]
DYN_SECTIONS: list[tuple[str, str, str | None, list[Param]]] = [
    ("GATE", Palette.ACCENT_SECONDARY, "gate_enabled", [
        Param("gate_threshold", tr("Threshold"), -80, -20, "dB", tip=tr("Por debajo de este nivel se cierra.")),
        Param("gate_range", tr("Range"), 0, 80, "dB", tip=tr("Cuánto baja el sonido cuando está cerrada.")),
        Param("gate_attack", tr("Attack"), 0.1, 20, "ms", decimals=1),
        Param("gate_hold", tr("Hold"), 0, 300, "ms", tip=tr("Tiempo abierta tras la última palabra.")),
        Param("gate_release", tr("Release"), 10, 500, "ms"),
    ]),
    ("EXPANDER", DEEP_COPPER, "exp_enabled", [
        Param("exp_threshold", tr("Threshold"), -80, -10, "dB"),
        Param("exp_ratio", tr("Ratio"), 1, 6, ":1", decimals=1, tip=tr("Más ratio = bajan más los sonidos débiles.")),
        Param("exp_attack", tr("Attack"), 0.5, 50, "ms", decimals=1),
        Param("exp_release", tr("Release"), 10, 500, "ms"),
    ]),
    ("COMPRESSOR", Palette.WARNING, "comp_enabled", [
        Param("comp_threshold", tr("Threshold"), -50, 0, "dB", decimals=1,
              tip=tr("Nivel a partir del cual comprime. A 0 dB no comprime: bájalo para empezar.")),
        Param("comp_ratio", tr("Ratio"), 1, 20, ":1", decimals=1),
        Param("comp_attack", tr("Attack"), 0.1, 100, "ms", decimals=1),
        Param("comp_release", tr("Release"), 10, 1000, "ms"),
        Param("comp_knee", tr("Knee"), 0, 18, "dB", decimals=1),
        Param("comp_makeup", tr("Makeup"), 0, 24, "dB", decimals=1),
    ]),
    ("LIMITER", Palette.ERROR, "lim_enabled", [
        Param("lim_drive", tr("Drive"), 0, 18, "dB", decimals=1, tip=tr("Sube el nivel contra el techo.")),
        Param("lim_ceiling", tr("Ceiling"), -12, -0.1, "dB", decimals=1),
    ]),
    ("OUTPUT", Palette.ACCENT_PRIMARY, None, [
        Param("output_gain", tr("Gain"), -24, 12, "dB", decimals=1),
    ]),
]


class PowerSection(QFrame):
    """Sección enmarcada con título y, opcionalmente, interruptor propio."""

    toggled = Signal(bool)

    def __init__(self, title: str, color: str, switchable: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._on = True
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(2)
        head = QHBoxLayout()
        self.power: QPushButton | None = None
        if switchable:
            self.power = QPushButton("●")
            self.power.setCheckable(True)
            self.power.setChecked(True)
            self.power.setFixedSize(22, 22)
            self.power.setToolTip(tr("Activar o desactivar {0}").format(title.lower()))
            self.power.toggled.connect(self._on_power)
            head.addWidget(self.power)
        label = QLabel(title)
        label.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 800; letter-spacing: 1px;")
        head.addWidget(label, stretch=1, alignment=Qt.AlignmentFlag.AlignCenter)
        self.reduction = QLabel("")
        self.reduction.setFixedWidth(52)
        self.reduction.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.reduction.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")
        self.reduction.setToolTip(tr("Reducción de ganancia en este momento."))
        self.reduction.hide()
        head.addWidget(self.reduction)
        lay.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(2)
        lay.addLayout(self.grid, stretch=1)
        self._style_power()

    def _on_power(self, on: bool) -> None:
        self._on = on
        self._style_power()
        for i in range(self.grid.count()):
            w = self.grid.itemAt(i).widget()
            if w is not None:
                w.setEnabled(on)
        self.update()
        self.toggled.emit(on)

    def set_on(self, on: bool) -> None:
        if self.power is not None:
            self.power.blockSignals(True)
            self.power.setChecked(on)
            self.power.blockSignals(False)
            self._on = on
            self._style_power()
            for i in range(self.grid.count()):
                w = self.grid.itemAt(i).widget()
                if w is not None:
                    w.setEnabled(on)
            self.update()

    def theme_changed(self) -> None:
        self._style_power()

    def _style_power(self) -> None:
        if self.power is not None:
            c = self._color.name() if self._on else Palette.BORDER
            self.power.setStyleSheet(f"QPushButton {{ color: {c}; background: {Palette.POWER_BG}; border: 1px solid {c};"
                                     " border-radius: 11px; padding: 0; font-size: 12px; }")

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        p.setBrush(Palette.rgba(Palette.SECTION_FILL))
        col = QColor(self._color if self._on else QColor(Palette.BORDER))
        p.setPen(QPen(col, 2.0))
        p.drawRoundedRect(r, 12, 12)
        p.end()


class EqCurve(QWidget):
    """Respuesta del ecualizador de 20 Hz a 20 kHz, ±15 dB."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._freqs = np.geomspace(20, 20000, 300)
        self._resp = np.zeros_like(self._freqs)
        self._active = True

    def set_params(self, params: dict[str, Any], active: bool) -> None:
        self._resp = eq_response(params, 48000, self._freqs)
        self._active = active
        self.update()

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(Palette.rgba(Palette.CURVE_FILL))
        p.setPen(QPen(Palette.qcolor(Palette.ACCENT_SECONDARY, 140), 1))
        p.drawRoundedRect(r, 10, 10)
        lx = np.log10(self._freqs)
        x0, x1 = lx[0], lx[-1]

        def px(i: int) -> float:
            return r.left() + (lx[i] - x0) / (x1 - x0) * r.width()

        def py(db: float) -> float:
            return r.center().y() - float(np.clip(db, -15, 15)) / 15 * (r.height() / 2 - 8)

        p.setPen(QPen(Palette.rgba(Palette.GRID), 1))
        for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
            x = r.left() + (math.log10(f) - x0) / (x1 - x0) * r.width()
            p.drawLine(QPointF(x, r.top() + 4), QPointF(x, r.bottom() - 4))
        for db in (-12, -6, 0, 6, 12):
            p.drawLine(QPointF(r.left() + 4, py(db)), QPointF(r.right() - 4, py(db)))
        p.setPen(Palette.rgba(Palette.GRID_TEXT))
        for f, label in ((100, "100"), (1000, "1k"), (10000, "10k")):
            x = r.left() + (math.log10(f) - x0) / (x1 - x0) * r.width()
            p.drawText(QPointF(x + 3, r.bottom() - 6), label)
        path = QPainterPath(QPointF(px(0), py(self._resp[0])))
        for i in range(1, len(self._freqs)):
            path.lineTo(px(i), py(self._resp[i]))
        fill = QPainterPath(path)
        fill.lineTo(r.right(), py(0))
        fill.lineTo(r.left(), py(0))
        fill.closeSubpath()
        col = QColor(Palette.ACCENT_PRIMARY if self._active else Palette.BORDER)
        grad = QLinearGradient(r.topLeft(), r.bottomLeft())
        c1, c2 = QColor(col), QColor(col)
        c1.setAlpha(70)
        c2.setAlpha(10)
        grad.setColorAt(0, c1)
        grad.setColorAt(1, c2)
        p.fillPath(fill, grad)
        p.setPen(QPen(col, 2.2))
        p.drawPath(path)
        p.end()


class StripPanel(QFrame):
    """Fondo del «plugin» (degradado cálido como la reverb)."""

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 16, 16)
        bg = QLinearGradient(r.topLeft(), r.bottomRight())
        bg.setColorAt(0.0, QColor(Palette.PLUGIN_TOP))
        bg.setColorAt(0.5, QColor(Palette.PLUGIN_MID))
        bg.setColorAt(1.0, QColor(Palette.PLUGIN_BOTTOM))
        p.fillPath(path, bg)
        glow = QRadialGradient(QPointF(r.width() * 0.7, r.height() * 0.2), r.width() * 0.5)
        glow.setColorAt(0.0, Palette.qcolor(Palette.WARNING, 30))
        glow.setColorAt(1.0, Palette.qcolor(Palette.WARNING, 0))
        p.fillPath(path, glow)
        p.setPen(QPen(Palette.qcolor(Palette.ACCENT_SECONDARY, 170), 1.5))
        p.drawPath(path)
        p.end()


class DynamicsTab(QWidget):
    """Ecualizador y procesadores de dinámica de la voz."""

    strip_changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values = normalized({})
        self._knobs: dict[str, tuple[KnobControl, Param]] = {}
        self._sections: dict[str, PowerSection] = {}
        self._syncing = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        self.panel = StripPanel()
        scroll.setWidget(self.panel)
        root = QVBoxLayout(self.panel)
        root.setContentsMargins(18, 12, 18, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        brand = QLabel(
            tr("<span style=\"color:{0}; font-size:24px; font-weight:800;\">ZenTral</span><span "
               "style=\"color:{1}; font-size:24px; font-weight:800;\">Strip</span>").format(Palette.TEXT_PRIMARY, Palette.ACCENT_PRIMARY)
        )
        brand.setTextFormat(Qt.TextFormat.RichText)
        self.bypass = QPushButton("BYPASS")
        self.bypass.setObjectName("BypassButton")
        self.bypass.setCheckable(True)
        self.bypass.setChecked(True)
        self.bypass.setToolTip(tr("ACTIVO: la tira suena y se exporta. BYPASS: la voz pasa sin tratar."))
        self.bypass.toggled.connect(self._on_bypass)
        self.preset = QComboBox()
        self.preset.addItem(tr("Preset…"), None)
        for name in PRESETS:
            self.preset.addItem(tr(name), name)
        self.preset.activated.connect(self._on_preset)
        reset = QPushButton(tr("Restablecer"))
        reset.clicked.connect(lambda: self.set_values({"enabled": self._values["enabled"]}, emit=True))
        head.addWidget(brand)
        head.addStretch(1)
        head.addWidget(QLabel(tr("Preset:")))
        head.addWidget(self.preset)
        head.addWidget(reset)
        head.addWidget(self.bypass)
        root.addLayout(head)

        # --- ecualizador
        eq_head = QHBoxLayout()
        self._sections["eq"] = eq_box = PowerSection("EQUALIZER", Palette.ACCENT_PRIMARY, True)
        eq_box.toggled.connect(lambda on: self._set("eq_enabled", on))
        self.curve = EqCurve()
        eq_box.grid.addWidget(self.curve, 0, 0, 1, 12)
        col = 0
        for title, color, _switch, params in SECTIONS:
            sub = QLabel(title)
            sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
            eq_box.grid.addWidget(sub, 1, col, 1, len(params))
            for i, prm in enumerate(params):
                eq_box.grid.addWidget(self._make(prm, color, 46), 2, col + i)
            col += len(params)
        eq_head.addWidget(eq_box)
        root.addLayout(eq_head)

        # --- dinámica
        dyn = QHBoxLayout()
        dyn.setSpacing(10)
        for title, color, switch, params in DYN_SECTIONS:
            box = PowerSection(title, color, switch is not None)
            if switch:
                box.toggled.connect(lambda on, k=switch: self._set(k, on))
                self._sections[switch] = box
                box.reduction.show()
            per_row = 3 if len(params) > 4 else 2 if len(params) > 1 else 1
            for i, prm in enumerate(params):
                diameter = 64 if title == "OUTPUT" else 48
                box.grid.addWidget(self._make(prm, color, diameter), i // per_row, i % per_row)
            dyn.addWidget(box, stretch=per_row)
        root.addLayout(dyn)

        self.note = QLabel(tr("Cadena: EQ → Gate → Expander → Compressor → Limiter → Output. "
                           "Se aplica a la voz (después de la restauración y antes del ambiente) al escuchar y al exportar. "
                           "Los cambios se oyen al momento, mientras mueves cada mando."))
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-size: 12px;")
        root.addWidget(self.note)
        root.addStretch(1)
        self.set_values({})

    # ------------------------------------------------------------------ construcción

    def _make(self, prm: Param, color: str, diameter: int) -> KnobControl:
        lo, hi = prm.int_range()
        default = prm.to_int(DEFAULTS[prm.key])
        control = KnobControl(prm.title, minimum=lo, maximum=hi, value=default, formatter=prm.text,
                              accent=color, diameter=diameter, bipolar=prm.lo < 0 < prm.hi and prm.unit == "dB",
                              tooltip=prm.tip)
        control.title.setStyleSheet("font-size: 11px;")
        control.value_label.setStyleSheet("font-size: 11px; font-weight: 600;")
        if prm.log:
            control.knob.setPageStep(50)
        control.knob.valueChanged.connect(lambda i, p=prm: self._set(p.key, p.to_value(i)))
        self._knobs[prm.key] = (control, prm)
        return control

    # ------------------------------------------------------------------ estado

    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def set_values(self, values: dict[str, Any], *, emit: bool = False) -> None:
        self._values = normalized(values)
        self._syncing = True
        try:
            for key, (control, prm) in self._knobs.items():
                control.knob.setValue(prm.to_int(self._values[key]))
            for key, box in self._sections.items():
                box.set_on(bool(self._values["eq_enabled" if key == "eq" else key]))
            self.bypass.setChecked(not self._values["enabled"])
            self._on_bypass(not self._values["enabled"], quiet=True)
        finally:
            self._syncing = False
        self._values = normalized(values)  # los mandos redondean: valen los valores dados, no los suyos
        self.curve.set_params(self._values, self._values["eq_enabled"] and self._values["enabled"])
        if emit:
            self.strip_changed.emit(self.values())

    def set_reduction(self, values: tuple[float, float, float, float] | None) -> None:
        """Cuánto está bajando cada proceso ahora mismo (dB: puerta, expansor, compresor y limitador)."""
        for k, key in enumerate(("gate_enabled", "exp_enabled", "comp_enabled", "lim_enabled")):
            label = self._sections[key].reduction
            db = values[k] if values is not None and self._values[key] and self._values["enabled"] else 0.0
            text = "0 dB" if db > -0.1 else f"{db:.1f} dB".replace("-", "−").replace(".", decimal_mark())
            label.setText(text if values is not None else "")

    def _set(self, key: str, value: Any) -> None:
        self._values[key] = value
        self.curve.set_params(self._values, self._values["eq_enabled"] and self._values["enabled"])
        if not self._syncing:
            self.preset.setCurrentIndex(0)
            self.strip_changed.emit(self.values())

    def _on_bypass(self, bypassed: bool, quiet: bool = False) -> None:
        self.bypass.setText("BYPASS" if bypassed else tr("ACTIVO"))
        self.panel.setEnabled(True)
        if not quiet:
            self._set("enabled", not bypassed)

    def _on_preset(self, index: int) -> None:
        name = self.preset.itemData(index)
        if name:
            self.set_values(preset_params(name), emit=True)
            self.preset.setCurrentIndex(index)
