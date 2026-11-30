"""Panel de sala al estilo de una reverb de estudio: perillas, secciones enmarcadas y descripción."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.theme import Palette
from app.widgets.knob import KnobControl
from app.widgets.safe_paint import safe_paint

DEEP_COPPER = Palette.DEEP_COPPER

ENVIRONMENT_DESCRIPTIONS: dict[str, str] = {
    "estudio": "sala tratada, casi sin reflexiones; voz cercana y seca",
    "habitacion": "dormitorio o salón amueblado; reflexiones cortas y cálidas",
    "oficina": "despacho abierto con superficies duras; cola breve y algo brillante",
    "pasillo": "pasillo estrecho y reflectante; ecos tempranos densos",
    "wc_bano": "azulejos y superficies lisas; reverberación brillante y metálica",
    "restaurante": "sala amplia con público; reverberación media amortiguada",
    "cafeteria": "local pequeño y animado; reflexiones medias",
    "iglesia": "nave de piedra; cola larga, ataque lento y tono oscuro",
    "estacion": "vestíbulo enorme y duro; cola larga y difusa",
    "calle": "exterior entre edificios; reflexiones esporádicas de fachadas",
    "exterior_urbano": "espacio abierto con ciudad lejana; casi sin cola",
    "bosque": "exterior con árboles; difusión suave y apagada",
    "playa": "exterior abierto; sin paredes, muy poca reflexión",
    "montana": "exterior amplio; eco lejano y aire",
}

# (clave, título, mín, máx, defecto, unidad, escala, tooltip)
Spec = tuple[str, str, int, int, int, str, float, str]

MAIN_SPECS: list[Spec] = [
    ("reverb_mix", "MIX", 0, 100, 28, "%", 1.0, "Mezcla seco/húmedo: cantidad de reverberación aplicada a la voz."),
    ("predelay_ms", "PRE-DELAY", 0, 120, 14, "ms", 1.0, "Retardo antes de las primeras reflexiones."),
]
DECAY_SPEC: Spec = ("decay_s", "DECAY", 10, 800, 120, "s", 0.01, "Tiempo de caída (RT60) de la cola reverberante.")
SECTIONS: list[tuple[str, str, list[Spec]]] = [
    ("ROOM", Palette.ACCENT_PRIMARY, [
        ("room_size", "Size", 5, 100, 45, "%", 1.0, "Escala las reflexiones tempranas y la amplitud espacial."),
        ("damping", "HF Damping", 0, 100, 45, "%", 1.0, "Absorción de agudos en la cola reverberante."),
    ]),
    ("DRY / WET", Palette.WARNING, [
        ("direct_level", "Dry", 0, 150, 100, "%", 1.0, "Nivel de la voz seca frente a la sala."),
        ("reflected_level", "Wet", 0, 150, 40, "%", 1.0, "Nivel de las reflexiones y la cola difusa."),
    ]),
    ("STEREO", Palette.ACCENT_SECONDARY, [
        ("stereo_width", "Width", 0, 150, 100, "%", 1.0, "Amplitud de la imagen estéreo resultante."),
        ("pan", "Pan", -100, 100, 0, "%", 1.0, "Izquierda (-100) / centro (0) / derecha (+100)."),
    ]),
    ("DISTANCE", DEEP_COPPER, [
        ("apparent_distance", "Distance", 0, 100, 20, "%", 1.0,
         "Simula alejamiento con el balance directo/reflejado y la absorción del aire."),
    ]),
]


def format_value(iv: int, scale: float, unit: str) -> str:
    val = iv * scale
    text = f"{val:.2f}" if scale < 1.0 else f"{int(round(val))}"
    return f"{text.replace('.', ',')} {unit}"


class KnobSection(QFrame):
    """Grupo de perillas con borde redondeado de color y título."""

    def __init__(self, title: str, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KnobSection")
        self._color = QColor(color)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)
        header = QLabel(title)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setStyleSheet(f"color: {color}; font-size: 14px; font-weight: 800; letter-spacing: 1px;")
        layout.addWidget(header)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(0)
        layout.addLayout(self.grid, stretch=1)

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        fill = Palette.rgba(Palette.SECTION_FILL)
        p.setBrush(fill)
        p.setPen(QPen(self._color, 2.2))
        p.drawRoundedRect(r, 14, 14)
        p.end()


class ReverbPanel(QFrame):
    """Superficie del «plugin» de sala con todas las perillas acústicas."""

    def __init__(self, on_change: Callable[[str, int], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ReverbPanel")
        self.controls: dict[str, tuple[KnobControl, str, float]] = {}
        self._on_change = on_change

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(8)

        # Cabecera: nombre del módulo + estado de la IR + botones (los inserta la pestaña)
        self.header = QHBoxLayout()
        brand = QLabel(
            f'<span style="color:{Palette.TEXT_PRIMARY}; font-size:24px; font-weight:800;">ZenTral</span>'
            f'<span style="color:{Palette.ACCENT_PRIMARY}; font-size:24px; font-weight:800;">Room</span>'
        )
        brand.setTextFormat(Qt.TextFormat.RichText)
        self.header.addWidget(brand)
        self.header.addStretch(1)
        root.addLayout(self.header)

        body = QHBoxLayout()
        body.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(4)
        for spec in MAIN_SPECS:
            left.addWidget(self._make(spec, Palette.WARNING, diameter=58))
        body.addLayout(left)

        body.addWidget(self._make(DECAY_SPEC, Palette.WARNING, diameter=176, large=True),
                       alignment=Qt.AlignmentFlag.AlignVCenter)

        for title, color, specs in SECTIONS:
            section = KnobSection(title, color)
            for i, spec in enumerate(specs):
                section.grid.addWidget(self._make(spec, color, diameter=54, bipolar=spec[2] < 0), i, 0)
            body.addWidget(section, stretch=len(specs))
        root.addLayout(body, stretch=1)

        self.description = QLabel("")
        self.description.setWordWrap(True)
        self.description.setTextFormat(Qt.TextFormat.RichText)
        self.description.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-size: 13px;")
        root.addWidget(self.description)

    def _make(self, spec: Spec, color: str, *, diameter: int, large: bool = False,
              bipolar: bool = False) -> KnobControl:
        key, title, lo, hi, default, unit, scale, tip = spec
        control = KnobControl(title, minimum=lo, maximum=hi, value=default,
                              formatter=lambda v, s=scale, u=unit: format_value(v, s, u),
                              accent=color, diameter=diameter, large=large, bipolar=bipolar, tooltip=tip)
        control.knob.valueChanged.connect(lambda iv, k=key: self._on_change(k, iv))
        self.controls[key] = (control, unit, scale)
        return control

    def set_description(self, environment_name: str, environment_id: str, room_text: str) -> None:
        detail = ENVIRONMENT_DESCRIPTIONS.get(environment_id, "")
        self.description.setText(
            f'<b style="color:{Palette.ACCENT_PRIMARY}">{environment_name}:</b> {detail}<br>'
            f'<span style="color:{Palette.TEXT_SECONDARY}">{room_text}</span>'
        )

    @safe_paint
    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 16, 16)
        bg = QLinearGradient(r.topLeft(), r.bottomRight())
        bg.setColorAt(0.0, QColor(Palette.PLUGIN_TOP))
        bg.setColorAt(0.45, QColor(Palette.PLUGIN_MID))
        bg.setColorAt(1.0, QColor(Palette.PLUGIN_BOTTOM))
        p.fillPath(path, bg)
        glow = QRadialGradient(QPointF(r.width() * 0.3, r.height() * 0.55), r.width() * 0.45)
        glow.setColorAt(0.0, Palette.qcolor(Palette.WARNING, 40))
        glow.setColorAt(1.0, Palette.qcolor(Palette.WARNING, 0))
        p.fillPath(path, glow)
        p.setPen(QPen(Palette.qcolor(Palette.ACCENT_SECONDARY, 170), 1.5))
        p.drawPath(path)
        p.end()
