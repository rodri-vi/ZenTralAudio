"""Modelo de datos de Zen Script: transcripción refinada y estado de edición no destructivo."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class PauseMode(str, Enum):
    ADAPT = "adapt"  # ajustar al ritmo del hablante (por defecto en modo Natural)
    CLOSE = "close"  # cerrar el espacio
    KEEP = "keep"  # mantener la pausa original
    REDUCE = "reduce"  # acortarla
    CUSTOM = "custom"  # duración elegida por el usuario


class EditMode(str, Enum):
    PRECISE = "precise"
    NATURAL = "natural"
    PROFESSIONAL = "professional"


@dataclass(frozen=True)
class ZWord:
    """Palabra de la grabación original con límites refinados."""

    id: int
    text: str
    start: float  # límite refinado (s, en el audio original)
    end: float
    confidence: float = 1.0
    speaker: str | None = None
    raw_start: float | None = None  # tiempos tal cual los dio la transcripción
    raw_end: float | None = None
    pause_before: bool = False
    pause_after: bool = False
    continuous_start: bool = False
    continuous_end: bool = False
    drawn: bool = False  # arrastrada: se sostiene más de lo normal

    @property
    def ends_sentence(self) -> bool:
        t = self.text.strip()
        return t.endswith((".", "?", "!")) and not t.endswith("...")  # «pero…» no acaba la frase

    @property
    def ends_clause(self) -> bool:
        return self.text.strip().endswith((",", ";", ":"))


@dataclass(frozen=True)
class JoinSetting:
    mode: PauseMode = PauseMode.ADAPT
    seconds: float | None = None  # para CUSTOM


@dataclass
class EditSettings:
    mode: EditMode = EditMode.NATURAL
    leveling: bool = True
    keep_breaths: bool = True
    room_tone: bool = True
    default_pause: PauseMode = PauseMode.ADAPT
    crossfade_scale: float = 1.0  # multiplica las duraciones de fundido adaptativas (0,5–2)
    timing_strength: float = 1.0  # 0 = no adaptar pausas, 1 = adaptación completa

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        d["default_pause"] = self.default_pause.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EditSettings:
        d = dict(d)
        d["mode"] = EditMode(d.get("mode", "natural"))
        d["default_pause"] = PauseMode(d.get("default_pause", "adapt"))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class Correction:
    """Corrección propuesta y aún no aplicada al audio (ver ``corrections.py``)."""

    units: tuple[int, ...]  # palabras seguidas que cambian (vacío: se añade algo)
    after: int | None  # palabra anterior
    text: str  # lo que debería decir (vacío: sobra)
    kind: str = "grammar"


@dataclass
class EditState:
    """Estado editable. ``order`` = ids de palabra en el orden de salida.

    Borrar = quitar ids; mover = reordenar; duplicar = repetir un id.
    ``joins[(a, b)]`` ajusta la pausa entre la palabra ``a`` y la siguiente ``b``
    cuando no son consecutivas en el original.
    ``text_fixes`` corrige la transcripción sin tocar el audio.
    ``splits`` fuerza una unión (con su pausa) tras una palabra aunque la
    siguiente sea consecutiva en el original («dividir fragmento»).
    """

    order: list[int]
    joins: dict[tuple[int, int], JoinSetting] = field(default_factory=dict)
    text_fixes: dict[int, str] = field(default_factory=dict)
    splits: set[int] = field(default_factory=set)
    corrections: tuple[Correction, ...] = ()

    def copy(self) -> EditState:
        return EditState(list(self.order), dict(self.joins), dict(self.text_fixes), set(self.splits), self.corrections)

    def audio_dict(self) -> dict[str, Any]:
        """Lo que cambia el audio: todo menos las correcciones que aún no se han aplicado."""
        d = self.to_dict()
        d.pop("corrections", None)
        return d

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "order": list(self.order),
            "joins": [[a, b, j.mode.value, j.seconds] for (a, b), j in self.joins.items()],
            "text_fixes": {str(k): v for k, v in self.text_fixes.items()},
            "splits": sorted(self.splits),
        }
        if self.corrections:
            d["corrections"] = [[list(c.units), c.after, c.text, c.kind] for c in self.corrections]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EditState:
        return cls(
            order=[int(i) for i in d.get("order", [])],
            joins={(int(a), int(b)): JoinSetting(PauseMode(m), s) for a, b, m, s in d.get("joins", [])},
            text_fixes={int(k): str(v) for k, v in d.get("text_fixes", {}).items()},
            splits={int(i) for i in d.get("splits", [])},
            corrections=tuple(Correction(tuple(int(u) for u in units), None if after is None else int(after), str(text),
                                         str(kind)) for units, after, text, kind in d.get("corrections", [])),
        )


@dataclass(frozen=True)
class Segment:
    """Tramo continuo del original que se copia tal cual (palabras consecutivas)."""

    word_ids: tuple[int, ...]


def segments_of(state: EditState) -> list[Segment]:
    """Agrupa el orden de salida en tramos continuos del original."""
    segs: list[list[int]] = []
    for wid in state.order:
        if segs and wid == segs[-1][-1] + 1 and segs[-1][-1] not in state.splits:
            segs[-1].append(wid)
        else:
            segs.append([wid])
    return [Segment(tuple(s)) for s in segs]
