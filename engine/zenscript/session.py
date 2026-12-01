"""Sesión de Zen Script: transcripción refinada + historial + render + proyecto en disco.

El proyecto (``*.zenscript.json``) guarda solo decisiones y referencias:
ruta y huella SHA-256 del audio original, transcripción original y refinada,
estado de edición (EDL), historial, versiones y ajustes. El audio original no
se modifica nunca; el resultado se vuelve a generar desde la EDL.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from core.i18n import tr
from engine.zenscript.analysis import Features, compute_features, refine_boundaries
from engine.zenscript.disfluency import tidy_text
from engine.zenscript.model import EditSettings, EditState, ZWord, segments_of
from engine.zenscript.operations import History
from engine.zenscript.render import PatchEdges, RenderResult, SourceContext, build_context, render

PROJECT_VERSION = 1
PATCH_ID_BASE = 1_000_000  # ids de las palabras virtuales de Voice Patch
PROJECT_SUFFIX = ".zenscript.json"


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refine_words(raw: list[Any], features: Features, duration: float,
                 aligned: list[tuple[float, float, float] | None] | None = None) -> list[ZWord]:
    """Convierte las palabras de la transcripción en ``ZWord`` con límites refinados.

    ``aligned`` (opcional, mismo orden que ``raw``): tiempos de la alineación fonética.
    """
    keep = [i for i, w in enumerate(raw) if str(getattr(w, "text", "")).strip()]
    raw = [raw[i] for i in keep]
    al = None
    if aligned is not None:
        al = [(a[0], a[1]) if a is not None else None for a in (aligned[i] for i in keep)]
    starts = np.array([float(w.start) for w in raw])
    ends = np.array([float(w.end) for w in raw])
    bounds = refine_boundaries(starts, ends, features, duration, al)
    out = []
    for i, (w, b) in enumerate(zip(raw, bounds, strict=True)):
        out.append(ZWord(
            id=i, text=tidy_text(str(w.text), bool(getattr(w, "drawn", False)), b.pause_after), start=b.start, end=b.end,
            confidence=float(getattr(w, "probability", 1.0)), raw_start=float(w.start), raw_end=float(w.end),
            pause_before=b.pause_before, pause_after=b.pause_after,
            continuous_start=b.continuous_start, continuous_end=b.continuous_end,
            drawn=bool(getattr(w, "drawn", False)),
        ))
    return out


class ZenScriptSession:
    """Todo lo necesario para editar una grabación desde su texto."""

    def __init__(self, samples: np.ndarray, sample_rate: int, words: list[ZWord], *,
                 language: str | None = None, source_path: str | None = None,
                 fingerprint: str | None = None, features: Features | None = None) -> None:
        self.samples = samples
        self.sample_rate = sample_rate
        self.words = list(words)
        self.by_id = {w.id: w for w in self.words}
        self.language = language
        self.source_path = source_path
        self.fingerprint = fingerprint
        self.settings = EditSettings()
        self.voice_profile_id: str | None = None  # perfil de voz autorizado usado en este proyecto
        self._rewrite: set[int] = set()
        self.recovered: list[str] = []  # fragmentos dañados del proyecto que han vuelto a lo que se dijo
        self.patch_meta: dict[int, dict[str, Any]] = {}  # Voice Patch: fragmentos añadidos
        self._full_patches: dict[int, np.ndarray] = {}  # como se crearon, si la sesión tiene otros canales
        self.context: SourceContext = build_context(samples, sample_rate, self.words, features)
        self.history = History(EditState(order=[w.id for w in self.words]))
        self._cache: tuple[str, RenderResult] | None = None

    # ------------------------------------------------------------------ creación

    @classmethod
    def from_transcription(cls, samples: np.ndarray, sample_rate: int, raw_words: list[Any], *,
                           aligned: list[tuple[float, float, float] | None] | None = None,
                           **kw: Any) -> ZenScriptSession:
        feat = compute_features(samples, sample_rate)
        words = refine_words(raw_words, feat, samples.shape[1] / sample_rate, aligned)
        return cls(samples, sample_rate, words, features=feat, **kw)

    # ------------------------------------------------------------------ estado

    @property
    def state(self) -> EditState:
        return self.history.current

    def apply(self, label: str, new_state: EditState) -> EditState:
        from engine.zenscript.corrections import prune

        return self.history.apply(label, prune(new_state))

    def text_of(self, word_id: int) -> str:
        return self.state.text_fixes.get(word_id, self.by_id[word_id].text)

    def deleted_ids(self) -> list[int]:
        present = set(self.state.order)
        return [w.id for w in self.words if w.id not in present]

    def moved_ids(self) -> set[int]:
        """Palabras que ya no van tras su anterior original (movidas o duplicadas)."""
        segs = [sg for sg in segments_of(self.state) if sg.word_ids[0] < PATCH_ID_BASE]
        out: set[int] = set()
        last_end = -1
        for seg in segs:
            if seg.word_ids[0] < last_end:
                out.update(seg.word_ids)
            last_end = max(last_end, seg.word_ids[-1])
        return out

    def add_patch(self, audio: np.ndarray, text: str, *, kind: str, synthetic: bool,
                  profile_id: str | None = None, details: dict[str, Any] | None = None,
                  edges: PatchEdges | None = None, span: tuple[float, float] | None = None) -> int:
        """Registra un fragmento ya integrado (mismos canales y frecuencia que el original).

        ``edges``: sus extremos repiten sonidos del original y se funden ahí. ``span``: dónde
        suena lo nuevo dentro del fragmento (si no, se detecta por energía).
        """
        from engine.zenscript.analysis import compute_features

        wid = PATCH_ID_BASE + len(self.patch_meta)
        if audio.shape[0] != self.samples.shape[0]:
            raise ValueError(tr("El fragmento debe tener los mismos canales que la grabación."))
        if not np.all(np.isfinite(audio)):
            raise ValueError(tr("El fragmento contiene audio dañado."))
        dur = audio.shape[1] / self.sample_rate
        if span is not None:
            start, end = max(0.0, float(span[0])), min(dur, float(span[1]))
        else:
            feat = compute_features(audio, self.sample_rate)
            idx = np.flatnonzero(feat.active)
            start = float(idx[0] * feat.hop / self.sample_rate) if idx.size else 0.0
            end = float((idx[-1] + 1) * feat.hop / self.sample_rate) if idx.size else dur
        word = ZWord(id=wid, text=text, start=start, end=max(end, start + 0.05), confidence=1.0,
                     pause_before=True, pause_after=True)
        self.by_id[wid] = word
        self.context.words[wid] = word
        self.context.patches[wid] = audio.astype(np.float32)
        if edges is not None:
            self.context.edges[wid] = edges
        # La nivelación por frase trata el fragmento como parte de la frase en la que está.
        replaced = [w for w in (details or {}).get("replaces") or [] if w in self.context.phrase_of]
        anchors = replaced or [w for w in ((edges.left_id, edges.right_id) if edges else ())
                               if w in self.context.phrase_of]
        if anchors and edges is not None:
            self.context.phrase_of[wid] = self.context.phrase_of[anchors[0]]
        self.patch_meta[wid] = {
            "id": wid, "text": text, "kind": kind, "synthetic": bool(synthetic), "profile_id": profile_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "details": details or {},
            "edges": asdict(edges) if edges is not None else None,
            "span": [start, end] if span is not None else None,
        }
        self._cache = None
        return wid

    def _add_conformed(self, audio: np.ndarray, meta: dict[str, Any], edges: PatchEdges | None,
                       span: tuple[float, float] | None, mono_source: str) -> int:
        """Fragmento de otra sesión de la misma grabación, quizá con otros canales (estéreo o mono)."""
        from engine.dsp.downmix import conform_channels

        wid = self.add_patch(conform_channels(audio, self.samples.shape[0], mono_source), meta["text"], kind=meta["kind"],
                             synthetic=meta["synthetic"], profile_id=meta.get("profile_id"),
                             details=meta.get("details"), edges=edges, span=span)
        if audio.shape[0] != self.samples.shape[0]:
            self._full_patches[wid] = audio  # al volver a los canales de antes no se pierde nada
        return wid

    def with_samples(self, samples: np.ndarray, mono_source: str = "mix") -> ZenScriptSession:
        """La misma edición sobre otra versión de la grabación (p. ej. en mono). No copia el historial vivo.

        ``mono_source``: de dónde sale ese mono (``engine.dsp.downmix``), para sacar igual el de los fragmentos.
        """
        if samples.shape[1] != self.samples.shape[1]:
            raise ValueError(tr("El audio no coincide con el de la sesión (duración distinta)."))
        new = type(self)(samples, self.sample_rate, self.words, language=self.language,
                         source_path=self.source_path, fingerprint=self.fingerprint)
        for wid, meta in list(self.patch_meta.items()):
            edges = PatchEdges(**meta["edges"]) if meta.get("edges") else None
            span = tuple(meta["span"]) if meta.get("span") else None
            new._add_conformed(self._full_patches.get(wid, self.context.patches[wid]), meta, edges, span, mono_source)
            new.patch_meta[wid]["created_at"] = meta.get("created_at", "")
        new._rewrite = set(self._rewrite)
        return new

    def adopt(self, other: ZenScriptSession) -> None:
        """Toma de ``other`` lo que el usuario puede haber cambiado mientras se preparaba ``with_samples``."""
        self.history, self.settings = other.history, other.settings
        self.voice_profile_id, self.recovered = other.voice_profile_id, other.recovered

    def _said_instead(self, meta: dict[str, Any]) -> np.ndarray:
        """Audio original de lo que un fragmento sustituye (para recuperar proyectos dañados)."""
        ids = [w for w in (meta.get("details") or {}).get("replaces") or [] if w in self.by_id]
        if not ids:
            return np.zeros((self.samples.shape[0], int(0.1 * self.sample_rate)), dtype=np.float32)
        a, b = self.by_id[ids[0]].start, self.by_id[ids[-1]].end
        self.recovered.append(str(meta.get("text", "")))
        return self.samples[:, int(a * self.sample_rate) : int(b * self.sample_rate)].astype(np.float32)

    def is_synthetic(self, word_id: int) -> bool:
        return bool(self.patch_meta.get(word_id, {}).get("synthetic"))

    def _key(self) -> str:
        payload = json.dumps([self.state.to_dict(), self.settings.to_dict()], sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()

    def audio_key(self) -> str:
        """Como ``_key``, pero solo con lo que se oye."""
        payload = json.dumps([self.state.audio_dict(), self.settings.to_dict()], sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()

    def render(self) -> RenderResult:
        key = self.audio_key()
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        result = render(self.context, self.state, self.settings)
        self._cache = (key, result)
        return result

    # ------------------------------------------------------------------ proyecto

    def to_dict(self) -> dict[str, Any]:
        h = self.history
        return {
            "version": PROJECT_VERSION,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": {"path": self.source_path, "sha256": self.fingerprint, "sample_rate": self.sample_rate,
                       "frames": int(self.samples.shape[1]), "channels": int(self.samples.shape[0])},
            "language": self.language,
            "words": [asdict(w) for w in self.words],
            "settings": self.settings.to_dict(),
            "state": self.state.to_dict(),
            "undo": [[label, st.to_dict()] for label, st in h._undo],  # noqa: SLF001
            "redo": [[label, st.to_dict()] for label, st in h._redo],  # noqa: SLF001
            "snapshots": {name: st.to_dict() for name, st in h.snapshots.items()},
            "voice_profile_id": self.voice_profile_id,
            # Fragmentos de Voice Patch; los generados van marcados como sintéticos.
            "patches": [dict(m, file=f"patch_{wid}.wav") for wid, m in self.patch_meta.items()],  # Voice Patch: fragmentos generados (marcados como sintéticos)
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.patch_meta:
            assets = assets_dir_for(path)
            assets.mkdir(parents=True, exist_ok=True)
            import soundfile as sf

            for wid in self.patch_meta:
                target = assets / f"patch_{wid}.wav"
                if wid in self._rewrite or not target.is_file():
                    sf.write(str(target), self._full_patches.get(wid, self.context.patches[wid]).T, self.sample_rate, subtype="FLOAT")
            self._rewrite.clear()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path, samples: np.ndarray, sample_rate: int, mono_source: str = "mix") -> ZenScriptSession:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(data.get("version", 0)) > PROJECT_VERSION:
            raise ValueError(tr("El proyecto se creó con una versión más nueva de ZenTralAudio."))
        src = data.get("source") or {}
        if int(src.get("frames", -1)) != samples.shape[1] or int(src.get("sample_rate", -1)) != sample_rate:
            raise ValueError(tr("El audio no coincide con el del proyecto (duración o frecuencia distintas)."))
        words = [ZWord(**w) for w in data["words"]]
        session = cls(samples, sample_rate, words, language=data.get("language"),
                      source_path=src.get("path"), fingerprint=src.get("sha256"))
        session.settings = EditSettings.from_dict(data.get("settings", {}))
        session.voice_profile_id = data.get("voice_profile_id")
        if data.get("patches"):
            import soundfile as sf

            assets = assets_dir_for(Path(path))
            for meta in data["patches"]:
                try:
                    audio = sf.read(str(assets / meta["file"]), dtype="float32", always_2d=True)[0].T
                except (OSError, RuntimeError):
                    audio = np.full((samples.shape[0], 1), np.nan, dtype=np.float32)
                edges = PatchEdges(**meta["edges"]) if meta.get("edges") else None
                span = tuple(meta["span"]) if meta.get("span") else None
                if not np.all(np.isfinite(audio)):  # fragmento dañado o perdido: suena lo que se dijo en su lugar
                    audio, edges, span = session._said_instead(meta), None, None
                    meta = dict(meta, kind="reused", synthetic=False)
                    session._rewrite.add(int(meta["id"]))
                wid = session._add_conformed(audio, meta, edges, span, mono_source)
                if wid != int(meta["id"]):
                    raise ValueError(tr("Proyecto dañado: los fragmentos de Voice Patch no coinciden."))
                session.patch_meta[wid]["created_at"] = meta.get("created_at", "")
        h = session.history
        h.current = EditState.from_dict(data["state"])
        h._undo = [(label, EditState.from_dict(st)) for label, st in data.get("undo", [])]  # noqa: SLF001
        h._redo = [(label, EditState.from_dict(st)) for label, st in data.get("redo", [])]  # noqa: SLF001
        h.snapshots = {n: EditState.from_dict(st) for n, st in data.get("snapshots", {}).items()}
        return session


def assets_dir_for(project_path: Path) -> Path:
    name = Path(project_path).name.replace(PROJECT_SUFFIX, "")
    return Path(project_path).parent / f"{name}.assets"


def project_path_for(projects_dir: Path, source: Path, fingerprint: str) -> Path:
    return Path(projects_dir) / f"{Path(source).stem}-{fingerprint[:10]}{PROJECT_SUFFIX}"
