"""Voz con IA en Zen Script: crear el perfil con el audio cargado y cambiar lo dicho.

- «Crear perfil de voz»: pide la autorización, transcribe si hace falta, separa las voces,
  aprende la elegida y la deja activa en el proyecto.
- Cambiar lo dicho: del texto nuevo salen solo los trozos que de verdad cambian; cada uno se
  genera en segundo plano, de uno en uno, y se aplica solo. Mientras tanto se puede editar:
  los cambios se sitúan por identidad de palabra, no por posición.
- Barra de resultado: escuchar, oír el original, otra versión, deshacer.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from core.exceptions import JobCancelledError
from core.i18n import tr
from core.job_manager import JobManager
from engine.zenscript.model import EditState, JoinSetting, PauseMode

logger = logging.getLogger("zentralaudio.voice")


@dataclass
class VoiceRequest:
    """Un cambio pendiente: qué unidades del orden se sustituyen y por qué texto."""

    text: str
    units: tuple[int, ...]  # ids presentes en el orden (palabras o fragmentos); vacío: inserción
    base_ids: tuple[int, ...]  # palabras originales a las que equivalen
    after: int | None  # palabra anterior (para inserciones)
    seeds: tuple[int, ...] = (1, 2, 3)
    number: int = 0
    tries: int = 0
    corrections: tuple[Any, ...] = ()  # propuestas que este cambio resuelve


@dataclass
class ChangeResult:
    """Último cambio aplicado y sus alternativas."""

    request: VoiceRequest
    patch_id: int
    spot: Any
    reports: list[Any]  # versiones ordenadas (la usada y las demás)
    used: int
    base_state: EditState
    patches: dict[int, int] = field(default_factory=dict)  # nº de versión → id de fragmento


class VoiceController(QObject):
    _sig_progress = Signal(object, float)  # mensaje (None: terminado) y fracción
    _sig_analysed = Signal(object)  # dict o Exception
    _sig_profile_done = Signal(object)  # VoiceProfile o Exception
    _sig_change_done = Signal(object)  # dict o Exception
    _sig_version_done = Signal(object)  # dict o Exception
    _sig_recognised = Signal(object)  # id de perfil
    _sig_finished = Signal(int, object)  # nº de trabajo y resultado (o Exception)

    def __init__(self, zen: Any) -> None:
        super().__init__(zen)
        self.zen = zen
        self.ctrl = zen.ctrl
        self.tab = zen.tab
        # Hilo propio: son trabajos de decenas de segundos y no deben esperar ni quitar sitio a los demás.
        self._jobs = JobManager(max_workers=1)
        self._queue: deque[VoiceRequest] = deque()
        self._active: VoiceRequest | None = None
        self._handle: Any = None
        self._job_number = 0
        self._done: dict[int, Any] = {}
        self._creating = False
        self._asking = False  # se está pidiendo la autorización para crear un perfil
        self._pending_consent: dict[str, Any] | None = None  # a la espera de la transcripción
        self._selection_hint: tuple[float, float] | None = None
        self.last: ChangeResult | None = None
        self.results: dict[int, ChangeResult] = {}  # por fragmento: para volver sobre cualquier cambio
        self._prompt: Any = None  # ventana de perfil abierta tras transcribir
        self._asked: Any = None  # sesión en la que ya se ha preguntado por el perfil
        self._recognised_id: str | None = None
        self._batch: dict[str, int] | None = None  # arreglos en marcha de «Arreglar el audio»
        self._counter = 0
        self._sig_progress.connect(self._on_progress)
        self._sig_analysed.connect(self._on_analysed)
        self._sig_profile_done.connect(self._on_profile_done)
        self._sig_change_done.connect(self._on_change_done)
        self._sig_version_done.connect(self._on_version_done)
        self._sig_recognised.connect(self._on_recognised)
        self._sig_finished.connect(self._on_finished)
        bar = self.tab.result_bar
        bar.listen_requested.connect(self.listen)
        bar.original_requested.connect(self.listen_original)
        bar.another_requested.connect(self.another_version)
        bar.undo_requested.connect(self._undo)

    # ------------------------------------------------------------------ utilidades

    @property
    def session(self) -> Any:
        return self.zen.session

    def store(self) -> Any:
        from engine.voice.profile import ProfileStore, profiles_dir

        return ProfileStore(profiles_dir(self.ctrl.paths))

    def profile(self) -> Any:
        s = self.session
        return self.store().get(s.voice_profile_id) if s is not None and s.voice_profile_id else None

    def availability(self) -> tuple[bool, str]:
        """¿Se puede generar en el idioma de la grabación? (VoxCPM2 o, si no está, el generador anterior)."""
        from models import voice_ai, voice_generator

        language = self.session.language if self.session is not None else None
        ok, detail = voice_ai.availability(self.ctrl.paths, language)
        if ok:
            return ok, detail
        old_ok, _ = voice_generator.availability(self.ctrl.paths, language)
        return (True, tr("Voz con IA local (motor anterior).")) if old_ok else (False, detail)

    def uses_new_engine(self) -> bool:
        from models import voice_ai

        language = self.session.language if self.session is not None else None
        return voice_ai.availability(self.ctrl.paths, language)[0]

    def refresh_profile(self) -> None:
        p = self.profile()
        if p is None:
            self.tab.set_profile_name(None)
        else:
            self.tab.set_profile_name(p.name, p.summary, has_sample=self.store().sample_path(p) is not None)

    def reset(self) -> None:
        """Otro audio: nada de lo pendiente vale ya."""
        self._queue.clear()
        self._done.clear()  # lo que acabe tarde ya no cuenta
        if self._handle is not None:
            self._handle.cancel()
        self._handle = None
        self._active = None
        self._creating = False
        self._pending_consent = None
        self.last = None
        self.results.clear()
        self._batch = None
        self.ctrl.release_preview()
        self.tab.result_bar.hide()
        self.tab.set_voice_progress(None)

    @property
    def waiting_transcription(self) -> bool:
        """Se está transcribiendo para crear un perfil."""
        return self._pending_consent is not None

    @property
    def busy(self) -> bool:
        return self._creating or self._active is not None or bool(self._queue) or self._handle is not None

    def pending_ids(self) -> set[int]:
        reqs = [*self._queue, *([self._active] if self._active is not None else [])]
        return {w for r in reqs for w in r.units}

    # ------------------------------------------------------------------ trabajos de fuera (corrector de texto)

    def run_task(self, name: str, message: str, job: Any, done: Any) -> None:
        """Un trabajo que usa el mismo motor: no se mezcla con los cambios de voz y se cancela igual."""
        self._creating = True
        self.tab.set_voice_progress(message)
        self._submit(name, job, done)

    def report(self, message: str, fraction: float) -> None:
        self._sig_progress.emit(message, fraction)

    def end_task(self) -> None:
        self._finish()
        self._next()

    def _on_progress(self, message: Any, fraction: float) -> None:
        self.tab.set_voice_progress(message, fraction)

    def cancel(self) -> None:
        self._queue.clear()
        self._pending_consent = None
        if self._handle is not None:
            self._handle.cancel()
        else:
            self._finish(tr("Cancelado."))

    def _finish(self, message: str = "") -> None:
        self._handle = None
        self._active = None
        if self._creating and not self._queue:  # sin perfil no hay arreglos que esperar
            self._batch = None
        self._creating = False
        if not self._queue:
            self.ctrl.release_preview()
        self.tab.set_voice_progress(None)
        if message:
            self.tab.set_voice_message(message)
        if self.session is not None:
            self.zen._refresh_view(None)  # noqa: SLF001

    def _submit(self, name: str, job: Any, done: Any) -> None:
        self.ctrl.hold_preview()  # la GPU y la memoria, para la voz
        self._job_number += 1
        number = self._job_number
        self._done[number] = done

        def finished(out: Any) -> None:
            self._sig_finished.emit(number, out)

        self._handle = self._jobs.submit(
            name, job, group_key=name, replace_group=False, on_completed=finished,
            on_failed=finished, on_cancelled=lambda: finished(JobCancelledError(tr("Cancelado."))),
        )

    def _on_finished(self, number: int, out: Any) -> None:
        """Solo cuenta el último trabajo: uno ya olvidado (otro audio) no puede tocar lo que hay en marcha."""
        done = self._done.pop(number, None)
        if done is None or number != self._job_number:
            return
        self._handle = None
        if isinstance(out, Exception) and not isinstance(out, JobCancelledError) and getattr(out, "details", ""):
            logger.warning("Detalle del fallo: %s", str(out.details)[-1500:])
        done.emit(out)

    def shutdown(self) -> None:
        self._queue.clear()
        self._jobs.cancel_all()
        self._jobs.shutdown(wait=False)

    # ------------------------------------------------------------------ crear el perfil

    def create_profile(self, hint: tuple[float, float] | None = None) -> None:
        """Botón «Crear perfil de voz»: todo lo demás es automático."""
        from PySide6.QtWidgets import QDialog

        from app.dialogs.voice_profiles_dialog import ConsentForm
        from models import voice_ai

        source = self.zen._source  # noqa: SLF001
        if not source:
            return
        if self._creating:
            self.tab.set_voice_message(tr("Ya se está creando un perfil de voz."))
            return
        language = self.session.language if self.session is not None else self.tab.language()
        ok, detail = voice_ai.availability(self.ctrl.paths, language)
        if not ok:
            self._queue.clear()
            self.tab.set_voice_message(detail)
            return
        settings = self.ctrl.config_manager.settings
        form = ConsentForm(Path(str(source.get("filename", tr("Mi voz")))).stem, self.tab.window(),
                           confirmed_by=settings.voice_confirmed_by)
        self._asking = True
        accepted = form.exec() == QDialog.DialogCode.Accepted
        self._asking = False
        if not accepted:
            self._queue.clear()  # lo que esperaba al perfil ya no se hace
            self.zen._refresh_view(None)  # noqa: SLF001
            return
        values = form.values()
        settings.voice_confirmed_by = values["confirmed_by"]
        self.ctrl.config_manager.save()
        self.start_profile(values, hint)

    def start_profile(self, values: dict[str, Any], hint: tuple[float, float] | None = None) -> None:
        self._creating = True
        self._selection_hint = hint or self._selected_times()
        if self.session is None:
            self._pending_consent = values
            self.tab.set_voice_progress(tr("Transcribiendo la grabación para aprender la voz…"))
            self.zen.transcribe(self.tab.language())
            return
        self._analyse(values)

    def on_session_ready(self, fresh: bool = False) -> None:
        """La transcripción ha terminado (o se ha recuperado un proyecto)."""
        self.refresh_profile()
        if self._pending_consent is not None:
            values, self._pending_consent = self._pending_consent, None
            from models import voice_ai

            ok, detail = voice_ai.availability(self.ctrl.paths, self.session.language)
            if ok:
                self._analyse(values)
            else:
                self._finish(detail)
            return
        if fresh and self.uses_new_engine():  # recién transcrito: lo primero, qué perfil de voz usar
            self._asked, self._recognised_id = self.session, None
            QTimer.singleShot(0, self.ask_profile)
        self._recognise()

    def ask_profile(self) -> None:
        """Generar perfil de voz, cargar uno guardado o seguir sin perfil."""
        from app.dialogs.voice_profiles_dialog import ProfilePrompt

        s = self.session
        while s is not None and s is self.session and s is self._asked and not self._creating:
            dlg = ProfilePrompt(len(self.store().list()), self.tab.window())
            known = self.store().get(self._recognised_id) if self._recognised_id else None
            if known is not None:
                dlg.set_recognised(known.name)
            self._prompt = dlg
            dlg.exec()
            self._prompt = None
            if dlg.choice == "create":
                self.create_profile()  # si no se confirma la autorización, se vuelve a preguntar
            elif dlg.choice == "load":
                self.zen.open_voice_profiles(select=self._recognised_id)
                if s.voice_profile_id:
                    return
            else:
                return

    def on_session_failed(self, message: str) -> None:
        if self._pending_consent is not None:
            self._pending_consent = None
            self._finish(message)

    def _selected_times(self) -> tuple[float, float] | None:
        s = self.session
        sel = self.tab.selected_positions()
        if s is None or not sel:
            return None
        ids = [w for w in s.state.order[sel[0] : sel[1]] if not s.context.is_patch(w)]
        return (s.by_id[ids[0]].start, s.by_id[ids[-1]].end) if ids else None

    def _analyse(self, values: dict[str, Any]) -> None:
        from engine.voice.creator import analyse

        s, paths = self.session, self.ctrl.paths
        name = str((self.zen._source or {}).get("filename", "audio"))  # noqa: SLF001
        self.tab.set_voice_progress(tr("Escuchando la voz…"))

        def _job(ctx: Any) -> dict[str, Any]:
            found = analyse(s.samples, s.sample_rate, s.words, paths, features=s.context.features, cancel=ctx.token,
                            progress=lambda f, m: self._sig_progress.emit(m, f * 0.2))
            return {"analysis": found, "values": values, "session": s, "samples": s.samples,
                    "sr": s.sample_rate, "words": True, "name": name}

        self._submit("voice_analyse", _job, self._sig_analysed)

    def start_profile_from_files(self, files: list[str], values: dict[str, Any]) -> None:
        """Perfil a partir de otras grabaciones (sin transcripción)."""
        from engine.audio_io import load_audio
        from engine.audio_resampler import resample_audio
        from engine.audio_types import AudioBuffer

        if self._creating or not files:
            return
        self._creating = True
        self._selection_hint = None
        s, paths = self.session, self.ctrl.paths
        self.tab.set_voice_progress(tr("Escuchando la voz…"))

        def _job(ctx: Any) -> dict[str, Any]:
            from engine.voice.creator import analyse

            parts, sr = [], 0
            for f in files:
                buf, _ = load_audio(Path(f), paths=paths, cancel_token=ctx.token)
                mono = AudioBuffer(samples=buf.samples.mean(axis=0, keepdims=True), sample_rate=buf.sample_rate)
                sr = sr or mono.sample_rate
                parts.append(mono.samples if mono.sample_rate == sr else resample_audio(mono, sr).samples)
                parts.append(np.zeros((1, sr), dtype=np.float32))
            samples = np.concatenate(parts, axis=1).astype(np.float32)
            found = analyse(samples, sr, None, paths, cancel=ctx.token,
                            progress=lambda f, m: self._sig_progress.emit(m, f * 0.2))
            return {"analysis": found, "values": values, "session": s, "samples": samples, "sr": sr,
                    "words": False, "name": Path(files[0]).name}

        self._submit("voice_analyse", _job, self._sig_analysed)

    def _on_analysed(self, out: Any) -> None:
        if isinstance(out, Exception):
            self._finish(_message(out))
            return
        if out["session"] is not self.session:
            self._finish()
            return
        analysis = out["analysis"]
        index = 0
        if len(analysis.voices) > 1:
            from engine.voice.creator import voice_at

            hinted = voice_at(analysis, *self._selection_hint) if self._selection_hint else None
            if hinted is not None:
                index = hinted
            else:
                picked = self._ask_voice(analysis, out["samples"], out["sr"])
                if picked is None:
                    self._finish(tr("Cancelado."))
                    return
                index = picked
        self._build(out, index)

    def _ask_voice(self, analysis: Any, samples: np.ndarray, sr: int) -> int | None:
        from PySide6.QtWidgets import QDialog

        from app.dialogs.voice_profiles_dialog import VoicePickDialog

        def play(k: int) -> None:
            group = analysis.voices[k]
            best = max(group.blocks, key=lambda b: float(b.embedding @ group.embedding) + min(b.seconds, 5) * 0.02)
            end = min(best.end, best.start + 6.0)
            self.zen._play_clip(samples[:, int(best.start * sr) : int(end * sr)].mean(axis=0), sr)  # noqa: SLF001

        dlg = VoicePickDialog([g.seconds for g in analysis.voices], play, self.tab.window())
        return dlg.index() if dlg.exec() == QDialog.DialogCode.Accepted else None

    def _build(self, found: dict[str, Any], index: int) -> None:
        from engine.voice.creator import build
        from engine.voice.profile import MAX_AI_REFERENCE_S
        from models.voice_ai import ENGINE, LANGUAGES

        paths, store, samples, sr = self.ctrl.paths, self.store(), found["samples"], found["sr"]
        session = found["session"] if found["words"] else None
        language = (found["session"].language if found["session"] is not None else None) or "es"
        spoken_language = language if language in LANGUAGES else "es"
        values, name, analysis = found["values"], found["name"], found["analysis"]

        def _job(ctx: Any) -> Any:
            built = build(paths, samples, sr, analysis, index, spoken_language, session=session, cancel=ctx.token,
                          progress=lambda f, m: self._sig_progress.emit(m, 0.2 + 0.8 * f))
            segments = [(samples[:, int(b.start * sr) : int(b.end * sr)], sr, name) for b in built.reference]
            n_words = sum(b.i1 - b.i0 + 1 for b in built.reference if b.i0 >= 0)
            return store.create(
                segments=segments, language=language, words=n_words or None,
                speech_seconds=sum(b.seconds for b in built.reference), engine=ENGINE, quality=built.quality,
                embedding=built.embedding, max_seconds=MAX_AI_REFERENCE_S,
                sample=(built.sample, built.sample_rate) if built.sample is not None else None, **values)

        self._submit("voice_build", _job, self._sig_profile_done)

    def _on_profile_done(self, outcome: Any) -> None:
        if isinstance(outcome, Exception):
            self._queue.clear()
            self._finish(_message(outcome))
            return
        if self.session is not None:
            self.session.voice_profile_id = outcome.id
            self.zen._autosave()  # noqa: SLF001
        self._finish()
        self.refresh_profile()
        self.tab.set_voice_message(tr("Perfil «{0}» listo: {1}. Haz doble clic en lo que quieras cambiar.").format(outcome.name, outcome.summary))
        self.play_sample()
        self._next()

    def play_sample(self) -> None:
        import soundfile as sf

        p = self.profile()
        path = self.store().sample_path(p) if p is not None else None
        if path is None:
            return
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        self.zen._play_clip(audio.mean(axis=1), sr)  # noqa: SLF001

    # ------------------------------------------------------------------ reconocer la voz

    def _recognise(self) -> None:
        """Si la voz de esta grabación ya tiene perfil, se usa sin preguntar."""
        s = self.session
        if s is None or s.voice_profile_id or not self.uses_new_engine():
            return
        known = [(p.id, np.asarray(p.embedding, dtype=np.float32)) for p in self.store().list() if p.embedding]
        if not known:
            return
        paths = self.ctrl.paths

        def _job(ctx: Any) -> str | None:
            from engine.voice import creator, speaker

            enc = speaker.get_encoder(paths)
            if enc is None:
                return None
            blocks = creator.blocks_from_words(s.words)
            if len(blocks) > 10:
                blocks = [blocks[i] for i in np.linspace(0, len(blocks) - 1, 10).round().astype(int)]
            embs = []
            for b in blocks:
                ctx.check_cancelled()
                embs.append(enc.embed(s.samples[:, int(max(0.0, b.start) * s.sample_rate) : int(b.end * s.sample_rate)],
                                      s.sample_rate))
            if not embs:
                return None
            mean = speaker.centroid(embs)
            best = max(known, key=lambda k: speaker.similarity(mean, k[1]))
            return best[0] if speaker.similarity(mean, best[1]) >= 0.72 else None

        self.ctrl.job_manager.submit("voice_recognise", _job, group_key="voice_recognise",
                                     on_completed=lambda pid: self._sig_recognised.emit((s, pid)),
                                     on_failed=lambda exc: logger.info("Sin reconocer la voz: %s", exc))

    def _on_recognised(self, out: Any) -> None:
        s, pid = out
        if pid is None or s is not self.session or s.voice_profile_id:
            return
        if s is self._asked:  # se ha preguntado: se sugiere, pero decide el usuario
            self._recognised_id = pid
            known = self.store().get(pid)
            if self._prompt is not None and known is not None:
                self._prompt.set_recognised(known.name)
            return
        s.voice_profile_id = pid
        self.refresh_profile()
        self.zen._autosave()  # noqa: SLF001
        p = self.profile()
        if p is not None:
            self.tab.set_voice_message(tr("Se ha reconocido la voz: se usará el perfil «{0}».").format(p.name))

    def warm(self) -> None:
        """Carga el motor mientras se escribe el texto nuevo: el primer cambio sale mucho antes."""
        from engine.audio_types import AudioBuffer
        from models import voice_ai

        profile, s = self.profile(), self.session
        if profile is None or s is None or self._handle is not None or not self.uses_new_engine():
            return
        paths, store = self.ctrl.paths, self.store()
        language = s.language or profile.language or "es"

        def _job(ctx: Any) -> None:
            reference = AudioBuffer(samples=store.voice_audio(profile)[None, :], sample_rate=voice_ai.ENCODE_SR)
            voice_ai.release_memory(paths)
            voice_ai.warm(paths, reference, language, cancel_token=ctx.token)

        self._jobs.submit("voice_warm", _job, group_key="voice_warm",
                          on_failed=lambda exc: logger.info("Motor de voz sin precargar: %s %s", exc,
                                                            str(getattr(exc, "details", "") or "")[-1500:]))

    # ------------------------------------------------------------------ cambiar lo dicho

    def request_change(self, i0: int, i1: int, new_text: str) -> None:
        """Del texto nuevo salen correcciones de texto, eliminaciones y trozos que volver a decir."""
        from engine.voice.textdiff import plan_changes, tokenize
        from engine.zenscript.operations import delete, fix_text

        s = self.session
        if s is None:
            return
        order = list(s.state.order)
        units = order[i0:i1]
        tokens: list[str] = []
        owner: list[int] = []  # unidad (posición en la selección) a la que pertenece cada palabra
        for k, wid in enumerate(units):
            for tok in tokenize(s.text_of(wid)) or [s.text_of(wid)]:
                tokens.append(tok)
                owner.append(k)
        plan = plan_changes(tokens, new_text)
        if plan.empty:  # mismo texto: se quiere decir otra vez
            self._enqueue(self._request(s, order, i0, i1, new_text))
            self._next()
            return

        state = s.state
        for index, text in plan.text_fixes:
            wid = units[owner[index]]
            same = [t for t, o in zip(tokens, owner, strict=True) if o == owner[index]]
            if len(same) == 1:
                state = fix_text(state, wid, text)
        voice: list[tuple[int, int, str]] = []
        removed: list[tuple[int, int]] = []
        for c in plan.changes:
            u0, u1, words = _unit_span(c, tokens, owner)
            if words:
                voice.append((i0 + u0, i0 + u1, " ".join(words)))
            else:
                removed.append((i0 + u0, i0 + u1))
        requests = [self._request(s, order, a, b, text) for a, b, text in voice]
        for a, b in reversed(removed):
            state = delete(state, a, b)
        if not state.order:
            self.tab.set_status(tr("No se puede borrar todo el audio."))
            return
        if removed or plan.text_fixes:
            label = tr("Eliminar") if removed else tr("Corregir texto")
            self.zen._edit(label, lambda _st: state, audio_changes=bool(removed))  # noqa: SLF001
        for r in requests:
            self._enqueue(r)
        self._next()

    def correction_request(self, order: list[int], a: int, b: int, text: str, corrections: tuple[Any, ...]) -> VoiceRequest:
        return replace(self._request(self.session, order, a, b, text), corrections=tuple(corrections))

    def start_batch(self, requests: list[VoiceRequest], *, removed: int = 0) -> None:
        """Varios arreglos seguidos; si aún no hay perfil de voz, primero se crea."""
        batch = self._batch or {"total": 0, "done": 0, "rough": 0, "failed": 0, "removed": 0}
        batch["total"] += len(requests)
        batch["removed"] += removed
        self._batch = batch
        self._queue.extend(requests)
        self.zen._refresh_view(None)  # noqa: SLF001
        if self.profile() is None and not self._creating:
            self.create_profile()
            if not self._queue:  # no se ha dado la autorización: las propuestas siguen ahí
                self._batch = None
                self.tab.set_voice_message(tr("Sin perfil de voz no se puede volver a decir nada: las correcciones quedan "
                                           "propuestas."))
            return
        self._next()

    def _end_batch(self, cancelled: bool = False) -> None:
        b = self._batch
        if b is None or self._queue or self._active is not None:
            return
        self._batch = None
        left = len(self.zen.corrections.placed())
        if cancelled:
            self.tab.set_voice_message(tr("Cancelado: {0} de {1} arreglos hechos; el resto sigue propuesto.").format(b['done'], b['total']))
            return
        bits = [tr("Audio arreglado: {0} cambios de voz").format(b['done'])]
        if b["removed"]:
            bits.append(tr("{0} cosas quitadas").format(b['removed']))
        if b["rough"]:
            bits.append(tr("{0} para revisar").format(b['rough']))
        if b["failed"] or left:
            bits.append(tr("{0} sin arreglar (siguen propuestas)").format(max(b['failed'], left)))
        self.tab.set_voice_message(" · ".join(bits) + tr(". Haz clic en lo marcado con ✦ para oírlo, probar otra versión o "
                                   "deshacerlo."))

    def show_change(self, wid: int) -> None:
        """Al hacer clic en algo generado: su barra (escuchar, original, otra versión, deshacer)."""
        s = self.session
        if s is None or not s.is_synthetic(wid) or wid not in s.state.order:
            return
        known = self.results.get(wid)
        if known is None:  # de otro día: se puede oír, deshacer o generar de nuevo
            at = s.state.order.index(wid)
            base = tuple(s.patch_meta[wid]["details"].get("replaces") or [])
            request = VoiceRequest(s.text_of(wid), (wid,), base, s.state.order[at - 1] if at else None)
            known = ChangeResult(request, wid, None, [], -1, s.state)
        self.last = known
        self._show_result()

    def _request(self, s: Any, order: list[int], a: int, b: int, text: str) -> VoiceRequest:
        units = tuple(order[a:b])
        base: list[int] = []
        for wid in units:
            if s.context.is_patch(wid):
                base += [w for w in s.patch_meta[wid]["details"].get("replaces") or []]
            else:
                base.append(wid)
        after = order[a - 1] if a > 0 else None
        self._counter += 1
        return VoiceRequest(text.strip(), units, tuple(base), after, number=self._counter)

    def _enqueue(self, request: VoiceRequest) -> None:
        self._queue.append(request)
        self.zen._refresh_view(None)  # noqa: SLF001

    def _locate(self, request: VoiceRequest, order: list[int]) -> tuple[int, int] | None:
        """Posiciones actuales de lo que hay que sustituir (``None`` si ya no está junto)."""
        if request.units:
            if request.units[0] not in order:
                return None
            a = order.index(request.units[0])
            b = a + len(request.units)
            return (a, b) if tuple(order[a:b]) == request.units else None
        if request.after is None:
            return 0, 0
        if request.after not in order:
            return None
        a = order.index(request.after) + 1
        return a, a

    def _next(self) -> None:
        """Lanza el siguiente cambio pendiente (uno a la vez)."""
        if self._active is not None or self._creating or self._handle is not None or not self._queue or self.session is None:
            return
        if self.profile() is None:  # espera a que haya perfil; si no lo está pidiendo nadie, no llegará nunca
            QTimer.singleShot(0, self._drop_orphans)
            return
        request = self._queue.popleft()
        self._active = request
        waiting = len(self._queue)
        more = tr(" (y {0} más en espera)").format(waiting) if waiting else ""
        step = ""
        if self._batch is not None and request.corrections:
            number = self._batch["done"] + self._batch["failed"] + 1
            step, more = tr("Arreglando {0} de {1}: ").format(number, self._batch['total']), ""
        self.tab.set_voice_progress(tr("{0}Generando «{1}»…{2}").format(step, _short(request.text), more))
        self.zen._refresh_view(None)  # noqa: SLF001
        try:
            self._start_change(request)
        except (ValueError, RuntimeError) as exc:
            self._sig_change_done.emit(exc)

    def _drop_orphans(self) -> None:
        if self._queue and self.profile() is None and not (self._creating or self._asking or self._active is not None):
            self._queue.clear()
            self._batch = None
            self.ctrl.release_preview()
            self.tab.set_voice_message(tr("Sin perfil de voz no se puede volver a decir nada: crea uno o carga uno guardado."))
            self.zen._refresh_view(None)  # noqa: SLF001

    def _base_state(self, request: VoiceRequest) -> tuple[EditState, int, int]:
        """Estado con los fragmentos del rango devueltos a lo que se dijo, y dónde queda el rango."""
        s = self.session
        pos = self._locate(request, s.state.order)
        if pos is None:
            raise ValueError(tr("Esas palabras ya no están juntas en el texto; vuelve a seleccionarlas."))
        a, b = pos
        base = s.state.copy()
        base.order[a:b] = list(request.base_ids)
        for wid in request.units:
            if s.context.is_patch(wid):
                base.joins = {k: j for k, j in base.joins.items() if wid not in k}
        return base, a, a + len(request.base_ids)

    def _start_change(self, request: VoiceRequest) -> None:
        from engine.voice.spot import build_spot

        s, paths = self.session, self.ctrl.paths
        profile = self.profile()
        b_ = self._batch
        step = tr("Arreglando {0} de {1}: ").format(b_['done'] + b_['failed'] + 1, b_['total']) if b_ and request.corrections else ""
        base, a, b = self._base_state(request)
        spot = build_spot(s, a, b, base)
        now = list(s.state.order)
        busy = self.pending_ids() - set(request.units)  # palabras que otro cambio en espera va a sustituir
        if not self.uses_new_engine():
            self._start_change_old(request, profile, spot)
            return
        audio = self.store().voice_audio(profile)
        embedding = np.asarray(profile.embedding, dtype=np.float32) if profile.embedding else None
        language = s.language or profile.language or "es"

        def _job(ctx: Any) -> dict[str, Any]:
            from engine.voice import edges, speaker
            from engine.voice.patcher import (
                VoiceReference,
                build_patch,
                generate_takes,
                rank_takes,
            )
            from models.voice_ai import release_memory

            enc = speaker.get_encoder(paths)
            emb = embedding
            if emb is None and enc is not None:
                emb = enc.embed(audio[None, :], 16000)
            voice = VoiceReference(audio, emb, language)
            warning = ""
            if enc is not None and emb is not None and spot.prompt.shape[0] > 2.0 * spot.sample_rate:
                like = speaker.similarity(enc.embed(spot.prompt[None, :], spot.sample_rate), emb)
                if like < 0.40:
                    warning = tr("parece que aquí habla otra persona distinta de la del perfil")
            release_memory(paths)
            msg = tr("{0}Generando «{1}»…").format(step, _short(request.text))
            t0 = time.monotonic()
            req, here = request, spot
            if request.tries == 0 and not any(s.context.is_patch(w) for w in request.units):
                # Si la palabra iba enganchada a la vecina y no se puede separar bien, se dicen las dos.
                plan = edges.plan(paths, s, base.order, lambda w: base.text_fixes.get(w, s.by_id[w].text), a, b,
                                  cancel_token=ctx.token)
                req = _widen(request, plan, a, b, base.order, now, busy)
                if req is not request:
                    here = build_spot(s, plan.i0, plan.i1, base)
            takes = generate_takes(paths, here, req.text, voice, seeds=request.seeds, cancel_token=ctx.token,
                                   progress_cb=lambda f: self._sig_progress.emit(msg, 0.05 + 0.65 * f))
            t1 = time.monotonic()
            self._sig_progress.emit(tr("Comprobando y eligiendo la mejor versión…"), 0.74)
            reports = rank_takes(paths, here, req.text, takes, voice, cancel_token=ctx.token)
            if reports[0].rough:  # ninguna convence: se prueban otras tres antes de decidir
                self._sig_progress.emit(tr("Buscando una versión más natural…"), 0.5)
                extra = generate_takes(paths, here, req.text, voice, seeds=tuple(x + 100 for x in request.seeds),
                                       cancel_token=ctx.token)
                reports = sorted([*reports, *rank_takes(paths, here, req.text, extra, voice,
                                                        cancel_token=ctx.token)], key=lambda r: -r.score)
            t2 = time.monotonic()
            self._sig_progress.emit(tr("Empalmando con la grabación…"), 0.9)
            patch = build_patch(paths, s, here, reports[0], cancel_token=ctx.token)
            logger.info("Cambio de voz: generar %.1f s, comprobar %.1f s, empalmar %.1f s", t1 - t0, t2 - t1,
                        time.monotonic() - t2)
            return {"request": req, "spot": here, "reports": reports, "patch": patch, "session": s,
                    "base": base, "warning": warning}

        self._submit("voice_change", _job, self._sig_change_done)

    def _start_change_old(self, request: VoiceRequest, profile: Any, spot: Any) -> None:
        """Motor anterior (Chatterbox): para equipos sin chip de Apple o sin la voz nueva instalada."""
        s, paths, store = self.session, self.ctrl.paths, self.store()
        clips = store.clip_paths(profile)
        language = s.language or "es"
        before = spot.prompt_words[-3:]
        for k in range(len(before) - 1, -1, -1):
            if before[k].strip().endswith((".", "?", "!")):
                before = before[k + 1 :]
                break

        def _job(ctx: Any) -> dict[str, Any]:
            from models.voice_generator import generate_correction

            out = generate_correction(paths, clip_paths=clips, language=language, new_text=request.text,
                                      before_words=before, after_words=spot.right_words[:2], seed=request.tries,
                                      cancel_token=ctx.token)
            return {"request": request, "old": out, "session": s}

        self._submit("voice_change", _job, self._sig_change_done)

    def _on_change_done(self, out: Any) -> None:
        self._handle = None
        if isinstance(out, Exception):
            cancelled = isinstance(out, JobCancelledError)
            if self._batch is not None and self._active is not None and self._active.corrections and not cancelled:
                self._batch["failed"] += 1
            if cancelled:
                self._finish(tr("Cancelado."))
            else:
                logger.warning("No se pudo cambiar lo dicho: %s", out)
                self._finish(_message(out))
            self._next()
            self._end_batch(cancelled)
            return
        if out["session"] is not self.session:
            self._finish()
            return
        fixing = bool(out["request"].corrections) and self._batch is not None
        try:
            note = self._apply_old(out) if "old" in out else self._apply_new(out)
        except Exception:  # un fallo al colocarlo no puede dejar la voz esperando para siempre
            logger.exception("No se pudo colocar el cambio")
            note = tr("No se pudo colocar el cambio: vuelve a intentarlo.")
        done = not note
        if fixing and self._batch is not None:
            self._batch["done" if done else "failed"] += 1
        self._finish(note)
        self._next()
        self._end_batch()

    def _apply_new(self, out: dict[str, Any]) -> str:
        """Coloca lo generado. Devuelve qué ha impedido hacerlo («» si todo va bien)."""
        s, request, patch = self.session, out["request"], out["patch"]
        if self._locate(request, s.state.order) is None:
            return tr("El cambio ya no tiene sitio: esas palabras se han editado mientras tanto.")
        wid = self._register(patch, request)
        self._place(request, wid, tr("Cambiar por «{0}»").format(_short(request.text)))
        self.last = ChangeResult(request, wid, out["spot"], out["reports"], 0, out["base"], {0: wid})
        self._remember(self.last)
        if self._batch is not None and request.corrections and (
                out["reports"][0].problems or out["warning"] or out["reports"][0].cer > 0.1):
            self._batch["rough"] += 1
        self._show_result(out["warning"])
        return ""

    def _remember(self, result: ChangeResult) -> None:
        """Con sus versiones, para poder volver a cualquier cambio (las de los más antiguos se olvidan: pesan)."""
        self.results[result.patch_id] = result
        while len(self.results) > 40:
            self.results.pop(next(iter(self.results)))

    def _register(self, patch: Any, request: VoiceRequest) -> int:
        s = self.session
        profile = self.profile()
        details = dict(patch.details, engine="VoxCPM2", profile=profile.name if profile else None)
        return s.add_patch(patch.audio, request.text, kind="generated", synthetic=True,
                           profile_id=s.voice_profile_id, details=details, edges=patch.edges,
                           span=(patch.start, patch.end))

    def _place(self, request: VoiceRequest, wid: int, label: str) -> None:
        from engine.zenscript.operations import insert_patch
        from engine.zenscript.operations import replace as put

        s = self.session
        pos = self._locate(request, s.state.order)
        assert pos is not None
        a, b = pos
        edges = s.context.edges.get(wid)
        keep = JoinSetting(PauseMode.KEEP)
        left = keep if edges is not None and edges.lead > 0 else JoinSetting(PauseMode.CLOSE)
        right = keep if edges is not None and edges.tail > 0 else JoinSetting(PauseMode.CLOSE)
        from engine.zenscript.corrections import drop

        def op(st: EditState) -> EditState:
            st = drop(st, request.corrections) if request.corrections else st
            return put(st, a, b, wid, left, right) if b > a else insert_patch(st, a, wid, left, right)

        self.zen._edit(label, op)  # noqa: SLF001

    def _apply_old(self, out: dict[str, Any]) -> str:
        gen, request = out["old"], out["request"]
        pos = self._locate(request, self.session.state.order)
        if pos is None:
            return tr("El cambio ya no tiene sitio: esas palabras se han editado mientras tanto.")
        if pos[0] == pos[1]:
            return tr("Con el motor anterior no se pueden insertar palabras: selecciona también la palabra de al lado.")
        self.zen.apply_patch({"kind": "generated", "audio": gen.audio, "sr": gen.sample_rate, "synthetic": True,
                              "text": request.text}, *pos)
        return ""

    # ------------------------------------------------------------------ resultado

    def _show_result(self, warning: str = "") -> None:
        r = self.last
        if r is None:
            return
        rep = r.reports[r.used] if 0 <= r.used < len(r.reports) else None
        bits = [tr("versión {0} de {1}").format(r.used + 1, len(r.reports))] if rep is not None else []
        profile = self.profile()
        if profile is not None:
            bits.append(tr("voz «{0}»").format(profile.name))
        problems = (list(rep.problems) if rep is not None else []) + ([warning] if warning else [])
        if problems:
            bits = [tr("revísalo: ") + "; ".join(problems), *bits]
        elif rep is not None and rep.cer <= 0.02:
            bits.append(tr("pronunciación comprobada"))
        self.tab.result_bar.show_result(r.request.text, " · ".join(bits), warn=bool(problems))

    def listen(self) -> None:
        """Reproduce la frase con el cambio (cuando el audio editado esté listo)."""
        r = self.last
        result = self.zen._result  # noqa: SLF001
        if r is None or self.session is None:
            return
        if r.patch_id not in self.session.state.order:
            self.tab.set_voice_message(tr("Ese cambio se ha deshecho."))
            return
        at = next(((a, b) for w, a, b in result.word_times if w == r.patch_id), None) if result is not None else None
        if at is None:  # todavía se está reconstruyendo
            if not self.zen.up_to_date():
                self.zen.when_rendered(self.listen)
            return
        if self.zen._listening_original:  # noqa: SLF001
            self.tab.set_compare(False)
            self.zen._compare(False)  # noqa: SLF001
        self.ctrl.seek(max(0.0, at[0] - 1.6))
        self.ctrl.play()

    def listen_original(self) -> None:
        r, s = self.last, self.session
        if r is None or s is None:
            return
        ids = [w for w in r.request.base_ids if not s.context.is_patch(w)]
        if ids:
            t0, t1 = s.by_id[ids[0]].start, s.by_id[ids[-1]].end
        elif r.request.after is not None and not s.context.is_patch(r.request.after):
            t0 = t1 = s.by_id[r.request.after].end
        else:
            return
        sr = s.sample_rate
        a, b = max(0, int((t0 - 1.6) * sr)), int((t1 + 1.6) * sr)
        self.zen._play_clip(s.samples[:, a:b].mean(axis=0), sr)  # noqa: SLF001

    def another_version(self) -> None:
        """Siguiente versión ya generada; si no quedan, se generan más con otras semillas."""
        r, s = self.last, self.session
        if r is None or s is None or self.busy:
            return
        if r.patch_id not in s.state.order:
            self.tab.set_voice_message(tr("Ese cambio se ha deshecho: vuelve a hacer doble clic en el texto."))
            return
        nxt = r.used + 1
        if nxt >= len(r.reports):
            request = VoiceRequest(r.request.text, (r.patch_id,), r.request.base_ids, r.request.after,
                                   tuple(x + 3 * (r.request.tries + 1) for x in (1, 2, 3)), r.request.number,
                                   r.request.tries + 1)
            self._enqueue(request)
            self._next()
            return
        paths = self.ctrl.paths
        self.tab.set_voice_progress(tr("Preparando otra versión…"))

        def _job(ctx: Any) -> dict[str, Any]:
            from engine.voice.patcher import build_patch

            return {"patch": build_patch(paths, s, r.spot, r.reports[nxt], cancel_token=ctx.token), "index": nxt,
                    "result": r, "session": s}

        self._submit("voice_version", _job, self._sig_version_done)

    def _on_version_done(self, out: Any) -> None:
        if isinstance(out, Exception):
            self._finish(tr("Cancelado.") if isinstance(out, JobCancelledError) else _message(out))
            self._next()
            return
        r, s = out["result"], self.session
        if out["session"] is not s or r is not self.last or r.patch_id not in s.state.order:
            self._finish()
            self._next()
            return
        wid = self._register(out["patch"], r.request)
        here = VoiceRequest(r.request.text, (r.patch_id,), r.request.base_ids, r.request.after)
        self._place(here, wid, tr("Otra versión de «{0}»").format(_short(r.request.text)))
        self.results.pop(r.patch_id, None)
        r.used, r.patch_id = out["index"], wid
        r.patches[r.used] = wid
        self._remember(r)
        self._finish()
        self._show_result()
        self._next()

    def _undo(self) -> None:
        """Deshace este cambio aunque después se hayan hecho otros."""
        r, s = self.last, self.session
        self.tab.result_bar.hide()
        if r is not None and s is not None and r.patch_id in s.state.order:
            at = s.state.order.index(r.patch_id)
            self.restore(at, at + 1)

    # ------------------------------------------------------------------ volver a lo que se dijo

    def restore(self, i0: int, i1: int) -> None:
        from engine.zenscript.operations import restore_original

        s = self.session
        if s is None:
            return
        state = s.state
        for wid in s.state.order[i0:i1]:
            if s.context.is_patch(wid):
                state = restore_original(state, wid, s.patch_meta[wid]["details"].get("replaces") or [])
        self.tab.result_bar.hide()
        self.zen._edit(tr("Volver a lo que se dijo"), lambda _st: state)  # noqa: SLF001


def _widen(request: VoiceRequest, plan: Any, a: int, b: int, base: list[int], now: list[int],
           busy: set[int]) -> VoiceRequest:
    """La petición con la palabra vecina incluida, si ``plan`` la ha añadido."""
    if plan.i0 == a and plan.i1 == b:
        return request
    left, right = tuple(base[plan.i0 : a]), tuple(base[b : plan.i1])
    if busy & {*left, *right}:
        return request
    text = " ".join(t for t in (plan.before, request.text, plan.after) if t)
    first = left[0] if left else (request.units[0] if request.units else None)
    at = now.index(first) if first in now else 0
    return replace(request, text=text, units=(*left, *request.units, *right),
                   base_ids=(*left, *request.base_ids, *right), after=now[at - 1] if at > 0 else None)


def _unit_span(change: Any, tokens: list[str], owner: list[int]) -> tuple[int, int, list[str]]:
    """Unidades [u0, u1) que abarca un cambio y las palabras con que se quedan.

    Un fragmento generado puede tener varias palabras: si el cambio toca una, se rehace entero.
    """
    words = list(change.words)
    if change.is_insert:
        at = change.start
        inside = 0 < at < len(owner) and owner[at - 1] == owner[at]
        if not inside:
            u = owner[at] if at < len(owner) else (owner[-1] + 1 if owner else 0)
            return u, u, words
        u0, u1 = owner[at], owner[at] + 1
    else:
        u0, u1 = owner[change.start], owner[change.end - 1] + 1
    first = owner.index(u0)
    last = len(owner) - owner[::-1].index(u1 - 1)
    return u0, u1, [*tokens[first : change.start], *words, *tokens[change.end : last]]


def _short(text: str, limit: int = 40) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _message(exc: Exception) -> str:
    return str(getattr(exc, "message", "") or exc) or tr("No se pudo completar.")
