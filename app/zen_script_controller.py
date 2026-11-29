"""Controlador de Zen Script: une la pestaña, el motor de edición y el reproductor de la app.

- La sesión (transcripción refinada + historial) se crea sobre el audio
  ORIGINAL; cada edición se vuelve a renderizar en segundo plano y el
  resultado se carga como audio de trabajo de la app (la restauración IA y
  los ambientes se aplican después, como a cualquier audio).
- El proyecto se guarda solo (``projects/<nombre>-<huella>.zenscript.json``)
  y se recupera al volver a abrir el mismo archivo.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QFileDialog

from engine.zenscript.model import EditMode, EditSettings, JoinSetting, PauseMode
from engine.zenscript.operations import (
    delete,
    duplicate,
    fix_text,
    join_at,
    move,
    remove_fillers,
    restore,
    set_pause,
    shorten_pauses,
    split_after,
)
from engine.zenscript.render import RenderResult
from engine.zenscript.session import ZenScriptSession, file_fingerprint, project_path_for

logger = logging.getLogger("zentralaudio.zenscript")

RENDER_DEBOUNCE_MS = 150


class ZenScriptController(QObject):
    _sig_session = Signal(object, str)  # (sesión, mensaje)
    _sig_rendered = Signal(object, str)  # (RenderResult, clave)
    _sig_failed = Signal(str)
    _sig_profile_done = Signal(object)  # VoiceProfile o Exception
    _sig_generated = Signal(object)  # Generated o Exception

    def __init__(self, app_controller: Any, tab: Any) -> None:
        super().__init__(app_controller)
        self.ctrl = app_controller
        self.tab = tab
        self.session: ZenScriptSession | None = None
        self._source: dict[str, Any] | None = None  # meta del audio original
        self._source_samples: np.ndarray | None = None
        self._result: RenderResult | None = None
        self._clipboard: tuple[int, int] | None = None
        self._listening_original = False
        self._closing = False
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(RENDER_DEBOUNCE_MS)
        self._render_timer.timeout.connect(self._render_now)
        self._sig_session.connect(self._on_session)
        self._sig_rendered.connect(self._on_rendered)
        self._sig_failed.connect(self._on_failed)
        self._sig_profile_done.connect(self._on_profile_done)
        self._sig_generated.connect(self._on_generated)
        self._replace_dialog: Any = None
        self._replace_range: tuple[int, int] | None = None
        self._profiles_dialog: Any = None
        self._connect_tab()
        self.refresh_engine_status()

    # ------------------------------------------------------------------ conexión

    def _connect_tab(self) -> None:
        t = self.tab
        t.transcribe_requested.connect(self.transcribe)
        t.seek_requested.connect(lambda s: self.ctrl.seek(max(0.0, s)))
        t.seek_word_requested.connect(self._seek_word)
        t.delete_requested.connect(lambda a, b: self._edit("Eliminar", lambda st: delete(st, a, b)))
        t.restore_requested.connect(lambda ids: self._edit("Recuperar", lambda st: restore(st, ids)))
        t.fix_text_requested.connect(lambda wid, text: self._edit("Corregir texto", lambda st: fix_text(st, wid, text),
                                                                  audio_changes=False))
        t.pause_requested.connect(self._pause)
        t.cut_block_requested.connect(self._cut_block)
        t.paste_block_requested.connect(self._paste_block)
        t.duplicate_requested.connect(lambda a, b: self._edit("Duplicar", lambda st: duplicate(st, a, b, b)))
        t.split_requested.connect(lambda p: self._edit("Dividir", lambda st: split_after(st, p)))
        t.join_requested.connect(lambda p: self._edit("Unir", lambda st: join_at(st, p)))
        t.fillers_requested.connect(self._remove_fillers)
        t.shorten_requested.connect(self._shorten)
        t.undo_requested.connect(self.undo)
        t.redo_requested.connect(self.redo)
        t.compare_toggled.connect(self._compare)
        t.settings_changed.connect(self._settings_changed)
        t.snapshot_requested.connect(self._snapshot)
        t.export_text_requested.connect(self._export_text)
        t.voice_profiles_requested.connect(self.open_voice_profiles)
        t.replace_requested.connect(self.open_replace)

    def refresh_engine_status(self) -> None:
        from models.transcriber import availability

        ok, detail = availability(self.ctrl.paths)
        self.tab.set_engine_status(ok, detail)

    # ------------------------------------------------------------------ audio de la app

    def on_source_loaded(self, samples: np.ndarray, meta: dict[str, Any], *, from_edit: bool) -> None:
        """La app ha cargado audio. Si es nuestro propio render, no se toca nada."""
        if from_edit:
            return
        self.session = None
        self._result = None
        self._clipboard = None
        self._listening_original = False
        self.tab.set_compare(False)
        self._source = dict(meta)
        self._source_samples = samples
        self.tab.set_audio_available(True)
        self.tab.set_history(False, False)
        self.tab.set_clipboard(False)
        self.refresh_engine_status()
        self._try_recover_project()

    def on_cleared(self) -> None:
        self.session = None
        self._source = None
        self._source_samples = None
        self._result = None
        self.tab.set_audio_available(False)
        self.tab.set_history(False, False)

    def set_playhead(self, seconds: float) -> None:
        if self.session is None:
            return
        if self._listening_original or self._result is None:
            times = [(w.id, w.start, w.end) for w in self.session.words]
            pos_of = {wid: i for i, wid in enumerate(self.session.state.order)}
            current = next((wid for wid, a, b in times if a <= seconds < b), None)
            self.tab.highlight_position(pos_of.get(current) if current is not None else None)
        else:
            wt = self._result.word_times
            idx = next((i for i, (_w, a, b) in enumerate(wt) if a <= seconds < b), None)
            self.tab.highlight_position(idx)
        self.tab.timeline.set_position(seconds)

    def _seek_word(self, position: int) -> None:
        if self.session is None:
            return
        if self._listening_original or self._result is None:
            wid = self.session.state.order[position]
            self.ctrl.seek(max(0.0, self.session.by_id[wid].start - 0.05))
        elif position < len(self._result.word_times):
            self.ctrl.seek(max(0.0, self._result.word_times[position][1] - 0.05))

    # ------------------------------------------------------------------ transcripción y proyecto

    def _project_path(self) -> Path | None:
        if not self._source or not self.session or not self.session.fingerprint:
            return None
        return project_path_for(self.ctrl.paths.projects_dir, Path(self._source["path"]), self.session.fingerprint)

    def _try_recover_project(self) -> None:
        source, samples = self._source, self._source_samples
        if not source or samples is None:
            return
        sr = int(source.get("sample_rate", 48000))
        projects = self.ctrl.paths.projects_dir

        def _job(ctx: Any) -> tuple[Any, str] | None:
            fp = file_fingerprint(Path(source["path"]))
            path = project_path_for(projects, Path(source["path"]), fp)
            if not path.is_file():
                return None
            return ZenScriptSession.load(path, samples, sr), "Proyecto Zen Script recuperado: puedes seguir editando."

        def _done(out: Any) -> None:
            if out is not None:
                self._sig_session.emit(*out)

        self.ctrl.job_manager.submit("zenscript_recover", _job, group_key="zenscript_recover",
                                     on_completed=_done, on_failed=lambda exc: logger.info("Sin proyecto: %s", exc))

    def transcribe(self, language: str | None) -> None:
        from models.transcriber import transcribe

        source, samples = self._source, self._source_samples
        if not source or samples is None:
            return
        sr = int(source.get("sample_rate", 48000))
        self.tab.set_busy("Transcribiendo en tu Mac...")
        progress = self.ctrl._sig_job_progress  # noqa: SLF001

        def _job(ctx: Any) -> tuple[ZenScriptSession, str]:
            from engine.audio_types import AudioBuffer

            raw, info = transcribe(AudioBuffer(samples=samples, sample_rate=sr), self.ctrl.paths, language=language,
                                   cancel_token=ctx.token,
                                   progress_cb=lambda f: progress.emit(True, f"Transcribiendo... {int(f * 100)} %", f))
            lang = info.get("language")
            aligned, note = None, ""
            from models.aligner import align_words
            from models.aligner import availability as aligner_availability

            ok, detail = aligner_availability(self.ctrl.paths, lang)
            if ok:
                try:
                    aligned = align_words(
                        AudioBuffer(samples=samples, sample_rate=sr), raw, self.ctrl.paths, lang,
                        cancel_token=ctx.token,
                        progress_cb=lambda f: progress.emit(True, f"Alineando cada palabra... {int(f * 100)} %", f),
                    )
                    note = f" Alineación fonética: {sum(a is not None for a in aligned)}/{len(aligned)} palabras."
                except Exception as exc:  # la edición sigue funcionando con los tiempos refinados por señal
                    logger.warning("Alineación fonética no disponible: %s", exc)
                    note = " (sin alineación fonética: se usan los límites ajustados por la señal)"
            else:
                note = f" ({detail} Se usan los límites ajustados por la señal.)"
            progress.emit(True, "Ajustando los límites de cada palabra a la señal...", -1.0)
            try:
                fp = file_fingerprint(Path(source["path"]))
            except OSError:
                fp = None
            session = ZenScriptSession.from_transcription(samples, sr, raw, aligned=aligned, language=lang,
                                                          source_path=str(source["path"]), fingerprint=fp)
            return session, f"{len(session.words)} palabras listas para editar.{note}"

        self.ctrl.job_manager.submit(
            "zenscript_transcribe", _job, group_key="zenscript_transcribe",
            on_completed=lambda out: self._sig_session.emit(*out),
            on_failed=lambda exc: self._sig_failed.emit(str(exc)),
        )

    def _on_session(self, session: ZenScriptSession, message: str) -> None:
        if self._source_samples is None or session.samples is not self._source_samples:
            return  # llegó tarde: ya hay otro audio cargado
        self.session = session
        self.tab.set_language_fillers(session.language)
        self.tab.apply_settings(session.settings.to_dict())
        self._refresh_profile_label()
        self._refresh_view(message)
        self.ctrl._sig_job_progress.emit(False, message, 1.0)  # noqa: SLF001
        if session.state.order != [w.id for w in session.words] or session.history.can_undo():
            self._schedule_render()  # proyecto recuperado con ediciones: se vuelve a generar el audio

    def _on_failed(self, message: str) -> None:
        self.tab.set_status(message)
        self.tab.set_audio_available(self._source is not None)
        self.ctrl._sig_job_error.emit(message)  # noqa: SLF001

    # ------------------------------------------------------------------ edición

    def _edit(self, label: str, op: Any, *, audio_changes: bool = True) -> None:
        if self.session is None:
            return
        try:
            new_state = op(self.session.state)
        except ValueError as exc:
            self.tab.set_status(str(exc))
            return
        if new_state.order == self.session.state.order and new_state.joins == self.session.state.joins \
                and new_state.text_fixes == self.session.state.text_fixes and new_state.splits == self.session.state.splits:
            return
        if not new_state.order:
            self.tab.set_status("No se puede borrar todo el audio.")
            return
        self.session.apply(label, new_state)
        self._refresh_view(f"{label}: hecho.")
        if audio_changes:
            self._schedule_render()
        else:
            self._autosave()

    def _pause(self, position: int, mode: str, seconds: Any) -> None:
        setting = JoinSetting(PauseMode(mode), float(seconds) if seconds is not None else None)
        self._edit("Pausa", lambda st: set_pause(st, position, setting))

    def _cut_block(self, a: int, b: int) -> None:
        if self.session is None:
            return
        self._clipboard = (a, b)
        self.tab.set_clipboard(True)
        words = " ".join(self.session.text_of(w) for w in self.session.state.order[a:b])
        self.tab.set_status(f"Bloque marcado para mover: «{words[:60]}». Selecciona el destino y pulsa «Pegar aquí».")

    def _paste_block(self, dest: int) -> None:
        if self._clipboard is None:
            return
        a, b = self._clipboard
        self._clipboard = None
        self.tab.set_clipboard(False)
        self._edit("Mover", lambda st: move(st, a, b, dest))

    def _remove_fillers(self, fillers: list[str]) -> None:
        if self.session is None:
            return
        new_state, n = remove_fillers(self.session.state, self.session.by_id, fillers)
        if n:
            self._edit(f"Quitar {n} muletilla(s)", lambda st: new_state)
        else:
            self.tab.set_status("No hay muletillas de la lista en el texto.")

    def _shorten(self, max_s: float, keep_s: float) -> None:
        if self.session is None:
            return
        new_state, n = shorten_pauses(self.session.state, self.session.by_id, max_s, keep_s)
        if n:
            self._edit(f"Acortar {n} silencio(s)", lambda st: new_state)
        else:
            self.tab.set_status("No hay silencios más largos que el límite.")

    def undo(self) -> None:
        if self.session and (label := self.session.history.undo()):
            self._refresh_view(f"Deshecho: {label}")
            self._schedule_render()

    def redo(self) -> None:
        if self.session and (label := self.session.history.redo()):
            self._refresh_view(f"Rehecho: {label}")
            self._schedule_render()

    def _settings_changed(self, values: dict[str, Any]) -> None:
        if self.session is None:
            return
        values = dict(values)
        values["mode"] = EditMode(values.get("mode", "natural"))
        base = self.session.settings.to_dict()
        base.update({k: (v.value if isinstance(v, EditMode) else v) for k, v in values.items()})
        self.session.settings = EditSettings.from_dict(base)
        self._schedule_render()

    def _snapshot(self, name: str) -> None:
        if self.session:
            self.session.history.snapshot(name)
            self._autosave()
            self.tab.set_status(f"Versión «{name}» guardada.")

    # ------------------------------------------------------------------ perfiles de voz

    def _profile_store(self) -> Any:
        from engine.voice.profile import ProfileStore, profiles_dir

        return ProfileStore(profiles_dir(self.ctrl.paths))

    def _refresh_profile_label(self) -> None:
        name = None
        if self.session and self.session.voice_profile_id:
            p = self._profile_store().get(self.session.voice_profile_id)
            name = p.name if p else None
        self.tab.set_profile_name(name)

    def open_voice_profiles(self) -> None:
        from app.dialogs.voice_profiles_dialog import VoiceProfilesDialog

        dlg = VoiceProfilesDialog(
            self._profile_store(),
            current_id=self.session.voice_profile_id if self.session else None,
            create_from_current=self._create_profile_from_session if self.session else None,
            create_from_files=self._create_profile_from_files,
            parent=self.tab.window(),
        )
        dlg.profile_selected.connect(self._use_profile)
        self._profiles_dialog = dlg
        dlg.exec()
        self._profiles_dialog = None

    def _use_profile(self, profile_id: Any) -> None:
        if self.session is None:
            self.tab.set_status("Transcribe primero un audio para asociarle un perfil de voz.")
            return
        self.session.voice_profile_id = profile_id
        self._refresh_profile_label()
        self._autosave()

    def _create_profile_from_session(self, values: dict[str, Any]) -> None:
        from engine.voice.profile import select_reference_segments

        s = self.session
        if s is None:
            return
        samples, sr = s.samples, s.sample_rate
        words = [(w.start, w.end) for w in s.words]
        name = str((self._source or {}).get("filename", "audio"))
        store = self._profile_store()

        def _job(ctx: Any) -> Any:
            segs = select_reference_segments(samples, sr)
            n_words = sum(1 for a, b in words for s0, s1 in segs if a >= s0 and b <= s1)
            speech = sum(s1 - s0 for s0, s1 in segs)
            return store.create(segments=[(samples[:, int(a * sr):int(b * sr)], sr, name) for a, b in segs],
                                language=s.language, words=n_words, speech_seconds=speech, **values)

        self.ctrl.job_manager.submit("voice_profile", _job, group_key="voice_profile",
                                     on_completed=self._sig_profile_done.emit, on_failed=self._sig_profile_done.emit)

    def _create_profile_from_files(self, files: list[str], values: dict[str, Any]) -> None:
        from engine.audio_io import load_audio
        from engine.voice.profile import select_reference_segments

        store = self._profile_store()
        paths = self.ctrl.paths

        def _job(ctx: Any) -> Any:
            segments = []
            for f in files:
                buf, _ = load_audio(Path(f), paths=paths, cancel_token=ctx.token)
                for a, b in select_reference_segments(buf.samples, buf.sample_rate):
                    segments.append((buf.samples[:, int(a * buf.sample_rate):int(b * buf.sample_rate)],
                                     buf.sample_rate, Path(f).name))
            return store.create(segments=segments, **values)

        self.ctrl.job_manager.submit("voice_profile", _job, group_key="voice_profile",
                                     on_completed=self._sig_profile_done.emit, on_failed=self._sig_profile_done.emit)

    def _on_profile_done(self, outcome: Any) -> None:
        dlg = self._profiles_dialog
        if isinstance(outcome, Exception):
            msg = str(outcome)
            if dlg is not None:
                dlg.on_failed(msg)
            else:
                self.tab.set_status(msg)
            return
        if dlg is not None:
            dlg.on_created(outcome)

    # ------------------------------------------------------------------ Voice Patch

    def _play_clip(self, audio: np.ndarray, sr: int) -> None:
        import sounddevice as sd

        self.ctrl.stop()
        try:
            sd.play(np.asarray(audio, dtype=np.float32), sr)
        except Exception as exc:
            self.tab.set_status(f"No se pudo reproducir la vista previa: {exc}")

    def open_replace(self, i0: int, i1: int, tab_index: int) -> None:
        from app.dialogs.replace_dialog import ReplaceDialog
        from models.voice_generator import availability as gen_availability

        s = self.session
        if s is None:
            return
        ids = s.state.order[i0:i1]
        original = " ".join(s.text_of(w) for w in ids)
        profile = self._profile_store().get(s.voice_profile_id) if s.voice_profile_id else None
        dlg = ReplaceDialog(original_text=original, language=s.language,
                            profile_name=profile.name if profile else None,
                            generation_status=gen_availability(self.ctrl.paths, s.language),
                            play=self._play_clip, parent=self.tab.window())
        dlg.tabs.setCurrentIndex(tab_index)
        dlg.search_requested.connect(lambda text: self._search_reuse(dlg, text, i0, i1))
        dlg.generate_requested.connect(lambda text, seed: self._generate(text, seed, i0, i1))
        dlg.accepted_patch.connect(lambda cand: self.apply_patch(cand, i0, i1))
        self._replace_dialog = dlg
        self._replace_range = (i0, i1)
        dlg.exec()
        self._replace_dialog = None

    def _search_reuse(self, dlg: Any, text: str, i0: int, i1: int) -> None:
        from engine.voice.patch import find_reuse_candidates
        from engine.zenscript.render import _active_level_db

        s = self.session
        if s is None:
            return
        ids = [w for w in s.state.order[i0:i1] if not s.context.is_patch(w)]
        t0 = s.by_id[ids[0]].start if ids else 0.0
        t1 = s.by_id[ids[-1]].end if ids else 0.0
        level = _active_level_db(s.context.features, max(0.0, t0 - 2.0), t1 + 2.0) if ids else None
        last_text = s.text_of(s.state.order[i1 - 1])
        cands = find_reuse_candidates(s.words, text, exclude=set(ids), context_level_db=level,
                                      features=s.context.features,
                                      sentence_final=last_text.strip().endswith((".", "?", "!")))
        sr = s.sample_rate
        items = []
        for c in cands:
            a, b = max(0, int((c.start - 0.03) * sr)), int((c.end + 0.06) * sr)
            items.append({"label": f"a los {c.start:.1f} s".replace(".", ","), "reasons": list(c.reasons),
                          "audio": s.samples[:, a:b].mean(axis=0), "sr": sr, "ids": list(c.word_ids)})
        dlg.set_reuse_candidates(items)

    def _generate(self, text: str, seed: int, i0: int, i1: int) -> None:
        from models.voice_generator import generate_correction

        s = self.session
        if s is None or not s.voice_profile_id:
            return
        store = self._profile_store()
        profile = store.get(s.voice_profile_id)
        if profile is None:
            self._sig_generated.emit(RuntimeError("El perfil de voz del proyecto ya no existe."))
            return
        order = s.state.order
        before = [s.text_of(w) for w in order[max(0, i0 - 3):i0]]
        after = [s.text_of(w) for w in order[i1:i1 + 2]]
        # El contexto no cruza el final de una frase anterior.
        while before and before[0].strip().endswith((".", "?", "!")):
            before.pop(0)
        for k, w in enumerate(before[:-1]):
            if w.strip().endswith((".", "?", "!")):
                before = before[k + 1:]
                break
        clips = store.clip_paths(profile)
        language = s.language or "es"
        paths = self.ctrl.paths

        def _job(ctx: Any) -> Any:
            return generate_correction(paths, clip_paths=clips, language=language, new_text=text,
                                       before_words=before, after_words=after, seed=seed, cancel_token=ctx.token)

        self.ctrl.job_manager.submit("voice_generate", _job, group_key="voice_generate",
                                     on_completed=self._sig_generated.emit, on_failed=self._sig_generated.emit)

    def _on_generated(self, outcome: Any) -> None:
        dlg = self._replace_dialog
        if dlg is None:
            return
        if isinstance(outcome, Exception):
            dlg.on_generation_failed(str(outcome))
        else:
            note = (f"Generado dentro de «{outcome.full_text}» y recortado"
                    if outcome.cut_by_alignment else "Generado")
            dlg.on_generated(outcome.audio, outcome.sample_rate, note + ". Escúchalo antes de usarlo.")

    def apply_patch(self, cand: dict[str, Any], i0: int, i1: int) -> None:
        from engine.voice.patch import conform, context_window, integrate
        from engine.zenscript.model import JoinSetting, PauseMode
        from engine.zenscript.operations import replace

        s = self.session
        if s is None:
            return
        sr, ch = s.sample_rate, s.samples.shape[0]
        ids = [w for w in s.state.order[i0:i1] if not s.context.is_patch(w)]
        audio = conform(np.atleast_2d(cand["audio"]), int(cand["sr"]), ch, sr)
        if ids:
            ctx_audio = context_window(s.samples, sr, s.by_id[ids[0]].start, s.by_id[ids[-1]].end)
        else:
            ctx_audio = s.samples[:, : min(s.samples.shape[1], int(6 * sr))]
        integrated, rep = integrate(audio, ctx_audio, sr, kind=cand["kind"], room_tone=s.context.room_tone)
        profile_id = s.voice_profile_id if cand["kind"] == "generated" else None
        details = {"gain_db": round(rep.gain_db, 1), "tonal_match": rep.tonal_match, "room_added": rep.room_added,
                   "noise_added_db": rep.noise_added_db, "duration_s": round(rep.duration_s, 3),
                   "reused_from": cand.get("reuse_ids"), "replaces": ids,
                   "watermark": "Perth (Chatterbox)" if cand["kind"] == "generated" else None}
        wid = s.add_patch(integrated, cand["text"], kind=cand["kind"], synthetic=bool(cand["synthetic"]),
                          profile_id=profile_id, details=details)

        def _join(gap: float) -> JoinSetting:
            return JoinSetting(PauseMode.CUSTOM, round(gap, 3)) if gap > 0.02 else JoinSetting(PauseMode.CLOSE)

        before = s.context.gap_before(ids[0]) if ids else 0.0
        after = s.context.gap_after(ids[-1]) if ids else 0.0
        kind_label = {"recorded": "regrabada", "reused": "reutilizada", "generated": "generada"}[cand["kind"]]
        self._edit(f"Corrección {kind_label}", lambda st: replace(st, i0, i1, wid, _join(before), _join(after)))

    # ------------------------------------------------------------------ render y vista

    def _schedule_render(self) -> None:
        if not self._closing:
            self._render_timer.start()

    def shutdown(self) -> None:
        """Al cerrar la ventana: ningún render pendiente debe lanzarse con el pool ya cerrado."""
        self._closing = True
        self._render_timer.stop()

    def _render_now(self) -> None:
        if self.session is None or self._closing:
            return
        from engine.zenscript.render import render

        session = self.session
        state = session.state.copy()
        settings = EditSettings.from_dict(session.settings.to_dict())
        key = session._key()  # noqa: SLF001
        self.ctrl._sig_job_progress.emit(True, "Reconstruyendo el audio editado...", -1.0)  # noqa: SLF001
        self.ctrl.job_manager.submit(
            "zenscript_render",
            lambda ctx: (render(session.context, state, settings), key),
            group_key="zenscript_render",
            on_completed=lambda out: self._sig_rendered.emit(*out),
            on_failed=lambda exc: self._sig_failed.emit(str(exc)),
        )

    def _on_rendered(self, result: RenderResult, key: str) -> None:
        session = self.session
        if session is None or session._key() != key:  # noqa: SLF001
            return  # obsoleto: ya hubo otra edición
        session._cache = (key, result)  # noqa: SLF001
        self._result = result
        if not self._listening_original:
            self._load_into_app(result.samples, edited=True)
        self._refresh_view(None)
        removed = session.samples.shape[1] / session.sample_rate - result.samples.shape[1] / result.sample_rate
        sign = "−" if removed >= 0 else "+"
        self.ctrl._sig_job_progress.emit(  # noqa: SLF001
            False, f"Audio editado listo ({sign}{abs(removed):.1f} s)".replace(".", ","), 1.0)
        self._autosave()

    def _load_into_app(self, samples: np.ndarray, *, edited: bool) -> None:
        if not self._source:
            return
        meta = dict(self._source)
        if edited:
            name = str(meta.get("filename", "audio"))
            meta["filename"] = f"{Path(name).stem} (editado){Path(name).suffix}"
        sr = int(meta.get("sample_rate", 48000))
        meta["duration_s"] = samples.shape[1] / float(sr)
        self.ctrl._load_edited(samples, meta)  # noqa: SLF001

    def _compare(self, original: bool) -> None:
        if self.session is None:
            return
        self._listening_original = original
        if original:
            self._load_into_app(self.session.samples, edited=False)
        elif self._result is not None:
            self._load_into_app(self._result.samples, edited=True)
        self._refresh_view(None)

    def _tokens(self) -> list[Any]:
        from app.zen_script_tab import Token

        s = self.session
        assert s is not None
        order = s.state.order
        present = set(order)
        moved = s.moved_ids()
        warn_words = set()
        if self._result is not None:
            warn_words = {j.before_word for j in self._result.joins if j.warnings}
        deleted_after: dict[int | None, list[int]] = {}
        for w in s.words:
            if w.id in present:
                continue
            anchor = max((p for p in present if p < w.id), default=None)
            deleted_after.setdefault(anchor, []).append(w.id)
        tokens = [Token(d, None, s.text_of(d)) for d in deleted_after.get(None, [])]
        seen: set[int] = set()
        for pos, wid in enumerate(order):
            tokens.append(Token(wid, pos, s.text_of(wid), moved=wid in moved, fixed=wid in s.state.text_fixes,
                                warn=wid in warn_words, patch=s.patch_meta.get(wid, {}).get("kind")))
            if wid not in seen:
                seen.add(wid)
                tokens += [Token(d, None, s.text_of(d)) for d in deleted_after.get(wid, [])]
        return tokens

    def _refresh_view(self, message: str | None) -> None:
        s = self.session
        if s is None:
            return
        self.tab.set_tokens(self._tokens(), message or "")
        self.tab.set_history(s.history.can_undo(), s.history.can_redo())
        result = self._result
        if result is not None and not self._listening_original:
            x = np.abs(result.samples).max(axis=0) if result.samples.size else np.zeros(1)
            bins = 600
            step = max(1, x.shape[0] // bins)
            env = x[: step * (x.shape[0] // step)].reshape(-1, step).max(axis=1)
            env = (env / (env.max() + 1e-9)).tolist()
            dur = result.samples.shape[1] / result.sample_rate
            self.tab.timeline.set_data(env, dur, [(j.position_s, bool(j.warnings)) for j in result.joins])
            self.tab.set_warnings([(j.position_s, w) for j in result.joins for w in j.warnings])
        elif self._listening_original:
            self.tab.set_warnings([])
        deleted = len(s.deleted_ids())
        dur0 = s.samples.shape[1] / s.sample_rate
        dur1 = result.samples.shape[1] / result.sample_rate if result is not None else dur0
        self.tab.set_summary(
            f"{len(s.state.order)} palabras · {deleted} eliminadas · {len(s.state.text_fixes)} correcciones de texto · "
            f"{dur0:.1f} s → {dur1:.1f} s".replace(".", ",")
        )

    def _autosave(self) -> None:
        path = self._project_path()
        if path is None or self.session is None:
            return
        try:
            self.session.save(path)
        except OSError as exc:
            logger.warning("No se pudo guardar el proyecto Zen Script: %s", exc)

    def _export_text(self, kind: str) -> None:
        from engine.edit.transcript import Word, to_srt, to_text

        s = self.session
        if s is None:
            return
        if self._result is not None:
            words = [Word(s.text_of(w), a, b) for w, a, b in self._result.word_times]
        else:
            words = [Word(s.text_of(w.id), w.start, w.end) for w in s.words]
        stem = Path(str((self._source or {}).get("filename", "audio"))).stem
        suffix = ".srt" if kind == "srt" else ".txt"
        path, _ = QFileDialog.getSaveFileName(self.tab, "Exportar", str(Path.home() / "Desktop" / f"{stem}{suffix}"),
                                              "Subtítulos (*.srt)" if kind == "srt" else "Texto (*.txt)")
        if path:
            Path(path).write_text(to_srt(words) if kind == "srt" else to_text(words) + "\n", encoding="utf-8")
            self.tab.set_status(f"Exportado: {Path(path).name}")
