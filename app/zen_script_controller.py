"""Controlador de Zen Script: une la pestaña, el motor de edición y el reproductor de la app.

- La sesión (transcripción refinada + historial) se crea sobre el audio
  ORIGINAL; cada edición se vuelve a renderizar en segundo plano y el
  resultado se carga como audio de trabajo de la app (la restauración IA y
  los ambientes se aplican después, como a cualquier audio).
- Lo relacionado con la voz (perfil, cambiar lo dicho) está en ``app.voice_controller``.
- Los proyectos se guardan a mano (``app.project_controller``); el original se abre siempre limpio.
- Las correcciones propuestas están en ``app.corrections_controller``.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from core.exceptions import JobCancelledError
from core.i18n import decimal_mark, tr
from engine.zenscript import corrections as fixes
from engine.zenscript import disfluency
from engine.zenscript.model import EditMode, EditSettings, JoinSetting, PauseMode
from engine.zenscript.operations import (
    delete,
    duplicate,
    fix_text,
    join_at,
    move,
    remove_fillers,
    remove_slips,
    restore,
    set_pause,
    shorten_pauses,
    split_after,
)
from engine.zenscript.render import RenderResult
from engine.zenscript.session import ZenScriptSession, file_fingerprint

logger = logging.getLogger("zentralaudio.zenscript")

RENDER_DEBOUNCE_MS = 150


def _envelope(samples: np.ndarray, bins: int = 600) -> list[float]:
    """Picos normalizados para dibujar la onda."""
    if samples.size == 0:
        return []
    step = max(1, samples.shape[1] // bins)
    n = step * (samples.shape[1] // step)
    env = np.nan_to_num(np.abs(samples[:, :n]).max(axis=0), posinf=0.0).reshape(-1, step).max(axis=1)
    return (env / (env.max() + 1e-9)).tolist()


def prepare_patch(paths: Any, s: ZenScriptSession, order: list[int], i0: int, i1: int, cand: dict[str, Any], *,
                  cancel_token: Any = None) -> dict[str, Any]:
    """Audio listo para colocar en ``[i0, i1)``: cortes limpios a los dos lados, nivel, timbre y sala."""
    from engine.voice import edges as clean
    from engine.voice.patch import conform, context_window, integrate, trim_to_voice

    ctx, sr, ch = s.context, s.sample_rate, s.samples.shape[0]
    # Si se sustituye un fragmento ya cambiado, cuenta lo que se dijo de verdad ahí.
    base: list[int] = []
    for wid in order[i0:i1]:
        base += (s.patch_meta[wid]["details"].get("replaces") or []) if ctx.is_patch(wid) else [wid]
    full = [*order[:i0], *base, *order[i1:]]
    b1 = i0 + len(base)
    ids = cand.get("reuse_ids")
    if ids:
        source = clean.Source(cand["text"], ids[0], ids[-1])
    else:
        audio = conform(np.atleast_2d(cand["audio"]), int(cand["sr"]), ch, sr)
        source = clean.Source(cand["text"], audio=trim_to_voice(audio, sr, pre_s=0.02, post_s=0.05))
    fitted = clean.fit(paths, s, full, i0, b1, source, cancel_token=cancel_token)
    if base:
        around = context_window(s.samples, sr, s.by_id[base[0]].start, s.by_id[base[-1]].end)
    else:
        around = s.samples[:, : min(s.samples.shape[1], int(6 * sr))]
    audio, rep = integrate(fitted.audio, around, sr, kind=cand["kind"], room_tone=ctx.room_tone, trim=False)

    def join(gap: float) -> JoinSetting:
        return JoinSetting(PauseMode.CUSTOM, round(gap, 3)) if gap > 0.02 else JoinSetting(PauseMode.CLOSE)

    keep = JoinSetting(PauseMode.KEEP)
    before = ctx.gap_before(base[0]) if base else 0.0
    after = ctx.gap_after(base[-1]) if base else 0.0
    dirty = []
    if fitted.left_dirty:
        dirty.append(tr("«{0}»").format(s.text_of(full[i0 - 1])))
    if fitted.right_dirty:
        dirty.append(tr("«{0}»").format(s.text_of(full[b1])))
    details = {"gain_db": round(rep.gain_db, 1), "tonal_match": rep.tonal_match, "room_added": rep.room_added,
               "noise_added_db": rep.noise_added_db, "duration_s": round(audio.shape[1] / sr, 3),
               "reused_from": ids, "replaces": base,
               "watermark": "Perth (Chatterbox)" if cand["kind"] == "generated" else None}
    return {"audio": audio, "edges": fitted.edges, "span": fitted.span, "details": details, "dirty": tr(" y ").join(dirty),
            "joins": (keep if fitted.left_linked else join(before), keep if fitted.right_linked else join(after))}


class ZenScriptController(QObject):
    _sig_project_failed = Signal(str)
    _sig_patch = Signal(object)  # fragmento preparado (dict)
    _sig_session = Signal(object, str)  # (sesión, mensaje)
    _sig_resampled = Signal(object, object)  # (sesión anterior, la misma sobre el audio nuevo)
    _sig_rendered = Signal(object, str)  # (RenderResult, clave)
    _sig_failed = Signal(str)
    _sig_transcribing = Signal(str, float)  # fase y fracción
    _sig_transcribe_failed = Signal(str)
    _sig_cancelled = Signal()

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
        self._patching = 0  # cambios a medio colocar
        self._swapping = False
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(RENDER_DEBOUNCE_MS)
        self._render_timer.timeout.connect(self._render_now)
        self._sig_session.connect(self._on_session)
        self._sig_resampled.connect(self._on_source_swapped)
        self._sig_rendered.connect(self._on_rendered)
        self._sig_failed.connect(self._on_failed)
        self._sig_project_failed.connect(self._on_project_failed)
        self._sig_patch.connect(self._on_patch_ready)
        self._sig_transcribing.connect(self._on_transcribing)
        self._sig_transcribe_failed.connect(self._on_transcribe_failed)
        self._sig_cancelled.connect(self._on_transcribe_cancelled)
        self._transcribe_dialog: Any = None
        self._fresh = False  # lo que llega es una transcripción nueva, no un proyecto
        self._replace_dialog: Any = None
        self._profiles_dialog: Any = None
        self._after_render: list[Any] = []  # acciones que esperan al audio editado
        from app.voice_controller import VoiceController

        self.voice = VoiceController(self)
        from app.corrections_controller import CorrectionsController

        self.corrections = CorrectionsController(self)
        self._connect_tab()
        self.refresh_engine_status()

    # ------------------------------------------------------------------ conexión

    def _connect_tab(self) -> None:
        t = self.tab
        t.transcribe_requested.connect(self.transcribe)
        t.seek_requested.connect(lambda s: self.ctrl.seek(max(0.0, s)))
        t.seek_word_requested.connect(self._seek_word)
        t.delete_requested.connect(lambda a, b: self._edit(tr("Eliminar"), lambda st: delete(st, a, b)))
        t.restore_requested.connect(lambda ids: self._edit(tr("Recuperar"), lambda st: restore(st, ids)))
        t.fix_text_requested.connect(lambda wid, text: self._edit(tr("Corregir texto"), lambda st: fix_text(st, wid, text),
                                                                  audio_changes=False))
        t.pause_requested.connect(self._pause)
        t.cut_block_requested.connect(self._cut_block)
        t.paste_block_requested.connect(self._paste_block)
        t.duplicate_requested.connect(lambda a, b: self._edit(tr("Duplicar"), lambda st: duplicate(st, a, b, b)))
        t.split_requested.connect(lambda p: self._edit(tr("Dividir"), lambda st: split_after(st, p)))
        t.join_requested.connect(lambda p: self._edit(tr("Unir"), lambda st: join_at(st, p)))
        t.fillers_requested.connect(self._remove_fillers)
        t.slips_requested.connect(self._remove_slips)
        t.shorten_requested.connect(self._shorten)
        t.undo_requested.connect(self.undo)
        t.redo_requested.connect(self.redo)
        t.compare_toggled.connect(self._compare)
        t.settings_changed.connect(self._settings_changed)
        t.snapshot_requested.connect(self._snapshot)
        t.versions_requested.connect(self._go_to_version)
        t.export_text_requested.connect(self._export_text)
        t.voice_profiles_requested.connect(lambda: self.open_voice_profiles())
        t.create_profile_requested.connect(self.voice.create_profile)
        t.profile_sample_requested.connect(self.voice.play_sample)
        t.voice_cancel_requested.connect(self.voice.cancel)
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
        self._after_render.clear()
        self.voice.reset()
        self._clipboard = None
        self._listening_original = False
        self.tab.set_compare(False)
        self._source = dict(meta)
        self._source_samples = samples
        self.tab.set_audio_available(True)
        self.tab.set_history(False, False)
        self.tab.set_clipboard(False)
        self.refresh_engine_status()

    def busy_reason(self) -> str | None:
        """Por qué no se puede cambiar ahora el audio de partida (``None``: se puede)."""
        if self.transcribing:
            return tr("Espera a que termine la transcripción")
        if self.voice.busy or self._patching:
            return tr("Espera a que termine el cambio de voz")
        return tr("Espera un momento") if self._swapping else None

    def set_source_samples(self, samples: np.ndarray) -> None:
        """La misma grabación en estéreo o en mono (la media o un canal): las ediciones se conservan y se rehacen sobre ella."""
        if self._source is None:
            return
        self._source_samples = samples
        self._source["channels"] = int(samples.shape[0])
        session = self.session
        if session is None:
            return
        self._swapping = True
        mono_source = self.ctrl.mono_source or "mix"
        self.ctrl._sig_job_progress.emit(True, tr("Rehaciendo las ediciones..."), -1.0)  # noqa: SLF001
        self.ctrl.job_manager.submit(
            "zenscript_source", lambda ctx: session.with_samples(samples, mono_source), group_key="zenscript_source",
            on_completed=lambda new: self._sig_resampled.emit(session, new),
            on_failed=lambda exc: self._sig_resampled.emit(session, exc),
            on_cancelled=lambda: self._sig_resampled.emit(session, None),
        )

    def _on_source_swapped(self, old: ZenScriptSession, new: Any) -> None:
        self._swapping = False
        if self.session is not old or self._closing:
            return  # mientras tanto se ha cargado otra cosa
        if not isinstance(new, ZenScriptSession):
            logger.error("No se pudieron rehacer las ediciones: %s", new)
            self._source_samples = old.samples
            if self._source is not None:
                self._source["channels"] = int(old.samples.shape[0])
            self.ctrl.revert_mono_input()
            return
        if len(new.patch_meta) != len(old.patch_meta):  # se ha añadido un fragmento justo mientras tanto
            self.set_source_samples(new.samples)
            return
        new.adopt(old)
        self.session = new
        self._result = None
        self.voice.reset()  # las versiones ya generadas eran para el audio anterior
        self.voice.refresh_profile()
        edited = new.state.order != [w.id for w in new.words] or new.history.can_undo()
        if edited:
            self._schedule_render()
        if not edited or self._listening_original:
            self._load_into_app(new.samples, edited=False)
        self._refresh_view(None)
        if self.ctrl.project is not None:
            self.ctrl.project.on_edited()

    def export_comment(self) -> str | None:
        """Aviso para los metadatos si lo que suena lleva voz generada con IA."""
        s = self.session
        if s is None or self._listening_original:
            return None
        words = [s.text_of(w) for w in s.state.order if s.is_synthetic(w)]
        if not words:
            return None
        return tr("Contiene {0} fragmento(s) de voz generados con IA (ZenTralAudio).").format(len(words))

    def is_source(self, samples: np.ndarray) -> bool:
        """¿Es ``samples`` el audio original sobre el que se está editando?"""
        return self._source_samples is samples

    def on_cleared(self) -> None:
        self.session = None
        self._after_render.clear()
        self.voice.reset()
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
        if position < len(self.session.state.order):
            self.voice.show_change(self.session.state.order[position])
        if self._listening_original or self._result is None:
            wid = self.session.state.order[position]
            self.ctrl.seek(max(0.0, self.session.by_id[wid].start - 0.05))
        elif position < len(self._result.word_times):
            self.ctrl.seek(max(0.0, self._result.word_times[position][1] - 0.05))

    # ------------------------------------------------------------------ transcripción y proyecto

    def open_project(self, project: Any) -> None:
        """Recupera las ediciones de un proyecto sobre el audio original ya cargado."""
        source, samples = self._source, self._source_samples
        if not source or samples is None:
            return
        sr = int(source.get("sample_rate", 48000))
        mono_source = self.ctrl.mono_source or "mix"
        self.tab.set_busy(tr("Abriendo el proyecto «{0}»…").format(project.name))

        def _job(ctx: Any) -> tuple[Any, str]:
            session = project.load_session(samples, sr, mono_source)
            msg = tr("Proyecto «{0}» abierto: puedes seguir editando.").format(project.name)
            if project.sha256 and file_fingerprint(Path(source["path"])) != project.sha256:
                msg += tr(" Ojo: el audio no es exactamente el mismo archivo con el que se guardó.")
            if session.recovered:
                words = tr("», «").join(session.recovered)
                msg += tr(" El audio de «{0}» estaba dañado y ha vuelto a lo que se dijo: cámbialo otra vez.").format(words)
            return session, msg

        self.ctrl.job_manager.submit(
            "zenscript_open", _job, group_key="zenscript_open", on_completed=lambda out: self._sig_session.emit(*out),
            on_failed=lambda exc: self._sig_project_failed.emit(str(exc)))

    def _on_project_failed(self, message: str) -> None:
        self.tab.set_audio_available(True)
        self.tab.set_status(message)
        if self.ctrl.project is not None:
            self.ctrl.project.on_project_session(message)

    def transcribe(self, language: str | None) -> None:
        from models.transcriber import transcribe

        source, samples = self._source, self._source_samples
        if not source or samples is None:
            return
        sr = int(source.get("sample_rate", 48000))
        if self.transcribing:
            return
        s = self.session
        if s is not None and s.history.can_undo() and not self._confirm_again(s):
            return
        from app.dialogs.transcribe_dialog import TranscribeDialog

        self._fresh = True
        self.ctrl.pause()  # mientras dura no se puede tocar nada, tampoco el reproductor
        self.tab.set_busy(tr("Transcribiendo en tu Mac..."))
        progress = self._sig_transcribing
        dlg = TranscribeDialog(str(source.get("filename") or Path(str(source["path"])).name), samples.shape[1] / sr,
                               self.tab.window(), literal=self._literal(language))
        self._transcribe_dialog = dlg

        def _job(ctx: Any) -> tuple[ZenScriptSession, str]:
            from engine.audio_types import AudioBuffer

            raw, info = transcribe(AudioBuffer(samples=samples, sample_rate=sr), self.ctrl.paths, language=language,
                                   cancel_token=ctx.token,
                                   progress_cb=lambda f: progress.emit("transcribe", f))
            lang = info.get("language")
            aligned, note = info.get("aligned"), ""
            from models.aligner import align_words
            from models.aligner import availability as aligner_availability

            ok, detail = aligner_availability(self.ctrl.paths, lang)
            if aligned is not None:
                pass  # la transcripción literal ya sale alineada
            elif ok:
                progress.emit("align", 0.0)
                try:
                    aligned = align_words(
                        AudioBuffer(samples=samples, sample_rate=sr), raw, self.ctrl.paths, lang,
                        cancel_token=ctx.token,
                        progress_cb=lambda f: progress.emit("align", f),
                    )
                    note = tr(" Alineación fonética: {0}/{1} palabras.").format(sum(a is not None for a in aligned), len(aligned))
                except JobCancelledError:
                    raise
                except Exception as exc:  # la edición sigue funcionando con los tiempos refinados por señal
                    logger.warning("Alineación fonética no disponible: %s", exc)
                    note = tr(" (sin alineación fonética: se usan los límites ajustados por la señal)")
            else:
                note = tr(" ({0} Se usan los límites ajustados por la señal.)").format(detail)
            progress.emit("finish", 0.0)
            try:
                fp = file_fingerprint(Path(source["path"]))
            except OSError:
                fp = None
            session = ZenScriptSession.from_transcription(samples, sr, raw, aligned=aligned, language=lang,
                                                          source_path=str(source["path"]), fingerprint=fp)
            return session, tr("{0} palabras listas para editar.{1}").format(len(session.words), note)

        handle = self.ctrl.job_manager.submit(
            "zenscript_transcribe", _job, group_key="zenscript_transcribe",
            on_completed=lambda out: self._sig_session.emit(*out),
            on_failed=lambda exc: self._sig_transcribe_failed.emit(str(exc)),
            on_cancelled=self._sig_cancelled.emit,
        )
        dlg.cancel_requested.connect(handle.cancel)
        dlg.show()

    def _confirm_again(self, s: ZenScriptSession) -> bool:
        box = QMessageBox(self.tab.window())
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Volver a transcribir"))
        box.setText(tr("Este audio ya está transcrito y editado."))
        box.setInformativeText(tr("Al volver a transcribir se pierden las ediciones del texto y del audio. Si quieres "
                               "conservarlas, guarda antes el proyecto."))
        again = box.addButton(tr("Volver a transcribir"), QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(tr("Cancelar"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is again

    def _literal(self, language: str | None) -> bool:
        from models.transcriber import literal_languages

        languages = literal_languages(self.ctrl.paths)
        return bool(languages) and (language is None or language in languages)

    @property
    def transcribing(self) -> bool:
        """Se está transcribiendo: la aplicación está bloqueada."""
        return self._transcribe_dialog is not None

    def _on_transcribing(self, stage: str, fraction: float) -> None:
        if self._transcribe_dialog is not None:
            self._transcribe_dialog.set_progress(stage, fraction)

    def _close_transcribing(self) -> None:
        dlg, self._transcribe_dialog = self._transcribe_dialog, None
        if dlg is None:
            self._fresh = False
        else:
            dlg.finish()

    def _on_transcribe_cancelled(self) -> None:
        self._close_transcribing()
        self._fresh = False
        if self._closing:
            return
        message = tr("Transcripción cancelada.")
        self.voice.on_session_failed(message)
        self.tab.set_audio_available(self._source is not None)
        self.tab.set_status(message)

    def _on_session(self, session: ZenScriptSession, message: str) -> None:
        self._close_transcribing()
        if self._source_samples is None or session.samples is not self._source_samples:
            return  # llegó tarde: ya hay otro audio cargado
        if self.session is not None and self.session is not session:
            # Otra transcripción del mismo audio: nada de la anterior (resultado, cola de voz, bloque cortado) vale.
            self._result = None
            self._after_render.clear()
            self._clipboard = None
            self.tab.set_clipboard(False)
            if not self.voice.waiting_transcription:
                self.voice.reset()
            edited, self._listening_original = not self._listening_original, False
            self.tab.set_compare(False)
            if edited and self.ctrl.source_is_edited():
                self._load_into_app(session.samples, edited=False)  # vuelve a sonar la grabación
        self.session = session
        self.tab.set_language_fillers(session.language)
        self.tab.apply_settings(session.settings.to_dict())
        self._refresh_view(message)
        self.ctrl._sig_job_progress.emit(False, message, 1.0)  # noqa: SLF001
        if session.state.order != [w.id for w in session.words] or session.history.can_undo():
            self._schedule_render()  # proyecto recuperado con ediciones: se vuelve a generar el audio
        if self.ctrl.project is not None:
            self.ctrl.project.on_session()
        fresh, self._fresh = self._fresh, False
        self.voice.on_session_ready(fresh)

    def _on_transcribe_failed(self, message: str) -> None:
        self._close_transcribing()
        self._fresh = False
        self._on_failed(message)

    def _on_failed(self, message: str) -> None:
        self.voice.on_session_failed(message)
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
                and new_state.text_fixes == self.session.state.text_fixes and new_state.splits == self.session.state.splits \
                and new_state.corrections == self.session.state.corrections:
            return
        if not new_state.order:
            self.tab.set_status(tr("No se puede borrar todo el audio."))
            return
        self.session.apply(label, new_state)
        self._refresh_view(tr("{0}: hecho.").format(label))
        if audio_changes:
            self._schedule_render()
        else:
            self._autosave()

    def _pause(self, position: int, mode: str, seconds: Any) -> None:
        setting = JoinSetting(PauseMode(mode), float(seconds) if seconds is not None else None)
        self._edit(tr("Pausa"), lambda st: set_pause(st, position, setting))

    def _cut_block(self, a: int, b: int) -> None:
        if self.session is None:
            return
        self._clipboard = (a, b)
        self.tab.set_clipboard(True)
        words = " ".join(self.session.text_of(w) for w in self.session.state.order[a:b])
        self.tab.set_status(tr("Bloque marcado para mover: «{0}». Selecciona el destino y elige «Pegar aquí» (⌘V).").format(words[:60]))

    def _paste_block(self, dest: int) -> None:
        if self._clipboard is None:
            return
        a, b = self._clipboard
        self._clipboard = None
        self.tab.set_clipboard(False)
        self._edit(tr("Mover"), lambda st: move(st, a, b, dest))

    def _remove_fillers(self, fillers: list[str]) -> None:
        if self.session is None:
            return
        new_state, n = remove_fillers(self.session.state, self.session.by_id, fillers, self.session.language)
        if n:
            self._edit(tr("Quitar {0} muletilla(s)").format(n), lambda st: new_state)
        else:
            self.tab.set_status(tr("No hay muletillas en el texto."))

    def _remove_slips(self) -> None:
        if self.session is None:
            return
        new_state, n = remove_slips(self.session.state, self.session.by_id, self.session.language)
        if n:
            self._edit(tr("Quitar {0} palabra(s) repetida(s) o a medias").format(n), lambda st: new_state)
        else:
            self.tab.set_status(tr("No hay repeticiones ni atascos en el texto."))

    def _shorten(self, max_s: float, keep_s: float) -> None:
        if self.session is None:
            return
        new_state, n = shorten_pauses(self.session.state, self.session.by_id, max_s, keep_s)
        if n:
            self._edit(tr("Acortar {0} silencio(s)").format(n), lambda st: new_state)
        else:
            self.tab.set_status(tr("No hay silencios más largos que el límite."))

    def undo(self) -> None:
        if self.session and (label := self.session.history.undo()):
            self._refresh_view(tr("Deshecho: {0}").format(label))
            self._schedule_render()

    def redo(self) -> None:
        if self.session and (label := self.session.history.redo()):
            self._refresh_view(tr("Rehecho: {0}").format(label))
            self._schedule_render()

    def _settings_changed(self, values: dict[str, Any]) -> None:
        if self.session is None:
            return
        values = dict(values)
        values["mode"] = EditMode(values.get("mode", "natural"))
        base = self.session.settings.to_dict()
        base.update({k: (v.value if isinstance(v, EditMode) else v) for k, v in values.items()})
        changed = self.session.settings.to_dict() != EditSettings.from_dict(base).to_dict()
        self.session.settings = EditSettings.from_dict(base)
        if not changed:  # p. ej. solo la lista de muletillas: cambian las marcas, no el audio
            self._refresh_view(None)
            return
        self._schedule_render()

    def _snapshot(self, name: str) -> None:
        if self.session:
            self.session.history.snapshot(name)
            self._autosave()
            self.tab.set_status(tr("Versión «{0}» guardada.").format(name))

    def _go_to_version(self) -> None:
        """Vuelve a una versión guardada (es una edición más: se puede deshacer)."""
        s = self.session
        if s is None:
            return
        names = list(s.history.snapshots)
        if not names:
            self.tab.set_status(tr("No hay versiones guardadas: Editar > Guardar versión…"))
            return
        name, ok = QInputDialog.getItem(self.tab, tr("Volver a una versión"), tr("Versión:"), names, len(names) - 1, False)
        if ok and name in s.history.snapshots:
            self._edit(tr("Versión «{0}»").format(name), lambda _st: s.history.snapshots[name].copy())

    # ------------------------------------------------------------------ perfiles de voz

    def open_voice_profiles(self, select: str | None = None) -> None:
        from app.dialogs.voice_profiles_dialog import VoiceProfilesDialog

        dlg = VoiceProfilesDialog(
            self.voice.store(),
            current_id=(self.session.voice_profile_id if self.session else None) or select,
            create_from_current=self.voice.start_profile if self._source else None,
            create_from_files=self._create_profile_from_files,
            parent=self.tab.window(),
        )
        dlg.profile_selected.connect(self._use_profile)
        self._profiles_dialog = dlg
        dlg.exec()
        self._profiles_dialog = None

    def _use_profile(self, profile_id: Any) -> None:
        if self.session is None:
            self.tab.set_status(tr("Transcribe primero un audio para asociarle un perfil de voz."))
            return
        self.session.voice_profile_id = profile_id
        self.voice.refresh_profile()
        self._autosave()

    def _create_profile_from_files(self, files: list[str], values: dict[str, Any]) -> None:
        self.voice.start_profile_from_files(files, values)

    # ------------------------------------------------------------------ cambiar lo dicho

    def _play_clip(self, audio: np.ndarray, sr: int) -> None:
        import sounddevice as sd

        self.ctrl.stop()
        try:
            sd.play(np.asarray(audio, dtype=np.float32), sr)
        except Exception as exc:
            self.tab.set_status(tr("No se pudo reproducir la vista previa: {0}").format(exc))

    def up_to_date(self) -> bool:
        """¿El audio editado ya lleva la última edición?"""
        return (self._result is not None and not self._render_timer.isActive() and self.session is not None
                and self.session._cache is not None and self.session._cache[0] == self.session.audio_key())  # noqa: SLF001

    def when_rendered(self, action: Any) -> None:
        """Ejecuta ``action`` cuando el audio editado esté al día (ya, si lo está)."""
        if self.up_to_date():
            action()
        else:
            self._after_render.append(action)

    def open_replace(self, i0: int, i1: int, method: str = "voice") -> None:
        """Doble clic en el texto: qué debería decir y cómo conseguirlo."""
        from app.dialogs.replace_dialog import ReplaceDialog

        s = self.session
        if s is None:
            return
        ids = s.state.order[i0:i1]
        original = " ".join(s.text_of(w) for w in ids)
        patched = [w for w in ids if s.context.is_patch(w)]
        spoken = None
        if patched:
            words = []
            for w in ids:
                base = s.patch_meta[w]["details"].get("replaces") or [] if s.context.is_patch(w) else [w]
                words += [s.by_id[x].text for x in base if x in s.by_id]
            spoken = " ".join(words) or tr("(nada: se añadió)")
        profile = self.voice.profile()
        dlg = ReplaceDialog(original_text=original, language=s.language,
                            profile_name=profile.name if profile else None,
                            profile_detail=profile.summary if profile else "",
                            generation_status=self.voice.availability(), play=self._play_clip,
                            can_restore=bool(patched), spoken_text=spoken, parent=self.tab.window())
        dlg.set_method(method)
        dlg.search_requested.connect(lambda text: self._search_reuse(dlg, text, i0, i1))
        dlg.accepted_patch.connect(lambda cand: self.apply_patch(cand, i0, i1))
        dlg.replace_requested.connect(lambda text: self.voice.request_change(i0, i1, text))
        dlg.text_only_requested.connect(lambda text: self._fix_texts(i0, i1, text))
        dlg.restore_requested.connect(lambda: self.voice.restore(i0, i1))
        dlg.create_profile_requested.connect(lambda text: self._profile_then_change(i0, i1, text))
        dlg.change_profile_requested.connect(lambda: self._change_profile_from(dlg))
        self._replace_dialog = dlg
        if method == "voice":
            self.voice.warm()
        dlg.exec()
        self._replace_dialog = None

    def _profile_then_change(self, i0: int, i1: int, text: str) -> None:
        self.voice.request_change(i0, i1, text)  # queda en espera hasta que haya perfil
        s = self.session
        ids = [w for w in s.state.order[i0:i1] if not s.context.is_patch(w)] if s else []
        hint = (s.by_id[ids[0]].start, s.by_id[ids[-1]].end) if s and ids else None
        self.voice.create_profile(hint)

    def _change_profile_from(self, dlg: Any) -> None:
        self.open_voice_profiles()
        profile = self.voice.profile()
        dlg.set_profile(profile.name if profile else None, profile.summary if profile else "")

    def _fix_texts(self, i0: int, i1: int, text: str) -> None:
        """Corrige solo la transcripción: reparte el texto nuevo entre las palabras seleccionadas."""
        from engine.voice.textdiff import distribute

        s = self.session
        if s is None:
            return
        ids = list(s.state.order[i0:i1])
        pieces = distribute([s.text_of(w) for w in ids], text)
        state = s.state
        for wid, piece in zip(ids, pieces, strict=True):
            if piece != s.text_of(wid):
                state = fix_text(state, wid, piece)
        self._edit(tr("Corregir texto"), lambda _st: state, audio_changes=False)

    def _search_reuse(self, dlg: Any, text: str, i0: int, i1: int) -> None:
        from engine.voice.edges import preview
        from engine.voice.patch import find_reuse_options
        from engine.zenscript.render import _active_level_db

        s = self.session
        if s is None:
            return
        order = s.state.order
        ids = [w for w in order[i0:i1] if not s.context.is_patch(w)]
        t0 = s.by_id[ids[0]].start if ids else 0.0
        t1 = s.by_id[ids[-1]].end if ids else 0.0
        level = _active_level_db(s.context.features, max(0.0, t0 - 2.0), t1 + 2.0) if ids else None
        final = s.text_of(order[i1 - 1]).strip().endswith((".", "?", "!"))
        items = []
        for o in find_reuse_options(s, order, i0, i1, text, sentence_final=final, level_db=level):
            c = o.candidate
            reasons = list(c.reasons)
            if o.with_words:
                reasons.insert(0, tr("con «{0}», que iba enganchada").format(o.with_words[0]) if len(o.with_words) == 1
                               else tr("con «{0}»").format(tr("» y «").join(o.with_words)))
            items.append({"label": tr("«{0}» a los {1:.1f} s").format(o.text, c.start).replace(".", decimal_mark()), "reasons": reasons,
                          "audio": preview(s, c.word_ids[0], c.word_ids[-1]), "sr": s.sample_rate, "ids": list(c.word_ids),
                          "i0": o.i0, "i1": o.i1, "full_text": o.text if o.with_words else None})
        dlg.set_reuse_candidates(items)

    def apply_patch(self, cand: dict[str, Any], i0: int, i1: int) -> None:
        """Integra en segundo plano un audio reutilizado o regrabado en ``[i0, i1)`` y lo coloca."""
        s = self.session
        if s is None:
            return
        i0, i1 = int(cand.get("i0", i0)), int(cand.get("i1", i1))
        units = tuple(s.state.order[i0:i1])
        order = list(s.state.order)
        paths = self.ctrl.paths
        self.tab.set_status(tr("Ajustando los cortes para que no quede resto de la palabra anterior…"))
        self._patching += 1
        self.ctrl.job_manager.submit(
            "zenscript_patch",
            lambda ctx: prepare_patch(paths, s, order, i0, i1, cand, cancel_token=ctx.token),
            group_key="zenscript_patch", replace_group=False,
            on_completed=lambda out: self._sig_patch.emit(dict(out, session=s, units=units, cand=cand)),
            on_failed=lambda exc: self._sig_patch.emit({"error": str(exc)}),
            on_cancelled=lambda: self._sig_patch.emit({}),
        )

    def _on_patch_ready(self, out: dict[str, Any]) -> None:
        from engine.zenscript.operations import replace

        self._patching -= 1
        if "audio" not in out:
            if "error" in out:
                self._on_failed(out["error"])
            return
        s, cand, units = self.session, out["cand"], out["units"]
        if s is None or out["session"] is not s:
            return
        order = list(s.state.order)
        i0 = order.index(units[0]) if units and units[0] in order else -1
        if i0 < 0 or tuple(order[i0 : i0 + len(units)]) != units:
            self.tab.set_status(tr("El cambio ya no tiene sitio: esas palabras se han editado mientras tanto."))
            return
        wid = s.add_patch(out["audio"], cand["text"], kind=cand["kind"], synthetic=bool(cand["synthetic"]),
                          profile_id=s.voice_profile_id if cand["kind"] == "generated" else None,
                          details=out["details"], edges=out["edges"], span=out["span"])
        kind_label = {"recorded": "regrabada", "reused": "reutilizada", "generated": "generada"}[cand["kind"]]
        left, right = out["joins"]
        self._edit(tr("Corrección {0}").format(kind_label), lambda st: replace(st, i0, i0 + len(units), wid, left, right))
        if out["dirty"]:
            self.tab.set_status(tr("Hecho, pero {0} se dijo enganchada y puede notarse: con el perfil de voz se rehacen las dos "
                                   "palabras y queda más limpio.").format(out['dirty']))

    # ------------------------------------------------------------------ render y vista

    def _schedule_render(self) -> None:
        if not self._closing:
            self._render_timer.start()

    def shutdown(self) -> None:
        """Al cerrar la ventana: ningún render pendiente debe lanzarse con el pool ya cerrado."""
        self._closing = True
        self._close_transcribing()
        self._render_timer.stop()
        self.voice.shutdown()

    def _render_now(self) -> None:
        if self.session is None or self._closing:
            return
        from engine.zenscript.render import render

        session = self.session
        state = session.state.copy()
        settings = EditSettings.from_dict(session.settings.to_dict())
        key = session.audio_key()
        self.ctrl._sig_job_progress.emit(True, tr("Reconstruyendo el audio editado..."), -1.0)  # noqa: SLF001
        self.ctrl.job_manager.submit(
            "zenscript_render",
            lambda ctx: (render(session.context, state, settings), key),
            group_key="zenscript_render",
            on_completed=lambda out: self._sig_rendered.emit(*out),
            on_failed=lambda exc: self._sig_failed.emit(str(exc)),
        )

    def _on_rendered(self, result: RenderResult, key: str) -> None:
        session = self.session
        if session is None or session.audio_key() != key or result.samples.shape[0] != session.samples.shape[0]:  # noqa: SLF001
            return  # obsoleto: ya hubo otra edición
        session._cache = (key, result)  # noqa: SLF001
        self._result = result
        waiting, self._after_render = self._after_render, []
        if not self._listening_original:
            self._load_into_app(result.samples, edited=True)
        self._refresh_view(None)
        removed = session.samples.shape[1] / session.sample_rate - result.samples.shape[1] / result.sample_rate
        sign = "−" if removed >= 0 else "+"
        self.ctrl._sig_job_progress.emit(  # noqa: SLF001
            False, tr("Audio editado listo ({0}{1:.1f} s)").format(sign, abs(removed)).replace(".", decimal_mark()), 1.0)
        self._autosave()
        for action in waiting:
            action()

    def _load_into_app(self, samples: np.ndarray, *, edited: bool) -> None:
        if not self._source:
            return
        meta = dict(self._source)
        if edited:
            name = str(meta.get("filename", "audio"))
            meta["filename"] = tr("{0} (editado)").format(Path(name).stem) + Path(name).suffix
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
        pending = self.voice.pending_ids()
        spoken = disfluency.said(order, s.by_id, s.text_of)
        marks = disfluency.find(spoken, s.language, self.tab.filler_list())
        self.tab.set_marks(disfluency.count(marks, spoken))
        replaced = {w for meta in s.patch_meta.values() if meta["id"] in present
                    for w in (meta["details"].get("replaces") or [])}
        deleted_after: dict[int | None, list[int]] = {}
        for w in s.words:
            if w.id in present or w.id in replaced:  # lo sustituido no está «eliminado»
                continue
            anchor = max((p for p in present if p < w.id), default=None)
            deleted_after.setdefault(anchor, []).append(w.id)
        tokens = [Token(d, None, s.text_of(d)) for d in deleted_after.get(None, [])]
        seen: set[int] = set()
        fix: dict[int, tuple[int, fixes.Placed]] = {}  # posición → corrección que la cambia
        added: dict[int, list[Token]] = {}  # posición tras la que va el texto nuevo (−1: al principio)
        for k, p in enumerate(fixes.placed(s.state)):
            fix.update(dict.fromkeys(range(p.start, p.end), (k, p)))
            if p.correction.text:
                added.setdefault(p.end - 1, []).append(
                    Token(-1, None, p.correction.text, fix="new", correction=k, reason=fixes.REASONS.get(p.correction.kind, "")))
        tokens += added.get(-1, [])
        for pos, wid in enumerate(order):
            k, p = fix.get(pos, (-1, None))
            tokens.append(Token(wid, pos, disfluency.shown_text(spoken, pos), moved=wid in moved, fixed=wid in s.state.text_fixes,
                                warn=wid in warn_words, patch=s.patch_meta.get(wid, {}).get("kind"),
                                pending=wid in pending, mark=marks.get(pos), correction=k,
                                fix=None if p is None else "change" if p.correction.text else "drop",
                                reason="" if p is None else fixes.REASONS.get(p.correction.kind, "")))
            if wid not in seen:
                seen.add(wid)
                tokens += [Token(d, None, s.text_of(d)) for d in deleted_after.get(wid, [])]
            tokens += added.get(pos, [])
        return tokens

    def refresh_look(self, translate=None) -> None:  # noqa: ANN001
        """Vuelve a pintar el editor con otro tema o, con ``translate``, en otro idioma."""
        if translate is not None:
            self.tab.refresh_language(translate)
            if self._result is not None:
                self._result.joins = [replace(j, warnings=tuple(translate(w) for w in j.warnings))
                                      for j in self._result.joins]
        self._refresh_view(None)

    def _refresh_view(self, message: str | None) -> None:
        s = self.session
        if s is None:
            return
        self.tab.set_tokens(self._tokens(), message or "")
        self.tab.set_corrections(*fixes.counts(s.state))
        self.tab.set_history(s.history.can_undo(), s.history.can_redo())
        result = self._result
        if result is not None and not self._listening_original:
            self.tab.timeline.set_data(_envelope(result.samples), result.samples.shape[1] / result.sample_rate,
                                       [(j.position_s, bool(j.warnings)) for j in result.joins])
            self.tab.set_warnings([(j.position_s, w) for j in result.joins for w in j.warnings])
        elif result is None:  # todavía sin ediciones: la onda es la de la grabación
            self.tab.timeline.set_data(_envelope(s.samples), s.samples.shape[1] / s.sample_rate, [])
        elif self._listening_original:
            self.tab.set_warnings([])
        present = set(s.state.order)
        replaced = {w for m in s.patch_meta.values() if m["id"] in present
                    for w in (m["details"].get("replaces") or [])}
        changed = sum(1 for w in present if s.context.is_patch(w))
        deleted = len([w for w in s.deleted_ids() if w not in replaced])
        dur0 = s.samples.shape[1] / s.sample_rate
        dur1 = result.samples.shape[1] / result.sample_rate if result is not None else dur0
        self.tab.set_summary(
            tr("{0} palabras · {1} eliminadas · {2} cambios de voz · {3} correcciones de texto · {4:.1f} s "
               "→ {5:.1f} s").format(len(s.state.order), deleted, changed, len(s.state.text_fixes), dur0, dur1).replace(".", decimal_mark())
        )

    def _autosave(self) -> None:
        """Copia de seguridad por si el programa se cierra de golpe (los proyectos se guardan a mano)."""
        if self.session is not None and self.ctrl.project is not None:
            self.ctrl.project.on_edited()

    def _export_text(self, kind: str) -> None:
        from engine.edit.transcript import Word, to_srt, to_text

        s = self.session
        if s is None:
            return
        if self._result is not None:
            spoken = disfluency.said([w for w, _a, _b in self._result.word_times], s.by_id, s.text_of)
            words = [Word(disfluency.shown_text(spoken, k), a, b)
                     for k, (_w, a, b) in enumerate(self._result.word_times)]
        else:
            words = [Word(s.text_of(w.id), w.start, w.end) for w in s.words]
        stem = Path(str((self._source or {}).get("filename", "audio"))).stem
        suffix = ".srt" if kind == "srt" else ".txt"
        path, _ = QFileDialog.getSaveFileName(self.tab, tr("Exportar"), str(Path.home() / "Desktop" / f"{stem}{suffix}"),
                                              tr("Subtítulos (*.srt)") if kind == "srt" else tr("Texto (*.txt)"))
        if path:
            Path(path).write_text(to_srt(words) if kind == "srt" else to_text(words) + "\n", encoding="utf-8")
            self.tab.set_status(tr("Exportado: {0}").format(Path(path).name))
