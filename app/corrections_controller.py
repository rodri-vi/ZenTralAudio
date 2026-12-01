"""Corregir el texto y, después, arreglar el audio para que diga lo corregido.

1. «Corregir texto»: el corrector local propone cambios (y lo que sobra: repeticiones, atascos y muletillas). No
   se toca el audio; cada propuesta se puede cambiar o descartar, y se pueden añadir otras a mano.
2. «Arreglar el audio»: lo que sobra se elimina y lo que cambia se vuelve a decir con el perfil de voz. Cada
   arreglo queda como una edición normal: se escucha, se prueba otra versión, se deshace o se vuelve a lo dicho.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QInputDialog

from core.exceptions import JobCancelledError
from engine.zenscript import corrections as fixes
from engine.zenscript import disfluency
from engine.zenscript.model import Correction

logger = logging.getLogger("zentralaudio.corrections")


class CorrectionsController(QObject):
    _sig_done = Signal(object)  # dict o Exception

    def __init__(self, zen: Any) -> None:
        super().__init__(zen)
        self.zen = zen
        self.ctrl = zen.ctrl
        self.tab = zen.tab
        self._sig_done.connect(self._on_done)
        t = self.tab
        t.correct_requested.connect(self.correct)
        t.fix_audio_requested.connect(lambda: self.fix_audio())
        t.discard_corrections_requested.connect(self.discard_all)
        t.correction_requested.connect(self._on_one)
        t.propose_requested.connect(self.propose)

    @property
    def session(self) -> Any:
        return self.zen.session

    def placed(self) -> list[fixes.Placed]:
        return fixes.placed(self.session.state) if self.session is not None else []

    # ------------------------------------------------------------------ 1. el texto

    def correct(self) -> None:
        """Propone correcciones de todo el texto o, si hay varias palabras seleccionadas, solo de ellas."""
        from models import grammar

        s = self.session
        if s is None:
            return
        if self.zen.voice.busy:
            self.tab.set_voice_message("Espera a que termine lo que se está haciendo con la voz.")
            return
        language = s.language if s.language in grammar.LANGUAGES else "es"
        ok, detail = grammar.availability(self.ctrl.paths, s.language)
        order = list(s.state.order)
        words = disfluency.said(order, s.by_id, s.text_of)
        marks = disfluency.find(words, s.language, self.tab.filler_list())
        chosen = self.tab.selected_range_positions()
        span = chosen if chosen is not None and chosen[1] - chosen[0] >= 2 else None
        found = fixes.sentences(words, marks, span)
        snapshot = {"session": s, "order": order, "words": words, "marks": marks, "found": found, "span": span}
        if not ok:  # sin corrector: al menos, lo que sobra
            self._propose(dict(snapshot, edits=[[] for _ in found]), detail)
            return
        paths = self.ctrl.paths
        lists = [f.words for f in found]
        message = "Corrigiendo el texto…"

        def _job(ctx: Any) -> dict[str, Any]:
            from models.voice_ai import release_memory

            release_memory(paths)
            edits = grammar.correct(paths, lists, language, cancel_token=ctx.token,
                                    progress_cb=lambda f: self.zen.voice.report(f"{message} {int(f * 100)} %", f))
            return dict(snapshot, edits=edits)

        self.zen.voice.run_task("grammar", message, _job, self._sig_done)

    def _on_done(self, out: Any) -> None:
        self.zen.voice.end_task()
        if isinstance(out, JobCancelledError):
            self.tab.set_voice_message("Corrección cancelada.")
        elif isinstance(out, Exception):
            logger.warning("No se pudo corregir el texto: %s", out)
            self.tab.set_voice_message(str(getattr(out, "message", "") or out))
        elif out["session"] is self.session:
            self._propose(out)

    def _propose(self, out: dict[str, Any], note: str = "") -> None:
        new = fixes.propose(out["order"], out["words"], out["marks"], out["found"], out["edits"], out["span"])
        s = self.session
        before = len(self.placed())
        if new:
            self.zen._edit("Corregir el texto", lambda st: fixes.add(st, new), audio_changes=False)  # noqa: SLF001
        total = len(self.placed())
        if total == 0:
            message = "El texto está bien: no hay nada que corregir."
        else:
            message = (f"{total - before if before else total} correcciones propuestas. Revísalas (doble clic para "
                       "cambiar una, clic derecho para descartarla) y pulsa «Arreglar el audio».")
        self.tab.set_voice_message(f"{message} {note}".strip())
        assert s is not None

    def propose(self, i0: int, i1: int) -> None:
        """Apuntar a mano qué debería decir lo seleccionado."""
        s = self.session
        if s is None:
            return
        units = tuple(s.state.order[i0:i1])
        old = " ".join(s.text_of(w) for w in units)
        text, ok = QInputDialog.getText(self.tab, "Proponer otro texto",
                                        "Qué debería decir (vacío: quitarlo). El audio no cambia hasta que lo arregles:",
                                        text=old)
        if not ok or text.strip() == old.strip():
            return
        c = Correction(units, s.state.order[i0 - 1] if i0 else None, text.strip(), fixes.MANUAL)
        self.zen._edit("Proponer otro texto", lambda st: fixes.add(st, [c]), audio_changes=False)  # noqa: SLF001

    def _on_one(self, action: str, index: int) -> None:
        items = self.placed()
        if not 0 <= index < len(items):
            return
        item = items[index]
        c = item.correction
        if action == "drop":
            self.zen._edit("Descartar corrección", lambda st: fixes.drop(st, [c]), audio_changes=False)  # noqa: SLF001
        elif action == "fix":
            self.fix_audio([c])
        elif action == "edit":
            s = self.session
            old = " ".join(s.text_of(w) for w in s.state.order[item.start : item.end])
            label = f"En lugar de «{old}», debería decir (vacío: quitarlo):" if old else "Debería añadir:"
            text, ok = QInputDialog.getText(self.tab, "Cambiar la corrección", label, text=c.text)
            if not ok or text.strip() == c.text:
                return
            if text.strip() == old.strip():  # se deja como se dijo
                self.zen._edit("Descartar corrección", lambda st: fixes.drop(st, [c]), audio_changes=False)  # noqa: SLF001
            else:
                self.zen._edit("Cambiar corrección", lambda st: fixes.change_text(st, c, text), audio_changes=False)  # noqa: SLF001

    def discard_all(self) -> None:
        items = [p.correction for p in self.placed()]
        if items:
            self.zen._edit("Descartar correcciones", lambda st: fixes.drop(st, items), audio_changes=False)  # noqa: SLF001

    # ------------------------------------------------------------------ 2. el audio

    def fix_audio(self, only: list[Correction] | None = None) -> None:
        """Lo que sobra se quita ya; lo que cambia se pone en cola para volver a decirlo."""
        s, voice = self.session, self.zen.voice
        if s is None or not self.placed():
            return
        state = s.state
        if only is not None:
            state = fixes.drop(state, [c for c in state.corrections if c not in only])
        waiting = set(voice.pending_ids())
        removals, changes = fixes.plan(state, s.text_of)
        changes = [c for c in changes if not waiting & set(state.order[c.start : c.end])]  # ya en marcha
        order = list(s.state.order)
        if len(order) <= sum(p.end - p.start for p in removals):
            self.tab.set_status("No se puede borrar todo el audio.")
            return
        ok, detail = voice.availability()
        requests = [voice.correction_request(order, c.start, c.end, c.text, c.corrections) for c in changes] if ok else []
        if removals:
            gone = [p for p in removals]
            self.zen._edit(f"Corregir: quitar {len(gone)}", lambda st: fixes.remove(st, gone))  # noqa: SLF001
        if changes and not ok:
            self.tab.set_voice_message(f"Se ha quitado lo que sobraba. {detail} Lo demás queda propuesto: puedes "
                                       "buscar la palabra o regrabarla con clic derecho.")
            return
        if not requests:
            self.tab.set_voice_message(f"Audio arreglado: se han quitado {len(removals)} cosas. Con ⌘Z se deshace.")
            return
        voice.start_batch(requests, removed=len(removals))
