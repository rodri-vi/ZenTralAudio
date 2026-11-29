"""«Reemplazar lo dicho» (Voice Patch): regrabar, reutilizar una palabra original o generar con el perfil.

El diálogo solo consigue el audio candidato y deja escucharlo; la integración
(nivel, timbre, sala, ruido, uniones) la hace el controlador al aceptar.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import Palette

RECORD_SR = 48000
MAX_RECORD_S = 20.0


class Recorder:
    """Grabación simple del micrófono por defecto (mono, 48 kHz)."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._stream: Any = None
        self.level = 0.0

    def start(self) -> None:
        import sounddevice as sd

        self._chunks = []

        def cb(indata, frames, t, status):  # noqa: ANN001, ARG001
            self._chunks.append(indata[:, 0].copy())
            self.level = float(np.sqrt(np.mean(indata[:, 0] ** 2)))

        self._stream = sd.InputStream(samplerate=RECORD_SR, channels=1, dtype="float32", callback=cb)
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)

    @property
    def recording(self) -> bool:
        return self._stream is not None


class ReplaceDialog(QDialog):
    """Consigue el audio de la corrección por uno de los tres caminos y lo entrega con ``accepted_patch``."""

    accepted_patch = Signal(dict)  # {"kind", "audio" (mono), "sr", "text", "synthetic", "reuse_ids"?}
    generate_requested = Signal(str, int)  # texto, semilla
    search_requested = Signal(str)

    def __init__(self, *, original_text: str, language: str | None, profile_name: str | None,
                 generation_status: tuple[bool, str], play: Callable[[np.ndarray, int], None],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reemplazar lo dicho")
        self.resize(640, 440)
        self._play = play
        self._candidate: dict[str, Any] | None = None
        self._seed = 0
        root = QVBoxLayout(self)
        info = QLabel(f"Se dijo: <b>«{original_text}»</b>. Escribe lo que debería decir y elige cómo conseguirlo. "
                      "El original no se borra: puedes deshacerlo cuando quieras.")
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(info)
        row = QHBoxLayout()
        row.addWidget(QLabel("Debe decir:"))
        self.text = QLineEdit(original_text)
        row.addWidget(self.text, stretch=1)
        root.addLayout(row)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        # --- A. regrabar
        rec = QWidget()
        rl = QVBoxLayout(rec)
        rl.addWidget(QLabel("Pulsa «Grabar», di solo la palabra o frase con el mismo tono que en la grabación y "
                            "pulsa «Parar». Se recorta, se iguala el nivel y se adapta a la sala automáticamente."))
        self.rec_btn = QPushButton("● Grabar")
        self.rec_btn.setObjectName("StopButton")
        self.rec_btn.clicked.connect(self._toggle_record)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.rec_status = QLabel("")
        self.rec_status.setObjectName("SecondaryText")
        rl.addWidget(self.rec_btn)
        rl.addWidget(self.meter)
        rl.addWidget(self.rec_status)
        rl.addStretch(1)
        self.tabs.addTab(rec, "Regrabar con micrófono")
        self._recorder = Recorder()
        self._rec_started = 0.0
        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(80)
        self._meter_timer.timeout.connect(self._tick)

        # --- B. reutilizar
        reuse = QWidget()
        ul = QVBoxLayout(reuse)
        ul.addWidget(QLabel("Busca la misma palabra o expresión dicha en otro momento de la grabación. "
                            "Solo encaja si la entonación es parecida: escúchala antes de usarla."))
        find = QPushButton("Buscar en la grabación")
        find.clicked.connect(lambda: self.search_requested.emit(self.text.text().strip()))
        self.reuse_list = QListWidget()
        self.reuse_list.currentItemChanged.connect(self._reuse_selected)
        ul.addWidget(find)
        ul.addWidget(self.reuse_list, stretch=1)
        self.tabs.addTab(reuse, "Buscar palabra original")

        # --- C. generar
        gen = QWidget()
        gl = QVBoxLayout(gen)
        ok, detail = generation_status
        who = f"con el perfil «{profile_name}»" if profile_name else "(elige antes un perfil de voz en Zen Script)"
        gl.addWidget(QLabel(f"Genera la corrección {who}. Se genera dentro de su frase para que la entonación "
                            "encaje y queda marcada como sintética (con marca de agua inaudible)."))
        self.gen_btn = QPushButton("Generar")
        self.gen_btn.setObjectName("PrimaryButton")
        self.gen_btn.setEnabled(ok and profile_name is not None)
        self.gen_btn.setToolTip(detail)
        self.gen_btn.clicked.connect(self._generate)
        self.again_btn = QPushButton("Otra versión")
        self.again_btn.setEnabled(False)
        self.again_btn.clicked.connect(self._generate_again)
        self.gen_status = QLabel(detail if not ok else "Tarda unos 20–60 s en este Mac.")
        self.gen_status.setObjectName("SecondaryText")
        self.gen_status.setWordWrap(True)
        gb = QHBoxLayout()
        gb.addWidget(self.gen_btn)
        gb.addWidget(self.again_btn)
        gb.addStretch(1)
        gl.addLayout(gb)
        gl.addWidget(self.gen_status)
        gl.addStretch(1)
        self.tabs.addTab(gen, "Generar con perfil vocal")
        if language == "ca":
            self.tabs.setTabToolTip(2, "No disponible en catalán.")

        # --- pie
        foot = QHBoxLayout()
        self.preview_lbl = QLabel("Sin candidato todavía.")
        self.preview_lbl.setStyleSheet(f"color: {Palette.TEXT_SECONDARY};")
        self.listen_btn = QPushButton("Escuchar")
        self.listen_btn.setEnabled(False)
        self.listen_btn.clicked.connect(self._listen)
        self.use_btn = QPushButton("Usar esta corrección")
        self.use_btn.setObjectName("PrimaryButton")
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self._use)
        cancel = QPushButton("Cancelar")
        cancel.clicked.connect(self.reject)
        foot.addWidget(self.preview_lbl, stretch=1)
        foot.addWidget(self.listen_btn)
        foot.addWidget(cancel)
        foot.addWidget(self.use_btn)
        root.addLayout(foot)

    # ------------------------------------------------------------------ candidato

    def set_candidate(self, candidate: dict[str, Any], label: str) -> None:
        self._candidate = candidate
        self.preview_lbl.setText(label)
        self.preview_lbl.setStyleSheet(f"color: {Palette.ACCENT_PRIMARY};")
        self.listen_btn.setEnabled(True)
        self.use_btn.setEnabled(True)

    def _listen(self) -> None:
        if self._candidate is not None:
            self._play(self._candidate["audio"], self._candidate["sr"])

    def _use(self) -> None:
        if self._candidate is not None:
            cand = dict(self._candidate)
            cand["text"] = self.text.text().strip() or cand.get("text", "")
            self.accepted_patch.emit(cand)
            self.accept()

    # ------------------------------------------------------------------ A. grabar

    def _toggle_record(self) -> None:
        if not self._recorder.recording:
            try:
                self._recorder.start()
            except Exception as exc:  # p. ej. sin permiso de micrófono
                self.rec_status.setText(f"No se pudo abrir el micrófono: {exc}")
                return
            self._rec_started = time.monotonic()
            self.rec_btn.setText("■ Parar")
            self._meter_timer.start()
            self.rec_status.setText("Grabando…")
        else:
            self._stop_record()

    def _stop_record(self) -> None:
        audio = self._recorder.stop()
        self._meter_timer.stop()
        self.meter.setValue(0)
        self.rec_btn.setText("● Grabar")
        if audio.size < RECORD_SR * 0.2:
            self.rec_status.setText("La grabación es demasiado corta.")
            return
        peak = float(np.max(np.abs(audio)))
        if peak < 0.01:
            self.rec_status.setText("No se oye nada: revisa el micrófono y el permiso de micrófono de macOS.")
            return
        self.rec_status.setText(f"Grabado: {audio.size / RECORD_SR:.1f} s.".replace(".", ",", 1))
        self.set_candidate({"kind": "recorded", "audio": audio, "sr": RECORD_SR, "synthetic": False},
                           "Candidato: tu grabación")

    def _tick(self) -> None:
        level = self._recorder.level
        self.meter.setValue(int(min(100, max(0, (20 * np.log10(level + 1e-9) + 60) / 60 * 100))))
        if time.monotonic() - self._rec_started > MAX_RECORD_S:
            self._stop_record()

    # ------------------------------------------------------------------ B. reutilizar

    def set_reuse_candidates(self, items: list[dict[str, Any]]) -> None:
        self.reuse_list.clear()
        if not items:
            self.reuse_list.addItem("No aparece en otra parte de la grabación.")
            return
        for it in items:
            item = QListWidgetItem(f"{it['label']}  ·  {', '.join(it['reasons'])}")
            item.setData(Qt.ItemDataRole.UserRole, it)
            self.reuse_list.addItem(item)

    def _reuse_selected(self) -> None:
        item = self.reuse_list.currentItem()
        it = item.data(Qt.ItemDataRole.UserRole) if item else None
        if it:
            self.set_candidate({"kind": "reused", "audio": it["audio"], "sr": it["sr"], "synthetic": False,
                                "reuse_ids": it["ids"]}, f"Candidato: {it['label']}")

    # ------------------------------------------------------------------ C. generar

    def _generate(self) -> None:
        self.gen_btn.setEnabled(False)
        self.again_btn.setEnabled(False)
        self.gen_status.setText("Generando… (20–60 s)")
        self.generate_requested.emit(self.text.text().strip(), self._seed)

    def _generate_again(self) -> None:
        self._seed += 1
        self._generate()

    def on_generated(self, audio: np.ndarray, sr: int, note: str) -> None:
        self.gen_btn.setEnabled(True)
        self.again_btn.setEnabled(True)
        self.gen_status.setText(note)
        self.set_candidate({"kind": "generated", "audio": audio, "sr": sr, "synthetic": True},
                           f"Candidato: versión generada n.º {self._seed + 1} (sintética)")

    def on_generation_failed(self, message: str) -> None:
        self.gen_btn.setEnabled(True)
        self.again_btn.setEnabled(self._candidate is not None)
        self.gen_status.setText(message)

    def reject(self) -> None:
        if self._recorder.recording:
            self._recorder.stop()
        super().reject()
