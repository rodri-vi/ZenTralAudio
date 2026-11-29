# Zen Script — auditoría y diseño técnico

## 1. Auditoría (29-11-2026)

| Pieza existente | Dónde | Reutilización |
| :--- | :--- | :--- |
| Transcripción local con tiempos por palabra (Whisper small vía faster-whisper, runtime aislado) | `models/transcriber.py`, `worker_entry._run_transcribe` | Se reutiliza tal cual como fuente de texto y tiempos **aproximados**. |
| Edición por texto: muletillas, silencios, `apply_cuts` (fundido fijo de 10 ms), `remap_words` | `engine/edit/transcript.py`, `app/text_edit_tab.py` | Las reglas de muletillas y silencios pasan a ser operaciones del nuevo motor; `apply_cuts` queda sustituido por el render de la EDL. |
| Carga del audio editado como fuente de la app (`_load_edited`), deshacer simple (pila de buffers) | `app/app_controller.py` | El render de la EDL se carga igual; la pila de buffers se sustituye por el historial de la EDL (no destructivo). |
| Reproductor, selección y salto | `PlaybackEngine`, `PreviewPlayer`, `WaveformWidget` | Se reutilizan. |
| Sonoridad BS.1770 | `engine/dsp/loudness.py` | Nivelación por frase. |
| Estimación de RT60 y análisis | `engine/analysis/diagnostics.py` | Conservación de colas. |
| Cola de trabajos en segundo plano con cancelación | `core/job_manager.py` | Transcripción, refinado y render. |

### Precisión real de los tiempos de la transcripción

Medido con `scratchpad/zs/ts_audit.py` sobre 4 grabaciones reales (es/ca, 6–280 s, 794 palabras):
en las palabras que lindan con una pausa, la referencia acústica es la subida/bajada de energía.

* Error mediano **~250 ms** en inicios y finales; p90 **~430 ms**; el 90–95 % supera 50 ms.
* Patrón sistemático: Whisper **asigna las pausas a la palabra siguiente** (empieza «antes» de que
  suene) y suele terminar las palabras antes de su cola real.

**Conclusión:** los tiempos de Whisper no sirven para cortar. Hace falta refinarlos.

## 2. Arquitectura

```
engine/zenscript/
  analysis.py    rasgos acústicos (energía 5 ms, suelo de ruido, actividad con histéresis,
                 flujo espectral, respiraciones), refinado de límites y puntos de corte
  model.py       ZWord, Transcript, EditState (orden de palabras + ajustes de unión), proyecto
  operations.py  borrar / recuperar / mover / duplicar / dividir / unir / pausas / corregir texto
  render.py      EDL → audio: segmentos, uniones, pausas, tono de sala, fundidos, nivelación,
                 validación de cada unión
  project.py     guardado/recuperación (JSON + referencias a audio), historial, versiones
```

### Modelo no destructivo
El audio original nunca se toca. El estado editable es:
* `order`: identificadores de palabra en el orden de salida (borrar = quitar del orden;
  mover = reordenar; duplicar = repetir un id);
* `joins`: ajustes de pausa por unión (`close`, `keep`, `reduce`, `custom`, `adapt`);
* `text_fixes`: correcciones de transcripción (tipo A: cambian el texto, **no** el audio);
* ajustes (modo, nivelación, respiraciones, ambiente).

La EDL se deriva: palabras consecutivas en el original forman un **segmento** continuo (se copia
el audio tal cual, con sus pausas internas). Entre segmentos hay una **unión**.

### Límites de corte
1. Actividad de voz con histéresis sobre la energía (5 ms) y relleno de huecos de oclusivas.
2. Cada silencio ≥ 120 ms se asigna al límite entre palabras más cercano: el fin de la palabra
   anterior pasa a la bajada de energía y el inicio de la siguiente a la subida.
3. Límites sin pausa (habla continua): valle de mínimo coste (energía + flujo espectral +
   distancia) en ±80 ms; se marcan como «continuos» (menos fiables) y la interfaz avisa.

### Uniones
* Pausa deseada `P` según el modo de pausa.
* Se compone con audio real: cola de la pausa tras la palabra A (conserva la cola de reverb) +
  cabeza de la pausa antes de B (conserva la respiración). Si no hay pausa real suficiente, el
  hueco se rellena con **tono de sala** sintetizado a partir de los silencios de la grabación
  (granos en orden aleatorio con fundidos largos: sin bucles evidentes).
* Fundidos: igual potencia entre material no correlacionado (ruido/pausas, 20–60 ms); cortos
  (5–12 ms) dentro de habla continua, con aviso.
* Validación: salto de nivel de voz (> 3 dB) y clic (pico de derivada) en cada unión.

### Nivelación
Sonoridad por **frase original** (tramo entre pausas ≥ 250 ms), objetivo = mediana del hablante;
ganancia limitada a ±6 dB con zona muerta de 1 dB, aplicada con rampas en las pausas.
Nunca por palabra.

### Modos
* **Preciso**: solo lo seleccionado; fundido corto fijo; sin nivelación ni tono sintetizado.
* **Natural** (por defecto): pausas adaptadas, respiraciones, nivelación, tono de sala.
* **Profesional**: además conserva colas de reverb, busca límites en ventana mayor, revalida
  cada unión y avisa de los cortes problemáticos.

## 3. Alineación forzada (pendiente de decisión del usuario)
El refinado acústico resuelve bien los límites junto a pausas, que es donde se hace la mayoría
de cortes (muletillas, frases, párrafos). Para cortes **dentro de habla continua** (p. ej. quitar
«el» en «de el proyecto») hace falta alineación fonética. Candidatos verificados (Apache-2.0,
uso comercial permitido): `jonatasgrosman/wav2vec2-large-xlsr-53-spanish`,
`…-english`, `softcatala/wav2vec2-large-xlsr-catala` (~1,2 GB cada uno). MMS-FA se descarta
por licencia no comercial (CC-BY-NC).

## 4. Voice Profile / Voice Patch — investigación de modelos (29-11-2026)

| Modelo | Licencia (pesos) | Idiomas | Clonación | Tamaño | Veredicto |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chatterbox Multilingual (ResembleAI) | MIT | 23, incluye es/en (no ca) | ~10 s de referencia; marca de agua PerTh en todo lo generado | ~3,3 GB (t3_mtl + s3gen) | **Candidato principal** para es/en |
| Qwen3-TTS 0.6B Base | Apache-2.0 | 10, incluye es/en (no ca) | ~3 s | ~2,5 GB; lento en CPU (fp32) | Alternativa |
| VoxCPM2 | Apache-2.0 | 30 (no ca) | sí | 2B parámetros | Demasiado pesado para 8 GB |
| OpenVoice V2 | MIT | es/en… | conversión de timbre | ligero | Calidad inferior |
| XTTS-v2, F5-TTS, Fish Speech | no comercial | — | — | — | Descartados por licencia |
| OmniVoice | pesos posiblemente CC-BY-NC | 600+ | sí | — | Descartado hasta aclarar licencia |
| Matxa-TTS (AINA, catalán) | no comercial / licencia de los locutores | ca | no | — | Descartado |
| kNN-VC | licencia «other», evaluado solo en inglés | — | conversión | — | Descartado |

**Catalán:** no hay ningún modelo de clonación local con licencia comercial verificada. En catalán,
Voice Patch ofrecerá regrabar con micrófono y reutilizar palabras de la propia grabación, pero no
generación sintética (no se presentará como disponible).

## 5. Voice Profile (implementado)

`engine/voice/profile.py` + `app/dialogs/voice_profiles_dialog.py`.

* **Autorización obligatoria:** hablante, relación («mi voz» / «autorización expresa»), quién
  confirma, fecha y texto aceptado. Sin la casilla marcada el botón «Crear perfil» no se activa y
  el motor rechaza la creación (`PermissionError`).
* **Contenido:** 10–45 s de referencia (los mejores tramos de 3–12 s por proporción de habla,
  relación voz/ruido y sin saturación), mono a 24 kHz; medidas: F0 (mediana y p10–p90), timbre por
  tercios de octava, sonoridad, RT60 y palabras/s (si hay transcripción).
* **No es un embedding de un modelo concreto:** el modelo generativo de Voice Patch calculará su
  propia representación a partir de la referencia; así el perfil sirve para regrabar, reutilizar
  palabras y generar.
* **Almacenamiento:** `<datos>/voice_profiles/<id>/` con permisos 0700/0600; nada sale del Mac.
  El proyecto Zen Script guarda el `voice_profile_id` usado.
* Crear desde el audio transcrito o desde archivos; elegir, renombrar y eliminar.

## 6. Voice Patch (implementado)

* **Regrabar:** micrófono por defecto (48 kHz mono, máx. 20 s); la app declara
  `NSMicrophoneUsageDescription`. Se recorta a la voz, se iguala y se integra.
* **Reutilizar:** busca la misma palabra/expresión en la transcripción y puntúa confianza, límites
  limpios, posición en la frase (entonación) y nivel respecto al destino; se escucha antes de usar.
* **Generar:** Chatterbox Multilingual en `runtimes/voice-python` (CPU; en MPS es más lento). Se
  genera la corrección dentro de su contexto (hasta 3 palabras antes y 2 después, sin cruzar frases)
  y se recorta con la alineación fonética. Semilla variable para «Otra versión».
* **Integración** (`engine/voice/patch.py`): recorte, timbre (FIR fase lineal hacia la huella del
  entorno, 70 %), sala (si el original es más reverberante), nivel de voz igual al de alrededor y
  tono de sala de la grabación si el fragmento es más limpio. Fundidos y pausas los pone el motor
  de Zen Script (la pausa original antes/después del fragmento sustituido se conserva).
* **No destructivo:** el fragmento es una palabra virtual con su audio en
  `<proyecto>.assets/patch_<id>.wav`; el proyecto lo lista con tipo, perfil, ajustes aplicados,
  marca de agua y `synthetic: true` si es generado. Deshacer devuelve el original intacto.
* **Pendiente:** control explícito de duración y prosodia (time-stretch) — hoy la duración la
  decide el modelo dentro del contexto; no se ha medido la naturalidad con oyentes.
