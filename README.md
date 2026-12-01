# ZenTralAudio

**ZenTralAudio** es una aplicación profesional de escritorio para Windows (portable) y macOS (Apple Silicon e Intel) diseñada para restaurar, mejorar y contextualizar grabaciones de voz mediante inteligencia artificial y procesamiento digital de señales (DSP).

---

## Características principales

1. **Pestaña 1 — RESTAURACIÓN IA**:
   - Carga por explorador o *drag & drop* (`WAV`, `FLAC`, `AIFF`, `OGG`, y `MP3`/`M4A`/`AAC` mediante `FFmpeg`).
   - Visualización de forma de onda interactiva (cursor y selección de fragmento) y espectrograma STFT real en dBFS.
   - Adaptadores modulares para modelos IA de restauración vocal con verificación explícita de estado, licencias y descargas bajo consentimiento.
   - 9 presets profesionales adaptativos (`Studio Voice`, `Podcast Pro`, `Noise Removal`, `Heavy Noise`, `Echo Removal`, `Old Recording`, `Telephone Voice`, `Natural Voice`, `Maximum Recovery`) + guardado de presets personalizados.
   - Control real de intensidad (0–100 %) mediante mezcla *dry/wet* alineada y parámetros nativos.
   - Panel **OPCIONES AVANZADAS** generado dinámicamente según las capacidades reales del modelo y los módulos DSP implementados (`Reducción de ruido`, `Ecualización`, `Dinámica`, `Tratamiento vocal`, `Tratamiento espacial`).

2. **Pestaña 2 — AMBIENTES ACÚSTICOS**:
   - 14 entornos configurados (`Bosque`, `Playa`, `Calle`, `WC o baño`, `Oficina`, `Restaurante`, `Habitación`, `Montaña`, `Estación`, `Cafetería`, `Iglesia`, `Pasillo`, `Exterior urbano`, `Estudio de grabación`).
   - Simulación acústica mediante convolución de Respuestas Impulsionales (IR) reales o motor algorítmico paramétrico explícito.
   - Mezclador multicapa con activación independiente, volumen, panorámica, `Solo`, carga de archivos locales y gestor transparente de licencias y recursos.

3. **Reproductor Permanente y Exportación Coherente**:
   - Transporte completo (`Play`, `Pause`, `Stop`, barra de tiempo, `Loop`, fragmento, medidor RMS/pico).
   - Comparación instantánea **PROCESADO ON / OFF** (Original vs Procesado) con *crossfade* suave y compensación opcional de sonoridad, además de comparación **A / B**.
   - **Paridad garantizada**: previsualización y exportación (`WAV`, `FLAC`, `MP3`) utilizan exactamente la misma instancia `ProcessingPipeline` y configuración serializable.
   - **Entrega profesional**: medidor de sonoridad conforme a ITU-R BS.1770-4 (verificado con los casos de EBU Tech 3341), limitador de **pico real** (−1 dBTP, interpolación entre muestras, sin escalones de ganancia), *dither* TPDF al exportar a 16 bits y **sonoridad de entrega** al exportar: podcast −16 LUFS, streaming −14 LUFS o EBU R128 −23 LUFS. El reproductor muestra en todo momento los LUFS integrados y el pico real del resultado.

4. **Menús y atajos (macOS nativo)**: Archivo, Reproducción, Ver y Ayuda en la barra del sistema, *Abrir reciente*, y soltar un audio en cualquier parte de la ventana para abrirlo.

   | Acción | Atajo |
   | :--- | :--- |
   | Abrir / Exportar / Ajustes | ⌘O / ⌘E / ⌘, |
   | Reproducir o pausar · Detener · Ir al inicio | Espacio · ⌘. · Inicio |
   | Bucle · Procesado ON/OFF · Escuchar A/B | L · B · ⇧B |
   | Pestañas | ⌘1 … ⌘4 |
   | Lista de atajos | ⌘/ |

---

## Modelos de IA: «Modelo 1, 2, 3…»

En la interfaz los modelos aparecen numerados («Modelo 1», «Modelo 2»…), sin sus nombres
originales. Esta es la equivalencia (la numeración es fija; está definida en
`models/public_names.py`). Los identificadores internos (`model_id`), las carpetas de
`models_data/` y los registros técnicos conservan los nombres reales.

| En la app | Modelo real | Qué hace | Origen | Licencia (código / pesos) |
| :--- | :--- | :--- | :--- | :--- |
| **Modelo 1** | DeepFilterNet3 (`deepfilternet3`) | Reducción de ruido en tiempo real a 48 kHz; muy rápido en CPU. | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT / Apache-2.0 |
| **Modelo 2** | MossFormer2_SE_48K (`mossformer2_se_48k`) | Separación de voz de alta calidad a 48 kHz; reduce ruido y reverberación. | [alibabasglab/MossFormer2_SE_48K](https://huggingface.co/alibabasglab/MossFormer2_SE_48K) (ClearerVoice-Studio) | Apache-2.0 / Apache-2.0 |
| **Modelo 3** | MossFormerGAN_SE_16K (`mossformergan_se_16k`) | Limpieza agresiva a 16 kHz para voz muy ruidosa (techo de 8 kHz). | [alibabasglab/MossFormerGAN_SE_16K](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K) (ClearerVoice-Studio) | Apache-2.0 / Apache-2.0 |
| **Modelo 4** | FRCRN_SE_16K (`frcrn_se_16k`) | Reducción de ruido a 16 kHz para voz telefónica o de banda estrecha. | [alibabasglab/FRCRN_SE_16K](https://huggingface.co/alibabasglab/FRCRN_SE_16K) (ClearerVoice-Studio) | Apache-2.0 / Apache-2.0 |
| **Modelo 5** | VoiceFixer (`voicefixer`) | Restauración general por resíntesis (vocoder 44,1 kHz): ruido, saturación, poco ancho de banda. | [haoheliu/voicefixer](https://github.com/haoheliu/voicefixer), pesos en Zenodo 5600188 | MIT / **CC-BY-4.0** — atribución: Haohe Liu et al. |
| **Modelo 6** | Studio Enhance (`studio_enhance`) = MossFormerGAN_SE_16K + Resemble Enhance | Mejora «de estudio»: limpia y reconstruye la voz a 44,1 kHz. | [ResembleAI/resemble-enhance](https://huggingface.co/ResembleAI/resemble-enhance) + Modelo 3 | Apache-2.0 / MIT |
| **Modelo 7** | GTCRN (`gtcrn`) | Reservado: no disponible hasta verificar pesos y hashes. | [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn) | MIT |

Otros modelos de apoyo (tampoco se nombran en la interfaz): la **nota de calidad** usa
DNSMOS P.835 (Microsoft, MIT) y la **transcripción** de reserva usa Whisper small mediante
faster-whisper (MIT).

## Estado real y verificación de modelos IA

ZenTralAudio **no simula operaciones de IA** ni inventa pesos o parámetros:

| Modelo | Frecuencia | Licencia (Código / Pesos) | Estado y Notas |
| :--- | :--- | :--- | :--- |
| **DeepFilterNet3** | 48.000 Hz | MIT / Apache-2.0 | Fuente, ZIP fijado y SHA-256 oficial verificados. Requiere `deepfilternet==0.5.6` (`numpy<2.0`). |
| **MossFormer2_SE_48K** | 48.000 Hz | Apache-2.0 / Apache-2.0 | Checkpoint `last_best_checkpoint.pt` y SHA-256 oficial verificados. Segmentación solapada integrada; requiere `clearvoice` o entorno aislado `.venv`. |
| **MossFormerGAN_SE_16K** | 16.000 Hz | Apache-2.0 / Apache-2.0 | Fuente verificada (techo físico 8 kHz; sin SHA-256 oficial publicado en origen). Requiere `clearvoice` o `.venv` aislado. |
| **FRCRN_SE_16K** | 16.000 Hz | Apache-2.0 / Apache-2.0 | Fuente verificada (techo físico 8 kHz; sin SHA-256 oficial publicado en origen). Requiere `clearvoice` o `.venv` aislado. |
| **VoiceFixer** | 44.100 Hz | MIT / **CC-BY-4.0** (Zenodo 5600188) | Ambos checkpoints y SHA-256 oficiales verificados. Requiere atribución CC-BY-4.0; recomendado en `.venv` aislado. |
| **GTCRN** | 16.000 Hz | MIT | Marcado explícitamente como **Incompatible / Pendiente de verificación** hasta confirmar nombres de checkpoints y paquete Python oficial en `Xiaobin-Rong/gtcrn`. |

La aplicación arranca y funciona completamente desde el primer momento con la cadena DSP y simulación acústica incluso sin haber descargado modelos IA.

---

## Instalación en desarrollo (Windows / Python 3.11)

```bash
git clone https://github.com/TU_USUARIO/ZenTralAudio.git
cd ZenTralAudio

py -3.11 -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements-dev.txt

---

## macOS (Apple Silicon e Intel)

ZenTralAudio funciona de forma nativa en macOS (sin Rosetta en Apple Silicon): Python 3.11
arm64, PySide6, NumPy/SciPy, PyTorch (CPU y GPU Apple *MPS* para ClearVoice), PortAudio/CoreAudio
y libsndfile.

### Instalación (una sola vez)

```bash
scripts/setup_macos.sh --with-ai
```

- No necesita Homebrew ni `sudo`: instala [uv](https://github.com/astral-sh/uv) en el usuario si
  falta y descarga Python 3.11 de la arquitectura real del Mac.
- `--with-ai` crea el **runtime IA aislado** (`clearvoice` + `voicefixer`) que usan
  MossFormer2, MossFormerGAN, FRCRN y VoiceFixer. Se instala aparte porque sus dependencias
  (streamlit, opencv, soundfile 0.12) chocan con las de la aplicación.
- `--import-models <carpeta models_data>` reutiliza pesos ya descargados (copia APFS sin
  duplicar espacio). Los pesos también pueden descargarse desde *Gestionar modelos*.

### Abrir la aplicación

- **Aplicación empaquetada:** `ZenTralAudio.app` (en `~/Applications` o `dist.noindex/`), doble clic.
- **Desde el código fuente:** doble clic en `ZenTralAudio.command` o `scripts/run_macos.sh`.

Ambas comparten datos en las carpetas estándar de macOS:

| Datos | Ubicación |
| :--- | :--- |
| Ajustes, modelos, presets, runtime IA | `~/Library/Application Support/ZenTralAudio` |
| Caché | `~/Library/Caches/ZenTralAudio` |
| Logs | `~/Library/Logs/ZenTralAudio` |
| Exportaciones (por defecto) | `~/Music/ZenTralAudio` |

Si junto a la `.app` existe una carpeta `models_data` (edición Offline AI), se mantiene el modo
portable. `ZENTRALAUDIO_DATA_DIR=/ruta` fuerza una carpeta de datos personalizada.

### Compilar `ZenTralAudio.app`

```bash
.venv/bin/python scripts/build_macos.py --smoke-test --install
```

Genera `dist.noindex/ZenTralAudio.app` autónoma (Python, dependencias, DeepFilterNet y FFmpeg incluidos,
firma ad-hoc), la prueba fuera del entorno de desarrollo y la copia a `~/Applications`.
`--portable` crea además la carpeta portable de la edición Offline AI.

### Notas

- MP3, WAV, FLAC, AIFF y OGG se leen con libsndfile; M4A/AAC usan el FFmpeg incluido.
- Una app descargada de Internet queda en cuarentena; si macOS la bloquea, usa
  *clic derecho > Abrir* la primera vez.
- Diagnóstico: `ZenTralAudio.app/Contents/MacOS/ZenTralAudio --check-environment`.
- La salida sigue al dispositivo predeterminado de macOS (AirPods, interfaces USB...) sin
  detener la reproducción.
- Los modelos del runtime IA se ejecutan en un worker persistente que mantiene el modelo
  cargado y procesa por segmentos para acotar la memoria (pico ~3 GB).

### Studio Enhance (Modelo 6)

```bash
scripts/setup_macos.sh --with-enhance
```

Instala el modelo **Studio Enhance**: MossFormerGAN elimina ruido y reverberación y
[Resemble Enhance](https://huggingface.co/ResembleAI/resemble-enhance) (MIT) reconstruye la voz
con calidad de estudio a 44,1 kHz. Al elegirlo se activa el preset **Podcast Enhance**: intensidad
100 %, sin EQ ni compresión añadidos y entrega a −16 LUFS (ITU-R BS.1770).

Medido con DNSMOS (Microsoft, 1–5) sobre una grabación real de 34 s:

| | OVRL | P.808 |
|---|---|---|
| Original | 2,17 | 2,53 |
| Cadena anterior (DeepFilterNet + Studio Voice 75 %) | 2,68 | 2,77 |
| Studio Enhance + Podcast Enhance | 3,05 | 3,41 |

Es lento en CPU (≈5× la duración del audio en un M1; la GPU de Apple no admite una de sus
operaciones) y usa ~3,5 GB de RAM: está pensado para el resultado final.

### Zen Script (edición de voz desde el texto)

Pestaña **ZEN SCRIPT**: transcribe la grabación, ajusta cada palabra a la señal (y con alineación
fonética, si está instalada) y permite editar el audio desde el texto de forma no destructiva:
eliminar, recuperar, mover, duplicar, dividir, unir, ajustar pausas, quitar muletillas, acortar
silencios y corregir la transcripción sin tocar el audio. Cada unión se construye con audio real
(cola de sala y respiración), tono de sala de la propia grabación, fundidos adaptativos y nivelación
por frase, y se revisa automáticamente (saltos de nivel, clics, cortes dentro de habla continua).
Modos **Preciso / Natural / Profesional**. Las ediciones se guardan en un proyecto (ver abajo).

**Transcripción literal.** Se escribe lo que se dice, no lo que se quiso decir: repeticiones («con, con»), atascos
(«de- decíamos»), palabras arrastradas («pero…») y muletillas («eh», «mmm», y «bueno», «o sea» o «y nada» cuando van
sueltas). Cada tipo tiene su color en el texto y se puede quitar de una vez: **Editar > Quitar muletillas** (⇧⌘M) y
**Quitar repeticiones y atascos** (⇧⌘R). Cómo funciona: Whisper large-v3 lee cada bloque tres veces (una normal y dos
con ejemplos de habla literal), el modelo fonético elige lo que de verdad suena, quita lo que cae en silencio, oye
aislados los tramos de voz sin texto y mide cuánto se sostiene cada sonido. Medido con titubeos inyectados en tres
lectores de dominio público (antes → ahora): repeticiones 101 → 130 de 138, muletillas 0 → 56 de 96, atascos 1 → 24 de
44, arrastres 0 → 49 de 73, palabras mal entendidas 98 → 37; en 11 min de lectura fluida, ningún atasco inventado y
alguna marca discutible (énfasis del lector). Tarda alrededor de 0,55 veces la duración en un M1 de 8 GB (antes, 0,3).

Al terminar de transcribir, lo primero es elegir el perfil de voz: **generar** uno con esta grabación, **cargar** uno
guardado (si se reconoce la voz, se sugiere) o **cancelar** y seguir sin él.

**Corregir el texto y arreglar el audio.** En dos pasos, y sin conexión:

1. **Corregir texto** (⇧⌘G) propone correcciones gramaticales —concordancia, tiempos, preposiciones, lo que falta— y
   quitar lo que sobra (repeticiones, atascos, muletillas). Lo que se quita sale tachado y lo nuevo en verde; el audio
   no cambia. Doble clic cambia una propuesta, clic derecho la descarta y **Proponer otro texto** (⌘K) apunta una tuya.
   Con varias palabras seleccionadas, corrige solo esas.
2. **Arreglar el audio** (⇧⌘A) elimina lo que sobra y vuelve a decir lo que cambia con el perfil de voz, uno a uno. Cada
   arreglo queda como una edición normal: un clic en lo marcado con ✦ permite oírlo, oír el original, probar otra
   versión o deshacerlo; ⌘Z los deshace de uno en uno. Si algo se cancela, esas correcciones siguen propuestas.

Cómo decide: el modelo propone la frase y cada cambio se mide por separado (cuánto más natural es la frase con él que
sin él); además se descarta lo que cambia una palabra por otra, quita contenido o añade ideas. Medido con frases
escritas para la prueba: 54 de 64 corregidas y 0 de 55 correctas tocadas. Tarda 2–4 s por frase en un M1 de 8 GB; cada
arreglo de voz, unos 10–15 s.

Mientras se transcribe, una ventana en el centro enseña el porcentaje y lo que queda, y no se puede tocar nada más
(solo cancelar). El motor informa cada 30 s de audio; entre medias el porcentaje es una estimación que nunca
adelanta al siguiente dato real.

La pestaña enseña el texto; las acciones están en el menú **Editar** (y con clic derecho), cada una con su atajo:
⌫ eliminar, ⇧⌫ recuperar, ⌘X / ⌘V mover un bloque, ⌘D duplicar, ⌘J unir, ⇧⌘D dividir, ⌥⌘1–5 pausas, ⌘T corregir solo
el texto, ⇧⌘M muletillas, ⇧⌘L silencios, ⌥⌘E opciones. Exportar texto y subtítulos está en **Archivo**; escuchar el
original, en **Reproducción** (⌥⌘O). La lista completa: **Ayuda > Atajos de teclado** (⌘/).

**Perfil de voz con IA y cambiar lo dicho.**

1. **Editar > Perfil de voz > Crear con este audio** (⇧⌘P) aprende la voz de la propia grabación, en tu Mac y sin conexión (un par de
   minutos). Transcribe si hace falta, separa las voces si hablan varias personas, elige los tramos más
   limpios y representativos, prueba varias referencias diciendo frases reales y se queda con la que más se
   parece. El parecido que enseña es **medido**: el 100 % es lo que se parecen entre sí dos frases reales de esa
   persona. Solo con autorización expresa, que queda registrada. Si la voz de otra grabación ya tiene perfil, se
   reconoce sola.
2. **Doble clic en una palabra** (o seleccionar una frase y doble clic dentro, o Intro) abre «Cambiar lo dicho». Se
   escribe el texto nuevo y solo se vuelve a decir lo que cambia; el resto sigue siendo el audio original.
   Quitar palabras no necesita generar nada y corregir una tilde o una mayúscula no toca el audio.
3. **Se reemplaza solo** con el perfil de voz, en segundo plano: genera varias versiones continuando la frase
   real (misma entonación, micrófono y sala), comprueba con un alineador fonético que dicen exactamente el
   texto, elige la mejor y la empalma dentro del propio códec del modelo. Después: *Escuchar*, *Original*,
   *Otra versión* y *Deshacer*.
4. En el mismo cuadro se puede elegir **buscar la palabra original** en otro punto de la grabación o
   **regrabarla con el micrófono**. Las uniones se eligen de oído: se prueban varios cortes a los dos lados y se
   queda el que mejor se entiende, para que no asome ninguna letra de la palabra sustituida. Si iba enganchada a
   la vecina («la agua»), también se buscan las dos juntas.

Castellano e inglés; en catalán no hay generación (el modelo no lo incluye), pero sí las otras dos vías. Lo
generado se ve marcado (✦), lleva marca de agua inaudible y queda registrado como sintético en el proyecto.

| Componente | Modelo | Licencia | Instalación |
| :--- | :--- | :--- | :--- |
| Transcripción literal (Apple Silicon) | Whisper large-v3 8-bit (OpenAI, conversión MLX) | MIT | `setup_macos.sh --with-transcription` |
| Corrección gramatical (Apple Silicon) | Qwen3.5-4B 4-bit (conversión MLX) | Apache-2.0 | incluida en `--with-transcription` |
| Transcripción de reserva | Whisper small (faster-whisper) | MIT | incluida en `--with-transcription` |
| Alineación fonética | wav2vec2 XLS-R es / en / ca | Apache-2.0 | incluida en `--with-transcription` |
| Voz con IA (48 kHz, Apple Silicon) | VoxCPM2 8-bit (OpenBMB, conversión MLX) | Apache-2.0 | `setup_macos.sh --with-voice-ai` |
| Parecido entre voces | WeSpeaker ResNet34-LM | CC-BY-4.0 | incluido en `--with-voice-ai` |
| Marca de agua | PerTh (Resemble AI) | MIT | incluida en `--with-voice-ai` |
| Generador anterior (Mac con Intel) | Chatterbox Multilingual (Resemble AI) | MIT | `setup_macos.sh --with-voice-patch` |

Rendimiento medido en un MacBook Pro M1 de 8 GB: análisis de 32 min en 2,2 s; render con 101 cortes
en 1,1 s; alineación a 0,14× tiempo real (pico ~2,6 GB). Voz con IA: crear un perfil de una grabación de 4 min,
2–3 min; un cambio, 10–18 s (el primero, ~30 s porque carga el modelo); otra versión, 3–8 s; pico ~3,7 GB. Diseño, mediciones y
decisiones: `docs/zen_script/`.

### Proyectos

El audio original **no se modifica nunca** y cada vez que se abre empieza de cero: sin ediciones y con los valores
de serie. Para seguir otro día se guarda un proyecto (`.zentral`): **Proyecto ▾ > Guardar proyecto** (⌘S), y se
retoma con **Abrir proyecto** (⇧⌘O), doble clic en el archivo o arrastrándolo a la ventana. Guarda los ajustes de todas
las pestañas y las ediciones de Zen Script con su historial de deshacer; no incluye el audio original (si lo mueves, te
pregunta dónde está). Al cerrar o abrir otra cosa con ediciones sin guardar, pregunta. Solo si el programa se
cierra de golpe se ofrece recuperar el trabajo al volver a abrirlo. Las ediciones que versiones anteriores
guardaban solas están en *Abrir proyecto reciente > Ediciones antiguas*.

### Estéreo a mono

El botón **Pasar a mono** de la pestaña principal deja la grabación en un canal al principio de toda la cadena: Zen
Script, la restauración, la dinámica y los ambientes parten ya del mono. En su menú se elige de dónde sale:

- **Automático**: L+R, salvo que al juntarlos se anule parte de la voz (contrafase, micros con retardo) o que un canal
  esté vacío, saturado o tenga claramente más ruido; entonces coge el bueno, y dice por qué. Si cada persona está en
  un canal, los junta para no perder a nadie.
- **L+R**: la media de los dos canales (no puede saturar). Si están en contrafase, avisa.
- **Canal izquierdo** o **canal derecho**, tal cual.

La onda se ve en un solo carril, con su nombre y a la misma escala que los canales del estéreo. Se puede cambiar o
volver al estéreo cuando se quiera, las ediciones se conservan, el archivo original no cambia y la elección queda
guardada en el proyecto. Cada audio se abre siempre como está en el archivo. Un ambiente con sala o
capas estéreo puede volver a abrir la salida; los canales del archivo final se eligen al exportar.

### Calidad del proceso

Medido en `tests/test_dsp_quality.py`, con los valores de antes entre paréntesis:

- **Saturación** con sobremuestreo 4×: armónicos falsos por debajo de −130 dB (−39 dB a 5 kHz) y sin subir el volumen (+9 dB).
- **De-esser** relativo a la propia voz: baja lo mismo con una grabación floja que con una fuerte (antes, con la voz a
  volumen normal, no actuaba) y no toca las vocales.
- **Reducción de ruido** en los dos sentidos del tiempo: los ataques llegan enteros (−0,5 a −1,7 dB), 1–2 dB más de
  SI-SDR con el mismo silencio en las pausas y una ganancia común para los canales, que no mueve la imagen estéreo.
- **Compresor**: con tiempos rápidos ya no distorsiona las voces graves (−36 dB a 80 Hz).
- **EQ**: sigue la curva analógica hasta el final de los agudos (se desviaba más de 3 dB a 16 kHz).
- **Modelos 5 y 6**, que vuelven a generar la voz: la intensidad mezcla por espectro en vez de sumar dos ondas que no
  casan en fase (cancelaciones de hasta −6 dB). El Modelo 5, además, sale alineado (iba 6 ms adelantado).

### Reproductor

La barra de abajo enseña **la voz antes y después**: arriba la grabación y abajo el resultado; brilla la mitad que se
oye. Un clic salta a ese punto y arrastrando se recorre. Está en todas las pestañas.

### Idiomas y temas

En **Ajustes** se elige el idioma de la interfaz (**español**, **inglés** o **catalán**) y uno de los siete temas:
Oscuro, Claro, Bosque (verdes), Océano (azules), Amatista (violetas), Burdeos (granate y oro rosa) y Arena (claro,
crema y terracota). Se ven al momento, al elegirlos, sin reiniciar ni perder lo que se está haciendo; con *Cancelar*
vuelve lo de antes. (Los paneles de abrir y guardar, que son de macOS, cambian de idioma la próxima vez que se abre la
app.) El idioma de la interfaz no cambia el de las
grabaciones: ese se elige al transcribir. Los textos están en `resources/i18n/` (la clave es el texto en español);
`python scripts/i18n_keys.py` dice si falta alguno por traducir y `--write` añade los nuevos.

### Dinámica y EQ en tiempo real

La pestaña **DINÁMICA Y EQ** se oye al momento: el ecualizador, la puerta, el expansor, el compresor y el limitador
se aplican en el propio reproductor mientras mueves los mandos, y cada proceso enseña cuánto está reduciendo. Está **activa** al abrir el programa, con
valores que no tocan el sonido (el umbral del compresor está a 0 dB: se baja para empezar a comprimir); la puerta y
el expansor se encienden con su interruptor.
Lo que se oye es lo que se exporta (diferencia medida: de −147 a −49 dB según el ajuste; ~0,1 ms por bloque de
23 ms en un M1). Con ambiente o normalización de sonoridad, mientras mueves un mando se oye una aproximación y
enseguida la versión definitiva, porque la sala y el volumen final van después de esta cadena.

Cada vez que se abre el programa, los ajustes del sonido (modelo, preset, dinámica y EQ, ambiente, volumen de
escucha) empiezan con los valores de serie. Se conservan el tema, el dispositivo de salida, las carpetas, los
archivos recientes y los perfiles de voz.

### Herramientas

- **Diagnóstico automático**: al cargar un audio, una barra muestra la nota de calidad (1–5,
  DNSMOS de Microsoft) antes y después de procesar, los problemas detectados (calidad
  telefónica, ruido, saturación, zumbido de 50/60 Hz, reverberación, volumen, estéreo falso,
  códec con pérdida) y recomienda modelo y preset (*Aplicar recomendación*).
- **Igualar voces**: *Elegir voz de referencia...* ajusta timbre, volumen y, opcionalmente, sala
  para que distintas grabaciones suenen igual (p. ej. todos los invitados de un podcast).
- **Carpeta mágica**: procesa automáticamente los audios que dejes en una carpeta, con la
  recomendación del diagnóstico de cada archivo o con los ajustes actuales.
- **Edición por texto** (`scripts/setup_macos.sh --with-transcription`): transcripción local con
  Whisper, clic en una palabra para ir a ella, eliminación de muletillas y acortado de silencios
  con fundidos y opción de deshacer, y exportación a .txt / .srt.

### Pruebas y mediciones

```bash
ZENTRALAUDIO_MACOS_USER_DIRS=1 .venv/bin/python scripts/benchmark_ai.py 30
```

Tiempo de cada modelo IA a través del pipeline real (estéreo y "dual mono").

```bash
.venv/bin/python scripts/listening_test.py 20 --app dist.noindex/ZenTralAudio.app/Contents/MacOS/ZenTralAudio
```

Validación auditiva: reproduce por BlackHole, graba la salida y busca cortes (requiere
[BlackHole](https://existential.audio/blackhole/) y permiso de micrófono).

