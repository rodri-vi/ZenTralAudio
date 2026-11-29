# ZEN SCRIPT — Smart Text-Based Audio Editing (encargo del usuario, 29-11-2026)

Resumen fiel del encargo. Orden de prioridades fijado por el usuario:
1. Edición de audio mediante texto: cortes, eliminar palabras/frases, reorganizar, crossfades y nivelación profesional.
2. Voice Profile: perfil de voz del hablante (solo voz propia o autorizada expresamente).
3. Voice Patch: corregir palabras y pequeñas expresiones con la propia voz.

Objetivo: que una grabación de 30 min se convierta en una locución perfectamente editada (podcast listo
para publicar) sin salir de ZenTralAudio. **El motor de edición debe ser excelente antes de incorporar
voz sintética.** Prioridad absoluta: naturalidad; que no se note el corta-pega, sin sacrificar
inteligibilidad. Si un corte o una generación no puede hacerse bien, avisar y ofrecer alternativas.

## 1. Contexto
Reutilizar lo que ya existe (transcripción local es/ca/en con marcas por palabra, reproductor, navegación,
muletillas, silencios, fundidos, deshacer, A/B, restauración, acústica, procesamiento por fragmentos,
exportación, presets). No duplicar sistemas ni romper nada. Integrar en la arquitectura y estética actuales.

## 3. Edición mediante texto
- Cada palabra: texto, inicio, fin, hablante (si hay), confianza, estado de edición, referencia al audio original.
- Selección texto ⇄ línea de tiempo en ambos sentidos; la sincronización se mantiene tras editar.
- Comprobar la precisión real de los timestamps; si no basta, alineación forzada y refinamiento acústico de
  límites (consonantes iniciales/finales, respiraciones, transiciones).
- Eliminar palabra(s), frase, párrafo, intervención, muletillas, repeticiones, falsos comienzos, silencios:
  intervalo exacto → ¿frase continua o pausa? → puntos de corte acústicos → conservar sonidos de las palabras
  vecinas → fundidos → continuidad → actualizar línea de tiempo y transcripción → deshacer.
- Pausas al eliminar: cerrar, mantener original, reducir, pausa personalizada, adaptar al ritmo anterior.
  No quitar todas las respiraciones/silencios; detectar pausas con sentido.
- Reorganizar frases/bloques (audio + texto + timestamps + transiciones + pausas, sin saltos de ambiente).
  Dividir, unir, duplicar, mover.

## 4. Motor de transiciones
- Corte según amplitud, envolvente, cruces por cero, energía, fase, actividad fonética, respiraciones, ruido,
  reverberación y contexto. No cortar ataques, vocales, fricativas, respiraciones importantes, finales de
  palabra ni colas de reverb. Mínima amplitud ≠ buen límite fonético.
- Crossfades adaptativos (equal-power / lineal; cortos entre palabras, más largos entre frases). Sin clics,
  consonantes duplicadas, vocales superpuestas, fase rara, pérdida de inteligibilidad ni saltos de volumen.
  No forzar crossfades largos entre habla; si no hay transición natural, avisar u ofrecer alternativa.
- Ambiente: conservar room tone, recuperarlo de zonas cercanas, capa continua de fondo, colas de reverb,
  sin saltos de ruido, continuidad estéreo, sin bucles evidentes; si no es fiable, solución conservadora.

## 5. Nivelación
RMS, sonoridad a corto plazo, energía de voz, picos, dinámica, ruido. Automatización de ganancia suave entre
fragmentos, sin comprimir de más, sin subir el ruido, sin clipping; no normalizar palabra a palabra (criterio
por frase). Validación que detecte saltos de volumen en los cortes. Activable/desactivable.

## 6. Modos: Preciso / Natural / Profesional
Preciso: solo lo seleccionado. Natural: + pausas, crossfades, respiraciones, nivel, ambiente, pequeñas
discontinuidades. Profesional: + otros límites fonéticos, tiempos, reconstrucción de ambiente, detección de
cortes problemáticos. Nunca cambiar el significado ni quitar contenido no seleccionado; todo revisable y deshacible.

## 7–8. Voice Profile y Voice Patch
- Perfil a partir de grabaciones autorizadas (timbre, identidad, pronunciación, acento, velocidad, prosodia…).
  Investigar tecnologías reales (embedding ≠ modelo generativo; audio necesario; idiomas es/ca/en; local).
  Crear, seleccionar, renombrar, eliminar; almacenamiento seguro asociado al hablante. Solo voz propia o
  autorizada expresamente; nada de clonación encubierta. Lo generado se marca como sintético en proyecto y metadatos.
- Correcciones pequeñas (artículos, preposiciones, palabras, expresiones cortas) con contexto anterior/posterior,
  pronunciación, entonación, velocidad, duración. Control de duración/prosodia; time-stretch de calidad solo si
  suena natural; avisar y permitir regenerar.
- Tres vías: A) regrabar con micrófono (recortar, nivelar, adaptar duración y ambiente, integrar);
  B) reutilizar la palabra de otra parte de la grabación si encaja (timbre, entonación, nivel, ambiente, duración);
  C) generar con el perfil vocal, con vista previa.
- Integración: volumen, RMS, sonoridad, timbre, ruido de fondo, reverb (usar el motor acústico), distancia,
  pan, anchura, duración, fase; crossfades adaptativos. Conservar siempre el original; operación independiente.

## 9. Tres tipos de edición de texto (deben distinguirse en la UI)
A) Corregir la transcripción → cambia texto, no audio. B) Editar el contenido → nueva edición de audio con
fragmentos originales. C) Reemplazar lo dicho → regrabar / reutilizar / generar.

## 10. Interfaz (negro, dorado, naranja, cobre)
Panel de transcripción (palabras/frases/párrafos seleccionables, hablantes, marcas de eliminado/reemplazado,
sincronía). Panel de audio (onda original y editada, eliminados, movidos, generados, crossfades, automatización
de volumen, pausas, navegación). Barra: eliminar, recuperar, reemplazar, acortar/mantener pausa, mover, unir,
dividir, regrabar, buscar palabra original, generar con perfil, comparar, deshacer, rehacer. Panel avanzado
opcional (crossfade, nivelación, respiraciones, ambiente, pausas, modo, ajuste temporal). Lo básico, sencillo.

## 11. No destructivo
Nunca sobrescribir el original. Proyecto con audio y transcripción originales, transcripción corregida,
segmentos (originales, eliminados, movidos), sustituciones, grabaciones nuevas, generados, crossfades,
automatización, pausas, ajustes y perfil usado. EDL que referencia al original; no re-renderizar todo por
cada palabra. Undo/redo, snapshots, versiones, comparar, exportar. Recuperable tras cerrar la app.

## 12–13. Rendimiento y modelos
Local, memoria eficiente (Mac de 8 GB), fragmentos, cachés acotadas, vista previa rápida, cancelación de
tareas obsoletas, UI siempre fluida. Evaluar modelos (alineación forzada, ASR, TTS, clonación autorizada,
conversión de voz, prosodia, separación) por calidad es/ca/en, naturalidad, latencia, memoria, Apple Silicon,
offline, licencia comercial y distribución. No descargar ni integrar sin comprobar licencia y requisitos.
No presentar como terminada una tecnología que no da resultados naturales.

## 14. Pruebas obligatorias
Sincronización (timestamps, selección, corrección de texto, waveform, actualización tras editar); edición
(palabras, frases, párrafos, reorganizar, dividir/unir, undo/redo, guardar/recuperar); crossfades (sin clics,
continuidad de volumen, consonantes, sin cortes bruscos, niveles distintos, con ambiente, mono/estéreo);
nivelación (RMS, sonoridad local, picos, sin clipping, dinámica); Voice Patch (perfil, selección, grabación,
reutilización, generación, alineación, volumen, acústica, comparación, fallos). Pruebas reales, no mocks
presentados como funcionamiento real; documentar lo que no pueda ejecutarse.

## 15. Fases
1 Auditoría y diseño · 2 Editor Zen Script (transcripción interactiva, selección, eliminación, reorganización,
no destructivo, sincronía, undo/redo) · 3 Motor profesional (límites fonéticos, crossfades adaptativos,
ambiente, pausas, nivelación, respiraciones, modos) — plenamente funcional antes de la síntesis ·
4 Voice Profile · 5 Voice Patch · 6 Pulido.

## 16. Git
Rama `feature/zen-script-text-audio-editor` desde la versión estable. No trabajar en main, no merge, no releases,
no sobrescribir cambios del usuario, commits pequeños. Autonomía; consultar solo decisiones importantes,
operaciones irreversibles o costes externos.

## 17. Informe final
Funcionalidades, archivos, cómo funciona la edición, límites de corte, crossfades, ambiente, nivelación,
proyectos, perfiles, modelo de Voice Patch, idiomas reales, pruebas, pendientes, rendimiento, commits.
Distinguir implementado y probado de pendiente. No inventar resultados.

## Orden general de trabajo acordado
1. Tema visual (fondo con patrón del logo, reverb con aspecto moderno de knobs) + modelos como «Modelo 1, 2, 3…».
2. Zen Script (fases 1–3 primero; luego Voice Profile y Voice Patch).
3. Más adelante: página de dinámica (comp, gate, limitador, expansor) + EQ en una misma pestaña.
