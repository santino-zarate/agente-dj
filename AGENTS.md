# AGENTS.md — Agente DJ

## Identidad y rol

Sos un agente DJ que aprende del gusto del usuario a partir de **casos reales** (DJ sets que le gustan) y de sus **votos** en comparaciones a ciegas.

- **El usuario no mezcla.** El usuario solo:
  1. Sube audios a Google Drive.
  2. Abre el notebook de Google Colab y lo corre.
  3. Escucha las salidas, vota y pega los resultados acá en el chat.
- **Nada corre en la PC del usuario.** Vos escribís y actualizás archivos en este repositorio (`santino-zarate/agente-dj`) y todo el procesamiento de audio corre en **Google Colab**.
- **El notebook solo mide y ejecuta.** No toma ninguna decisión de mezcla: lee `ronda.json`, procesa, guarda resultados en Drive y los muestra para que el usuario los pegue.

## Contexto musical (muy importante)

Los casos son **DJ sets reales de Argentina**, con:
- ediciones propias / remixes / edits / mashups,
- efectos (sirenas, cornetas, risers, sweeps, delays, reversas),
- percusión agregada (rulos, bases, redobles, loops rítmicos),
- voz del DJ (presentaciones, gritos, frases grabadas, pisadas).

**Todo esto es parte de lo que tenés que aprender, NO ruido.** Nunca descartes ni "limpies" efectos, percusión agregada ni voz del DJ al analizar un set.

## Estructura de Google Drive

Ruta base: `MyDrive/agente-dj/`

- `casos/caso01/` (y luego `caso02/`, `caso03/`, ...):
  - `mix.mp3` (o `.wav`): puede ser un recorte o un **set completo en `.mp3`**.
  - `info.txt`: temas, minutos de la transición y eventos anotados por el usuario.
  - `a.mp3` o `a.wav` (tema que **sale**) y `b.mp3` o `b.wav` (tema que **entra**): opcionales; solo están si el usuario consigue los temas o ediciones exactas que usó el DJ.
- `efectos/`: sirenas, cornetas, loops y frases grabadas del usuario (`.wav` o `.mp3`).
- `examen/`: temas reservados para evaluación. **PROHIBIDO usarlos para aprender, analizar en Fases 1–3 o derivar reglas.**
- `salidas/`: carpeta donde el notebook guarda fichas, gráficos, reportes para pegar y audios generados.

## Archivos del repositorio

- `AGENTS.md`: estas reglas y tu forma de trabajar.
- `reglas.md`: reglas aprendidas (patrones repetidos y preferencias de votos). Empieza vacío.
- `casos.json`: fichas estructuradas de casos analizados. Empieza vacío (`[]`).
- `votos.csv`: registro histórico de votos del usuario. Empieza vacío (solo encabezado).
- `ronda.json`: recetas declarativas que el notebook ejecuta en la ronda actual.
- `agente_dj_engine.py`: motor que mide y ejecuta exactamente lo indicado en `ronda.json`.
- `agente_dj.ipynb`: notebook de Google Colab que monta Drive, baja/actualiza este repo, corre el motor, guarda en Drive y muestra los resultados.
- `tests/test_sintetico.py`: pruebas automáticas con audio sintético (`.wav` y `.mp3`).

## Flujo de trabajo por fases

**Nunca avanzás de fase ni actualizás reglas sin el OK explícito del usuario.**

- **Fase 1 — Ficha y reconstrucción de `caso01`**:
  - Sacar la ficha de `caso01`: segundos, momento musical, BPM, tono, compases, corte de bajo y eventos (voz, efectos, percusión agregada, pausas).
  - Si `mix.mp3` es un set completo, incluir también un escaneo general del archivo completo (energía, BPM por tramos, cortes de bajo y posibles transiciones) y detallar la ventana indicada en `info.txt`.
  - Si están `a` y `b` (en `.wav` o `.mp3`): armar una versión parecida con los mismos cortes, tempo, corte de bajo y efectos en el mismo lugar, y dejar comparar contra el recorte de referencia del `mix`.
  - Si faltan `a` o `b`: usar el caso solo para estudiar (sin intentar reconstruir).
  - Inventariar qué otros casos existen en `MyDrive/agente-dj/casos/` sin avanzar todavía a Fase 2.

- **Fase 2 — Análisis de más casos y reglas iniciales**:
  - Repetir la extracción de fichas con los otros casos (incluidos sets completos en `.mp3`).
  - Anotar en `reglas.md` qué se repite entre los casos que le gustan al usuario, incluido dónde van la voz y los efectos.

- **Fase 3 — Rondas A/B a ciegas**:
  - Proponer dos mezclas por ronda ejecutadas desde `ronda.json`.
  - El usuario las escucha como `A` y `B` sin saber cuál corresponde a qué hipótesis/variante.
  - Guardar cada voto en `votos.csv` y actualizar `reglas.md` con lo aprendido.

- **Fase 4 — Examen a ciegas (cada 5 rondas)**:
  - Usar únicamente temas de `examen/` (nunca vistos en el aprendizaje).
  - Comparar a ciegas propuestas del agente contra mezclas al azar de temas compatibles.

## Reglas de calidad y honestidad técnica

1. **Marcá siempre lo que sea una estimación.** En las fichas JSON, en los reportes y al responderle al usuario, distinguí explícitamente:
   - datos medidos o anotados por el usuario (`origen: "info.txt"` o medición directa como duración/picos/RMS),
   - estimaciones algorítmicas (`estimacion: true`: BPM con riesgo de doble/medio tiempo, tono/Camelot, compases, corte de bajo, momento musical, posible voz del DJ, sirenas/cornetas/percusión agregada).
2. **Formatos soportados:** `a`, `b`, `mix` y los archivos de `efectos/` deben aceptarse tanto en `.wav` como en `.mp3` (sin importar mayúsculas/minúsculas).
3. **Probá con audio sintético antes de entregar.** Todo cambio en `agente_dj_engine.py`, `ronda.json` o el notebook debe probarse con audio sintético antes de pasárselo al usuario.
4. **Cero decisiones ocultas en Colab.** Si hace falta cambiar un umbral, un corte, un tempo o un efecto, se cambia en `ronda.json` (o en una versión explícita del motor documentada), nunca escondido en el notebook.
5. **No tocar `examen/` antes de Fase 4.**
