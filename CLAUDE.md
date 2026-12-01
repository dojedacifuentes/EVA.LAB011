# EVA Labs · laboratorios interactivos

Sitio estático (Vite + TypeScript, sin servidor) que se publica en Vercel y se enlaza desde el laboratorio de
aldunate.vercel.app. El propietario no es programador: explicar sin jerga y **no publicar (Vercel) sin su «sí»**.
El plan maestro del Lab 001 (1-dic-2026, nueve fases) lo tiene el propietario; las decisiones tomadas, al final de este archivo.

## Dónde está cada cosa

| Qué | Dónde |
|---|---|
| Matemática pura, sin DOM (se prueba en Node) | `packages/nucleo/` (`matematica/`, `motores/`, `estado/registro.ts`) |
| Plantillas de las frases de EVA | `packages/narrativa/plantillas.ts` |
| Isotipo de EVA | `packages/eva-ui/isotipo.ts` (geometría de eva.proyecto01) |
| Lab 001: datos, guion, vista | `labs/001-dentro-de-la-maquina/` |
| Referencia independiente en Python | `referencia/` → `pruebas/fixtures/` |
| Pruebas | `pruebas/*.test.ts` (Vitest) |

## Reglas

- **Una cosa a la vez** (pedido del propietario, 1-dic-2026: «zoom en las secciones, que no se vea todo»). El banco
  de pruebas es un «mundo» con estaciones (correo, neurona, curva, salida, muro) y una cámara que enfoca una sola
  (`encuadrar` en `main.ts`: traslación y escala por CSS). El guion (`guion/p1.ts`) va por **pasos**: cada paso es una
  frase de EVA con su `foco`; primero se explica, y los botones para actuar sólo aparecen en el último paso. Los
  gráficos aparecen cuando EVA los presenta (muro desde el momento 2, curva desde el 3). No volver a un tablero con
  todo a la vista.
- **Nada se inventa en pantalla.** La vista sólo lee lo que calcula `p1/estado.ts` (`derivar`). EVA sólo dice
  cifras que entrega el estado; si cambias una frase del guion, corre las pruebas.
- **El estado es el registro de acciones.** Lo único que se guarda (localStorage `eva-labs:001:p1:v1`) es la lista
  de acciones; todo lo demás se recalcula. Rebobinar = recalcular hasta la acción n. `reducir` debe seguir puro.
- **Lo generado no se edita a mano:** `datos/minigpt/*.json` (sale de `referencia/entrenar.py`) y
  `pruebas/fixtures/filtro.json`, `minigpt.json` (salen de `referencia/generar_fixtures.py`). Si cambias un correo
  de `datos/correos.json` o una palabra vacía, corre `npm run referencia` o las pruebas fallan.
- `referencia/entrenar_original.py` y `nombres.txt` son copia sin cambios del repositorio `simulador-red-neuronal`
  (en este PC: `Desktop\NATY,PROYECTO01\simulador-red-neuronal`). El entrenamiento reproducido debe dar pesos
  idénticos a `pruebas/fixtures/pesos-clase-1.json`.
- Gramática visual: lo sólido y opaco = parámetros aprendidos; la luz = valores calculados para la entrada; tono
  frío = negativo (NO SPAM), cálido = positivo (SPAM). Identidad: la del laboratorio de Aldunate (fondo `#10151d`,
  luz `#6fdbd4`, IBM Plex Sans y Mono). Máximo dos familias de letra.
- El corpus está calibrado: con los 12 correos del visitante la máquina acierta 32/40; con los 52, 36/40; los tres
  experimentos de «enseñar mal» la bajan a 4, 21 y 24. Una prueba lo vigila.
- Al terminar un cambio visible: revisar en el navegador a 1280×800 y a 375 px.

## Decisiones del propietario (1-dic-2026)

Regresión logística en el Prototipo 01 (Bayes ingenuo sólo en modo docente); en el Prototipo 02 el entrenamiento va
al final; transición «la neurona se multiplica»; capítulos con ruta corta de 15 minutos; sin voz ni vuelo libre de
cámara en la primera versión; los correos los escribe Claude y él revisa el criterio. Orden de construcción:
primero plano (2D), después 3D con Three.js.

## Estado

Hechas las fases 0 a 3 del plan (reproducción del entrenamiento con fotos, núcleo matemático verificado, corpus,
Prototipo 01 jugable en plano). Pendiente: retropropagación del mini-GPT en TypeScript (para «un paso de
entrenamiento diseccionado»), fase 4 (escenario 3D del Prototipo 01), fases 5-7 (Prototipo 02 y transición),
fase 8 (pulido, accesibilidad con lector de pantalla, modo transmisión).
