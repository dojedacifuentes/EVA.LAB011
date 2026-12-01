# EVA Labs

Laboratorios interactivos de EVA para entender, tocando, cómo funcionan los modelos de inteligencia artificial.
Todo se calcula en el navegador de quien lo visita: no hay servidor, cuentas ni datos que salgan del equipo.

## EVA Lab 001 · Dentro de la máquina

1. **Prototipo 01 · Una máquina que aprende** (listo, en plano): el visitante etiqueta correos y entrena una sola
   neurona (regresión logística) que separa spam de no spam. Seis momentos: el primer dato, entrenamiento
   progresivo, el primer desafío, ¿por qué ocurrió?, enseñar mal a una máquina y el cierre.
2. **Prototipo 02 · Una máquina que genera lenguaje** (motor listo y verificado; falta la parte visible): un
   transformer real de 7.232 parámetros que completa nombres, letra por letra.

El plan maestro («EVA LAB 001 — Dentro de la máquina · Plan maestro», 1-dic-2026) lo tiene el propietario.

## Órdenes

```bash
npm install
npm run dev          # http://localhost:5173
npm run check        # tipos + pruebas + compilación: obligatorio antes de subir
npm run referencia   # (Python + NumPy) reproduce el entrenamiento y regenera las salidas de referencia
```

Modo docente: agregar `?docente` a la dirección (y `&momento=4` para abrir directo un momento).

## Honestidad del laboratorio

- Los correos son inventados; el criterio con que se etiquetaron está en `labs/001-dentro-de-la-maquina/datos/correos.json`.
- Las frases de EVA las escribió el equipo: no las produce un modelo. Sus cifras salen del modelo real
  (`packages/narrativa/plantillas.ts` falla si una frase pide un dato que el estado no entrega).
- Cada número en pantalla se compara, en las pruebas, con una implementación independiente en Python
  (`referencia/`). Los pesos del mini-GPT son idénticos a los publicados en la clase 1 y el entrenamiento es
  reproducible (`labs/001-dentro-de-la-maquina/datos/minigpt/manifiesto.json`).
