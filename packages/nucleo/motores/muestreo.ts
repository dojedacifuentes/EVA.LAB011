/**
 * Cómo se elige la letra siguiente a partir de los puntajes. Nada de esto cambia los pesos del modelo: es
 * configuración de la generación. Sin DOM.
 */
import { type Azar, azar, sortear } from '../matematica/azar';
import { softmax } from '../matematica/funciones';
import { type Modificacion, type PesosGPT, type TrazaGPT, decodificar, pasada } from './minigpt';

export interface OpcionesMuestreo {
  /** 1 = la distribución del modelo; menor que 1 la afila; mayor la aplana. */ temperatura?: number;
  /** Sólo las k letras más probables. */ topK?: number;
  /** Sólo las letras más probables hasta acumular esta probabilidad. */ topP?: number;
  /** Siempre la más probable, sin sorteo. */ voraz?: boolean;
}

/** La distribución de la que realmente se sortea, y qué letras quedaron fuera. */
export function distribucion(logits: ArrayLike<number>, o: OpcionesMuestreo = {}): { probabilidades: Float64Array; fuera: boolean[] } {
  const n = logits.length;
  const T = o.temperatura ?? 1;
  const orden = Array.from({ length: n }, (_, i) => i).sort((a, b) => logits[b] - logits[a] || a - b);
  const fuera = new Array<boolean>(n).fill(false);
  if (o.voraz || T <= 0) {
    const p = new Float64Array(n);
    p[orden[0]] = 1;
    return { probabilidades: p, fuera: fuera.map((_, i) => i !== orden[0]) };
  }
  const p = softmax(Float64Array.from(logits, (z) => z / T));
  if (o.topK !== undefined && o.topK >= 1) for (const i of orden.slice(Math.floor(o.topK))) fuera[i] = true;
  if (o.topP !== undefined && o.topP < 1) {
    // Sobre lo que dejó top-k, renormalizado: se conservan las letras hasta cruzar la probabilidad acumulada.
    const vivas = orden.filter((i) => !fuera[i]);
    const total = vivas.reduce((s, i) => s + p[i], 0);
    let acumulado = 0;
    for (const i of vivas) {
      if (acumulado >= o.topP) fuera[i] = true;
      acumulado += p[i] / total;
    }
  }
  let suma = 0;
  for (let i = 0; i < n; i++) suma += fuera[i] ? 0 : p[i];
  return { probabilidades: p.map((v, i) => (fuera[i] ? 0 : v / suma)), fuera };
}

export interface PasoGeneracion {
  traza: TrazaGPT;
  probabilidades: Float64Array;
  fuera: boolean[];
  /** La letra elegida (0 = fin). */ token: number;
}

export interface Generacion {
  texto: string;
  pasos: PasoGeneracion[];
  /** Terminó porque salió el marcador de fin, o porque se llenó el contexto. */ fin: 'marcador' | 'contexto';
}

/** Genera letra por letra desde un comienzo (tokens con el 0 inicial). La misma semilla da el mismo resultado. */
export function generar(p: PesosGPT, comienzo: readonly number[], o: OpcionesMuestreo = {}, semilla: number | Azar = 1, mods: readonly Modificacion[] = []): Generacion {
  const r = typeof semilla === 'number' ? azar(semilla) : semilla;
  const tokens = [...comienzo];
  const pasos: PasoGeneracion[] = [];
  let fin: Generacion['fin'] = 'contexto';
  while (tokens.length < p.cfg.T) {
    const traza = pasada(p, tokens, mods);
    const { probabilidades, fuera } = distribucion(traza.logits[tokens.length - 1], o);
    const token = sortear(r, probabilidades);
    pasos.push({ traza, probabilidades, fuera, token });
    if (token === 0) {
      fin = 'marcador';
      break;
    }
    tokens.push(token);
  }
  return { texto: decodificar(p, tokens), pasos, fin };
}
