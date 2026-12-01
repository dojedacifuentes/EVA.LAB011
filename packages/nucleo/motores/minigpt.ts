/**
 * El mini-GPT de nombres: una pasada completa con todos sus valores intermedios (la «traza»). Misma arquitectura que
 * GPT-2 a escala de juguete: normalización antes de cada etapa, atención causal con varios cabezales, neuronas con
 * GELU, conexiones residuales y la tabla de letras compartida entre la entrada y la salida.
 *
 * Los pesos no se importan aquí: se pasan como argumento, así el mismo código sirve para el modelo final y para las
 * fotos del entrenamiento. Sin DOM: se prueba en Node contra la referencia en Python.
 */
import { gelu, normalizar, softmax } from '../matematica/funciones';

export interface Cfg {
  /** Letras del vocabulario. */ V: number;
  /** Posiciones de contexto. */ T: number;
  /** Números por letra. */ D: number;
  /** Cabezales de atención. */ H: number;
  /** Bloques. */ L: number;
  /** Neuronas por bloque. */ M: number;
}

export interface PesosBloque {
  ln1g: number[]; ln1b: number[];
  /** [D][3·D]: las proyecciones Query, Key y Value, una al lado de la otra. */ wqkv: number[][]; bqkv: number[];
  /** [D][D] */ wo: number[][]; bo: number[];
  ln2g: number[]; ln2b: number[];
  /** [D][M]: los pesos de entrada de cada neurona, por columnas. */ wfc: number[][]; bfc: number[];
  /** [M][D]: lo que cada neurona escribe de vuelta. */ wpr: number[][]; bpr: number[];
}

export interface PesosGPT {
  cfg: Cfg;
  vocab: string;
  /** [V][D] */ wte: number[][];
  /** [T][D] */ wpe: number[][];
  lnfg: number[]; lnfb: number[];
  bloques: PesosBloque[];
}

/** Un cambio temporal para experimentar: no toca los pesos, viaja con la pasada. */
export type Modificacion =
  | { tipo: 'apagar'; bloque: number; neurona: number }
  | { tipo: 'peso-entrada'; bloque: number; neurona: number; entrada: number; valor: number };

type Vec = Float64Array;

export interface TrazaBloque {
  /** [pos][D] lo que lee la atención, tras normalizar. */ norm1: Vec[];
  /** [cabezal][pos][D/H] */ q: Vec[][]; k: Vec[][]; v: Vec[][];
  /** [cabezal][i][j] q·k/√(D/H); −∞ donde la máscara causal impide mirar (j > i). */ puntajes: Vec[][];
  /** [cabezal][i][j] softmax de los puntajes: cuánto mira la posición i a la j. */ atencion: Vec[][];
  /** [pos][D] los Values mezclados, cabezal tras cabezal. */ mezcla: Vec[];
  /** [pos][D] lo que la atención suma al carril. */ aporteAtencion: Vec[];
  /** [pos][D] el carril después de la atención. */ trasAtencion: Vec[];
  /** [pos][D] lo que leen las neuronas, tras normalizar. */ norm2: Vec[];
  /** [pos][M] suma ponderada más sesgo de cada neurona. */ pre: Vec[];
  /** [pos][M] GELU(pre): la activación. */ act: Vec[];
  /** [pos][D] lo que las neuronas suman al carril. */ aporteNeuronas: Vec[];
  /** [pos][D] el carril después de las neuronas. */ trasNeuronas: Vec[];
}

export interface TrazaGPT {
  tokens: number[];
  /** [pos][D] la fila de la tabla de letras. */ letra: Vec[];
  /** [pos][D] la fila de la tabla de posiciones. */ posicion: Vec[];
  /** [pos][D] letra + posición: lo que entra al carril. */ entrada: Vec[];
  bloques: TrazaBloque[];
  /** [pos][D] */ normFinal: Vec[];
  /** [pos][V] un puntaje por letra. */ logits: Vec[];
  /** [V] softmax de los logits de la última posición: la probabilidad de cada letra como siguiente. */ probabilidades: Vec;
}

export const contarParametros = (p: PesosGPT): number => {
  const cuenta = (a: unknown): number => (Array.isArray(a) ? a.reduce((s: number, x) => s + cuenta(x), 0) : 1);
  return cuenta(p.wte) + cuenta(p.wpe) + cuenta(p.lnfg) + cuenta(p.lnfb) + p.bloques.reduce((s, b) => s + Object.values(b).reduce((q, a) => q + cuenta(a), 0), 0);
};

/** Qué puede leer el modelo: minúsculas sin tilde (la ñ se conserva). Devuelve null si hay un carácter fuera del vocabulario. */
export function codificar(p: PesosGPT, texto: string): number[] | null {
  const tokens = [0];
  for (const ch of texto) {
    const t = p.vocab.indexOf(ch);
    if (t <= 0) return null;
    tokens.push(t);
  }
  return tokens;
}

export const decodificar = (p: PesosGPT, tokens: readonly number[]) => tokens.slice(1).map((t) => p.vocab[t]).join('');

/** Una pasada. tokens: los identificadores del texto; el primero siempre es 0 (el marcador de inicio). */
export function pasada(p: PesosGPT, tokens: readonly number[], mods: readonly Modificacion[] = []): TrazaGPT {
  const { V, T, D, H, L, M } = p.cfg;
  const DH = D / H;
  const n = tokens.length;
  if (n < 1 || n > T) throw new Error(`El contexto admite de 1 a ${T} posiciones`);
  const letra = tokens.map((t) => Float64Array.from(p.wte[t]));
  const posicion = tokens.map((_, i) => Float64Array.from(p.wpe[i]));
  const entrada = letra.map((v, i) => v.map((x, d) => x + posicion[i][d]));
  let x = entrada;
  const bloques: TrazaBloque[] = [];
  for (let b = 0; b < L; b++) {
    const P = p.bloques[b];
    const norm1 = x.map((v) => normalizar(v, P.ln1g, P.ln1b));
    const qkv = norm1.map((v) => {
      const o = Float64Array.from(P.bqkv);
      for (let d = 0; d < D; d++) for (let j = 0; j < 3 * D; j++) o[j] += v[d] * P.wqkv[d][j];
      return o;
    });
    const parte = (cual: number, h: number) => qkv.map((o) => o.slice(cual * D + h * DH, cual * D + (h + 1) * DH));
    const q: Vec[][] = [], k: Vec[][] = [], v: Vec[][] = [], puntajes: Vec[][] = [], atencion: Vec[][] = [];
    const mezcla = x.map(() => new Float64Array(D));
    for (let h = 0; h < H; h++) {
      q.push(parte(0, h)); k.push(parte(1, h)); v.push(parte(2, h));
      const ph: Vec[] = [], ah: Vec[] = [];
      for (let i = 0; i < n; i++) {
        const fila = new Float64Array(n).fill(-Infinity);
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < DH; e++) s += q[h][i][e] * k[h][j][e];
          fila[j] = s / Math.sqrt(DH);
        }
        const a = softmax(fila);
        ph.push(fila); ah.push(a);
        for (let j = 0; j <= i; j++) for (let e = 0; e < DH; e++) mezcla[i][h * DH + e] += a[j] * v[h][j][e];
      }
      puntajes.push(ph); atencion.push(ah);
    }
    const aporteAtencion = mezcla.map((y) => {
      const o = Float64Array.from(P.bo);
      for (let d = 0; d < D; d++) for (let j = 0; j < D; j++) o[j] += y[d] * P.wo[d][j];
      return o;
    });
    const trasAtencion = x.map((v, i) => v.map((s, d) => s + aporteAtencion[i][d]));
    const norm2 = trasAtencion.map((v) => normalizar(v, P.ln2g, P.ln2b));
    const pesoEntrada = (d: number, m: number) => {
      for (const mod of mods) if (mod.tipo === 'peso-entrada' && mod.bloque === b && mod.neurona === m && mod.entrada === d) return mod.valor;
      return P.wfc[d][m];
    };
    const hayPesos = mods.some((mod) => mod.tipo === 'peso-entrada' && mod.bloque === b);
    const pre = norm2.map((v) => {
      const o = Float64Array.from(P.bfc);
      for (let d = 0; d < D; d++) for (let m = 0; m < M; m++) o[m] += v[d] * (hayPesos ? pesoEntrada(d, m) : P.wfc[d][m]);
      return o;
    });
    const act = pre.map((o) => o.map(gelu));
    for (const mod of mods) if (mod.tipo === 'apagar' && mod.bloque === b) for (const a of act) a[mod.neurona] = 0;
    const aporteNeuronas = act.map((a) => {
      const o = Float64Array.from(P.bpr);
      for (let m = 0; m < M; m++) for (let d = 0; d < D; d++) o[d] += a[m] * P.wpr[m][d];
      return o;
    });
    const trasNeuronas = trasAtencion.map((v, i) => v.map((s, d) => s + aporteNeuronas[i][d]));
    bloques.push({ norm1, q, k, v, puntajes, atencion, mezcla, aporteAtencion, trasAtencion, norm2, pre, act, aporteNeuronas, trasNeuronas });
    x = trasNeuronas;
  }
  const normFinal = x.map((v) => normalizar(v, p.lnfg, p.lnfb));
  const logits = normFinal.map((f) => {
    const o = new Float64Array(V);
    for (let t = 0; t < V; t++) for (let d = 0; d < D; d++) o[t] += f[d] * p.wte[t][d];
    return o;
  });
  return { tokens: [...tokens], letra, posicion, entrada, bloques, normFinal, logits, probabilidades: softmax(logits[n - 1]) };
}

/** Lee un valor de la traza por su dirección, por ejemplo «bloques.0.atencion.1.4.2». */
export function leer(traza: TrazaGPT, direccion: string): number | Vec | undefined {
  let actual: unknown = traza;
  for (const parte of direccion.split('.')) {
    if (actual === null || typeof actual !== 'object') return undefined;
    actual = (actual as Record<string, unknown>)[parte];
  }
  return typeof actual === 'number' || actual instanceof Float64Array ? actual : undefined;
}
