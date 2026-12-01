/**
 * Regresión logística: una sola neurona. p(spam) = σ(sesgo + suma de los pesos de las palabras presentes).
 *
 * Se entrena desde cero cada vez, hasta converger, minimizando
 *   Σ [ log(1 + eᶻ) − y·z ]  +  (λ/2)·(sesgo² + Σ peso²)
 * La regularización (también sobre el sesgo) hace que haya una única solución con cualquier conjunto de datos, incluso
 * con un solo ejemplo: el resultado no depende del orden en que se etiquetó. Sin DOM.
 */
import { log1pExp, sigmoide } from '../matematica/funciones';
import { resolverSimetrica } from '../matematica/lineal';

export interface Ejemplo {
  /** Las palabras presentes (ver texto.ts). */
  palabras: readonly string[];
  spam: boolean;
}

export interface ModeloRL {
  sesgo: number;
  /** Un peso por cada palabra vista en el entrenamiento. Las demás no tienen peso: aportan 0. */
  pesos: ReadonlyMap<string, number>;
  lambda: number;
  ejemplos: number;
  /** Pasos de Newton que tomó converger. */
  iteraciones: number;
  /** El valor final de lo que se minimiza. */
  perdida: number;
}

export const LAMBDA = 1;

export function entrenarRL(ejemplos: readonly Ejemplo[], lambda = LAMBDA): ModeloRL {
  const n = ejemplos.length;
  const indice = new Map<string, number>();
  const X: number[][] = ejemplos.map((e) =>
    [...new Set(e.palabras)].map((p) => {
      let i = indice.get(p);
      if (i === undefined) indice.set(p, (i = indice.size));
      return i;
    }),
  );
  const d = indice.size;
  const y = ejemplos.map((e) => (e.spam ? 1 : 0));
  let w = new Float64Array(d);
  let b = 0;
  let iteraciones = 0;

  const zDe = (w: Float64Array, b: number) => X.map((fila) => fila.reduce((s, f) => s + w[f], b));
  const perdidaDe = (w: Float64Array, b: number) => {
    const z = zDe(w, b);
    let L = (lambda / 2) * b * b;
    for (let j = 0; j < d; j++) L += (lambda / 2) * w[j] * w[j];
    for (let i = 0; i < n; i++) L += log1pExp(z[i]) - y[i] * z[i];
    return L;
  };

  if (n > 0) {
    // Cuántas características comparten dos ejemplos (más 1 por el sesgo, que todos tienen).
    const conjuntos = X.map((fila) => new Set(fila));
    const G = X.map((fi) => X.map((_, j) => 1 + fi.reduce((s, f) => s + (conjuntos[j].has(f) ? 1 : 0), 0)));
    let L = perdidaDe(w, b);
    for (; iteraciones < 80; iteraciones++) {
      const z = zDe(w, b);
      const p = z.map(sigmoide);
      const gw = Float64Array.from(w, (v) => lambda * v);
      let gb = lambda * b;
      for (let i = 0; i < n; i++) {
        const e = p[i] - y[i];
        gb += e;
        for (const f of X[i]) gw[f] += e;
      }
      let norma = Math.abs(gb);
      for (let j = 0; j < d; j++) norma = Math.max(norma, Math.abs(gw[j]));
      if (norma < 1e-11) break;
      // Paso de Newton, (λI + XᵀSX)·δ = g, resuelto en el espacio de los n ejemplos (identidad de Woodbury).
      const r = p.map((pi) => Math.sqrt(pi * (1 - pi)));
      const A = G.map((fila, i) => Float64Array.from(fila, (g, j) => r[i] * g * r[j] + (i === j ? lambda : 0)));
      const u = Float64Array.from(X, (fila, i) => r[i] * fila.reduce((s, f) => s + gw[f], gb));
      const t = resolverSimetrica(A, u);
      const dw = Float64Array.from(gw);
      let db = gb;
      for (let i = 0; i < n; i++) {
        const c = r[i] * t[i];
        db -= c;
        for (const f of X[i]) dw[f] -= c;
      }
      let pendiente = (gb * db) / lambda;
      for (let j = 0; j < d; j++) pendiente += (gw[j] * dw[j]) / lambda;
      // Si el paso completo no baja lo suficiente, se acorta.
      let paso = 1;
      for (;;) {
        const w2 = Float64Array.from(w, (v, j) => v - (paso * dw[j]) / lambda);
        const b2 = b - (paso * db) / lambda;
        const L2 = perdidaDe(w2, b2);
        if (L2 <= L - 1e-4 * paso * pendiente || paso < 1e-10) {
          w = w2;
          b = b2;
          L = L2;
          break;
        }
        paso /= 2;
      }
    }
  }
  const pesos = new Map<string, number>();
  for (const [palabra, i] of indice) pesos.set(palabra, w[i]);
  return { sesgo: b, pesos, lambda, ejemplos: n, iteraciones, perdida: perdidaDe(w, b) };
}

export interface Contribucion {
  palabra: string;
  /** Lo que aporta a z: su peso, o 0 si la máquina nunca vio la palabra. */
  aporte: number;
  conocida: boolean;
}

export interface Inferencia {
  sesgo: number;
  contribuciones: Contribucion[];
  /** sesgo + suma de los aportes. */
  z: number;
  /** σ(z): la probabilidad estimada de spam. */
  p: number;
  spam: boolean;
}

/** Usa el modelo sin cambiarlo. La descomposición es exacta: z es la suma del sesgo y de los aportes. */
export function inferirRL(modelo: Pick<ModeloRL, 'sesgo' | 'pesos'>, palabras: readonly string[]): Inferencia {
  const contribuciones = [...new Set(palabras)].map((palabra) => {
    const peso = modelo.pesos.get(palabra);
    return { palabra, aporte: peso ?? 0, conocida: peso !== undefined };
  });
  const z = contribuciones.reduce((s, c) => s + c.aporte, modelo.sesgo);
  const p = sigmoide(z);
  return { sesgo: modelo.sesgo, contribuciones, z, p, spam: p >= 0.5 };
}

export interface Confusion {
  /** Spam marcado como spam. */
  vp: number;
  /** Correo legítimo marcado como spam (falso positivo). */
  fp: number;
  /** Correo legítimo que pasó (verdadero negativo). */
  vn: number;
  /** Spam que pasó (falso negativo). */
  fn: number;
  aciertos: number;
  total: number;
}

export function evaluar(modelo: Pick<ModeloRL, 'sesgo' | 'pesos'>, ejemplos: readonly Ejemplo[]): Confusion & { predicciones: Inferencia[] } {
  const c = { vp: 0, fp: 0, vn: 0, fn: 0, aciertos: 0, total: ejemplos.length };
  const predicciones = ejemplos.map((e) => {
    const r = inferirRL(modelo, e.palabras);
    if (r.spam && e.spam) c.vp++;
    else if (r.spam && !e.spam) c.fp++;
    else if (!r.spam && !e.spam) c.vn++;
    else c.fn++;
    return r;
  });
  c.aciertos = c.vp + c.vn;
  return { ...c, predicciones };
}
