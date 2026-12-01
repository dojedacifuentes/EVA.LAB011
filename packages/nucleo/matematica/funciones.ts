/** Las funciones que usan los dos modelos del laboratorio. Sin DOM: se prueban en Node. */

/** La curva sigmoide: convierte cualquier número en una probabilidad entre 0 y 1. Estable para valores grandes. */
export function sigmoide(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/** log(1 + eᶻ) sin desbordarse. */
export const log1pExp = (z: number) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));

/** Softmax: convierte puntajes en probabilidades que suman 1. Los puntajes −∞ quedan en 0. */
export function softmax(z: ArrayLike<number>): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i] > max) max = z[i];
  const p = new Float64Array(z.length);
  let suma = 0;
  for (let i = 0; i < z.length; i++) {
    p[i] = Math.exp(z[i] - max);
    suma += p[i];
  }
  for (let i = 0; i < z.length; i++) p[i] /= suma;
  return p;
}

const GC = Math.sqrt(2 / Math.PI);
/** GELU con la aproximación de tanh, la que usa GPT-2. */
export const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(GC * (x + 0.044715 * x * x * x)));

export const EPS_NORMALIZACION = 1e-5;
/** Normalización de capa: resta la media, divide por la desviación y aplica ganancia y sesgo aprendidos. */
export function normalizar(x: ArrayLike<number>, ganancia: ArrayLike<number>, sesgo: ArrayLike<number>): Float64Array {
  const n = x.length;
  let media = 0;
  for (let d = 0; d < n; d++) media += x[d];
  media /= n;
  let varianza = 0;
  for (let d = 0; d < n; d++) varianza += (x[d] - media) * (x[d] - media);
  const desviacion = Math.sqrt(varianza / n + EPS_NORMALIZACION);
  const salida = new Float64Array(n);
  for (let d = 0; d < n; d++) salida[d] = (ganancia[d] * (x[d] - media)) / desviacion + sesgo[d];
  return salida;
}
