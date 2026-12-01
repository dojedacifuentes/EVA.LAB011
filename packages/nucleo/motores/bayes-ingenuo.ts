/**
 * Bayes ingenuo, para comparar en el modo docente: en vez de ajustar pesos por error, cuenta en cuántos correos de
 * cada clase aparece cada palabra. Devuelve lo mismo que la regresión logística (sesgo y un «peso» por palabra), así
 * que se usa con inferirRL y evaluar. Sus pesos son razones de frecuencias suavizadas (Laplace), no parámetros
 * ajustados. Sin DOM.
 */
import type { Ejemplo, ModeloRL } from './regresion-logistica';

export function entrenarBayes(ejemplos: readonly Ejemplo[], alfa = 1): Pick<ModeloRL, 'sesgo' | 'pesos' | 'ejemplos'> {
  const cuenta = [new Map<string, number>(), new Map<string, number>()];
  const total = [0, 0];
  const n = [0, 0];
  const vocabulario = new Set<string>();
  for (const e of ejemplos) {
    const c = e.spam ? 1 : 0;
    n[c]++;
    for (const p of new Set(e.palabras)) {
      cuenta[c].set(p, (cuenta[c].get(p) ?? 0) + 1);
      total[c]++;
      vocabulario.add(p);
    }
  }
  const V = vocabulario.size;
  const pesos = new Map<string, number>();
  for (const p of vocabulario) {
    const spam = ((cuenta[1].get(p) ?? 0) + alfa) / (total[1] + alfa * V);
    const no = ((cuenta[0].get(p) ?? 0) + alfa) / (total[0] + alfa * V);
    pesos.set(p, Math.log(spam) - Math.log(no));
  }
  const sesgo = Math.log((n[1] + alfa) / (n[0] + alfa));
  return { sesgo, pesos, ejemplos: ejemplos.length };
}
