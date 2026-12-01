/** Generador de números al azar con semilla (mulberry32): la misma semilla da siempre la misma secuencia. */
export interface Azar {
  /** Un número en [0, 1). */
  (): number;
}

export function azar(semilla: number): Azar {
  let a = semilla >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Un entero en [0, n). */
export const entero = (r: Azar, n: number) => Math.floor(r() * n);

/** Un elemento de la lista. */
export const elegir = <T>(r: Azar, lista: readonly T[]): T => lista[entero(r, lista.length)];

/** Un índice sorteado según las probabilidades (que suman 1). */
export function sortear(r: Azar, probabilidades: ArrayLike<number>): number {
  const u = r();
  let acumulado = 0;
  let ultimo = 0;
  for (let i = 0; i < probabilidades.length; i++) {
    if (probabilidades[i] <= 0) continue;
    acumulado += probabilidades[i];
    ultimo = i;
    if (u < acumulado) return i;
  }
  return ultimo;
}
