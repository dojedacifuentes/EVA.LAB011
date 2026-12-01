import { describe, expect, it } from 'vitest';
import { entrenarBayes } from '@nucleo/motores/bayes-ingenuo';
import { type Ejemplo, entrenarRL, evaluar, inferirRL } from '@nucleo/motores/regresion-logistica';
import { palabras } from '@nucleo/motores/texto';
import { EVALUACION, EXPERIMENTOS, OTROS, VISITANTE, comoEjemplo, textoDe } from '@lab001/datos/correos';
import ref from './fixtures/filtro.json';

const CERCA = 1e-9;
const todos = [...VISITANTE, ...OTROS];
const base = todos.map(comoEjemplo);
const evaluacion = EVALUACION.map(comoEjemplo);
const casos: Record<string, Ejemplo[]> = {
  uno: base.slice(0, 1),
  dos: base.slice(0, 2),
  visitante: base.slice(0, 12),
  todos: base,
  invertido: EXPERIMENTOS.invertir.aplicar(base, todos),
  desbalanceado: EXPERIMENTOS.desbalancear.aplicar(base, todos),
  sesgado: EXPERIMENTOS.sesgar.aplicar(base, todos),
};
interface CasoRef {
  n: number;
  modelo: { sesgo: number; pesos: Record<string, number> };
  z: number[];
  aciertos: number;
  fp: number;
  fn: number;
  bayes: { sesgo: number; pesos: Record<string, number> };
  z_bayes: number[];
  aciertos_bayes: number;
}
const referencia = ref.casos as unknown as Record<string, CasoRef>;

describe('características', () => {
  it('saca las mismas palabras que la referencia en Python', () => {
    for (const c of [...todos, ...EVALUACION]) expect(palabras(textoDe(c)), c.id).toEqual((ref.palabras as Record<string, string[]>)[c.id]);
  });
  it('ningún correo se repite entre aprender y medir', () => {
    const textos = [...todos, ...EVALUACION].map(textoDe);
    expect(new Set(textos).size).toBe(textos.length);
    expect([VISITANTE.length, OTROS.length, EVALUACION.length]).toEqual([12, 40, 40]);
  });
});

describe('regresión logística contra NumPy', () => {
  for (const [nombre, ejemplos] of Object.entries(casos)) {
    it(nombre, () => {
      const r = referencia[nombre];
      expect(ejemplos.length).toBe(r.n);
      const m = entrenarRL(ejemplos);
      expect(Math.abs(m.sesgo - r.modelo.sesgo)).toBeLessThan(CERCA);
      expect(m.pesos.size).toBe(Object.keys(r.modelo.pesos).length);
      for (const [p, w] of m.pesos) expect(Math.abs(w - r.modelo.pesos[p]), p).toBeLessThan(CERCA);
      const e = evaluar(m, evaluacion);
      e.predicciones.forEach((x, i) => expect(Math.abs(x.z - r.z[i])).toBeLessThan(CERCA));
      expect([e.aciertos, e.fp, e.fn]).toEqual([r.aciertos, r.fp, r.fn]);
    });
  }
  it('la curva de aprendizaje (reentrenar con los primeros n ejemplos) es la de la referencia', () => {
    const curva = base.map((_, i) => evaluar(entrenarRL(base.slice(0, i + 1)), evaluacion).aciertos);
    expect(curva).toEqual(ref.curva);
  });
  it('el orden de los ejemplos no cambia el resultado', () => {
    const a = entrenarRL(base);
    const b = entrenarRL([...base].reverse());
    for (const [p, w] of a.pesos) expect(Math.abs(w - b.pesos.get(p)!)).toBeLessThan(CERCA);
  });
  it('sin ejemplos dice 50 %', () => {
    expect(inferirRL(entrenarRL([]), ['ganaste']).p).toBe(0.5);
  });
  it('la explicación es exacta: z = sesgo + suma de aportes; una palabra desconocida aporta 0', () => {
    const r = inferirRL(entrenarRL(base), ['ganaste', 'palabrainventada', 'reunion']);
    expect(r.z).toBe(r.contribuciones.reduce((s, c) => s + c.aporte, r.sesgo));
    expect(r.contribuciones[1]).toEqual({ palabra: 'palabrainventada', aporte: 0, conocida: false });
  });
  it('el corpus enseña algo: 12 ejemplos aciertan menos que 52, y enseñar mal empeora', () => {
    expect(referencia.todos.aciertos).toBeGreaterThanOrEqual(32);
    expect(referencia.todos.aciertos).toBeLessThanOrEqual(38);
    expect(referencia.visitante.aciertos).toBeLessThan(referencia.todos.aciertos);
    for (const k of ['invertido', 'desbalanceado', 'sesgado']) expect(referencia[k].aciertos).toBeLessThanOrEqual(referencia.todos.aciertos - 8);
  });
});

describe('Bayes ingenuo contra Python', () => {
  for (const [nombre, ejemplos] of Object.entries(casos)) {
    it(nombre, () => {
      const r = referencia[nombre];
      const m = entrenarBayes(ejemplos);
      expect(Math.abs(m.sesgo - r.bayes.sesgo)).toBeLessThan(CERCA);
      const e = evaluar(m, evaluacion);
      e.predicciones.forEach((x, i) => expect(Math.abs(x.z - r.z_bayes[i])).toBeLessThan(CERCA));
      expect(e.aciertos).toBe(r.aciertos_bayes);
    });
  }
});
