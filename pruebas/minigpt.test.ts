import { describe, expect, it } from 'vitest';
import { azar } from '@nucleo/matematica/azar';
import { type PesosGPT, codificar, contarParametros, leer, pasada } from '@nucleo/motores/minigpt';
import { distribucion, generar } from '@nucleo/motores/muestreo';
import pesosJson from '@lab001/datos/minigpt/pesos.json';
import original from './fixtures/minigpt-prueba-original.json';
import ref from './fixtures/minigpt.json';

const P = pesosJson as unknown as PesosGPT;
const CERCA = 1e-9;
const cerca = (a: ArrayLike<number>, b: ArrayLike<number>, donde: string) => {
  expect(a.length, donde).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i]), `${donde}[${i}]`).toBeLessThan(CERCA);
};
const cerca2 = (a: ArrayLike<number>[], b: number[][], donde: string) => a.forEach((f, i) => cerca(f, b[i], `${donde}[${i}]`));
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const casos = ref.casos as any[];

describe('mini-GPT contra la referencia en NumPy', () => {
  it('tiene 7.232 parámetros, contados desde los pesos', () => {
    expect(contarParametros(P)).toBe(7232);
  });
  it('200 comienzos: los mismos puntajes y probabilidades', () => {
    expect(casos.length).toBe(200);
    for (const c of casos) {
      const t = pasada(P, codificar(P, c.texto)!);
      cerca(t.logits[t.tokens.length - 1], c.logits, c.texto);
      cerca(t.probabilidades, c.probabilidades, c.texto);
    }
  });
  it('40 comienzos: cada etapa de la traza', () => {
    for (const c of casos.slice(0, 40)) {
      const t = pasada(P, codificar(P, c.texto)!);
      cerca2(t.logits, c.logits_todas, 'logits');
      cerca2(t.normFinal, c.norm_final, 'normFinal');
      t.bloques.forEach((b, i) => {
        const r = c[`b${i}`];
        cerca2(b.norm1, r.norm1, 'norm1');
        cerca2(b.norm2, r.norm2, 'norm2');
        cerca2(b.pre, r.pre, 'pre');
        cerca2(b.act, r.act, 'act');
        cerca2(b.mezcla, r.mezcla, 'mezcla');
        for (let h = 0; h < P.cfg.H; h++) {
          cerca2(b.q[h], r.q[h], 'q');
          cerca2(b.k[h], r.k[h], 'k');
          cerca2(b.v[h], r.v[h], 'v');
          cerca2(b.atencion[h], r.atencion[h], 'atencion');
        }
      });
    }
  });
  it('reproduce las salidas de prueba del repositorio original', () => {
    for (const c of original as { texto: string; logits: number[]; pre0: number[]; act1: number[]; att0: number[][]; att1: number[][] }[]) {
      const t = pasada(P, codificar(P, c.texto)!);
      const u = t.tokens.length - 1;
      cerca(t.logits[u], c.logits, c.texto);
      cerca(t.bloques[0].pre[u], c.pre0, 'pre0');
      cerca(t.bloques[1].act[u], c.act1, 'act1');
      for (let h = 0; h < 2; h++) {
        cerca(t.bloques[0].atencion[h][u], c.att0[h], 'att0');
        cerca(t.bloques[1].atencion[h][u], c.att1[h], 'att1');
      }
    }
  });
  it('tras «mari» la letra más probable es la a, con 32,1 %', () => {
    const t = pasada(P, codificar(P, 'mari')!);
    expect(P.vocab[t.probabilidades.indexOf(Math.max(...t.probabilidades))]).toBe('a');
    expect((t.probabilidades[1] * 100).toFixed(1)).toBe('32.1');
  });
});

describe('propiedades', () => {
  const t = pasada(P, codificar(P, 'valentin')!);
  it('las probabilidades suman 1', () => {
    expect(Math.abs(t.probabilidades.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-12);
  });
  it('la máscara causal impide mirar hacia adelante y cada fila de atención suma 1', () => {
    for (const b of t.bloques)
      for (const cabezal of b.atencion)
        cabezal.forEach((fila, i) => {
          fila.forEach((a, j) => {
            if (j > i) expect(a).toBe(0);
          });
          expect(Math.abs(fila.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-12);
        });
  });
  it('cambiar una letra posterior no cambia lo calculado en las posiciones anteriores', () => {
    const otra = pasada(P, codificar(P, 'valentxn')!);
    for (let i = 0; i < 7; i++) cerca(otra.logits[i], t.logits[i], 'causal');
  });
  it('las direcciones leen la traza', () => {
    expect(leer(t, 'bloques.0.atencion.1.4.2')).toBe(t.bloques[0].atencion[1][4][2]);
    expect(leer(t, 'bloques.9.nada')).toBeUndefined();
  });
  it('rechaza lo que el modelo no puede leer', () => {
    expect(codificar(P, 'José')).toBeNull();
    expect(codificar(P, 'jose')).toEqual([0, 10, 15, 19, 5]);
  });
});

describe('apagar una neurona', () => {
  it('cambia la salida igual que en la referencia, y sin modificaciones vuelve la traza original', () => {
    for (const a of ref.apagadas) {
      const tokens = codificar(P, a.texto)!;
      const antes = pasada(P, tokens);
      const t = pasada(P, tokens, [{ tipo: 'apagar', bloque: a.bloque, neurona: a.neurona }]);
      cerca(t.logits[tokens.length - 1], a.logits, a.texto);
      expect(pasada(P, tokens)).toEqual(antes);
    }
  });
});

describe('muestreo', () => {
  it('temperatura, top-k y top-p dan las distribuciones de la referencia', () => {
    for (const c of casos.slice(0, 12))
      for (const m of c.muestreo) cerca(distribucion(c.logits, m.opciones).probabilidades, m.probabilidades, `${c.texto} ${JSON.stringify(m.opciones)}`);
  });
  it('voraz elige siempre la más probable', () => {
    expect(Array.from(distribucion([0.1, 2, -1], { voraz: true }).probabilidades)).toEqual([0, 1, 0]);
  });
  it('la misma semilla produce el mismo nombre; otras semillas, otros', () => {
    const inicio = codificar(P, 'ma')!;
    const a = generar(P, inicio, { temperatura: 0.9 }, 42);
    expect(generar(P, inicio, { temperatura: 0.9 }, 42).texto).toBe(a.texto);
    expect(new Set(Array.from({ length: 20 }, (_, i) => generar(P, inicio, {}, i + 1).texto)).size).toBeGreaterThan(5);
    expect(a.texto.startsWith('ma')).toBe(true);
    expect(a.texto.length).toBeLessThanOrEqual(P.cfg.T - 1);
  });
  it('el generador con semilla es determinista', () => {
    const r = azar(7);
    const s = azar(7);
    expect([r(), r(), r()]).toEqual([s(), s(), s()]);
  });
});
