import { describe, expect, it } from 'vitest';
import { decir, huecos, rellenar } from '@narrativa/plantillas';
import { azar, entero } from '@nucleo/matematica/azar';
import { crearRegistro } from '@nucleo/estado/registro';
import { EVALUACION, OTROS, VISITANTE, textoDe } from '@lab001/datos/correos';
import { COMBINACIONES, componer } from '@lab001/datos/desafio';
import { MOMENTOS_P1 } from '@lab001/guion/p1';
import { type Accion, type Estado, MOMENTOS, derivar, inicial, puedeAvanzar, recorridoHasta, reducir } from '@lab001/p1/estado';
import { palabras } from '@nucleo/motores/texto';

const aplicar = (acciones: Accion[]) => acciones.reduce(reducir, inicial());
/** Todo lo que EVA dice en un estado: un texto por paso del guion. */
const dice = (e: Estado) => MOMENTOS_P1[e.momento - 1].pasos(derivar(e)).map((p) => ({ ...decir(p), foco: p.foco, auto: p.auto }));
const todo = (e: Estado) => dice(e).map((d) => `${d.texto} ${d.nota ?? ''}`).join(' ');
const contar = (t: string) => t.split(/\s+/).filter(Boolean).length;

/** Un recorrido completo con decisiones al azar (con semilla): etiquetas, anticipo, palabra tachada, experimento, cierre. */
function recorridoAlAzar(semilla: number): Accion[] {
  const r = azar(semilla);
  const acciones: Accion[] = [{ t: 'etiquetar', spam: r() < 0.5 }, { t: 'avanzar' }];
  for (let i = 1; i < VISITANTE.length; i++) acciones.push({ t: 'etiquetar', spam: semilla % 3 === 0 ? r() < 0.5 : VISITANTE[i].spam });
  const s = 1 + entero(r, 1e6);
  acciones.push({ t: 'sumar-otros' }, { t: 'avanzar' }, { t: 'desafio', semilla: s }, { t: 'anticipar', r: (['spam', 'no', 'nose'] as const)[entero(r, 3)] }, { t: 'avanzar' });
  const suyas = palabras(textoDe(componer(s)));
  acciones.push({ t: 'tachar', palabra: suyas[entero(r, suyas.length)] }, { t: 'avanzar' });
  acciones.push({ t: 'experimento', id: (['invertir', 'desbalancear', 'sesgar'] as const)[entero(r, 3)] }, { t: 'avanzar' }, { t: 'cierre', dejar: r() < 0.5 ? 'restaurar' : 'alterada' });
  return acciones;
}

describe('el guion de EVA', () => {
  it('tiene un momento por cada paso del prototipo', () => {
    expect(MOMENTOS_P1.length).toBe(MOMENTOS);
  });
  it('en cada estado de 40 recorridos distintos, EVA tiene algo que decir y todos sus huecos se llenan con el estado real', () => {
    let largo = 0;
    for (let semilla = 1; semilla <= 40; semilla++) {
      let e = inicial();
      for (const a of [null, ...recorridoAlAzar(semilla)]) {
        if (a) e = reducir(e, a);
        const pasos = dice(e);
        expect(pasos.length).toBeGreaterThan(0);
        // El último paso es donde el visitante actúa: nunca avanza solo.
        expect(pasos[pasos.length - 1].auto).toBeUndefined();
        for (const d of pasos) {
          expect(d.texto.length).toBeGreaterThan(10);
          expect(d.texto + (d.nota ?? '')).not.toMatch(/[{}]|undefined|NaN/);
          largo = Math.max(largo, contar(d.texto));
        }
      }
      expect(e.momento).toBe(MOMENTOS);
      expect(e.cierre).not.toBeNull();
    }
    // Las intervenciones son breves: la explicación larga vive en el inspector.
    expect(largo).toBeLessThanOrEqual(30);
  });
  it('el recorrido empieza explicando el experimento en plano general, antes de pedir nada', () => {
    const pasos = dice(inicial());
    expect(pasos[0].foco).toBe('todo');
    expect(pasos.length).toBeGreaterThanOrEqual(4);
    expect(new Set(pasos.map((p) => p.foco)).size).toBeGreaterThanOrEqual(4);
  });
  it('una frase que pide un dato que el estado no entrega es un error, no un número inventado', () => {
    expect(() => rellenar('{palabra} empujó {aporte}', { palabra: 'gratis' })).toThrow(/aporte/);
    expect(huecos('{a} y {b}')).toEqual(['a', 'b']);
  });
  it('si el visitante etiqueta distinto de la referencia, EVA lo dice sin llamarlo error de la máquina', () => {
    const e = aplicar([{ t: 'etiquetar', spam: true }, { t: 'avanzar' }, { t: 'etiquetar', spam: !VISITANTE[1].spam }]);
    expect(todo(e)).toContain('En la referencia está al revés');
  });
  it('sólo dice «todo se parece a él» cuando es cierto', () => {
    const e = aplicar([{ t: 'etiquetar', spam: true }]);
    const v = derivar(e);
    expect(v.medida.predicciones.every((p) => p.spam)).toBe(true);
    expect(todo(e)).toContain('a cualquier correo le diría SPAM');
  });
  it('las cifras que dice coinciden con las de la máquina', () => {
    const e = aplicar(recorridoHasta(6));
    const v = derivar(e);
    expect(v.alterada).toBe(true);
    const e5 = aplicar(recorridoHasta(6).slice(0, -1));
    expect(todo(e5)).toContain(`Pasó de acertar ${v.medidaBase.aciertos} de 40 a ${v.medida.aciertos}`);
  });
});

describe('el registro de acciones', () => {
  it('no se puede avanzar sin cumplir la condición, y una acción fuera de lugar se ignora', () => {
    let e = inicial();
    expect(puedeAvanzar(e)).toBe(false);
    expect(reducir(e, { t: 'avanzar' })).toBe(e);
    expect(reducir(e, { t: 'experimento', id: 'invertir' })).toBe(e);
    e = reducir(e, { t: 'etiquetar', spam: true });
    expect(reducir(e, { t: 'etiquetar', spam: true })).toBe(e);
    expect(puedeAvanzar(e)).toBe(true);
  });
  it('rebobinar a la acción n da el mismo estado que llegar directamente a n', () => {
    const acciones = recorridoAlAzar(5);
    for (const n of [0, 1, 7, 14, acciones.length - 2]) {
      const registro = crearRegistro(inicial, reducir, acciones);
      registro.rebobinar(acciones.length - n);
      expect(registro.estado()).toEqual(aplicar(acciones.slice(0, n)));
      expect(derivar(registro.estado()).medida.aciertos).toBe(derivar(aplicar(acciones.slice(0, n))).medida.aciertos);
    }
  });
  it('los recorridos de muestra del modo docente llegan a cada momento', () => {
    for (let m = 1; m <= MOMENTOS; m++) expect(aplicar(recorridoHasta(m)).momento).toBe(m);
  });
  it('restaurar devuelve exactamente la máquina anterior al experimento', () => {
    const e = aplicar([...recorridoHasta(6), { t: 'cierre', dejar: 'restaurar' }]);
    const v = derivar(e);
    expect(v.alterada).toBe(false);
    expect(v.modelo).toBe(v.base);
  });
});

describe('el correo del desafío', () => {
  it('la misma semilla arma el mismo correo, y nunca uno que ya exista para aprender o medir', () => {
    const existentes = new Set([...VISITANTE, ...OTROS, ...EVALUACION].map(textoDe));
    const vistos = new Set<string>();
    for (let s = 1; s <= 300; s++) {
      const c = componer(s);
      expect(componer(s)).toEqual(c);
      expect(existentes.has(textoDe(c))).toBe(false);
      vistos.add(textoDe(c));
    }
    expect(COMBINACIONES).toBe(162);
    expect(vistos.size).toBeGreaterThan(100);
  });
});
