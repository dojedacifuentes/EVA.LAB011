/**
 * El estado del Prototipo 01. Lo único que se guarda es la lista de acciones del visitante; todo lo demás (los
 * ejemplos, la máquina entrenada, sus aciertos, lo que dice de cada correo) se calcula a partir de ellas. Sin DOM.
 */
import { entrenarBayes } from '@nucleo/motores/bayes-ingenuo';
import { type Confusion, type Ejemplo, type Inferencia, type ModeloRL, entrenarRL, evaluar, inferirRL } from '@nucleo/motores/regresion-logistica';
import { palabras } from '@nucleo/motores/texto';
import { type Correo, EVALUACION, EXPERIMENTOS, type IdExperimento, OTROS, VISITANTE, comoEjemplo, textoDe } from '../datos/correos';
import { componer } from '../datos/desafio';

export type Anticipo = 'spam' | 'no' | 'nose';

export type Accion =
  | { t: 'etiquetar'; spam: boolean }
  | { t: 'sumar-otros' }
  | { t: 'avanzar' }
  | { t: 'desafio'; semilla: number }
  | { t: 'anticipar'; r: Anticipo }
  | { t: 'tachar'; palabra: string }
  | { t: 'experimento'; id: IdExperimento }
  | { t: 'cierre'; dejar: 'restaurar' | 'alterada' };

export interface Estado {
  /** 1 a 6. */
  momento: number;
  /** Lo que el visitante dijo de cada uno de los 12 correos, en orden. */
  etiquetas: readonly boolean[];
  otros: boolean;
  semilla: number | null;
  anticipo: Anticipo | null;
  tachadas: readonly string[];
  /** Tachó al menos una palabra alguna vez. */
  tacho: boolean;
  experimento: IdExperimento | null;
  cierre: 'restaurar' | 'alterada' | null;
}

export const MOMENTOS = 6;
export const inicial = (): Estado => ({ momento: 1, etiquetas: [], otros: false, semilla: null, anticipo: null, tachadas: [], tacho: false, experimento: null, cierre: null });

/** La condición para pasar al momento siguiente. */
export function puedeAvanzar(e: Estado): boolean {
  switch (e.momento) {
    case 1: return e.etiquetas.length >= 1;
    case 2: return e.etiquetas.length === VISITANTE.length && e.otros;
    case 3: return e.anticipo !== null;
    case 4: return e.tacho;
    case 5: return e.experimento !== null;
    default: return false;
  }
}

/** Una acción que no corresponde al momento se ignora: el registro nunca queda en un estado imposible. */
export function reducir(e: Estado, a: Accion): Estado {
  switch (a.t) {
    case 'etiquetar':
      // En el momento 1 se etiqueta un solo correo; los otros once, en el momento 2.
      return (e.momento === 1 ? e.etiquetas.length === 0 : e.momento === 2 && e.etiquetas.length < VISITANTE.length) ? { ...e, etiquetas: [...e.etiquetas, a.spam] } : e;
    case 'sumar-otros':
      return e.momento === 2 && e.etiquetas.length === VISITANTE.length ? { ...e, otros: true } : e;
    case 'avanzar':
      return puedeAvanzar(e) ? { ...e, momento: e.momento + 1 } : e;
    case 'desafio':
      return e.momento === 3 ? { ...e, semilla: a.semilla, anticipo: null, tachadas: [], tacho: false } : e;
    case 'anticipar':
      return e.momento === 3 && e.semilla !== null && e.anticipo === null ? { ...e, anticipo: a.r } : e;
    case 'tachar':
      if (e.momento !== 4) return e;
      return { ...e, tacho: true, tachadas: e.tachadas.includes(a.palabra) ? e.tachadas.filter((p) => p !== a.palabra) : [...e.tachadas, a.palabra] };
    case 'experimento':
      return e.momento === 5 ? { ...e, experimento: a.id } : e;
    case 'cierre':
      return e.momento === 6 ? { ...e, cierre: a.dejar } : e;
  }
}

/** Un recorrido de muestra hasta el comienzo de un momento (para el modo docente y las pruebas). */
export function recorridoHasta(momento: number): Accion[] {
  const acciones: Accion[] = [];
  const paso = (m: number, propias: Accion[]) => {
    if (momento > m) acciones.push(...propias, { t: 'avanzar' });
  };
  paso(1, [{ t: 'etiquetar', spam: VISITANTE[0].spam }]);
  paso(2, [...VISITANTE.slice(1).map((c): Accion => ({ t: 'etiquetar', spam: c.spam })), { t: 'sumar-otros' }]);
  paso(3, [{ t: 'desafio', semilla: 7 }, { t: 'anticipar', r: 'nose' }]);
  paso(4, [{ t: 'tachar', palabra: palabras(textoDe(componer(7)))[0] }]);
  paso(5, [{ t: 'experimento', id: 'sesgar' }]);
  return acciones;
}

// ------------------------------------------------------------------ lo que se calcula

export interface Medida extends Confusion {
  predicciones: Inferencia[];
}

export interface Perilla {
  palabra: string;
  peso: number;
  /** El peso en la máquina guardada antes del experimento (momento 5), para dibujar el fantasma. */
  antes: number | null;
  /** La palabra está en el correo en pantalla: su perilla se enciende. */
  activa: boolean;
  /** Tachada por el visitante (momento 4). */
  tachada: boolean;
  /** Posición en el arco: 0 = lo más «no spam», 1 = lo más «spam». */
  t: number;
}

export interface Vista {
  estado: Estado;
  /** Los ejemplos de entrenamiento sin alterar, con la etiqueta que les dio el visitante. */
  correosBase: Correo[];
  /** Los ejemplos con que se entrenó la máquina vigente (alterados si hay un experimento en curso). */
  ejemplos: Ejemplo[];
  /** La máquina sin experimento. */
  base: ModeloRL;
  /** La máquina en pantalla. */
  modelo: ModeloRL;
  /** Hay un experimento aplicado y no se ha restaurado. */
  alterada: boolean;
  medidaBase: Medida;
  medida: Medida;
  /** Aciertos en evaluación reentrenando con los primeros n ejemplos (n = 1…). */
  curva: number[];
  /** El correo en pantalla, si hay. */
  correo: Correo | null;
  /** Lo que la máquina dice del correo en pantalla (sin las palabras tachadas). */
  inferencia: Inferencia | null;
  /** Lo mismo, con todas sus palabras. */
  inferenciaCompleta: Inferencia | null;
  /** Lo que dijo del correo del desafío la máquina sin alterar. */
  desafioBase: Inferencia | null;
  /** Las palabras tachadas que cuentan ahora (sólo en el momento 4). */
  tachadas: readonly string[];
  /** La máquina ya puede mostrar su respuesta (en el desafío, sólo después de que el visitante anticipa). */
  revelada: boolean;
  perillas: Perilla[];
  totalPerillas: number;
  /** Tras la última etiqueta: la perilla que más se movió. */
  masMovida: { palabra: string; antes: number; ahora: number } | null;
  /** El último correo etiquetado y si el visitante coincidió con la referencia. */
  ultimo: { correo: Correo; etiqueta: boolean; coincide: boolean } | null;
  /** Aciertos con sólo los 12 del visitante. */
  aciertos12: number | null;
  /** Aciertos de Bayes ingenuo con los mismos ejemplos (modo docente). */
  aciertosBayes: number;
  spam: number;
  noSpam: number;
}

const EVAL = EVALUACION.map(comoEjemplo);
const cacheModelo = new Map<string, ModeloRL>();
const cacheMedida = new Map<string, Medida>();
const firma = (ejemplos: readonly Ejemplo[]) => ejemplos.map((e) => `${e.spam ? 1 : 0}${e.palabras.join(' ')}`).join('|');

function entrenado(ejemplos: readonly Ejemplo[]): { modelo: ModeloRL; medida: Medida } {
  const k = firma(ejemplos);
  let modelo = cacheModelo.get(k);
  if (!modelo) cacheModelo.set(k, (modelo = entrenarRL(ejemplos)));
  let medida = cacheMedida.get(k);
  if (!medida) cacheMedida.set(k, (medida = evaluar(modelo, EVAL)));
  return { modelo, medida };
}

const MAX_POR_LADO = 11;

export function derivar(e: Estado): Vista {
  const n = e.etiquetas.length;
  const delVisitante = VISITANTE.slice(0, n).map((c, i) => ({ ...c, spam: e.etiquetas[i] }));
  const correosBase = [...delVisitante, ...(e.otros ? OTROS : [])];
  const ejemplosBase = correosBase.map(comoEjemplo);
  const { modelo: base, medida: medidaBase } = entrenado(ejemplosBase);
  const alterada = e.experimento !== null && e.cierre !== 'restaurar';
  const ejemplos = alterada ? EXPERIMENTOS[e.experimento as IdExperimento].aplicar(ejemplosBase, correosBase) : ejemplosBase;
  const { modelo, medida } = entrenado(ejemplos);
  const curva = ejemplosBase.map((_, i) => entrenado(ejemplosBase.slice(0, i + 1)).medida.aciertos);

  // En el momento 1 el correo en pantalla es siempre el primero (antes y después de etiquetarlo).
  const correo = e.momento === 1 ? VISITANTE[0] : e.momento === 2 ? (n < VISITANTE.length ? VISITANTE[n] : null) : e.semilla !== null ? componer(e.semilla) : null;
  const suyas = correo ? palabras(textoDe(correo)) : [];
  const revelada = e.momento <= 2 ? n > 0 : e.momento === 3 ? e.anticipo !== null : true;
  const inferenciaCompleta = correo ? inferirRL(modelo, suyas) : null;
  // Tachar palabras sólo vale en el momento 4: después, el correo vuelve a leerse entero.
  const tachadas = e.momento === 4 ? e.tachadas : [];
  const inferencia = correo ? inferirRL(modelo, suyas.filter((p) => !tachadas.includes(p))) : null;

  // Las perillas que se dibujan: las de más peso hacia cada lado, más las del correo en pantalla.
  const todas = [...modelo.pesos].sort((a, b) => a[1] - b[1]);
  const elegidas = new Set<string>(todas.length <= MAX_POR_LADO * 2 ? todas.map(([p]) => p) : [...todas.slice(0, MAX_POR_LADO), ...todas.slice(-MAX_POR_LADO)].map(([p]) => p));
  for (const p of suyas) if (modelo.pesos.has(p)) elegidas.add(p);
  const visibles = todas.filter(([p]) => elegidas.has(p));
  const perillas = visibles.map(([palabra, peso], i): Perilla => ({
    palabra,
    peso,
    antes: alterada ? (base.pesos.get(palabra) ?? 0) : null,
    activa: revelada && suyas.includes(palabra) && !tachadas.includes(palabra),
    tachada: tachadas.includes(palabra),
    t: visibles.length === 1 ? 0.5 : i / (visibles.length - 1),
  }));

  let masMovida: Vista['masMovida'] = null;
  let ultimo: Vista['ultimo'] = null;
  if (n > 0 && !e.otros) {
    const previa = entrenado(ejemplosBase.slice(0, n - 1)).modelo;
    for (const [palabra, ahora] of base.pesos) {
      const antes = previa.pesos.get(palabra) ?? 0;
      if (!masMovida || Math.abs(ahora - antes) > Math.abs(masMovida.ahora - masMovida.antes)) masMovida = { palabra, antes, ahora };
    }
    ultimo = { correo: VISITANTE[n - 1], etiqueta: e.etiquetas[n - 1], coincide: e.etiquetas[n - 1] === VISITANTE[n - 1].spam };
  }
  const aciertos12 = n === VISITANTE.length ? entrenado(ejemplosBase.slice(0, n)).medida.aciertos : null;
  return {
    estado: e, correosBase, ejemplos, base, modelo, alterada, medidaBase, medida, curva, correo, inferencia, inferenciaCompleta, revelada, tachadas,
    desafioBase: e.momento >= 3 && correo ? inferirRL(base, suyas) : null,
    perillas, totalPerillas: modelo.pesos.size, masMovida, ultimo, aciertos12,
    aciertosBayes: evaluar(entrenarBayes(ejemplos), EVAL).aciertos,
    spam: ejemplos.filter((x) => x.spam).length,
    noSpam: ejemplos.filter((x) => !x.spam).length,
  };
}
