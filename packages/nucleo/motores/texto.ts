/** Del texto de un correo a sus características: qué palabras están presentes. Sin DOM. */
import vacias from './vacias.json';

/** Palabras que no dicen nada sobre el tema (artículos, preposiciones, saludos): la máquina no las mira. */
export const VACIAS: ReadonlySet<string> = new Set(vacias);

/** Minúsculas y sin tildes. La ñ se conserva: «año» no es «ano». */
export function normalizar(texto: string): string {
  return texto
    .toLowerCase()
    .replace(/ñ/g, '\u0001')
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/\u0001/g, 'ñ');
}

export type Motivo = 'usada' | 'vacia' | 'corta' | 'numero' | 'repetida';

/** Un trozo del texto original y qué hace la máquina con él. */
export interface Trozo {
  /** Como está escrito en el correo. */
  texto: string;
  /** La palabra normalizada, o null si el trozo es puntuación o espacio. */
  palabra: string | null;
  motivo: Motivo | null;
}

const LETRAS = /[a-zñ0-9]+/g;

/** Separa el texto en trozos y dice cuáles se usan como característica y cuáles se descartan, y por qué. */
export function desglosar(texto: string): Trozo[] {
  const trozos: Trozo[] = [];
  const plano = normalizar(texto);
  // La normalización no cambia el largo del texto (cada letra con tilde sigue siendo una letra): los índices calzan.
  const vistas = new Set<string>();
  let fin = 0;
  for (const m of plano.matchAll(LETRAS)) {
    const inicio = m.index;
    if (inicio > fin) trozos.push({ texto: texto.slice(fin, inicio), palabra: null, motivo: null });
    const palabra = m[0];
    let motivo: Motivo;
    if (/^[0-9]+$/.test(palabra)) motivo = 'numero';
    else if (palabra.length < 2) motivo = 'corta';
    else if (VACIAS.has(palabra)) motivo = 'vacia';
    else if (vistas.has(palabra)) motivo = 'repetida';
    else motivo = 'usada';
    if (motivo === 'usada') vistas.add(palabra);
    fin = inicio + palabra.length;
    trozos.push({ texto: texto.slice(inicio, fin), palabra, motivo });
  }
  if (fin < texto.length) trozos.push({ texto: texto.slice(fin), palabra: null, motivo: null });
  return trozos;
}

/** Las características de un texto: sus palabras útiles, sin repetir, en orden de aparición. */
export function palabras(texto: string): string[] {
  return desglosar(texto)
    .filter((t) => t.motivo === 'usada')
    .map((t) => t.palabra as string);
}
