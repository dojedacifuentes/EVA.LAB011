/** Los correos del Prototipo 01 y las tres formas de «enseñar mal». Todos los correos son inventados. */
import type { Ejemplo } from '@nucleo/motores/regresion-logistica';
import { palabras } from '@nucleo/motores/texto';
import datos from './correos.json';

export interface Correo {
  id: string;
  de: string;
  asunto: string;
  linea: string;
  /** La etiqueta de referencia, según el criterio documentado en correos.json. */
  spam: boolean;
  tema: string;
}

/** Los 12 que etiqueta el visitante. */
export const VISITANTE: readonly Correo[] = datos.visitante;
/** 40 «etiquetados por otras personas». */
export const OTROS: readonly Correo[] = datos.otros;
/** 40 que nunca se usan para aprender: sólo para medir. */
export const EVALUACION: readonly Correo[] = datos.evaluacion;
export const CRITERIO = datos.criterio;

/** Lo que lee la máquina: el asunto y la primera línea (no el remitente). */
export const textoDe = (c: Pick<Correo, 'asunto' | 'linea'>) => `${c.asunto} ${c.linea}`;
export const comoEjemplo = (c: Correo): Ejemplo => ({ palabras: palabras(textoDe(c)), spam: c.spam });

export type IdExperimento = 'invertir' | 'desbalancear' | 'sesgar';

export interface Experimento {
  id: IdExperimento;
  titulo: string;
  /** Qué se le hace a los datos, en una frase. */
  que: string;
  /** Devuelve los ejemplos alterados. `correos` son los mismos ejemplos con su tema, en el mismo orden. */
  aplicar(ejemplos: readonly Ejemplo[], correos: readonly Correo[]): Ejemplo[];
}

export const EXPERIMENTOS: Record<IdExperimento, Experimento> = {
  invertir: {
    id: 'invertir',
    titulo: 'Invertir las etiquetas',
    que: 'Cada SPAM pasa a NO SPAM y al revés. Los correos son los mismos.',
    aplicar: (ejemplos) => ejemplos.map((e) => ({ ...e, spam: !e.spam })),
  },
  desbalancear: {
    id: 'desbalancear',
    titulo: 'Casi sin ejemplos de spam',
    que: 'Se quedan todos los correos legítimos y sólo 3 de spam.',
    aplicar: (ejemplos) => [...ejemplos.filter((e) => !e.spam), ...ejemplos.filter((e) => e.spam).slice(0, 3)],
  },
  sesgar: {
    id: 'sesgar',
    titulo: 'Una muestra sesgada',
    que: 'De los correos legítimos, sólo quedan los de la universidad. El spam queda completo.',
    aplicar: (ejemplos, correos) => ejemplos.filter((e, i) => e.spam || correos[i].tema === 'universidad'),
  },
};
