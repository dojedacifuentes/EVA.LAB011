/**
 * Las frases de EVA son plantillas con huecos, como «{palabra} empujó {aporte} hacia spam». Los huecos sólo se
 * llenan con valores que entrega el estado real del modelo: si falta uno, es un error (y una prueba lo detecta),
 * nunca un número inventado. Sin DOM.
 */
export type Datos = Record<string, string | number>;

export interface Linea {
  /** A lo más unas 25 palabras. */
  texto: string;
  /** Una aclaración breve, en letra más chica. */
  nota?: string;
  datos?: Datos;
  pose?: 'habla' | 'espera' | 'senala';
}

export const huecos = (plantilla: string): string[] => [...plantilla.matchAll(/\{(\w+)\}/g)].map((m) => m[1]);

export function rellenar(plantilla: string, datos: Datos = {}): string {
  return plantilla.replace(/\{(\w+)\}/g, (_, clave: string) => {
    if (!(clave in datos)) throw new Error(`La frase «${plantilla}» pide «${clave}» y el estado no lo entrega`);
    return String(datos[clave]);
  });
}

export const decir = (l: Linea) => ({ texto: rellenar(l.texto, l.datos), nota: l.nota ? rellenar(l.nota, l.datos) : undefined, pose: l.pose ?? 'habla' });

/** Un número como se escribe en Chile: coma decimal y signo menos tipográfico. */
export function num(x: number, decimales = 2, conSigno = false): string {
  const redondo = Number(x.toFixed(decimales));
  const cuerpo = Math.abs(redondo).toFixed(decimales).replace('.', ',');
  if (redondo < 0) return `−${cuerpo}`;
  return conSigno && redondo > 0 ? `+${cuerpo}` : cuerpo;
}

/** Una probabilidad como porcentaje entero: 0,868 → «87 %». */
export const pct = (p: number) => `${Math.round(p * 100)} %`;
