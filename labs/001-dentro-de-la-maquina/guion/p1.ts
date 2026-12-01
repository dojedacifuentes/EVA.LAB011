/**
 * El guion del Prototipo 01. Cada momento se cuenta por pasos: en cada paso EVA dice una cosa y la cámara enfoca
 * una sola estación del banco de pruebas. El visitante sólo actúa en el último paso, después de la explicación.
 * Las frases las escribió el equipo; los huecos {así} se llenan con valores calculados (packages/narrativa).
 */
import { type Linea, num, pct } from '@narrativa/plantillas';
import { palabras } from '@nucleo/motores/texto';
import { EVALUACION, EXPERIMENTOS, VISITANTE, textoDe } from '../datos/correos';
import type { Vista } from '../p1/estado';

/** Qué encuadra la cámara. «todo» es el plano general. */
export type Foco = 'todo' | 'correo' | 'maquina' | 'curva' | 'salida' | 'muro';

export interface Paso extends Linea {
  foco: Foco;
  /** Milisegundos tras los que el paso avanza solo (la cámara acompaña al dato y vuelve). */
  auto?: number;
}

export interface Momento {
  id: string;
  titulo: string;
  /** Lo que el visitante debería poder explicar al salir. */
  objetivo: string;
  /** Los pasos para el estado actual. El último es donde el visitante actúa (o decide seguir). */
  pasos(v: Vista): Paso[];
}

const N_EVAL = EVALUACION.length;
const clase = (spam: boolean) => (spam ? 'SPAM' : 'NO SPAM');
const lado = (aporte: number) => (aporte >= 0 ? 'spam' : 'no spam');

export const MOMENTOS_P1: Momento[] = [
  {
    id: 'p1.primer-dato',
    titulo: 'El primer dato',
    objetivo: 'Dato, característica, etiqueta y parámetro.',
    pasos(v): Paso[] {
      if (v.estado.etiquetas.length === 0)
        return [
          { foco: 'todo', texto: 'Este es un banco de pruebas. Vas a enseñarle a una máquina a separar correos, y a mirar por dentro cómo decide.' },
          { foco: 'correo', texto: 'Aquí llegan los correos. Tú dirás qué es cada uno: spam o no. Esa decisión tuya se llama etiqueta.' },
          { foco: 'maquina', texto: 'Esta es la máquina: una sola neurona. Todavía no tiene perillas, así que no sabe nada.' },
          { foco: 'salida', texto: 'Y aquí responde. Sin ejemplos, para cualquier correo dice lo mismo: 50 y 50.' },
          { foco: 'correo', texto: 'Empecemos. Lee este correo y clasifícalo: ¿es spam o no?', pose: 'espera' },
        ];
      const m = v.masMovida!;
      const r = v.inferencia!;
      const todoIgual = v.medida.predicciones.every((p) => p.spam === v.medida.predicciones[0].spam);
      return [
        {
          foco: 'correo',
          texto: 'La máquina no lee como tú. Descarta las palabras vacías (tachadas) y se queda con {n}: esas son sus características.',
          datos: { n: palabras(textoDe(v.correo!)).length },
        },
        {
          foco: 'maquina',
          texto: 'Cada palabra se volvió una perilla. Todas giraron de 0 a {peso}: con un solo ejemplo, ninguna pesa más que otra.',
          datos: { peso: num(m.ahora, 2, true) },
        },
        {
          foco: 'salida',
          texto: 'Frente a ese mismo correo, ahora estima {p} de probabilidad de spam.',
          nota: todoIgual ? 'Con un solo ejemplo, la máquina cree que todo se parece a él: a cualquier correo le diría {clase}.' : undefined,
          datos: { p: pct(r.p), clase: clase(v.medida.predicciones[0].spam) },
        },
      ];
    },
  },
  {
    id: 'p1.entrenamiento',
    titulo: 'Entrenamiento progresivo',
    objetivo: 'Más ejemplos cambian la máquina; la precisión se mide con datos separados.',
    pasos(v): Paso[] {
      const n = v.estado.etiquetas.length;
      const k = v.medida.aciertos;
      if (v.estado.otros) {
        const k12 = v.aciertos12!;
        const cambio = k > k12 ? 'Más ejemplos, mejor medida.' : k < k12 ? 'Más ejemplos no siempre mejoran la medida.' : 'La medida no cambió, pero las perillas sí.';
        return [
          { foco: 'maquina', texto: 'Con {n} ejemplos la máquina tiene {perillas} perillas. Aquí ves las que más pesan hacia cada lado.', datos: { n: v.ejemplos.length, perillas: v.totalPerillas } },
          { foco: 'muro', texto: 'Ahora acierta {k} de {total}; con tus 12 acertaba {k12}. {cambio}', nota: 'La curva de abajo muestra los aciertos según cuántos ejemplos tenía.', datos: { k, total: N_EVAL, k12, cambio } },
        ];
      }
      if (n === 1)
        return [
          { foco: 'muro', texto: 'Este muro tiene {total} correos que la máquina nunca usará para aprender. Sólo sirven para medirla: ahora acierta {k}.', datos: { total: N_EVAL, k } },
          { foco: 'correo', texto: 'Sigue enseñándole. Faltan 11 correos: después de cada uno, mira cómo se mueven las perillas.', pose: 'espera' },
        ];
      const u = v.ultimo!;
      const m = v.masMovida!;
      const efecto: Paso = u.coincide
        ? { foco: 'maquina', auto: 2600, texto: 'La perilla que más se movió fue «{palabra}»: de {antes} a {ahora}.', datos: { palabra: m.palabra, antes: num(m.antes, 2, true), ahora: num(m.ahora, 2, true) } }
        : { foco: 'maquina', auto: 4200, texto: 'Marcaste «{asunto}» como {etiqueta}. En la referencia está al revés. No es un error de la máquina: aprenderá lo que le enseñes.', datos: { asunto: u.correo.asunto, etiqueta: clase(u.etiqueta) } };
      if (n < VISITANTE.length) return [efecto, { foco: 'correo', texto: 'Van {n} de 12. La máquina acierta {k} de {total} en el muro. Clasifica el siguiente.', datos: { n, k, total: N_EVAL }, pose: 'espera' }];
      return [
        efecto,
        k <= N_EVAL * 0.6
          ? { foco: 'muro', texto: 'Con estas 12 etiquetas la máquina acierta {k} de {total}: poco más que lanzar una moneda.', datos: { k, total: N_EVAL } }
          : { foco: 'muro', texto: 'Con tus 12 ejemplos la máquina acierta {k} de {total}. Doce son pocos.', datos: { k, total: N_EVAL } },
        { foco: 'correo', texto: 'Otras personas etiquetaron 40 correos más. Súmalos y veamos qué cambia.', pose: 'espera' },
      ];
    },
  },
  {
    id: 'p1.desafio',
    titulo: 'El primer desafío',
    objetivo: 'Inferir sobre un ejemplo nuevo; una probabilidad estimada no es certeza.',
    pasos(v): Paso[] {
      if (!v.correo)
        return [{ foco: 'correo', texto: 'Pongámosla a prueba. Voy a armar un correo nuevo combinando fragmentos: no lo escribe un modelo, lo armo yo con piezas del equipo.', pose: 'espera' }];
      if (!v.revelada) return [{ foco: 'correo', texto: 'Este correo no existía hace un segundo. Antes de que la máquina lo lea: ¿qué crees que dirá?', pose: 'espera' }];
      const r = v.inferenciaCompleta!;
      const a = v.estado.anticipo;
      const comparacion = a === 'nose' ? 'Veamos por qué.' : (a === 'spam') === r.spam ? 'Coincidió contigo.' : 'No pensó lo mismo que tú. Veamos por qué.';
      const conocidas = r.contribuciones.filter((c) => c.conocida).length;
      const desconocidas = r.contribuciones.length - conocidas;
      return [
        {
          foco: 'maquina',
          texto: 'La máquina busca las palabras que conoce: encontró {conocidas}. Cada una enciende su perilla y empuja. La suma dio {z}.',
          nota:
            desconocidas === 0 ? 'El candado: al usar la máquina, sus perillas no se mueven.'
            : desconocidas === 1 ? 'Una palabra del correo no la había visto nunca: no tiene perilla y aporta 0.'
            : '{desconocidas} palabras del correo no las había visto nunca: no tienen perilla y aportan 0.',
          datos: { conocidas, desconocidas, z: num(r.z, 2, true) },
        },
        { foco: 'curva', texto: 'Una curva convierte esa suma en una probabilidad: {z} se vuelve {p}.', datos: { z: num(r.z, 2, true), p: pct(r.p) } },
        {
          foco: 'salida',
          texto: 'La máquina dice {clase}: estima {p} de probabilidad de spam. {comparacion}',
          nota: 'Ese {p} no es certeza ni precisión: es cuánto se inclina la suma.',
          datos: { clase: clase(r.spam), p: pct(r.p), comparacion },
        },
      ];
    },
  },
  {
    id: 'p1.por-que',
    titulo: '¿Por qué ocurrió?',
    objetivo: 'Entrenar cambia los parámetros; inferir los usa sin cambiarlos.',
    pasos(v): Paso[] {
      const completa = v.inferenciaCompleta!;
      const r = v.inferencia!;
      if (v.tachadas.length > 0)
        return [
          {
            foco: 'maquina',
            auto: 3800,
            texto: 'Sin {tachadas}, la suma pasa de {z0} a {z1} y la probabilidad de {p0} a {p1}. Ninguna perilla se movió.',
            datos: { tachadas: v.tachadas.map((p) => `«${p}»`).join(' y '), z0: num(completa.z, 2, true), z1: num(r.z, 2, true), p0: pct(completa.p), p1: pct(r.p) },
          },
          { foco: 'correo', texto: 'Al usar la máquina, sus parámetros están fijos: sólo cambia lo que entra. Prueba con otra palabra, o sigue.', pose: 'espera' },
        ];
      const conocidas = completa.contribuciones.filter((c) => c.conocida).sort((a, b) => Math.abs(b.aporte) - Math.abs(a.aporte));
      const datos = { z: num(completa.z, 2, true), p: pct(completa.p), sesgo: num(completa.sesgo, 2, true) };
      const [a, b] = conocidas;
      const explica: Paso = !a
        ? { foco: 'correo', texto: 'La máquina no conoce ninguna palabra de este correo: sólo cuenta su sesgo, {sesgo}. La suma fue {z}.', datos }
        : !b
          ? { foco: 'correo', texto: '«{pa}» empujó {aa} hacia {la}; el resto lo puso el sesgo. La suma fue {z}, y la curva la convirtió en {p}.', datos: { ...datos, pa: a.palabra, aa: num(a.aporte, 2, true), la: lado(a.aporte) } }
          : {
              foco: 'correo',
              texto: '«{pa}» empujó {aa} hacia {la}; «{pb}» empujó {ab} hacia {lb}. La suma fue {z}, y la curva la convirtió en {p}.',
              datos: { ...datos, pa: a.palabra, aa: num(a.aporte, 2, true), la: lado(a.aporte), pb: b.palabra, ab: num(b.aporte, 2, true), lb: lado(b.aporte) },
            };
      return [explica, { foco: 'correo', texto: '¿Y si el correo no tuviera alguna de esas palabras? Toca una para tacharla.', pose: 'espera' }];
    },
  },
  {
    id: 'p1.ensenar-mal',
    titulo: 'Enseñar mal a una máquina',
    objetivo: 'Los datos y las decisiones humanas determinan el comportamiento; un falso positivo y un falso negativo no cuestan lo mismo.',
    pasos(v): Paso[] {
      if (!v.estado.experimento)
        return [
          { foco: 'muro', texto: 'Lo que la máquina sabe depende de lo que le enseñamos. Hoy acierta {k} de {total}: guardé una foto de cómo está.', datos: { k: v.medidaBase.aciertos, total: N_EVAL } },
          { foco: 'correo', texto: 'Ahora enséñale mal a propósito. Elige cómo quieres equivocarte.', pose: 'espera' },
        ];
      const antes = v.medidaBase;
      const ahora = v.medida;
      const datos = { k1: antes.aciertos, k2: ahora.aciertos, total: N_EVAL, fp1: antes.fp, fp2: ahora.fp, fn1: antes.fn, fn2: ahora.fn, que: EXPERIMENTOS[v.estado.experimento].titulo.toLowerCase() };
      const fp = ahora.fp - antes.fp;
      const fn = ahora.fn - antes.fn;
      const detalle =
        fp > 0 && fn > 0 ? 'Marca como spam {fp2} correos legítimos (antes {fp1}) y deja pasar {fn2} de spam (antes {fn1}).'
        : fp >= fn ? 'Antes marcaba como spam {fp1} correos legítimos. Ahora, {fp2}.'
        : 'Antes se le pasaban {fn1} correos de spam. Ahora, {fn2}.';
      return [
        { foco: 'maquina', texto: 'Con «{que}», la máquina se entrenó de nuevo. La línea punteada de cada perilla marca dónde estaba antes.', datos },
        { foco: 'muro', texto: `Pasó de acertar {k1} de {total} a {k2}. ${detalle}`, nota: 'Alguien decidió qué ejemplos usar. Esa decisión no la tomó la máquina.', datos },
        { foco: 'correo', texto: 'Puedes probar otra forma de enseñar mal, o seguir.', pose: 'espera' },
      ];
    },
  },
  {
    id: 'p1.cierre',
    titulo: 'Lo que hiciste',
    objetivo: 'El ciclo completo del aprendizaje supervisado.',
    pasos(v): Paso[] {
      if (v.estado.cierre)
        return [
          {
            foco: 'muro',
            texto: v.estado.cierre === 'restaurar' ? 'Listo: la máquina volvió a su estado anterior y acierta {k} de {total}. El problema eran los datos, no la máquina.' : 'La máquina queda como la dejaste: acierta {k} de {total}. Nadie tocó sus perillas a mano: bastó con cambiar los datos.',
            datos: { k: v.medida.aciertos, total: N_EVAL },
          },
          { foco: 'todo', texto: 'En el siguiente prototipo, esta misma operación (multiplicar, sumar, aplicar una curva) aparece 128 veces dentro de una máquina que escribe.' },
        ];
      return [
        { foco: 'todo', texto: 'Este fue el recorrido completo: correos, etiquetas, perillas, una predicción, una medida y un experimento.' },
        {
          foco: 'correo',
          texto: 'Diste ejemplos. Pusiste etiquetas. La máquina ajustó {n} perillas. Predijo un correo nuevo. Encontramos sus errores. Cambiamos su conducta cambiando los datos.',
          datos: { n: v.base.pesos.size + 1 },
          pose: 'espera',
        },
      ];
    },
  },
];
