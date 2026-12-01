/**
 * El guion del Prototipo 01: qué enseña cada momento y qué dice EVA según el estado real de la máquina. Las frases
 * las escribió el equipo; los huecos {así} se llenan con valores calculados (ver packages/narrativa/plantillas.ts).
 */
import { type Linea, num, pct } from '@narrativa/plantillas';
import { EVALUACION, EXPERIMENTOS, VISITANTE } from '../datos/correos';
import type { Vista } from '../p1/estado';

export interface Momento {
  id: string;
  titulo: string;
  /** Lo que el visitante debería poder explicar al salir. */
  objetivo: string;
  /** Lo que EVA pide hacer. */
  accion: string;
  linea(v: Vista): Linea;
}

const N_EVAL = EVALUACION.length;
const clase = (spam: boolean) => (spam ? 'SPAM' : 'NO SPAM');
const lado = (aporte: number) => (aporte >= 0 ? 'spam' : 'no spam');

export const MOMENTOS_P1: Momento[] = [
  {
    id: 'p1.primer-dato',
    titulo: 'El primer dato',
    objetivo: 'Dato, característica, etiqueta y parámetro.',
    accion: 'Clasifica el correo: SPAM o NO SPAM.',
    linea(v): Linea {
      const n = v.estado.etiquetas.length;
      if (n === 0)
        return { texto: 'Esta máquina todavía no sabe nada: para cualquier correo dice 50 y 50. Necesita ejemplos. Clasifica el correo que tienes delante.', pose: 'espera' };
      const m = v.masMovida!;
      const todoIgual = v.medida.predicciones.every((p) => p.spam === v.medida.predicciones[0].spam);
      return {
        texto: 'Aparecieron {n} perillas, una por palabra del correo. Todas giraron de 0 a {peso}: con un solo ejemplo, ninguna palabra pesa más que otra.',
        nota: todoIgual ? 'Con un solo ejemplo, la máquina cree que todo se parece a él: marca los {total} correos de prueba como {clase}.' : undefined,
        datos: { n: v.totalPerillas, peso: num(m.ahora, 2, true), total: N_EVAL, clase: clase(v.medida.predicciones[0].spam) },
      };
    },
  },
  {
    id: 'p1.entrenamiento',
    titulo: 'Entrenamiento progresivo',
    objetivo: 'Más ejemplos cambian la máquina; la precisión se mide con datos separados.',
    accion: 'Etiqueta los correos que faltan y después suma los 40 de otras personas.',
    linea(v): Linea {
      const n = v.estado.etiquetas.length;
      const k = v.medida.aciertos;
      if (v.estado.otros) {
        const k12 = v.aciertos12!;
        const cambio = k > k12 ? 'Más ejemplos, mejor medida.' : k < k12 ? 'Más ejemplos no siempre mejoran la medida.' : 'La medida no cambió, pero las perillas sí.';
        return {
          texto: 'Con {n} ejemplos la máquina acierta {k} de {total}; con tus 12 acertaba {k12}. {cambio} Pongámosla a prueba con un correo que nadie ha visto.',
          datos: { n: v.ejemplos.length, k, total: N_EVAL, k12, cambio },
        };
      }
      if (n === 1)
        return { texto: 'Mira el muro de la derecha: son {total} correos que la máquina nunca usará para aprender. Sólo sirven para medirla. Sigue etiquetando.', datos: { total: N_EVAL }, pose: 'senala' };
      if (n === VISITANTE.length) {
        if (k <= N_EVAL * 0.6)
          return { texto: 'Con estas etiquetas la máquina acierta {k} de {total}: poco más que lanzar una moneda. Los 40 ejemplos de otras personas pueden rescatarla.', datos: { k, total: N_EVAL }, pose: 'espera' };
        return { texto: 'Doce ejemplos son pocos: la máquina acierta {k} de {total}. Otras personas etiquetaron 40 correos más. Súmalos.', datos: { k, total: N_EVAL }, pose: 'espera' };
      }
      const u = v.ultimo!;
      if (!u.coincide)
        return {
          texto: 'Marcaste «{asunto}» como {etiqueta}. En la referencia está al revés. No es un error de la máquina: aprenderá lo que le enseñes.',
          datos: { asunto: u.correo.asunto, etiqueta: clase(u.etiqueta) },
        };
      const m = v.masMovida!;
      return {
        texto: 'Van {n} de 12. La perilla que más se movió fue «{palabra}»: de {antes} a {ahora}. La máquina acierta {k} de {total}.',
        datos: { n, palabra: m.palabra, antes: num(m.antes, 2, true), ahora: num(m.ahora, 2, true), k, total: N_EVAL },
      };
    },
  },
  {
    id: 'p1.desafio',
    titulo: 'El primer desafío',
    objetivo: 'Inferir sobre un ejemplo nuevo; una probabilidad estimada no es certeza.',
    accion: 'Anticipa qué dirá la máquina.',
    linea(v): Linea {
      if (!v.correo)
        return { texto: 'Voy a armar un correo nuevo combinando fragmentos sueltos. No lo escribe un modelo: lo armo yo con piezas que preparó el equipo.', pose: 'espera' };
      if (!v.revelada) return { texto: 'Este correo no existía hace un segundo. Antes de que la máquina lo lea: ¿qué crees que dirá?', pose: 'espera' };
      const r = v.inferenciaCompleta!;
      const a = v.estado.anticipo;
      const comparacion = a === 'nose' ? 'Veamos por qué.' : (a === 'spam') === r.spam ? 'La máquina coincidió contigo.' : 'La máquina no pensó lo mismo que tú. Veamos por qué.';
      const desconocidas = r.contribuciones.filter((c) => !c.conocida).length;
      return {
        texto: 'La máquina dice {clase}: estima {p} de probabilidad de spam. {comparacion}',
        nota:
          desconocidas === 0 ? 'Ese {p} no es certeza ni precisión: es cuánto se inclina la suma.'
          : desconocidas === 1 ? 'Ese {p} no es certeza. Una de sus palabras no la había visto nunca: no tiene perilla y aporta 0.'
          : 'Ese {p} no es certeza. {desconocidas} de sus palabras no las había visto nunca: no tienen perilla y aportan 0.',
        datos: { clase: clase(r.spam), p: pct(r.p), comparacion, desconocidas },
      };
    },
  },
  {
    id: 'p1.por-que',
    titulo: '¿Por qué ocurrió?',
    objetivo: 'Entrenar cambia los parámetros; inferir los usa sin cambiarlos.',
    accion: 'Tacha una palabra del correo para ver qué habría pasado sin ella.',
    linea(v): Linea {
      const completa = v.inferenciaCompleta!;
      const r = v.inferencia!;
      if (v.tachadas.length > 0) {
        return {
          texto: 'Sin {tachadas}, la suma pasa de {z0} a {z1} y la probabilidad de {p0} a {p1}. Ninguna perilla se movió: al usar la máquina, sus parámetros están fijos.',
          datos: { tachadas: v.tachadas.map((p) => `«${p}»`).join(' y '), z0: num(completa.z, 2, true), z1: num(r.z, 2, true), p0: pct(completa.p), p1: pct(r.p) },
        };
      }
      const conocidas = completa.contribuciones.filter((c) => c.conocida).sort((a, b) => Math.abs(b.aporte) - Math.abs(a.aporte));
      const cierre = 'La suma fue {z}, y la curva la convirtió en {p}.';
      const datos = { z: num(completa.z, 2, true), p: pct(completa.p), sesgo: num(completa.sesgo, 2, true) };
      if (conocidas.length === 0) return { texto: `La máquina no conoce ninguna palabra de este correo: sólo cuenta su sesgo, {sesgo}. ${cierre}`, datos, pose: 'espera' };
      const [a, b] = conocidas;
      if (!b) return { texto: `«{pa}» empujó {aa} hacia {la}; el resto lo puso el sesgo. ${cierre}`, datos: { ...datos, pa: a.palabra, aa: num(a.aporte, 2, true), la: lado(a.aporte) }, pose: 'espera' };
      return {
        texto: `«{pa}» empujó {aa} hacia {la}; «{pb}» empujó {ab} hacia {lb}. ${cierre}`,
        datos: { ...datos, pa: a.palabra, aa: num(a.aporte, 2, true), la: lado(a.aporte), pb: b.palabra, ab: num(b.aporte, 2, true), lb: lado(b.aporte) },
        pose: 'espera',
      };
    },
  },
  {
    id: 'p1.ensenar-mal',
    titulo: 'Enseñar mal a una máquina',
    objetivo: 'Los datos y las decisiones humanas determinan el comportamiento; un falso positivo y un falso negativo no cuestan lo mismo.',
    accion: 'Elige un experimento y aplícalo.',
    linea(v): Linea {
      if (!v.estado.experimento)
        return { texto: 'Lo que la máquina sabe depende de lo que le enseñamos. Elige cómo quieres equivocarte: guardé una foto de la máquina actual para comparar.', pose: 'espera' };
      const antes = v.medidaBase;
      const ahora = v.medida;
      const datos = { k1: antes.aciertos, k2: ahora.aciertos, total: N_EVAL, fp1: antes.fp, fp2: ahora.fp, fn1: antes.fn, fn2: ahora.fn, que: EXPERIMENTOS[v.estado.experimento].titulo.toLowerCase() };
      const fp = ahora.fp - antes.fp;
      const fn = ahora.fn - antes.fn;
      const detalle =
        fp > 0 && fn > 0 ? 'Marca como spam {fp2} correos legítimos (antes {fp1}) y deja pasar {fn2} de spam (antes {fn1}).'
        : fp >= fn ? 'Antes había {fp1} correos legítimos marcados como spam. Ahora hay {fp2}.'
        : 'Antes se le pasaban {fn1} correos de spam. Ahora se le pasan {fn2}.';
      return {
        texto: `Con «{que}», la máquina pasó de acertar {k1} de {total} a {k2}. ${detalle}`,
        nota: 'Alguien decidió qué ejemplos usar. Esa decisión no la tomó la máquina.',
        datos,
      };
    },
  },
  {
    id: 'p1.cierre',
    titulo: 'Lo que hiciste',
    objetivo: 'El ciclo completo del aprendizaje supervisado.',
    accion: 'Restaura la máquina o déjala como quedó.',
    linea(v): Linea {
      if (v.estado.cierre)
        return {
          texto: v.estado.cierre === 'restaurar' ? 'Listo: la máquina volvió a su estado anterior y acierta {k} de {total}. Los datos eran el problema, no la máquina.' : 'La máquina queda como la dejaste: acierta {k} de {total}. Nadie tocó sus perillas a mano: bastó con cambiar los datos.',
          nota: 'En el siguiente prototipo, esta misma operación (multiplicar, sumar, aplicar una curva) aparece 128 veces dentro de una máquina que escribe.',
          datos: { k: v.medida.aciertos, total: N_EVAL },
        };
      return {
        texto: 'Diste ejemplos. Pusiste etiquetas. La máquina ajustó {n} perillas. Predijo un correo nuevo. Encontramos sus errores. Cambiamos su conducta cambiando los datos.',
        datos: { n: v.base.pesos.size + 1 },
        pose: 'espera',
      };
    },
  },
];
