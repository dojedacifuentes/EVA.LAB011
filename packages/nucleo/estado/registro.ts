/**
 * El registro de acciones. El estado nunca se guarda: se recalcula aplicando, en orden, cada acción del visitante a
 * un estado inicial. Por eso rebobinar no es «deshacer»: es volver a calcular hasta la acción n, y da exactamente lo
 * mismo que haber llegado ahí directamente. Sin DOM.
 */
export interface Registro<E, A> {
  estado(): E;
  acciones(): readonly A[];
  despachar(accion: A): void;
  /** Vuelve n acciones atrás. */
  rebobinar(n?: number): void;
  /** Reemplaza todo el registro (cargar un recorrido guardado, saltar en el modo docente). */
  cargar(acciones: readonly A[]): void;
  suscribir(fn: () => void): () => void;
}

export function crearRegistro<E, A>(inicial: () => E, reducir: (estado: E, accion: A) => E, guardadas: readonly A[] = []): Registro<E, A> {
  let acciones: A[] = [];
  /** estados[i] = el estado después de i acciones. */
  let estados: E[] = [inicial()];
  const oyentes = new Set<() => void>();
  const avisar = () => oyentes.forEach((fn) => fn());
  const aplicar = (a: A) => {
    estados.push(reducir(estados[estados.length - 1], a));
    acciones.push(a);
  };
  guardadas.forEach(aplicar);
  return {
    estado: () => estados[estados.length - 1],
    acciones: () => acciones,
    despachar(a) {
      aplicar(a);
      avisar();
    },
    rebobinar(n = 1) {
      const quedan = Math.max(0, acciones.length - n);
      acciones = acciones.slice(0, quedan);
      estados = estados.slice(0, quedan + 1);
      avisar();
    },
    cargar(nuevas) {
      acciones = [];
      estados = [inicial()];
      nuevas.forEach(aplicar);
      avisar();
    },
    suscribir(fn) {
      oyentes.add(fn);
      return () => oyentes.delete(fn);
    },
  };
}
