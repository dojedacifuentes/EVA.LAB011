/** Arranque del laboratorio: une el registro de acciones, el guion de EVA por pasos, la cámara y la vista. */
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import './estilos.css';
import { render } from 'lit-html';
import { posar } from '@eva-ui/isotipo';
import { decir } from '@narrativa/plantillas';
import { crearRegistro } from '@nucleo/estado/registro';
import { MOMENTOS_P1, type Paso } from './guion/p1';
import { type Accion, type Estado, type Vista, derivar, inicial, puedeAvanzar, recorridoHasta, reducir } from './p1/estado';
import { type Dicho, type Manejadores, type Ui, app } from './p1/vista';

const CLAVE = 'eva-labs:001:p1:v1';
const parametros = new URLSearchParams(location.search);
const docente = parametros.has('docente');
if (docente) document.documentElement.dataset.docente = '';

function guardadas(): Accion[] {
  try {
    const a: unknown = JSON.parse(localStorage.getItem(CLAVE) ?? '[]');
    return Array.isArray(a) ? (a as Accion[]) : [];
  } catch {
    return [];
  }
}

// En el modo docente, «?docente&momento=4» abre directamente ese momento con un recorrido de muestra
// (y «&paso=2», uno de sus pasos).
const momentoPedido = Number(parametros.get('momento'));
const directo = docente && momentoPedido >= 1 && momentoPedido <= MOMENTOS_P1.length;
const registro = crearRegistro<Estado, Accion>(inicial, reducir, directo ? recorridoHasta(momentoPedido) : guardadas());
const raiz = document.getElementById('app') as HTMLElement;
raiz.textContent = '';

const pasosDe = (v: Vista): Paso[] => MOMENTOS_P1[v.estado.momento - 1].pasos(v);
const dichoDe = (p: Paso, momento: number): Dicho => ({ ...decir(p), momento });

let vista = derivar(registro.estado());
const pasosIniciales = pasosDe(vista);
const pasoPedido = directo ? Math.max(0, Math.min(pasosIniciales.length - 1, Number(parametros.get('paso') ?? 1) - 1)) : 0;
const primero = dichoDe(pasosIniciales[pasoPedido], vista.estado.momento);
const ui: Ui = { docente, inspector: false, nivel: 'intuicion', historial: false, baldosa: null, paso: pasoPedido, pasos: pasosIniciales, dicho: primero, dichos: [primero] };

/** Tras cualquier cambio del registro: se recalcula todo y el guion vuelve al primer paso del nuevo estado. */
function cambio() {
  vista = derivar(registro.estado());
  ui.pasos = pasosDe(vista);
  ui.paso = 0;
  ui.baldosa = null;
  pintar();
}

const on: Manejadores = {
  accion(a) {
    const antes = registro.estado();
    registro.despachar(a);
    if (registro.estado() !== antes) cambio();
  },
  deshacer() {
    registro.rebobinar(1);
    cambio();
  },
  reiniciar() {
    registro.cargar([]);
    ui.dichos = [];
    ui.historial = false;
    cambio();
  },
  irA(momento) {
    if (docente) registro.cargar(recorridoHasta(momento));
    else {
      // Rebobinar hasta el comienzo de ese momento: se recalcula el registro hasta la acción que lo abrió.
      const acciones = registro.acciones();
      let e = inicial();
      let hasta = 0;
      for (let i = 0; i < acciones.length && e.momento < momento; i++) {
        e = reducir(e, acciones[i]);
        hasta = i + 1;
      }
      if (e.momento !== momento) return;
      registro.cargar(acciones.slice(0, hasta));
    }
    cambio();
  },
  paso(delta) {
    const nuevo = Math.max(0, Math.min(ui.pasos.length - 1, ui.paso + delta));
    if (nuevo === ui.paso) return;
    ui.paso = nuevo;
    pintar();
  },
  ui(nuevo) {
    Object.assign(ui, nuevo);
    pintar();
  },
};

// ------------------------------------------------------------------ la cámara

/** Encuadra la estación del paso actual: la cámara es una traslación y una escala del «mundo». */
function encuadrar() {
  const escena = raiz.querySelector<HTMLElement>('.escena');
  const mundo = raiz.querySelector<HTMLElement>('.mundo');
  if (!escena || !mundo) return;
  const foco = ui.pasos[ui.paso].foco;
  const objetivo = foco === 'todo' ? mundo : mundo.querySelector<HTMLElement>(`[data-e="${foco}"]`);
  if (!objetivo) return;
  let x = 0;
  let y = 0;
  for (let el: HTMLElement | null = objetivo; el && el !== mundo; el = el.offsetParent as HTMLElement | null) {
    x += el.offsetLeft;
    y += el.offsetTop;
  }
  const ancho = objetivo.offsetWidth;
  const alto = objetivo.offsetHeight;
  const W = escena.clientWidth;
  const H = escena.clientHeight;
  const margen = W < 600 ? 12 : 28;
  const escala = Math.min((W - margen * 2) / ancho, (H - margen * 2) / alto, foco === 'todo' ? 1 : foco === 'curva' ? 1.7 : 1.3);
  const tx = W / 2 - (x + ancho / 2) * escala;
  const ty = Math.max(margen, H / 2 - (alto / 2) * escala) - y * escala;
  mundo.style.transform = `translate(${tx.toFixed(1)}px, ${ty.toFixed(1)}px) scale(${escala.toFixed(4)})`;
}

let reloj = 0;
function pintar() {
  const paso = ui.pasos[ui.paso];
  const dicho = dichoDe(paso, vista.estado.momento);
  if (dicho.texto !== ui.dicho.texto || dicho.nota !== ui.dicho.nota) {
    ui.dicho = dicho;
    ui.dichos = [...ui.dichos, dicho].slice(-80);
  }
  render(app(vista, ui, on), raiz);
  raiz.querySelectorAll('.eva-barra .eva-iso').forEach((s) => posar(s, ui.dicho.pose === 'espera' ? 'espera' : 'reposo'));
  encuadrar();
  // Un paso «automático»: la cámara acompaña al dato y sigue sola.
  clearTimeout(reloj);
  if (paso.auto && ui.paso < ui.pasos.length - 1) {
    const cual = ui.paso;
    reloj = window.setTimeout(() => {
      if (ui.paso === cual) on.paso(1);
    }, paso.auto);
  }
  try {
    localStorage.setItem(CLAVE, JSON.stringify(registro.acciones()));
  } catch {
    /* sin almacenamiento: el recorrido igual funciona, sólo no se guarda */
  }
}

new ResizeObserver(encuadrar).observe(raiz);
void document.fonts?.ready.then(encuadrar);

document.addEventListener('keydown', (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const destino = ev.target as HTMLElement;
  if (destino.closest('input, textarea, select')) return;
  const e = registro.estado();
  const ultimo = ui.paso === ui.pasos.length - 1;
  const tecla = ev.key.toLowerCase();
  const numero = '123'.indexOf(ev.key);
  if (ui.inspector && numero >= 0) return on.ui({ nivel: (['intuicion', 'numeros', 'formula'] as const)[numero] });
  if (numero >= 0) {
    // El visitante actúa sólo cuando EVA terminó de explicar.
    if (!ultimo) return;
    if (e.momento <= 2 && numero < 2 && vista.correo) return on.accion({ t: 'etiquetar', spam: numero === 0 });
    if (e.momento === 3 && vista.correo && !vista.revelada) return on.accion({ t: 'anticipar', r: (['spam', 'no', 'nose'] as const)[numero] });
    if (e.momento === 5) return on.accion({ t: 'experimento', id: (['invertir', 'desbalancear', 'sesgar'] as const)[numero] });
    if (e.momento === 6 && numero < 2 && !e.cierre) return on.accion({ t: 'cierre', dejar: numero === 0 ? 'restaurar' : 'alterada' });
    return;
  }
  if ((ev.key === 'Enter' && !destino.closest('button, a')) || ev.key === 'ArrowRight' || ev.key === 'PageDown') {
    if (!ultimo) on.paso(1);
    else if (puedeAvanzar(e)) on.accion({ t: 'avanzar' });
    return;
  }
  if (ev.key === 'ArrowLeft') return on.paso(-1);
  if (ev.key === 'PageUp' && e.momento > 1) return on.irA(e.momento - 1);
  if (tecla === 'i') return on.ui({ inspector: !ui.inspector, historial: false });
  if (tecla === 'h') return on.ui({ historial: !ui.historial, inspector: false });
  if (tecla === 'r') return on.deshacer();
  if (ev.key === 'Escape') return on.ui({ inspector: false, historial: false, baldosa: null });
});

pintar();
