/** Arranque del laboratorio: une el registro de acciones, el guion de EVA y la vista. */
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
import { MOMENTOS_P1 } from './guion/p1';
import { type Accion, type Estado, derivar, inicial, puedeAvanzar, recorridoHasta, reducir } from './p1/estado';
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

// En el modo docente, «?docente&momento=4» abre directamente ese momento con un recorrido de muestra.
const momentoPedido = Number(parametros.get('momento'));
const directo = docente && momentoPedido >= 1 && momentoPedido <= MOMENTOS_P1.length;
const registro = crearRegistro<Estado, Accion>(inicial, reducir, directo ? recorridoHasta(momentoPedido) : guardadas());
const raiz = document.getElementById('app') as HTMLElement;
raiz.textContent = '';

const lineaDe = (e: Estado): Dicho => ({ ...decir(MOMENTOS_P1[e.momento - 1].linea(derivar(e))), momento: e.momento });
const primera = lineaDe(registro.estado());
const ui: Ui = { docente, inspector: false, nivel: 'intuicion', historial: false, baldosa: null, pestana: 0, dicho: primera, dichos: [primera] };

const on: Manejadores = {
  accion(a) {
    const antes = registro.estado();
    registro.despachar(a);
    // En el teléfono se ve un paso a la vez: tras el primer ejemplo o un anticipo se muestra la máquina; tras cambiar
    // los datos, la medida. Mientras se etiqueta o se tacha, la vista se queda en el correo.
    if (registro.estado() !== antes) {
      if ((a.t === 'etiquetar' && antes.momento === 1) || a.t === 'anticipar') ui.pestana = 1;
      else if (a.t === 'sumar-otros' || a.t === 'experimento' || a.t === 'cierre') ui.pestana = 2;
      else if (a.t !== 'etiquetar' && a.t !== 'tachar') ui.pestana = 0;
      ui.baldosa = null;
    }
    pintar();
  },
  deshacer() {
    registro.rebobinar(1);
    pintar();
  },
  reiniciar() {
    registro.cargar([]);
    ui.dichos = [];
    ui.pestana = 0;
    pintar();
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
    ui.pestana = 0;
    pintar();
  },
  ui(cambio) {
    Object.assign(ui, cambio);
    pintar();
  },
};

function pintar() {
  const e = registro.estado();
  const v = derivar(e);
  const dicho = lineaDe(e);
  if (dicho.texto !== ui.dicho.texto || dicho.nota !== ui.dicho.nota) {
    ui.dicho = dicho;
    ui.dichos = [...ui.dichos, dicho].slice(-60);
  }
  render(app(v, ui, on), raiz);
  raiz.querySelectorAll('.eva-barra .eva-iso').forEach((s) => posar(s, ui.dicho.pose === 'espera' ? 'espera' : 'reposo'));
  try {
    localStorage.setItem(CLAVE, JSON.stringify(registro.acciones()));
  } catch {
    /* sin almacenamiento: el recorrido igual funciona, sólo no se guarda */
  }
}

document.addEventListener('keydown', (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const destino = ev.target as HTMLElement;
  if (destino.closest('input, textarea, select')) return;
  const e = registro.estado();
  const tecla = ev.key.toLowerCase();
  const numero = '123'.indexOf(ev.key);
  if (ui.inspector && numero >= 0) return on.ui({ nivel: (['intuicion', 'numeros', 'formula'] as const)[numero] });
  if (numero >= 0) {
    const v = derivar(e);
    if (e.momento <= 2 && numero < 2 && v.correo) return on.accion({ t: 'etiquetar', spam: numero === 0 });
    if (e.momento === 3 && v.correo && !v.revelada) return on.accion({ t: 'anticipar', r: (['spam', 'no', 'nose'] as const)[numero] });
    if (e.momento === 5) return on.accion({ t: 'experimento', id: (['invertir', 'desbalancear', 'sesgar'] as const)[numero] });
    if (e.momento === 6 && numero < 2 && !e.cierre) return on.accion({ t: 'cierre', dejar: numero === 0 ? 'restaurar' : 'alterada' });
    return;
  }
  if ((ev.key === 'Enter' || ev.key === 'PageDown') && !destino.closest('button, a')) {
    if (puedeAvanzar(e)) on.accion({ t: 'avanzar' });
    return;
  }
  if (ev.key === 'PageUp' && e.momento > 1) return on.irA(e.momento - 1);
  if (tecla === 'i') return on.ui({ inspector: !ui.inspector });
  if (tecla === 'h') return on.ui({ historial: !ui.historial });
  if (tecla === 'r') return on.deshacer();
  if (ev.key === 'Escape') return on.ui({ inspector: false, historial: false, baldosa: null });
});

pintar();
