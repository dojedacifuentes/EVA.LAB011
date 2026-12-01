/** Lo que se ve del Prototipo 01, en plano (HTML y SVG). Sólo lee la Vista calculada: aquí no se calcula nada del modelo. */
import { html, nothing, svg, type TemplateResult } from 'lit-html';
import { repeat } from 'lit-html/directives/repeat.js';
import { unsafeHTML } from 'lit-html/directives/unsafe-html.js';
import { isotipo } from '@eva-ui/isotipo';
import { num, pct } from '@narrativa/plantillas';
import { sigmoide } from '@nucleo/matematica/funciones';
import type { Confusion, Inferencia } from '@nucleo/motores/regresion-logistica';
import { desglosar, type Trozo } from '@nucleo/motores/texto';
import { CRITERIO, EVALUACION, EXPERIMENTOS, type Correo, type IdExperimento, VISITANTE } from '../datos/correos';
import { MOMENTOS_P1, type Paso } from '../guion/p1';
import { type Accion, type Perilla, type Vista, puedeAvanzar } from './estado';

export interface Dicho {
  texto: string;
  nota?: string;
  pose: string;
  momento: number;
}

export interface Ui {
  docente: boolean;
  inspector: boolean;
  nivel: 'intuicion' | 'numeros' | 'formula';
  historial: boolean;
  /** La baldosa del muro que se está mirando. */
  baldosa: number | null;
  /** El paso del guion que se está viendo, y todos los del estado actual. */
  paso: number;
  pasos: Paso[];
  dicho: Dicho;
  dichos: Dicho[];
}

export interface Manejadores {
  accion(a: Accion): void;
  deshacer(): void;
  reiniciar(): void;
  irA(momento: number): void;
  /** Avanza o retrocede un paso del guion. */
  paso(delta: number): void;
  ui(cambio: Partial<Ui>): void;
}

const ISO = unsafeHTML(isotipo());
const clase = (spam: boolean) => (spam ? 'SPAM' : 'NO SPAM');
/** El visitante ya puede actuar: EVA terminó de explicar (último paso). */
let ACTIVO = true;
const tono = (x: number) => (x > 0 ? 'calido' : x < 0 ? 'frio' : 'neutro');

// ------------------------------------------------------------------ el correo

function partes(c: Correo): { asunto: Trozo[]; linea: Trozo[] } {
  const asunto: Trozo[] = [];
  const linea: Trozo[] = [];
  let pos = 0;
  for (const t of desglosar(`${c.asunto} ${c.linea}`)) {
    if (pos < c.asunto.length) asunto.push(t);
    else if (pos === c.asunto.length && t.palabra === null) linea.push({ ...t, texto: t.texto.slice(1) });
    else linea.push(t);
    pos += t.texto.length;
  }
  return { asunto, linea };
}

function trozos(ts: Trozo[], v: Vista, on: Manejadores, procesado: boolean): TemplateResult[] {
  const tachable = v.estado.momento === 4 && ACTIVO;
  return ts.map((t) => {
    if (!procesado || t.palabra === null) return html`${t.texto}`;
    if (t.motivo !== 'usada') return html`<span class="pal descartada" title=${t.motivo === 'vacia' ? 'Palabra vacía: la máquina no la mira' : t.motivo === 'numero' ? 'Número: la máquina no lo mira' : t.motivo === 'repetida' ? 'Repetida: cuenta una sola vez' : 'Muy corta: la máquina no la mira'}>${t.texto}</span>`;
    const conocida = v.modelo.pesos.has(t.palabra);
    const peso = v.modelo.pesos.get(t.palabra) ?? 0;
    const tachada = v.tachadas.includes(t.palabra);
    const cls = `pal usada ${v.revelada ? (conocida ? tono(peso) : 'desconocida') : ''} ${tachada ? 'tachada' : ''}`;
    const titulo = !v.revelada ? 'Característica: la palabra está presente' : conocida ? `Perilla «${t.palabra}»: ${num(peso, 2, true)}` : 'La máquina nunca vio esta palabra: no tiene perilla';
    if (tachable) return html`<button class=${cls} title=${titulo} aria-pressed=${tachada} @click=${() => on.accion({ t: 'tachar', palabra: t.palabra as string })}>${t.texto}</button>`;
    return html`<span class=${cls} title=${titulo}>${t.texto}</span>`;
  });
}

function tarjetaCorreo(c: Correo, v: Vista, on: Manejadores, procesado: boolean) {
  const p = partes(c);
  return html`<article class="correo" aria-label="Correo en pantalla">
    <p class="correo-de mono"><span>De</span> ${c.de}</p>
    <h3 class="correo-asunto">${trozos(p.asunto, v, on, procesado)}</h3>
    <p class="correo-linea">${trozos(p.linea, v, on, procesado)}</p>
    ${procesado ? html`<p class="correo-pie mono">La máquina lee el asunto y la primera línea. <span class="pal descartada">Tachado</span> = no lo mira.</p>` : nothing}
  </article>`;
}

// ------------------------------------------------------------------ columna izquierda, según el momento

function cascada(r: Inferencia, completa: Inferencia) {
  const filas = [{ nombre: 'sesgo', aporte: r.sesgo, conocida: true, fuera: false }, ...completa.contribuciones.map((c) => ({ nombre: c.palabra, aporte: c.aporte, conocida: c.conocida, fuera: !r.contribuciones.some((x) => x.palabra === c.palabra) }))];
  const max = Math.max(0.3, ...filas.map((f) => Math.abs(f.aporte)), Math.abs(r.z));
  const barra = (x: number) => html`<span class="cas-eje"><i class=${tono(x)} style=${`width:${(Math.abs(x) / max) * 50}%;${x >= 0 ? 'left:50%' : `right:50%`}`}></i></span>`;
  return html`<div class="cascada" role="table" aria-label="Aportes a la suma">
    <p class="cas-cab mono"><span>← no spam</span><span>spam →</span></p>
    ${filas.map((f) => html`<div class="cas-fila ${f.fuera ? 'fuera' : ''}" role="row">
      <span class="cas-nombre">${f.nombre === 'sesgo' ? html`<em>sesgo</em>` : f.nombre}</span>
      ${f.conocida ? barra(f.fuera ? 0 : f.aporte) : html`<span class="cas-eje sin">sin perilla</span>`}
      <span class="cas-valor mono ${tono(f.fuera ? 0 : f.aporte)}">${f.fuera ? 'tachada' : num(f.aporte, 2, true)}</span>
    </div>`)}
    <div class="cas-fila total" role="row"><span class="cas-nombre">suma z</span>${barra(r.z)}<span class="cas-valor mono ${tono(r.z)}">${num(r.z, 2, true)}</span></div>
    <p class="cas-pie mono">σ(${num(r.z, 2, true)}) = ${num(r.p, 3)} → ${pct(r.p)} de spam</p>
  </div>`;
}

function matriz(titulo: string, c: Confusion, fantasma = false) {
  return html`<div class="matriz ${fantasma ? 'fantasma' : ''}">
    <p class="matriz-t">${titulo} <b class="mono">${c.aciertos}/${c.total}</b></p>
    <div class="matriz-g mono">
      <span></span><span class="eje">dijo spam</span><span class="eje">dijo no spam</span>
      <span class="eje">era spam</span><span class="celda ok" title="Spam detectado">${c.vp}</span><span class="celda fn" title="Falso negativo: spam que pasó">${c.fn}</span>
      <span class="eje">era legítimo</span><span class="celda fp" title="Falso positivo: correo legítimo marcado como spam">${c.fp}</span><span class="celda ok" title="Correo legítimo que pasó">${c.vn}</span>
    </div>
  </div>`;
}

function izquierda(v: Vista, on: Manejadores) {
  const e = v.estado;
  const n = e.etiquetas.length;
  if (e.momento <= 2) {
    const puedeEtiquetar = ACTIVO && v.correo && (e.momento === 2 || n === 0);
    return html`
      ${v.correo ? tarjetaCorreo(v.correo, v, on, e.momento === 1 && n === 1) : nothing}
      ${e.momento === 1 && n === 1 ? html`<p class="pista">Tu etiqueta: <b class=${e.etiquetas[0] ? 'calido' : 'frio'}>${clase(e.etiquetas[0])}</b>. Cada palabra útil se volvió una perilla.</p>` : nothing}
      ${puedeEtiquetar ? html`<div class="etiquetar" role="group" aria-label="Tu etiqueta para este correo">
        <button class="btn etiqueta calido" @click=${() => on.accion({ t: 'etiquetar', spam: true })}><kbd>1</kbd> SPAM</button>
        <button class="btn etiqueta frio" @click=${() => on.accion({ t: 'etiquetar', spam: false })}><kbd>2</kbd> NO SPAM</button>
      </div>
      <p class="pista">Correo ${n + 1} de ${VISITANTE.length}. No hay nota: la máquina aprende lo que tú decidas.</p>` : nothing}
      ${ACTIVO && e.momento === 2 && n === VISITANTE.length && !e.otros ? html`<div class="lote">
        <p><b>40 correos más</b>, ya etiquetados por otras personas: 20 de spam y 20 legítimos.</p>
        <button class="btn primario" @click=${() => on.accion({ t: 'sumar-otros' })}>Sumar los 40 ejemplos</button>
      </div>` : nothing}
      ${e.otros ? html`<div class="lote hecho"><p><b>52 ejemplos</b> en total: tus 12 y los 40 de otras personas.</p></div>` : nothing}
      ${n > 0 ? html`<p class="rot mono progreso">PROGRESO · ${v.ejemplos.length} ejemplos: <span class="calido">${v.spam} spam</span> · <span class="frio">${v.noSpam} no spam</span></p><div class="pila" aria-label="Ejemplos etiquetados">${v.correosBase.map((c) => html`<i class=${c.spam ? 'calido' : 'frio'} title=${`${c.asunto} · ${clase(c.spam)}`}></i>`)}</div>` : nothing}`;
  }
  if (e.momento === 3) {
    return html`
      ${v.correo ? tarjetaCorreo(v.correo, v, on, v.revelada) : !ACTIVO ? nothing : html`<div class="lote"><p>EVA arma un correo con piezas sueltas. Nadie lo ha clasificado: no tiene respuesta «correcta».</p>
        <button class="btn primario" @click=${() => on.accion({ t: 'desafio', semilla: Math.floor(Math.random() * 1e9) })}>Armar un correo nuevo</button></div>`}
      ${ACTIVO && v.correo && !v.revelada ? html`<div class="etiquetar tres" role="group" aria-label="Qué crees que dirá la máquina">
        <button class="btn etiqueta calido" @click=${() => on.accion({ t: 'anticipar', r: 'spam' })}><kbd>1</kbd> Dirá SPAM</button>
        <button class="btn etiqueta frio" @click=${() => on.accion({ t: 'anticipar', r: 'no' })}><kbd>2</kbd> Dirá NO SPAM</button>
        <button class="btn etiqueta" @click=${() => on.accion({ t: 'anticipar', r: 'nose' })}><kbd>3</kbd> No sé</button>
      </div>` : nothing}
      ${v.correo && v.revelada ? html`<p class="pista">Tu anticipo: <b>${e.anticipo === 'nose' ? 'no sé' : clase(e.anticipo === 'spam')}</b>.
        ${ACTIVO ? html`<button class="enlace" @click=${() => on.accion({ t: 'desafio', semilla: Math.floor(Math.random() * 1e9) })}>Probar con otro correo</button>` : nothing}</p>` : nothing}`;
  }
  if (e.momento === 4 && v.correo && v.inferencia && v.inferenciaCompleta) {
    return html`${tarjetaCorreo(v.correo, v, on, true)}
      ${cascada(v.inferencia, v.inferenciaCompleta)}`;
  }
  if (e.momento === 5) {
    return html`<div class="experimentos" role="group" aria-label="Formas de enseñar mal">
        ${(Object.keys(EXPERIMENTOS) as IdExperimento[]).map((id, i) => html`<button class="exp ${e.experimento === id ? 'activo' : ''}" aria-pressed=${e.experimento === id} ?disabled=${!ACTIVO} @click=${() => on.accion({ t: 'experimento', id })}>
          <kbd>${i + 1}</kbd><b>${EXPERIMENTOS[id].titulo}</b><span>${EXPERIMENTOS[id].que}</span></button>`)}
      </div>
      <p class="pista">Datos de entrenamiento ahora: <b class="calido">${v.spam} de spam</b> · <b class="frio">${v.noSpam} legítimos</b>.</p>
      <div class="pila" aria-hidden="true">${v.ejemplos.map((x) => html`<i class=${x.spam ? 'calido' : 'frio'}></i>`)}</div>`;
  }
  // Momento 6: los objetos del recorrido.
  const completa = v.desafioBase;
  const objetos: [string, string][] = [
    ['Diste ejemplos', `${v.correosBase.length} correos: 12 tuyos y 40 de otras personas`],
    ['Pusiste etiquetas', `${v.correosBase.filter((c) => c.spam).length} de spam y ${v.correosBase.filter((c) => !c.spam).length} legítimos`],
    ['La máquina ajustó sus perillas', `${v.base.pesos.size} palabras y 1 sesgo`],
    ['Predijo un correo nuevo', completa && v.correo ? `«${v.correo.asunto}»: ${clase(completa.spam)}, ${pct(completa.p)}` : '—'],
    ['Encontramos sus errores', `${v.medidaBase.fp} legítimos marcados como spam y ${v.medidaBase.fn} de spam que pasaron`],
    ['Cambiamos su conducta cambiando los datos', e.experimento ? `«${EXPERIMENTOS[e.experimento].titulo}»: de ${v.medidaBase.aciertos} a ${v.alterada ? v.medida.aciertos : '…'} aciertos` : '—'],
  ];
  return html`<ol class="recorrido-objetos">${objetos.map(([t, d], i) => html`<li style=${`--i:${i}`}><b>${t}</b><span>${d}</span></li>`)}</ol>
    ${!ACTIVO && !e.cierre ? nothing : e.cierre ? html`<p class="pista">Prototipo 01 terminado. El Prototipo 02, «Una máquina que genera lenguaje», llega en la siguiente entrega.</p>` : html`<div class="etiquetar" role="group">
      <button class="btn primario" @click=${() => on.accion({ t: 'cierre', dejar: 'restaurar' })}><kbd>1</kbd> Restaurar la máquina</button>
      <button class="btn" @click=${() => on.accion({ t: 'cierre', dejar: 'alterada' })}><kbd>2</kbd> Dejarla así</button>
    </div>`}`;
}

// ------------------------------------------------------------------ la neurona

const CX = 260, CY = 262, R = 138;
const lugar = (t: number) => {
  const grados = 222 - t * 264;
  const a = (grados * Math.PI) / 180;
  return { x: CX + R * Math.cos(a), y: CY - R * Math.sin(a), grados };
};
const giro = (peso: number) => Math.max(-1, Math.min(1, peso / 1.2)) * 135;

function perilla(p: Perilla) {
  const { x, y, grados } = lugar(p.t);
  const derecha = Math.cos((grados * Math.PI) / 180) >= 0;
  return svg`<g class="perilla ${p.activa ? 'activa' : ''} ${p.tachada ? 'tachada' : ''} ${tono(p.peso)}" style=${`transform:translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`}>
    <title>${p.palabra}: ${num(p.peso, 2, true)}${p.antes !== null ? ` (antes ${num(p.antes, 2, true)})` : ''}</title>
    <circle class="halo" r="17"/>
    <circle class="cuerpo" r="11"/>
    ${p.antes !== null ? svg`<line class="aguja fantasma" y2="-9" style=${`transform:rotate(${giro(p.antes)}deg)`}/>` : nothing}
    <line class="aguja" y2="-9" style=${`transform:rotate(${giro(p.peso)}deg)`}/>
    <g transform=${`rotate(${derecha ? -grados : 180 - grados})`}>
      <text class="rotulo" x=${derecha ? 18 : -18} y="4" text-anchor=${derecha ? 'start' : 'end'}>${p.palabra}<tspan class="valor" dx="5">${num(p.peso, 2, true)}</tspan></text>
    </g>
  </g>`;
}

function neurona(v: Vista) {
  const r = v.revelada ? v.inferencia : null;
  const sinPerillas = v.perillas.length === 0;
  const candado = v.estado.momento === 3 || v.estado.momento === 4;
  return html`<svg class="anillo" viewBox="0 0 520 460" role="img" aria-label=${`La neurona: ${v.totalPerillas} perillas y un sesgo`}>
    <path class="arco" d=${`M ${lugar(0).x} ${lugar(0).y} A ${R} ${R} 0 1 1 ${lugar(1).x} ${lugar(1).y}`}/>
    <text class="lado frio" x="62" y="452">← NO SPAM</text><text class="lado calido" x="458" y="452" text-anchor="end">SPAM →</text>
    ${v.perillas.filter((p) => p.activa).map((p) => {
      const { x, y } = lugar(p.t);
      return svg`<line class="haz ${tono(p.peso)}" x1=${x} y1=${y} x2=${CX} y2=${CY} stroke-width=${1.2 + Math.min(5, Math.abs(p.peso) * 5)} opacity=${0.35 + Math.min(0.6, Math.abs(p.peso))}/>`;
    })}
    ${r ? svg`<line class="haz ${tono(v.modelo.sesgo)}" x1=${CX} y1=${CY + R} x2=${CX} y2=${CY} stroke-width=${1.2 + Math.min(5, Math.abs(v.modelo.sesgo) * 5)} opacity=${0.35 + Math.min(0.6, Math.abs(v.modelo.sesgo))}/>` : nothing}
    ${repeat(v.perillas, (p) => p.palabra, perilla)}
    <g class="perilla sesgo ${r ? 'activa' : ''} ${tono(v.modelo.sesgo)}" style=${`transform:translate(${CX}px,${CY + R}px)`}>
      <title>Sesgo: ${num(v.modelo.sesgo, 2, true)}</title>
      <circle class="halo" r="20"/><circle class="cuerpo" r="14"/>
      ${v.alterada ? svg`<line class="aguja fantasma" y2="-12" style=${`transform:rotate(${giro(v.base.sesgo)}deg)`}/>` : nothing}
      <line class="aguja" y2="-12" style=${`transform:rotate(${giro(v.modelo.sesgo)}deg)`}/>
      <text class="rotulo" y="34" text-anchor="middle">sesgo<tspan class="valor" dx="5">${num(v.modelo.sesgo, 2, true)}</tspan></text>
    </g>
    <g class="centro ${r ? tono(r.z) : ''}">
      <circle cx=${CX} cy=${CY} r="42"/>
      <text class="centro-eti" x=${CX} y=${CY - 12} text-anchor="middle">suma z</text>
      <text class="centro-z" x=${CX} y=${CY + 16} text-anchor="middle">${r ? num(r.z, 2, true) : sinPerillas ? '0' : '?'}</text>
    </g>
    ${candado ? svg`<g class="candado" transform="translate(8 8)"><title>Al usar la máquina, sus parámetros no cambian</title><rect y="8" width="18" height="14" rx="3"/><path d="M4 8V5a5 5 0 0 1 10 0v3" fill="none"/></g><text class="candado-t" x="34" y="25">parámetros fijos</text>` : nothing}
    ${sinPerillas ? svg`<text class="vacio" x=${CX} y="150" text-anchor="middle">Sin perillas todavía</text>` : nothing}
  </svg>
  <p class="anillo-pie mono">${v.totalPerillas === 0 ? 'La máquina no tiene ningún parámetro ajustado.' : v.perillas.length < v.totalPerillas ? `Se ven ${v.perillas.length} de ${v.totalPerillas} perillas: las de más peso hacia cada lado y las del correo.` : `${v.totalPerillas} perillas (una por palabra conocida) y 1 sesgo.`}</p>`;
}

function curvaSigmoide(v: Vista) {
  const X = (z: number) => 30 + ((Math.max(-6, Math.min(6, z)) + 6) / 12) * 460;
  const Y = (p: number) => 92 - p * 76;
  const d = Array.from({ length: 61 }, (_, i) => -6 + i * 0.2).map((z, i) => `${i ? 'L' : 'M'}${X(z).toFixed(1)} ${Y(sigmoide(z)).toFixed(1)}`).join(' ');
  const r = v.revelada ? v.inferencia : null;
  const antes = v.revelada && v.inferenciaCompleta && v.tachadas.length > 0 ? v.inferenciaCompleta : null;
  return html`<svg class="curva" viewBox="0 0 520 112" role="img" aria-label=${r ? `La curva convierte la suma ${num(r.z, 2, true)} en ${pct(r.p)}` : 'La curva que convierte la suma en una probabilidad'}>
    <line class="guia" x1="30" x2="490" y1=${Y(0.5)} y2=${Y(0.5)}/><line class="guia" x1=${X(0)} x2=${X(0)} y1=${Y(1)} y2=${Y(0)}/>
    <text class="eje" x="30" y="108">z = −6</text><text class="eje" x=${X(0)} y="108" text-anchor="middle">0</text><text class="eje" x="490" y="108" text-anchor="end">+6</text>
    <text class="eje" x="26" y=${Y(1) + 4} text-anchor="end">100 %</text><text class="eje" x="26" y=${Y(0.5) + 4} text-anchor="end">50</text>
    <path class="sig" d=${d}/>
    ${antes ? svg`<circle class="punto fantasma" r="6" style=${`transform:translate(${X(antes.z)}px,${Y(antes.p)}px)`}/>` : nothing}
    ${r ? svg`<g class="punto ${tono(r.z)}" style=${`transform:translate(${X(r.z)}px,${Y(r.p)}px)`}><circle r="7"/><text y="-12" text-anchor=${r.z > 3.5 ? 'end' : r.z < -3.5 ? 'start' : 'middle'}>${pct(r.p)}</text></g>` : nothing}
  </svg>`;
}

// ------------------------------------------------------------------ la medida

function muro(v: Vista, ui: Ui, on: Manejadores) {
  const apagado = v.ejemplos.length === 0;
  const detalle = ui.baldosa !== null ? EVALUACION[ui.baldosa] : null;
  const pd = ui.baldosa !== null ? v.medida.predicciones[ui.baldosa] : null;
  return html`<div class="muro-caja">
    <div class="muro ${apagado ? 'apagado' : ''}">
      ${EVALUACION.map((c, i) => {
        const p = v.medida.predicciones[i];
        const antes = v.alterada ? v.medidaBase.predicciones[i].spam === c.spam : null;
        const estado = apagado ? 'sin' : p.spam === c.spam ? 'ok' : p.spam ? 'fp' : 'fn';
        return html`<button class="baldosa ${estado} ${antes === true && estado !== 'ok' ? 'nueva' : ''} ${ui.baldosa === i ? 'vista' : ''}" aria-label=${`Correo ${i + 1}: ${c.asunto}`} @click=${() => on.ui({ baldosa: ui.baldosa === i ? null : i })}></button>`;
      })}
    </div>
    <p class="leyenda mono"><span><i class="baldosa ok"></i>acierto</span><span><i class="baldosa fp"></i>legítimo marcado como spam</span><span><i class="baldosa fn"></i>spam que pasó</span></p>
    ${detalle && pd ? html`<p class="baldosa-det"><b>«${detalle.asunto}»</b> ${detalle.linea}<br><span class="mono">Referencia: ${clase(detalle.spam)} · ${apagado ? 'la máquina aún no opina' : `la máquina estima ${pct(pd.p)} de spam → ${clase(pd.spam)}`}</span></p>` : html`<p class="baldosa-det tenue">Dos filas de arriba: eran spam. Dos de abajo: eran legítimos. Toca una baldosa para leer el correo.</p>`}
  </div>`;
}

function curvaAprendizaje(v: Vista) {
  if (v.curva.length < 2) return nothing;
  const n = v.curva.length;
  const X = (i: number) => 28 + (i / (n - 1)) * 250;
  const Y = (k: number) => 62 - (k / 40) * 54;
  return html`<div class="aprendizaje">
    <p class="rot mono">ACIERTOS SEGÚN CUÁNTOS EJEMPLOS TENÍA</p>
    <svg viewBox="0 0 290 78" role="img" aria-label=${`Curva de aprendizaje: de ${v.curva[0]} a ${v.curva[n - 1]} aciertos de 40 con ${n} ejemplos`}>
      <line class="guia" x1="28" x2="278" y1=${Y(20)} y2=${Y(20)}/><text class="eje" x="24" y=${Y(20) + 3} text-anchor="end">20</text><text class="eje" x="24" y=${Y(40) + 3} text-anchor="end">40</text>
      <text class="eje" x="28" y="76">1</text><text class="eje" x="278" y="76" text-anchor="end">${n} ejemplos</text>
      <path class="traza" d=${v.curva.map((k, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(k).toFixed(1)}`).join(' ')}/>
      <circle class="fin" cx=${X(n - 1)} cy=${Y(v.curva[n - 1])} r="3.5"/>
    </svg>
  </div>`;
}

function salida(v: Vista) {
  const r = v.revelada ? v.inferencia : null;
  return html`<div class="salida ${r ? (r.spam ? 'calido' : 'frio') : ''}" aria-live="polite">
    <p class="salida-clase">${r ? clase(r.spam) : v.correo && !v.revelada && v.estado.momento === 3 ? '¿?' : v.ejemplos.length === 0 ? '50 / 50' : '—'}</p>
    <div class="medidor"><span class="frio"></span><span class="calido"></span><i style=${`left:${(r ? r.p : 0.5) * 100}%`}></i></div>
    <p class="medidor-pie mono"><span>NO SPAM</span><span>SPAM</span></p>
    <p class="probabilidad"><b class="mono">${r ? pct(r.p) : v.ejemplos.length === 0 ? '50 %' : '—'}</b><span>probabilidad de spam, estimada para el correo en pantalla</span></p>
  </div>`;
}

function medida(v: Vista, ui: Ui, on: Manejadores) {
  const m = v.medida;
  return html`
    <p class="precision"><b class="mono">${v.ejemplos.length ? `${m.aciertos}/${m.total}` : '—'}</b><span>PRECISIÓN${v.ejemplos.length ? ` · ${pct(m.aciertos / m.total)}` : ''}<br>aciertos en correos que la máquina no usó para aprender</span></p>
    ${v.estado.momento >= 5 && v.estado.experimento ? html`<div class="matrices">${matriz('Antes', v.medidaBase, true)}${matriz(v.alterada ? 'Ahora' : 'Restaurada', v.medida)}</div>` : nothing}
    ${muro(v, ui, on)}
    ${v.estado.otros && !v.alterada ? curvaAprendizaje(v) : nothing}
    ${ui.docente && v.ejemplos.length ? html`<p class="docente-nota mono">MODO DOCENTE · Con los mismos datos, Bayes ingenuo acierta ${v.aciertosBayes}/${m.total}; la regresión logística, ${m.aciertos}/${m.total}.</p>` : nothing}`;
}

// ------------------------------------------------------------------ inspector

function inspector(v: Vista, ui: Ui, on: Manejadores) {
  const r = v.revelada ? v.inferencia : null;
  const pesos = [...v.modelo.pesos].sort((a, b) => b[1] - a[1]);
  const pestana = (id: Ui['nivel'], n: number, t: string) => html`<button role="tab" aria-selected=${ui.nivel === id} @click=${() => on.ui({ nivel: id })}><kbd>${n}</kbd> ${t}</button>`;
  return html`<aside class="inspector" aria-label="Inspector">
    <header><b>Inspector</b><button class="cerrar" aria-label="Cerrar el inspector" @click=${() => on.ui({ inspector: false })}>×</button></header>
    <div class="pestanas" role="tablist">${pestana('intuicion', 1, 'Intuición')}${pestana('numeros', 2, 'Números')}${pestana('formula', 3, 'Fórmula')}</div>
    <div class="inspector-cuerpo">
    ${ui.nivel === 'intuicion' ? html`
      <p>La máquina mira qué <b>palabras</b> tiene el correo. Cada palabra que conoce tiene una <b>perilla</b>: un número que empuja hacia SPAM (positivo) o hacia NO SPAM (negativo).</p>
      <p>Suma los empujones de las palabras presentes, agrega su <b>sesgo</b> (lo que opina antes de leer nada) y pasa la suma por una curva que la convierte en una probabilidad entre 0 y 100 %.</p>
      <p><b>Entrenar</b> es ajustar las perillas para equivocarse lo menos posible con los ejemplos etiquetados. <b>Usar</b> la máquina no cambia ninguna perilla.</p>
      <p class="tenue">Lo sólido y opaco son parámetros aprendidos. La luz es lo que se calcula para el correo en pantalla.</p>
      <h4>Criterio de las etiquetas de referencia</h4>
      <p class="tenue"><b>Spam:</b> ${CRITERIO.spam}</p><p class="tenue"><b>No spam:</b> ${CRITERIO.no_spam}</p><p class="tenue">${CRITERIO.fronterizos}</p>` : nothing}
    ${ui.nivel === 'numeros' ? html`
      ${r ? html`<h4>El correo en pantalla</h4><table class="mono"><tbody>
        <tr><td>sesgo</td><td>${num(r.sesgo, 4, true)}</td></tr>
        ${r.contribuciones.map((c) => html`<tr><td>${c.palabra}</td><td>${c.conocida ? num(c.aporte, 4, true) : '0 (sin perilla)'}</td></tr>`)}
        <tr class="total"><td>suma z</td><td>${num(r.z, 4, true)}</td></tr><tr class="total"><td>σ(z)</td><td>${num(r.p, 4)}</td></tr></tbody></table>` : html`<p class="tenue">Todavía no hay un cálculo que mostrar para el correo en pantalla.</p>`}
      <h4>Las ${pesos.length} perillas</h4>
      <table class="mono"><tbody><tr><td><em>sesgo</em></td><td>${num(v.modelo.sesgo, 4, true)}</td></tr>${pesos.map(([p, w]) => html`<tr><td>${p}</td><td class=${tono(w)}>${num(w, 4, true)}</td></tr>`)}</tbody></table>
      <p class="tenue mono">Entrenada con ${v.ejemplos.length} ejemplos en ${v.modelo.iteraciones} pasos de Newton. λ = ${v.modelo.lambda}.</p>` : nothing}
    ${ui.nivel === 'formula' ? html`
      <p>La probabilidad de spam de un correo:</p>
      <p class="formula">p = σ( b + Σ<sub>i</sub> w<sub>i</sub>·x<sub>i</sub> ) &nbsp;&nbsp; σ(z) = 1 / (1 + e<sup>−z</sup>)</p>
      <p class="tenue">x<sub>i</sub> vale 1 si la palabra i está en el correo y 0 si no; w<sub>i</sub> es su perilla; b es el sesgo. Por eso cada palabra presente aporta exactamente w<sub>i</sub>.</p>
      ${r ? html`<p class="formula">σ(${num(r.z, 3, true)}) = ${num(r.p, 4)}</p>` : nothing}
      <p>Al entrenar se buscan los w y b que hacen mínimo:</p>
      <p class="formula">Σ<sub>ejemplos</sub> [ log(1 + e<sup>z</sup>) − y·z ] + (λ/2)·( b² + Σ w<sub>i</sub>² )</p>
      <p class="tenue">y vale 1 si el ejemplo está etiquetado como spam. El segundo término (regularización, λ = ${v.modelo.lambda}) evita perillas enormes y hace que la solución sea única: no depende del orden en que etiquetaste. Valor alcanzado: ${num(v.modelo.perdida, 4)}.</p>
      <p class="tenue">Es una <b>regresión logística</b>: una sola neurona artificial.</p>` : nothing}
    </div>
    <footer class="tenue">Correos inventados para el laboratorio. Las frases de EVA las escribió el equipo: no las produce un modelo. Todo se calcula en tu navegador.</footer>
  </aside>`;
}

// ------------------------------------------------------------------ armazón: la escena y su cámara

export function app(v: Vista, ui: Ui, on: Manejadores) {
  const e = v.estado;
  const momento = MOMENTOS_P1[e.momento - 1];
  const paso = ui.pasos[ui.paso];
  const ultimo = ui.paso === ui.pasos.length - 1;
  ACTIVO = ultimo;
  const seguir = puedeAvanzar(e);
  const foco = paso.foco;
  const en = (...f: string[]) => (f.includes(foco) ? 'foco' : '');
  return html`
  <header class="cab">
    <a class="marca" href="./" aria-label="EVA Lab 001: Dentro de la máquina"><span class="eva-mini">${ISO}</span><span><b>EVA LAB 001</b><small>Dentro de la máquina</small></span></a>
    <nav class="hitos" aria-label="Momentos del prototipo 01">
      <ol>${MOMENTOS_P1.map((m, i) => {
        const alcanzable = ui.docente || i + 1 <= e.momento;
        return html`<li><button class=${i + 1 === e.momento ? 'actual' : i + 1 < e.momento ? 'hecho' : ''} ?disabled=${!alcanzable} aria-current=${i + 1 === e.momento ? 'step' : 'false'} title=${`${i + 1}. ${m.titulo}${i + 1 < e.momento ? ' (volver aquí)' : ''}`} @click=${() => on.irA(i + 1)}><span>${i + 1}</span></button></li>`;
      })}</ol>
      <span class="hitos-t"><b>${momento.titulo}</b>${ui.docente ? html`<small class="mono"> · ${momento.objetivo}</small>` : nothing}</span>
    </nav>
    <div class="cab-der">
      <button class="chico" aria-pressed=${ui.historial} @click=${() => on.ui({ historial: !ui.historial, inspector: false })}><kbd>H</kbd> Historial</button>
      <button class="chico" aria-pressed=${ui.inspector} @click=${() => on.ui({ inspector: !ui.inspector, historial: false })}><kbd>I</kbd> Inspector</button>
    </div>
  </header>
  <main class="escena" data-foco=${foco} data-momento=${e.momento}>
    <div class="mundo ${foco === 'todo' ? 'todo' : ''}">
      <section class="estacion e-correo ${en('correo')}" data-e="correo" aria-label="Bandeja de entrada">
        <h2 class="est-t mono">${e.momento === 5 ? 'LOS DATOS' : e.momento === 6 ? 'EL RECORRIDO' : 'BANDEJA DE ENTRADA'}</h2>${izquierda(v, on)}
      </section>
      <section class="estacion e-maquina ${en('maquina', 'curva')}" data-e="maquina" aria-label="La neurona">
        <h2 class="est-t mono">LA NEURONA</h2>
        <div class="anillo-caja ${foco === 'curva' ? 'penumbra' : ''}">${neurona(v)}</div>
        <div class="curva-caja ${e.momento >= 3 ? '' : 'oculta'} ${foco === 'maquina' ? 'penumbra' : ''}" data-e="curva"><p class="rot mono">DE LA SUMA A LA PROBABILIDAD</p>${curvaSigmoide(v)}</div>
      </section>
      <div class="columna">
        <section class="estacion e-salida ${en('salida')}" data-e="salida" aria-label="Salida"><h2 class="est-t mono">SALIDA</h2>${salida(v)}</section>
        <section class="estacion e-muro ${en('muro')} ${e.momento === 1 ? 'oculta' : ''}" data-e="muro" aria-label="Muro de evaluación"><h2 class="est-t mono">MURO DE EVALUACIÓN</h2>${medida(v, ui, on)}</section>
      </div>
    </div>
  </main>
  <footer class="eva-barra">
    <div class="eva-dice" data-pose=${ui.dicho.pose}>
      <span class="eva-mini grande">${ISO}</span>
      <div class="eva-texto" aria-live="polite"><p>${ui.dicho.texto}</p>${ui.dicho.nota ? html`<p class="nota">${ui.dicho.nota}</p>` : nothing}</div>
    </div>
    <div class="transporte">
      <div class="botones">
        <button class="chico redondo" ?disabled=${ui.paso === 0} aria-label="Paso anterior" title="Paso anterior (←)" @click=${() => on.paso(-1)}>←</button>
        <span class="puntos" aria-label=${`Paso ${ui.paso + 1} de ${ui.pasos.length}`}>${ui.pasos.map((_, i) => html`<i class=${i === ui.paso ? 'actual' : i < ui.paso ? 'hecho' : ''}></i>`)}</span>
        ${!ultimo ? html`<button class="btn primario seguir" @click=${() => on.paso(1)}>Seguir <kbd>↵</kbd></button>`
          : seguir ? html`<button class="btn primario seguir" @click=${() => on.accion({ t: 'avanzar' })}>Siguiente momento <kbd>↵</kbd></button>`
          : e.momento === MOMENTOS_P1.length && e.cierre ? html`<span class="te-toca mono">Fin del prototipo 01</span>`
          : html`<span class="te-toca mono">Te toca a ti</span>`}
      </div>
      <button class="enlace menor" ?disabled=${!e.etiquetas.length} @click=${on.deshacer} title="Vuelve una acción atrás y recalcula todo">Rebobinar una acción</button>
    </div>
  </footer>
  ${ui.inspector ? inspector(v, ui, on) : nothing}
  ${ui.historial ? html`<aside class="historial" aria-label="Historial de EVA"><header><b>Lo que ha dicho EVA</b><button class="cerrar" aria-label="Cerrar el historial" @click=${() => on.ui({ historial: false })}>×</button></header>
    <ol>${ui.dichos.map((d) => html`<li><span class="mono">${d.momento}</span><p>${d.texto}${d.nota ? html`<br><span class="tenue">${d.nota}</span>` : nothing}</p></li>`)}</ol>
    <footer><button class="chico" @click=${on.reiniciar}>Empezar el prototipo de nuevo</button></footer></aside>` : nothing}`;
}
