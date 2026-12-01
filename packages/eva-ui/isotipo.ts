/**
 * El isotipo de EVA (el cuadrado sobre la X) como SVG. La geometría es la de eva.proyecto01/src/lib/brand.ts, la
 * misma que usa el sitio de Aldunate: ocho piezas rígidas que sólo se trasladan y giran. Las poses se animan solas
 * porque cada pieza lleva su posición en `transform` (CSS).
 */
const STROKE = 0.75, SIDE = 10, CAP = 6, HALF = 4.8, STACK_GAP = 2.7, DETACH = 1.1, SEAM = 0.05;
const SLOPE = Math.atan2(CAP, HALF);
const CUT = STROKE / Math.sin(SLOPE), DROP = STROKE / Math.cos(SLOPE), REACH = CAP - DROP / 2;
const X_CENTER = SIDE + STACK_GAP + REACH;
type Punto = [number, number];
type Lugar = [number, number, number];
const BAR: Punto[] = [[-SIDE / 2, -STROKE / 2], [SIDE / 2, -STROKE / 2], [SIDE / 2, STROKE / 2], [-SIDE / 2, STROKE / 2]];
const ARM: Punto[] = [[-HALF, -REACH], [CUT - HALF, -REACH], [0, -DROP / 2], [0, DROP / 2]];
const espejo = (f: Punto[], sx: number, sy: number): Punto[] => f.map(([x, y]) => [x * sx, y * sy]);
const FORMAS: Record<string, Punto[]> = { q1: BAR, q2: BAR, q3: BAR, q4: BAR, x1: ARM, x2: espejo(ARM, -1, 1), x3: espejo(ARM, 1, -1), x4: espejo(ARM, -1, -1) };
const cruz = (cx: number, cy: number): Record<string, Lugar> => ({ x1: [cx, cy, 0], x2: [cx, cy, 0], x3: [cx, cy, 0], x4: [cx, cy, 0] });

export type Pose = 'reposo' | 'espera';
const POSES: Record<Pose, Record<string, Lugar>> = {
  reposo: { q1: [SIDE / 2, STROKE / 2, 0], q2: [SIDE - STROKE / 2, SIDE / 2, 90], q3: [SIDE / 2, SIDE - STROKE / 2, 0], q4: [STROKE / 2, SIDE / 2, 90], ...cruz(SIDE / 2, X_CENTER) },
  // El cuadrado se desacopla: EVA espera al visitante.
  espera: { q1: [SIDE / 2, STROKE / 2 - DETACH, 0], q2: [SIDE - STROKE / 2 + DETACH, SIDE / 2, 90], q3: [SIDE / 2, SIDE - STROKE / 2 + DETACH, 0], q4: [STROKE / 2 - DETACH, SIDE / 2, 90], ...cruz(SIDE / 2, X_CENTER) },
};
const CORE = ['#dcf2ff', '#f4f6ff', '#f5e6ff'];
const ALTO = X_CENTER + REACH, PAD = 1.8;
const trans = ([x, y, a]: Lugar) => `translate(${+x.toFixed(3)}px, ${+y.toFixed(3)}px) rotate(${a}deg)`;

let n = 0;
export function isotipo(pose: Pose = 'reposo'): string {
  const id = `eva${n++}`;
  const piezas = Object.entries(FORMAS)
    .map(([k, f]) => `<g class="pz" data-p="${k}" style="transform:${trans(POSES[pose][k])}"><polygon points="${f.map((p) => p.map((v) => +v.toFixed(3)).join(',')).join(' ')}"/></g>`)
    .join('');
  return `<svg class="eva-iso" viewBox="${-PAD} ${-PAD - 0.4} ${SIDE + PAD * 2} ${ALTO + PAD * 2 + 0.4}" aria-hidden="true" focusable="false">
    <defs><linearGradient id="${id}-g" gradientUnits="userSpaceOnUse" x1="0" x2="${SIDE}" y1="0" y2="0">
      <stop offset="0" stop-color="${CORE[0]}"/><stop offset=".5" stop-color="${CORE[1]}"/><stop offset="1" stop-color="${CORE[2]}"/></linearGradient></defs>
    <g fill="url(#${id}-g)" stroke="url(#${id}-g)" stroke-width="${SEAM}">${piezas}</g></svg>`;
}

/** Cambia la pose de un isotipo ya dibujado. */
export function posar(svg: Element, pose: Pose) {
  svg.querySelectorAll<SVGGElement>('.pz').forEach((g) => {
    g.style.transform = trans(POSES[pose][g.dataset.p as string]);
  });
}
