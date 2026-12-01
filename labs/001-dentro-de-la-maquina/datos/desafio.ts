/**
 * El correo del «primer desafío». No lo escribe un modelo: se arma combinando fragmentos escritos por el equipo
 * (asunto, gancho y cierre de una misma situación), con una semilla, y se comprueba que no exista entre los correos
 * de aprender ni de medir. No tiene etiqueta de referencia: nadie lo ha clasificado.
 */
import { azar, elegir } from '@nucleo/matematica/azar';
import { type Correo, EVALUACION, OTROS, VISITANTE, textoDe } from './correos';

interface Situacion {
  de: string[];
  asunto: string[];
  gancho: string[];
  cierre: string[];
}

/** Situaciones a propósito ambiguas: mezclan palabras que la máquina asocia a spam con otras que asocia a correo legítimo. */
const SITUACIONES: Situacion[] = [
  {
    de: ['Cobranza Servicios', 'Luz del Valle', 'Pagos en Línea'],
    asunto: ['Factura pendiente: último aviso', 'Tu boleta vence mañana', 'Aviso de pago de tu cuenta'],
    gancho: ['Tu boleta de la luz está disponible;', 'Detectamos un pago pendiente en tu cuenta;', 'Adjunto la factura de noviembre;'],
    cierre: ['haz clic ahora para evitar el corte.', 'puedes pagar en línea antes del viernes.', 'verifica tus datos en este enlace.'],
  },
  {
    de: ['Banco Austral', 'Avisos Banco', 'Banca Personas'],
    asunto: ['Comprobante de tu transferencia', 'Movimiento extraño en tu tarjeta', 'Tu cuenta: aviso importante'],
    gancho: ['Recibiste una transferencia en tu cuenta corriente;', 'Tu tarjeta registra una compra que no reconocemos;', 'Ya está disponible la cartola del banco;'],
    cierre: ['guarda este comprobante.', 'confirma tu clave para liberar el dinero.', 'revisa el detalle en el sitio del banco.'],
  },
  {
    de: ['Centro de Estudiantes', 'Sorteos Campus', 'Secretaría de Derecho'],
    asunto: ['Ganaste una beca de materiales', 'Sorteo entre quienes rindieron la prueba', 'Premio para la mejor ayudantía'],
    gancho: ['Felicidades: saliste en el sorteo de la biblioteca;', 'La secretaría publicó la lista de ganadores;', 'Tu nombre quedó elegido entre los estudiantes de la sala 204;'],
    cierre: ['reclama tu premio gratis en la oficina.', 'pasa a retirarlo el lunes después de la clase.', 'envía tus datos ahora para cobrar.'],
  },
  {
    de: ['Encomiendas Andes', 'Librería Jurídica', 'Despacho a Domicilio'],
    asunto: ['Tu pedido de libros va en camino', 'No pudimos entregar tu encomienda', 'Envío retenido: falta un dato'],
    gancho: ['El manual que compraste salió hoy de la bodega;', 'El repartidor pasó por tu casa y no había nadie;', 'Tu paquete quedó retenido en la oficina;'],
    cierre: ['llega el martes entre las 9 y las 13.', 'paga el envío pendiente haciendo clic aquí.', 'confirma tu dirección respondiendo este correo.'],
  },
  {
    de: ['Recursos Humanos', 'Empleos Express', 'Jefa de Práctica'],
    asunto: ['Oferta de práctica en el estudio', 'Gana experiencia desde tu casa', 'Reunión por tu postulación'],
    gancho: ['Revisamos tu informe y nos gustó;', 'Buscamos estudiantes para trabajar dos horas al día;', 'Adjunto el acta de la entrevista del lunes;'],
    cierre: ['te esperamos en la reunión del jueves a las 10.', 'ingreso garantizado desde la primera semana.', 'dime si alcanzas a revisar los plazos.'],
  },
  {
    de: ['Tienda Mirador', 'Revista Jurídica', 'Club de Lectura'],
    asunto: ['Descuento para estudiantes de Derecho', 'Boletín: oferta en códigos y manuales', 'Sólo por hoy: suscripción gratis'],
    gancho: ['En el boletín al que te suscribiste van las novedades del mes;', 'Tenemos una oferta exclusiva para ti;', 'Los manuales de Civil y Procesal están con descuento;'],
    cierre: ['compra ahora con un clic.', 'la promoción vence el domingo.', 'puedes darte de baja cuando quieras.'],
  },
];

const EXISTENTES = new Set([...VISITANTE, ...OTROS, ...EVALUACION].map(textoDe));

/** La misma semilla arma siempre el mismo correo. */
export function componer(semilla: number): Correo {
  const r = azar(semilla);
  for (;;) {
    const s = elegir(r, SITUACIONES);
    const correo: Correo = { id: `d${semilla}`, de: elegir(r, s.de), asunto: elegir(r, s.asunto), linea: `${elegir(r, s.gancho)} ${elegir(r, s.cierre)}`, spam: false, tema: 'desafio' };
    if (!EXISTENTES.has(textoDe(correo))) return correo;
  }
}

/** Cuántos correos distintos se pueden armar. */
export const COMBINACIONES = SITUACIONES.reduce((n, s) => n + s.asunto.length * s.gancho.length * s.cierre.length, 0);
