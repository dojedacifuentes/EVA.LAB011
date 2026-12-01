# Reproduce el entrenamiento del mini-GPT (referencia/entrenar_original.py, copiado sin cambios del repositorio
# simulador-red-neuronal) y, además de los pesos finales, guarda lo que el laboratorio necesita para mostrar cómo
# aprendió: «fotos» del modelo en ocho pasos, la pérdida de cada paso, la separación entre los nombres que usó para
# aprender y los que sólo sirven para comprobar, y un manifiesto con la procedencia de todo.
#
# El bucle es el del original, línea por línea, y consume los números al azar en el mismo orden: los pesos finales
# tienen que salir idénticos a los publicados en clase-1 (pruebas/fixtures/pesos-clase-1.json). Si no, falla.
#
#   python referencia/entrenar.py
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import entrenar_original as o  # noqa: E402

RAIZ = AQUI.parent
SALIDA = RAIZ / 'labs' / '001-dentro-de-la-maquina' / 'datos' / 'minigpt'
FOTOS = [0, 10, 25, 50, 100, 200, 400, 750]
SEMILLA_SEPARACION, SEMILLA_INICIO, SEMILLA_MUESTRAS = 20261122, 5, 7
PASOS, PARAR, LOTE, LR, WD = 3000, 750, 96, 2.5e-3, 0.1
B1, B2, EPS_ADAM, CALENTAMIENTO = 0.9, 0.99, 1e-8, 100


def lista(a):
    return [[float(x) for x in f] for f in a] if a.ndim == 2 else [float(x) for x in a]


def empaquetar(p):
    """Los pesos con el mismo formato y el mismo redondeo (4 decimales) que el pesos.js publicado."""
    p = {k: np.round(v, 4) for k, v in p.items()}
    return {
        'wte': lista(p['wte']), 'wpe': lista(p['wpe']), 'lnfg': lista(p['lnfg']), 'lnfb': lista(p['lnfb']),
        'bloques': [{k: lista(p[f'{k}{b}']) for k in ('ln1g', 'ln1b', 'wqkv', 'bqkv', 'wo', 'bo', 'ln2g', 'ln2b', 'wfc', 'bfc', 'wpr', 'bpr')}
                    for b in range(o.L)],
    }, p


def sha(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def escribir(nombre, datos):
    ruta = SALIDA / nombre
    ruta.write_text(json.dumps(datos, separators=(',', ':'), ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'  {nombre}  {ruta.stat().st_size / 1024:.0f} KB')
    return ruta


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    o.gradcheck()
    nombres = o.cargar()
    rng = np.random.default_rng(SEMILLA_SEPARACION)
    orden = rng.permutation(len(nombres))
    corte = int(len(nombres) * 0.9)
    tr = [nombres[i] for i in orden[:corte]]
    va = [nombres[i] for i in orden[corte:]]
    xtr, ytr, mtr = o.tensores(tr)
    xva, yva, mva = o.tensores(va)
    rng = np.random.default_rng(SEMILLA_INICIO)
    p = o.iniciar(rng)
    mo = {k: np.zeros_like(v) for k, v in p.items()}
    ve = {k: np.zeros_like(v) for k, v in p.items()}

    fotos, curva = [], []

    def foto(paso):
        """Una foto no gasta números del azar del entrenamiento: usa su propio generador."""
        pesos, redondeados = empaquetar(p)
        lt, _ = o.perdida(p, xtr, ytr, mtr)
        lv, _ = o.perdida(p, xva, yva, mva)
        ltr, _ = o.perdida(redondeados, xtr, ytr, mtr)
        lvr, _ = o.perdida(redondeados, xva, yva, mva)
        r = np.random.default_rng(SEMILLA_MUESTRAS)
        muestras = [o.generar(redondeados, r, temp=0.8) for _ in range(12)]
        fotos.append({'paso': paso, 'aprender': float(lt), 'comprobar': float(lv),
                      'aprender_redondeado': float(ltr), 'comprobar_redondeado': float(lvr),
                      'muestras': muestras, 'pesos': pesos})
        print(f'paso {paso:4d}  aprender {lt:.4f}  comprobar {lv:.4f}   {" ".join(muestras[:6])}')

    foto(0)
    for paso in range(1, PARAR + 1):
        lr = LR * min(1, paso / CALENTAMIENTO) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * paso / PASOS)))
        i = rng.integers(0, len(tr), LOTE)
        loss, c = o.perdida(p, xtr[i], ytr[i], mtr[i])
        g = o.atras(p, c)
        for k in p:
            mo[k] = B1 * mo[k] + (1 - B1) * g[k]
            ve[k] = B2 * ve[k] + (1 - B2) * g[k] ** 2
            if p[k].ndim == 2 and k not in ('wte', 'wpe'):
                p[k] -= lr * WD * p[k]
            p[k] -= lr * (mo[k] / (1 - B1 ** paso)) / (np.sqrt(ve[k] / (1 - B2 ** paso)) + EPS_ADAM)
        curva.append({'paso': paso, 'lote': round(float(loss), 5), 'tasa': lr})
        if paso in FOTOS:
            foto(paso)

    final, _ = empaquetar(p)
    publicado = json.loads((RAIZ / 'pruebas' / 'fixtures' / 'pesos-clase-1.json').read_text(encoding='utf-8'))
    iguales = all(final[k] == publicado[k] for k in final)
    print('pesos finales idénticos a los publicados en clase-1:', iguales)
    assert iguales, 'el entrenamiento no reprodujo los pesos publicados'

    SALIDA.mkdir(parents=True, exist_ok=True)
    cfg = {'V': o.V, 'T': o.T, 'D': o.D, 'H': o.H, 'L': o.L, 'M': o.M}
    ultima = fotos[-1]
    archivos = {
        'pesos.json': escribir('pesos.json', {'cfg': cfg, 'vocab': o.VOCAB, **final}),
        'fotos.json': escribir('fotos.json', {'cfg': cfg, 'vocab': o.VOCAB, 'fotos': fotos}),
        'curva.json': escribir('curva.json', curva),
        'nombres.json': escribir('nombres.json', {'aprender': tr, 'comprobar': va}),
    }
    manifiesto = {
        'modelo': 'mini-GPT de nombres (arquitectura de GPT-2 a escala de juguete)',
        'origen': 'simulador-red-neuronal/entrenar/entrenar.py, copiado sin cambios en referencia/entrenar_original.py',
        'verificado': 'los pesos finales coinciden, número por número, con clase-1/js/vendor/minigpt/pesos.js',
        'cfg': cfg,
        'parametros': int(sum(v.size for v in p.values())),
        'datos': {'nombres': len(nombres), 'aprender': len(tr), 'comprobar': len(va), 'letras_de_aprendizaje': int(mtr.sum()),
                  'filtro': 'de 2 a 11 letras, sólo a–z y ñ, sin repetidos'},
        'entrenamiento': {
            'optimizador': 'Adam con decaimiento de pesos desacoplado (AdamW), escrito a mano en NumPy',
            'beta1': B1, 'beta2': B2, 'epsilon': EPS_ADAM, 'tasa_maxima': LR, 'decaimiento': WD,
            'decaimiento_se_aplica_a': 'matrices de los bloques (no a las tablas de letras y posiciones, ni a sesgos ni normalizaciones)',
            'calentamiento_pasos': CALENTAMIENTO, 'programa': 'coseno sobre 3000 pasos con piso de 0,15; detenido en el paso 750',
            'lote': LOTE, 'pasos': PARAR,
            'semillas': {'separacion': SEMILLA_SEPARACION, 'inicio_y_lotes': SEMILLA_INICIO, 'muestras_de_las_fotos': SEMILLA_MUESTRAS},
            'inicio': 'normal: tablas 0,08; matrices 0,15; proyecciones de salida 0,15/√(2·bloques); sesgos 0; normalizaciones 1 y 0',
        },
        'perdida': {
            'unidad': 'nats (entropía cruzada con logaritmo natural), promedio por letra',
            'azar': math.log(o.V),
            'final_sin_redondear': {'aprender': ultima['aprender'], 'comprobar': ultima['comprobar']},
            'final_con_pesos_publicados': {'aprender': ultima['aprender_redondeado'], 'comprobar': ultima['comprobar_redondeado']},
        },
        'fotos': FOTOS,
        'redondeo': 'los pesos se guardan con 4 decimales, igual que en clase-1',
        'entorno': {'python': platform.python_version(), 'numpy': np.__version__},
        'sha256': {k: sha(v) for k, v in archivos.items()} | {
            'referencia/entrenar_original.py': sha(AQUI / 'entrenar_original.py'), 'referencia/nombres.txt': sha(AQUI / 'nombres.txt')},
    }
    escribir('manifiesto.json', manifiesto)


if __name__ == '__main__':
    main()
