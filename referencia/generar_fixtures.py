# La referencia independiente: los mismos cálculos del laboratorio, escritos otra vez en Python con NumPy, para
# comparar número por número con lo que calcula el TypeScript. Escribe pruebas/fixtures/filtro.json y minigpt.json.
#
#   python referencia/generar_fixtures.py
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import entrenar_original as o  # noqa: E402

RAIZ = AQUI.parent
LAB = RAIZ / 'labs' / '001-dentro-de-la-maquina' / 'datos'
FIX = RAIZ / 'pruebas' / 'fixtures'
LAMBDA = 1.0

# ---------------------------------------------------------------- filtro de spam
VACIAS = set(json.loads((RAIZ / 'packages' / 'nucleo' / 'motores' / 'vacias.json').read_text(encoding='utf-8')))


def palabras(texto):
    t = texto.lower().replace('ñ', '\x01')
    t = ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn').replace('\x01', 'ñ')
    vistas = []
    for p in re.findall(r'[a-zñ0-9]+', t):
        if p.isdigit() or len(p) < 2 or p in VACIAS or p in vistas:
            continue
        vistas.append(p)
    return vistas


def entrenar_rl(ejemplos, lam=LAMBDA):
    """Newton denso sobre la pérdida regularizada (también el sesgo). ejemplos: [(palabras, spam)]."""
    vocab = []
    for ps, _ in ejemplos:
        for p in ps:
            if p not in vocab:
                vocab.append(p)
    n, d = len(ejemplos), len(vocab) + 1
    X = np.zeros((n, d))
    X[:, 0] = 1
    for i, (ps, _) in enumerate(ejemplos):
        for p in ps:
            X[i, 1 + vocab.index(p)] = 1
    y = np.array([1.0 if s else 0.0 for _, s in ejemplos])
    w = np.zeros(d)
    for _ in range(200):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + lam * w
        if np.abs(g).max() < 1e-13:
            break
        Hs = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(d)
        w = w - np.linalg.solve(Hs, g)
    return {'sesgo': float(w[0]), 'pesos': {v: float(w[1 + i]) for i, v in enumerate(vocab)}}


def entrenar_bayes(ejemplos, alfa=1.0):
    cuenta = [{}, {}]
    total, n, vocab = [0, 0], [0, 0], []
    for ps, s in ejemplos:
        c = 1 if s else 0
        n[c] += 1
        for p in ps:
            cuenta[c][p] = cuenta[c].get(p, 0) + 1
            total[c] += 1
            if p not in vocab:
                vocab.append(p)
    V = len(vocab)
    pesos = {p: math.log((cuenta[1].get(p, 0) + alfa) / (total[1] + alfa * V)) - math.log((cuenta[0].get(p, 0) + alfa) / (total[0] + alfa * V)) for p in vocab}
    return {'sesgo': math.log((n[1] + alfa) / (n[0] + alfa)), 'pesos': pesos}


def z_de(modelo, ps):
    return modelo['sesgo'] + sum(modelo['pesos'].get(p, 0.0) for p in ps)


def filtro():
    datos = json.loads((LAB / 'correos.json').read_text(encoding='utf-8'))
    texto = lambda c: c['asunto'] + ' ' + c['linea']
    ej = lambda cs: [(palabras(texto(c)), c['spam']) for c in cs]
    vis, otros, eva = datos['visitante'], datos['otros'], datos['evaluacion']
    todos = vis + otros
    ids = [c['id'] for c in vis + otros + eva]
    assert len(set(ids)) == len(ids), 'hay ids repetidos'
    textos = [texto(c) for c in vis + otros + eva]
    assert len(set(textos)) == len(textos), 'hay correos repetidos'
    casos = {
        'uno': ej(vis[:1]),
        'dos': ej(vis[:2]),
        'visitante': ej(vis),
        'todos': ej(todos),
        'invertido': [(p, not s) for p, s in ej(todos)],
        'desbalanceado': ej([c for c in todos if not c['spam']] + [c for c in todos if c['spam']][:3]),
        'sesgado': ej([c for c in todos if c['spam'] or c['tema'] == 'universidad']),
    }
    eva_ej = ej(eva)
    salida = {'lambda': LAMBDA, 'palabras': {c['id']: palabras(texto(c)) for c in vis + otros + eva}, 'casos': {}}
    for nombre, ejemplos in casos.items():
        m = entrenar_rl(ejemplos)
        zs = [z_de(m, p) for p, _ in eva_ej]
        ac = sum((z >= 0) == s for z, (_, s) in zip(zs, eva_ej))
        fp = sum(z >= 0 and not s for z, (_, s) in zip(zs, eva_ej))
        fn = sum(z < 0 and s for z, (_, s) in zip(zs, eva_ej))
        b = entrenar_bayes(ejemplos)
        zb = [z_de(b, p) for p, _ in eva_ej]
        acb = sum((z >= 0) == s for z, (_, s) in zip(zb, eva_ej))
        salida['casos'][nombre] = {'n': len(ejemplos), 'modelo': m, 'z': zs, 'aciertos': int(ac), 'fp': int(fp), 'fn': int(fn),
                                   'bayes': b, 'z_bayes': zb, 'aciertos_bayes': int(acb)}
        print(f'{nombre:14s} n={len(ejemplos):2d}  palabras={len(m["pesos"]):3d}  aciertos {ac}/40  fp {fp}  fn {fn}   bayes {acb}/40   sesgo {m["sesgo"]:+.3f}')
    curva = []
    for k in range(1, len(todos) + 1):
        m = entrenar_rl(ej(todos[:k]))
        curva.append(int(sum((z_de(m, p) >= 0) == s for p, s in eva_ej)))
    salida['curva'] = curva
    print('curva de aprendizaje:', curva)
    m = entrenar_rl(casos['todos'])
    orden = sorted(m['pesos'].items(), key=lambda kv: kv[1])
    print('más «no spam»:', ', '.join(f'{k} {v:+.2f}' for k, v in orden[:10]))
    print('más «spam»:   ', ', '.join(f'{k} {v:+.2f}' for k, v in orden[-10:][::-1]))
    errores = [(c['id'], c['asunto'], round(z, 2)) for c, z in zip(eva, [z_de(m, p) for p, _ in eva_ej]) if (z >= 0) != c['spam']]
    print('errores con los 52:', errores)
    (FIX / 'filtro.json').write_text(json.dumps(salida, ensure_ascii=False), encoding='utf-8')


# ---------------------------------------------------------------- mini-GPT
def distribucion(logits, temperatura=1.0, top_k=None, top_p=None):
    z = np.array(logits) / temperatura
    p = np.exp(z - z.max())
    p /= p.sum()
    orden = sorted(range(len(p)), key=lambda i: (-logits[i], i))
    vivas = orden[:top_k] if top_k else orden
    if top_p is not None and top_p < 1:
        total = sum(p[i] for i in vivas)
        elegidas, acumulado = [], 0.0
        for i in vivas:
            if acumulado >= top_p:
                break
            elegidas.append(i)
            acumulado += p[i] / total
        vivas = elegidas
    q = np.zeros(len(p))
    q[vivas] = p[vivas]
    return (q / q.sum()).tolist()


def minigpt():
    W = json.loads((LAB / 'minigpt' / 'pesos.json').read_text(encoding='utf-8'))
    p = {k: np.array(W[k]) for k in ('wte', 'wpe', 'lnfg', 'lnfb')}
    for b, bloque in enumerate(W['bloques']):
        for k, v in bloque.items():
            p[f'{k}{b}'] = np.array(v)
    nombres = json.loads((LAB / 'minigpt' / 'nombres.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(11)
    textos = ['', 'mari', 'jo', 'n', 'iñ', 'maximiliano', 'zzzz', 'ñ']
    lista = nombres['aprender'] + nombres['comprobar']
    while len(textos) < 200:
        n = lista[int(rng.integers(0, len(lista)))]
        t = n[:int(rng.integers(1, len(n) + 1))]
        if t not in textos:
            textos.append(t)
    casos = []
    f = lambda a: np.asarray(a).tolist()
    for i, texto in enumerate(textos):
        ids = [0] + [o.VOCAB.index(ch) for ch in texto]
        logits, c = o.adelante(p, np.array([ids]))
        z = logits[0, -1]
        pr = np.exp(z - z.max())
        caso = {'texto': texto, 'logits': f(z), 'probabilidades': f(pr / pr.sum())}
        if i < 40:
            caso['logits_todas'] = f(logits[0])
            caso['norm_final'] = f(c['f'][0])
            for b in range(o.L):
                a, q, k, v, att, y = c[f'att{b}']
                m, h, act = c[f'mlp{b}']
                caso[f'b{b}'] = {'norm1': f(a[0]), 'q': f(q[0]), 'k': f(k[0]), 'v': f(v[0]), 'atencion': f(att[0]), 'mezcla': f(y[0]),
                                 'norm2': f(m[0]), 'pre': f(h[0]), 'act': f(act[0])}
        if i < 12:
            caso['muestreo'] = [{'opciones': op, 'probabilidades': distribucion(f(z), op.get('temperatura', 1.0), op.get('topK'), op.get('topP'))}
                                for op in ({'temperatura': 0.5}, {'temperatura': 1.7}, {'topK': 3}, {'topP': 0.8}, {'temperatura': 0.8, 'topK': 5, 'topP': 0.9})]
        casos.append(caso)
    # apagar una neurona: la referencia lo hace anulando lo que esa neurona escribe y su sesgo de entrada no importa
    apagadas = []
    for texto, b, k in (('mari', 0, 5), ('jo', 1, 40), ('sof', 0, 63)):
        ids = [0] + [o.VOCAB.index(ch) for ch in texto]
        q = {kk: vv.copy() for kk, vv in p.items()}
        q[f'wpr{b}'][k, :] = 0
        logits, _ = o.adelante(q, np.array([ids]))
        apagadas.append({'texto': texto, 'bloque': b, 'neurona': k, 'logits': f(logits[0, -1])})
    (FIX / 'minigpt.json').write_text(json.dumps({'casos': casos, 'apagadas': apagadas}), encoding='utf-8')
    mari = next(c for c in casos if c['texto'] == 'mari')['probabilidades']
    print('tras «mari»:', ', '.join(f'{o.VOCAB[i]} {mari[i] * 100:.1f} %' for i in np.argsort(mari)[::-1][:4]))
    print(f'minigpt.json  {(FIX / "minigpt.json").stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    filtro()
    minigpt()
