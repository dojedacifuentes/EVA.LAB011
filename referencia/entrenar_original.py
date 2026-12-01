# Entrena el mini-GPT del simulador: un transformer de la misma arquitectura que GPT-2 (pre-LayerNorm, atención
# causal, MLP con GELU, tabla de letras compartida entre la entrada y la salida), a escala de juguete, sobre una
# lista de nombres en español. Todo en numpy, con la retropropagación escrita a mano y comprobada contra
# diferencias finitas (--gradcheck). Escribe ../maquina/pesos.js (los pesos que usa la página) y prueba.json
# (salidas de referencia para comprobar que el JavaScript calcula lo mismo).
#
#   python entrenar.py --gradcheck      comprueba los gradientes y sale
#   python entrenar.py                  entrena y exporta
import json
import math
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
VOCAB = '·abcdefghijklmnopqrstuvwxyzñ'   # 0 es el marcador de inicio y fin
V = len(VOCAB)
T = 12       # letras de contexto
D = 16       # números por letra
H = 2        # cabezales de atención
L = 2        # bloques
M = 64       # neuronas por bloque
DH = D // H
EPS = 1e-5
GC = math.sqrt(2 / math.pi)


def cargar():
    nombres = sorted({n for n in (AQUI / 'nombres.txt').read_text(encoding='utf-8').split()
                      if 2 <= len(n) <= T - 1 and all(c in VOCAB[1:] for c in n)})
    return nombres


def tensores(nombres):
    x = np.zeros((len(nombres), T), dtype=np.int64)
    y = np.zeros((len(nombres), T), dtype=np.int64)
    m = np.zeros((len(nombres), T))
    for i, n in enumerate(nombres):
        ids = [0] + [VOCAB.index(c) for c in n]
        x[i, :len(ids)] = ids
        y[i, :len(ids)] = ids[1:] + [0]
        m[i, :len(ids)] = 1
    return x, y, m


def iniciar(rng):
    p = {'wte': rng.normal(0, 0.08, (V, D)), 'wpe': rng.normal(0, 0.08, (T, D)), 'lnfg': np.ones(D), 'lnfb': np.zeros(D)}
    for b in range(L):
        p[f'ln1g{b}'] = np.ones(D)
        p[f'ln1b{b}'] = np.zeros(D)
        p[f'wqkv{b}'] = rng.normal(0, 0.15, (D, 3 * D))
        p[f'bqkv{b}'] = np.zeros(3 * D)
        p[f'wo{b}'] = rng.normal(0, 0.15 / math.sqrt(2 * L), (D, D))
        p[f'bo{b}'] = np.zeros(D)
        p[f'ln2g{b}'] = np.ones(D)
        p[f'ln2b{b}'] = np.zeros(D)
        p[f'wfc{b}'] = rng.normal(0, 0.15, (D, M))
        p[f'bfc{b}'] = np.zeros(M)
        p[f'wpr{b}'] = rng.normal(0, 0.15 / math.sqrt(2 * L), (M, D))
        p[f'bpr{b}'] = np.zeros(D)
    return p


def ln_f(x, g, b):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    std = np.sqrt((xc * xc).mean(-1, keepdims=True) + EPS)
    xn = xc / std
    return g * xn + b, (xn, std, g)


def ln_b(dout, cache):
    xn, std, g = cache
    dxn = dout * g
    dx = (dxn - dxn.mean(-1, keepdims=True) - xn * (dxn * xn).mean(-1, keepdims=True)) / std
    ax = tuple(range(dout.ndim - 1))
    return dx, (dout * xn).sum(ax), dout.sum(ax)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(GC * (x + 0.044715 * x ** 3)))


def dgelu(x):
    th = np.tanh(GC * (x + 0.044715 * x ** 3))
    return 0.5 * (1 + th) + 0.5 * x * (1 - th * th) * GC * (1 + 3 * 0.044715 * x * x)


CAUSAL = np.triu(np.ones((T, T)), 1) * -1e9


def adelante(p, idx):
    B, Tn = idx.shape
    c = {'idx': idx}
    x = p['wte'][idx] + p['wpe'][:Tn]
    for b in range(L):
        a, c[f'ln1{b}'] = ln_f(x, p[f'ln1g{b}'], p[f'ln1b{b}'])
        qkv = a @ p[f'wqkv{b}'] + p[f'bqkv{b}']
        q, k, v = (qkv[..., i * D:(i + 1) * D].reshape(B, Tn, H, DH).transpose(0, 2, 1, 3) for i in range(3))
        att = q @ k.transpose(0, 1, 3, 2) / math.sqrt(DH) + CAUSAL[:Tn, :Tn]
        att = att - att.max(-1, keepdims=True)
        pr = np.exp(att)
        pr = pr / pr.sum(-1, keepdims=True)
        y = (pr @ v).transpose(0, 2, 1, 3).reshape(B, Tn, D)
        x = x + y @ p[f'wo{b}'] + p[f'bo{b}']
        c[f'att{b}'] = (a, q, k, v, pr, y)
        m, c[f'ln2{b}'] = ln_f(x, p[f'ln2g{b}'], p[f'ln2b{b}'])
        h = m @ p[f'wfc{b}'] + p[f'bfc{b}']
        act = gelu(h)
        x = x + act @ p[f'wpr{b}'] + p[f'bpr{b}']
        c[f'mlp{b}'] = (m, h, act)
    f, c['lnf'] = ln_f(x, p['lnfg'], p['lnfb'])
    c['f'] = f
    return f @ p['wte'].T, c


def perdida(p, idx, tgt, mask):
    logits, c = adelante(p, idx)
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    n = mask.sum()
    loss = -(np.take_along_axis(lp, tgt[..., None], -1)[..., 0] * mask).sum() / n
    c['dlogits'] = (np.exp(lp) - np.eye(V)[tgt]) * mask[..., None] / n
    return loss, c


def atras(p, c):
    g = {}
    idx = c['idx']
    B, Tn = idx.shape
    dl = c['dlogits']
    g['wte'] = np.einsum('btv,btd->vd', dl, c['f'])
    dx, g['lnfg'], g['lnfb'] = ln_b(dl @ p['wte'], c['lnf'])
    for b in reversed(range(L)):
        m, h, act = c[f'mlp{b}']
        g[f'wpr{b}'] = np.einsum('btm,btd->md', act, dx)
        g[f'bpr{b}'] = dx.sum((0, 1))
        dh = (dx @ p[f'wpr{b}'].T) * dgelu(h)
        g[f'wfc{b}'] = np.einsum('btd,btm->dm', m, dh)
        g[f'bfc{b}'] = dh.sum((0, 1))
        dm, g[f'ln2g{b}'], g[f'ln2b{b}'] = ln_b(dh @ p[f'wfc{b}'].T, c[f'ln2{b}'])
        dx = dx + dm
        a, q, k, v, pr, y = c[f'att{b}']
        g[f'wo{b}'] = np.einsum('btd,bte->de', y, dx)
        g[f'bo{b}'] = dx.sum((0, 1))
        dy = (dx @ p[f'wo{b}'].T).reshape(B, Tn, H, DH).transpose(0, 2, 1, 3)
        dpr = dy @ v.transpose(0, 1, 3, 2)
        dv = pr.transpose(0, 1, 3, 2) @ dy
        datt = pr * (dpr - (dpr * pr).sum(-1, keepdims=True)) / math.sqrt(DH)
        dq = datt @ k
        dk = datt.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate([t.transpose(0, 2, 1, 3).reshape(B, Tn, D) for t in (dq, dk, dv)], -1)
        g[f'wqkv{b}'] = np.einsum('btd,bte->de', a, dqkv)
        g[f'bqkv{b}'] = dqkv.sum((0, 1))
        da, g[f'ln1g{b}'], g[f'ln1b{b}'] = ln_b(dqkv @ p[f'wqkv{b}'].T, c[f'ln1{b}'])
        dx = dx + da
    np.add.at(g['wte'], idx, dx)
    g['wpe'] = np.zeros_like(p['wpe'])
    g['wpe'][:Tn] = dx.sum(0)
    return g


def gradcheck():
    rng = np.random.default_rng(1)
    p = iniciar(rng)
    for k in p:
        p[k] = p[k] + rng.normal(0, 0.05, p[k].shape)
    x, y, m = tensores(cargar()[:9])
    _, c = perdida(p, x, y, m)
    g = atras(p, c)
    peor = 0
    for k in p:
        for _ in range(6):
            i = tuple(rng.integers(0, s) for s in p[k].shape)
            old = p[k][i]
            p[k][i] = old + 1e-5
            lp, _ = perdida(p, x, y, m)
            p[k][i] = old - 1e-5
            lm, _ = perdida(p, x, y, m)
            p[k][i] = old
            num = (lp - lm) / 2e-5
            err = abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i]))
            if abs(num) > 1e-7:
                peor = max(peor, err)
    print(f'gradcheck: peor error relativo {peor:.2e}')
    assert peor < 1e-5, 'los gradientes no coinciden'


def generar(p, rng, prefijo='', temp=1.0):
    ids = [0] + [VOCAB.index(c) for c in prefijo]
    while len(ids) < T:
        logits, _ = adelante(p, np.array([ids]))
        z = logits[0, -1]
        if temp <= 0:
            t = int(z.argmax())
        else:
            z = z / temp
            pr = np.exp(z - z.max())
            t = int(rng.choice(V, p=pr / pr.sum()))
        if t == 0:
            break
        ids.append(t)
    return ''.join(VOCAB[i] for i in ids[1:])


def entrenar():
    nombres = cargar()
    rng = np.random.default_rng(20261122)
    orden = rng.permutation(len(nombres))
    corte = int(len(nombres) * 0.9)
    tr = [nombres[i] for i in orden[:corte]]
    va = [nombres[i] for i in orden[corte:]]
    xtr, ytr, mtr = tensores(tr)
    xva, yva, mva = tensores(va)
    print(f'{len(nombres)} nombres ({len(tr)} para aprender, {len(va)} para comprobar); {int(mtr.sum())} letras de entrenamiento')
    rng = np.random.default_rng(5)
    p = iniciar(rng)
    nparams = sum(v.size for v in p.values())
    print(f'{nparams} parámetros')
    mo = {k: np.zeros_like(v) for k, v in p.items()}
    ve = {k: np.zeros_like(v) for k, v in p.items()}
    # Con 9.000 letras de ejemplo el modelo empieza a memorizar pronto: pasado el paso ~750 acierta más en los nombres
    # que aprendió y menos en los que no vio. Se detiene ahí, donde completa nombres conocidos (sof → sofia,
    # val → valentina) y todavía inventa nuevos (el 6 % de lo que genera está en la lista).
    PASOS, PARAR, LOTE, LR, WD = 3000, 750, 96, 2.5e-3, 0.1
    for paso in range(1, PARAR + 1):
        lr = LR * min(1, paso / 100) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * paso / PASOS)))
        i = rng.integers(0, len(tr), LOTE)
        loss, c = perdida(p, xtr[i], ytr[i], mtr[i])
        g = atras(p, c)
        for k in p:
            mo[k] = 0.9 * mo[k] + 0.1 * g[k]
            ve[k] = 0.99 * ve[k] + 0.01 * g[k] ** 2
            if p[k].ndim == 2 and k not in ('wte', 'wpe'):
                p[k] -= lr * WD * p[k]
            p[k] -= lr * (mo[k] / (1 - 0.9 ** paso)) / (np.sqrt(ve[k] / (1 - 0.99 ** paso)) + 1e-8)
        if paso % 250 == 0:
            lt, _ = perdida(p, xtr, ytr, mtr)
            lv, _ = perdida(p, xva, yva, mva)
            print(f'paso {paso:5d}  aprender {lt:.3f}  comprobar {lv:.3f}')
    lt, _ = perdida(p, xtr, ytr, mtr)
    lv, _ = perdida(p, xva, yva, mva)
    print(f'paso {PARAR}: aprender {lt:.3f}, comprobar {lv:.3f} (azar: {math.log(V):.3f})')
    return p, nombres, {'nombres': len(nombres), 'aprender': round(float(lt), 3), 'comprobar': round(float(lv), 3), 'pasos': PARAR}


def exportar(p, nombres, meta):
    r = lambda a: np.round(a, 4)
    p = {k: r(v) for k, v in p.items()}
    lista = lambda a: [[float(x) for x in f] for f in a] if a.ndim == 2 else [float(x) for x in a]
    W = {
        'cfg': {'V': V, 'T': T, 'D': D, 'H': H, 'L': L, 'M': M},
        'vocab': VOCAB,
        'meta': {**meta, 'parametros': int(sum(v.size for v in p.values()))},
        'wte': lista(p['wte']), 'wpe': lista(p['wpe']), 'lnfg': lista(p['lnfg']), 'lnfb': lista(p['lnfb']),
        'bloques': [{k: lista(p[f'{k}{b}']) for k in ('ln1g', 'ln1b', 'wqkv', 'bqkv', 'wo', 'bo', 'ln2g', 'ln2b', 'wfc', 'bfc', 'wpr', 'bpr')} for b in range(L)],
    }
    js = '// Generado por entrenar/entrenar.py. No editar a mano: son los pesos que aprendió el mini-GPT.\nexport const W = ' + json.dumps(W, separators=(',', ':'), ensure_ascii=False) + ';\n'
    destino = AQUI.parent / 'maquina' / 'pesos.js'
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(js, encoding='utf-8')
    print(f'{destino}  {len(js) / 1024:.0f} KB')
    # salidas de referencia con los pesos ya redondeados: el JavaScript tiene que dar lo mismo
    casos = []
    for texto in ['', 'n', 'nat', 'sofi', 'maximilian', 'jos', 'iñ', 'valentin']:
        ids = [0] + [VOCAB.index(ch) for ch in texto]
        logits, c = adelante(p, np.array([ids]))
        casos.append({
            'texto': texto,
            'logits': [float(x) for x in logits[0, -1]],
            'pre0': [float(x) for x in c['mlp0'][1][0, -1]],
            'act1': [float(x) for x in c['mlp1'][2][0, -1]],
            'att0': [[float(x) for x in c['att0'][4][0, h, -1]] for h in range(H)],
            'att1': [[float(x) for x in c['att1'][4][0, h, -1]] for h in range(H)],
        })
    (AQUI / 'prueba.json').write_text(json.dumps(casos), encoding='utf-8')
    rng = np.random.default_rng(7)
    nuevos = [generar(p, rng, temp=0.8) for _ in range(40)]
    conocidos = set(nombres)
    print('inventa:', ' '.join(n + ('*' if n in conocidos else '') for n in nuevos))
    print('  (* = está en la lista de aprendizaje)')
    for pre in ['nat', 'sof', 'mar', 'jos', 'fran', 'val', 'cam', 'ben', 'ale', 'cris', 'dan', 'iñ']:
        print(f'  {pre} -> {generar(p, rng, pre, temp=0)}   |   ' + ' '.join(generar(p, rng, pre, temp=0.7) for _ in range(5)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if '--gradcheck' in sys.argv:
        gradcheck()
    else:
        gradcheck()
        exportar(*entrenar())
