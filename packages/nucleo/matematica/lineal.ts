/** Resuelve A·x = b para una matriz simétrica y definida positiva (descomposición de Cholesky). A se modifica. */
export function resolverSimetrica(A: Float64Array[], b: Float64Array): Float64Array {
  const n = b.length;
  for (let j = 0; j < n; j++) {
    let d = A[j][j];
    for (let k = 0; k < j; k++) d -= A[j][k] * A[j][k];
    if (!(d > 0)) throw new Error('La matriz no es definida positiva');
    const raiz = Math.sqrt(d);
    A[j][j] = raiz;
    for (let i = j + 1; i < n; i++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= A[i][k] * A[j][k];
      A[i][j] = s / raiz;
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i][k] * y[k];
    y[i] = s / A[i][i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= A[k][i] * x[k];
    x[i] = s / A[i][i];
  }
  return x;
}
