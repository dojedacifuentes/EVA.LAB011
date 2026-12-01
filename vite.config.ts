import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

const ruta = (r: string) => fileURLToPath(new URL(r, import.meta.url));

export default defineConfig({
  resolve: {
    alias: {
      '@nucleo': ruta('./packages/nucleo'),
      '@narrativa': ruta('./packages/narrativa'),
      '@eva-ui': ruta('./packages/eva-ui'),
      '@lab001': ruta('./labs/001-dentro-de-la-maquina'),
    },
  },
  build: { target: 'es2022' },
  test: { include: ['pruebas/**/*.test.ts'], testTimeout: 30000 },
});
