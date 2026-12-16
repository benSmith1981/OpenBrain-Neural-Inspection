import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        main: resolve(process.cwd(), 'index.html'),
        live: resolve(process.cwd(), 'live.html'),
        agents: resolve(process.cwd(), 'agents.html'),
        native: resolve(process.cwd(), 'native.html'),
        huggingface: resolve(process.cwd(), 'huggingface.html'),
      },
    },
  },
});
