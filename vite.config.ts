import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
import { installedAssets } from './scripts/asset-manifest.mjs';
const publicDir = fileURLToPath(new URL('./assets/public', import.meta.url));
export default defineConfig({ base: './', publicDir, plugins: [installedAssets(publicDir)], server: { port: 5173, strictPort: true }, build: { target: 'es2022', chunkSizeWarningLimit: 800 } });
