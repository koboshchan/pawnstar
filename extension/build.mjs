import { build } from 'esbuild';
import { cp, mkdir, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, 'dist');
const publicDir = path.join(__dirname, 'public');

await rm(distDir, { recursive: true, force: true });
await mkdir(distDir, { recursive: true });
await cp(publicDir, distDir, { recursive: true });

const common = {
  bundle: true,
  minify: true,
  target: ['chrome120'],
  logLevel: 'info',
};

// ES module entries (service worker, offscreen doc, web worker, popup)
await build({
  ...common,
  format: 'esm',
  entryPoints: [
    path.join(__dirname, 'src/background.js'),
    path.join(__dirname, 'src/offscreen.js'),
    path.join(__dirname, 'src/engine.worker.js'),
    path.join(__dirname, 'src/popup.js'),
  ],
  outdir: distDir,
});

// Content scripts must be classic IIFE bundles
await build({
  ...common,
  format: 'iife',
  entryPoints: [
    path.join(__dirname, 'src/content.js'),
    path.join(__dirname, 'src/page-bridge.js'),
  ],
  outdir: distDir,
});

const workerStat = await stat(path.join(distDir, 'engine.worker.js'));
console.log(
  `Built Chrome extension to ${distDir} (engine.worker.js: ${(workerStat.size / 1024).toFixed(1)} KB; model + ORT WASM fetched from https://chess.kjt.lol)`
);
