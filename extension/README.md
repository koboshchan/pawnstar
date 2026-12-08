# Pawnstar · Chess.com Best-Move Overlay (Chrome Extension)

Manifest V3 Chrome extension that overlays Pawnstar's best move arrow(s) and win-probability bar on `chess.com`, running **100% locally in your browser** while downloading the quantized ONNX model and ONNX Runtime WASM binary directly from **https://chess.kjt.lol**.

## How it works

- **Remote resources from `chess.kjt.lol`** (cached persistently in Chrome's Cache API after first load):
  - Auto-discovers the latest live model URL from `https://chess.kjt.lol/` (currently `models/pawnstar-medium-v3-100000-65a0e497225a-int8.onnx`).
  - Downloads `https://chess.kjt.lol/ort/1.31.1/ort-wasm-simd-threaded.asyncify.wasm` as the ONNX Runtime WebAssembly binary.
  - No `.onnx` or `.wasm` binaries are bundled inside the extension.
- **In-browser inference**: Runs inside a dedicated MV3 Offscreen Document Web Worker using `onnxruntime-web` (WebGPU first, automatic SIMD WASM fallback), sharing Pawnstar's exact 69-token encoder (`web/src/encoding.js`) and 1,968-move vocabulary (`web/src/moves.json`).
- **Chess.com board reader & overlay**:
  - Reads exact FEN (including turn, castling rights, and en passant square) from `<wc-chess-board>.game.getFEN()` via a read-only `MAIN`-world bridge, with an automatic pure-DOM fallback parser.
  - Draws crisp, click-through (`pointer-events: none`) SVG arrows, square highlights, a slim win-probability bar, and a compact HUD pill.
  - Toggle anytime with **`Alt+P`** or via the extension popup.

## Build & Load in Chrome

```bash
cd extension
npm install
npm test
npm run build
```

1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select `extension/dist`.
4. Open any board on `https://www.chess.com` (live, analysis, puzzles, bots). The first run downloads & caches the model and WASM runtime from `https://chess.kjt.lol`.
