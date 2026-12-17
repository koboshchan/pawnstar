import * as ort from 'onnxruntime-web/webgpu';
import {Chess} from 'chess.js';
import vocabulary from './moves.json';
import {encodeFen} from './encoding.js';
import {puctSearch, DEFAULT_SIMULATIONS, DEFAULT_LEAF_BATCH} from './puct.js';
const mobile=/iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent||'') || (navigator.platform==='MacIntel' && navigator.maxTouchPoints>1);
ort.env.wasm.numThreads=!mobile && globalThis.crossOriginIsolated
  ? Math.min(4,Math.max(1,navigator.hardwareConcurrency || 2)) : 1;
ort.env.wasm.simd=true;
ort.env.wasm.wasmPaths=new URL('../ort/1.31.1/', self.location.href).href;
let session, backend, url;
const evalCache=new Map();
const MAX_EVAL_CACHE=mobile ? 256 : 1024;
const BIGINT_LUT=Array.from({length:32},(_,i)=>BigInt(i));
let tokenBuf=new BigInt64Array(69 * 8);
function packTokenRows(rows) {
  const bs=rows.length;
  const needed=bs * 69;
  if (tokenBuf.length < needed) tokenBuf=new BigInt64Array(needed);
  const view=tokenBuf.subarray(0, needed);
  for (let b=0; b<bs; b++) {
    const row=rows[b], base=b * 69;
    for (let j=0; j<69; j++) {
      const v=row[j];
      view[base + j]=v < 32 ? BIGINT_LUT[v] : BigInt(v);
    }
  }
  return view;
}
async function runSessionBatch(rows) {
  const bs=rows.length;
  const input=new ort.Tensor('int64',packTokenRows(rows),[bs,69]);
  let outputs;
  try {
    try { outputs=await session.run({tokens:input}); }
    catch (e) {
      if (backend==='WASM') throw e;
      await session.release();
      const fallbackBytes=new Uint8Array(await (await fetch(url)).arrayBuffer());
      session=await ort.InferenceSession.create(fallbackBytes,{executionProviders:['wasm'],graphOptimizationLevel:'basic'});
      backend='WASM';
      outputs=await session.run({tokens:input});
    }
    const polData=outputs.policy.data;
    const valData=outputs.value.data;
    const stride=polData.length / bs;
    const results=new Array(bs);
    for (let b=0; b<bs; b++) {
      results[b]={
        policy: polData.slice(b * stride, (b + 1) * stride),
        value: Number(valData[b]),
      };
    }
    return results;
  } finally {
    input.dispose();
    if(outputs)for(const tensor of Object.values(outputs))tensor.dispose();
  }
}
async function runTokens(tokens) {
  return (await runSessionBatch([tokens]))[0];
}
function buildGame(fen, moves) {
  if (Array.isArray(moves) && moves.length > 0) {
    try {
      const g = new Chess();
      for (const m of moves) g.move(m);
      if (g.fen().split(' ')[0] === String(fen).split(' ')[0]) return g;
    } catch {}
  }
  return new Chess(fen);
}
async function load(model, id) {
  const started=performance.now();
  evalCache.clear();
  let cache,cached;
  try{cache=await caches.open('pawnstar-models-v1');cached=await cache.match(model);}catch{}
  const response=cached || await fetch(model);
  const cacheCopy=!mobile&&!cached&&cache?response.clone():null;
  if(!response.ok)throw new Error('Model download failed: '+response.status);
  const total=Number(response.headers.get('Content-Length'))||55130763;
  const reader=response.body.getReader();
  let bytes=new Uint8Array(total);
  let loaded=0;
  let lastProgressAt=0;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(loaded+value.byteLength>bytes.length)throw new Error('Unexpected model size');
    bytes.set(value,loaded);loaded+=value.byteLength;
    const now=performance.now();
    if(loaded===total || now-lastProgressAt>=80){
      lastProgressAt=now;
      self.postMessage({id,progress:true,phase:'download',loaded,total});
    }
  }
  reader.releaseLock();
  if(loaded!==total)throw new Error('Incomplete model download');
  const downloadMs=performance.now()-started;
  if(cacheCopy)cache.put(model,cacheCopy).catch(()=>{});
  self.postMessage({id,progress:true,phase:'initializing',loaded,total,cached:!!cached});
  const initStarted=performance.now();

  if (session) await session.release();
  url=model;
  try {
    if (mobile || !navigator.gpu || !await navigator.gpu.requestAdapter()) throw new Error('WebGPU unavailable');
    session=await ort.InferenceSession.create(bytes,{executionProviders:['webgpu','wasm'],graphOptimizationLevel:'basic'});
    backend='WebGPU + WASM';
  } catch {
    session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'basic'});
    backend='WASM';
  }
  bytes=null;
  return {downloadMs,sessionMs:performance.now()-initStarted,cached:!!cached,backend,threads:ort.env.wasm.numThreads,isolated:!!globalThis.crossOriginIsolated};
}
self.onmessage=async ({data})=>{
  try {
    if (data.type==='load') {
      const timings=await load(data.url,data.id);
      self.postMessage({id:data.id,backend,ready:true,timings});
    } else if (data.type==='search') {
      const started=performance.now();
      const game=buildGame(data.fen,data.moves);
      const leafBatch=data.leafBatch || (mobile ? 2 : (backend==='WebGPU + WASM' ? 8 : 6));
      const searchResult=await puctSearch(game,runTokens,vocabulary,{
        simulations:data.simulations || DEFAULT_SIMULATIONS,
        rootFen:data.fen,
        topK:data.topK || 1,
        earlyStop:(data.topK || 1) <= 1,
        evaluateBatch:runSessionBatch,
        leafBatch,
        evalCache,
        maxCacheEntries:MAX_EVAL_CACHE,
      });
      self.postMessage({
        id:data.id,
        bestMove:searchResult.bestMove,
        topMoves:searchResult.topMoves,
        rootWinProb:searchResult.rootWinProb,
        simulations:searchResult.simulations,
        nodesEvaluated:searchResult.nodesEvaluated,
        cacheHits:searchResult.cacheHits,
        searchMs:Math.round(performance.now()-started),
        backend,
      });
    } else {
      const out=await runTokens(encodeFen(data.fen));
      self.postMessage({id:data.id,policy:Array.from(out.policy),value:out.value,backend});
    }
  } catch(e) {self.postMessage({id:data.id,error:e.message || String(e)});}
};
