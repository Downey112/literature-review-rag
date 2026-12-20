import * as pdfjs from 'https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.mjs';
pdfjs.GlobalWorkerOptions.workerSrc='https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.worker.mjs';
const $=id=>document.getElementById(id);
const normalize=text=>text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
const memory=()=>performance.memory?{usedJSHeapSize:performance.memory.usedJSHeapSize,totalJSHeapSize:performance.memory.totalJSHeapSize}:null;
const status=text=>{$('status').textContent=text;console.log(text);};
async function bytes(path){const r=await fetch(path);if(!r.ok)throw Error(`HTTP ${r.status}: ${path}`);return new Uint8Array(await r.arrayBuffer());}
async function run(){
 let stage='load fixtures';const timings={};const start=performance.now();const before=memory();window.resourceResult={status:'running'};$('run').disabled=true;
 try{
  const response=await fetch('./resource-native.json');if(!response.ok)throw Error('Missing baseline');const native=await response.json();
  stage='PDF extraction';status(stage);let t=performance.now();const loading=pdfjs.getDocument({data:await bytes('./reading-fixture.pdf')});const document=await loading.promise;
  const pages=[];
  try{for(let number=1;number<=document.numPages;number++){const content=await(await document.getPage(number)).getTextContent();const text=content.items.map(x=>(x.str||'')+(x.hasEOL?'\n':' ')).join('');const probe=native.pdfPages[number-1]?.probe;pages.push({page:number,probe,matches:typeof probe==='string'&&probe.length>0&&normalize(text).includes(normalize(probe))});}}finally{await loading.destroy();}
  timings.pdfMs=performance.now()-t;const pdfPass=pages.length===native.pdfPages.length&&pages.every(x=>x.matches);
  stage='embeddings';status('Load original MiniLM model');t=performance.now();
  const {env,pipeline}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');env.allowLocalModels=false;if(env.backends?.onnx?.wasm)env.backends.onnx.wasm.numThreads=1;
  const extractor=await pipeline('feature-extraction','Xenova/all-MiniLM-L6-v2',{dtype:'fp32',progress_callback:e=>{if(e.status==='initiate'||e.status==='done')status('MiniLM '+e.status+': '+(e.file||''));}});
  const output=await extractor(native.embeddings.texts,{pooling:'mean',normalize:true});const generated=Array.from(output.data);const width=384;
  if(generated.length!==native.embeddings.texts.length*width)throw Error('Embedding shape mismatch');
  const checks=native.embeddings.texts.map((_,i)=>{const actual=generated.slice(i*width,(i+1)*width);const ref=native.embeddings.vectors[i];if(ref?.length!==width)throw Error('Reference vector shape mismatch');const dot=actual.reduce((s,v,j)=>s+v*ref[j],0);const norm=Math.sqrt(actual.reduce((s,v)=>s+v*v,0)*ref.reduce((s,v)=>s+v*v,0));const cosine=dot/norm;return{index:i,cosine,matches:cosine>=0.999};});timings.embeddingsMs=performance.now()-t;
  await extractor.dispose?.();
  stage='OCR';status('Read synthetic scanned PDF with Tesseract');t=performance.now();const scanLoading=pdfjs.getDocument({data:await bytes('./scanned-fixture.pdf')});const scan=await scanLoading.promise;let worker,ocrText;
  try{const page=await scan.getPage(1);const viewport=page.getViewport({scale:2});const canvas=documentCanvas(viewport);await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise;worker=await Tesseract.createWorker('eng');ocrText=(await worker.recognize(canvas)).data.text;canvas.width=canvas.height=0;}finally{if(worker)await worker.terminate();await scanLoading.destroy();}
  timings.ocrMs=performance.now()-t;const ocrPass=normalize(ocrText)===normalize(native.ocr.expected);
  window.resourceResult={status:pdfPass&&checks.every(x=>x.matches)&&ocrPass?'passed':'failed',pdf:{pass:pdfPass,pageCount:pages.length,pages},embeddings:{pass:checks.every(x=>x.matches),checks},ocr:{candidate:'Tesseract.js7',rapidOcrBrowserTested:false,expected:native.ocr.expected,actual:ocrText,pass:ocrPass},memory:{before,after:memory(),note:'Heap snapshots, not peak process memory'},timings:{...timings,totalMs:performance.now()-start}};
  status(window.resourceResult.status);
 }catch(error){window.resourceResult={status:'error',stage,error:{message:error.message,stack:error.stack},timings:{...timings,totalMs:performance.now()-start},memory:{before,after:memory()}};status(stage+': '+error.message);}finally{$('output').textContent=JSON.stringify(window.resourceResult,null,2);$('run').disabled=false;}
}
function documentCanvas(viewport){const canvas=window.document.createElement('canvas');canvas.width=Math.ceil(viewport.width);canvas.height=Math.ceil(viewport.height);return canvas;}
$('run').addEventListener('click',run);if(new URLSearchParams(location.search).get('autorun')==='1')run();
