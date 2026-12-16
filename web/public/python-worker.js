/* Classic worker: serial JSON RPC, tab-memory only, no LLM/network proxy. */
'use strict';
const INDEX='https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';
const WHEEL_NAME='rapidfuzz-3.14.7-cp313-cp313-pyodide_2025_0_wasm32.whl';
const WHEEL_SHA='03e8ce4522ba343e98a91b6f5f8bd621042c4dbd935ba28bedf57dca94a468cc';
const MODULES=['apa.py','saved_matrix.py','grounding.py','checks.py','citations.py',
  'build_constants.py','matrix_exports.py','build_helpers.py','app_helpers.py','browser_exports.py','browser_api.py'];
let moduleBase=new URL('./python/',self.location.href);
let py=null, rpc=null, initialization=null, queue=Promise.resolve();
const progress=(id,stage)=>postMessage({id,type:'progress',stage});
async function get(url){const response=await fetch(url);if(!response.ok)throw Error(`HTTP ${response.status}: ${url}`);return new Uint8Array(await response.arrayBuffer());}
async function initialize(id){
  progress(id,'Loading Python runtime');
  if(typeof loadPyodide!=='function')importScripts(INDEX+'pyodide.js');
  py=await loadPyodide({indexURL:INDEX});
  progress(id,'Loading data and export libraries');
  await py.loadPackage(['pandas','lxml','micropip']);
  const wheelUrl=new URL('../spike/compiled-artifact/wheels/'+WHEEL_NAME,self.location.href);
  const bytes=await get(wheelUrl);
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if(digest!==WHEEL_SHA)throw Error('Compiled matcher SHA-256 mismatch');
  py.globals.set('_wheel_url',wheelUrl.href+'#sha256='+WHEEL_SHA);
  await py.runPythonAsync("import os\nos.environ['RAPIDFUZZ_IMPLEMENTATION']='cpp'\nimport micropip\nawait micropip.install(_wheel_url)\nfrom rapidfuzz import fuzz\nassert fuzz.ratio.__module__=='rapidfuzz.fuzz_cpp'\nassert fuzz.partial_ratio_alignment.__module__=='rapidfuzz.fuzz_cpp'\nawait micropip.install(['openpyxl==3.1.5','python-docx==1.2.0','ftfy==6.3.1'])");
  progress(id,'Loading source-locked core');
  py.FS.mkdirTree('/python');
  for(const name of MODULES)py.FS.writeFile('/python/'+name,await get(new URL(name,moduleBase)));
  await py.runPythonAsync(`
import sys,json
sys.path.insert(0,'/python')
import browser_api

def _bridge_rpc(op, payload_json):
    try:
        return json.dumps({'ok':True,'result':browser_api.dispatch(op,json.loads(payload_json))},allow_nan=False)
    except Exception as exc:
        return json.dumps({'ok':False,'error':type(exc).__name__+': '+str(exc)})
`);
  rpc=py.globals.get('_bridge_rpc');
  progress(id,'Ready');
}
function ensureInit(id){
  if(!initialization)initialization=initialize(id).catch(error=>{
    initialization=null;
    if(rpc){rpc.destroy();rpc=null;}
    // Pyodide has no supported full-runtime teardown. Terminate/recreate this
    // worker after initialization failure to reclaim WASM memory promptly.
    py=null;
    throw error;
  });
  return initialization;
}
self.onmessage=({data})=>{
  if(!data||typeof data!=='object'||!Object.hasOwn(data,'id')||typeof data.op!=='string'){
    postMessage({id:data?.id??null,ok:false,error:'Expected {id,op,payload}'});return;
  }
  queue=queue.then(async()=>{
    try{
      await ensureInit(data.id);
      const encoded=JSON.stringify(data.payload??{});
      const output=JSON.parse(rpc(data.op,encoded));
      postMessage({id:data.id,...output});
    }catch(error){postMessage({id:data.id,ok:false,error:String(error?.message||error)});}
  });
};
