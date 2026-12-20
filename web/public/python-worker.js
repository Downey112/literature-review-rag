/* Classic worker: serial JSON RPC, tab-memory only, no LLM/network proxy. */
'use strict';
// Self-hosted Pyodide 0.29.3 vendored into web/public/vendor/pyodide/ (and copied to web/dist)
// by web/build/prepare.py (pinned hashes in web/build/vendor.lock.json; packages checked
// against pyodide-lock.json). The package list below must match PYODIDE_PACKAGES there.
// Resolved from moduleBase at initialization time (not at import), so a harness
// that importScripts this file and then reassigns moduleBase (web/spike/bridge-worker.js)
// loads web/public/vendor/pyodide/ instead of a non-existent web/spike/vendor/pyodide/.
const pyodideIndex=()=>new URL('../vendor/pyodide/',moduleBase).href;
const PYODIDE_SHA='718d40f1c015dd25ec724cc8fc4e2325d6a45a92ae225121ff6953f224a16f72';
const WHEELS=[
  [
    "rapidfuzz-3.14.7-cp313-cp313-pyodide_2025_0_wasm32.whl",
    "03e8ce4522ba343e98a91b6f5f8bd621042c4dbd935ba28bedf57dca94a468cc"
  ],
  [
    "et_xmlfile-2.0.0-py3-none-any.whl",
    "7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa"
  ],
  [
    "openpyxl-3.1.5-py2.py3-none-any.whl",
    "5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2"
  ],
  [
    "python_docx-1.2.0-py3-none-any.whl",
    "3fd478f3250fbbbfd3b94fe1e985955737c145627498896a8a6bf81f4baf66c7"
  ],
  [
    "ftfy-6.3.1-py3-none-any.whl",
    "7c70eb532015cd2f9adb53f101fb6c7945988d023a085d127d1573dc49dd0083"
  ]
];
async function verified(url,sha){
  const bytes=await get(url);
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if(hash!==sha)throw Error(`SHA-256 mismatch: ${url}`);
  return bytes;
}
const MODULES=['apa.py','saved_matrix.py','grounding.py','checks.py','citations.py',
  'build_constants.py','matrix_exports.py','build_helpers.py','app_helpers.py','browser_exports.py','browser_api.py'];
let moduleBase=new URL('./python/',self.location.href);
let py=null, rpc=null, initialization=null, queue=Promise.resolve();
const progress=(id,stage)=>postMessage({id,type:'progress',stage});
async function get(url){const response=await fetch(url);if(!response.ok)throw Error(`HTTP ${response.status}: ${url}`);return new Uint8Array(await response.arrayBuffer());}
async function initialize(id){
  progress(id,'Loading Python runtime');
  const index=pyodideIndex();
  if(typeof loadPyodide!=='function'){
    const bytes=await verified(index+'pyodide.js',PYODIDE_SHA);
    const url=URL.createObjectURL(new Blob([bytes],{type:'text/javascript'}));
    try{importScripts(url);}finally{URL.revokeObjectURL(url);}
  }
  py=await loadPyodide({indexURL:index});
  progress(id,'Loading data and export libraries');
  await py.loadPackage(['typing-extensions','wcwidth','lxml','pandas','micropip']);
  const paths=[];
  py.FS.mkdirTree('/wheels');
  for(const [name,sha] of WHEELS){
    const path='/wheels/'+name;
    py.FS.writeFile(path,await verified(new URL('../vendor/'+name,moduleBase),sha));
    paths.push('emfs:'+path);
  }
  py.globals.set('_paths_json',JSON.stringify(paths));
  await py.runPythonAsync(`
import os,json,micropip
os.environ['RAPIDFUZZ_IMPLEMENTATION']='cpp'
await micropip.install(json.loads(_paths_json),deps=False)
from rapidfuzz import fuzz
assert fuzz.ratio.__module__=='rapidfuzz.fuzz_cpp'
assert fuzz.partial_ratio_alignment.__module__=='rapidfuzz.fuzz_cpp'
`);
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
let attempts=0;
function ensureInit(id){
  if(!initialization){
    if(attempts>=2)throw Error('INIT_LIMIT');
    attempts++;
  }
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
      try{await ensureInit(data.id);}
      catch(e){
        postMessage({id:data.id,ok:false,initError:true,exhausted:attempts>=2,error:String(e)});
        return;
      }
      const encoded=JSON.stringify(data.payload??{});
      const output=JSON.parse(rpc(data.op,encoded));
      postMessage({id:data.id,...output});
    }catch(error){postMessage({id:data.id,ok:false,error:String(error?.message||error)});}
  });
};