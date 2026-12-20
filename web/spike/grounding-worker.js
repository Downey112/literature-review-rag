async function get(url, binary=false){const r=await fetch(url);if(!r.ok)throw Error(`HTTP ${r.status}: ${url}`);return binary?new Uint8Array(await r.arrayBuffer()):r.text();}
self.onmessage=async({data})=>{
 let stage='validate baseline';
 const progress=()=>self.postMessage({progress:true,stage});
 try{
  const base=new URL(data.cdnBase);if(!base.pathname.endsWith('/'))base.pathname+='/';
  progress();const baseline=JSON.parse(await get(new URL('compiled-artifact/native-baseline.json',self.location.href)));
  if(!baseline.tests||typeof baseline.tests!=='object'||Array.isArray(baseline.tests)||typeof baseline.exitCode!=='number')throw Error('Invalid baseline');
  stage='load Pyodide';progress();importScripts(new URL('pyodide.js',base).href);const py=await loadPyodide({indexURL:base.href});
  stage='load pytest and micropip';progress();await py.loadPackage(['micropip','pytest']);
  stage='verify compiled wheel';progress();
  const manifest=JSON.parse(await get(new URL('compiled-artifact/wheels/manifest.json',self.location.href)));
  if(!/^[a-f0-9]{64}$/.test(manifest.sha256)||!/^rapidfuzz-[A-Za-z0-9_.-]+\.whl$/i.test(manifest.wheel))throw Error('Invalid wheel manifest');
  const wheelUrl=new URL('compiled-artifact/wheels/'+manifest.wheel,self.location.href);
  const wheelBytes=await get(wheelUrl,true);
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',wheelBytes)),x=>x.toString(16).padStart(2,'0')).join('');
  if(digest!==manifest.sha256)throw Error('Wheel SHA256 mismatch');
  stage='install compiled rapidfuzz';progress();
  py.globals.set('wheel_url',wheelUrl.href+'#sha256='+manifest.sha256);
  await py.runPythonAsync("import os\nos.environ['RAPIDFUZZ_IMPLEMENTATION']='cpp'\nimport micropip\nawait micropip.install(wheel_url)");
  stage='fetch Python assets';
  for(const name of ['grounding.py','test_grounding.py','test_auto_flips.py'])py.FS.writeFile('/home/pyodide/'+name,await get(new URL('../../'+name,self.location.href),true));
  for(const name of ['parity_capture.py','expanded_probes.py','comparison.py'])py.FS.writeFile('/home/pyodide/'+name,await get(new URL(name,self.location.href),true));
  py.globals.set('baseline_json',JSON.stringify(baseline));
  stage='run pytest and compare baseline';
  const output=await py.runPythonAsync(`
import json, os, sys
os.chdir('/home/pyodide')
sys.path.insert(0, '/home/pyodide')
from parity_capture import run_suite
from comparison import compare
baseline=json.loads(baseline_json)
actual=run_suite()
compiled=all('fuzz_cpp' in actual['implementations'].get(name,'') for name in ('ratio','partial_ratio_alignment'))
report=compare(baseline,actual,'/home/pyodide/expanded-diff.json')
with open('/home/pyodide/expanded-diff.json',encoding='utf-8') as stream:
    diff=json.load(stream)
success=compiled and report['success']
json.dumps({'status':'success' if success else 'failure','success':success,
'pytest':{'exitCode':actual['exitCode'],'tests':actual['tests'],'stdout':actual['stdout'],'stderr':actual['stderr']},
'comparison':report,'diff':diff,'implementations':actual['implementations'],
'timing':{'nativeSeconds':baseline.get('elapsedSeconds'),'wasmSeconds':actual['elapsedSeconds']}})
`);
  const result=JSON.parse(output);
  stage='read package versions';const versions=JSON.parse(py.runPython("import json,pytest,rapidfuzz,sys\njson.dumps({'python':sys.version,'pytest':pytest.__version__,'rapidfuzz':rapidfuzz.__version__})"));
  self.postMessage({...result,packages:{pyodide:py.version,versions,rapidfuzzSource:'verified compiled GitHub artifact'}});
 }catch(e){self.postMessage({status:'failure',success:false,stage,error:{type:e?.name||'Error',message:e?.message||String(e),stack:e?.stack||null}});}
};
