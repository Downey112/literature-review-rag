async function text(url){const r=await fetch(url);if(!r.ok)throw Error(`HTTP ${r.status}: ${url}`);return r.text();}
self.onmessage=async()=>{
 let stage='load runtime';const progress=()=>postMessage({progress:true,stage});
 try{
  progress();const base='https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';importScripts(base+'pyodide.js');const py=await loadPyodide({indexURL:base});
  const baseline=JSON.parse(await text(new URL('export-native.json',self.location.href)));
  // Measure only export dependency loading, excluding Pyodide/pytest tooling.
  await py.loadPackage(['pytest','micropip']);
  let packageBytes=0;const downloads=[];const pending=[];const originalFetch=self.fetch;
  self.fetch=async(...args)=>{const response=await originalFetch(...args);const clone=response.clone();pending.push(clone.arrayBuffer().then(b=>{packageBytes+=b.byteLength;downloads.push({url:response.url,bytes:b.byteLength});}));return response;};
  const packageStart=performance.now();stage='load export packages';progress();
  await py.loadPackage(['lxml','pandas']);
  py.globals.set('docx_version',baseline.versions['python-docx']);
  py.globals.set('openpyxl_version',baseline.versions.openpyxl);
  await py.runPythonAsync("import micropip\nawait micropip.install(['python-docx=='+docx_version,'openpyxl=='+openpyxl_version])");
  await Promise.all(pending);const dependencyMs=performance.now()-packageStart;self.fetch=originalFetch;
  stage='load unchanged Python modules';progress();
  for(const name of ['apa.py','saved_matrix.py','test_apa.py','test_saved_matrix.py'])py.FS.writeFile('/home/pyodide/'+name,await text(new URL('../../'+name,self.location.href)));
  py.FS.writeFile('/home/pyodide/export_suite.py',await text(new URL('export_suite.py',self.location.href)));
  py.FS.writeFile('/home/pyodide/matrix_exports.py',await text(new URL('../public/python/matrix_exports.py',self.location.href)));
  py.globals.set('baseline_json',JSON.stringify(baseline));stage='run export and resume checks';progress();
  const result=JSON.parse(await py.runPythonAsync(`
import os,sys,json
os.chdir('/home/pyodide')
sys.path.insert(0,'/home/pyodide')
from export_suite import run_export_suite
actual=run_export_suite()
baseline=json.loads(baseline_json)
tests=bool(actual['tests']) and actual['tests']==baseline['tests'] and actual['exitCode']==baseline['exitCode']==0
signatures=json.loads(json.dumps(actual['signatures']))==baseline['signatures']
json.dumps({'status':'success' if tests and signatures else 'failure','success':tests and signatures,'testParity':tests,'signatureParity':signatures,'testCount':len(actual['tests']),'actual':actual})
`));
  postMessage({...result,dependencies:{bytes:packageBytes,milliseconds:dependencyMs,downloads},resourceGate:packageBytes<15*1024*1024&&dependencyMs<10000});
 }catch(e){postMessage({status:'failure',success:false,stage,error:{message:e.message,stack:e.stack}});}
};
