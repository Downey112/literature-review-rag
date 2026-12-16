/* Development-only harness. Not an application entry point. */
importScripts('../public/python-worker.js');
// importScripts keeps the harness URL as location; point to generated assets.
moduleBase=new URL('../public/python/',self.location.href);
const productionHandler=self.onmessage;
self.onmessage=event=>{
  const message=event.data;
  if(message?.op!=='__bridge_suite'){productionHandler(event);return;}
  queue=queue.then(async()=>{
    try{
      await ensureInit(message.id);
      py.FS.writeFile('/python/bridge_suite.py',await get(new URL('bridge_suite.py',self.location.href)));
      const source=new TextDecoder().decode(await get(new URL('../../streamlit_app.py',self.location.href)));
      py.globals.set('_oracle_source',source);
      py.globals.set('_build_oracle_source',new TextDecoder().decode(await get(new URL('../../build_matrix.py',self.location.href))));
      const result=JSON.parse(await py.runPythonAsync("from bridge_suite import run_suite\njson.dumps(run_suite(_oracle_source,_build_oracle_source),allow_nan=False)"));
      const baselineResponse=await fetch('bridge-native.json');
      if(!baselineResponse.ok)throw Error('Missing native bridge baseline');
      const baseline=await baselineResponse.json();
      const testParity=JSON.stringify(result.tests)===JSON.stringify(baseline.tests);
      const signatureParity=JSON.stringify(result.signatures)===JSON.stringify(baseline.signatures);
      postMessage({id:message.id,ok:result.success&&testParity&&signatureParity,
                   result:{...result,testParity,signatureParity}});
    }catch(error){postMessage({id:message.id,ok:false,error:String(error?.stack||error)});}
  });
};
