'use strict';
// One queue per page. Replay only initialization failures, never an executed operation.
const pythonCall=(()=>{
  const url=new URL('./python-worker.js',document.currentScript.src);
  let worker,used=false,dead=false,id=0,tail=Promise.resolve();
  function run(op,payload){
    return new Promise((resolve,reject)=>{
      let attempts=0,done=false;
      const timer=setTimeout(()=>fail('TIMEOUT'),120000);
      function finish(fn,value){
        if(done)return;
        done=true;
        clearTimeout(timer);
        if(worker)worker.onmessage=worker.onerror=worker.onmessageerror=null;
        fn(value);
      }
      function retire(){
        worker?.terminate();
        worker=null;
        dead=used;
        used=true;
      }
      function fail(error){
        if(done)return;
        retire();
        finish(reject,Error(error));
      }
      function send(){
        if(dead)return finish(reject,Error('WORKER_LIMIT'));
        try{
          const w=worker??=new Worker(url);
          const n=++id;
          attempts++;
          w.onerror=w.onmessageerror=()=>{
            if(worker===w)fail('WORKER_ERROR');
          };
          w.onmessage=({data:d})=>{
            if(done||worker!==w||d?.id!==n||d.type==='progress')return;
            if(d.initError===true){
              if(!d.exhausted&&attempts<2)return send();
              if(used)return fail(d.error);
              retire();
              attempts=0;
              return send();
            }
            d.ok?finish(resolve,d.result):finish(reject,Error(d.error));
          };
          w.postMessage({id:n,op,payload});
        }catch(e){finish(reject,e);}
      }
      send();
    });
  }
  return (op,payload)=>{
    const p=tail.then(()=>run(op,payload));
    tail=p.catch(()=>{});
    return p;
  };
})();
