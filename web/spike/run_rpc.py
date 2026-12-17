"""Direct production worker RPC: malformed input, hash rejection, init retry."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
HERE = Path(__file__).resolve().parent
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe', headless=True)
    context = browser.new_context()
    requests = []
    network = []
    context.on('request', lambda request: network.append(request.url))
    def wheel(route):
        requests.append(route.request.url)
        if len(requests) == 1:
            route.fulfill(status=200, body=b'corrupt synthetic wheel test', content_type='application/zip')
        else:
            route.continue_()
    context.route('**/public/vendor/rapidfuzz*.whl*', wheel)
    page = context.new_page()
    page.goto('http://127.0.0.1:8774/', wait_until='domcontentloaded')
    result = page.evaluate('''async () => {
      const worker=new Worker('/web/public/python-worker.js');
      const responses=[];
      try {
        return await new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(Error('RPC test timeout')),180000);
          worker.onerror=event=>{clearTimeout(timer);reject(Error(event.message));};
          worker.onmessage=({data})=>{
            if(data.type==='progress')return;
            responses.push(data);
            if(data.id==='retry'){
              clearTimeout(timer);
              resolve(responses);
            }
          };
          worker.postMessage({id:'malformed'});
          worker.postMessage({id:'tamper',op:'check_flags',payload:{rows:[]}});
          worker.postMessage({id:'retry',op:'check_flags',payload:{rows:[]}});
        });
      } finally {worker.terminate();}
    }''')
    browser.close()
    assert [(r['id'], r['ok']) for r in result] == [('malformed', False), ('tamper', False), ('retry', True)], result
    assert 'SHA-256 mismatch' in result[1]['error'], result
    assert result[2]['result'] == {'flags': []}
    (HERE / 'rpc-network.json').write_text(json.dumps(network, indent=2), encoding='utf-8')
    assert not any('pypi.org' in u or 'pythonhosted.org' in u for u in network), network
    assert len(requests) == 2
    evidence = {'pass': True, 'replies': result, 'wheelFetchCount': len(requests)}
    (HERE / 'rpc-browser.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print('PASS: direct worker rejects malformed messages and corrupt compiled wheel; queued retry succeeds')
    print(json.dumps(evidence, indent=2))
