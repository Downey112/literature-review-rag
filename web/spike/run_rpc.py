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
    # Fail before executing the loader, keeping the recovery probes lightweight.
    for failures, expected in [(1, 2), (2, 3), (99, 4)]:
        starts = []
        workers = []
        def loader(route):
            starts.append(route.request.url)
            if len(starts) <= failures:
                route.fulfill(status=200, body=b'corrupt loader')
            else:
                route.continue_()
        page.close()
        page = context.new_page()
        page.on('worker', lambda w: workers.append(w.url))
        context.route('**/pyodide.js', loader)
        page.goto('http://127.0.0.1:8774/')
        page.add_script_tag(url='/web/public/python-client.js')
        replies = page.evaluate('''async () => Promise.allSettled([
          pythonCall('check_flags',{}), pythonCall('unknown',{}), pythonCall('check_flags',{})
        ]).then(rs=>rs.map(r=>r.status==='fulfilled'?r.value:String(r.reason)))''')
        context.unroute('**/pyodide.js', loader)
        assert len(starts) == expected and len(workers) == (1 if failures == 1 else 2), (starts, workers, replies)
        if failures == 99:
            assert 'SHA-256 mismatch' in replies[0] and all('WORKER_LIMIT' in x for x in replies[1:]), replies
        else:
            assert replies[0] == replies[2] == {'flags': []} and 'Unknown operation' in replies[1], replies
        print('PASS: loader failures', failures, 'attempts', len(starts), 'workers', len(workers))
    browser.close()
    assert [(r['id'], r['ok']) for r in result] == [('malformed', False), ('tamper', False), ('retry', True)], result
    assert 'SHA-256 mismatch' in result[1]['error'], result
    assert result[2]['result'] == {'flags': []}
    (HERE / 'rpc-network.json').write_text(json.dumps(network, indent=2), encoding='utf-8')
    assert not any('pypi.org' in u or 'pythonhosted.org' in u for u in network), network
    assert len(requests) == 4  # two direct, then one per recovered client
    evidence = {'pass': True, 'replies': result, 'wheelFetchCount': len(requests)}
    (HERE / 'rpc-browser.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print('PASS: direct worker rejects malformed messages and corrupt compiled wheel; queued retry succeeds')
    print(json.dumps(evidence, indent=2))
