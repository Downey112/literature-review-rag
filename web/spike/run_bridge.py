"""Actual Brave bridge integration and cross-runtime parity gate."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
HERE = Path(__file__).resolve().parent
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe', headless=True)
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('console', lambda message: print(message.type, message.text[:400], flush=True))
    page.goto('http://127.0.0.1:8774/web/spike/bridge.html', wait_until='domcontentloaded')
    try:
        page.wait_for_function('window.bridgeResult !== undefined', timeout=240000)
        result = page.evaluate('window.bridgeResult')
    except Exception as exc:
        result = {'ok': False, 'error': str(exc)}
    replies = result.get('rpcReplies', [])
    rpc_pass = ([(r['id'], r['ok']) for r in replies] ==
                [('first', True), ('invalid', False), ('after-error', True)])
    result['rpcQueuePass'] = rpc_pass
    result['pageErrors'] = errors
    success = result.get('ok') and rpc_pass and not errors
    (HERE / 'bridge-browser.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    page.screenshot(path=str(HERE / 'bridge-browser.png'), full_page=False)
    browser.close()
    summary = {**result, 'result': {k:v for k,v in result.get('result', {}).items() if k != 'signatures'}}
    print(json.dumps(summary, indent=2), flush=True)
    raise SystemExit(0 if success else 1)
