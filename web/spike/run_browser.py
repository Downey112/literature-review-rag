"""Run the browser migration gate in Brave and retain real evidence."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe', headless=True)
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    page.on('console', lambda msg: print('browser:', msg.type, msg.text[:600]))
    page.goto('http://127.0.0.1:8774/web/spike/?autorun=1', wait_until='domcontentloaded')
    try:
        page.wait_for_function("['success','failure'].includes(window.spikeResult?.status)", timeout=90000)
    except Exception as exc:
        print('Browser gate timeout:', str(exc))
        page.evaluate("window.spikeResult={...window.spikeResult,status:'failure',success:false,error:{message:'Browser gate exceeded 90 seconds'}}")
    result = page.evaluate('window.spikeResult')
    target = ROOT / 'spike-browser-result.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    page.screenshot(path=str(ROOT / 'spike-browser.png'), full_page=True)
    print(json.dumps({k: v for k,v in result.items() if k != 'pytest'}, indent=2))
    if 'pytest' in result:
        print(result['pytest']['stdout'])
    browser.close()
    raise SystemExit(0 if result.get('success') else 1)
