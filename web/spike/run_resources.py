"""Run public-paper resource gates in actual Brave with structured evidence."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from fetch_fixture import ensure_fixture
HERE = Path(__file__).resolve().parent
ensure_fixture()
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe', headless=True)
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    page.on('console', lambda msg: print(msg.type, msg.text[:400], flush=True))
    page.on('pageerror', lambda error: print('PAGE ERROR', str(error), flush=True))
    page.goto('http://127.0.0.1:8774/web/spike/resources.html?autorun=1', wait_until='domcontentloaded')
    try:
        page.wait_for_function("['passed','failed','error'].includes(window.resourceResult?.status)", timeout=300000)
    except Exception as exc:
        print(str(exc), flush=True)
        page.evaluate("window.resourceResult={status:'error',error:'resource gate timeout'}")
    result = page.evaluate('window.resourceResult')
    (HERE / 'resource-browser.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    page.screenshot(path=str(HERE / 'resource-browser.png'), full_page=True)
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
    browser.close()
    raise SystemExit(0 if result.get('status') == 'passed' else 1)
