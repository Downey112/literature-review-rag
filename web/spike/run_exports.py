"""Actual Brave export compatibility gate; preserves output on failure."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parents[2]
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe', headless=True)
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    page.on('console', lambda msg: print(msg.type, msg.text[:500], flush=True))
    page.on('pageerror', lambda error: print('PAGE ERROR', str(error), flush=True))
    page.goto('http://127.0.0.1:8774/web/spike/exports.html', wait_until='domcontentloaded')
    try:
        page.wait_for_function("['success','failure'].includes(window.exportResult?.status)", timeout=180000)
    except Exception as exc:
        page.evaluate("window.exportResult={status:'failure',success:false,error:'Export gate timeout'}")
        print(str(exc), flush=True)
    result = page.evaluate('window.exportResult')
    (ROOT / 'web/spike/export-browser.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    page.screenshot(path=str(ROOT / 'web/spike/export-browser.png'), full_page=False)
    summary = {k: v for k, v in result.items() if k not in ('actual', 'dependencies')}
    if 'dependencies' in result:
        summary['dependencyBytes'] = result['dependencies']['bytes']
        summary['dependencyMilliseconds'] = result['dependencies']['milliseconds']
    print(json.dumps(summary, indent=2), flush=True)
    if 'actual' in result:
        print(result['actual']['stdout'], flush=True)
    browser.close()
    raise SystemExit(0 if result.get('success') else 1)
