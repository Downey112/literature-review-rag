"""End-to-end UI check in Brave (Playwright). Writes results OUTSIDE web/public.

  uv run --offline --with playwright python -u web/build/test_ui.py [URL] [--pdf PATH] [--out DIR]

Without URL it serves web/dist (built by web/build/prepare.py) on 127.0.0.1 with
the CSP/security headers from web/public/_headers, so CSP violations fail the run.
Checks: real PDF read -> verified evidence with pages, evidence dialog, opt-in edit
(with a formula-injection string), CSV/XLSX/DOCX/BibTeX exports (CSV formula-safe,
XLSX has no formula cells + Evidence sheet), opt-in local save -> reload -> resume,
resume from the exported CSV, delete saved copy, no third-party requests, no page
errors; screenshots desktop light/dark and mobile dark. Regressions: PDF cancel,
document timeout and text caps (via window.__LR_TEST_LIMITS__, which can only
tighten limits); "__proto__"/"constructor" source names; CSV guard for leading
whitespace/LF/tab/full-width/apostrophe starters with exact round-trip; partial
local resume keeps the saved copy; a failed localStorage write keeps the original.
Pass a URL (e.g. a Cloudflare preview) to test a deployed site; --out must be
outside web/public and web/dist.
Fixture: web/spike/reading-fixture.pdf (python web/spike/fetch_fixture.py fetches it, SHA-pinned).
"""
import argparse
import csv
import functools
import http.server
import io
import json
from pathlib import Path
import re
import sys
import threading
import time
import urllib.parse
import zipfile

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[1]
BRAVE = 'C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe'
COLUMNS = ['Title', 'Authors', 'Year', 'Journal', 'Methodology', 'Results', 'Limitations',
           'Research Gap', 'Volume', 'Issue', 'Pages', 'DOI', 'Source_file']
INJECTION = '=HYPERLINK("https://example.invalid","click")'
STORE_KEY = 'lr-matrix:v1'
READ_TIMEOUT = 360_000
# Matrix markers are counted inside the table body only; the legend above the table shows a sample tag.
EDITED = '#matrix-body .tag-edited'
PAGE_REF = '#matrix-body .page-ref'


def parse_headers(path):
    """Headers for the '/*' rule of a Cloudflare _headers file."""
    headers, active = {}, False
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        if not line[0].isspace():
            active = line.strip() == '/*'
        elif active and ':' in line:
            name, value = line.strip().split(':', 1)
            headers[name.strip()] = value.strip()
    return headers


def serve(root):
    headers = parse_headers(root / '_headers')

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                          '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
                          '.json': 'application/json', '.css': 'text/css', '.svg': 'image/svg+xml',
                          '.whl': 'application/octet-stream', '.zip': 'application/zip',
                          '.bcmap': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8'}

        def end_headers(self):
            for name, value in headers.items():
                self.send_header(name, value)
            super().end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_address[1]}/'


class Checks:
    def __init__(self):
        self.results = []

    def __call__(self, name, ok, detail=''):
        self.results.append({'check': name, 'ok': bool(ok), 'detail': str(detail)[:400]})
        print(('PASS ' if ok else 'FAIL ') + name + (f' - {detail}' if detail and not ok else ''), flush=True)
        return ok

    @property
    def ok(self):
        return all(r['ok'] for r in self.results)


def watch(page, origin, problems):
    def on_request(request):
        url = request.url
        if url.startswith(('blob:', 'data:')):
            return
        parts = urllib.parse.urlsplit(url)
        if f'{parts.scheme}://{parts.netloc}' != origin:
            problems.append(f'third-party request: {url}')

    def on_console(message):
        if message.type == 'error':
            problems.append(f'console error: {message.text[:300]}')

    page.on('request', on_request)
    page.on('console', on_console)
    page.on('pageerror', lambda error: problems.append(f'page error: {error}'))
    page.on('dialog', lambda dialog: dialog.accept())


def wait_idle(page, timeout=READ_TIMEOUT):
    page.wait_for_selector("body[data-busy='false']", timeout=timeout)


def export(page, kind, out):
    with page.expect_download(timeout=180_000) as info:
        page.click(f'[data-export="{kind}"]')
    download = info.value
    target = out / download.suggested_filename
    download.save_as(str(target))
    wait_idle(page)
    return target


def stored(page):
    raw = page.evaluate(f'localStorage.getItem("{STORE_KEY}")')
    return json.loads(raw) if raw else None


def seed_storage(page, data):
    text = json.dumps(data)
    page.evaluate('([key, value]) => localStorage.setItem(key, value)', [STORE_KEY, text])
    return text


def run_pdf(page, pdf, limits):
    """Read the PDF with stricter test limits; waits for the run and returns only this run's log
    (the log is cleared first, so an earlier run's lines cannot hide or fake this run's result)."""
    before = page.evaluate('Number(document.body.dataset.runs || 0)')
    page.evaluate("(l) => { window.__LR_TEST_LIMITS__ = l; document.getElementById('log').replaceChildren(); }", limits)
    page.set_input_files('#pdf-input', str(pdf))
    page.wait_for_selector(f"body[data-runs='{before+1}']", timeout=READ_TIMEOUT)
    return page.inner_text('#log')


def matrix_row(**values):
    row = {column: '' for column in COLUMNS}
    row.update(values)
    return row


# Formula starters CSV export must neutralise: leading spaces, LF, tab, full-width, apostrophe chains.
HOSTILE = {'Limitations': '  =1+1', 'Methodology': '\n@SUM(A1)', 'Journal': '\t+cmd',
           'Research Gap': "'=lit", 'Results': '-2+3', 'DOI': '\uff1dcmd'}
CLAIM = 'The proposed method improved accuracy over the baseline in every tested setting.'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url', nargs='?', help='site URL (default: serve web/dist locally)')
    parser.add_argument('--pdf', default=str(WEB / 'spike' / 'reading-fixture.pdf'))
    parser.add_argument('--out', default=str(WEB / 'build' / 'ui-check'))
    parser.add_argument('--root', default=str(WEB / 'dist'), help='directory served when no URL is given')
    parser.add_argument('--headed', action='store_true')
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if (WEB / 'public').resolve() in [out, *out.parents] or (WEB / 'dist').resolve() in [out, *out.parents]:
        sys.exit('FAIL: --out must be outside web/public and web/dist')
    out.mkdir(parents=True, exist_ok=True)
    pdf = Path(args.pdf).resolve()
    if not pdf.is_file():
        sys.exit(f'FAIL: fixture {pdf} missing; run: python web/spike/fetch_fixture.py')

    server = None
    if args.url:
        url = args.url if args.url.endswith('/') or '.html' in args.url else args.url + '/'
    else:
        root = Path(args.root).resolve()
        if not (root / 'index.html').is_file() or not (root / 'vendor' / 'pyodide' / 'pyodide.js').is_file():
            sys.exit(f'FAIL: {root} is not built; run: python web/build/prepare.py')
        server, url = serve(root)
    parts = urllib.parse.urlsplit(url)
    origin = f'{parts.scheme}://{parts.netloc}'
    check, problems = Checks(), []
    started = time.time()
    print(f'Testing {url}', flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=BRAVE, headless=not args.headed)
        try:
            context = browser.new_context(viewport={'width': 1280, 'height': 900}, accept_downloads=True, color_scheme='light')
            page = context.new_page()
            watch(page, origin, problems)
            page.goto(url, wait_until='domcontentloaded')
            check('page title', 'Literature Review Matrix' in page.title(), page.title())
            check('no resume banner on first visit', page.is_hidden('#resume-banner'))
            check('exports disabled when empty', page.is_disabled('[data-export="csv"]'))
            page.screenshot(path=str(out / 'desktop-empty-light.png'), full_page=True)

            # 1. read a real PDF
            page.set_input_files('#pdf-input', str(pdf))
            page.wait_for_selector("body[data-runs='1']", timeout=READ_TIMEOUT)
            rows = page.locator('#matrix-body tr').count()
            check('one paper row after reading the PDF', rows == 1, f'rows={rows}; log={page.inner_text("#log")}')
            refs = page.locator(PAGE_REF).count()
            check('verified evidence with page numbers', refs >= 1, f'page refs={refs}; log={page.inner_text("#log")}')
            # Fixture has empty metadata and copyright lines above the title; the layout fallback must pick the title.
            title = (page.text_content('#matrix-body .paper-title') or '').strip() if rows else ''
            if Path(args.pdf).resolve() == (WEB / 'spike' / 'reading-fixture.pdf').resolve():
                check('title from page-1 layout, not the copyright notice', title == 'Attention Is All You Need', title)
            else:
                check('title is not a copyright notice', title and not re.search(r'copyright|permission|©', title, re.I), title)
            check('summary shows paper and quote counts', re.search(r'1 paper · \d+ quote', page.inner_text('#matrix-summary') or ''),
                  page.inner_text('#matrix-summary'))

            # 2. evidence dialog
            if refs:
                page.locator(PAGE_REF).first.click()
                page.wait_for_selector('#evidence-dialog[open]')
                quote = page.inner_text('#ev-body blockquote p')
                check('no null placeholder in quote dialog', 'null' not in page.inner_text('#evidence-dialog').lower())
                check('evidence dialog shows a quote of 8+ words', len(quote.split()) >= 8, quote)
                # DOM text, not rendered text: the kicker is upper-cased by CSS (text-transform).
                kicker = page.text_content('#ev-kicker') or ''
                check('evidence dialog names the page', re.search(r'\bpage \d+\b', kicker, re.I), kicker)
                page.screenshot(path=str(out / 'desktop-evidence-light.png'))
                page.click('#evidence-dialog .icon-btn')
                check('evidence dialog closes', page.is_hidden('#evidence-dialog'))

            # 3. edit (opt-in) with a formula-injection string
            check('no guessed author or year from citations', page.locator('#matrix-body .paper-meta').count() == 0)
            page.locator('.edit-btn').first.click()
            page.wait_for_selector('#edit-dialog[open]')
            page.fill('#edit-limitations', INJECTION)
            page.click('#edit-dialog button[value="save"]')
            check('edit dialog closes on save', page.is_hidden('#edit-dialog'))
            check('edited tag shown', page.locator(EDITED).count() >= 1)
            check('edited text shown', INJECTION in page.inner_text('#matrix-body'))
            page.screenshot(path=str(out / 'desktop-matrix-light.png'), full_page=True)
            page.emulate_media(color_scheme='dark')
            page.wait_for_timeout(350)  # capture the settled theme, not the colour transition
            page.screenshot(path=str(out / 'desktop-matrix-dark.png'), full_page=True)
            page.emulate_media(color_scheme='light')

            # 4. exports
            csv_path = export(page, 'csv', out)
            table = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding='utf-8'))))
            check('CSV has the app columns', table and list(table[0].keys()) == COLUMNS, list(table[0].keys()) if table else 'empty')
            check('CSV neutralises formula cells', table and table[0]['Limitations'] == "'" + INJECTION, table[0]['Limitations'] if table else '')
            xlsx_path = export(page, 'xlsx', out)
            with zipfile.ZipFile(xlsx_path) as book:
                workbook = book.read('xl/workbook.xml').decode()
                sheets = [n for n in book.namelist() if n.startswith('xl/worksheets/sheet')]
                formula = any('<f>' in book.read(n).decode() or '<f ' in book.read(n).decode() for n in sheets)
            check('XLSX has an Evidence sheet', 'Evidence' in workbook)
            check('XLSX stores no formulas', not formula)
            docx_path = export(page, 'docx', out)
            with zipfile.ZipFile(docx_path) as document:
                check('DOCX is a Word document', 'word/document.xml' in document.namelist())
            bib_path = export(page, 'bib', out)
            check('BibTeX has an entry', '@' in bib_path.read_text(encoding='utf-8'))

            # 5. opt-in local save -> reload -> resume
            check('nothing saved before opting in', page.evaluate(f'localStorage.getItem("{STORE_KEY}")') is None)
            page.check('#save-local')
            saved = page.evaluate(f'localStorage.getItem("{STORE_KEY}")')
            check('saved after opting in', saved and json.loads(saved)['rows'][0]['Limitations'] == INJECTION)
            check('PDF bytes are not stored', saved and len(saved) < 200_000 and '%PDF' not in saved, f'{len(saved or "")} chars')
            page.reload(wait_until='domcontentloaded')
            page.wait_for_selector('#resume-banner:not([hidden])')
            check('resume banner after reload', True)
            page.click('#resume-local')
            check('resume restores the row', page.locator('#matrix-body tr').count() == 1)
            check('resume keeps evidence links', page.locator(PAGE_REF).count() >= 1 or refs == 0)
            check('resume keeps the edited mark', page.locator(EDITED).count() >= 1)

            # 6. clear, then resume from the exported CSV
            page.click('#clear-matrix')
            check('clear matrix empties the table', page.locator('#matrix-body tr').count() == 0)
            check('clearing with saving on removes the saved copy', page.evaluate(f'localStorage.getItem("{STORE_KEY}")') is None)
            page.set_input_files('#saved-input', str(csv_path))
            wait_idle(page)
            check('resume from CSV restores the row', page.locator('#matrix-body tr').count() == 1, page.inner_text('#log'))
            check('CSV guard is undone on resume', INJECTION in page.inner_text('#matrix-body'))
            page.click('#clear-local')
            check('delete saved copy clears storage', page.evaluate(f'localStorage.getItem("{STORE_KEY}")') is None)
            check('saving switched off after delete', not page.is_checked('#save-local'))
            context.close()

            # 7. mobile, dark
            mobile = browser.new_context(viewport={'width': 390, 'height': 844}, device_scale_factor=2, is_mobile=True,
                                         has_touch=True, color_scheme='dark', accept_downloads=True)
            phone = mobile.new_page()
            watch(phone, origin, problems)
            phone.goto(url, wait_until='domcontentloaded')
            phone.set_input_files('#saved-input', str(csv_path))
            wait_idle(phone)
            check('mobile: resumed row renders as a card', phone.locator('#matrix-body tr').count() == 1)
            width = phone.evaluate('document.documentElement.scrollWidth')
            check('mobile: no horizontal page scroll', width <= 392, f'scrollWidth={width}')
            share = phone.evaluate("""() => {
                const td = document.querySelector('#matrix-body .col-paper');
                const tr = td && td.closest('tr');
                return td && tr ? td.getBoundingClientRect().width / tr.getBoundingClientRect().width : 0;
            }""")
            check('mobile: paper cell uses >= 80% of the card width', share >= 0.8, f'width share={share:.2f}')
            phone.screenshot(path=str(out / 'mobile-dark.png'), full_page=True)
            mobile.close()

            # 8. PDF reading is bounded: cancel, document timeout, document/page text caps
            limits = browser.new_context(viewport={'width': 1280, 'height': 900}, accept_downloads=True)
            lim = limits.new_page()
            watch(lim, origin, problems)
            lim.goto(url, wait_until='domcontentloaded')
            before = lim.evaluate('Number(document.body.dataset.runs || 0)')
            lim.set_input_files('#pdf-input', str(pdf))
            lim.wait_for_selector('#cancel-read:not([hidden])')
            check('saving controls locked while reading', lim.is_disabled('#save-local') and lim.is_disabled('#clear-local'))
            lim.click('#cancel-read')
            lim.wait_for_selector(f"body[data-runs='{before+1}']", timeout=READ_TIMEOUT)
            check('cancel stops reading and adds nothing', lim.locator('#matrix-body tr').count() == 0
                  and 'Reading was cancelled' in lim.inner_text('#log'), lim.inner_text('#log'))
            check('cancel button hidden when idle', lim.is_hidden('#cancel-read'))
            check('saving controls unlocked when idle', not lim.is_disabled('#save-local'))
            run_log = run_pdf(lim, pdf, {'docMs': 1})
            check('slow PDF is stopped by the document timeout', lim.locator('#matrix-body tr').count() == 0
                  and 'took too long' in run_log, run_log)
            run_log = run_pdf(lim, pdf, {'docChars': 1000})
            check('document text cap rejects oversized text', lim.locator('#matrix-body tr').count() == 0
                  and 'more text than this tool can check' in run_log, run_log)
            run_log = run_pdf(lim, pdf, {'pageChars': 2000})
            check('page text cap truncates and warns', 'unusually long text' in run_log, run_log)
            check('page text cap still adds the paper', lim.locator('#matrix-body tr').count() == 1, run_log)
            check('page text cap is not a timeout or cancel', 'took too long' not in run_log
                  and 'cancelled' not in run_log.lower(), run_log)
            limits.close()

            # 9. hostile saved data: prototype-named sources and every CSV formula starter
            hostile = browser.new_context(viewport={'width': 1280, 'height': 900}, accept_downloads=True)
            hp = hostile.new_page()
            watch(hp, origin, problems)
            hp.goto(url, wait_until='domcontentloaded')
            item = {'claim': CLAIM, 'quote': CLAIM, 'page': 1}
            seed_storage(hp, {
                'v': 1, 'savedAt': '2026-01-01T00:00:00Z',
                'rows': [matrix_row(Title='Prototype named paper about soil', Source_file='__proto__', **HOSTILE),
                         matrix_row(Title='Constructor named paper about rivers', Source_file='constructor'),
                         matrix_row(Title='Own property named paper about lakes', Source_file='hasOwnProperty')],
                'evidence': {'__proto__': {'Results': [item]}, 'constructor': {'Limitations': [item]}},
                'edited': {'__proto__': ['Journal'], 'constructor': ['Title'], 'hasOwnProperty': ['DOI']}})
            hp.reload(wait_until='domcontentloaded')
            hp.wait_for_selector('#resume-banner:not([hidden])')
            hp.click('#resume-local')
            check('prototype-named sources all resume', hp.locator('#matrix-body tr').count() == 3, hp.inner_text('#log'))
            check('prototype-named sources keep their evidence', hp.locator(PAGE_REF).count() == 2,
                  hp.locator(PAGE_REF).count())
            check('prototype-named sources keep edited marks', hp.locator(EDITED).count() == 3,
                  hp.locator(EDITED).count())
            check('Object.prototype not polluted', hp.evaluate(
                "Object.getPrototypeOf({}) === Object.prototype && ({}).Results === undefined && ({}).Limitations === undefined"))
            saved_rows = (stored(hp) or {}).get('rows', [])
            check('fully merged resume saves all rows', len(saved_rows) == 3 and hp.is_checked('#save-local'), len(saved_rows))
            hostile_csv = export(hp, 'csv', out)
            cells = {r['Source_file']: r for r in csv.DictReader(io.StringIO(hostile_csv.read_text(encoding='utf-8'), newline=''))}
            proto = cells.get('__proto__', {})
            for column, value in HOSTILE.items():
                check(f'CSV guards {column!s} starter {value[:3]!r}', proto.get(column) == "'" + value, repr(proto.get(column)))
            hostile_xlsx = export(hp, 'xlsx', out)
            with zipfile.ZipFile(hostile_xlsx) as book:
                sheets = [n for n in book.namelist() if n.startswith('xl/worksheets/sheet')]
                formula = any('<f>' in book.read(n).decode() or '<f ' in book.read(n).decode() for n in sheets)
            check('XLSX stores no formulas for hostile values', not formula)
            hp.click('#clear-matrix')
            hp.set_input_files('#saved-input', str(hostile_csv))
            wait_idle(hp)
            back = {r['Source_file']: r for r in (stored(hp) or {}).get('rows', [])}
            check('CSV resume keeps prototype-named sources', set(back) == {'__proto__', 'constructor', 'hasOwnProperty'}, sorted(back))
            for column, value in HOSTILE.items():
                check(f'CSV resume restores {column} exactly', back.get('__proto__', {}).get(column) == value,
                      repr(back.get('__proto__', {}).get(column)))
            hp.click('#clear-matrix')
            hp.set_input_files('#saved-input', str(hostile_xlsx))
            wait_idle(hp)
            back = {r['Source_file']: r for r in (stored(hp) or {}).get('rows', [])}
            check('XLSX resume does not strip a real leading apostrophe',
                  back.get('__proto__', {}).get('Research Gap') == "'=lit", repr(back.get('__proto__', {}).get('Research Gap')))
            hostile.close()

            # 10. local resume never partially overwrites the saved copy; failed saves keep the original
            keep = browser.new_context(viewport={'width': 1280, 'height': 900}, accept_downloads=True)
            kp = keep.new_page()
            watch(kp, origin, problems)
            kp.goto(url, wait_until='domcontentloaded')
            original = seed_storage(kp, {'v': 1, 'savedAt': '2026-01-01T00:00:00Z', 'rows': [
                matrix_row(Title='Saved paper one about soil erosion', Source_file='s1.pdf'),
                matrix_row(Title='Saved paper two about river flow', Source_file='s2.pdf')], 'evidence': {}, 'edited': {}})
            duplicate_csv = out / 'duplicate-of-saved.csv'
            with duplicate_csv.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerow(matrix_row(Title='Saved paper one about soil erosion', Source_file='other.pdf'))
            kp.reload(wait_until='domcontentloaded')
            kp.wait_for_selector('#resume-banner:not([hidden])')
            kp.set_input_files('#saved-input', str(duplicate_csv))
            wait_idle(kp)
            kp.click('#resume-local')
            check('partial local resume adds only the new paper', kp.locator('#matrix-body tr').count() == 2)
            check('partial local resume keeps the saved copy unchanged',
                  kp.evaluate(f'localStorage.getItem("{STORE_KEY}")') == original)
            check('partial local resume leaves saving off', not kp.is_checked('#save-local'))
            check('partial local resume explains why', 'kept unchanged' in kp.inner_text('#log'), kp.inner_text('#log'))
            kp.check('#save-local')  # confirm() is accepted by watch()
            check('confirmed replace saves the current matrix',
                  {r['Source_file'] for r in (stored(kp) or {}).get('rows', [])} == {'other.pdf', 's2.pdf'})
            before_fail = kp.evaluate(f'localStorage.getItem("{STORE_KEY}")')
            kp.evaluate("""() => {
                const real = Storage.prototype.setItem;
                let first = true;
                Storage.prototype.setItem = function (key, value) {
                    if (first) { first = false; real.call(this, key, String(value).slice(0, 10)); throw new DOMException('full', 'QuotaExceededError'); }
                    return real.call(this, key, value);
                };
            }""")
            kp.locator('.edit-btn').first.click()
            kp.wait_for_selector('#edit-dialog[open]')
            kp.fill('#edit-journal', 'Journal of Partial Writes')
            kp.click('#edit-dialog button[value="save"]')
            check('failed save keeps the original copy', kp.evaluate(f'localStorage.getItem("{STORE_KEY}")') == before_fail)
            check('failed save is reported', 'Could not save' in kp.inner_text('#save-state'), kp.inner_text('#save-state'))
            keep.close()
        except Exception as exc:  # noqa: BLE001
            check('run completed without exceptions', False, repr(exc))
        finally:
            browser.close()
            if server:
                server.shutdown()

    check('no third-party requests, console or page errors', not problems, '; '.join(problems[:8]))
    report = {'url': url, 'seconds': round(time.time() - started, 1), 'ok': check.ok,
              'checks': check.results, 'problems': problems}
    (out / 'ui-result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"{'PASS' if check.ok else 'FAIL'}: {sum(r['ok'] for r in check.results)}/{len(check.results)} checks; "
          f'screenshots and result in {out}', flush=True)
    raise SystemExit(0 if check.ok else 1)


if __name__ == '__main__':
    main()