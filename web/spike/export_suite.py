"""Cross-runtime export/resume checks; data below is synthetic test data."""
import contextlib
import io
import json
import time
import importlib.metadata
import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook
from apa import _apa_to_docx
from saved_matrix import rows_from_saved_matrix
from matrix_exports import _matrix_to_excel

ROWS = [dict(Title='Synthetic study Alpha', Authors='Alex Example; Bea Public', Year='2024', Journal='Test Journal', Volume='12', Issue='3', Pages='10-15', DOI='10.9999/synthetic.alpha', Source_file='alpha.pdf'), dict(Title='Synthetic study Beta', Authors='Casey Example', Year='2025', Journal='', Volume='', Issue='', Pages='', DOI='', Source_file='beta.pdf')]
FIELDS = list(ROWS[0])


def signatures():
    document = Document(io.BytesIO(_apa_to_docx(ROWS)))
    paragraphs = []
    for p in document.paragraphs:
        fmt = p.paragraph_format
        paragraphs.append({'text': p.text, 'runs': [{'text': r.text, 'italic': bool(r.italic), 'font': r.font.name, 'size': r.font.size.pt if r.font.size else None} for r in p.runs], 'indent': int(fmt.left_indent) if fmt.left_indent is not None else None, 'firstLine': int(fmt.first_line_indent) if fmt.first_line_indent is not None else None, 'spacing': str(fmt.line_spacing_rule)})
    frame = pd.DataFrame(ROWS)
    csv = frame.to_csv(index=False).encode('utf-8')
    xlsx = io.BytesIO(_matrix_to_excel(frame))
    workbook = load_workbook(io.BytesIO(xlsx.getvalue()))
    cells = [[{'value': c.value, 'type': c.data_type, 'bold': c.font.bold, 'format': c.number_format} for c in row] for row in workbook.active.iter_rows()]
    workbook.close()
    return {'docx': paragraphs, 'csv': rows_from_saved_matrix(csv, 'matrix.csv', FIELDS, set(), set()), 'xlsx': rows_from_saved_matrix(xlsx.getvalue(), 'matrix.xlsx', FIELDS, set(), set()), 'xlsxCells': cells}


class Capture:
    def __init__(self):
        self.tests = {}
    def pytest_runtest_logreport(self, report):
        if report.when == 'call' or (report.when in ('setup', 'teardown') and report.failed):
            self.tests[report.nodeid] = report.outcome
    def pytest_make_parametrize_id(self, config, val, argname):
        import hashlib
        return argname+'-'+hashlib.sha256(repr(val).encode('utf-8')).hexdigest()[:12]


def run_export_suite():
    start = time.perf_counter()
    capture = Capture()
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = int(pytest.main(['-q', '-p', 'no:cacheprovider', 'test_apa.py', 'test_saved_matrix.py', '-k', 'not test_real_downloaded_export_loads'], plugins=[capture]))
    return {'tests': capture.tests, 'exitCode': code, 'signatures': signatures(), 'elapsedSeconds': time.perf_counter()-start, 'stdout': out.getvalue(), 'stderr': err.getvalue(), 'excluded': ['test_saved_matrix.py::test_real_downloaded_export_loads (optional private Downloads fixture)'], 'versions': {name: importlib.metadata.version(name) for name in ('python-docx', 'openpyxl', 'pandas')}}


if __name__ == '__main__':
    import sys
    from pathlib import Path
    result = run_export_suite()
    destination = Path('web/spike/export-native.json')
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result['stdout'])
    print(json.dumps({'tests': len(result['tests']), 'versions': result['versions'], 'exitCode': result['exitCode'], 'excluded': result['excluded']}, indent=2))
    sys.exit(result['exitCode'])
