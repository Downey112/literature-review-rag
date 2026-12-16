"""Copy locked upstream Python logic into browser assets, without importing Streamlit."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
WHOLE = ('apa.py', 'saved_matrix.py', 'grounding.py', 'checks.py', 'citations.py')
SELECTIONS = {'streamlit_app.py': ('EXCEL_WIDTHS', '_literal_cells', '_matrix_to_excel'),
              'build_matrix.py': ('FIELDS', 'CITATION_FIELDS', 'EXTRACTION_PROMPT')}


def collect():
    components, selected = {}, {}
    for name in WHOLE:
        components[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for filename, names in SELECTIONS.items():
        source = (ROOT / filename).read_text(encoding='utf-8')
        found = {}
        for node in ast.parse(source).body:
            identifiers = [node.name] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
            if isinstance(node, ast.Assign):
                identifiers = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                identifiers = [node.target.id]
            for name in identifiers:
                if name not in names:
                    continue
                if name in found:
                    raise RuntimeError(f'Duplicate {filename}:{name}')
                if getattr(node, 'decorator_list', []):
                    raise RuntimeError(f'Decorated function requires explicit handling: {name}')
                segment = ast.get_source_segment(source, node)
                if segment is None:
                    raise RuntimeError(f'No source segment for {filename}:{name}')
                text = segment.replace('\r\n', '\n').strip()
                found[name] = text
                components[f'{filename}::{name}'] = hashlib.sha256(text.encode()).hexdigest()
        if set(found) != set(names):
            raise RuntimeError(f'Missing names: {filename}: {set(names)-set(found)}')
        selected[filename] = found
    return components, selected


def build(initialize=False):
    components, selected = collect()
    lock = ROOT / 'web/build/manifest.json'
    if initialize:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({'components': components}, indent=2)+'\n', encoding='utf-8')
    elif not lock.exists() or json.loads(lock.read_text(encoding='utf-8')).get('components') != components:
        raise RuntimeError('Upstream source lock changed; review drift before explicit --init')
    output = ROOT / 'web/public/python'
    output.mkdir(parents=True, exist_ok=True)
    for filename in WHOLE:
        (output / filename).write_bytes((ROOT / filename).read_bytes())
    for filename, target, preamble in [('streamlit_app.py', 'matrix_exports.py', 'import io\nimport pandas as pd\n\n'), ('build_matrix.py', 'build_constants.py', '')]:
        text = preamble+'\n\n'.join(selected[filename][name] for name in SELECTIONS[filename])+'\n'
        compile(text, target, 'exec')
        (output / target).write_text(text, encoding='utf-8')
    print(f'PASS: {len(components)} upstream components verified; 7 browser modules generated')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--init', action='store_true')
    try:
        build(parser.parse_args().init)
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        raise SystemExit(1)
