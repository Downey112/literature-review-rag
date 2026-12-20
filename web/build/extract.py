"""Generate source-locked browser modules without importing the application."""
import argparse
import ast
import builtins
import hashlib
import json
from pathlib import Path
import symtable
import sys

ROOT = Path(__file__).resolve().parents[2]
WHOLE = ('apa.py', 'saved_matrix.py', 'grounding.py', 'checks.py', 'citations.py')


def source_bytes(path):
    """Canonical source bytes, independent of Git checkout EOL settings."""
    return path.read_bytes().replace(b'\r\n', b'\n')


PROMPT_CALLS = {name: name + '_MESSAGES' for name in ('RAG_PROMPT', 'COMPARE_PROMPT', 'OUTLINE_PROMPT')}
MATRIX_EXPORTS = ('EXCEL_WIDTHS', '_literal_cells', '_matrix_to_excel')
BUILD_CONSTANTS = ('FIELDS', 'CITATION_FIELDS', 'EXTRACTION_PROMPT')
BUILD_HELPERS = (
    'CHUNK_SIZE', 'CHUNK_OVERLAP', 'HEAD_CHARS', 'TAIL_CHARS', 'OMITTED_MARKER',
    'MIDDLE_CHARS', 'MIDDLE_WINDOW', 'PAGE_MARKER', 'PAGE_MARKER_RE',
    'PAGE_CITATION_RE', 'LIMITATION_WORDS', 'REFERENCES_HEADING',
    'paper_text_with_pages', '_carry_page_marker', 'prepare_paper_text',
    'looks_empty', 'normalise_title', 'normalise_doi', '_parse_json_object',
    'strip_bad_pages', 'extract_fields_llm', 'extract_fields_heuristic',
)
BROWSER_EXPORTS = (
    '_split_table_row', '_plain_cell', '_markdown_table_parts', '_comparison_to_excel',
    '_markdown_to_docx', '_paper_list', '_chat_to_markdown', '_paper_summaries',
    'BIBTEX_ESCAPES', '_ascii_letters', '_bibtex_key', '_matrix_to_bibtex',
)
APP_HELPERS = (
    'LOW_TEXT_CHARS_PER_PAGE',
    'RETRIEVE_K', 'CONTEXT_PASSAGES', 'SUMMARY_FIELDS', 'SUGGESTED_QUESTIONS',
    'OFF_TOPIC_REPLY', 'FTFY_CONFIG', 'clean_text', 'RAG_PROMPT', '_source_of',
    '_diverse_docs', '_source_names', '_evidence_for_docs', 'answer_retrieval_only',
    'COMPARE_ASPECTS', 'MAX_COMPARE_PAPERS', 'MAX_COMPARE_PASSAGES', 'GROUNDING_RULES',
    'COMPARE_PROMPT', 'OUTLINE_PROMPT', '_paper_blocks', '_summary_texts',
    '_comparison_table', '_compare_passages', '_evidence_rows',
)
SELECTIONS = {'streamlit_app.py': MATRIX_EXPORTS + BROWSER_EXPORTS + APP_HELPERS,
              'build_matrix.py': BUILD_CONSTANTS + BUILD_HELPERS}
APP_PREAMBLE = '''import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import PureWindowsPath
import ftfy
import pandas as pd
from apa import _known_value

# Explicit, call-scoped adapter for the two unchanged evidence helpers.
# This is NOT Streamlit. ContextVar tokens reset even if a helper raises.
_EVIDENCE = ContextVar('matrix_evidence', default=None)

@contextmanager
def evidence_scope(evidence):
    token = _EVIDENCE.set(dict(evidence or {}))
    try:
        yield
    finally:
        _EVIDENCE.reset(token)

class _EvidenceAdapter:
    @property
    def session_state(self):
        return {'matrix_evidence': _EVIDENCE.get() or {}}

st = _EvidenceAdapter()

'''
MODULES = (
    ('matrix_exports.py', 'streamlit_app.py', MATRIX_EXPORTS, 'import io\nimport pandas as pd\n\n'),
    ('build_constants.py', 'build_matrix.py', BUILD_CONSTANTS, ''),
    ('build_helpers.py', 'build_matrix.py', BUILD_HELPERS,
     'import json\nimport re\nfrom build_constants import EXTRACTION_PROMPT\nfrom grounding import NOT_STATED, verify_extraction\n\n'),
    ('app_helpers.py', 'streamlit_app.py', APP_HELPERS, APP_PREAMBLE),
    ('browser_exports.py', 'streamlit_app.py', BROWSER_EXPORTS,
     'import io\nimport re\nfrom datetime import date\nimport pandas as pd\nfrom apa import _known_value, _split_authors\nfrom app_helpers import SUMMARY_FIELDS\nfrom build_helpers import normalise_doi\nfrom matrix_exports import _literal_cells\n\n'),
)


def prompt_text(node, source, filename, name):
    call = node.value
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == 'from_messages' and isinstance(call.func.value, ast.Name)
            and call.func.value.id == 'ChatPromptTemplate'
            and len(call.args) == 1 and not call.keywords):
        raise RuntimeError(f'{filename}:{name}: unexpected prompt construction')
    argument = ast.get_source_segment(source, call.args[0])
    if argument is None:
        raise RuntimeError(f'{filename}:{name}: missing prompt argument')
    return PROMPT_CALLS[name] + ' = ' + argument.replace('\r\n', '\n').strip()


def collect():
    components, selected = {}, {}
    for name in WHOLE:
        components[name] = hashlib.sha256(source_bytes(ROOT / name)).hexdigest()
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
                original = segment.replace('\r\n', '\n').strip()
                # Lock the ORIGINAL declaration, including the prompt call wrapper.
                components[f'{filename}::{name}'] = hashlib.sha256(original.encode()).hexdigest()
                found[name] = prompt_text(node, source, filename, name) if name in PROMPT_CALLS else original
        if set(found) != set(names):
            raise RuntimeError(f'Missing names: {filename}: {set(names)-set(found)}')
        selected[filename] = found
    return components, selected


def verify_globals(text, name):
    scope = symtable.symtable(text, name, 'exec')
    allowed = set(dir(builtins)) | {
        s.get_name() for s in scope.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    unresolved = set()

    def walk(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in allowed:
                unresolved.add(symbol.get_name())
        for child in table.get_children():
            walk(child)

    walk(scope)
    if unresolved:
        raise RuntimeError(f'{name}: unresolved globals: {sorted(unresolved)}')


def build(initialize=False, check=False):
    components, selected = collect()
    lock = ROOT / 'web/build/manifest.json'
    if not initialize and (not lock.exists() or
            json.loads(lock.read_text(encoding='utf-8')).get('components') != components):
        raise RuntimeError('Upstream source lock changed; review drift before explicit --init')
    # Validate ALL generated modules before creating output or changing the lock.
    generated = {}
    for target, filename, names, preamble in MODULES:
        text = preamble + '\n\n'.join(selected[filename][name] for name in names) + '\n'
        compile(text, target, 'exec')
        verify_globals(text, target)
        generated[target] = text
    expected = {name: source_bytes(ROOT / name) for name in WHOLE}
    expected.update({target: text.encode('utf-8') for target, text in generated.items()})
    output = ROOT / 'web/public/python'
    if check:
        drift = [name for name, data in expected.items()
                 if not (output / name).is_file() or (output / name).read_bytes() != data]
        if drift:
            raise RuntimeError(f'Generated output drift: {drift}')
        print(f'PASS: {len(expected)} generated modules match locked upstream bytes')
        return
    if initialize:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({'components': components}, indent=2)+'\n', encoding='utf-8')
    output.mkdir(parents=True, exist_ok=True)
    for target, data in expected.items():
        (output / target).write_bytes(data)
    print(f'PASS: {len(components)} upstream components verified; {len(WHOLE)+len(generated)} browser modules generated')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--init', action='store_true')
    mode.add_argument('--check', action='store_true')
    try:
        args = parser.parse_args()
        build(args.init, args.check)
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        raise SystemExit(1)
