"""Cross-runtime bridge checks. All paper/LLM text here is synthetic test data."""
import ast
import base64
import io
import json
from datetime import date
from unittest.mock import patch
from pathlib import PureWindowsPath
from types import SimpleNamespace
import re
import ftfy
import pandas as pd
from docx import Document
from openpyxl import load_workbook
import browser_api as api
import app_helpers as helpers
import browser_exports as exports
import build_helpers as build
from apa import _known_value, _split_authors, _apa_to_docx
import grounding
import citations
import saved_matrix
import checks
import importlib.metadata
import os

CANONICAL_VERSIONS = {'pandas': '2.3.3', 'openpyxl': '3.1.5', 'python-docx': '1.2.0', 'ftfy': '6.3.1'}

PAGES = [[1, 'Synthetic experimental study of model evaluation\n2024\nWe propose a new model for synthetic sequence prediction. Accuracy reached 95.1 percent on the test set.'],
         [2, 'The study used only two datasets. Future work should test other domains.']]
RAW = {'Title': 'Synthetic experimental study of model evaluation', 'Year': '2024',
       'Methodology': [{'claim': 'We propose a new model for synthetic sequence prediction.', 'quote': 'We propose a new model for synthetic sequence prediction.', 'page': 1},
                       {'claim': 'Future work should test other domains.', 'quote': 'Future work should test other domains.', 'page': 2}],
       'Results': [{'claim': 'Accuracy reached 95.1 percent on the test set.',
                    'quote': 'Accuracy reached 95.1 percent on the test set.', 'page': 1}]}
ROWS = [{'No.': 1, 'Title': 'Synthetic experimental study of model evaluation',
         'Authors': 'Alex Example; Bea Public', 'Year': '2024', 'Journal': 'Test Journal',
         'Volume': '12', 'Issue': '3', 'Pages': '10-15', 'DOI': '10.9999/synthetic.alpha',
         'Methodology': 'We propose a new model (p. 1). Future work should test other domains (p. 2).',
         'Results': 'Accuracy reached 95.1 percent on the test set (p. 1).',
         'Limitations': 'The study used only two datasets (p. 2).', 'Research Gap': '[Inferred] Check other domains.',
         'Source_file': 'alpha.pdf'},
        {'No.': 2, 'Title': 'Synthetic study_Beta', 'Authors': 'Casey Example', 'Year': '2025',
         'Journal': '', 'Volume': '', 'Issue': '', 'Pages': '', 'DOI': '', 'Source_file': 'beta.pdf'}]
EVIDENCE = {'alpha.pdf': {'Results': [{'claim': 'Accuracy reached 95.1 percent on the test set.',
                                     'quote': 'Unique evidence quote for call-scope testing.', 'page': 1}]}}
PASSAGES = ([{'source': 'alpha.pdf', 'page': i, 'text': 'Accuracy reached 95.1 percent on the test set. ' + str(i)} for i in range(6)]
            + [{'source': 'beta.pdf', 'page': i, 'text': 'Synthetic beta passage ' + str(i)} for i in range(4)]
            + [{'source': 'gamma.pdf', 'page': None, 'text': 'Synthetic gamma passage'}])
MARKDOWN = '| Aspect | Alpha |\n|---|---|\n| Results | =1+1 |\n\n#### Similarities\n- **Synthetic** note.'
MESSAGES = [{'role': 'user', 'content': 'What results?'}, {'role': 'assistant', 'content': 'Synthetic answer.',
             'evidence': [{'source': 'alpha.pdf', 'page': 1}], 'sources': ['alpha.pdf']}]


def docx_signature(data):
    doc = Document(io.BytesIO(data))
    def paragraph(p):
        fmt = p.paragraph_format
        return [p.text, p.style.name,
                [[r.text, bool(r.bold), bool(r.italic), r.font.name, r.font.size.pt if r.font.size else None] for r in p.runs],
                int(fmt.left_indent) if fmt.left_indent is not None else None,
                int(fmt.first_line_indent) if fmt.first_line_indent is not None else None]
    return {'paragraphs': [paragraph(p) for p in doc.paragraphs],
            'tables': [[[[paragraph(p) for p in c.paragraphs] for c in row.cells] for row in t.rows] for t in doc.tables]}


def xlsx_signature(data):
    wb = load_workbook(io.BytesIO(data))
    result = []
    for sheet in wb:
        def color(value):
            return [value.type, value.value] if value else None
        def border(side):
            return [side.style, color(side.color)] if side else None
        result.append({'name': sheet.title, 'freeze': sheet.freeze_panes,
                       'widths': {k: v.width for k, v in sheet.column_dimensions.items()},
                       'headers': [{'alignment': [c.alignment.horizontal, c.alignment.vertical],
                                    'borders': [border(getattr(c.border, side)) for side in ('left','right','top','bottom')],
                                    'bold': bool(c.font.bold),
                                    'fill': [c.fill.patternType, color(c.fill.fgColor), color(c.fill.bgColor)],
                                    'format': c.number_format} for c in sheet[1]],
                       'cells': [[[c.value, c.data_type, bool(c.font.bold), c.alignment.wrap_text,
                                   c.alignment.vertical, c.number_format] for c in row] for row in sheet.iter_rows()]})
    wb.close()
    return result


class Prompt:
    @staticmethod
    def from_messages(messages):
        return Prompt(messages)

    def __init__(self, messages):
        self.messages = messages

    def __or__(self, llm):
        prompt = self
        class Chain:
            def invoke(self, values):
                llm.messages = [[role, text.format(**values)] for role, text in prompt.messages]
                return SimpleNamespace(content=llm.answer)
        return Chain()


def oracle(source):
    # Only explicit original declarations are executed, no imports/main/UI.
    names = set(('FTFY_CONFIG clean_text CONTEXT_PASSAGES SUMMARY_FIELDS OFF_TOPIC_REPLY RAG_PROMPT '
                 '_source_of _diverse_docs answer_with_llm answer_retrieval_only _source_names _evidence_for_docs '
                 'COMPARE_ASPECTS MAX_COMPARE_PAPERS MAX_COMPARE_PASSAGES GROUNDING_RULES COMPARE_PROMPT OUTLINE_PROMPT '
                 '_paper_blocks _summary_texts _comparison_table _compare_passages _evidence_rows '
                 '_paper_list _paper_summaries _chat_to_markdown EXCEL_WIDTHS _literal_cells _matrix_to_excel '
                 '_split_table_row _plain_cell _markdown_table_parts _comparison_to_excel _markdown_to_docx '
                 'BIBTEX_ESCAPES _ascii_letters _bibtex_key _matrix_to_bibtex').split())
    env = dict(re=re, pd=pd, ftfy=ftfy, date=date, PureWindowsPath=PureWindowsPath,
               st=SimpleNamespace(session_state={'matrix_evidence': EVIDENCE}),
               _known_value=_known_value, _split_authors=_split_authors, io=io,
               normalise_doi=build.normalise_doi, ChatPromptTemplate=Prompt,
               grounding=grounding, citations=citations, make_llm=lambda cfg: cfg)
    selected = []
    for node in ast.parse(source).body:
        identifiers = [node.name] if isinstance(node, ast.FunctionDef) else []
        if isinstance(node, ast.Assign):
            identifiers = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if set(identifiers) & names:
            selected.append(node)
            names -= set(identifiers)
    assert not names, sorted(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<original-oracle>', 'exec'), env)
    return env


def build_oracle(source_text):
    names = set(('FIELDS CITATION_FIELDS EXTRACTION_PROMPT CHUNK_SIZE CHUNK_OVERLAP HEAD_CHARS TAIL_CHARS '
                 'OMITTED_MARKER MIDDLE_CHARS MIDDLE_WINDOW PAGE_MARKER PAGE_MARKER_RE PAGE_CITATION_RE '
                 'LIMITATION_WORDS REFERENCES_HEADING paper_text_with_pages _carry_page_marker prepare_paper_text '
                 'looks_empty normalise_title normalise_doi _parse_json_object strip_bad_pages extract_fields_llm '
                 'extract_fields_heuristic').split())
    nodes = []
    for node in ast.parse(source_text).body:
        ids = [node.name] if isinstance(node, ast.FunctionDef) else []
        if isinstance(node, ast.Assign):
            ids = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if set(ids) & names:
            nodes.append(node)
            names -= set(ids)
    assert not names, sorted(names)
    env = dict(json=json, re=re, NOT_STATED=grounding.NOT_STATED, verify_extraction=grounding.verify_extraction)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<original-build-oracle>', 'exec'), env)
    return env


class FrozenDate(date):
    """Keep chat exports comparable to the original fixture on any calendar day."""
    @classmethod
    def today(cls):
        return cls(2026, 12, 16)


@patch.object(exports, 'date', FrozenDate)
def run_suite(source_text, build_source_text):
    env = oracle(source_text)
    env['date'] = FrozenDate
    original_build = build_oracle(build_source_text)
    tests, signatures, exercised = {}, {}, set()
    frame = pd.DataFrame(ROWS)
    def dispatch(op, payload=None):
        exercised.add(op)
        return api.dispatch(op, payload)
    def check(name, fn):
        try:
            fn()
            tests[name] = 'passed'
        except Exception as exc:
            import traceback
            tests[name] = {'error': type(exc).__name__ + ': ' + str(exc), 'trace': traceback.format_exc(limit=3)}

    def ingest():
        def run(raw, **extra):
            return dispatch('ingest_pages', dict(raw_pages=raw, **extra))
        assert run([]) == dict(pages=[], page_count=0, full_text='', low_text=True, reason='no_text')
        assert run([None,'  '], ocr_pages=[]) == dict(pages=[], page_count=2, full_text='', low_text=False, reason='no_text')
        assert run([None,'abc']) == dict(pages=[[2,'abc']], page_count=2, full_text='abc', low_text=True, reason=None)
        enough = 'A' * 400
        assert not run([enough])['low_text'] and run([enough[:-1]])['low_text']
        assert run([enough,''])['low_text']
        merged = run([enough,'keep',None], ocr_pages=[[2,'scan'],[0,'ignored'],[1,' ']])
        assert merged == dict(pages=[[1,enough],[2,'keep'],[3,'scan']], page_count=3,
                              full_text=enough+'\n\nkeep\n\nscan', low_text=False, reason=None)
        assert run(['a'], ocr_pages=[[0,'better']])['pages'] == [[1,'better']]
        assert run(['A'*800,''], ocr_pages=[[1,'ignored']])['pages'] == [[1,'A'*800]]
        for invalid in (-1, True, 1):
            try:
                run([''], ocr_pages=[[invalid,'bad']])
            except ValueError:
                continue
            raise AssertionError('accepted invalid OCR index')
        signatures['ingest'] = merged
    check('page cleaning and OCR merge', ingest)

    def extraction():
        prompt = dispatch('extraction_prompt', {'pages': PAGES})
        assert prompt['prompt'] == api.EXTRACTION_PROMPT.format(paper_text=build.prepare_paper_text(build.paper_text_with_pages(PAGES)))
        result = dispatch('verify_extraction', {'raw': RAW, 'pages': PAGES})
        fields, ev, removed = grounding.verify_extraction(RAW, PAGES)
        assert result['fields']['Methodology'] == fields['Methodology']
        assert '(p. 1)' in fields['Methodology'] and '(p. 2)' in fields['Methodology']
        assert result['evidence'] == ev and result['removed'] == removed
        trusted_metadata = {'Journal': 'Trusted Journal', 'Pages': '9-9'}
        trusted = dispatch('verify_extraction', {'raw': json.dumps(RAW), 'pages': PAGES, 'trusted': trusted_metadata})
        expected, ev, removed = original_build['verify_extraction'](RAW, PAGES, trusted_metadata)
        expected['DOI'] = original_build['normalise_doi'](expected.get('DOI', ''))
        assert trusted['fields'] == expected and trusted['evidence'] == ev and trusted['removed'] == removed
        heuristic = original_build['extract_fields_heuristic'](prompt['full_text'])
        heuristic.pop('_evidence', None)
        heuristic.pop('_removed', None)
        assert dispatch('heuristic', {'pages': PAGES, 'mode': 'no_key'})['fields'] == heuristic
        signatures['extraction'] = result
    check('extraction and multi-claim evidence', extraction)

    def failure_fallback():
        class BadLLM:
            calls = 0
            def invoke(self, prompt):
                self.calls += 1
                return SimpleNamespace(content='not valid JSON {{{')
        llm = BadLLM()
        fields = original_build['extract_fields_llm'](llm, original_build['paper_text_with_pages'](PAGES), page_texts=PAGES)
        assert llm.calls == 2
        evidence, removed = fields.pop('_evidence', {}), fields.pop('_removed', {})
        expected = {'fields': fields, 'evidence': evidence, 'removed': removed,
                    'looks_empty': original_build['looks_empty'](fields),
                    'row': {f: env['clean_text'](str(fields.get(f) or '')) for f in api.FIELDS + api.CITATION_FIELDS}}
        output = dispatch('heuristic', {'pages': PAGES, 'mode': 'llm_failed'})
        assert output == expected
        for raw in ('not json', '[]'):
            try:
                dispatch('verify_extraction', {'raw': raw, 'pages': PAGES})
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError('Malformed extraction accepted')
        signatures['extraction_failure'] = output
    check('original two malformed attempts and failure fallback', failure_fallback)

    def chat():
        docs = api._docs(PASSAGES)
        class Retriever:
            def invoke(self, question):
                return docs
        for passages in (PASSAGES, []):
            prepared = dispatch('prepare_chat', {'rows': ROWS, 'evidence': EVIDENCE, 'passages': passages, 'question': 'Results?'})
            llm = SimpleNamespace(answer='Accuracy reached 95.1 percent on the test set [E1]. Unicorns fly across the ocean [E1].')
            original = env['answer_with_llm'](llm, Retriever() if passages else None, 'Results?',
                env['_paper_list'](frame), env['_paper_summaries'](frame), api._source_to_no(frame), len(frame), env['_summary_texts'](frame))
            assert prepared['messages'] == llm.messages
            assert prepared['summary_texts'] == env['_summary_texts'](frame)
            finished = dispatch('finish_chat', {**prepared, 'answer': llm.answer})
            assert (finished['answer'], finished['uncited'], finished['removed_cites'], finished['removed_unsupported']) == (original[0], *original[2:])
            assert 'Unicorns' not in finished['answer']
            signatures['chat_with_pdf' if passages else 'chat_saved_only'] = [prepared, finished]
        output = dispatch('retrieval_only', {'passages': PASSAGES, 'question': 'Results?'})
        expected, picked = env['answer_retrieval_only'](Retriever(), 'Results?')
        assert output['answer'] == expected and output['evidence'] == env['_evidence_for_docs'](picked)
        off = dispatch('finish_chat', {'answer': helpers.OFF_TOPIC_REPLY})
        assert off['off_topic'] and off['removed_unsupported'] == 0
        prepared = dispatch('prepare_chat', {'rows': ROWS, 'evidence': EVIDENCE, 'passages': PASSAGES})
        assert prepared['passages'][0]['page'] == 1 and len(prepared['passages']) == 8
    check('original chat orchestration and exact prompts', chat)

    def compare_outline():
        selected, aspects = ['alpha.pdf'], ['Methodology', 'Results']
        ranked = {a: PASSAGES for a in aspects}
        prepared = dispatch('compare_prompt', {'rows': ROWS, 'evidence': EVIDENCE, 'selected': selected,
                                                'aspects': aspects, 'ranked_by_aspect': ranked})
        docs = env['_compare_passages'](api._AspectRetriever(ranked), selected, aspects)
        passages = api._passages_from_docs(docs, api._source_to_no(frame))
        context, id_map = citations.build_context(passages)
        expected = env['COMPARE_PROMPT'].messages[0][1].format(aspects=', '.join(aspects),
                    papers=env['_paper_blocks'](frame, selected, aspects), passages=context or '(none found)')
        assert prepared['messages'][0][1] == expected and prepared['id_map'] == id_map
        assert prepared['messages'][1] == ['human', env['COMPARE_PROMPT'].messages[1][1]]
        assert all(not p['source'].startswith('beta') for p in passages)
        assert len(passages) == 4
        answer = 'Accuracy reached 95.1 percent on the test set [S1].'
        finished = dispatch('finish_compare', {**prepared, 'rows': ROWS, 'selected': selected, 'aspects': aspects, 'answer': answer})
        verified, dropped = grounding.verify_answer(helpers.clean_text(answer), prepared['label_texts'], len(frame))
        verified, _, _ = citations.resolve_citations(verified, id_map, len(frame))
        assert finished['markdown'] == env['_comparison_table'](frame, selected, aspects) + '\n\n' + verified
        outline = dispatch('outline_prompt', {'rows': ROWS, 'evidence': EVIDENCE, 'selected': selected})
        assert outline['messages'][0][1] == env['OUTLINE_PROMPT'].messages[0][1].format(papers=env['_paper_blocks'](frame, selected, api.FIELDS[1:]))
        assert outline['messages'][1] == ['human', env['OUTLINE_PROMPT'].messages[1][1]]
        result = dispatch('finish_outline', {**outline, 'answer': answer})
        verified, _ = grounding.verify_answer(answer, outline['label_texts'], len(frame))
        verified, _, _ = citations.resolve_citations(verified, {}, len(frame))
        assert result['markdown'] == verified
        signatures['compare_outline'] = [prepared, finished, outline, result]
    check('compare and outline exact prompts and filtering', compare_outline)

    def exports_resume():
        expected = {
          'export_matrix_xlsx': ('xlsx_b64', xlsx_signature, env['_matrix_to_excel'](frame, env['_evidence_rows'](frame))),
          'export_apa_docx': ('docx_b64', docx_signature, _apa_to_docx(ROWS)),
          'export_chat_docx': ('docx_b64', docx_signature, env['_markdown_to_docx'](env['_chat_to_markdown'](MESSAGES, env['_paper_list'](frame)), title='Paper Q&A notes')),
          'export_compare_docx': ('docx_b64', docx_signature, env['_markdown_to_docx'](MARKDOWN, title='paper_comparison')),
          'export_compare_xlsx': ('xlsx_b64', xlsx_signature, env['_comparison_to_excel'](MARKDOWN)),
          'export_outline_docx': ('docx_b64', docx_signature, env['_markdown_to_docx'](MARKDOWN, title='review_outline'))}
        for op, (key, canonical, data) in expected.items():
            result = dispatch(op, {'rows': ROWS, 'evidence': EVIDENCE, 'messages': MESSAGES, 'markdown': MARKDOWN})
            actual = base64.b64decode(result[key], validate=True)
            assert canonical(actual) == canonical(data), op
            signatures[op] = canonical(actual)
        for op, key, data in [('export_csv','csv_b64',frame.to_csv(index=False)),
                               ('export_bibtex','bib_b64',env['_matrix_to_bibtex'](frame))]:
            output = dispatch(op, {'rows': ROWS})
            assert base64.b64decode(output[key]).decode('utf-8') == data
            if op == 'export_csv':
                if os.linesep == '\r\n':
                    assert data.count('\r\n') == len(ROWS) + 1
                else:
                    assert '\r' not in data
                signatures[op] = data.replace('\r\n', '\n')
                signatures['csv_eol'] = 'os.linesep (platform)'
            else:
                signatures[op] = data
        assert dispatch('export_compare_xlsx', {'markdown': 'no table'})['xlsx_b64'] is None
        for op, key, filename in [('export_csv','csv_b64','matrix.csv'), ('export_matrix_xlsx','xlsx_b64','matrix.xlsx')]:
            data = dispatch(op, {'rows': ROWS})[key]
            restored = dispatch('resume_matrix', {'data_b64': data, 'filename': filename, 'existing_titles': [ROWS[0]['Title']]})
            expected = saved_matrix.rows_from_saved_matrix(base64.b64decode(data), filename,
                api.FIELDS + api.CITATION_FIELDS, set(), {ROWS[0]['Title']})
            assert restored == {'rows': expected[0], 'messages': expected[1]}
            assert len(restored['rows']) == 1
            signatures['resume_'+filename] = restored
    check('complete export chain and CSV/XLSX resume', exports_resume)

    def guards():
        flags = dispatch('check_flags', {'rows': ROWS})['flags']
        assert flags[0]['inferred'] == ['Research Gap']
        assert flags[0]['result_flags'] == checks.result_flags(ROWS[0]['Results'])
        for op, payload in [('unknown', {}), ('export_csv', []), ('resume_matrix', {'data_b64': '!!!'})]:
            try:
                api.dispatch(op, payload)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid operation/payload accepted')
        for fail in (False, True):
            try:
                with helpers.evidence_scope(EVIDENCE):
                    assert helpers._summary_texts(frame) == env['_summary_texts'](frame)
                    if fail:
                        raise RuntimeError('synthetic failure')
            except RuntimeError:
                pass
            assert helpers._EVIDENCE.get() is None
        assert 'Unique evidence quote' not in helpers._summary_texts(frame)['S1']
        signatures['flags'] = flags
    check('guards and success/exception state isolation', guards)
    check('all operations covered', lambda: (_ for _ in ()).throw(AssertionError(sorted(set(api.HANDLERS)-exercised))) if set(api.HANDLERS)-exercised else None)
    # JSON canonical roundtrip catches numpy scalars, NaN and nonserializable data.
    return json.loads(json.dumps({'tests': tests, 'signatures': signatures,
                                 'versions': {name: importlib.metadata.version(name) for name in ('pandas','openpyxl','python-docx','ftfy')},
                                 'operations': sorted(exercised), 'success': all(v == 'passed' for v in tests.values())}, allow_nan=False))


if __name__ == '__main__':
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[2]
    result = run_suite((root / 'streamlit_app.py').read_text(encoding='utf-8'),
                       (root / 'build_matrix.py').read_text(encoding='utf-8'))
    # Only the canonical pinned run may rewrite the committed reference; other
    # versions (e.g. the project venv's pandas 3.x) change header styles.
    canonical = result['success'] and result['versions'] == CANONICAL_VERSIONS
    target = 'bridge-native.json' if canonical else 'bridge-native.local.json'
    (root / 'web/spike' / target).write_text(json.dumps(result, indent=2), encoding='utf-8')
    if not canonical:
        print(f'NOTE: non-canonical run {result["versions"]}; wrote {target}, reference untouched', file=sys.stderr)
    print(json.dumps({k:v for k,v in result.items() if k != 'signatures'}, indent=2))
    sys.exit(0 if result['success'] else 1)
