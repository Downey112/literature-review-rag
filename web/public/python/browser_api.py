"""Stateless JSON bridge to source-locked Python. No network/LLM calls.

pages: [1-based PDF page, text]. Ranked passages: {source,page,text}, where
page is ZERO-based as in the original Document metadata. Evidence is supplied
per call and reset in finally. Binary results are explicit base64 dictionaries.
This module supplies core operations, not an ingestion pipeline or complete app.
"""
import base64
import pandas as pd
import checks
import saved_matrix
from apa import _apa_to_docx
from app_helpers import (
    LOW_TEXT_CHARS_PER_PAGE,
    COMPARE_ASPECTS, COMPARE_PROMPT_MESSAGES, CONTEXT_PASSAGES, OFF_TOPIC_REPLY,
    OUTLINE_PROMPT_MESSAGES, RAG_PROMPT_MESSAGES, _compare_passages,
    _comparison_table, _diverse_docs, _evidence_for_docs, _evidence_rows,
    _paper_blocks, _source_names, _source_of, _summary_texts,
    answer_retrieval_only, clean_text, evidence_scope,
)
from browser_exports import (
    _chat_to_markdown, _comparison_to_excel, _markdown_to_docx,
    _matrix_to_bibtex, _paper_list, _paper_summaries,
)
from build_constants import CITATION_FIELDS, EXTRACTION_PROMPT, FIELDS
from build_helpers import (
    _parse_json_object, extract_fields_heuristic, looks_empty,
    normalise_doi, normalise_title, paper_text_with_pages, prepare_paper_text,
)
from citations import build_context, resolve_citations
from grounding import verify_answer, verify_extraction
from matrix_exports import _matrix_to_excel


class Document:
    """Only the two attributes read by unchanged upstream helpers."""
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = dict(metadata or {})


class _ListRetriever:
    def __init__(self, passages):
        self._docs = _docs(passages)

    def invoke(self, question):
        return list(self._docs)


class _AspectRetriever:
    _SUFFIX = ' of the paper'

    def __init__(self, ranked_by_aspect):
        self._ranked = {str(a): _docs(p) for a, p in (ranked_by_aspect or {}).items()}

    def invoke(self, question):
        aspect = question[:-len(self._SUFFIX)] if question.endswith(self._SUFFIX) else question
        return list(self._ranked.get(aspect, []))


def _b64(data):
    return base64.b64encode(data).decode('ascii')


def _pages(payload):
    return [(int(page), str(text)) for page, text in (payload.get('pages') or [])]


def _docs(passages):
    return [Document(p.get('text') or '', {'source': p.get('source') or 'unknown',
                                          'page': p.get('page')}) for p in (passages or [])]


def _df(rows):
    return pd.DataFrame([dict(r) for r in (rows or [])])


def _source_to_no(df):
    return {str(source): number for number, source in enumerate(
        df.get('Source_file', pd.Series(dtype=str)), start=1)}


def _passages_from_docs(docs, source_to_no):
    passages = []
    for doc in docs:
        source = _source_of(doc)
        raw_page = doc.metadata.get('page')
        try:
            page = int(raw_page) + 1 if raw_page is not None else None
        except (TypeError, ValueError):
            page = None
        passages.append({'source': source, 'page': page,
                         'paper_no': source_to_no.get(source), 'text': doc.page_content})
    return passages


def op_ingest_pages(payload):
    """One raw entry per page. Supply zero-based ocr_pages only after opted-in OCR ran."""
    raw = payload.get('raw_pages')
    if not isinstance(raw, list) or any(x is not None and not isinstance(x, str) for x in raw):
        raise ValueError('raw_pages must contain strings or null')
    n = len(raw)
    limit = LOW_TEXT_CHARS_PER_PAGE
    texts = []
    for x in raw:
        cleaned = clean_text(x or '')
        texts.append(cleaned if cleaned.strip() else '')

    def joined():
        return '\n\n'.join(t for t in texts if t.strip()).strip()

    full = joined()
    low = len(full) / max(n, 1) < limit
    if 'ocr_pages' in payload:
        ocr = payload['ocr_pages']
        if not isinstance(ocr, list):
            raise ValueError('ocr_pages must be a list')
        for item in ocr:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError('Expected [index, text]')
            i, text = item
            if type(i) is not int or not 0 <= i < n or not isinstance(text, str):
                raise ValueError('Invalid OCR index or text')
            if low and len(texts[i]) < limit:
                cleaned = clean_text(text)
                if cleaned.strip():
                    texts[i] = cleaned
        if low:
            full = joined()
            low = False
    return {'pages': [[i, t] for i, t in enumerate(texts, 1) if t.strip()],
            'page_count': n, 'full_text': full, 'low_text': low,
            'reason': None if full else 'no_text'}


def op_extraction_prompt(payload):
    pages = _pages(payload)
    return {'prompt': EXTRACTION_PROMPT.format(paper_text=prepare_paper_text(paper_text_with_pages(pages))),
            'full_text': '\n\n'.join(text for _, text in pages).strip(), 'page_count': len(pages)}


def _fields_result(fields, evidence, removed):
    """Post-pop state of the original upload caller, before row creation."""
    return {'fields': fields, 'evidence': evidence, 'removed': removed,
            'looks_empty': looks_empty(fields),
            'row': {field: clean_text(str(fields.get(field) or '')) for field in FIELDS + CITATION_FIELDS}}


def op_verify_extraction(payload):
    raw = payload.get('raw')
    if isinstance(raw, str):
        raw = _parse_json_object(raw)
    if not isinstance(raw, dict):
        raise ValueError('raw must be an LLM reply object or its text')
    fields, evidence, removed = verify_extraction(raw, _pages(payload), payload.get('trusted'))
    fields['DOI'] = normalise_doi(fields.get('DOI', ''))
    return _fields_result(fields, evidence, removed)


def op_heuristic(payload):
    """no_key (default) matches full_text; llm_failed matches marked text.

    Future JS LLM caller must try at most twice on invalid replies before
    requesting llm_failed. No LLM/network client is implemented here.
    """
    pages = _pages(payload)
    mode = payload.get('mode', 'no_key')
    if mode == 'no_key':
        fields = extract_fields_heuristic('\n\n'.join(text for _, text in pages).strip())
    elif mode == 'llm_failed':
        fields = extract_fields_heuristic(paper_text_with_pages(pages), reason='LLM extraction failed')
    else:
        raise ValueError("mode must be 'no_key' or 'llm_failed'")
    evidence, removed = fields.pop('_evidence', {}), fields.pop('_removed', {})
    return _fields_result(fields, evidence, removed)


def op_prepare_chat(payload):
    df = _df(payload.get('rows'))
    docs = _diverse_docs(_docs(payload.get('passages')), CONTEXT_PASSAGES)
    passages = _passages_from_docs(docs, _source_to_no(df))
    context, id_map = build_context(passages)
    if not docs:
        context = ('(No PDF excerpts: these papers were loaded from a saved matrix, '
                   'so answer from the summaries.)')
    with evidence_scope(payload.get('evidence')):
        paper_list, summaries = _paper_list(df), _paper_summaries(df)
        summary_texts = _summary_texts(df)
    system = RAG_PROMPT_MESSAGES[0][1].format(papers=paper_list, summaries=summaries, context=context)
    return {'messages': [['system', system], ['human', str(payload.get('question') or '')]],
            'passages': passages, 'id_map': id_map,
            'label_texts': {f'E{i}': p['text'] for i, p in enumerate(passages, 1)},
            'summary_texts': summary_texts, 'paper_count': len(df),
            'sources': _source_names(docs), 'evidence': _evidence_for_docs(docs)}


def op_finish_chat(payload):
    answer = clean_text(payload.get('answer') or '')
    count = int(payload.get('paper_count') or 0)
    if OFF_TOPIC_REPLY in answer:
        return {'answer': OFF_TOPIC_REPLY, 'off_topic': True, 'uncited': 0,
                'removed_cites': 0, 'removed_unsupported': 0}
    labels = dict(payload.get('label_texts') or {})
    labels.update(payload.get('summary_texts') or {})
    answer, unsupported = verify_answer(answer, labels, count)
    answer, uncited, removed = resolve_citations(answer, payload.get('id_map') or {}, count)
    return {'answer': answer, 'off_topic': False, 'uncited': uncited,
            'removed_cites': removed, 'removed_unsupported': unsupported}


def op_retrieval_only(payload):
    answer, docs = answer_retrieval_only(_ListRetriever(payload.get('passages')),
                                       str(payload.get('question') or ''))
    return {'answer': answer, 'sources': _source_names(docs), 'evidence': _evidence_for_docs(docs)}


def op_compare_prompt(payload):
    df = _df(payload.get('rows'))
    selected = [str(s) for s in payload.get('selected') or []]
    aspects = list(payload.get('aspects') or COMPARE_ASPECTS)
    docs = _compare_passages(_AspectRetriever(payload.get('ranked_by_aspect')), selected, aspects)
    passages = _passages_from_docs(docs, _source_to_no(df))
    context, id_map = build_context(passages)
    with evidence_scope(payload.get('evidence')):
        labels = _summary_texts(df, selected)
        blocks = _paper_blocks(df, selected, aspects)
    labels.update({f'E{i}': p['text'] for i, p in enumerate(passages, 1)})
    system = COMPARE_PROMPT_MESSAGES[0][1].format(aspects=', '.join(aspects), papers=blocks,
                                               passages=context or '(none found)')
    return {'messages': [['system', system], ['human', COMPARE_PROMPT_MESSAGES[1][1]]],
            'id_map': id_map, 'label_texts': labels, 'paper_count': len(df),
            'evidence': _evidence_for_docs(docs)}


def op_outline_prompt(payload):
    df = _df(payload.get('rows'))
    selected = [str(s) for s in payload.get('selected') or []]
    with evidence_scope(payload.get('evidence')):
        labels = _summary_texts(df, selected)
        blocks = _paper_blocks(df, selected, FIELDS[1:])
    return {'messages': [['system', OUTLINE_PROMPT_MESSAGES[0][1].format(papers=blocks)],
                         ['human', OUTLINE_PROMPT_MESSAGES[1][1]]],
            'label_texts': labels, 'paper_count': len(df)}


def op_finish_compare(payload):
    df = _df(payload.get('rows'))
    selected = [str(s) for s in payload.get('selected') or []]
    aspects = list(payload.get('aspects') or COMPARE_ASPECTS)
    count = int(payload.get('paper_count') or len(df))
    notes, unsupported = verify_answer(clean_text(payload.get('answer') or ''),
                                       payload.get('label_texts') or {}, count)
    notes, _, _ = resolve_citations(notes, payload.get('id_map') or {}, count)
    return {'markdown': _comparison_table(df, selected, aspects) + '\n\n' + notes,
            'removed_unsupported': unsupported, 'papers': selected}


def op_finish_outline(payload):
    count = int(payload.get('paper_count') or 0)
    outline, unsupported = verify_answer(clean_text(payload.get('answer') or ''),
                                         payload.get('label_texts') or {}, count)
    outline, _, _ = resolve_citations(outline, {}, count)
    return {'markdown': outline, 'removed_unsupported': unsupported}


def op_export_csv(payload):
    return {'filename': 'literature_matrix.csv',
            'csv_b64': _b64(_df(payload.get('rows')).to_csv(index=False).encode('utf-8'))}


def op_export_matrix_xlsx(payload):
    df = _df(payload.get('rows'))
    with evidence_scope(payload.get('evidence')):
        data = _matrix_to_excel(df, evidence=_evidence_rows(df))
    return {'filename': 'literature_matrix.xlsx', 'xlsx_b64': _b64(data)}


def op_export_bibtex(payload):
    return {'filename': 'literature_matrix.bib',
            'bib_b64': _b64(_matrix_to_bibtex(_df(payload.get('rows'))).encode('utf-8'))}


def op_export_apa_docx(payload):
    return {'filename': 'apa7_references.docx',
            'docx_b64': _b64(_apa_to_docx([dict(r) for r in payload.get('rows') or []]))}


def op_export_chat_docx(payload):
    data = _markdown_to_docx(_chat_to_markdown(list(payload.get('messages') or []),
                                              _paper_list(_df(payload.get('rows')))), title='Paper Q&A notes')
    return {'filename': 'paper_chat.docx', 'docx_b64': _b64(data)}


def op_export_compare_docx(payload):
    return {'filename': 'paper_comparison.docx',
            'docx_b64': _b64(_markdown_to_docx(str(payload.get('markdown') or ''), title='paper_comparison'))}


def op_export_compare_xlsx(payload):
    data = _comparison_to_excel(str(payload.get('markdown') or ''))
    return {'filename': 'paper_comparison.xlsx' if data else None, 'xlsx_b64': _b64(data) if data else None}


def op_export_outline_docx(payload):
    return {'filename': 'review_outline.docx',
            'docx_b64': _b64(_markdown_to_docx(str(payload.get('markdown') or ''), title='review_outline'))}


def op_resume_matrix(payload):
    try:
        data = base64.b64decode(payload.get('data_b64') or '', validate=True)
    except Exception as exc:
        raise ValueError('data_b64 is not valid base64') from exc
    rows, messages = saved_matrix.rows_from_saved_matrix(
        data, str(payload.get('filename') or ''), list(FIELDS) + list(CITATION_FIELDS),
        existing_sources={str(s) for s in payload.get('existing_sources') or []},
        existing_titles={str(t) for t in payload.get('existing_titles') or []})
    return {'rows': rows, 'messages': messages}


def op_check_flags(payload):
    return {'flags': [{'no': n, 'inferred': [f for f in ('Limitations', 'Research Gap')
                        if checks.has_inference(row.get(f))],
                       'result_flags': checks.result_flags(row.get('Results'))}
                      for n, row in enumerate(payload.get('rows') or [], 1)]}


HANDLERS = {name[3:]: value for name, value in list(globals().items())
            if name.startswith('op_') and callable(value)}


def dispatch(op, payload=None):
    if not isinstance(op, str) or op not in HANDLERS:
        raise ValueError(f'Unknown operation: {op!r}')
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError('payload must be a JSON object')
    return HANDLERS[op](payload)
