/* Literature Review Matrix: browser UI. No network calls except same-origin assets.
 * PDFs are read with self-hosted PDF.js; every matrix sentence is picked by word
 * rules below and then proven word for word on its page by the source-locked
 * grounding.verify_extraction (via python-client.js). Nothing is sent anywhere. */
'use strict';
(() => {
  const FIELDS = ['Title', 'Authors', 'Year', 'Journal', 'Methodology', 'Results', 'Limitations', 'Research Gap'];
  const CITATION = ['Volume', 'Issue', 'Pages', 'DOI'];
  const COLUMNS = [...FIELDS, ...CITATION, 'Source_file'];
  const SUMMARY = ['Methodology', 'Results', 'Limitations', 'Research Gap'];
  const LIMITS = {
    batch: 10, bytes: 20 * 1024 * 1024, pages: 300, total: 30, savedBytes: 5 * 1024 * 1024,
    // Decoded PDF text and reading time are bounded so a hostile PDF cannot hang or exhaust the tab.
    pageChars: 100000, docChars: 2000000, pageMs: 20000, docMs: 180000,
  };
  const STORE_KEY = 'lr-matrix:v1';
  const NO_MATCH = 'unknown (no matching sentence found; check the paper)';
  const PER_FIELD = 3;
  const PDFJS_BASE = new URL('vendor/pdfjs/', document.baseURI).href;
  // OWASP CSV-injection starters (= + - @ tab CR) plus LF and full-width forms, also after
  // leading whitespace (spreadsheets may skip it). A leading apostrophe chain is escaped too,
  // so resuming a CSV can undo exactly one apostrophe and round-trip every value.
  const RISKY = String.raw`(?:[\t\r\n]|\s*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20])`;
  const FORMULA_START = new RegExp(`^'*${RISKY}`, 'u');
  const ESCAPED_FORMULA = new RegExp(`^'(?='*${RISKY})`, 'u');

  const $ = (id) => document.getElementById(id);
  // Maps keyed by file name have no prototype, so names like "__proto__" or "constructor" are plain keys.
  const dict = () => Object.create(null);
  const state = { rows: [], evidence: dict(), edited: dict(), busy: false };
  let readController = null;

  class UserError extends Error {}
  class Cancelled extends UserError {}

  /** Tests may only make the reading limits stricter, never looser. */
  function limit(name) {
    const override = window.__LR_TEST_LIMITS__;
    const value = override && typeof override === 'object' ? Number(override[name]) : NaN;
    return Number.isFinite(value) && value > 0 ? Math.min(LIMITS[name], value) : LIMITS[name];
  }

  /** Resolve with `promise`, or reject on timeout (UserError) or cancel (Cancelled). */
  function guard(promise, ms, signal, message) {
    return new Promise((resolve, reject) => {
      const onAbort = () => reject(new Cancelled('Cancelled.'));
      const timer = setTimeout(() => reject(new UserError(message)), Math.max(0, ms));
      const settle = () => {
        clearTimeout(timer);
        if (signal) signal.removeEventListener('abort', onAbort);
      };
      // `promise` always gets an owner, even when it loses the race: after a timeout or cancel the
      // caller tears PDF.js down, and the work's resulting rejection must land here, not go unhandled.
      Promise.resolve(promise).then(resolve, reject).finally(settle);
      if (!signal) return;
      if (signal.aborted) { settle(); onAbort(); } else signal.addEventListener('abort', onAbort, { once: true });
    });
  }

  /** PDF.js only marks a text stream closed (and drops chunks its worker still sends) when cancel gets an Error. */
  const stopReason = () => new Error('Text reading stopped.');

  // ---------- small helpers ----------
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('data-') || key.startsWith('aria-') || ['type', 'id', 'for', 'rows', 'name', 'title'].includes(key)) node.setAttribute(key, value === true ? '' : String(value));
      else node[key] = value;
    }
    for (const child of children) if (child !== null && child !== undefined) node.append(child);
    return node;
  }
  const str = (value) => (value === null || value === undefined ? '' : String(value));
  const isUnknown = (text) => { const t = str(text).trim(); return !t || /^unknown\b/i.test(t) || t === 'Not stated by the authors.'; };
  const normTitle = (text) => str(text).toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  const wordCount = (text) => (str(text).match(/[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*/gu) || []).length;

  function explain(error) {
    if (error instanceof UserError) return error.message;
    const message = str(error && error.message ? error.message : error);
    if (message === 'TIMEOUT') return 'The Python engine took longer than 2 minutes and was stopped. Reload the page and try again; on a slow connection the first start can take a while.';
    if (message === 'WORKER_LIMIT' || message.includes('INIT_LIMIT')) return 'The Python engine could not start after several tries. Reload the page to try again.';
    if (message === 'WORKER_ERROR') return 'The Python engine stopped unexpectedly (the browser may be low on memory). Reload the page and try fewer or smaller files.';
    if (/SHA-256 mismatch/.test(message)) return 'A downloaded engine file failed its integrity check, so it was not used. Reload the page; if this keeps happening the site files are damaged.';
    if (/HTTP 404/.test(message)) return 'A file this tool needs is missing from the site (HTTP 404), so the site was not fully built.';
    if (/HTTP \d+|Failed to fetch|NetworkError|Load failed/i.test(message)) return 'A file this tool needs could not be downloaded. Check your connection and reload the page.';
    return 'Something went wrong: ' + message.slice(0, 300);
  }

  function setStatus(text) { $('status').textContent = text; }
  function log(text, kind = 'info') {
    const item = el('li', { class: 'log-' + kind, text });
    $('log').append(item);
    while ($('log').children.length > 60) $('log').firstElementChild.remove();
  }
  function setBusy(busy) {
    state.busy = busy;
    document.body.dataset.busy = String(busy);
    // Saving controls are locked while work is pending so the stored copy cannot change mid-run.
    for (const id of ['choose-pdf', 'choose-saved', 'resume-local', 'discard-local', 'save-local', 'clear-local']) $(id).disabled = busy;
    $('drop-zone').classList.toggle('is-busy', busy);
    refreshControls();
  }
  function progress(value) {
    const bar = $('progress');
    if (value === null) { bar.hidden = true; bar.value = 0; return; }
    bar.hidden = false; bar.value = Math.max(0, Math.min(1, value));
  }

  // ---------- safe local storage (opt-in only) ----------
  const storage = {
    get() { try { return window.localStorage.getItem(STORE_KEY); } catch { return null; } },
    /** All or nothing: on any failure (quota, partial or mismatched write) the previous copy is put back. */
    set(value) {
      const previous = storage.get();
      try {
        window.localStorage.setItem(STORE_KEY, value);
        if (window.localStorage.getItem(STORE_KEY) !== value) throw new Error('STORE_MISMATCH');
      } catch (error) {
        try {
          if (previous === null) window.localStorage.removeItem(STORE_KEY);
          else window.localStorage.setItem(STORE_KEY, previous);
        } catch { /* storage blocked */ }
        throw error;
      }
    },
    remove() { try { window.localStorage.removeItem(STORE_KEY); } catch { /* storage blocked */ } },
  };

  function cleanRow(row) {
    const out = {};
    for (const column of COLUMNS) out[column] = str(row && row[column]).slice(0, 20000);
    return out;
  }
  function cleanEvidence(value) {
    const out = dict();
    if (!value || typeof value !== 'object') return out;
    for (const [source, fields] of Object.entries(value)) {
      if (!fields || typeof fields !== 'object') continue;
      const kept = dict();
      for (const field of SUMMARY) {
        const items = Object.hasOwn(fields, field) && Array.isArray(fields[field]) ? fields[field] : [];
        const good = items.filter((i) => i && typeof i.claim === 'string' && typeof i.quote === 'string' && Number.isInteger(i.page) && i.page > 0)
          .slice(0, 5).map((i) => ({ claim: i.claim, quote: i.quote, page: i.page }));
        if (good.length) kept[field] = good;
      }
      if (Object.keys(kept).length) out[source] = kept;
    }
    return out;
  }
  function readSaved() {
    const raw = storage.get();
    if (!raw) return null;
    try {
      const data = JSON.parse(raw);
      if (!data || data.v !== 1 || !Array.isArray(data.rows) || !data.rows.length) return null;
      const known = new Set();
      const rows = data.rows.slice(0, LIMITS.total).map(cleanRow)
        .filter((r) => r.Source_file && !known.has(r.Source_file) && known.add(r.Source_file));
      const edited = dict();
      const editedIn = data.edited && typeof data.edited === 'object' ? data.edited : {};
      for (const [source, fields] of Object.entries(editedIn)) {
        if (known.has(source) && Array.isArray(fields)) edited[source] = fields.filter((f) => COLUMNS.includes(f));
      }
      const evidence = dict();
      for (const [source, fields] of Object.entries(cleanEvidence(data.evidence))) if (known.has(source)) evidence[source] = fields;
      return rows.length ? { rows, evidence, edited, savedAt: str(data.savedAt) } : null;
    } catch { return null; }
  }
  function persist() {
    const toggle = $('save-local');
    if (!toggle.checked) return;
    if (!state.rows.length) {
      storage.remove();
      $('save-state').textContent = 'On. A copy will be kept once the matrix has papers.';
      return;
    }
    try {
      storage.set(JSON.stringify({ v: 1, savedAt: new Date().toISOString(), rows: state.rows, evidence: state.evidence, edited: state.edited }));
      $('save-state').textContent = `Saved in this browser at ${new Date().toLocaleTimeString()}.`;
    } catch {
      $('save-state').textContent = 'Could not save in this browser (storage is full or blocked). Export a CSV or Excel file instead.';
    }
  }

  // ---------- PDF reading ----------
  let pdfjs = null;
  async function loadPdfjs() {
    if (!pdfjs) {
      pdfjs = import(PDFJS_BASE + 'pdf.min.js').then((lib) => {
        lib.GlobalWorkerOptions.workerSrc = PDFJS_BASE + 'pdf.worker.min.js';
        return lib;
      });
      pdfjs.catch(() => { pdfjs = null; });
    }
    try { return await pdfjs; } catch (error) {
      throw new UserError('The PDF reader could not load (' + str(error && error.message).slice(0, 120) + '). Reload the page; if it keeps failing the site was not fully built.');
    }
  }

  const LAYOUT_ITEMS = 3000;
  /** Position and size of one PDF.js text item (transform = [a, b, c, d, x, y]). */
  function layoutItem(item) {
    const [a, b, c, d, x, y] = Array.isArray(item.transform) ? item.transform.map(Number) : [];
    const h = Number(item.height) > 0 ? Number(item.height) : Math.hypot(c, d);
    return { s: item.str, w: Math.max(0, Number(item.width) || 0), h, x, y,
      flat: a > 0 && d > 0 && Math.abs(b) <= 0.02 * a && Math.abs(c) <= 0.02 * d };
  }

  /** Text of PDF.js text items, at most `room` characters. -> {text, cut}
   *  If `layout` is an array, the kept items' positions are collected into it. */
  function pageText(items, room, layout) {
    let text = '';
    for (const item of items) {
      if (!item || typeof item.str !== 'string') continue;
      if (layout && layout.length < LAYOUT_ITEMS && item.str.trim()) layout.push(layoutItem(item));
      text += item.str;
      if (item.hasEOL) text += '\n';
      if (text.length > room) return { text: text.slice(0, room), cut: true };
    }
    return { text, cut: false };
  }

  /** Streams a page's text and stops pulling from PDF.js once `room` characters are kept.
   *  The open reader is listed in `open` so a timeout or cancel can close it before PDF.js is destroyed. */
  async function readPageText(page, room, open, layout) {
    if (typeof page.streamTextContent !== 'function') return pageText((await page.getTextContent()).items || [], room, layout);
    const reader = page.streamTextContent().getReader();
    open.add(reader);
    let text = '', cut = false;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const chunk = pageText((value && value.items) || [], room - text.length, layout);
        text += chunk.text;
        if (chunk.cut) { cut = true; break; }
      }
    } finally {
      // Do NOT await the cancel: when the PDF.js worker has already sent its last chunk, its stream
      // sink is gone and it never acknowledges the cancel, so awaiting hung every truncated page
      // until the page timeout. cancel() marks the stream closed synchronously, so late chunks are dropped.
      reader.cancel(stopReason()).catch(() => { /* the stream had already errored; nothing left to stop */ });
      open.delete(reader);
    }
    return { text, cut };
  }

  async function readPdf(file, onPage, signal) {
    const stopIfCancelled = () => { if (signal && signal.aborted) throw new Cancelled('Cancelled.'); };
    const lib = await loadPdfjs();
    stopIfCancelled();
    const data = new Uint8Array(await file.arrayBuffer());
    const head = String.fromCharCode(...data.subarray(0, 1024));
    if (!head.includes('%PDF-')) throw new UserError(`${file.name}: this is not a PDF file.`);
    // Never start a PDF.js worker for a read that was already cancelled.
    stopIfCancelled();
    const openReaders = new Set();
    const started = Date.now();
    const docLeft = () => limit('docMs') - (Date.now() - started);
    const slow = `${file.name} took too long to read and was stopped (it may be damaged or unusually complex).`;
    const task = lib.getDocument({
      data, isEvalSupported: false, disableFontFace: true, useSystemFonts: false, enableXfa: false,
      cMapUrl: PDFJS_BASE + 'cmaps/', cMapPacked: true, standardFontDataUrl: PDFJS_BASE + 'standard_fonts/',
      wasmUrl: PDFJS_BASE + 'wasm/',
    });
    try {
      let doc;
      try { doc = await guard(task.promise, docLeft(), signal, slow); } catch (error) {
        if (error instanceof UserError) throw error;
        if (error && error.name === 'PasswordException') throw new UserError(`${file.name} is password-protected. Remove the password and add it again.`);
        throw new UserError(`${file.name} could not be opened as a PDF (it may be damaged).`);
      }
      if (doc.numPages > LIMITS.pages) throw new UserError(`${file.name} has ${doc.numPages} pages; the limit is ${LIMITS.pages}.`);
      const raw = [];
      const layout = [];
      const maxDoc = limit('docChars');
      let total = 0, cutPages = 0;
      for (let n = 1; n <= doc.numPages; n++) {
        let text = null;
        try {
          const read = (async () => {
            const page = await doc.getPage(n);
            try { return await readPageText(page, limit('pageChars'), openReaders, n === 1 ? layout : null); } finally { page.cleanup(); }
          })();
          const result = await guard(read, Math.min(limit('pageMs'), docLeft()), signal, slow);
          if (result.cut) cutPages++;
          text = result.text || null;
        } catch (error) {
          if (error instanceof UserError) throw error;
          text = null;
        }
        total += text ? text.length : 0;
        if (total > maxDoc) throw new UserError(`${file.name} has more text than this tool can check (over ${maxDoc.toLocaleString('en')} characters). Split it into smaller files.`);
        raw.push(text);
        onPage(n, doc.numPages);
      }
      let infoTitle = '';
      try { infoTitle = str((await guard(doc.getMetadata(), Math.min(limit('pageMs'), docLeft()), signal, slow))?.info?.Title).trim().slice(0, 1000); } catch (error) {
        if (error instanceof Cancelled) throw error;
        /* no metadata, or it took too long */
      }
      return { raw, infoTitle, cutPages, layout };
    } finally {
      // Ordered teardown after a timeout or cancel: first close any text stream still open (so PDF.js
      // drops late chunks instead of pushing them into a closed stream), then destroy the loading task,
      // which stops the PDF.js worker and any work still running in it.
      for (const reader of openReaders) reader.cancel(stopReason()).catch(() => { /* stream already errored */ });
      openReaders.clear();
      Promise.resolve(task.destroy()).catch(() => { /* already gone */ });
    }
  }

  // ---------- sentence heuristic (candidates only; Python proves them) ----------
  const SECTION_RE = /^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?(abstract|introduction|background|related work|literature review|materials and methods|methods?|methodology|research design|experimental (?:setup|design)|experiments?|data(?:sets?)?|results?(?: and discussion)?|findings|evaluation|discussion|limitations?(?: and future (?:work|research))?|conclusions?(?: and future (?:work|research))?|future (?:work|research|directions)|concluding remarks|references|bibliography)\b[\s.:]*$/i;
  function sectionOf(line) {
    if (line.length > 70) return null;
    const match = SECTION_RE.exec(line);
    if (!match) return null;
    const name = match[1].toLowerCase();
    if (/^(references|bibliography)/.test(name)) return 'refs';
    if (name === 'abstract') return 'abstract';
    if (/^(introduction|background|related|literature)/.test(name)) return 'intro';
    if (/^(materials|method|research design|experimental|experiment|data)/.test(name)) return 'method';
    if (/^(results|findings|evaluation)/.test(name)) return 'results';
    if (name === 'discussion') return 'discussion';
    if (/^limitation/.test(name)) return 'limitations';
    if (/^future/.test(name) || /future/.test(name)) return 'future';
    return 'conclusion';
  }

  const CUES = {
    Methodology: [
      [/\b(?:we|this (?:study|paper|work|research|article))\s+(?:propose[sd]?|present(?:s|ed)?|use[sd]?|employ(?:s|ed)?|adopt(?:s|ed)?|develop(?:s|ed)?|conduct(?:s|ed)?|appl(?:y|ies|ied)|collect(?:s|ed)?|train(?:s|ed)?|design(?:s|ed)?|introduce[sd]?|investigate[sd]?|examine[sd]?|analy[sz]e[sd]?|survey(?:s|ed)?)\b/i, 2],
      [/\b(?:methodology|method|approach|framework|architecture|algorithm|procedure|protocol)\b/i, 1],
      [/\b(?:dataset|data set|data were|participants|respondents|sample of|questionnaire|survey|interviews?|semi-structured|case study|experiment(?:s|al)?|regression|simulation|systematic review|meta-analysis|PRISMA|cross-sectional|longitudinal|randomi[sz]ed)\b/i, 1],
    ],
    Results: [
      [/\b(?:results?|findings|analysis|experiments?)\s+(?:show(?:s|ed)?|indicate[sd]?|suggest(?:s|ed)?|reveal(?:s|ed)?|demonstrate[sd]?|confirm(?:s|ed)?)\b/i, 2],
      [/\b(?:we|our (?:model|method|approach|results?))\s+(?:f[oi]und|show(?:s|ed)?|observe[sd]?|demonstrate[sd]?|achieve[sd]?|obtain(?:s|ed)?|outperform(?:s|ed)?)\b/i, 2],
      [/\b(?:significant(?:ly)?|outperform\w*|improv(?:e|es|ed|ement)|accuracy|achiev(?:e|es|ed)|increase[sd]?|decrease[sd]?|reduc(?:e|es|ed|tion)|higher|lower|state-of-the-art|associated with|correlat\w+|effect(?:s|ive)?)\b/i, 1],
    ],
    Limitations: [
      [/\b(?:limitations?|shortcomings?|drawbacks?|caveats?)\b/i, 2],
      [/\b(?:limited (?:by|to|in)|restricted to|small sample|generali[sz](?:e|ability|ation)|did not (?:account|consider|include|examine|control)|could not|cannot be|was not possible|only (?:one|a single|considered|included))\b/i, 1],
    ],
    'Research Gap': [
      [/\b(?:future (?:work|research|stud(?:y|ies)|directions?)|further (?:work|research|stud(?:y|ies)|investigation))\b/i, 2],
      [/\b(?:remains? (?:unclear|unknown|open|unexplored|limited)|open (?:questions?|problems?|issues?|challenges?)|research gap|gap in|has not been|have not been|little is known|few studies|is (?:still )?lacking|warrant\w*|is needed|are needed|we plan to|should (?:be )?(?:explored|investigated|examined))\b/i, 1],
    ],
  };
  const SECTION_BONUS = {
    abstract: { Methodology: 1, Results: 1 },
    intro: { Methodology: -1, Results: -1.5, 'Research Gap': 0.5 },
    method: { Methodology: 2, Results: -0.5 },
    results: { Results: 2 },
    discussion: { Results: 0.5, Limitations: 1, 'Research Gap': 0.5 },
    limitations: { Limitations: 2.5, 'Research Gap': 1 },
    future: { 'Research Gap': 2.5, Limitations: 0.5 },
    conclusion: { Results: 0.5, 'Research Gap': 1 },
  };
  const JUNK = /https?:|www\.|doi\.org|@|©|copyright|licen[cs]e[ds]? under|all rights reserved|arxiv:|received:|accepted:|published:|corresponding author|e-?mail/i;

  function splitSentences(text) {
    const guarded = text.replace(/\b(?:et al|e\.g|i\.e|etc|vs|cf|approx|resp|Figs?|Eqs?|Refs?|Sec|Tab|No|pp|al)\./gi, (m) => m.slice(0, -1) + '\u2024');
    return guarded.split(/(?<=[.!?])\s+(?=[\p{Lu}\p{N}("“[])/u).map((s) => s.replace(/\u2024/g, '.').trim());
  }
  function usable(sentence) {
    const words = wordCount(sentence);
    if (words < 8 || words > 45 || !/[.!?]$/.test(sentence) || !/^[\p{Lu}\p{N}("“]/u.test(sentence)) return false;
    if (JUNK.test(sentence)) return false;
    const letters = (sentence.match(/\p{L}/gu) || []).length;
    if (letters / sentence.length < 0.6) return false;
    const tokens = sentence.split(/\s+/);
    return tokens.filter((t) => /\d/.test(t)).length / tokens.length < 0.3;
  }

  /** pages: [[1-based page, text]] from ingest_pages. -> {field: [{claim, quote, page}]} */
  function pickSentences(pages) {
    const candidates = [];
    let section = 'front', position = 0, stop = false;
    const half = pages.length / 2;
    pages.forEach(([page, text], index) => {
      if (stop) return;
      let buffer = [];
      const flush = () => {
        if (!buffer.length) return;
        // Same de-hyphenation and spacing as grounding.normalise, so quotes match the page.
        const joined = buffer.join('\n').replace(/(?<=[\p{L}\p{N}])-\s*\n\s*(?=[\p{L}\p{N}])/gu, '').replace(/\s+/g, ' ').trim();
        for (const sentence of splitSentences(joined)) candidates.push({ sentence, page, section, position: position++ });
        buffer = [];
      };
      for (const line of str(text).split('\n')) {
        const found = sectionOf(line.trim());
        if (found) {
          flush();
          if (found === 'refs' && index >= half) { stop = true; break; }
          section = found;
        } else buffer.push(line);
      }
      flush();
    });
    const scored = [];
    const seen = new Set();
    for (const c of candidates) {
      if (!usable(c.sentence)) continue;
      const key = c.sentence.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      let best = null, bestScore = 0;
      for (const field of SUMMARY) {
        let cue = 0;
        for (const [pattern, weight] of CUES[field]) if (pattern.test(c.sentence)) cue += weight;
        if (!cue) continue;
        const score = cue + ((SECTION_BONUS[c.section] || {})[field] || 0);
        if (score > bestScore) { best = field; bestScore = score; }
      }
      if (best && bestScore >= 2) scored.push({ ...c, field: best, score: bestScore });
    }
    const out = {};
    for (const field of SUMMARY) {
      out[field] = scored.filter((c) => c.field === field)
        .sort((a, b) => b.score - a.score || a.position - b.position)
        .slice(0, PER_FIELD)
        .sort((a, b) => a.position - b.position)
        .map((c) => ({ claim: c.sentence, quote: c.sentence, page: c.page }));
    }
    return out;
  }

  // Lines that are never a title: copyright/permission notices and running headers.
  const COPYRIGHT_RE = /©|\(c\)\s*\d{4}|\bcopyright\b|all rights reserved|\bhereby grants?\b|\bgrants? permission\b|\bpermission (?:to|is granted|from)\b|\blicen[cs]ed under\b|creative commons|\bCC[- ]BY\b/i;
  const HEADER_RE = /https?:|www\.|\bdoi\b|@|arxiv|\bpreprint\b|under review|published (?:as|in|by)\b|proceedings of|conference on|\bvol(?:ume)?\.?\s*\d|\bpp\.\s*\d/i;
  const notTitle = (text) => COPYRIGHT_RE.test(text) || HEADER_RE.test(text);
  const letterCount = (text) => (str(text).match(/\p{L}/gu) || []).length;

  /** Title from page-1 layout: the topmost run of the largest horizontal text (clearly above body size),
   *  skipping copyright/header lines, kept only if it appears in the page text `head` (normTitle form). */
  function layoutTitle(items, head) {
    const parts = (items || []).filter((i) => i && i.flat && i.h > 0 && Number.isFinite(i.x) && Number.isFinite(i.y) && /\S/.test(i.s))
      .sort((p, q) => q.y - p.y || p.x - q.x);
    const lines = [];
    for (const part of parts) {
      const last = lines[lines.length - 1];
      if (last && Math.abs(last.y - part.y) <= 0.4 * Math.min(last.h, part.h)) last.parts.push(part);
      else lines.push({ y: part.y, h: part.h, parts: [part] });
    }
    for (const line of lines) {
      line.parts.sort((p, q) => p.x - q.x);
      let text = '', end = -Infinity, best = 0;
      for (const p of line.parts) {
        if (text && !/\s$/.test(text) && !/^\s/.test(p.s) && p.x - end > 0.15 * p.h) text += ' ';
        text += p.s;
        end = p.x + p.w;
        const letters = letterCount(p.s);
        if (letters > best) { best = letters; line.h = p.h; } // size of the line's dominant text
      }
      line.text = text.replace(/\s+/g, ' ').trim();
      line.letters = letterCount(line.text);
    }
    const lettered = lines.filter((l) => l.letters >= 3);
    if (!lettered.length) return '';
    // Body size: letter-weighted median line height.
    const bySize = [...lettered].sort((p, q) => p.h - q.h);
    const half = bySize.reduce((n, l) => n + l.letters, 0) / 2;
    let seen = 0, body = bySize[0].h;
    for (const l of bySize) { seen += l.letters; if (seen >= half) { body = l.h; break; } }
    const allowed = lettered.filter((l) => !notTitle(l.text));
    const top = Math.max(0, ...allowed.map((l) => l.h));
    if (!top || top < body * 1.15) return '';
    const first = allowed.find((l) => l.h >= top * 0.93);
    const picked = [first];
    for (let i = lettered.indexOf(first) + 1; i < lettered.length && picked.length < 4; i++) {
      const line = lettered[i], prev = picked[picked.length - 1];
      if (Math.abs(line.h - first.h) > 0.08 * first.h || prev.y - line.y > 2.2 * first.h || notTitle(line.text)) break;
      picked.push(line);
    }
    const title = picked.map((l) => l.text).join(' ').replace(/[\s*\u2217\u2020\u2021\u00a7\u00b6]+$/u, '').replace(/\s+/g, ' ').trim();
    const words = wordCount(title);
    if (words < 2 || words > 40 || title.length > 300 || normTitle(title).length < 8 || !head.includes(normTitle(title))) return '';
    return title;
  }

  function chooseTitle(infoTitle, guess, pages, layout) {
    const head = normTitle(pages.slice(0, 2).map((p) => p[1]).join(' '));
    const t = infoTitle.trim();
    if (t.length >= 15 && !/^(microsoft word|untitled|document)\b|\.(docx?|pdf|tex)$/i.test(t) && head.includes(normTitle(t))) return t;
    const firstPage = pages.find((p) => p[0] === 1);
    const fromLayout = firstPage ? layoutTitle(layout, normTitle(firstPage[1])) : '';
    if (fromLayout) return fromLayout;
    return COPYRIGHT_RE.test(guess) ? 'unknown' : guess;
  }

  // ---------- pipeline ----------
  async function addPdfs(fileList) {
    if (state.busy) return;
    let files = Array.from(fileList || []);
    if (!files.length) return;
    if (files.length > LIMITS.batch) {
      log(`Only the first ${LIMITS.batch} files are read at a time; ${files.length - LIMITS.batch} were left out.`, 'warn');
      files = files.slice(0, LIMITS.batch);
    }
    setBusy(true);
    const controller = new AbortController();
    readController = controller;
    const cancelButton = $('cancel-read');
    cancelButton.hidden = false;
    cancelButton.disabled = false;
    const checkpoint = () => { if (controller.signal.aborted) throw new Cancelled('Cancelled.'); };
    let added = 0, cancelled = false;
    try {
      for (const [i, file] of files.entries()) {
        const label = `${file.name} (${i + 1} of ${files.length})`;
        try {
          checkpoint();
          if (state.rows.length >= LIMITS.total) throw new UserError(`${file.name}: the matrix already holds ${LIMITS.total} papers, the limit.`);
          if (!/\.pdf$/i.test(file.name) && file.type !== 'application/pdf') throw new UserError(`${file.name}: only PDF files can be added.`);
          if (file.size > LIMITS.bytes) throw new UserError(`${file.name} is ${(file.size / 1048576).toFixed(1)} MB; the limit is 20 MB.`);
          if (state.rows.some((r) => r.Source_file === file.name)) throw new UserError(`${file.name} is already in the matrix.`);
          setStatus(`Reading ${label}…`);
          progress(0);
          const { raw, infoTitle, cutPages, layout } = await readPdf(file, (n, total) => {
            if (!controller.signal.aborted) { progress(n / total * 0.6); setStatus(`Reading ${label}: page ${n} of ${total}`); }
          }, controller.signal);
          checkpoint();
          setStatus(`Checking ${label}${state.rows.length || added ? '' : ' (starting the Python engine; the first time can take a minute)'}…`);
          const ingest = await pythonCall('ingest_pages', { raw_pages: raw });
          checkpoint();
          progress(0.75);
          if (ingest.reason === 'no_text' || !ingest.pages.length) throw new UserError(`${file.name} has no selectable text (it may be a scan). OCR is not available yet.`);
          if (ingest.low_text) log(`${file.name}: very little selectable text; scanned pages were skipped, so fields may be missing.`, 'warn');
          if (cutPages) log(`${file.name}: ${cutPages} page${cutPages === 1 ? ' has' : 's have'} unusually long text; only the first ${limit('pageChars').toLocaleString('en')} characters of each were read.`, 'warn');
          const pages = ingest.pages;
          const meta = await pythonCall('heuristic', { pages, mode: 'no_key' });
          checkpoint();
          const guess = meta.fields || {};
          const candidates = pickSentences(pages);
          const rawFields = {
            Title: chooseTitle(infoTitle, str(guess.Title || 'unknown'), pages, layout),
            // Body-text matches can belong to a cited paper, not the document itself.
            Authors: 'unknown', Year: 'unknown', Journal: 'unknown',
            Volume: '', Issue: '', Pages: '', DOI: '', ...candidates,
          };
          // Never pass `trusted`: uploads are not a trusted library.
          const verified = await pythonCall('verify_extraction', { raw: rawFields, pages });
          checkpoint();
          progress(0.95);
          const row = cleanRow({ ...verified.row, Source_file: file.name });
          const title = normTitle(row.Title);
          if (!isUnknown(row.Title) && title && state.rows.some((r) => normTitle(r.Title) === title)) {
            throw new UserError(`${file.name}: a paper with the same title is already in the matrix.`);
          }
          const evidence = dict();
          const found = verified.evidence && typeof verified.evidence === 'object' ? verified.evidence : {};
          for (const field of SUMMARY) {
            const items = Object.hasOwn(found, field) && Array.isArray(found[field]) ? found[field] : [];
            if (items.length) evidence[field] = items;
            else row[field] = NO_MATCH;
          }
          const kept = cleanEvidence({ x: evidence }).x;
          state.rows.push(row);
          if (kept) state.evidence[row.Source_file] = kept;
          added++;
          const quotes = Object.values(evidence).reduce((n, items) => n + items.length, 0);
          const dropped = Object.values(verified.removed || {}).reduce((n, v) => n + Number(v || 0), 0);
          log(`${file.name}: ${ingest.page_count} pages read, ${quotes} sentence${quotes === 1 ? '' : 's'} with page numbers${dropped ? `; ${dropped} candidate${dropped === 1 ? '' : 's'} could not be matched on the page and ${dropped === 1 ? 'was' : 'were'} left out` : ''}.`, 'ok');
          render();
          persist();
        } catch (error) {
          if (error instanceof Cancelled) { cancelled = true; break; }
          log(explain(error), 'error');
          if (!(error instanceof UserError) && /TIMEOUT|WORKER_LIMIT|INIT_LIMIT|SHA-256|HTTP/.test(str(error && error.message))) break;
        }
      }
    } finally {
      readController = null;
      cancelButton.hidden = true;
      progress(null);
      const done = added ? `Added ${added} paper${added === 1 ? '' : 's'}.` : 'No papers were added.';
      if (cancelled) log('Reading was cancelled; the paper being read was not added.', 'warn');
      setStatus(cancelled ? `Stopped. ${done}` : done);
      setBusy(false);
      document.body.dataset.runs = String(Number(document.body.dataset.runs || 0) + 1);
    }
  }

  // ---------- resume from file ----------
  function toBase64(bytes) {
    let out = '';
    for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(out);
  }
  async function resumeFromFile(file) {
    if (!file || state.busy) return;
    setBusy(true);
    try {
      if (file.size > LIMITS.savedBytes) throw new UserError(`${file.name} is larger than 5 MB; a saved matrix is much smaller.`);
      if (!/\.(csv|xlsx)$/i.test(file.name)) throw new UserError('Use a CSV or Excel (.xlsx) file downloaded from this tool.');
      setStatus(`Loading ${file.name}${state.rows.length ? '' : ' (starting the Python engine; the first time can take a minute)'}…`);
      const result = await pythonCall('resume_matrix', {
        data_b64: toBase64(new Uint8Array(await file.arrayBuffer())), filename: file.name,
        existing_sources: state.rows.map((r) => r.Source_file), existing_titles: state.rows.map((r) => r.Title),
      });
      for (const message of result.messages || []) log(message, 'warn');
      const room = LIMITS.total - state.rows.length;
      const isCsv = /\.csv$/i.test(file.name);
      const rows = (result.rows || []).slice(0, Math.max(room, 0)).map((r) => {
        const row = cleanRow(r);
        // Undo the formula guard this tool adds on CSV export (Excel exports are not guarded).
        if (isCsv) for (const column of COLUMNS) if (ESCAPED_FORMULA.test(row[column])) row[column] = row[column].slice(1);
        return row;
      });
      if ((result.rows || []).length > rows.length) log(`Only ${rows.length} rows fit; the matrix holds at most ${LIMITS.total} papers.`, 'warn');
      state.rows.push(...rows);
      if (rows.length) log(`${file.name}: ${rows.length} paper${rows.length === 1 ? '' : 's'} loaded. Quotes are not stored in saved files, so page links come back only for papers you add as PDFs.`, 'ok');
      setStatus(rows.length ? `Loaded ${rows.length} paper${rows.length === 1 ? '' : 's'} from ${file.name}.` : `Nothing was loaded from ${file.name}.`);
      render();
      persist();
    } catch (error) {
      log(explain(error), 'error');
      setStatus('The saved matrix could not be loaded.');
    } finally {
      setBusy(false);
    }
  }

  // ---------- rendering ----------
  function summaryCell(row, field, number) {
    const td = el('td', { 'data-label': field === 'Research Gap' ? 'Research gap' : field });
    const items = (state.evidence[row.Source_file] || {})[field] || [];
    const edited = (state.edited[row.Source_file] || []).includes(field);
    if (items.length && !edited) {
      items.forEach((item, index) => {
        td.append(el('p', { class: 'claim' }, item.claim.replace(/\s+/g, ' ') + ' ',
          el('button', { type: 'button', class: 'page-ref', 'data-source': row.Source_file, 'data-field': field, 'data-index': index,
            'aria-label': `Show quote for paper ${number}, ${field}, page ${item.page}`, text: `p. ${item.page}` })));
      });
    } else {
      td.append(el('p', { class: isUnknown(row[field]) ? 'claim muted' : 'claim', text: row[field] || '—' }));
    }
    if (edited) td.append(el('span', { class: 'tag tag-edited', text: 'Edited' }));
    return td;
  }

  function render() {
    const body = $('matrix-body');
    body.replaceChildren();
    state.rows.forEach((row, i) => {
      const number = i + 1;
      const editedMeta = (state.edited[row.Source_file] || []).some((f) => !SUMMARY.includes(f));
      const meta = [row.Authors, row.Year, row.Journal].filter((v) => !isUnknown(v)).join(' · ');
      const paper = el('td', { class: 'col-paper', 'data-label': 'Paper' },
        el('p', { class: isUnknown(row.Title) ? 'paper-title muted' : 'paper-title', text: isUnknown(row.Title) ? `Untitled (${row.Source_file})` : row.Title }),
        meta ? el('p', { class: 'paper-meta', text: meta }) : null,
        el('p', { class: 'paper-file', text: row.Source_file }),
        editedMeta ? el('span', { class: 'tag tag-edited', text: 'Edited' }) : null);
      const tr = el('tr', { 'data-source': row.Source_file },
        el('td', { class: 'col-no', 'data-label': 'No.', text: String(number) }), paper,
        ...SUMMARY.map((field) => summaryCell(row, field, number)),
        el('td', { class: 'col-actions' }, el('button', { type: 'button', class: 'btn btn-quiet btn-small edit-btn', 'data-source': row.Source_file,
          'aria-label': `Edit paper ${number}`, text: 'Edit' })));
      body.append(tr);
    });
    const count = state.rows.length;
    const quotes = Object.values(state.evidence).reduce((n, f) => n + Object.values(f).reduce((m, items) => m + items.length, 0), 0);
    $('empty').hidden = count > 0;
    $('table-wrap').hidden = count === 0;
    $('matrix-summary').textContent = count ? `${count} paper${count === 1 ? '' : 's'} · ${quotes} quote${quotes === 1 ? '' : 's'} with page` : '';
    refreshControls();
  }

  function refreshControls() {
    const has = state.rows.length > 0;
    for (const button of document.querySelectorAll('[data-export]')) button.disabled = !has || state.busy;
    $('clear-matrix').disabled = !has || state.busy;
  }

  // ---------- evidence dialog ----------
  function showEvidence(source, field, index) {
    const row = state.rows.find((r) => r.Source_file === source);
    const item = ((state.evidence[source] || {})[field] || [])[index];
    if (!row || !item) return;
    $('ev-kicker').textContent = `${field === 'Research Gap' ? 'Research gap' : field} · page ${item.page}`;
    $('ev-title').textContent = isUnknown(row.Title) ? row.Source_file : row.Title;
    $('ev-body').replaceChildren(...[
      el('p', { class: 'ev-label', text: 'Quote from the paper' }),
      el('blockquote', { class: 'ev-quote' }, el('p', { text: item.quote }), el('footer', { text: `Page ${item.page} of ${row.Source_file}` })),
      item.claim.trim() !== item.quote.trim() ? el('p', { class: 'ev-label', text: 'Statement in the matrix' }) : null,
      item.claim.trim() !== item.quote.trim() ? el('p', { text: item.claim }) : null].filter(Boolean));
    $('evidence-dialog').showModal();
  }

  // ---------- edit dialog ----------
  let editing = null;
  function openEdit(source) {
    const row = state.rows.find((r) => r.Source_file === source);
    if (!row) return;
    editing = source;
    const number = state.rows.indexOf(row) + 1;
    $('edit-kicker').textContent = `Paper ${number} · ${row.Source_file}`;
    $('edit-error').textContent = '';
    const grid = $('edit-fields');
    grid.replaceChildren();
    for (const field of [...FIELDS, ...CITATION]) {
      const id = 'edit-' + field.toLowerCase().replace(/\s+/g, '-');
      const long = SUMMARY.includes(field) || field === 'Title';
      const input = long ? el('textarea', { id, name: field, rows: SUMMARY.includes(field) ? 4 : 2 }) : el('input', { id, name: field, type: 'text' });
      input.value = row[field];
      input.maxLength = 5000;
      const hint = SUMMARY.includes(field) && ((state.evidence[source] || {})[field] || []).length
        ? el('span', { class: 'field-hint', text: 'Changing this removes its page-checked quotes.' }) : null;
      grid.append(el('div', { class: long ? 'field field-wide' : 'field' },
        el('label', { for: id, text: field === 'Research Gap' ? 'Research gap' : field }), input, hint));
    }
    $('edit-dialog').showModal();
  }
  function onEditSubmit(event) {
    const action = event.submitter ? event.submitter.value : 'cancel';
    const row = state.rows.find((r) => r.Source_file === editing);
    if (!row || action === 'cancel') return;
    if (action === 'remove') {
      if (!window.confirm(`Remove "${isUnknown(row.Title) ? row.Source_file : row.Title}" from the matrix?`)) { event.preventDefault(); return; }
      state.rows = state.rows.filter((r) => r !== row);
      delete state.evidence[row.Source_file];
      delete state.edited[row.Source_file];
      log(`Removed ${row.Source_file}.`, 'info');
      render(); persist();
      return;
    }
    const form = $('edit-form');
    const values = {};
    for (const field of [...FIELDS, ...CITATION]) values[field] = form.elements[field].value.replace(/\r\n?/g, '\n').trim();
    if (!values.Title) {
      event.preventDefault();
      $('edit-error').textContent = 'Title cannot be empty. Type "unknown" if the paper has none.';
      form.elements.Title.focus();
      return;
    }
    if (values.Year && !/^(unknown|n\.d\.|\d{4}[a-z]?)$/i.test(values.Year)) {
      event.preventDefault();
      $('edit-error').textContent = 'Year should be four digits (for example 2024), "n.d." or "unknown".';
      form.elements.Year.focus();
      return;
    }
    const title = normTitle(values.Title);
    if (!isUnknown(values.Title) && state.rows.some((r) => r !== row && normTitle(r.Title) === title)) {
      event.preventDefault();
      $('edit-error').textContent = 'Another paper in the matrix already has this title.';
      return;
    }
    const changed = Object.keys(values).filter((f) => values[f] !== row[f].trim());
    if (!changed.length) return;
    const edited = new Set(state.edited[row.Source_file] || []);
    for (const field of changed) {
      row[field] = values[field];
      edited.add(field);
      if (SUMMARY.includes(field) && state.evidence[row.Source_file]) {
        delete state.evidence[row.Source_file][field];
        if (!Object.keys(state.evidence[row.Source_file]).length) delete state.evidence[row.Source_file];
      }
    }
    state.edited[row.Source_file] = [...edited];
    log(`Updated ${changed.join(', ')} for ${row.Source_file}.`, 'info');
    render(); persist();
  }

  // ---------- exports ----------
  function exportRows(formulaGuard) {
    return state.rows.map((row) => {
      const out = {};
      for (const column of COLUMNS) {
        const value = str(row[column]);
        out[column] = formulaGuard && FORMULA_START.test(value) ? "'" + value : value;
      }
      return out;
    });
  }
  function download(b64, filename, type) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type }));
    const link = el('a', { href: url, download: filename });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  const EXPORTS = {
    csv: ['export_csv', () => ({ rows: exportRows(true) }), 'csv_b64', 'text/csv'],
    xlsx: ['export_matrix_xlsx', () => ({ rows: exportRows(false), evidence: state.evidence }), 'xlsx_b64', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'],
    docx: ['export_apa_docx', () => ({ rows: exportRows(false) }), 'docx_b64', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'],
    bib: ['export_bibtex', () => ({ rows: exportRows(false) }), 'bib_b64', 'application/x-bibtex'],
  };
  async function runExport(kind) {
    const spec = Object.hasOwn(EXPORTS, kind) ? EXPORTS[kind] : null;
    if (!spec || !state.rows.length || state.busy) return;
    setBusy(true);
    try {
      setStatus('Preparing the download…');
      const [op, payload, key, type] = spec;
      const result = await pythonCall(op, payload());
      if (!result || !result[key]) throw new UserError('The file could not be created.');
      download(result[key], result.filename, type);
      setStatus(`Downloaded ${result.filename}.`);
    } catch (error) {
      log(explain(error), 'error');
      setStatus('The download failed.');
    } finally {
      setBusy(false);
    }
  }

  // ---------- wiring ----------
  function showResumeBanner() {
    const saved = readSaved();
    if (!saved) { $('resume-banner').hidden = true; return; }
    const when = saved.savedAt && !Number.isNaN(Date.parse(saved.savedAt)) ? new Date(saved.savedAt).toLocaleString() : 'earlier';
    $('resume-detail').textContent = `${saved.rows.length} paper${saved.rows.length === 1 ? '' : 's'}, saved ${when}. Only the matrix text and quotes were kept, not the PDFs.`;
    $('resume-banner').hidden = false;
  }
  function resumeLocal() {
    if (state.busy) return;
    const saved = readSaved();
    if (!saved) { showResumeBanner(); return; }
    const sources = new Set(state.rows.map((r) => r.Source_file));
    const titles = new Set(state.rows.map((r) => normTitle(r.Title)).filter(Boolean));
    const incoming = [];
    let duplicates = 0, overflow = 0;
    for (const row of saved.rows) {
      const title = normTitle(row.Title);
      if (sources.has(row.Source_file) || (!isUnknown(row.Title) && title && titles.has(title))) { duplicates++; continue; }
      if (state.rows.length + incoming.length >= LIMITS.total) { overflow++; continue; }
      incoming.push(row);
      sources.add(row.Source_file);
      if (title) titles.add(title);
    }
    // Build the merged state first, then swap it in at once.
    const evidence = Object.assign(dict(), state.evidence);
    const edited = Object.assign(dict(), state.edited);
    for (const row of incoming) {
      if (Object.hasOwn(saved.evidence, row.Source_file)) evidence[row.Source_file] = saved.evidence[row.Source_file];
      if (Object.hasOwn(saved.edited, row.Source_file)) edited[row.Source_file] = saved.edited[row.Source_file];
    }
    state.rows = [...state.rows, ...incoming];
    state.evidence = evidence;
    state.edited = edited;
    $('resume-banner').hidden = true;
    log(`Resumed ${incoming.length} paper${incoming.length === 1 ? '' : 's'} saved in this browser.`, 'ok');
    const skipped = duplicates + overflow;
    if (skipped) {
      // Saving now would drop the skipped papers from the stored copy, so leave it untouched.
      const why = [duplicates ? `${duplicates} already in the matrix` : '', overflow ? `${overflow} over the ${LIMITS.total}-paper limit` : ''].filter(Boolean).join(', ');
      log(`${skipped} saved paper${skipped === 1 ? ' was' : 's were'} not added (${why}). The saved copy was kept unchanged.`, 'warn');
      $('save-local').checked = false;
      $('save-state').textContent = 'The saved copy was kept unchanged. Switching saving on will ask before replacing it.';
      render();
    } else {
      $('save-local').checked = true;
      render(); persist();
    }
    $('matrix-title').scrollIntoView({ block: 'start' });
  }
  function deleteSaved(message) {
    storage.remove();
    $('save-local').checked = false;
    $('resume-banner').hidden = true;
    $('save-state').textContent = message;
  }

  function init() {
    if (location.protocol === 'file:') {
      $('launch').hidden = false;
      $('main').hidden = true;
      return;
    }
    if (typeof pythonCall !== 'function') {
      log('The Python bridge did not load. Reload the page.', 'error');
      return;
    }
    $('progress').after(el('button', { type: 'button', id: 'cancel-read', class: 'btn btn-quiet btn-small', hidden: true, text: 'Cancel reading' }));
    $('choose-pdf').addEventListener('click', () => $('pdf-input').click());
    $('pdf-input').addEventListener('change', (e) => { const files = e.target.files; addPdfs(files).finally(() => { e.target.value = ''; }); });
    $('choose-saved').addEventListener('click', () => $('saved-input').click());
    $('saved-input').addEventListener('change', (e) => { resumeFromFile(e.target.files[0]).finally(() => { e.target.value = ''; }); });
    const zone = $('drop-zone');
    zone.addEventListener('dragover', (e) => { e.preventDefault(); if (!state.busy) zone.classList.add('is-over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('is-over'));
    zone.addEventListener('drop', (e) => { e.preventDefault(); zone.classList.remove('is-over'); if (!state.busy) addPdfs(e.dataTransfer.files); });
    // Dropping a file elsewhere must not navigate away from the matrix.
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());

    $('matrix-body').addEventListener('click', (e) => {
      const ref = e.target.closest('.page-ref');
      if (ref) { showEvidence(ref.dataset.source, ref.dataset.field, Number(ref.dataset.index)); return; }
      const edit = e.target.closest('.edit-btn');
      if (edit) openEdit(edit.dataset.source);
    });
    $('edit-form').addEventListener('submit', onEditSubmit);
    for (const button of document.querySelectorAll('[data-export]')) button.addEventListener('click', () => runExport(button.dataset.export));

    $('cancel-read').addEventListener('click', () => {
      if (!readController || readController.signal.aborted) return;
      readController.abort();
      $('cancel-read').disabled = true;
      setStatus('Stopping…');
    });

    $('save-local').addEventListener('change', (e) => {
      if (state.busy) { e.target.checked = !e.target.checked; return; }
      if (e.target.checked) {
        const saved = readSaved();
        if (saved && !state.rows.length) {
          $('save-state').textContent = 'A saved copy already exists. Resume it above, or delete it first; it is kept until the matrix has papers.';
          return;
        }
        if (saved) {
          const current = new Set(state.rows.map((r) => r.Source_file));
          const lost = saved.rows.filter((r) => !current.has(r.Source_file)).length;
          if (lost && !window.confirm(`Replace the copy saved in this browser? ${lost} saved paper${lost === 1 ? ' is' : 's are'} not in the current matrix and would be lost.`)) {
            e.target.checked = false;
            $('save-state').textContent = 'Off. The saved copy was kept unchanged.';
            return;
          }
        }
        $('resume-banner').hidden = true;
        persist();
      } else deleteSaved('Off. The saved copy was deleted from this browser.');
    });
    $('clear-local').addEventListener('click', () => deleteSaved('Saved copy deleted from this browser.'));
    $('resume-local').addEventListener('click', resumeLocal);
    $('discard-local').addEventListener('click', () => deleteSaved('Saved copy deleted from this browser.'));
    $('clear-matrix').addEventListener('click', () => {
      if (!state.rows.length || !window.confirm('Remove every paper from the matrix? Export first if you want to keep it.')) return;
      state.rows = []; state.evidence = dict(); state.edited = dict();
      log('Matrix cleared.', 'info');
      render(); persist();
    });

    showResumeBanner();
    render();
  }

  init();
})();
