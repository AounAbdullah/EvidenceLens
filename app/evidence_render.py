"""HTML rendering for the EvidenceLens demo (no Gradio import, so it is testable on its own).

Every piece of corpus or model text is untrusted and goes through `esc()` before it is placed in
HTML. Links are only emitted for https URLs (arXiv links come from data/papers.json).

Main entry points
    render_result(result, papers, prefix, title=None, meta=None) -> str   one answer card
    render_question(question, qid=None) -> str
    render_reference(qrec) -> str                                     evaluation reference answer
    citation_numbers(result) -> dict evidence_id -> citation number
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NLI_THRESHOLD = 0.8
DEFAULT_MIN_COSINE = 0.55
TOP_PASSAGES_VISIBLE = 10
CONTEXT_CHARS = 220   # characters of passage context shown on each side of a cited span

STATUS = {
    'answered': ('Answered', 'ok',
                 'Each sentence passed the automatic support check: a separate NLI model judged it to be '
                 'entailed by the cited source span(s) with probability at or above the threshold.'),
    'insufficient_evidence': ('Withheld: insufficient evidence', 'warn',
                              'No retrieved passage was close enough to the question, so the language model '
                              'was not asked to answer.'),
    'support_check_failed': ('Withheld: support check failed', 'warn',
                             'The model\'s draft answer could not be matched to the source text with enough '
                             'confidence, so no answer is shown.'),
}

ATTEMPT_STATUS = {
    'accepted': ('Accepted', 'ok', 'Every sentence was supported by the evidence spans.'),
    'support_check_failed': ('Rejected: not supported', 'bad',
                             'At least one sentence could not be matched to any evidence span or pair of spans. '
                             'The model was asked to try again (at most 2 attempts).'),
    'format_failed': ('Rejected: wrong format', 'bad',
                      'The output did not follow the required format (for example a variant spelling of '
                      'INSUFFICIENT_EVIDENCE, a list, or citations written by the model). The model was asked '
                      'to try again.'),
    'model_abstained': ('Model abstained', 'neutral',
                        'The model wrote INSUFFICIENT_EVIDENCE: it judged that these passages do not answer '
                        'the question.'),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def esc(value) -> str:
    """Escape untrusted text for HTML text and attribute positions. `$` and backtick are also
    encoded so the text can never interact with a JavaScript template literal."""
    s = '' if value is None else str(value)
    return html.escape(s, quote=True).replace('$', '&#36;').replace('`', '&#96;')


def safe_url(url) -> str | None:
    if isinstance(url, str) and re.match(r'^https://[A-Za-z0-9.-]+/[^\s"\'<>]*$', url):
        return url
    return None


def fmt(x, digits=3) -> str:
    if x is None:
        return '&ndash;'
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return f'{float(x):.{digits}f}'
    except (TypeError, ValueError):
        return esc(x)


def short_title(title) -> str:
    return (title or '').split(':')[0].strip()


def load_papers(root: Path = ROOT) -> dict:
    path = Path(root) / 'data' / 'papers.json'
    try:
        return {p['paper_id']: p for p in json.loads(path.read_text(encoding='utf-8'))}
    except (OSError, ValueError):
        return {}


def load_questions(root: Path = ROOT) -> dict:
    path = Path(root) / 'evaluation' / 'reviewed_questions_final.json'
    try:
        return {q['id']: q for q in json.loads(path.read_text(encoding='utf-8'))}
    except (OSError, ValueError):
        return {}


def nli_threshold(result) -> float:
    return float((result.get('config') or {}).get('nli_threshold') or DEFAULT_NLI_THRESHOLD)


def min_cosine(result) -> float:
    return float((result.get('config') or {}).get('min_cosine') or DEFAULT_MIN_COSINE)


def units_by_id(result) -> dict:
    units = {}
    for u in (result.get('selected_units') or []) + (result.get('candidate_units') or []):
        units.setdefault(u.get('evidence_id'), u)
    return units


def chunk_texts(result) -> dict:
    out = {}
    for entry in result.get('retrieval') or []:
        for c in entry.get('candidates') or []:
            out.setdefault(c.get('chunk_id'), c.get('text') or '')
    return out


def citation_numbers(result) -> dict:
    """evidence_id -> citation number, numbered in order of first use in the claims."""
    numbers = {}
    for claim in result.get('claims') or []:
        for eid in claim.get('evidence_ids') or []:
            if eid not in numbers:
                numbers[eid] = len(numbers) + 1
    return numbers


def accepted_check(result, claim) -> dict | None:
    """The accepted NLI check record for a final claim (same text and evidence ids)."""
    for attempt in result.get('attempts') or []:
        for chk in attempt.get('checks') or []:
            if chk.get('accepted') and chk.get('claim') == claim.get('text') \
                    and list(chk.get('evidence_ids') or []) == list(claim.get('evidence_ids') or []):
                return chk
    return None


def locate_span(unit, chunk_text):
    """Return (before, span, after, exact) for the unit inside its source chunk.
    exact=True when the stored character offsets reproduce the span text exactly."""
    text = unit.get('text') or ''
    a, b = unit.get('start_char'), unit.get('end_char')
    if chunk_text and isinstance(a, int) and isinstance(b, int) and chunk_text[a:b] == text:
        return chunk_text[:a], text, chunk_text[b:], True
    if chunk_text and text and text in chunk_text:
        i = chunk_text.index(text)
        return chunk_text[:i], text, chunk_text[i + len(text):], False
    return '', text, '', False


def chunk_hash_matches(unit, chunk_text) -> bool:
    sha = unit.get('source_chunk_sha256')
    return bool(sha and chunk_text and hashlib.sha256(chunk_text.encode('utf-8')).hexdigest() == sha)


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------
def _badge(label, kind):
    return f'<span class="el-badge el-badge-{kind}">{esc(label)}</span>'


def _status_detail(result) -> str:
    """Plain-language detail for withheld answers, from the per-paper attempt outcomes."""
    status = result.get('status')
    if status == 'insufficient_evidence':
        return (f'No passage reached the dense similarity gate (cosine &ge; {fmt(min_cosine(result), 2)}). '
                'This is the expected behaviour for questions the 30 papers do not cover.')
    if status != 'support_check_failed':
        return ''
    last = {}
    for a in result.get('attempts') or []:
        last[a.get('paper_id')] = a.get('status')
    abstained = sum(1 for s in last.values() if s == 'model_abstained')
    unsupported = sum(1 for s in last.values() if s == 'support_check_failed')
    badformat = sum(1 for s in last.values() if s == 'format_failed')
    parts = []
    if abstained:
        parts.append(f'for {abstained} paper(s) the model itself said the passages do not answer the question')
    if unsupported:
        parts.append(f'for {unsupported} paper(s) the final draft was not supported by the evidence spans')
    if badformat:
        parts.append(f'for {badformat} paper(s) the output was not in the required format')
    if not parts:
        return ''
    return 'Outcome by paper: ' + '; '.join(parts) + '.'


def _cite_link(prefix, n, unit):
    target = f'{prefix}-ev-{n}'
    tip = f"{unit.get('paper_id', '')}, p. {unit.get('page', '')}, {unit.get('chunk_id', '')}" if unit else ''
    return (f'<a class="el-cite" href="#{esc(target)}" data-target="{esc(target)}" '
            f'title="{esc(tip)}">[{n}]</a>')


def _answer_html(result, prefix, numbers, units):
    status = result.get('status')
    claims = result.get('claims') or []
    if status == 'answered' and claims:
        rows = []
        for claim in claims:
            cites = ''.join(_cite_link(prefix, numbers[e], units.get(e)) for e in claim.get('evidence_ids') or []
                            if e in numbers)
            rows.append(f'<p class="el-claim">{esc(claim.get("text"))} {cites}</p>')
        return '<div class="el-answer">' + ''.join(rows) + '</div>'
    return f'<div class="el-answer el-answer-withheld"><p>{esc(result.get("answer") or "No answer.")}</p></div>'


def _trim(text, left):
    """Escaped context around a span, cut to about CONTEXT_CHARS at a word boundary."""
    if len(text) <= CONTEXT_CHARS:
        return esc(text)
    if left:
        cut = text[-CONTEXT_CHARS:]
        cut = cut[cut.find(' ') + 1:] if ' ' in cut else cut
        return '&hellip; ' + esc(cut)
    cut = text[:CONTEXT_CHARS]
    cut = cut[:cut.rfind(' ')] if ' ' in cut else cut
    return esc(cut) + ' &hellip;'


def _evidence_card(prefix, n, eid, unit, chunks, papers):
    paper = papers.get(unit.get('paper_id'), {})
    url = safe_url(paper.get('abstract_url')) or safe_url(unit.get('source_url'))
    title = unit.get('title') or paper.get('title') or unit.get('paper_id')
    title_html = (f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(title)}</a>'
                  if url else esc(title))
    chunk_text = chunks.get(unit.get('chunk_id'), '')
    before, span, after, exact = locate_span(unit, chunk_text)
    note = '' if exact else ('<div class="el-note">Source passage not available in this result; '
                             'showing the evidence span only.</div>' if not chunk_text else
                             '<div class="el-note">Span located by text match (offsets differ).</div>')
    authors = paper.get('authors') or []
    by = ''
    if authors:
        by = esc(authors[0].split(',')[0]) + (' et al.' if len(authors) > 1 else '')
        by += f" ({esc(str(paper.get('date', ''))[:4])})" if paper.get('date') else ''
    meta = [f'<span>{esc(unit.get("paper_id"))}</span>']
    if by:
        meta.append(f'<span>{by}</span>')
    meta += [f'<span>page {esc(unit.get("page"))}</span>',
             f'<span>chunk <code>{esc(unit.get("chunk_id"))}</code></span>',
             f'<span>span <code>{esc(eid)}</code></span>',
             f'<span>section label (unverified): {esc(unit.get("section") or "none")}</span>']
    if url:
        meta.append(f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">arXiv</a>')
    return (f'<div class="el-ev" id="{esc(prefix)}-ev-{n}" data-evidence-id="{esc(eid)}">'
            f'<div class="el-ev-head"><span class="el-ev-num">[{n}]</span> {title_html}</div>'
            f'<div class="el-ev-meta">{" &middot; ".join(meta)}</div>'
            f'<div class="el-passage">{_trim(before, left=True)}<mark class="el-span">{esc(span)}</mark>'
            f'{_trim(after, left=False)}</div>'
            + (f'<details class="el-sub"><summary>Show full passage</summary><div class="el-passage">{esc(before)}'
               f'<mark class="el-span el-span-full">{esc(span)}</mark>{esc(after)}</div></details>'
               if len(before) > CONTEXT_CHARS or len(after) > CONTEXT_CHARS else '')
            + f'{note}</div>')


def _score_bar(score, threshold):
    if score is None:
        return '<span class="el-muted">no NLI score</span>'
    pct = max(0.0, min(1.0, float(score))) * 100
    passed = float(score) >= threshold
    return (f'<div class="el-scorewrap"><div class="el-bar"><div class="el-fill {"el-fill-ok" if passed else "el-fill-bad"}" '
            f'style="width:{pct:.1f}%"></div><div class="el-thr" style="left:{threshold * 100:.1f}%"></div></div>'
            f'<span class="el-score">{float(score):.3f} {"&ge;" if passed else "&lt;"} {threshold:.2f}</span></div>')


def _claim_summary(checks, threshold):
    """Why a sentence failed: number of span combinations tried and the best entailment seen."""
    scored = [c['scores'].get('entailment', 0.0) for c in checks if isinstance(c.get('scores'), dict)]
    number_fail = sum(1 for c in checks if c.get('reason') == 'claim_number_absent_from_evidence')
    if any(c.get('accepted') for c in checks):
        chk = next(c for c in checks if c.get('accepted'))
        ent = (chk.get('scores') or {}).get('entailment')
        return (f'supported by {", ".join(esc(e) for e in chk.get("evidence_ids") or [])} '
                f'after {len(checks)} check(s); entailment {fmt(ent)}')
    bits = [f'not supported after {len(checks)} span / span-pair check(s)']
    if scored:
        bits.append(f'best entailment {max(scored):.3f} &lt; {threshold:.2f}')
    if number_fail:
        bits.append(f'{number_fail} check(s) failed because a number in the sentence is not in the span(s)')
    return '; '.join(bits)


def _checking_panel(result, prefix, numbers, units):
    threshold = nli_threshold(result)
    cfg = result.get('config') or {}
    verifier = cfg.get('verifier_model') or 'NLI model'
    out = [f'<p class="el-small">Each answer sentence is compared with the evidence spans by <code>{esc(verifier)}</code>. '
           f'A sentence is accepted only if every number in it also appears in the span(s) and the entailment '
           f'probability is at least <b>{threshold:.2f}</b>. Single spans are tried first, then pairs of spans.</p>']

    claims = result.get('claims') or []
    if claims:
        rows = []
        for i, claim in enumerate(claims, 1):
            chk = accepted_check(result, claim)
            ent = ((chk or {}).get('scores') or {}).get('entailment')
            cites = ' '.join(_cite_link(prefix, numbers[e], units.get(e)) for e in claim.get('evidence_ids') or []
                             if e in numbers)
            joint = ' <span class="el-muted">(pair of spans, checked jointly)</span>' \
                if len(claim.get('evidence_ids') or []) > 1 else ''
            rows.append(f'<tr><td>{i}</td><td>{esc(claim.get("text"))}</td><td>{cites}{joint}</td>'
                        f'<td>{_score_bar(ent, threshold)}</td></tr>')
        out.append('<h5>Accepted sentences</h5><table class="el-table"><thead><tr><th>#</th><th>Sentence</th>'
                   '<th>Evidence</th><th>NLI entailment vs threshold</th></tr></thead><tbody>'
                   + ''.join(rows) + '</tbody></table>')

    attempts = result.get('attempts') or []
    if attempts:
        titles = {u.get('paper_id'): u.get('title') for u in units.values()}
        out.append('<h5>Generation attempts</h5>')
        for a in attempts:
            label, kind, explain = ATTEMPT_STATUS.get(a.get('status'), (a.get('status') or 'unknown', 'neutral', ''))
            by_claim = {}
            for chk in a.get('checks') or []:
                by_claim.setdefault(chk.get('claim'), []).append(chk)
            claim_rows = ''.join(f'<li><span class="el-quote">{esc(c)}</span><br><span class="el-muted">'
                                 f'{_claim_summary(chks, threshold)}</span></li>' for c, chks in by_claim.items())
            if a.get('status') == 'support_check_failed' and by_claim:
                claim_rows += ('<li class="el-muted">Checking stops at the first unsupported sentence; '
                               'later sentences (if any) were not checked.</li>')
            tokens = f'{esc(a.get("input_tokens"))} prompt tokens, {esc(a.get("output_tokens"))} generated'
            if a.get('generation_seconds') is not None:
                tokens += f', {fmt(a.get("generation_seconds"), 1)} s'
            out.append(
                f'<div class="el-attempt"><div class="el-attempt-head">{_badge(label, kind)} '
                f'<b>{esc(a.get("paper_id"))}</b> {esc(short_title(titles.get(a.get("paper_id"))))} '
                f'&middot; attempt {esc(a.get("attempt"))}</div>'
                f'<div class="el-small">{esc(explain)}</div>'
                f'<div class="el-raw-label">Raw model output</div>'
                f'<div class="el-raw">{esc(a.get("raw_generation"))}</div>'
                + (f'<ul class="el-checks">{claim_rows}</ul>' if claim_rows else '')
                + f'<div class="el-muted el-small">{tokens}</div></div>')
    elif result.get('status') == 'insufficient_evidence':
        out.append('<p class="el-small">No generation was attempted because no passage passed the retrieval gate.</p>')

    selected = result.get('selected_units') or []
    if selected:
        rows = ''.join(f'<tr><td><code>{esc(u.get("evidence_id"))}</code></td><td>{esc(u.get("paper_id"))}, '
                       f'p. {esc(u.get("page"))}</td><td>{esc(u.get("text"))}</td></tr>' for u in selected)
        out.append(f'<details class="el-sub"><summary>Evidence spans given to the model ({len(selected)})</summary>'
                   f'<table class="el-table"><thead><tr><th>Span</th><th>Source</th><th>Text</th></tr></thead>'
                   f'<tbody>{rows}</tbody></table></details>')
    return ('<details class="el-panel"><summary>How this answer was checked</summary>'
            f'<div class="el-panel-body">{"".join(out)}</div></details>')


def _passage_rows(candidates, used_chunks, gate, start=1):
    rows = []
    for pos, c in enumerate(candidates, start):
        cos = c.get('cosine_similarity')
        used = c.get('chunk_id') in used_chunks
        boosted = c.get('adjusted_rank_score') is not None and c.get('score') is not None \
            and abs(c['adjusted_rank_score'] - c['score']) > 1e-15
        tags = []
        if used:
            tags.append('<span class="el-tag el-tag-ok">used</span>')
        elif cos is not None and cos < gate:
            tags.append('<span class="el-tag">below gate</span>')
        if boosted:
            tags.append('<span class="el-tag">section boost</span>')
        text = c.get('text') or ''
        rows.append(
            f'<tr class="{"el-row-used" if used else ""}"><td>{pos}</td>'
            f'<td><b>{esc(c.get("paper_id"))}</b> {esc(short_title(c.get("title")))}<br>'
            f'<span class="el-muted">p. {esc(c.get("page"))} &middot; <code>{esc(c.get("chunk_id"))}</code> &middot; '
            f'section label (unverified): {esc(c.get("section") or "none")}</span>'
            f'<details class="el-snip"><summary>{esc(text[:220])}{"&hellip;" if len(text) > 220 else ""}</summary>'
            f'<div class="el-passage">{esc(text)}</div></details></td>'
            f'<td>{fmt(c.get("bm25_rank"))}</td><td>{fmt(c.get("dense_rank"))}</td>'
            f'<td>{fmt(cos)}</td><td>{fmt(c.get("adjusted_rank_score", c.get("score")), 4)}</td>'
            f'<td>{"".join(tags)}</td></tr>')
    return ''.join(rows)


def _retrieval_panel(result):
    entries = result.get('retrieval') or []
    if not entries:
        return ''
    gate = min_cosine(result)
    used_chunks = {u.get('chunk_id') for u in result.get('selected_units') or []}
    head = ('<thead><tr><th>#</th><th>Passage</th><th>BM25 rank</th><th>Dense rank</th>'
            '<th>Cosine</th><th>RRF score</th><th></th></tr></thead>')
    body = [f'<p class="el-small">Hybrid retrieval: BM25 keyword ranking and BGE dense ranking are fused with '
            f'reciprocal rank fusion (RRF). Passages need dense cosine &ge; {gate:.2f}; the first 6 that pass '
            f'(at most 3 papers) supply the evidence spans. "&ndash;" means the passage was not in that ranker\'s '
            f'candidate list. Section labels were extracted automatically and are unverified.</p>']
    total = 0
    for e in entries:
        cands = e.get('candidates') or []
        total += len(cands)
        q = f'<div class="el-small">Query{" for " + esc(e.get("paper_id")) if e.get("paper_id") else ""}: ' \
            f'<span class="el-quote">{esc(e.get("retrieval_query"))}</span></div>'
        top = _passage_rows(cands[:TOP_PASSAGES_VISIBLE], used_chunks, gate)
        body.append(q + f'<table class="el-table el-ret">{head}<tbody>{top}</tbody></table>')
        if len(cands) > TOP_PASSAGES_VISIBLE:
            rest = _passage_rows(cands[TOP_PASSAGES_VISIBLE:], used_chunks, gate, start=TOP_PASSAGES_VISIBLE + 1)
            body.append(f'<details class="el-sub"><summary>Show {len(cands) - TOP_PASSAGES_VISIBLE} more</summary>'
                        f'<table class="el-table el-ret">{head}<tbody>{rest}</tbody></table></details>')
    return (f'<details class="el-panel"><summary>Retrieved passages ({total})</summary>'
            f'<div class="el-panel-body">{"".join(body)}</div></details>')


# ---------------------------------------------------------------------------
# Public renderers
# ---------------------------------------------------------------------------
def render_result(result: dict, papers: dict | None = None, prefix: str = 'a',
                  title: str | None = None, meta: str | None = None) -> str:
    """Render one pipeline result (saved-file schema) as an HTML card."""
    papers = papers or {}
    prefix = re.sub(r'[^A-Za-z0-9_-]', '', prefix) or 'a'
    status = result.get('status')
    label, kind, explain = STATUS.get(status, (f'Status: {status}', 'neutral', ''))
    if status == 'answered':
        explain = explain.replace('the threshold', f'the threshold ({nli_threshold(result):.2f})')
    detail = _status_detail(result)
    numbers = citation_numbers(result)
    units = units_by_id(result)
    chunks = chunk_texts(result)

    head = ''
    if title or meta:
        head = (f'<div class="el-card-head"><div class="el-card-title">{esc(title or "")}</div>'
                f'<div class="el-muted el-small">{esc(meta or "")}</div></div>')
    status_html = (f'<div class="el-status el-status-{kind}">{_badge(label, kind)}'
                   f'<div class="el-status-text">{esc(explain)}'
                   + (f'<br><span class="el-muted">{detail}</span>' if detail else '') + '</div></div>')
    evidence = ''
    if numbers:
        cards = ''.join(_evidence_card(prefix, n, eid, units.get(eid, {'evidence_id': eid, 'text': ''}), chunks, papers)
                        for eid, n in numbers.items())
        evidence = (f'<div class="el-evidence"><div class="el-section-label">Cited evidence '
                    f'<span class="el-muted">(highlighted: the exact span the checker accepted)</span></div>{cards}</div>')
    m = (meta or '').lower()
    variant = ' el-card-ft' if ('adapter:' in m or 'fine-tuned' in (title or '').lower()) else ' el-card-base'
    return (f'<div class="el-card{variant}" data-prefix="{esc(prefix)}">{head}{status_html}'
            f'{_answer_html(result, prefix, numbers, units)}{evidence}'
            f'{_checking_panel(result, prefix, numbers, units)}{_retrieval_panel(result)}</div>')


def render_question(question: str, qid: str | None = None, note: str | None = None) -> str:
    tag = f'<span class="el-qid">{esc(qid)}</span> ' if qid else ''
    extra = f'<div class="el-muted el-small">{esc(note)}</div>' if note else ''
    return f'<div class="el-question">{tag}{esc(question)}{extra}</div>'


def render_reference(qrec: dict | None) -> str:
    if not qrec:
        return ''
    answerable = qrec.get('answerable') == 'yes'
    expect = ('Answerable from the papers.' if answerable else
              'Not answerable from the papers: the correct behaviour is to withhold an answer.')
    gold = qrec.get('gold_chunk_ids') or ''
    gold = ', '.join(gold) if isinstance(gold, list) else gold
    return (f'<div class="el-reference"><div class="el-section-label">Reference answer '
            f'<span class="el-muted">(evaluation set, {esc(qrec.get("review_status", "reviewed")).replace("_", " ")}; '
            f'never shown to the model; use it to judge the answers below)</span></div>'
            f'<p>{esc(qrec.get("reference_answer"))}</p>'
            f'<div class="el-muted el-small">Split: {esc(qrec.get("split"))} &middot; kind: {esc(qrec.get("kind"))} '
            f'&middot; {esc(expect)}' + (f' &middot; gold chunk(s): <code>{esc(gold)}</code>' if gold else '')
            + '</div></div>')


def render_message(text: str, kind: str = 'neutral') -> str:
    return f'<div class="el-message el-message-{esc(kind)}">{esc(text)}</div>'


CSS = """
:root{--el-ink:#0f172a;--el-ink2:#334155;--el-mute:#64748b;--el-line:#e2e8f0;--el-soft:#f8fafc;
      --el-accent:#4f46e5;--el-accent-soft:#eef2ff;--el-ok:#15803d;--el-ok-soft:#ecfdf3;--el-warn:#b45309;--el-warn-soft:#fffbeb;
      --el-base:#2563eb;--el-ft:#7c3aed}
.el-card{position:relative;border:1px solid var(--el-line);border-radius:16px;padding:22px 24px 20px;background:#fff;color:var(--el-ink);
  line-height:1.6;box-shadow:0 1px 2px rgba(15,23,42,.04),0 8px 24px -12px rgba(15,23,42,.12);overflow:hidden}
.el-card::before{content:"";position:absolute;left:0;right:0;top:0;height:4px;background:linear-gradient(90deg,#64748b,#94a3b8)}
.el-card-base::before{background:linear-gradient(90deg,#2563eb,#38bdf8)}
.el-card-ft::before{background:linear-gradient(90deg,#7c3aed,#db2777)}
.el-card-head{border-bottom:1px solid var(--el-line);margin:0 0 16px;padding-bottom:12px}
.el-card-title{font-weight:700;font-size:1.12em;letter-spacing:-.01em;display:flex;align-items:center;gap:8px}
.el-card-title::before{content:"";width:10px;height:10px;border-radius:50%;background:#94a3b8}
.el-card-base .el-card-title::before{background:var(--el-base)}
.el-card-ft .el-card-title::before{background:var(--el-ft)}
.el-muted{color:var(--el-mute)}
.el-small{font-size:.87em}
.el-badge{display:inline-flex;align-items:center;gap:6px;font-size:.8em;font-weight:700;padding:4px 12px;border-radius:999px;white-space:nowrap;border:1px solid transparent;letter-spacing:.01em}
.el-badge::before{display:inline-grid;place-items:center;width:16px;height:16px;border-radius:50%;font-size:.8em;color:#fff;font-weight:800}
.el-badge-ok{background:var(--el-ok-soft);color:var(--el-ok);border-color:#bbf7d0}
.el-badge-ok::before{content:"\\2713";background:var(--el-ok)}
.el-badge-warn{background:var(--el-warn-soft);color:var(--el-warn);border-color:#fde68a}
.el-badge-warn::before{content:"!";background:#d97706}
.el-badge-bad{background:#fef2f2;color:#b91c1c;border-color:#fecaca}
.el-badge-bad::before{content:"\\00d7";background:#dc2626}
.el-badge-neutral{background:#f1f5f9;color:var(--el-ink2);border-color:#cbd5e1}
.el-badge-neutral::before{content:"\\2013";background:#64748b}
.el-status{display:flex;gap:14px;align-items:flex-start;padding:12px 14px;border-radius:12px;margin-bottom:16px;border:1px solid transparent}
.el-status-ok{background:var(--el-ok-soft);border-color:#dcfce7}
.el-status-warn{background:var(--el-warn-soft);border-color:#fef3c7}
.el-status-bad{background:#fef2f2;border-color:#fee2e2}
.el-status-neutral{background:var(--el-soft);border-color:var(--el-line)}
.el-status-text{font-size:.9em;color:var(--el-ink2)}
.el-answer{font-size:1.12em;margin:6px 0 18px;padding:14px 18px;background:linear-gradient(180deg,#fafaff,#fff);border-left:4px solid var(--el-accent);border-radius:0 12px 12px 0}
.el-card-base .el-answer{border-left-color:var(--el-base)}
.el-card-ft .el-answer{border-left-color:var(--el-ft)}
.el-answer p{margin:0 0 8px}
.el-answer p:last-child{margin-bottom:0}
.el-answer-withheld{background:var(--el-soft);border-left-color:#cbd5e1 !important}
.el-answer-withheld p{color:var(--el-mute);font-style:italic}
a.el-cite{display:inline-flex;align-items:center;justify-content:center;min-width:22px;height:20px;font-size:.72em;font-weight:700;color:var(--el-accent);
  background:var(--el-accent-soft);border:1px solid #c7d2fe;text-decoration:none;padding:0 6px;margin:0 1px;border-radius:999px;cursor:pointer;vertical-align:2px;transition:all .15s}
a.el-cite:hover{background:var(--el-accent);color:#fff;border-color:var(--el-accent);transform:translateY(-1px)}
.el-section-label{font-weight:700;font-size:.82em;margin:8px 0 10px;text-transform:uppercase;letter-spacing:.06em;color:var(--el-ink2)}
.el-section-label .el-muted{text-transform:none;letter-spacing:0;font-weight:500}
.el-ev{border:1px solid var(--el-line);border-left:4px solid #cbd5e1;border-radius:12px;padding:12px 14px;margin-bottom:12px;scroll-margin:90px;transition:box-shadow .3s,border-color .3s;background:#fff}
.el-ev:hover{box-shadow:0 4px 16px -8px rgba(15,23,42,.18)}
.el-ev:target,.el-ev.el-flash{border-left-color:var(--el-accent);box-shadow:0 0 0 3px #c7d2fe;animation:elflash 1.6s ease-out}
@keyframes elflash{0%{background:#eef2ff}100%{background:#fff}}
.el-ev-head{font-weight:650}
.el-ev-head a{color:var(--el-ink);text-decoration:none}
.el-ev-head a:hover{color:var(--el-accent);text-decoration:underline}
.el-ev-num{display:inline-flex;align-items:center;justify-content:center;min-width:24px;height:22px;border-radius:999px;background:var(--el-accent);color:#fff;font-size:.78em;margin-right:6px;padding:0 6px}
.el-ev-meta{font-size:.8em;color:var(--el-mute);margin:4px 0 10px}
.el-passage{font-size:.9em;color:var(--el-ink2);background:var(--el-soft);border-radius:8px;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6}
mark.el-span{background:linear-gradient(180deg,transparent 35%,#fde68a 35%);color:var(--el-ink);padding:1px 1px}
.el-note{font-size:.8em;color:var(--el-warn);margin-top:4px}
details.el-panel{border:1px solid var(--el-line);border-radius:12px;margin-top:12px;background:#fff;overflow:hidden}
details.el-panel>summary{cursor:pointer;padding:11px 14px;font-weight:650;font-size:.92em;background:var(--el-soft);list-style:none;display:flex;align-items:center;gap:8px}
details.el-panel>summary::-webkit-details-marker{display:none}
details.el-panel>summary::before{content:"\\25B8";color:var(--el-accent);transition:transform .2s}
details.el-panel[open]>summary::before{transform:rotate(90deg)}
details.el-panel>summary:hover{background:var(--el-accent-soft)}
details.el-panel[open]>summary{border-bottom:1px solid var(--el-line)}
.el-panel-body{padding:12px 14px}
.el-panel-body h5{margin:14px 0 6px;font-size:.9em}
details.el-sub{margin-top:10px}
details.el-sub>summary{cursor:pointer;font-size:.86em;color:var(--el-accent);font-weight:600}
details.el-snip>summary{cursor:pointer;font-size:.85em;color:var(--el-ink2);list-style:none}
details.el-snip>summary::-webkit-details-marker{display:none}
details.el-snip[open]>summary{display:none}
.el-table{width:100%;border-collapse:separate;border-spacing:0;font-size:.85em;margin-top:6px}
.el-table th{text-align:left;font-weight:650;color:var(--el-ink2);background:var(--el-soft);border-bottom:1px solid var(--el-line);padding:7px 8px}
.el-table th:first-child{border-radius:8px 0 0 0}.el-table th:last-child{border-radius:0 8px 0 0}
.el-table td{border-bottom:1px solid #f1f5f9;padding:7px 8px;vertical-align:top}
.el-table tr:hover td{background:#fafbff}
.el-row-used td{background:#f0fdf4}
.el-tag{display:inline-block;font-size:.75em;font-weight:600;padding:1px 8px;border-radius:999px;background:#f1f5f9;color:var(--el-ink2);margin:1px 2px;white-space:nowrap}
.el-tag-ok{background:#dcfce7;color:var(--el-ok)}
.el-scorewrap{display:flex;align-items:center;gap:8px;min-width:170px}
.el-bar{position:relative;flex:1;height:8px;background:#f1f5f9;border-radius:999px;min-width:80px}
.el-fill{position:absolute;left:0;top:0;bottom:0;border-radius:999px}
.el-fill-ok{background:linear-gradient(90deg,#22c55e,#15803d)}
.el-fill-bad{background:linear-gradient(90deg,#fb923c,#c2410c)}
.el-thr{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--el-ink);border-radius:1px}
.el-score{font-size:.84em;white-space:nowrap;font-variant-numeric:tabular-nums;font-weight:600}
.el-attempt{border:1px solid var(--el-line);border-radius:10px;padding:10px 12px;margin-bottom:10px}
.el-attempt-head{margin-bottom:6px}
.el-raw-label{font-size:.72em;color:var(--el-mute);margin-top:8px;text-transform:uppercase;letter-spacing:.06em;font-weight:700}
.el-raw{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.83em;background:#0f172a;color:#e2e8f0;border-radius:8px;padding:8px 10px;white-space:pre-wrap;overflow-wrap:anywhere;margin-top:4px}
.el-checks{margin:8px 0 4px 18px;padding:0;font-size:.86em}
.el-quote{font-style:italic}
.el-question{font-size:1.35em;font-weight:700;letter-spacing:-.015em;padding:6px 2px 4px;color:var(--el-ink);line-height:1.35}
.el-qid{display:inline-block;font-size:.6em;font-weight:700;color:var(--el-accent);background:var(--el-accent-soft);border:1px solid #c7d2fe;border-radius:999px;padding:2px 10px;margin-right:8px;vertical-align:middle;letter-spacing:.02em}
.el-reference{border:1px solid #bbf7d0;border-left:4px solid #16a34a;border-radius:12px;padding:12px 16px;background:linear-gradient(180deg,#f0fdf4,#fff);color:var(--el-ink)}
.el-reference p{margin:2px 0 6px}
.el-message{border:1px dashed #cbd5e1;border-radius:14px;padding:28px 18px;color:var(--el-mute);background:var(--el-soft);text-align:center}
.el-message-warn{background:var(--el-warn-soft);border:1px solid #fde68a;color:var(--el-warn);text-align:left;padding:14px 16px}
.el-footer{font-size:.82em;color:var(--el-mute);border-top:1px solid var(--el-line);padding-top:12px;margin-top:10px}
code{font-size:.9em;background:#f1f5f9;padding:1px 5px;border-radius:4px}
"""

# Delegated click handler: scroll to and flash the cited evidence card, opening any closed <details>.
CITE_JS = """
element.addEventListener('click', function (ev) {
  var a = ev.target.closest ? ev.target.closest('a.el-cite') : null;
  if (!a) return;
  var id = a.getAttribute('data-target');
  var t = id ? document.getElementById(id) : null;
  if (!t) return;
  ev.preventDefault();
  for (var p = t.parentElement; p; p = p.parentElement) { if (p.tagName === 'DETAILS') p.open = true; }
  t.scrollIntoView({behavior: 'smooth', block: 'center'});
  t.classList.remove('el-flash'); void t.offsetWidth; t.classList.add('el-flash');
});
"""
