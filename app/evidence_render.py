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
    return (f'<div class="el-card" data-prefix="{esc(prefix)}">{head}{status_html}'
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
.el-card{border:1px solid #d9dde3;border-radius:10px;padding:18px 20px;background:#fff;color:#1f2933;line-height:1.55}
.el-card-head{border-bottom:1px solid #eceff3;margin:-4px 0 14px;padding-bottom:10px}
.el-card-title{font-weight:600;font-size:1.05em}
.el-muted{color:#66717e}
.el-small{font-size:.88em}
.el-badge{display:inline-block;font-size:.82em;font-weight:600;padding:2px 10px;border-radius:999px;white-space:nowrap;border:1px solid transparent}
.el-badge-ok{background:#e6f4ea;color:#1e6b34;border-color:#b7dfc3}
.el-badge-warn{background:#fdf3e1;color:#8a5300;border-color:#f0d49c}
.el-badge-bad{background:#fbe9e9;color:#9b1c1c;border-color:#f0c1c1}
.el-badge-neutral{background:#eef1f5;color:#3e4a59;border-color:#d6dce4}
.el-status{display:flex;gap:12px;align-items:flex-start;padding:10px 12px;border-radius:8px;margin-bottom:14px}
.el-status-ok{background:#f5fbf7}
.el-status-warn{background:#fffaf0}
.el-status-neutral{background:#f6f8fa}
.el-status-text{font-size:.92em}
.el-answer{font-size:1.06em;margin:4px 0 16px}
.el-answer p{margin:0 0 8px}
.el-answer-withheld p{color:#4a5562;font-style:italic}
a.el-cite{display:inline-block;font-size:.82em;font-weight:600;color:#1d4ed8;text-decoration:none;padding:0 3px;border-radius:4px;cursor:pointer}
a.el-cite:hover{background:#e0e8fb}
.el-section-label{font-weight:600;font-size:.92em;margin:6px 0 8px}
.el-ev{border:1px solid #e3e7ec;border-left:4px solid #9aa5b1;border-radius:8px;padding:10px 12px;margin-bottom:10px;scroll-margin:80px;transition:box-shadow .3s}
.el-ev:target,.el-ev.el-flash{border-left-color:#1d4ed8;box-shadow:0 0 0 3px #c7d6fb;animation:elflash 1.6s ease-out}
@keyframes elflash{0%{background:#e8efff}100%{background:transparent}}
.el-ev-head{font-weight:600}
.el-ev-head a{color:#1f2933}
.el-ev-num{color:#1d4ed8;margin-right:4px}
.el-ev-meta{font-size:.82em;color:#66717e;margin:2px 0 8px}
.el-passage{font-size:.9em;color:#3e4a59;background:#fafbfc;border-radius:6px;padding:8px 10px;white-space:pre-wrap;overflow-wrap:anywhere}
mark.el-span{background:#fff1b8;color:#1f2933;padding:1px 0;border-bottom:2px solid #e0b100}
.el-note{font-size:.8em;color:#8a5300;margin-top:4px}
details.el-panel{border:1px solid #e3e7ec;border-radius:8px;margin-top:12px}
details.el-panel>summary{cursor:pointer;padding:9px 12px;font-weight:600;font-size:.93em;background:#f6f8fa;border-radius:8px}
details.el-panel[open]>summary{border-bottom:1px solid #e3e7ec;border-radius:8px 8px 0 0}
.el-panel-body{padding:10px 12px}
.el-panel-body h5{margin:12px 0 6px;font-size:.92em}
details.el-sub{margin-top:10px}
details.el-sub>summary{cursor:pointer;font-size:.88em;color:#1d4ed8}
details.el-snip>summary{cursor:pointer;font-size:.85em;color:#3e4a59;list-style:none}
details.el-snip>summary::-webkit-details-marker{display:none}
details.el-snip[open]>summary{display:none}
.el-table{width:100%;border-collapse:collapse;font-size:.86em;margin-top:6px}
.el-table th{text-align:left;font-weight:600;color:#3e4a59;border-bottom:1px solid #d9dde3;padding:5px 6px}
.el-table td{border-bottom:1px solid #eef0f3;padding:6px;vertical-align:top}
.el-row-used{background:#f5fbf7}
.el-tag{display:inline-block;font-size:.78em;padding:0 6px;border-radius:4px;background:#eef1f5;color:#3e4a59;margin:1px 2px;white-space:nowrap}
.el-tag-ok{background:#e6f4ea;color:#1e6b34}
.el-scorewrap{display:flex;align-items:center;gap:8px;min-width:170px}
.el-bar{position:relative;flex:1;height:8px;background:#eef1f5;border-radius:4px;min-width:80px}
.el-fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.el-fill-ok{background:#3f9a5d}
.el-fill-bad{background:#c2410c}
.el-thr{position:absolute;top:-3px;bottom:-3px;width:2px;background:#1f2933}
.el-score{font-size:.85em;white-space:nowrap;font-variant-numeric:tabular-nums}
.el-attempt{border:1px solid #eceff3;border-radius:8px;padding:8px 10px;margin-bottom:8px}
.el-attempt-head{margin-bottom:4px}
.el-raw-label{font-size:.78em;color:#66717e;margin-top:6px;text-transform:uppercase;letter-spacing:.04em}
.el-raw{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.84em;background:#f6f8fa;border-radius:6px;padding:6px 8px;white-space:pre-wrap;overflow-wrap:anywhere}
.el-checks{margin:6px 0 4px 18px;padding:0;font-size:.86em}
.el-quote{font-style:italic}
.el-question{font-size:1.15em;font-weight:600;padding:4px 2px 2px;color:#1f2933}
.el-qid{display:inline-block;font-size:.75em;font-weight:600;color:#3e4a59;background:#eef1f5;border-radius:4px;padding:1px 7px;margin-right:6px;vertical-align:middle}
.el-reference{border:1px dashed #b9c2cc;border-radius:8px;padding:10px 14px;background:#fbfcfd;color:#1f2933}
.el-reference p{margin:2px 0 6px}
.el-message{border:1px solid #d9dde3;border-radius:8px;padding:14px 16px;color:#3e4a59;background:#f6f8fa}
.el-message-warn{background:#fffaf0;border-color:#f0d49c;color:#8a5300}
.el-footer{font-size:.84em;color:#66717e;border-top:1px solid #e3e7ec;padding-top:10px;margin-top:8px}
code{font-size:.92em}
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
