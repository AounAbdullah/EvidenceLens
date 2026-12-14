"""Render saved results to HTML without launching a server; check that citations map to evidence spans."""
import html
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import evidence_render as R  # noqa: E402

SAVED = sorted((ROOT / 'frozen' / 'baseline_3b').glob('Q*.json')) + \
    sorted((ROOT / 'frozen' / 'model_selection').glob('*/Q*.json'))
PAPERS = R.load_papers(ROOT)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def first_with(status):
    for f in SAVED:
        d = load(f)
        if d['status'] == status:
            return d
    pytest.skip(f'no saved result with status {status}')


def test_answered_citations_point_to_existing_highlighted_spans():
    result = load(ROOT / 'frozen' / 'baseline_3b' / 'Q01.json')
    out = R.render_result(result, PAPERS, prefix='t')
    units = {u['evidence_id']: u for u in result['selected_units']}
    numbers = R.citation_numbers(result)
    assert numbers, 'answered result should have citations'

    targets = set(re.findall(r'class="el-cite" href="#([^"]+)"', out))
    cards = dict(re.findall(r'<div class="el-ev" id="([^"]+)" data-evidence-id="([^"]+)"', out))
    assert targets == set(cards), 'every citation link must have exactly one evidence card and vice versa'
    for eid, n in numbers.items():
        assert cards[f't-ev-{n}'] == eid
        assert eid in units, 'cited evidence id must exist among the selected spans'
    # each card highlights the exact span text inside its passage
    for card_id, eid in cards.items():
        block = out.split(f'id="{card_id}"', 1)[1].split('<div class="el-ev"', 1)[0]
        marked = re.findall(r'<mark class="el-span[^"]*">(.*?)</mark>', block, flags=re.S)
        assert marked and all(m == R.esc(units[eid]['text']) for m in marked)
        assert 'section label (unverified)' in block
        assert 'https://arxiv.org/abs/' in block
    for claim in result['claims']:
        assert R.esc(claim['text']) in out
    assert 'Answered' in out and 'How this answer was checked' in out and 'Retrieved passages' in out


def test_all_saved_results_render_and_cited_spans_are_exact():
    for f in SAVED:
        result = load(f)
        out = R.render_result(result, PAPERS, prefix='x')
        assert R.STATUS[result['status']][0] in out
        chunks = R.chunk_texts(result)
        units = R.units_by_id(result)
        for claim in result['claims']:
            for eid in claim['evidence_ids']:
                u = units[eid]
                _, span, _, exact = R.locate_span(u, chunks.get(u['chunk_id'], ''))
                assert exact and span == u['text'], (f.name, eid)
                assert R.chunk_hash_matches(u, chunks[u['chunk_id']]), (f.name, eid)
                assert R.accepted_check(result, claim) is not None, (f.name, claim['text'])


def test_withheld_statuses_have_no_citations():
    for status in ('support_check_failed', 'insufficient_evidence'):
        out = R.render_result(first_with(status), PAPERS, prefix='w')
        assert 'Withheld' in out
        assert 'class="el-cite"' not in out


def test_untrusted_text_is_escaped():
    result = load(ROOT / 'frozen' / 'baseline_3b' / 'Q01.json')
    evil = '<script>alert(1)</script> ${x} `y` <img src=x onerror=alert(1)>'
    result = json.loads(json.dumps(result))
    result['claims'][0]['text'] = evil
    result['selected_units'][0]['text'] = evil
    result['retrieval'][0]['candidates'][0]['text'] = evil
    result['retrieval'][0]['candidates'][0]['title'] = evil
    out = R.render_result(result, PAPERS, prefix='e')
    assert '<script' not in out and '<img' not in out and '${' not in out and '`' not in out
    assert html.escape('<script>') in out
