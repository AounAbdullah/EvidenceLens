"""Replay tests for the reconstructed baseline_v4 pipeline (phase2_rag/rag_v4.py).

Fast tests use only saved outputs and the corpus. Tests needing the BGE index or the
DeBERTa NLI verifier are skipped when those models are not in the local HF cache.
Full 60-file replay: python tools/replay/replay_v4.py
"""
import glob
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase2_rag import rag_v4  # noqa: E402

FILES = sorted(glob.glob(str(ROOT / 'frozen/baseline_3b/Q*.json'))) + \
    sorted(glob.glob(str(ROOT / 'frozen/model_selection/Qwen__*/Q*.json')))
UNIT_KEYS = ['paper_id', 'title', 'chunk_id', 'section', 'page', 'text', 'start_char', 'end_char',
             'source_chunk_sha256', 'evidence_id']


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def all_saved():
    return [json.loads(Path(f).read_text(encoding='utf-8')) for f in FILES]


def cached(repo, revision, filename='config.json'):
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(repo, filename, revision=revision), str)
    except Exception:
        return False


HAS_NLI = cached(rag_v4.NLI_MODEL, rag_v4.NLI_REVISION)
HAS_BGE = cached('BAAI/bge-small-en-v1.5', '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a') and \
    (ROOT / 'data/hybrid_index/metadata.json').exists()
needs_nli = pytest.mark.skipif(not HAS_NLI, reason='NLI verifier not in local HF cache')
needs_bge = pytest.mark.skipif(not HAS_BGE, reason='BGE model or hybrid index not available')


@pytest.fixture(scope='module')
def saved():
    assert len(FILES) == 60
    return all_saved()


@pytest.fixture(scope='module')
def chunk_text():
    rows = [json.loads(x) for x in (ROOT / 'data/processed_v2/chunks.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    return {r['chunk_id']: r for r in rows}


def test_attempt1_prompt_sha_all_83(saved):
    """Attempt-1 prompts reproduce all 83 saved prompt_sha256 values."""
    n = ok = 0
    for d in saved:
        for a in d['attempts']:
            if a['attempt'] != 1:
                continue
            units = [u for u in d['selected_units'] if u['paper_id'] == a['paper_id']]
            msgs = rag_v4.build_messages(d['question'], units[0]['title'], [u['text'] for u in units])
            n += 1
            ok += rag_v4.sha256(rag_v4.render_chat(msgs)) == a['prompt_sha256']
    assert (ok, n) == (83, 83)


def test_number_check_all_saved_checks(saved):
    """All 1056 saved check records agree with the number-check rule."""
    n = ok = 0
    for d in saved:
        for a in d['attempts']:
            for c in a['checks']:
                n += 1
                absent = c['reason'] == 'claim_number_absent_from_evidence'
                ok += rag_v4.numbers_supported(c['claim'], c['sources']) != absent
    assert (ok, n) == (1056, 1056)


def test_generation_parsing_matches_saved_status(saved):
    for d in saved:
        for a in d['attempts']:
            status, claims = rag_v4.parse_generation(a['raw_generation'], a['hit_token_cap'])
            if a['status'] in ('model_abstained', 'format_failed'):
                assert status == a['status'], a['raw_generation']
            else:
                assert status == 'ok' and claims == [a['raw_generation'].strip()]
                assert all(c['claim'] == claims[0] for c in a['checks'])


def test_units_reproduced_from_saved_gated_chunks(saved, chunk_text):
    """Segmentation + overlap ranking reproduce all 644 saved units (given saved retrieval)."""
    for d in saved:
        gated = rag_v4.gate(d['retrieval'])
        units = rag_v4.select_units(gated, {k: v['text'] for k, v in chunk_text.items()}) if gated else []
        assert [tuple(u[k] for k in UNIT_KEYS) for u in units] == \
            [tuple(u[k] for k in UNIT_KEYS) for u in d['selected_units']], d['question']


def test_section_boost_reproduced(saved):
    for d in saved:
        for c in d['retrieval'][0]['candidates']:
            expected = c['score'] * rag_v4.SECTION_BOOST if rag_v4.section_boosted(d['question'], c['section']) else c['score']
            assert abs(expected - c['adjusted_rank_score']) < 1e-12


def test_citation_and_answer_format(saved):
    for d in saved:
        if d['status'] != 'answered':
            assert d['answer'] in (rag_v4.REFUSAL_RETRIEVAL, rag_v4.REFUSAL_UNVERIFIED)
            continue
        units = {u['evidence_id']: u for u in d['selected_units']}
        answer = '\n\n'.join(f"{c['text']} {rag_v4.citation(units, c['evidence_ids'])}" for c in d['claims'])
        assert answer == d['answer']


@needs_bge
@pytest.mark.parametrize('rel', ['frozen/baseline_3b/Q01.json', 'frozen/baseline_3b/Q02.json',
                                 'frozen/baseline_3b/Q38.json',
                                 'frozen/model_selection/Qwen__Qwen2.5-3B-Instruct/Q36.json'])
def test_retrieval_replay(rel):
    d = load(rel)
    engine = rag_v4.get_engine()
    entries = rag_v4.build_retrieval(engine, d['question'], d['paper_ids'])
    s, m = d['retrieval'][0]['candidates'], entries[0]['candidates']
    assert [c['chunk_id'] for c in s] == [c['chunk_id'] for c in m]
    for a, b in zip(s, m):
        assert (a['rank'], a['bm25_rank'], a['dense_rank']) == (b['rank'], b['bm25_rank'], b['dense_rank'])
        assert abs(a['adjusted_rank_score'] - b['adjusted_rank_score']) < 1e-12
        assert abs(a['cosine_similarity'] - b['cosine_similarity']) < 1e-5


@needs_nli
@pytest.mark.parametrize('rel,pid', [('frozen/baseline_3b/Q01.json', 'P001'),
                                     ('frozen/baseline_3b/Q28.json', 'P028')])
def test_nli_scores_match_saved(rel, pid):
    """Q28 exercises the ligature/[UNK] tokenizer behaviour of transformers 5.6.0."""
    d = load(rel)
    v = rag_v4.get_verifier()
    a = next(a for a in d['attempts'] if a['paper_id'] == pid and a['checks'])
    for c in a['checks']:
        if not c.get('scores'):
            continue
        sc = v.scores(rag_v4.premise(c['sources']), c['claim'])
        assert max(abs(sc[k] - c['scores'][k]) for k in sc) < 1e-3
        assert (sc['entailment'] >= rag_v4.NLI_THRESHOLD) == c['accepted']


@needs_nli
@needs_bge
@pytest.mark.parametrize('rel', ['frozen/baseline_3b/Q01.json', 'frozen/baseline_3b/Q16.json',
                                 'frozen/model_selection/Qwen__Qwen2.5-3B-Instruct/Q36.json'])
def test_end_to_end_replay(rel):
    d = load(rel)
    gen = rag_v4.ReplayGenerator(d)
    out = rag_v4.run_question(d['question'], gen, d['paper_ids'], d.get('question_id'))
    assert (out['status'], out['reason'], out['answer']) == (d['status'], d['reason'], d['answer'])
    assert out['claims'] == d['claims']
    assert [(a['paper_id'], a['attempt'], a['status']) for a in out['attempts']] == \
        [(a['paper_id'], a['attempt'], a['status']) for a in d['attempts']]
    assert all(ok for _, attempt, ok in gen.prompt_matches if attempt == 1)
    assert set(out) - {'question_id'} == set(d) - {'question_id'}
