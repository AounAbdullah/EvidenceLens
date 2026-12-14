"""Shared helpers for the EvidenceLens instruction-dataset tools (v1 audit, v2 build, checks)."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / 'data' / 'processed_v2' / 'chunks.jsonl'
PAPERS = ROOT / 'data' / 'papers.json'
EVAL = ROOT / 'evaluation' / 'reviewed_questions_final.json'
SYSTEM_SHA256 = '29145892ebd73b8d64f14a7357576aa8f29e35a5da8b16db52a10cc1f4f7b303'
REFUSAL = 'INSUFFICIENT_EVIDENCE'
HOLDOUT_PAPERS = ('P005', 'P012', 'P020')
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
EMBED_REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_chunks():
    rows = [json.loads(l) for l in CHUNKS.read_text(encoding='utf-8').splitlines() if l.strip()]
    return {r['chunk_id']: r for r in rows}


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_eval():
    return json.loads(EVAL.read_text(encoding='utf-8'))


def norm(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


STOP = set('a an the is are was were be been to of in on for and or with by from what which how does do did this that these those it its as at '
           'paper model models used use uses using reported report reports their each into than other'.split())


def content_words(text):
    return {w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in STOP and len(w) > 2}


def numbers(text):
    return set(re.findall(r'\d+(?:[.,]\d+)?', text))


def sentence_spans(text):
    """Return (start, end) offsets of sentence-like units in a chunk.

    A boundary is '.', '?' or '!' followed by whitespace and an upper-case letter, digit or
    opening bracket/quote. Abbreviation-like cases ('et al.', 'e.g.', 'i.e.', 'Fig.', 'Eq.',
    'vs.', 'No.') are not treated as boundaries.
    """
    spans = []
    start = 0
    n = len(text)
    while start < n and text[start].isspace():
        start += 1
    for m in re.finditer(r'[.?!]["”)]?\s+(?=[A-Z0-9(\[“"])', text):
        end = m.start() + 1
        prev = text[max(0, end - 7):end].lower()
        if re.search(r'(et al\.|e\.g\.|i\.e\.|fig\.|eq\.|vs\.|no\.|sec\.|tab\.|cf\.)$', prev):
            continue
        if re.search(r'\b[A-Z]\.$', text[max(0, end - 3):end]):  # initials
            continue
        if end - start >= 1:
            spans.append((start, end))
        start = m.end()
    if start < n:
        e = n
        while e > start and text[e - 1].isspace():
            e -= 1
        if e > start:
            spans.append((start, e))
    return spans


def boundary_flags(chunk_text, start, end):
    """Flags describing whether an excerpt starts/ends at a clean boundary."""
    flags = []
    s, e = chunk_text[start:end], chunk_text
    if start > 0 and (e[start - 1].isalnum()):
        flags.append('starts_mid_token')
    if end < len(e) and e[end].isalnum() and (s[-1:].isalnum()):
        flags.append('ends_mid_token')
    if s[:1].islower():
        flags.append('starts_lowercase')
    if s.rstrip()[-1:] not in '.?!)"”:;' and end < len(e):
        flags.append('no_terminal_punct')
    return flags


def build_user(question, paper_title, passages):
    return json.dumps({'question': question, 'paper': paper_title, 'passages': passages}, ensure_ascii=False)
