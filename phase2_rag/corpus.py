"""Milestone 1: download, inspect, chunk and keyword-search papers. No LLM yet."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())

def download(limit):
    """Resume safely: only accept PDF responses; record failures for the user."""
    import pymupdf
    folder = DATA / 'pdfs'
    folder.mkdir(exist_ok=True)
    log = []
    for paper in read_json(DATA / 'papers.json')[:limit]:
        target = folder / (paper['paper_id'] + '.pdf')
        try:
            if not target.exists():
                req = urllib.request.Request(paper['pdf_url'], headers={'User-Agent': 'EvidenceLens-course-project/0.1'})
                with urllib.request.urlopen(req, timeout=90) as response:
                    raw = response.read()
                if not raw.startswith(b'%PDF-'):
                    raise ValueError('Server did not return PDF bytes; retry later or download manually.')
                with pymupdf.open(stream=raw, filetype='pdf') as doc:
                    if len(doc) < 1:
                        raise ValueError('Empty PDF')
                temp = target.with_suffix('.part')
                temp.write_bytes(raw)
                temp.replace(target)
            with pymupdf.open(target) as doc:
                pages = len(doc)
            log.append({'paper_id': paper['paper_id'], 'status': 'ok', 'pages': pages,
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
            print(paper['paper_id'], 'ready', flush=True)
        except Exception as exc:
            log.append({'paper_id': paper['paper_id'], 'status': 'failed', 'error': str(exc)})
            print(paper['paper_id'], 'FAILED:', exc, flush=True)
        time.sleep(3)
    (DATA / 'download_log.json').write_text(json.dumps(log, indent=2))
    if any(row['status'] == 'failed' for row in log):
        raise SystemExit('Some downloads failed. See data/download_log.json; successful files are retained.')

# Heuristic headings: preserve the observed text and mark all sections for review.
HEADINGS = r'abstract|introduction|related work|background|method(?:s|ology)?|approach|model|architecture|pre.training|experiments?|experimental results|results|evaluation|discussion|limitations?|conclusions?|references|acknowledg(?:e)?ments?|appendix'
def heading(line):
    line = line.strip()
    if len(line) > 100 or (line and line[0].islower()):
        return False
    return bool(re.fullmatch(r'(?:\d+(?:\.\d+)*\.?\s+)?(?:' + HEADINGS + r')(?:\s*[:.])?', line, re.I))

def windows(text, size=220, overlap=40):
    """Word windows, not model-token windows. Always stay within one page/section."""
    if not 0 <= overlap < size:
        raise ValueError('Require 0 <= overlap < size')
    words = text.split()
    for start in range(0, len(words), size-overlap):
        yield ' '.join(words[start:start+size])
        if start + size >= len(words):
            break

def page_text(page):
    """Heuristic two-column reading order, retaining full-width heading bands."""
    blocks = [b for b in page.get_text('blocks') if b[6] == 0]
    mid = page.rect.width / 2
    left = [b for b in blocks if b[2] <= mid + 12]
    right = [b for b in blocks if b[0] >= mid - 12]
    if len(left) < 2 or len(right) < 2:
        return '\n'.join(b[4] for b in sorted(blocks, key=lambda b:(b[1], b[0])))
    spans = sorted([b for b in blocks if b not in left and b not in right], key=lambda b:b[1])
    pending = left + [b for b in right if b not in left]
    ordered = []
    for wide in spans:
        band = [b for b in pending if b[1] < wide[1]]
        ordered.extend(sorted(band, key=lambda b:(b[0] >= mid-12, b[1])))
        pending = [b for b in pending if b not in band]
        ordered.append(wide)
    ordered.extend(sorted(pending, key=lambda b:(b[0] >= mid-12, b[1])))
    return '\n'.join(b[4] for b in ordered)

def ingest():
    import pymupdf
    out = DATA / 'processed'
    out.mkdir(exist_ok=True)
    chunks, audit = [], []
    for paper in read_json(DATA / 'papers.json'):
        pdf = DATA / 'pdfs' / (paper['paper_id'] + '.pdf')
        if not pdf.exists():
            continue
        section = 'Unclassified'
        serial = 0
        readable = []
        with pymupdf.open(pdf) as doc:
            for page_number, page in enumerate(doc, start=1):
                # Column ordering is heuristic and MUST be inspected on real PDFs.
                text = page_text(page)
                readable.append(f'\n=== PAGE {page_number} ===\n{text}')
                audit.append({'paper_id':paper['paper_id'], 'page':page_number,
                              'characters':len(text.strip()), 'needs_ocr_review':len(text.strip())<100,
                              'reading_order_reviewed':False})
                segments, buffer = [], []
                for line in text.splitlines():
                    if heading(line):
                        if buffer:
                            segments.append((section, '\n'.join(buffer)))
                        section, buffer = line.strip(), []
                    else:
                        buffer.append(line)
                if buffer:
                    segments.append((section, '\n'.join(buffer)))
                for observed_section, body in segments:
                    if re.match(r'^(?:\d+\.?\s+)?(?:references|acknowledg)', observed_section, re.I):
                        continue
                    for piece in windows(body):
                        serial += 1
                        chunks.append({'chunk_id':f"{paper['paper_id']}_C{serial:05d}",
                            'paper_id':paper['paper_id'], 'title':paper['title'],
                            'section':observed_section, 'page':page_number, 'text':piece,
                            'source_url':paper['abstract_url'], 'section_reviewed':False})
        (out / (paper['paper_id']+'.txt')).write_text(''.join(readable), encoding='utf-8')
    if not chunks:
        raise SystemExit('No text extracted. Run download first and inspect the PDFs.')
    (out/'chunks.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False)+'\n' for c in chunks),encoding='utf-8')
    (out/'page_audit.json').write_text(json.dumps(audit, indent=2),encoding='utf-8')
    print(f'{len(chunks)} chunks across {len(audit)} pages. Inspect reading order and section labels before training.')


def search(query, k=5, paper_id=None):
    """Readable BM25 baseline. A positive score is NOT evidence sufficiency."""
    path = DATA/'processed'/'chunks.jsonl'
    if not path.exists():
        raise SystemExit('Run ingest first.')
    chunks = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if paper_id:
        chunks = [c for c in chunks if c['paper_id']==paper_id]
    if not chunks:
        return []
    counts = [Counter(tokens(c['text'])) for c in chunks]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths)/len(lengths) or 1
    ranked = []
    for i, count in enumerate(counts):
        score = 0.0
        for word in set(tokens(query)):
            df = sum(word in c for c in counts)
            idf = math.log(1 + (len(chunks)-df+0.5)/(df+0.5))
            tf = count[word]
            score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75*lengths[i]/average))
        if score > 0:
            ranked.append(dict(chunks[i], score=round(score,4)))
    return sorted(ranked, key=lambda r:r['score'], reverse=True)[:k]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    d = sub.add_parser('download'); d.add_argument('--limit',type=int,default=5)
    sub.add_parser('ingest')
    s = sub.add_parser('search'); s.add_argument('query'); s.add_argument('--paper-id'); s.add_argument('--k',type=int,default=5)
    args = parser.parse_args()
    if args.action == 'download':
        if args.limit < 1: parser.error('--limit must be positive')
        download(args.limit)
    elif args.action == 'ingest': ingest()
    else: print(json.dumps(search(args.query,args.k,args.paper_id),indent=2,ensure_ascii=False))
