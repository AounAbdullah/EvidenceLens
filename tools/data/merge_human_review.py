"""Merge the exported human decisions on the validation split. Source exports and the dataset are not modified.

python tools/data/merge_human_review.py
Reads  datasets/v2/human_review/validation_human_review_v2_*.json
Writes datasets/v2/human_review/human_review_merged.json
"""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'datasets' / 'v2'
DIR = ROOT / 'human_review'


def main():
    current = hashlib.sha256((ROOT / 'validation.jsonl').read_bytes()).hexdigest()
    ids, rows, sources = None, {}, []
    for path in sorted(DIR.glob('validation_human_review_v2_*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        assert d['dataset_files_sha256']['validation.jsonl'] == current, f'{path.name}: reviewed another dataset version'
        order = [x['id'] for x in d['decisions']]
        assert ids is None or ids == order, 'row order differs between exports'
        ids = order
        n = 0
        for x in d['decisions']:
            if x['human_decision']:
                n += 1
                rows.setdefault(x['id'], []).append(dict(
                    reviewer=d['reviewer'], decision=x['human_decision'], edited_target=x['edited_target'],
                    notes=x['notes'], prefilled_from_ai=x['prefilled_from_ai'], decided_at=x['decided_at']))
        sources.append(dict(file=path.name, reviewer=d['reviewer'], rows_decided=n))
    double = {i: r for i, r in rows.items() if len(r) > 1}
    disagree = [i for i, r in double.items() if len({x['decision'] for x in r}) > 1]
    agreed = collections.Counter(r[0]['decision'] for i, r in rows.items() if i not in disagree)
    summary = dict(
        rows_total=len(ids), rows_reviewed=len(rows), not_reviewed=[i for i in ids if i not in rows],
        decisions=dict(agreed), reviewed_by_two=list(double), disagreements=disagree,
        prefilled_from_ai=sum(x['prefilled_from_ai'] for r in rows.values() for x in r))
    out = dict(
        validation_sha256=current, sources=sources, summary=summary,
        conditions=['Reviewers could see the AI proposal on each card; it was "approve" for all 65 rows, so this was not a blind review.',
                    'One reviewer discussed cards #2, #4, #7 and #17 with an AI assistant (Claude) while deciding.',
                    'Training rows were not reviewed by a human.'],
        rows=[dict(id=i, reviews=rows.get(i, [])) for i in ids])
    (DIR / 'human_review_merged.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(sources=sources, summary=summary), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
