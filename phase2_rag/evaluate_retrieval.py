"""Evaluate HUMAN-REVIEWED gold evidence, never the exploratory demo as ground truth.
python phase2_rag/evaluate_retrieval.py --project . --benchmark data/my_gold.jsonl
"""
import argparse,json
from pathlib import Path
from hybrid import HybridSearch,retrieval_metrics

def evaluate(project,benchmark,k=5):
    engine=HybridSearch(project);engine.load()
    rows=[json.loads(x) for x in Path(benchmark).read_text().splitlines() if x.strip()]
    if not rows:raise ValueError('Empty benchmark.')
    valid={c['chunk_id']:c for c in engine.chunks}
    seen=set()
    for row in rows:
        if row['question_id'] in seen:raise ValueError('Duplicate question ID.')
        seen.add(row['question_id'])
        if row.get('reviewed') is not True:raise ValueError('Manually review all gold labels before evaluating.')
        if row.get('corpus_sha256')!=engine.fingerprint:raise ValueError('Gold labels use a different corpus version.')
        if not isinstance(row.get('answerable'),bool):raise ValueError('Set answerable to true or false.')
        if row['answerable']:
            gold=row.get('gold_chunk_ids',[])
            if not gold or not set(gold)<=valid.keys():raise ValueError('Missing or unknown gold chunk IDs.')
            if row.get('paper_ids') and any(valid[x]['paper_id'] not in row['paper_ids'] for x in gold):raise ValueError('Gold evidence outside paper filters.')
    details=[]
    for row in rows:
        if not row['answerable']:continue
        for mode,hits in engine.compare(row['question'],k=k,candidate_k=max(30,k),paper_ids=row.get('paper_ids')).items():
            values=retrieval_metrics([h['chunk_id'] for h in hits],row['gold_chunk_ids'],k)
            details.append(dict(question_id=row['question_id'],mode=mode,**values))
    if not details:raise ValueError('No answerable questions to score.')
    metrics={}
    for mode in ['bm25','dense','hybrid']:
        part=[r for r in details if r['mode']==mode]
        metrics[mode]={name:sum(r[name] for r in part)/len(part) for name in ['recall_at_k','reciprocal_rank_at_k']}
    result=dict(k=k,corpus_sha256=engine.fingerprint,answerable_questions=sum(r['answerable'] for r in rows),
                unanswerable_questions_not_scored=sum(not r['answerable'] for r in rows),metrics=metrics,details=details,
                note='Unanswerable questions require later end-to-end refusal evaluation. These are retrieval metrics only.')
    out=Path(project)/'outputs';out.mkdir(exist_ok=True)
    (out/'retrieval_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--benchmark',required=True);p.add_argument('--k',type=int,default=5)
    a=p.parse_args();evaluate(a.project,a.benchmark,a.k)
