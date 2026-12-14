import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase2_rag.hybrid import BM25,HybridSearch,reciprocal_rank_fusion,retrieval_metrics

class FakeIndex:
    def search(self,query,k):
        return np.array([[.99,.90,.80]],dtype=np.float32),np.array([[0,1,2]])

class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        root=Path(self.tmp.name)
        target=root/'data/processed_v2/chunks.jsonl';target.parent.mkdir(parents=True)
        rows=[dict(chunk_id=f'C{i}',paper_id=pid,title=pid,section='Method',page=1,text=text,retrieval_eligible=True)
              for i,(pid,text) in enumerate([('P001','layout layout document'),('P002','ocr free transformer'),('P002','layout evidence')])]
        target.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.s=HybridSearch(root)
        self.s.index=FakeIndex()
        self.s._query_vector=lambda q:np.zeros((1,2),dtype=np.float32)
    def tearDown(self):self.tmp.cleanup()
    def test_bm25_exact_and_no_match(self):
        scores=BM25(['layout spatial','ocr recognizer']).scores('spatial')
        self.assertGreater(scores[0],scores[1])
        self.assertEqual(self.s.search('noexistenttoken',mode='bm25'),[])
    def test_rrf_rewards_agreement(self):
        order,scores=reciprocal_rank_fusion([[0,1],[2,1]])
        self.assertEqual(order[0],1)
        self.assertAlmostEqual(scores[1],2/62)
    def test_rrf_rejects_duplicates(self):
        with self.assertRaises(ValueError):reciprocal_rank_fusion([[1,1]])
    def test_filter_before_topk(self):
        rows=self.s.search('layout',mode='dense',paper_ids=['P002'],k=1,candidate_k=1)
        self.assertEqual(rows[0]['chunk_id'],'C1')
        self.assertTrue(all(r['paper_id']=='P002' for r in self.s.search('layout',paper_ids=['P002'])))
    def test_balanced_comparison(self):
        results=self.s.compare_papers('layout',['P001','P002'],k_each=1)
        self.assertEqual(set(results),{'P001','P002'})
        for pid,rows in results.items():self.assertEqual(rows[0]['paper_id'],pid)
    def test_invalid_inputs(self):
        for kwargs in [{'query':''},{'query':'x','paper_ids':['P999']},{'query':'x','k':0},{'query':'x','k':31}]:
            with self.assertRaises(ValueError):self.s.search(**kwargs)
    def test_metrics(self):
        m=retrieval_metrics(['x','a','y'],['a','b'],3)
        self.assertEqual(m,{'recall_at_k':.5,'reciprocal_rank_at_k':.5})
        with self.assertRaises(ValueError):retrieval_metrics(['x'],[])
    def test_no_duplicate_hybrid_results(self):
        rows=self.s.search('layout',k=3)
        self.assertEqual(len(rows),len({r['chunk_id'] for r in rows}))

if __name__=='__main__':unittest.main()
