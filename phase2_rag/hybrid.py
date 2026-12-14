"""BM25 + BGE embeddings + FAISS + reciprocal rank fusion.
Retrieves evidence only: no answer generation or confidence/abstention claim.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import time
import numpy as np

MODEL = 'BAAI/bge-small-en-v1.5'
REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
STOP_WORDS = set('a an the is are was were be been to of in on for and or with by from what which how does do did this that these those it its as at'.split())

def tokenize(text):
    return [w for w in re.findall(r'[a-z0-9]+',text.lower()) if w not in STOP_WORDS]

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_chunks(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows: raise ValueError('The corpus is empty.')
    if len({r['chunk_id'] for r in rows})!=len(rows): raise ValueError('Duplicate chunk IDs.')
    for row in rows:
        for key in ['chunk_id','paper_id','section','page','text','title']:
            if key not in row: raise ValueError(f'Missing {key}')
        if not row['text'].strip(): raise ValueError('Empty text.')
        if not row.get('retrieval_eligible',False): raise ValueError('Use filtered processed_v2/chunks.jsonl, not chunks_all.jsonl.')
    return rows

class BM25:
    """Positive-IDF BM25; all corpus statistics are fixed before paper filtering."""
    def __init__(self, texts, k1=1.5, b=0.75):
        self.counts=[Counter(tokenize(t)) for t in texts]
        self.lengths=np.array([sum(c.values()) for c in self.counts],dtype=float)
        self.average=float(self.lengths.mean()) or 1.0
        self.df=Counter(word for count in self.counts for word in count)
        self.k1,self.b=k1,b
    def scores(self, query):
        out=np.zeros(len(self.counts),dtype=float)
        for word in set(tokenize(query)):
            df=self.df[word]
            if not df: continue
            idf=math.log(1+(len(self.counts)-df+0.5)/(df+0.5))
            for i,count in enumerate(self.counts):
                tf=count[word]
                denominator=tf+self.k1*(1-self.b+self.b*self.lengths[i]/self.average)
                out[i]+=idf*tf*(self.k1+1)/denominator
        return out

def reciprocal_rank_fusion(rankings, constant=60):
    """Each result receives 1/(constant+rank) from each list; ranks start at 1."""
    if constant<1: raise ValueError('RRF constant must be positive.')
    scores={}
    for ranking in rankings:
        if len(ranking)!=len(set(ranking)): raise ValueError('Duplicate result in one ranking.')
        for rank,index in enumerate(ranking,start=1):
            scores[index]=scores.get(index,0.0)+1/(constant+rank)
    return sorted(scores,key=lambda i:(-scores[i],i)),scores

class HybridSearch:
    def __init__(self, project, device='cpu'):
        self.root=Path(project)
        self.corpus=self.root/'data/processed_v2/chunks.jsonl'
        self.chunks=read_chunks(self.corpus)
        self.fingerprint=file_hash(self.corpus)
        self.cache=self.root/'data/hybrid_index'
        self.bm25=BM25([c['text'] for c in self.chunks])
        self.device=device
        self.model=None
        self.index=None
        self.metadata=None
        self.known_papers={c['paper_id'] for c in self.chunks}
    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer(MODEL,revision=REVISION,device=self.device,trust_remote_code=False)
            self.model.max_seq_length=512
        return self.model
    def build(self, rebuild=False, batch_size=16):
        """Fingerprint avoids stale caches. Long chunks are windowed, not silently truncated."""
        import faiss
        meta_path=self.cache/'metadata.json'
        if meta_path.exists() and not rebuild:
            self.load()
            print('Reused verified index:',len(self.chunks),'chunks')
            return self.metadata
        model=self._model()
        started=time.perf_counter()
        windows,owners,token_counts=[],[],[]
        for i,c in enumerate(self.chunks):
            ids=model.tokenizer.encode(c['text'],add_special_tokens=False,truncation=False,verbose=False)
            token_counts.append(len(ids))
            # 400 subword tokens leaves margin for special tokens and decode/re-encode variation.
            for start in range(0,len(ids),336):
                piece=model.tokenizer.decode(ids[start:start+400],skip_special_tokens=True)
                actual=model.tokenizer.encode(piece,add_special_tokens=True,truncation=False,verbose=False)
                if len(actual)>512: raise ValueError('Token window exceeded model limit; reduce window size.')
                windows.append(piece);owners.append(i)
                if start+400>=len(ids):break
        vectors=model.encode(windows,batch_size=batch_size,show_progress_bar=True,
                             normalize_embeddings=True,convert_to_numpy=True)
        # One normalized mean vector per source chunk. Page/chunk IDs remain unchanged.
        embeddings=np.zeros((len(self.chunks),vectors.shape[1]),dtype=np.float32)
        for owner,vector in zip(owners,vectors): embeddings[owner]+=vector
        norms=np.linalg.norm(embeddings,axis=1,keepdims=True)
        if np.any(norms==0) or not np.isfinite(embeddings).all():raise ValueError('Invalid embeddings.')
        embeddings/=norms
        index=faiss.IndexFlatIP(embeddings.shape[1])
        index.add(np.ascontiguousarray(embeddings))
        self.cache.mkdir(parents=True,exist_ok=True)
        np.save(self.cache/'embeddings.npy',embeddings,allow_pickle=False)
        faiss.write_index(index,str(self.cache/'dense.faiss'))
        import importlib.metadata as packages
        metadata=dict(corpus_sha256=self.fingerprint,model=MODEL,revision=REVISION,
            chunk_count=len(self.chunks),dimensions=embeddings.shape[1],normalized=True,
            document_text='chunk text only',query_prefix=QUERY_PREFIX,window_tokens=400,
            window_overlap=64,chunk_pooling='normalized sum of normalized window vectors',
            chunk_ids=[c['chunk_id'] for c in self.chunks],windows=len(windows),
            chunks_with_multiple_windows=sum(n>400 for n in token_counts),max_chunk_tokens=max(token_counts),
            index_sha256=file_hash(self.cache/'dense.faiss'),embeddings_sha256=file_hash(self.cache/'embeddings.npy'),
            build_seconds=round(time.perf_counter()-started,2),
            versions={p:packages.version(p) for p in ['numpy','faiss-cpu','sentence-transformers','transformers','torch']})
        # Metadata is written last; a failed or interrupted build cannot silently validate.
        meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        self.index,self.metadata=index,metadata
        return metadata
    def load(self):
        import faiss
        meta=json.loads((self.cache/'metadata.json').read_text(encoding='utf-8'))
        expected=(self.fingerprint,MODEL,REVISION,[c['chunk_id'] for c in self.chunks])
        actual=(meta['corpus_sha256'],meta['model'],meta['revision'],meta['chunk_ids'])
        if actual!=expected:raise ValueError('Corpus/model changed. Run build(rebuild=True).')
        if file_hash(self.cache/'dense.faiss')!=meta['index_sha256']:raise ValueError('Index checksum mismatch; rebuild.')
        if file_hash(self.cache/'embeddings.npy')!=meta['embeddings_sha256']:raise ValueError('Embedding checksum mismatch; rebuild.')
        index=faiss.read_index(str(self.cache/'dense.faiss'))
        if index.ntotal!=len(self.chunks) or index.d!=meta['dimensions']:raise ValueError('Index dimensions mismatch.')
        self.index,self.metadata=index,meta
        return self
    @lru_cache(maxsize=64)
    def _query_vector(self, query):
        model=self._model()
        text=QUERY_PREFIX+query
        if len(model.tokenizer.encode(text,add_special_tokens=True,truncation=False,verbose=False))>512:
            raise ValueError('Question is too long; shorten it to fit 512 model tokens.')
        return model.encode([text],normalize_embeddings=True,convert_to_numpy=True).astype(np.float32)
    def _allowed(self,paper_ids):
        if paper_ids is None:return set(range(len(self.chunks)))
        if isinstance(paper_ids,str):paper_ids=[paper_ids]
        if not paper_ids:raise ValueError('Use None for all papers, or provide paper IDs.')
        unknown=set(paper_ids)-self.known_papers
        if unknown:raise ValueError('Unknown paper IDs: '+', '.join(sorted(unknown)))
        return {i for i,c in enumerate(self.chunks) if c['paper_id'] in paper_ids}
    def search(self,query,mode='hybrid',k=5,candidate_k=30,paper_ids=None):
        """Filter BEFORE choosing candidates; RRF scores are rankings, not probabilities."""
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a nonempty query.')
        if mode not in ['bm25','dense','hybrid']:raise ValueError('Unknown search mode.')
        if k<1 or candidate_k<k:raise ValueError('Require candidate_k >= k >= 1.')
        allowed=self._allowed(paper_ids)
        bm=self.bm25.scores(query)
        bm_order=sorted((i for i in allowed if bm[i]>0),key=lambda i:(-bm[i],i))[:candidate_k]
        dense_scores={};dense_order=[]
        if mode!='bm25':
            if self.index is None:self.load()
            # Only ~1,000 vectors: retrieve all, then filter and rank within selected papers.
            values,indices=self.index.search(self._query_vector(query),len(self.chunks))
            dense_scores={int(i):float(v) for i,v in zip(indices[0],values[0]) if i>=0 and int(i) in allowed}
            dense_order=sorted(dense_scores,key=lambda i:(-dense_scores[i],i))[:candidate_k]
        if mode=='bm25':order,scores=bm_order,{i:float(bm[i]) for i in bm_order}
        elif mode=='dense':order,scores=dense_order,dense_scores
        else:order,scores=reciprocal_rank_fusion([bm_order,dense_order])
        br={i:r for r,i in enumerate(bm_order,1)};dr={i:r for r,i in enumerate(dense_order,1)}
        return [dict(self.chunks[i],rank=r,mode=mode,score=float(scores[i]),
                     bm25_score=float(bm[i]),cosine_similarity=dense_scores.get(i),
                     bm25_rank=br.get(i),dense_rank=dr.get(i)) for r,i in enumerate(order[:k],1)]
    def compare(self,query,**kwargs):
        return {mode:self.search(query,mode=mode,**kwargs) for mode in ['bm25','dense','hybrid']}
    def compare_papers(self,query,paper_ids,k_each=3):
        """Retrieve separately for each selected paper; avoids one paper dominating."""
        if not paper_ids:raise ValueError('Select at least one paper.')
        return {pid:self.search(query,paper_ids=[pid],k=k_each,candidate_k=max(30,k_each)) for pid in paper_ids}

def retrieval_metrics(predicted_ids,gold_ids,k=5):
    """Chunk recall and first-relevant reciprocal rank for ONE answerable question."""
    gold=set(gold_ids)
    if not gold:raise ValueError('Gold evidence is required; unanswerable cases need separate refusal evaluation.')
    if len(predicted_ids)!=len(set(predicted_ids)):raise ValueError('Duplicate predictions.')
    top=predicted_ids[:k]
    recall=len(set(top)&gold)/len(gold)
    rr=next((1/r for r,x in enumerate(top,1) if x in gold),0.0)
    return {'recall_at_k':recall,'reciprocal_rank_at_k':rr}
