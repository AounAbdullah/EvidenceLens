"""Download the Phase 1 datasets (run once; outputs are committed).

1. arXiv abstracts for topic classification and language modelling.
   - Topic is the paper's *primary* arXiv category: cs.CL -> NLP, cs.CV -> CV, cs.LG -> ML. Cross-listed papers count only under their primary category.
   - Fixed submission window (2023) for reproducibility, and N per class.
   - arXiv metadata (titles and abstracts) is CC0.
   - API rules: at most one request every 3 seconds.
2. SciTLDR-A (Cachola et al., 2020): abstract -> one-line TL;DR written by authors and peer reviewers. Used for the encoder-decoder.

    python phase1_transformers/data/fetch_data.py
Writes arxiv_abstracts.jsonl and scitldr_{train,dev,test}.jsonl next to this file.
"""
import json, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "EvidenceLens-course-project/0.1"}
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
CLASSES = {"cs.CL": "NLP", "cs.CV": "CV", "cs.LG": "ML"}
PER_CLASS, PAGE = 1500, 500
WINDOW = "[202301010000 TO 202312312359]"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def fetch_arxiv():
    rows, seen = [], set()
    for cat, label in CLASSES.items():
        kept, start = 0, 0
        while kept < PER_CLASS and start < 6000:
            q = urllib.parse.urlencode({"search_query": f"cat:{cat} AND submittedDate:{WINDOW}", "start": start,
                                        "max_results": PAGE, "sortBy": "submittedDate", "sortOrder": "ascending"})
            root = ET.fromstring(get("https://export.arxiv.org/api/query?" + q))
            entries = root.findall("a:entry", NS)
            if not entries:
                break
            for e in entries:
                prim = e.find("x:primary_category", NS).get("term")
                aid = e.find("a:id", NS).text.rsplit("/", 1)[-1]
                if prim != cat or aid in seen or kept >= PER_CLASS:
                    continue
                seen.add(aid); kept += 1
                clean = lambda s: " ".join(s.split())
                rows.append({"id": aid, "label": label, "category": prim,
                             "title": clean(e.find("a:title", NS).text), "abstract": clean(e.find("a:summary", NS).text)})
            print(f"{cat}: start={start} kept={kept}", flush=True)
            start += PAGE
            time.sleep(3.1)
    with open(HERE / "arxiv_abstracts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("arxiv rows:", len(rows))


def fetch_scitldr():
    base = "https://raw.githubusercontent.com/allenai/scitldr/master/SciTLDR-Data/SciTLDR-A/"
    for split in ["train", "dev", "test"]:
        n = 0
        with open(HERE / f"scitldr_{split}.jsonl", "w", encoding="utf-8") as f:
            for line in get(base + f"{split}.jsonl").decode("utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                f.write(json.dumps({"id": d["paper_id"], "abstract": " ".join(d["source"]), "tldrs": d["target"]},
                                   ensure_ascii=False) + "\n"); n += 1
        print("scitldr", split, n)


if __name__ == "__main__":
    fetch_scitldr()
    fetch_arxiv()
