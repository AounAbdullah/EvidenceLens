"""Build a human-labelling set to evaluate the NLI claim-support verifier (bonus: claim-to-source verification).

Items are (claim, cited evidence spans) pairs that the frozen pipeline actually checked:
  - every unique ACCEPTED check (NLI entailment >= 0.8 and numeric rule passed)
  - for each attempt with no accepted check, its highest-entailment rejected check (hard negatives)
  - up to 10 checks rejected by the numeric rule (claim number absent from evidence)
The labeller sees the question, claim and evidence only: no NLI score and no decision (blind labelling).
Sampling is not random over all checks, so recall is estimated on this set only (stated in the report).
"""
import hashlib, html, json, glob, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/verifier_eval"
random.seed(7)

def units_by_id(d):
    m = {}
    for u in d.get("candidate_units", []) + d.get("selected_units", []):
        m[u["evidence_id"]] = u
    return m

items, seen = [], set()
files = sorted(glob.glob(str(ROOT / "frozen/baseline_3b/Q*.json"))) + sorted(glob.glob(str(ROOT / "frozen/model_selection/*/Q*.json")))
numeric = []
for f in files:
    d = json.load(open(f, encoding="utf-8")); um = units_by_id(d)
    run = Path(f).parent.name
    for a in d["attempts"]:
        chosen = []
        acc = [c for c in a["checks"] if c["accepted"]]
        if acc:
            chosen = [(c, "accepted") for c in acc]
        else:
            nli = [c for c in a["checks"] if "scores" in c]
            if nli:
                chosen = [(max(nli, key=lambda c: c["scores"]["entailment"]), "rejected_hardest")]
        numeric += [(d, run, a, c) for c in a["checks"] if c.get("reason") == "claim_number_absent_from_evidence"]
        for c, why in chosen:
            key = hashlib.sha256((c["claim"] + "|" + "|".join(c["evidence_ids"]) + "|" + d["question"]).encode()).hexdigest()[:12]
            if key in seen:
                continue
            seen.add(key)
            ev = [um.get(e) or next(s for s in c["sources"] if s["evidence_id"] == e) for e in c["evidence_ids"]]
            items.append({"item_id": key, "source_run": run, "question_id": d.get("question_id") or Path(f).stem,
                          "question": d["question"], "claim": c["claim"],
                          "evidence": [{"evidence_id": e["evidence_id"], "chunk_id": e["chunk_id"], "title": e["title"],
                                        "page": e["page"], "text": e["text"]} for e in ev],
                          "verifier": {"accepted": c["accepted"], "reason": c.get("reason"), "scores": c.get("scores"),
                                       "stratum": why}})
random.shuffle(numeric)
for d, run, a, c in numeric:
    if sum(i["verifier"]["stratum"] == "rejected_numeric" for i in items) >= 10:
        break
    key = hashlib.sha256((c["claim"] + "|" + "|".join(c["evidence_ids"]) + "|" + d["question"]).encode()).hexdigest()[:12]
    if key in seen:
        continue
    seen.add(key); um = units_by_id(d)
    ev = [um.get(e) or next(s for s in c["sources"] if s["evidence_id"] == e) for e in c["evidence_ids"]]
    items.append({"item_id": key, "source_run": run, "question_id": d.get("question_id") or Path(f).stem, "question": d["question"],
                  "claim": c["claim"], "evidence": [{"evidence_id": e["evidence_id"], "chunk_id": e["chunk_id"], "title": e["title"],
                                                     "page": e["page"], "text": e["text"]} for e in ev],
                  "verifier": {"accepted": False, "reason": c.get("reason"), "scores": c.get("scores"), "stratum": "rejected_numeric"}})
random.shuffle(items)
(OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
blind = [{k: v for k, v in it.items() if k not in ("verifier", "source_run")} for it in items]

page = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>EvidenceLens: claim support labelling</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--ink:#1d2330;--mut:#5b6475;--line:#d9dde5;--bg:#f6f7f9;--acc:#2456c9}
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--bg);margin:0}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
h1{font-size:17px;margin:0}.bar{flex:1;min-width:160px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
main{max-width:900px;margin:0 auto;padding:16px 20px 80px}.intro{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:16px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px;margin-bottom:14px}.card.done{border-left:4px solid #2e8b57}
.q{color:var(--mut);font-size:13px}.claim{font-weight:600;margin:6px 0 10px}.ev{background:var(--bg);border-radius:6px;padding:8px 10px;margin:6px 0;font-size:14px}
.ev b{font-size:12px;color:var(--mut);font-weight:500;display:block}.opts{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.opts label{border:1px solid var(--line);border-radius:6px;padding:6px 10px;cursor:pointer}.opts input{margin-right:6px}
textarea{width:100%;box-sizing:border-box;margin-top:8px;border:1px solid var(--line);border-radius:6px;padding:6px;font:inherit;font-size:13px}
button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}button.sec{background:#fff;color:var(--acc);border:1px solid var(--acc)}
</style></head><body>
<header><h1>Claim support labelling</h1><div class="bar"><i id="prog"></i></div><span id="count"></span>
<label><input type="text" id="who" placeholder="Your name" style="padding:6px;border:1px solid var(--line);border-radius:6px"></label>
<button onclick="exportJson()">Export labels (JSON)</button></header>
<main><div class="intro"><b>Task.</b> For each item, decide whether the <b>evidence text shown</b> establishes the claim. Ignore your own knowledge of the paper.
<ul><li><b>Supported</b>: every factual part of the claim follows from the evidence, including names, numbers and attributions.</li>
<li><b>Partially</b>: some of the claim is supported, but a material part is missing or over-generalised.</li>
<li><b>Not supported</b>: the evidence does not establish the claim, attributes it to a different model/paper, or contradicts it.</li></ul>
Automatic verifier decisions are hidden on purpose, so your labels stay independent. Progress is saved in this browser. When finished, click <b>Export labels</b> and save the file as <code>analysis/verifier_eval/human_labels.json</code>.
These are human labels only if you, a human, make them.</div><div id="list"></div></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "evidencelens_verifier_labels_v1";
let S = JSON.parse(localStorage.getItem(KEY) || "{}");
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function render(){
  document.getElementById("list").innerHTML = ITEMS.map((it,i)=>{
    const s = S[it.item_id] || {};
    const opt = v => `<label><input type="radio" name="r${i}" value="${v}" ${s.label===v?"checked":""} onchange="setL('${it.item_id}','${v}')">${v.replace("_"," ")}</label>`;
    return `<div class="card ${s.label?"done":""}" id="c${i}"><div class="q">Item ${i+1} of ${ITEMS.length} · Question: ${esc(it.question)}</div>
    <div class="claim">Claim: ${esc(it.claim)}</div>
    ${it.evidence.map(e=>`<div class="ev"><b>${esc(e.title)} · p. ${e.page} · ${e.chunk_id}</b>${esc(e.text)}</div>`).join("")}
    <div class="opts">${opt("supported")}${opt("partially")}${opt("not_supported")}</div>
    <textarea rows="1" placeholder="Optional note" onchange="setN('${it.item_id}',this.value)">${esc(s.note||"")}</textarea></div>`}).join("");
  prog();
}
function save(){localStorage.setItem(KEY, JSON.stringify(S)); prog();}
function setL(id,v){S[id]=Object.assign(S[id]||{}, {label:v, t:new Date().toISOString()}); save();
  const i = ITEMS.findIndex(x=>x.item_id===id); document.getElementById("c"+i).classList.add("done");}
function setN(id,v){S[id]=Object.assign(S[id]||{}, {note:v}); save();}
function prog(){const n = ITEMS.filter(x=>S[x.item_id]&&S[x.item_id].label).length;
  document.getElementById("count").textContent = n+" / "+ITEMS.length+" labelled";
  document.getElementById("prog").style.width = (100*n/ITEMS.length)+"%";}
function exportJson(){const who=document.getElementById("who").value.trim();
  if(!who){alert("Enter your name first: the export records who labelled.");return;}
  const out={labeller:who, labeller_type:"human", exported:new Date().toISOString(), n_items:ITEMS.length,
    labels:ITEMS.filter(x=>S[x.item_id]&&S[x.item_id].label).map(x=>({item_id:x.item_id, label:S[x.item_id].label, note:S[x.item_id].note||""}))};
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
  a.download="human_labels.json"; a.click();}
render();
</script></body></html>"""
(OUT / "human_labeling.html").write_text(page.replace("__ITEMS__", json.dumps(blind, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
from collections import Counter
print(len(items), Counter(i["verifier"]["stratum"] for i in items))
