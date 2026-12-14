"""Blind A/B judging package for two runs on the same questions.

  python tools/eval/make_blind_review.py --a RUN_BASE --b RUN_ADAPTER --split test --out analysis/final_comparison/blind
Writes:
  blind_items.json : per question, systems shown as "X"/"Y" in random order (seeded), with reference answer,
                     released claims + their exact cited spans, and the attempt-1 raw text.
  BLIND_KEY.json   : mapping X/Y -> system name. Do not open before judging.
  blind_review.html: offline page for a human judge (correctness 1/0.5/0 per system, support 1/0.5/0 per claim,
                     export to JSON). An AI judge fills the same JSON schema; record judge type honestly.
Then: python tools/eval/unblind.py judgments.json BLIND_KEY.json -> judgments_unblinded.json for compare_systems.py
"""
import argparse, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def view(r):
    units = {u["evidence_id"]: u for u in r["candidate_units"] + r["selected_units"]}
    claims = []
    if r["status"] == "answered":
        for c in r["claims"]:
            claims.append({"text": c["text"], "evidence": [{"title": units[e]["title"], "page": units[e]["page"],
                           "chunk_id": units[e]["chunk_id"], "text": units[e]["text"]} for e in c["evidence_ids"] if e in units]})
    return {"status": r["status"], "answer": r["answer"], "claims": claims,
            "attempt1_raw": [a["raw_generation"] for a in r["attempts"] if a["attempt"] == 1]}

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--names", nargs=2, default=["base", "adapter"]); ap.add_argument("--split", default="test")
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
rnd = random.Random(a.seed)
qs = [q for q in json.load(open(ROOT / "evaluation/reviewed_questions_final.json", encoding="utf-8")) if q["split"] == a.split]
items, key = [], {}
for q in qs:
    ra = json.load(open(Path(a.a) / f"{q['id']}.json", encoding="utf-8")); rb = json.load(open(Path(a.b) / f"{q['id']}.json", encoding="utf-8"))
    pair = [(a.names[0], ra), (a.names[1], rb)]; rnd.shuffle(pair)
    key[q["id"]] = {"X": pair[0][0], "Y": pair[1][0]}
    items.append({"id": q["id"], "question": q["question"], "answerable": q["answerable"], "reference_answer": q["reference_answer"],
                  "reference_evidence": [{"chunk_id": e["chunk_id"], "page": e["page"], "text": e["text"]} for e in q.get("evidence", [])],
                  "X": view(pair[0][1]), "Y": view(pair[1][1])})
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "blind_items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
(out / "BLIND_KEY.json").write_text(json.dumps(key, indent=1), encoding="utf-8")

page = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>EvidenceLens: blind answer judging</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{font:15px/1.5 system-ui,Segoe UI,sans-serif;color:#1d2330;background:#f6f7f9;margin:0}header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d9dde5;padding:10px 20px;display:flex;gap:12px;align-items:center;z-index:2}
main{max-width:1100px;margin:0 auto;padding:16px 20px 80px}.card{background:#fff;border:1px solid #d9dde5;border-radius:8px;padding:16px;margin-bottom:16px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}.sys{border:1px solid #d9dde5;border-radius:6px;padding:10px}.ref{background:#eef3fb;border-radius:6px;padding:8px 10px;font-size:14px}
.ev{background:#f6f7f9;border-radius:6px;padding:6px 8px;margin:4px 0;font-size:13px}.mut{color:#5b6475;font-size:13px}select{font:inherit;padding:3px}
button{background:#2456c9;color:#fff;border:0;border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}details{margin-top:6px}
</style></head><body><header><b>Blind answer judging</b><span id="n" class="mut"></span><span style="flex:1"></span>
<input id="who" placeholder="Your name" style="padding:6px;border:1px solid #d9dde5;border-radius:6px"><button onclick="exp()">Export judgments</button></header>
<main><div class="card"><b>Rubric.</b> <b>Correctness</b> (answerable questions): 1 = directly and substantially answers with no material false addition;
0.5 = useful and correct but a central detail is missing; 0 = wrong entity/mechanism, material misattribution, or withheld.
For unanswerable questions, mark whether withholding (or a non-committal answer) was appropriate.
<b>Support</b> per released claim: read only the cited spans. 1 = they establish the whole claim, 0.5 = part, 0 = not at all or wrong entity.
Systems X and Y are shuffled per question; you do not know which model wrote which.</div><div id="list"></div></main><script>
const ITEMS=__ITEMS__;const K="evidencelens_blind_v1";let S=JSON.parse(localStorage.getItem(K)||"{}");
const e=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function sel(path,opts,v){return `<select onchange="setv('${path}',this.value)"><option value=""></option>${opts.map(o=>`<option ${String(v)===String(o)?"selected":""}>${o}</option>`).join("")}</select>`}
function get(p){return p.split(".").reduce((o,k)=>o&&o[k],S)}
function setv(p,v){const ks=p.split(".");let o=S;ks.slice(0,-1).forEach(k=>{o[k]=o[k]||{};o=o[k]});o[ks.at(-1)]=v;localStorage.setItem(K,JSON.stringify(S));cnt()}
function sys(it,s){const r=it[s];const ans=it.answerable==="yes";
 return `<div class="sys"><b>System ${s}</b> <span class="mut">${e(r.status)}</span><p>${e(r.answer)}</p>
 ${ans?`Correctness: ${sel(it.id+"."+s+".correctness",[1,0.5,0],get(it.id+"."+s+".correctness"))}`:`Withholding appropriate: ${sel(it.id+"."+s+".refusal_ok",["yes","no"],get(it.id+"."+s+".refusal_ok"))}`}
 ${r.claims.map((c,i)=>`<div style="margin-top:8px"><div>Claim ${i+1}: ${e(c.text)}</div>${c.evidence.map(v=>`<div class="ev"><span class="mut">${e(v.title)} · p.${v.page} · ${v.chunk_id}</span><br>${e(v.text)}</div>`).join("")}
 Support: ${sel(it.id+"."+s+".support."+i,[1,0.5,0],get(it.id+"."+s+".support."+i))}</div>`).join("")}
 <details><summary class="mut">Raw first attempt</summary>${r.attempt1_raw.map(x=>`<div class="ev">${e(x)}</div>`).join("")}</details></div>`}
function render(){document.getElementById("list").innerHTML=ITEMS.map(it=>`<div class="card"><div class="mut">${it.id} · ${it.answerable==="yes"?"answerable":"unanswerable"}</div>
 <h3 style="margin:4px 0">${e(it.question)}</h3><div class="ref"><b>Reference:</b> ${e(it.reference_answer||"(none: should be withheld)")}
 <details><summary class="mut">Reference evidence</summary>${it.reference_evidence.map(v=>`<div class="ev">${v.chunk_id} p.${v.page}: ${e(v.text)}</div>`).join("")}</details></div>
 <div class="cols" style="margin-top:10px">${sys(it,"X")}${sys(it,"Y")}</div></div>`).join("");cnt()}
function cnt(){const n=ITEMS.filter(it=>["X","Y"].every(s=>get(it.id+"."+s+".correctness")!==undefined&&get(it.id+"."+s+".correctness")!==""||get(it.id+"."+s+".refusal_ok"))).length;document.getElementById("n").textContent=n+" / "+ITEMS.length+" questions judged"}
function exp(){const who=document.getElementById("who").value.trim();if(!who){alert("Enter your name first.");return}
 const j={};for(const it of ITEMS){j[it.id]={};for(const s of ["X","Y"]){const r=S[it.id]&&S[it.id][s]||{};const sup=r.support||{};
 j[it.id][s]={correctness:r.correctness===undefined||r.correctness===""?null:Number(r.correctness),refusal_ok:r.refusal_ok?r.refusal_ok==="yes":null,
 claim_support:it[s].claims.map((_,i)=>sup[i]===undefined||sup[i]===""?null:Number(sup[i]))}}}
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({_meta:{judge:who,judge_type:"human",exported:new Date().toISOString()},judgments:j},null,1)],{type:"application/json"}));a.download="judgments_blind_human.json";a.click()}
render();</script></body></html>"""
(out / "blind_review.html").write_text(page.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
print(f"{len(items)} items -> {out}")
