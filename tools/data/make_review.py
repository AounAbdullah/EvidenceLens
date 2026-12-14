"""Build the AI review proposals and the offline human-review page for v2 validation.

Usage:
    python tools/data/make_review.py datasets/v2

Writes:
    datasets/v2/human_review/ai_review_validation.json   per-row AI (Claude) proposals
    datasets/v2/human_review/validation_review_v2.html   self-contained offline review page
    datasets/v2/audit/v1_findings.json                   v1 findings / decisions (from v2_decisions.py)

All decisions written here are AI proposals. Nothing is human-verified until the student
exports a decisions file from the HTML page.
"""
import collections
import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REFUSAL, file_sha, load_jsonl  # noqa: E402
import v2_decisions as D  # noqa: E402

# Row/group-specific notes from the AI reviewer's reading of the validation rows.
GROUP_NOTES = {
    'S041': 'Answer source chunk contains an out-of-order sentence ("To deal with it, ...") from PDF extraction; the loss statement itself is clean.',
    'S038': 'Same answer-source passage family as S037/S039/S040/S041 (LiLT KPL paragraph); questions target different facts.',
    'S099': 'S099/S100/S101 share one source sentence; each asks a different fact.',
    'S104': 'Edited in v2: question no longer presupposes a "conservative" learning rate.',
    'S043': 'Edited in v2: question/answer no longer claim the setting is specific to LiLT BASE.',
    'S105': 'Answer normalises "5 · 10−5" to 5e-5 and "7.5 · 10−6" to 7.5e-6.',
    'S132': 'Passage omits the approximation symbol present in the PDF; answer says approximately.',
}


def flags_for(p, answer, shared_sources, edited):
    f = []
    g = p['group_id']
    if g.startswith('N'):
        f.append('new_question_v2')
    if g in edited:
        f.append('edited_in_v2')
    if p['label'] == 'answerable' and re.search(r'\d', answer):
        f.append('numeric_answer_check_numbers')
    if p['n_passages'] >= 5:
        f.append('long_context')
    sel = collections.Counter(s['selection'] for s in p['sources'])
    if p['label'] == 'refusal' and sel.get('near_topic'):
        f.append('hard_negative_near_topic_passages')
    if sel.get('v1_distractor') or sel.get('v1_missing_evidence'):
        f.append('contains_v1_distractor')
    if any(s['selection'] == 'answer_source' and s['text'] in shared_sources for s in p['sources']):
        f.append('answer_source_shared_with_other_question')
    return f


def main(d):
    d = Path(d)
    prov = load_jsonl(d / 'provenance.jsonl')
    val = load_jsonl(d / 'validation.jsonl')
    vprov = sorted((p for p in prov if p['split'] == 'validation'), key=lambda p: (p['group_id'], p['variant']))
    group_answer = {}
    for p in vprov:
        if p['label'] == 'answerable':
            group_answer[p['group_id']] = val[p['line'] - 1]['messages'][2]['content']
    src_groups = collections.defaultdict(set)
    for p in vprov:
        for s in p['sources']:
            if s['selection'] == 'answer_source':
                src_groups[s['text']].add(p['group_id'])
    shared = {t for t, gs in src_groups.items() if len(gs) > 1}
    edited = set(D.EDITS)

    rows = []
    for p in vprov:
        r = val[p['line'] - 1]
        u = json.loads(r['messages'][1]['content'])
        target = r['messages'][2]['content']
        fl = flags_for(p, target, shared, edited)
        if p['label'] == 'refusal':
            note = ('AI reviewer read every passage against the question and the held-out reference answer; '
                    'none states or paraphrases the answer, so INSUFFICIENT_EVIDENCE is proposed as correct.')
        else:
            note = ('AI reviewer checked that the answer-source passage states every claim in the target and that '
                    'no other passage contradicts it.')
        if p['group_id'] in GROUP_NOTES:
            note += ' ' + GROUP_NOTES[p['group_id']]
        rows.append({
            'id': p['id'], 'group_id': p['group_id'], 'variant': p['variant'], 'label': p['label'],
            'paper_id': p['paper_id'], 'paper_title': u['paper'], 'question': u['question'],
            'passages': [{'text': s['text'], 'selection': s['selection'], 'chunk_id': s['chunk_id'], 'page': s['page'],
                          'start_char': s['start_char'], 'end_char': s['end_char']} for s in p['sources']],
            'target': target,
            'group_answer': group_answer.get(p['group_id']),
            'ai_decision': 'approve', 'ai_flags': fl, 'ai_notes': note,
        })

    files = {f: file_sha(d / f) for f in ('train.jsonl', 'validation.jsonl', 'provenance.jsonl')}
    ai = {
        'note': 'AI-proposed decisions by Claude (AI reviewer). These are NOT human verification. '
                'human_verified stays false until the student reviews each row and exports a decisions file.',
        'review': {'type': 'AI-assisted (Claude)', 'human_verified': False},
        'generated': datetime.date.today().isoformat(),
        'dataset_files_sha256': files,
        'summary': {'rows': len(rows), 'ai_approve': sum(r['ai_decision'] == 'approve' for r in rows),
                    'ai_reject': sum(r['ai_decision'] == 'reject' for r in rows),
                    'ai_edit': sum(r['ai_decision'] == 'edit' for r in rows),
                    'flag_counts': dict(collections.Counter(f for r in rows for f in r['ai_flags']))},
        'rows': [{k: r[k] for k in ('id', 'group_id', 'variant', 'label', 'paper_id', 'ai_decision', 'ai_flags', 'ai_notes')}
                 for r in rows],
    }
    hr = d / 'human_review'
    hr.mkdir(exist_ok=True)
    (hr / 'ai_review_validation.json').write_text(json.dumps(ai, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    payload = json.dumps({'files': files, 'refusal': REFUSAL, 'rows': rows}, ensure_ascii=False)
    payload = payload.replace('</', '<\\/')
    html = TEMPLATE.replace('__DATA__', payload)
    (hr / 'validation_review_v2.html').write_text(html, encoding='utf-8')

    findings = {
        'note': 'Findings on datasets/v1 by an AI reviewer (Claude). Not human-verified.',
        'findings': D.FINDINGS, 'numeric_spot_checks_matched': D.NUMERIC_SPOT_CHECKS,
        'removed_groups': sorted(D.REMOVE), 'edited_groups': sorted(D.EDITS),
        'new_groups': [{'gid': n['gid'], 'type': n['type'], 'paper': n['paper'], 'chunk': n['chunk'], 'question': n['question']}
                       for n in D.NEW_GROUPS],
    }
    (d / 'audit').mkdir(exist_ok=True)
    (d / 'audit' / 'v1_findings.json').write_text(json.dumps(findings, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(ai['summary'], ensure_ascii=False))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvidenceLens v2 validation review</title>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1f; --muted:#5f6368; --line:#d9d9d6; --ans:#fff4c2; --ansb:#e0b400; --ok:#1e7a3c; --bad:#b3261e; --edit:#8a5a00; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  header { position:sticky; top:0; z-index:5; background:#fff; border-bottom:1px solid var(--line); padding:10px 20px; }
  h1 { font-size:18px; margin:0 0 6px; }
  .banner { background:#fdecea; border:1px solid #f1b0aa; color:#5c1a14; padding:10px 14px; border-radius:6px; margin:12px 20px; }
  .bar { display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:14px; }
  .bar input[type=text] { padding:4px 8px; border:1px solid var(--line); border-radius:4px; }
  button { font:inherit; padding:5px 12px; border:1px solid var(--line); border-radius:4px; background:#fff; cursor:pointer; }
  button.primary { background:#1d1d1f; color:#fff; border-color:#1d1d1f; }
  main { max-width:1000px; margin:0 auto; padding:0 20px 60px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px 16px; margin:14px 0; }
  .card.done { border-left:5px solid var(--ok); }
  .card.rej { border-left:5px solid var(--bad); }
  .card.ed { border-left:5px solid var(--edit); }
  .meta { color:var(--muted); font-size:13px; }
  .q { font-size:16px; font-weight:600; margin:6px 0 10px; }
  ol.ps { padding-left:22px; margin:0 0 10px; }
  ol.ps li { margin:6px 0; padding:6px 8px; border-radius:4px; }
  li.answer { background:var(--ans); outline:2px solid var(--ansb); }
  .tag { display:inline-block; font-size:11px; padding:1px 6px; border-radius:10px; background:#eceae4; color:#444; margin-left:6px; vertical-align:middle; }
  mark { background:#ffd84d; padding:0 1px; }
  .target { padding:8px 10px; background:#eef5ff; border-radius:4px; font-family:ui-monospace, Consolas, monospace; font-size:14px; }
  .ref { color:var(--muted); font-size:13px; margin-top:4px; }
  .ai { margin:10px 0; padding:8px 10px; border:1px dashed #999; border-radius:4px; font-size:13px; }
  .ai b { text-transform:uppercase; }
  .controls { display:flex; gap:14px; flex-wrap:wrap; align-items:center; margin-top:8px; }
  textarea { width:100%; min-height:44px; font:inherit; font-size:14px; padding:6px; border:1px solid var(--line); border-radius:4px; }
  .hidden { display:none; }
</style>
</head>
<body>
<header>
  <h1>EvidenceLens dataset v2: validation review (65 rows, hold-out papers P005, P012, P020)</h1>
  <div class="bar">
    <label>Reviewer name <input type="text" id="reviewer" placeholder="your name"></label>
    <span id="progress"></span>
    <label>Show <select id="filter"><option value="all">all</option><option value="todo">undecided</option><option value="answerable">answerable</option><option value="refusal">refusal</option><option value="flagged">AI-flagged</option></select></label>
    <button id="acceptAll" title="Copies the AI proposal into every undecided row. You still have to read them.">Pre-fill undecided with AI proposal</button>
    <button class="primary" id="export">Export decisions (JSON)</button>
    <label><input type="file" id="import" accept=".json"> import</label>
  </div>
</header>
<div class="banner"><b>Decisions shown below are AI proposals (Claude), not human verification.</b>
Every row is marked <code>human_verified: false</code> in the dataset. Human verification is <b>pending</b> until the student
reviews the rows and exports a decisions file with the button above. Choices are saved automatically in this browser (localStorage)
until exported. Yellow passage = answer source; highlighted words also occur in the target.</div>
<main id="list"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById('data').textContent);
  const KEY = 'evidencelens_v2_validation_review_' + DATA.files['validation.jsonl'].slice(0, 12);
  let state = {};
  try { state = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { state = {}; }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} progress(); };
  const el = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) { if (k === 'class') n.className = v; else n.setAttribute(k, v); }
    for (const k of kids) n.append(k);
    return n;
  };
  const STOP = new Set('the a an of and or to in on for with by from is are was were its it that this as at be uses used use paper model'.split(' '));
  function highlight(text, target) {
    const words = new Set((target.toLowerCase().match(/[a-z0-9][a-z0-9.\-]*/g) || [])
      .map(w => w.replace(/[.\-]+$/, '')).filter(w => (w.length > 2 || /\d/.test(w)) && !STOP.has(w)));
    const frag = document.createDocumentFragment();
    const re = /[A-Za-z0-9][A-Za-z0-9.\-]*/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      const w = m[0].toLowerCase().replace(/[.\-]+$/, '').replace(/,/g, '');
      if (words.has(w)) {
        frag.append(text.slice(last, m.index));
        frag.append(el('mark', {}, m[0]));
        last = m.index + m[0].length;
      }
    }
    frag.append(text.slice(last));
    return frag;
  }
  const list = document.getElementById('list');
  const cards = [];
  DATA.rows.forEach((r, i) => {
    const st = state[r.id] || {};
    const card = el('section', { class: 'card', id: 'row-' + r.id });
    card.append(el('div', { class: 'meta' }, `#${i + 1} · ${r.id} · ${r.label} · ${r.variant} · ${r.paper_id}: ${r.paper_title}`));
    card.append(el('div', { class: 'q' }, r.question));
    const ol = el('ol', { class: 'ps' });
    const hlTarget = r.label === 'answerable' ? r.target : (r.group_answer || '');
    r.passages.forEach(p => {
      const li = el('li', { class: p.selection === 'answer_source' ? 'answer' : '' });
      li.append(r.label === 'answerable' && p.selection === 'answer_source' ? highlight(p.text, hlTarget) :
                (r.label === 'refusal' ? highlight(p.text, hlTarget) : p.text));
      li.append(el('span', { class: 'tag' }, `${p.selection} · ${p.chunk_id} p${p.page} [${p.start_char}:${p.end_char}]`));
      ol.append(li);
    });
    card.append(ol);
    card.append(el('div', {}, el('b', {}, 'Target: '), el('span', { class: 'target' }, r.target)));
    if (r.label === 'refusal' && r.group_answer) {
      card.append(el('div', { class: 'ref' }, 'Withheld answer for this question (not shown to the model; highlighted words above are overlaps to check): ' + r.group_answer));
    }
    const ai = el('div', { class: 'ai' }, 'AI proposal (Claude, not human-verified): ', el('b', {}, r.ai_decision),
      r.ai_flags.length ? ' · flags: ' + r.ai_flags.join(', ') : ' · no flags', el('br'), r.ai_notes);
    card.append(ai);
    const name = 'd_' + i;
    const controls = el('div', { class: 'controls' });
    const edit = el('textarea', { class: st.decision === 'edit' ? '' : 'hidden', placeholder: 'Edited target (one sentence ≤60 words, or INSUFFICIENT_EVIDENCE)' });
    edit.value = st.edited_target || '';
    ['approve', 'reject', 'edit'].forEach(d => {
      const inp = el('input', { type: 'radio', name, value: d });
      if (st.decision === d) inp.checked = true;
      inp.addEventListener('change', () => {
        state[r.id] = Object.assign(state[r.id] || {}, { decision: d, at: new Date().toISOString() });
        edit.classList.toggle('hidden', d !== 'edit');
        if (d === 'edit' && !edit.value) edit.value = r.target;
        paint(card, d); save();
      });
      controls.append(el('label', {}, inp, ' ' + d[0].toUpperCase() + d.slice(1)));
    });
    card.append(controls);
    edit.addEventListener('input', () => { state[r.id] = Object.assign(state[r.id] || {}, { edited_target: edit.value }); save(); });
    card.append(edit);
    const notes = el('textarea', { placeholder: 'Notes (why reject / what to change)' });
    notes.value = st.notes || '';
    notes.addEventListener('input', () => { state[r.id] = Object.assign(state[r.id] || {}, { notes: notes.value }); save(); });
    card.append(notes);
    paint(card, st.decision);
    list.append(card);
    cards.push([r, card]);
  });
  function paint(card, d) {
    card.classList.remove('done', 'rej', 'ed');
    if (d === 'approve') card.classList.add('done');
    if (d === 'reject') card.classList.add('rej');
    if (d === 'edit') card.classList.add('ed');
  }
  function progress() {
    const n = DATA.rows.filter(r => state[r.id] && state[r.id].decision).length;
    document.getElementById('progress').textContent = `${n} / ${DATA.rows.length} decided by you`;
  }
  document.getElementById('filter').addEventListener('change', e => {
    const f = e.target.value;
    cards.forEach(([r, c]) => {
      const dec = state[r.id] && state[r.id].decision;
      const show = f === 'all' || (f === 'todo' && !dec) || f === r.label || (f === 'flagged' && r.ai_flags.length);
      c.style.display = show ? '' : 'none';
    });
  });
  const rev = document.getElementById('reviewer');
  rev.value = state.__reviewer || '';
  rev.addEventListener('input', () => { state.__reviewer = rev.value; save(); });
  document.getElementById('acceptAll').addEventListener('click', () => {
    if (!confirm('Copy the AI proposal into every undecided row? These rows will be marked as pre-filled from AI so the export stays honest.')) return;
    DATA.rows.forEach(r => { if (!state[r.id] || !state[r.id].decision) state[r.id] = { decision: r.ai_decision, prefilled_from_ai: true, at: new Date().toISOString() }; });
    save(); location.reload();
  });
  document.getElementById('export').addEventListener('click', () => {
    const decided = DATA.rows.filter(r => state[r.id] && state[r.id].decision);
    if (!rev.value.trim()) { alert('Enter your name first.'); return; }
    const out = {
      kind: 'evidencelens_v2_validation_human_review',
      reviewer: rev.value.trim(),
      exported_at: new Date().toISOString(),
      dataset_files_sha256: DATA.files,
      complete: decided.length === DATA.rows.length,
      statement: 'Decisions below were made by the named human reviewer. Rows with prefilled_from_ai=true were pre-filled from the AI proposal.',
      decisions: DATA.rows.map(r => {
        const s = state[r.id] || {};
        return { id: r.id, ai_decision: r.ai_decision, human_decision: s.decision || null,
                 edited_target: s.decision === 'edit' ? (s.edited_target || '') : null, notes: s.notes || '',
                 prefilled_from_ai: !!s.prefilled_from_ai, decided_at: s.at || null };
      })
    };
    const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'validation_human_review_v2.json';
    document.body.append(a); a.click(); a.remove();
  });
  document.getElementById('import').addEventListener('change', e => {
    const f = e.target.files[0]; if (!f) return;
    f.text().then(t => {
      const j = JSON.parse(t);
      (j.decisions || []).forEach(d => { if (d.human_decision) state[d.id] = { decision: d.human_decision, edited_target: d.edited_target || '', notes: d.notes || '', prefilled_from_ai: d.prefilled_from_ai, at: d.decided_at }; });
      if (j.reviewer) state.__reviewer = j.reviewer;
      save(); location.reload();
    });
  });
  progress();
})();
</script>
</body>
</html>
"""

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'datasets/v2')
