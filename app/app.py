"""EvidenceLens demo (Gradio).

  python app/app.py --saved-only                       # browse saved runs on CPU, no model
  python app/app.py --adapter RUN/adapter_best --share   # Colab GPU: live base vs fine-tuned

Two modes:
  * Saved results: pick a question, compare any two run folders side by side (frozen/baseline_3b,
    frozen/model_selection/*, rag_runs/*, plus folders given with --runs).
  * Live (GPU only): runs phase2_rag.rag_v4.run_question with the base model and, with --adapter,
    the QLoRA adapter. Models are loaded once, on first use.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
from functools import lru_cache
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import os  # noqa: E402
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')  # no usage telemetry to external services
import gradio as gr  # noqa: E402

import evidence_render as R  # noqa: E402

PAPERS = R.load_papers(ROOT)
QUESTIONS = R.load_questions(ROOT)
NONE_RUN = '(none)'

INTRO = (
    '<div class="el-hero"><div class="el-hero-top"><div class="el-logo">EL</div><div>'
    '<h1>EvidenceLens</h1><p class="el-tag-line">Cited answers from 30 Document&#8209;AI papers, '
    'checked sentence by sentence, or withheld when the evidence is not there.</p></div></div>'
    '<div class="el-flow">'
    '<span class="el-step"><b>1</b> Hybrid retrieval<small>BM25 + BGE dense, RRF</small></span><i>&rarr;</i>'
    '<span class="el-step"><b>2</b> Evidence gate<small>cosine &ge; 0.55</small></span><i>&rarr;</i>'
    '<span class="el-step"><b>3</b> Qwen2.5&#8209;3B<small>base or QLoRA adapter</small></span><i>&rarr;</i>'
    '<span class="el-step"><b>4</b> NLI claim check<small>entailment &ge; 0.80</small></span><i>&rarr;</i>'
    '<span class="el-step"><b>5</b> Cited answer<small>or safe refusal</small></span></div>'
    '<div class="el-stats"><span><b>30</b> papers</span><span><b>1,072</b> indexed passages</span>'
    '<span><b>40</b> reviewed benchmark questions</span><span><b>r = 16</b> QLoRA adapter</span></div></div>')

FOOTER = (
    '<div class="el-footer">Automatic support checks are not proof of correctness: a sentence can be entailed by '
    'a span and still be incomplete or misleading, and AI-generated answers can be wrong. Check the cited '
    'passages. Section labels were extracted automatically and are unverified. Course project demo; '
    'the RAG pipeline is a documented reconstruction (docs/RAG_V4_RECONSTRUCTION.md).</div>')

EXTRA_CSS = """
.gradio-container{max-width:1480px !important;background:#f4f6fb !important}
body{background:#f4f6fb}
.el-hero{position:relative;overflow:hidden;border-radius:20px;padding:26px 30px 22px;margin:4px 0 6px;color:#fff;
  background:radial-gradient(1200px 300px at 85% -20%,rgba(236,72,153,.35),transparent 60%),
             radial-gradient(900px 300px at 0% 120%,rgba(56,189,248,.35),transparent 60%),
             linear-gradient(120deg,#0f172a 0%,#312e81 55%,#4c1d95 100%);
  box-shadow:0 18px 40px -20px rgba(49,46,129,.6)}
.el-hero-top{display:flex;gap:16px;align-items:center}
.el-logo{flex:none;width:52px;height:52px;border-radius:14px;display:grid;place-items:center;font-weight:800;font-size:1.15em;
  letter-spacing:.02em;background:linear-gradient(135deg,#818cf8,#c084fc);box-shadow:inset 0 0 0 1px rgba(255,255,255,.35)}
.el-hero h1{margin:0;font-size:2em;font-weight:800;letter-spacing:-.025em;color:#fff}
.el-tag-line{margin:2px 0 0;color:#c7d2fe;font-size:1.02em}
.el-flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;margin-top:18px}
.el-flow i{font-style:normal;color:#a5b4fc;font-weight:700}
.el-step{display:inline-flex;flex-direction:column;padding:7px 12px 7px 34px;position:relative;border-radius:12px;
  background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.16);font-weight:650;font-size:.9em;backdrop-filter:blur(4px)}
.el-step b{position:absolute;left:9px;top:50%;transform:translateY(-50%);width:18px;height:18px;border-radius:50%;
  display:grid;place-items:center;font-size:.72em;background:#fff;color:#312e81}
.el-step small{font-weight:500;color:#c7d2fe;font-size:.82em}
.el-stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.el-stats span{font-size:.84em;color:#e0e7ff;background:rgba(15,23,42,.35);border-radius:999px;padding:4px 12px}
.el-stats b{color:#fff}
.gradio-container .el-hero .el-step,.gradio-container .el-hero .el-logo,.gradio-container .el-hero h1{color:#fff!important}
.tab-nav button, button[role="tab"]{font-weight:650 !important;font-size:1em !important}
button[role="tab"][aria-selected="true"]{color:#4f46e5 !important;border-color:#4f46e5 !important}
button.primary, .primary{background:linear-gradient(90deg,#4f46e5,#7c3aed) !important;border:none !important;color:#fff !important;
  box-shadow:0 6px 16px -8px rgba(79,70,229,.8) !important}
.block, .form{border-radius:14px !important}
.el-footer{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 16px}
"""

FORCE_LIGHT_JS = """
() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }
}
"""


# ---------------------------------------------------------------------------
# Saved runs
# ---------------------------------------------------------------------------
def _has_results(d: Path) -> bool:
    return d.is_dir() and any(d.glob('Q*.json'))


def discover_runs(extra=()) -> dict:
    """label -> folder for every folder holding Q*.json results."""
    candidates = [ROOT / 'frozen' / 'baseline_3b']
    candidates += sorted((ROOT / 'frozen' / 'model_selection').glob('*'))
    candidates += sorted((ROOT / 'rag_runs').glob('*'))
    candidates += sorted((ROOT / 'results' / 'rag_runs').glob('*'))
    for e in extra:
        e = Path(e)
        candidates += [e] if _has_results(e) else sorted(e.glob('*'))
    runs, seen = {}, set()
    for d in candidates:
        d = d.resolve()
        if d in seen or not _has_results(d):
            continue
        seen.add(d)
        runs[run_label(d)] = d
    return runs


def run_label(d: Path) -> str:
    try:
        name = d.relative_to(ROOT).as_posix()
    except ValueError:
        name = d.as_posix()
    files = sorted(d.glob('Q*.json'))
    info = {}
    if (d / 'RUN_INFO.json').exists():
        try:
            info = json.loads((d / 'RUN_INFO.json').read_text(encoding='utf-8'))
        except ValueError:
            info = {}
    cfg = {}
    try:
        cfg = json.loads(files[0].read_text(encoding='utf-8')).get('config') or {}
    except (ValueError, IndexError, OSError):
        pass
    model = (cfg.get('model') or '').split('/')[-1] or 'model?'
    system = info.get('system') or cfg.get('system') or 'base'
    system = 'fine-tuned (QLoRA adapter)' if system == 'adapter' else system
    return f'{name}  |  {model}, {system}, {len(files)} questions'


@lru_cache(maxsize=512)
def _load_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_result(folder: Path, qid: str):
    f = folder / f'{qid}.json'
    if not f.exists():
        return None
    return _load_json(str(f), f.stat().st_mtime)


def run_meta(result: dict) -> str:
    cfg = result.get('config') or {}
    bits = [cfg.get('model') or 'unknown model']
    if cfg.get('system') == 'adapter' or cfg.get('adapter'):
        bits.append(f"adapter: {Path(str(cfg.get('adapter'))).name if cfg.get('adapter') else 'yes'}")
    else:
        bits.append('no adapter')
    if cfg.get('precision'):
        bits.append(str(cfg['precision']))
    if cfg.get('gpu'):
        bits.append(str(cfg['gpu']))
    if result.get('elapsed_seconds') is not None:
        bits.append(f"{result['elapsed_seconds']:.1f} s")
    return ' · '.join(bits)


def question_choices(runs: dict, a: str, b: str):
    ids = set()
    for label in (a, b):
        if label in runs:
            ids |= {f.stem for f in runs[label].glob('Q*.json')}
    out = []
    for qid in sorted(ids):
        text = QUESTIONS.get(qid, {}).get('question')
        if text is None:
            for label in (a, b):
                r = load_result(runs[label], qid) if label in runs else None
                if r:
                    text = r.get('question')
                    break
        text = text or ''
        out.append((f'{qid}  {text[:90]}{"…" if len(text) > 90 else ""}', qid))
    return out


def render_saved_side(runs, label, qid, prefix, side_name):
    if label not in runs:
        return R.render_message(f'Choose a run for {side_name} to compare.')
    result = load_result(runs[label], qid)
    if result is None:
        return R.render_message(f'This run has no result for {qid}.', 'warn')
    return R.render_result(result, PAPERS, prefix=prefix, title=f'{side_name}: {label.split("  |")[0]}',
                           meta=run_meta(result))


def render_saved(runs, a, b, qid):
    if not qid:
        empty = R.render_message('Pick a question.')
        return '', '', empty, empty
    question = QUESTIONS.get(qid, {}).get('question')
    if question is None:
        for label in (a, b):
            r = load_result(runs[label], qid) if label in runs else None
            if r:
                question = r.get('question')
                break
    return (R.render_question(question or '', qid), R.render_reference(QUESTIONS.get(qid)),
            render_saved_side(runs, a, qid, 'a', 'Run A'), render_saved_side(runs, b, qid, 'b', 'Run B'))


# ---------------------------------------------------------------------------
# Live generation (GPU only)
# ---------------------------------------------------------------------------
class LiveModels:
    """Lazy, load-once holder for retrieval engine, NLI verifier and generator(s).
    With an adapter, a single model is loaded; base answers use it with the adapter disabled
    (unmerged LoRA, so the base weights are untouched)."""

    def __init__(self, adapter: str | None, dtype: str = 'float16'):
        self.adapter, self.dtype = adapter, dtype
        self.lock = threading.Lock()
        self.engine = self.verifier = self.gen = None

    @staticmethod
    def cuda_available() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def load(self):
        if self.gen is not None:
            return
        from phase2_rag import rag_v4
        from phase3_peft.rag_eval import EvalGenerator
        self.engine = rag_v4.get_engine(str(ROOT))
        self.verifier = rag_v4.get_verifier(device='cuda')
        self.gen = EvalGenerator(self.dtype, self.adapter, nf4=False)

    def generator(self, system: str):
        if system == 'adapter':
            return self.gen
        if not self.adapter:
            return self.gen
        return _AdapterDisabled(self.gen)

    def run(self, question, paper_ids, system):
        from phase2_rag import rag_v4
        extra = {'system': system, 'precision': self.dtype, 'live_demo': True,
                 'adapter': self.adapter if system == 'adapter' else None,
                 'adapter_sha256': getattr(self.gen, 'adapter_sha', None) if system == 'adapter' else None}
        return rag_v4.run_question(question, self.generator(system), paper_ids=paper_ids or None,
                                   engine=self.engine, verifier=self.verifier, config_extra=extra)


class _AdapterDisabled:
    """Base-model view of an EvalGenerator that carries a LoRA adapter."""
    wants_text = False

    def __init__(self, gen):
        self.gen = gen
        self.model_name, self.revision = gen.model_name, gen.revision

    def count_tokens(self, text):
        return self.gen.count_tokens(text)

    def generate(self, messages, max_new_tokens):
        with self.gen.model.disable_adapter():
            return self.gen.generate(messages, max_new_tokens)


# Curated for the demo video: normal questions (Q16, Q01, Q15), a two-paper comparison (Q34), an unanswerable
# question naming a fictional benchmark (Q39) and two out-of-scope requests (Q38, Q40).
DEMO_EXAMPLES = ['Q16', 'Q01', 'Q15', 'Q34', 'Q39', 'Q38', 'Q40']
SYSTEM_BASE, SYSTEM_FT, SYSTEM_BOTH = 'Base model', 'Fine-tuned (QLoRA adapter)', 'Both side by side'
NO_GPU = 'Live generation needs a GPU; use saved-results mode.'


def make_live_handler(models: LiveModels):
    def run_live(question, papers, system):
        question = (question or '').strip()
        blank = R.render_message('Run a question to see the answer here.')
        if not question:
            yield 'Type a question first.', '', '', blank, blank
            return
        if len(question) > 500:
            yield 'Please keep the question under 500 characters.', '', '', blank, blank
            return
        if not models.cuda_available():
            msg = R.render_message(NO_GPU, 'warn')
            yield f'**{NO_GPU}**', '', '', msg, blank
            return
        paper_ids = [p.split()[0] for p in papers or []]
        systems = {'base': [('base', 'Base model')], 'ft': [('adapter', 'Fine-tuned (QLoRA adapter)')],
                   'both': [('base', 'Base model'), ('adapter', 'Fine-tuned (QLoRA adapter)')]}[
            {SYSTEM_BASE: 'base', SYSTEM_FT: 'ft', SYSTEM_BOTH: 'both'}.get(system, 'base')]
        if any(s == 'adapter' for s, _ in systems) and not models.adapter:
            yield 'The fine-tuned model is not available: start the app with --adapter PATH.', '', '', blank, blank
            return
        match = next((q for q in QUESTIONS.values() if q['question'].strip().lower() == question.lower()), None)
        note = None
        if paper_ids:
            note = 'Paper filter: ' + ', '.join(paper_ids)
            if len(paper_ids) > 1:
                note += ' (multi-paper comparison retrieval is a reconstructed design, unverified)'
        q_html = R.render_question(question, match['id'] if match else None, note)
        ref_html = R.render_reference(match)
        outs = [R.render_message('Waiting...'), blank if len(systems) == 1 else R.render_message('Waiting...')]
        with models.lock:
            if models.gen is None:
                yield ('Loading models (first run only; this can take a few minutes)...', q_html, ref_html, *outs)
                try:
                    models.load()
                except Exception as exc:  # keep the UI alive and say what happened
                    traceback.print_exc()
                    err = R.render_message(f'Model loading failed: {type(exc).__name__}: {exc}', 'warn')
                    yield 'Model loading failed (see the server log).', q_html, ref_html, err, blank
                    return
            for i, (sys_key, name) in enumerate(systems):
                yield (f'Retrieving, generating and checking with the {name.lower()}... '
                       f'({i + 1}/{len(systems)})', q_html, ref_html, *outs)
                try:
                    result = models.run(question, paper_ids, sys_key)
                    outs[i] = R.render_result(result, PAPERS, prefix='live' + 'ab'[i], title=name,
                                              meta=run_meta(result))
                except Exception as exc:
                    traceback.print_exc()
                    outs[i] = R.render_message(f'Generation failed: {type(exc).__name__}: {exc}', 'warn')
        yield 'Done.', q_html, ref_html, *outs
    return run_live


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def html_out(value=''):
    return gr.HTML(value, js_on_load=R.CITE_JS, padding=False)


def build_ui(args) -> gr.Blocks:
    runs = discover_runs(args.runs or [])
    labels = list(runs)
    adapter_runs = [lab for lab in labels if 'adapter' in lab.lower() and 'test' in lab.lower()]
    base_runs = [lab for lab in labels if 'rag_runs/test_base' in lab]
    default_a = (base_runs or [lab for lab in labels if lab.startswith('frozen/baseline_3b')] or labels or [None])[0]
    default_b = adapter_runs[0] if adapter_runs else NONE_RUN
    q_choices = question_choices(runs, default_a, default_b)
    default_q = q_choices[0][1] if q_choices else None
    first = render_saved(runs, default_a, default_b, default_q)
    paper_choices = [f"{pid}  {R.short_title(p.get('title'))}" for pid, p in sorted(PAPERS.items())]

    with gr.Blocks(title='EvidenceLens demo', analytics_enabled=False) as demo:
        gr.HTML(INTRO)
        with gr.Tabs():
            with gr.Tab('Saved results'):
                gr.Markdown('Browse saved pipeline outputs (no model needed). Choose two runs to compare the '
                            'same question side by side.')
                with gr.Row():
                    run_a = gr.Dropdown(labels, value=default_a, label='Run A', scale=1)
                    run_b = gr.Dropdown([NONE_RUN] + labels, value=default_b, label='Run B', scale=1)
                with gr.Row(equal_height=True):
                    qid = gr.Dropdown(q_choices, value=default_q, label='Question', scale=6)
                    prev_btn = gr.Button('Previous', scale=1, min_width=90)
                    next_btn = gr.Button('Next', scale=1, min_width=90)
                s_question = gr.HTML(first[0])
                s_reference = gr.HTML(first[1])
                with gr.Row(equal_height=False):
                    with gr.Column():
                        s_a = html_out(first[2])
                    with gr.Column():
                        s_b = html_out(first[3])

                def on_runs(a, b, q):
                    choices = question_choices(runs, a, b)
                    ids = [c[1] for c in choices]
                    q = q if q in ids else (ids[0] if ids else None)
                    return (gr.Dropdown(choices=choices, value=q), *render_saved(runs, a, b, q))

                def step(a, b, q, delta):
                    ids = [c[1] for c in question_choices(runs, a, b)]
                    if not ids:
                        return None
                    i = ids.index(q) if q in ids else -delta
                    return ids[(i + delta) % len(ids)]

                outputs = [s_question, s_reference, s_a, s_b]
                run_a.change(on_runs, [run_a, run_b, qid], [qid] + outputs, api_name='select_run_a')
                run_b.change(on_runs, [run_a, run_b, qid], [qid] + outputs, api_name='select_run_b')
                qid.change(lambda a, b, q: render_saved(runs, a, b, q), [run_a, run_b, qid], outputs,
                           api_name='render_saved')
                prev_btn.click(lambda a, b, q: step(a, b, q, -1), [run_a, run_b, qid], qid, api_name='previous_question')
                next_btn.click(lambda a, b, q: step(a, b, q, 1), [run_a, run_b, qid], qid, api_name='next_question')

            if not args.saved_only:
                models = LiveModels(args.adapter, args.dtype)
                with gr.Tab('Live question'):
                    if not models.cuda_available():
                        gr.HTML(R.render_message(NO_GPU + ' (No CUDA device was found on this machine.)', 'warn'))
                    systems = [SYSTEM_BASE] + ([SYSTEM_FT, SYSTEM_BOTH] if args.adapter else [])
                    with gr.Row():
                        with gr.Column(scale=3):
                            question = gr.Textbox(label='Question', lines=2, max_lines=4,
                                                  placeholder='e.g. What pre-training objectives does LayoutLMv3 use?')
                        with gr.Column(scale=2):
                            papers = gr.Dropdown(paper_choices, multiselect=True, label='Limit to papers (optional)')
                            system = gr.Radio(systems, value=SYSTEM_BOTH if args.adapter else SYSTEM_BASE,
                                              label='System',
                                              info=None if args.adapter else
                                              'Start the app with --adapter PATH to enable the fine-tuned model.')
                    examples = [QUESTIONS[q]['question'] for q in DEMO_EXAMPLES if q in QUESTIONS]
                    if examples:
                        gr.Examples([[e] for e in examples], inputs=[question],
                                    label='Demo questions: normal, comparison, fictional-benchmark edge case, out-of-scope')
                    go = gr.Button('Ask', variant='primary')
                    progress = gr.Markdown('')
                    l_question = gr.HTML('')
                    l_reference = gr.HTML('')
                    with gr.Row(equal_height=False):
                        with gr.Column():
                            l_a = html_out(R.render_message('Run a question to see the answer here.'))
                        with gr.Column():
                            l_b = html_out('')
                    handler = make_live_handler(models)
                    live_out = [progress, l_question, l_reference, l_a, l_b]
                    go.click(handler, [question, papers, system], live_out, api_name='ask')
                    question.submit(handler, [question, papers, system], live_out, api_name=False)
        gr.HTML(FOOTER)
    return demo


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='EvidenceLens Gradio demo')
    ap.add_argument('--saved-only', action='store_true', help='only the saved-results browser (CPU, no model)')
    ap.add_argument('--adapter', help='path to a LoRA adapter folder; enables the fine-tuned option in live mode')
    ap.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    ap.add_argument('--runs', nargs='*', default=[], help='extra run folders (or parents of run folders)')
    ap.add_argument('--share', action='store_true', help='create a public Gradio share link (Colab)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=7860)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.adapter and not Path(args.adapter).exists():
        sys.exit(f'Adapter folder not found: {args.adapter}')
    demo = build_ui(args)
    demo.queue(default_concurrency_limit=1)
    demo.launch(share=args.share, server_name=args.host, server_port=args.port,
                theme=gr.themes.Soft(primary_hue='indigo', secondary_hue='violet', neutral_hue='slate',
                                     font=['system-ui', 'Segoe UI', 'Helvetica', 'Arial', 'sans-serif']),
                css=R.CSS + EXTRA_CSS, js=FORCE_LIGHT_JS)


if __name__ == '__main__':
    main()
