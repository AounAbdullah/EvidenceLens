"""Model-selection analysis for EvidenceLens (Qwen2.5-1.5B / Qwen2.5-3B / Qwen3-4B-2507).

Separation of concerns:
  * Mechanical metrics (status counts, attempts, tokens, timing, format checks,
    evidence identity, citation-ID validity) are computed here from the frozen
    run files.
  * Quality judgments (correctness, citation support, refusal) are NOT computed:
    they are loaded from the hand-written AI-assisted file
    judgments_ai_assisted.json (AI assessor, not human review).

Reads only frozen/ and evaluation/; writes only into analysis/model_selection/.
Run:  PYTHONIOENCODING=utf-8 python analysis/model_selection/analyze.py
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "frozen" / "model_selection"
OUT = Path(__file__).resolve().parent
MODELS = ["Qwen__Qwen2.5-1.5B-Instruct", "Qwen__Qwen2.5-3B-Instruct", "Qwen__Qwen3-4B-Instruct-2507"]
QIDS = ["Q05", "Q06", "Q08", "Q12", "Q15", "Q20", "Q31", "Q34", "Q36", "Q37"]
# Public approximate parameter counts (billions). Weight memory is an ESTIMATE, not a measurement.
PARAMS_B = {MODELS[0]: 1.5, MODELS[1]: 3.1, MODELS[2]: 4.0}
TOKEN = "INSUFFICIENT_EVIDENCE"
CITE_RE = re.compile(r"\[|\]|\bP\d{3}\b|_E\d+|_C\d{5}|\bp\.\s*\d")
SENT_RE = re.compile(r"[.!?](?:\s+)(?=[A-Z])")


def load(model: str, qid: str) -> dict:
    return json.loads((RUNS / model / f"{qid}.json").read_text(encoding="utf-8"))


def format_flags(text: str) -> dict:
    t = text.strip()
    abst = t.upper().replace(" ", "_") == TOKEN
    return {
        "abstention": abst,
        "abstention_token_exact": abst and t == TOKEN,
        "citation_or_id_in_text": (not abst) and bool(CITE_RE.search(t)),
        "multiple_sentences": (not abst) and bool(SENT_RE.search(t)),
        "over_60_words": len(t.split()) > 60,
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    reviewed = json.loads((ROOT / "evaluation" / "reviewed_questions_final.json").read_text(encoding="utf-8"))
    ref = {r["id"]: r for r in reviewed}
    J = json.loads((OUT / "judgments_ai_assisted.json").read_text(encoding="utf-8"))
    judg, ceiling = J["judgments"], J["evidence_ceiling"]

    # --- 1. Evidence identity across models -------------------------------
    identity = {}
    for q in QIDS:
        sigs = []
        for m in MODELS:
            d = load(m, q)
            sigs.append(json.dumps({
                "retrieval": [[c.get("chunk_id") for c in r["candidates"]] for r in d["retrieval"]],
                "selected": [(u["evidence_id"], u["chunk_id"], u["text"]) for u in d["selected_units"]],
            }, sort_keys=True))
        identity[q] = len(set(sigs)) == 1
    cfg_keys = ["prompt_sha256", "corpus_sha256", "decoding", "max_new_tokens", "max_input_tokens",
                "nli_threshold", "verifier_model", "pipeline", "gpu", "max_attempts"]
    cfgs = {m: json.loads((RUNS / m / "runtime.json").read_text(encoding="utf-8")) for m in MODELS}
    config_identical = {k: len({json.dumps(cfgs[m].get(k)) for m in MODELS}) == 1 for k in cfg_keys}

    rows, summary_models = [], {}
    for m in MODELS:
        status_counts: dict[str, int] = {}
        attempt_status: dict[str, int] = {}
        all_attempts, first_call_seen = [], False
        fmt_tot = {"citation_or_id_in_text": 0, "multiple_sentences": 0, "over_60_words": 0,
                   "abstention_not_exact_token": 0, "hit_token_cap": 0}
        per_q_gen, per_q_out, answered_words = [], [], []
        rel, raw, sup, refusals, errors = [], [], [], [], 0
        invalid_cites = 0
        for q in QIDS:
            d = load(m, q)
            jq = judg[m][q]
            status_counts[d["status"]] = status_counts.get(d["status"], 0) + 1
            atts = d["attempts"]
            for i, a in enumerate(atts):
                attempt_status[a["status"]] = attempt_status.get(a["status"], 0) + 1
                f = format_flags(a["raw_generation"])
                for k in ("citation_or_id_in_text", "multiple_sentences", "over_60_words"):
                    fmt_tot[k] += f[k]
                fmt_tot["abstention_not_exact_token"] += f["abstention"] and not f["abstention_token_exact"]
                fmt_tot["hit_token_cap"] += bool(a["hit_token_cap"])
                all_attempts.append({**a, "qid": q, "first_call": not first_call_seen})
                first_call_seen = True
            gen_s = sum(a["generation_seconds"] for a in atts)
            out_t = sum(a["output_tokens"] for a in atts)
            if atts:
                per_q_gen.append(gen_s)
                per_q_out.append(out_t)
            unit_ids = {u["evidence_id"] for u in d["selected_units"]} | {u["evidence_id"] for u in d["candidate_units"]}
            n_invalid = sum(e not in unit_ids for c in d["claims"] for e in c["evidence_ids"])
            invalid_cites += n_invalid
            if d["status"] == "answered":
                answered_words.append(sum(len(c["text"].split()) for c in d["claims"]))
            # attempts per paper slot needed for the accepted one
            slots = sorted({a["paper_id"] for a in atts})
            max_att = max((a["attempt"] for a in atts), default=0)
            first = [a for a in atts if a["attempt"] == 1]
            if len(jq["support"]) != len(d["claims"]):
                raise SystemExit(f"support list length mismatch {m} {q}")
            answerable = ref[q]["answerable"] == "yes"
            if answerable:
                rel.append(jq["released_correctness"])
                raw.append(jq["raw_correctness"])
            else:
                refusals.append(jq["refusal_correct"])
            sup.extend(jq["support"])
            errors += bool(jq["material_error"])
            rows.append({
                "model": m, "question_id": q, "question": d["question"],
                "answerable": ref[q]["answerable"], "pipeline_status": d["status"], "reason_code": d.get("reason"),
                "n_claims": len(d["claims"]), "paper_slots": len(slots), "generation_calls": len(atts),
                "max_attempt_used": max_att,
                "attempt1_statuses": ";".join(f"{a['paper_id']}:{a['status']}" for a in first),
                "output_tokens_total": out_t, "generation_seconds_total": round(gen_s, 3),
                "elapsed_seconds": d["elapsed_seconds"],
                "hit_token_cap_any": any(a["hit_token_cap"] for a in atts),
                "invalid_citation_ids": n_invalid,
                "evidence_identical_across_models": identity[q],
                "released_correctness_AI": jq["released_correctness"],
                "raw_attempt1_correctness_AI": jq["raw_correctness"],
                "claim_support_scores_AI": ";".join(str(s) for s in jq["support"]),
                "refusal_correct_AI": jq["refusal_correct"],
                "material_error_AI": jq["material_error"],
                "evidence_ceiling_AI": ceiling[q]["score"],
                "reason_AI": jq["reason"],
                "answer": d["answer"].replace("\n", " "),
            })
        # throughput: exclude each model's first generation call (CUDA/kernel warm-up)
        warm = [a for a in all_attempts if not a["first_call"]]
        long_ = [a for a in warm if a["output_tokens"] >= 15]
        tok_s_agg = sum(a["output_tokens"] for a in warm) / sum(a["generation_seconds"] for a in warm)
        params = PARAMS_B[m]
        n_ans = len(rel)
        summary_models[m] = {
            "pipeline_status_counts": status_counts,
            "attempt_status_counts": attempt_status,
            "generation_calls": len(all_attempts),
            "retry_calls (attempt 2)": sum(a["attempt"] == 2 for a in all_attempts),
            "format_problems_in_raw_attempts": fmt_tot,
            "mean_generation_seconds_per_question_with_generation": round(st.mean(per_q_gen), 3),
            "total_generation_seconds": round(sum(per_q_gen), 3),
            "first_call_generation_seconds (warm-up, excluded from tok/s)": all_attempts[0]["generation_seconds"],
            "tokens_per_second_aggregate_excl_first_call": round(tok_s_agg, 2),
            "tokens_per_second_median_calls_ge15_tokens": round(st.median(a["output_tokens"] / a["generation_seconds"] for a in long_), 2),
            "mean_output_tokens_per_call": round(st.mean(a["output_tokens"] for a in all_attempts), 1),
            "mean_released_answer_words": round(st.mean(answered_words), 1),
            "invalid_citation_ids": invalid_cites,
            "est_fp16_weight_memory_GB (params x 2 bytes, estimate)": round(params * 2, 1),
            "est_nf4_weight_memory_GB (params x 0.5 bytes, estimate, excl. overhead)": round(params * 0.5, 2),
            "AI_assisted": {
                "answerable_questions": n_ans,
                "released_correctness_sum": sum(rel), "released_correctness_mean": mean(rel),
                "released_fully_correct": sum(x == 1 for x in rel),
                "raw_attempt1_correctness_sum": sum(raw), "raw_attempt1_correctness_mean": mean(raw),
                "released_claims": len(sup), "claim_support_mean": mean(sup),
                "claims_fully_supported": sum(s == 1 for s in sup),
                "answers_with_material_error": errors,
                "unanswerable_refused": f"{sum(bool(r) for r in refusals)}/{len(refusals)}",
            },
        }
        summary_models[m]["params_billion_public_approx"] = params

    with (OUT / "model_selection_judgments.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "note": "Mechanical numbers computed from frozen run files. Fields under AI_assisted come from judgments_ai_assisted.json (AI assessor, not human review). No GPU memory was measured during these runs; memory figures are parameter-count estimates.",
        "questions": QIDS,
        "evidence_identical_across_models": identity,
        "all_evidence_identical": all(identity.values()),
        "runtime_config_identical": config_identical,
        "evidence_ceiling_AI": {q: ceiling[q]["score"] for q in QIDS},
        "models": summary_models,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
