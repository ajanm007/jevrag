"""Fresh paired end-to-end evaluation; preparation and fixture CLI are offline.

A future approved provider adapter can implement the two callables in Backend.
There is deliberately no live-provider CLI or implicit key lookup in this file.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jevrag.benchmarks import closed_pool, musique, twowiki
from jevrag.decision import StubDecision
from jevrag.eval.crc import canonical_qid, crc_answered
from jevrag.pipeline import (PipelineConfig, build_pipeline_from_chunks,
                              answer_question, answer_question_fixed,
                              CrcSpec, JOINT_ABSTAIN, calibrate_rule)
from scripts.run_suite import load_suite_records, score_alias_aware, sha256_file

SEED = 20261231
SOURCE = {
    "twowiki": (twowiki.HF_REPO_ID, "612bc5039a457880d9e7d84c3b0a4cf154b70e4f", twowiki.HF_FILE, twowiki.LICENSE),
    "musique": (musique.HF_REPO_ID, "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321", musique.HF_FILE, musique.LICENSE),
}
GENERATOR_CANDIDATES = {
    "qwen": {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28"},
    "mistral": {"repo": "mistralai/Mistral-7B-Instruct-v0.3", "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71"},
}
SOURCE_HASHES = {
    "twowiki": "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d",
    "musique": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}
N_CAL, N_REPORT = 30, 50
ALPHA = 0.3
SUFFICIENCY_THRESHOLD = 0.7  # existing pipeline default at e713ea5; explicitly frozen
MAX_ROUNDS = 3
PASSAGE_CHAR_CAP = 1000
# No aggregate truncation: 3k <= 9 passages, all fit (including separators).
MAX_CONTEXT_CHARS = MAX_ROUNDS * 3 * PASSAGE_CHAR_CAP + 2 * (MAX_ROUNDS * 3 - 1)
# Same selection / generator / retrieval policy in both arms; gated alone
# has early stopping and post-generation abstention. No shared memo cache.
GRID = {"twowiki": {"per_round_k": 2, "candidate_pool_cap": 12},
        "musique": {"per_round_k": 3, "candidate_pool_cap": 18}}
PROMPT = ("Answer the question using only the provided passages. Give a short answer, "
          "without additional explanation. If evidence is insufficient, say unknown.\n"
          "Passages:\n{context}\nQuestion: {question}\nAnswer:")


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prepare(dataset, raw, output):
    """Freeze 30 calibration / 50 report IDs by seeded stratified sampling."""
    raw, output = Path(raw), Path(output)
    repo, revision, filename, license_ = SOURCE[dataset]
    raw_sha = sha256_file(raw)
    if raw_sha != SOURCE_HASHES[dataset]:
        raise ValueError("dataset source hash does not match the pinned snapshot")
    records = twowiki.load_twowiki(raw)[0] if dataset == "twowiki" else musique.load_musique(raw)
    # Keep answerable, fully resolved questions; dedupe question text before the split.
    # Deterministic choice of lowest canonical ID on text duplicates.
    eligible, seen = [], set()
    for r in sorted(records, key=lambda x: canonical_qid(x["id"])):
        text = " ".join(r["question"].split()).casefold()
        if text in seen or not r.get("_supporting_local") or not r.get("answerable", True):
            continue
        idx = {p["idx"] for p in r["_paragraphs"]}
        if not set(r["_supporting_local"]) <= idx:
            continue
        if dataset == "twowiki" and not set(r["_supporting_titles"]) <= {p["title"] for p in r["_paragraphs"]}:
            continue
        seen.add(text)
        eligible.append(r)
    if len({canonical_qid(r["id"]) for r in eligible}) != len(eligible):
        raise ValueError("duplicate source IDs")
    sample, sh = closed_pool.sample_questions(eligible, n=N_CAL+N_REPORT, seed=SEED)
    cal, held, split = closed_pool.split_calibrate_report(sample, N_CAL, N_REPORT, SEED)
    if (len(cal), len(held)) != (N_CAL, N_REPORT):
        raise ValueError("insufficient eligible rows")
    src = {"repo": repo, "revision": revision, "file": filename, "bytes": raw.stat().st_size,
           "sha256": raw_sha, "license": license_}
    header = {"dataset": dataset, "source": src, "seed": SEED,
              "split_seed": split["split_seed"], "n": len(sample),
              "n_calibrate": N_CAL, "n_report": N_REPORT,
              "sample_rule": sh["stratify_rule"], "strata_counts": sh["strata_counts"],
              "strata_taken": sh["strata_taken"], "metric_definitions": {"em": "alias-aware exact match"}}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    closed_pool.build_suite_records(output, sample, cal+held, header, pool_mode="per_question")
    _, rows = load_suite_records(output)
    return {"dataset": dataset, "source": src, "eligible": len(eligible),
            "records_sha256": sha256_file(output), "grid": GRID[dataset],
            "supporting_title_overlap": supporting_title_overlap(rows),
            "calibrate_ids": sorted(canonical_qid(r["id"]) for r in rows if r["split"] == "calibrate"),
            "report_ids": sorted(canonical_qid(r["id"]) for r in rows if r["split"] == "report")}


def verified_rows(records_path, manifest):
    """Refuse modified inputs, wrong splits and changed dataset provenance."""
    if sha256_file(records_path) != manifest["records_sha256"]:
        raise ValueError("records hash mismatch")
    header, rows = load_suite_records(records_path)
    if (header["dataset"] != manifest["dataset"] or header["source"] != manifest["source"] or
            header["source"]["sha256"] != SOURCE_HASHES[header["dataset"]] or
            header["source"]["revision"] != SOURCE[header["dataset"]][1] or
            manifest["grid"] != GRID[header["dataset"]]):
        raise ValueError("dataset provenance mismatch")
    for split, n in (("calibrate", N_CAL), ("report", N_REPORT)):
        ids = sorted(canonical_qid(r["id"]) for r in rows if r["split"] == split)
        if len(ids) != n or ids != manifest[f"{split}_ids"]:
            raise ValueError("split manifest mismatch")
    if manifest["supporting_title_overlap"] != supporting_title_overlap(rows):
        raise ValueError("supporting-title overlap diagnostic mismatch")
    return rows


def serialize_evidence(question, evidence, supporting_ids=()):
    """Return the identical prompt plus local-only passage visibility audit.

    No aggregate truncation of a later round. Long passages retain a fixed
    per-passage cap; an exceeded context expectation fails before generation.
    The gold supporting IDs are used only in the returned audit, not prompt.
    """
    parts, ids, truncated = [], [], []
    for p in evidence:
        raw = str(p.get("title", "")) + "\n" + str(p.get("text", ""))
        pid = p.get("id")
        ids.append(pid)
        if len(raw) > PASSAGE_CHAR_CAP:
            truncated.append(pid)
        parts.append(raw[:PASSAGE_CHAR_CAP])
    context = "\n\n".join(parts)
    if len(context) > MAX_CONTEXT_CHARS or len(evidence) > MAX_ROUNDS * 3:
        raise ValueError("retrieved context exceeds frozen passage budget; no silent clipping")
    known_ids = {p for p in ids if p is not None}
    gold = set(supporting_ids)
    audit = {"retrieved": len(evidence), "sent": len(parts), "omitted": 0,
             "truncated_passages": len(truncated), "context_chars": len(context),
             "supporting_retrieved": len(known_ids & gold),
             "supporting_omitted": 0,
             "supporting_truncated": len(set(truncated) & gold),
             "supporting_not_retrieved": len(gold - known_ids),
             "passage_ids": ids, "truncated_ids": truncated}
    return PROMPT.format(context=context, question=question), audit


def generator_prompt(question, evidence):
    return serialize_evidence(question, evidence)[0]


class EvidenceHistory(dict):
    """Capture exact selected paragraph IDs from production retrieval seam."""
    def __init__(self):
        super().__init__()
        self.rounds = []
    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.rounds.append([p["id"] for p in value])


def evidence_growth(history):
    rounds = history.rounds
    return {"round_evidence_ids": rounds,
            "round3_no_new_passage": (not bool(set(rounds[2]) - (set(rounds[0]) | set(rounds[1]))))
                                     if len(rounds) >= 3 else None}


def supporting_title_overlap(rows):
    titles = {split: {p["title"] for r in rows if r["split"] == split
                              for p in r["paragraphs"] if p["id"] in r["supporting_ids"]}
              for split in ("calibrate", "report")}
    return {"calibrate_unique": len(titles["calibrate"]), "report_unique": len(titles["report"]),
            "shared": len(titles["calibrate"] & titles["report"])}


def schedule(rows, dataset, family, split):
    """Paired, seeded order with both arms adjacent; split barrier enforced by caller."""
    rng = random.Random(json_hash([SEED, dataset, family, split]))
    ordered = sorted((r for r in rows if r["split"] == split), key=lambda r: canonical_qid(r["id"]))
    rng.shuffle(ordered)
    for r in ordered:
        arms = ["fixed", "gated"]
        rng.shuffle(arms)
        for arm in arms:
            yield r, arm


@dataclass
class Backend:
    """A fresh decision backend and generator for one question-arm pair.

    Generator takes the frozen formatted prompt and returns (text, usage mapping),
    including request_id, model,
    input/output_tokens and actual billed_usd if known. Decision uses existing
    DecisionResult metadata; historical cost_usd estimates are never billing.
    Providers must disable retries or expose attempt telemetry where possible.
    """
    decision: Any
    generate: Callable


class AttemptCap(RuntimeError):
    pass


def known_count(x):
    return x if type(x) is int and x >= 0 else None


def known_usd(x):
    return float(x) if type(x) in (float, int) and math.isfinite(x) and x >= 0 else None


def sum_known(values):
    values = list(values)
    return sum(values) if all(v is not None for v in values) else None


class Ledger:
    """Append-only logical call attempts, including failures and interrupted calls.

    A start row is flushed before dispatch, so interruption is visible. We
    count SDK invocations, not unobservable provider transport retries.
    """
    def __init__(self, file, max_attempts):
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("positive logical-call cap required")
        self.file, self.max_attempts, self.count = file, max_attempts, 0

    def record(self, value):
        self.file.write(json.dumps(value, allow_nan=False) + "\n")
        self.file.flush()

    def call(self, key, stage, fn, *args):
        if self.count >= self.max_attempts:
            raise AttemptCap("logical-call cap reached; stop before dispatch")
        self.count += 1
        event = {"pair": key, "stage": stage, "attempt": self.count}
        self.record(dict(event, event="start"))
        start = time.perf_counter()
        try:
            out = fn(*args)
            meta = out[1] if stage == "generator" else out.metadata
            meta = meta if isinstance(meta, dict) else {}
            # JevDecision historically maps absent usage to 0. Treat its
            # ambiguous zeros as unknown unless the adapter attests usage.
            counts = {k: known_count(meta.get(k)) for k in ("input_tokens", "output_tokens")}
            if meta.get("backend") == "jev" and not meta.get("usage_known"):
                counts = {k: (v if v else None) for k, v in counts.items()}
            self.record(dict(event, event="finish", status="ok", latency_ms=(time.perf_counter()-start)*1000,
                             model=meta.get("model"), request_id=meta.get("request_id"),
                             billed_usd=known_usd(meta.get("billed_usd")),
                             transport_attempts=known_count(meta.get("transport_attempts")), **counts))
            return out
        except Exception as exc:
            # No raw exception body (may contain credentials). Missing cost
            # isn't zero; don't silently substitute or retry.
            self.record(dict(event, event="finish", status="error", latency_ms=(time.perf_counter()-start)*1000,
                             error_type=type(exc).__name__, billed_usd=None,
                             input_tokens=None, output_tokens=None, request_id=None,
                             transport_attempts=None))
            raise


class MeteredDecision:
    def __init__(self, inner, ledger, key, stage):
        self.inner, self.ledger, self.key, self.stage = inner, ledger, key, stage
    def ask(self, state, questions):
        return self.ledger.call(self.key, self.stage, self.inner.ask, state, questions)


def run_pair(row, arm, dataset, family, factory, ledger, spec=None):
    """Actual production pipeline path, with per-stage ledger instrumentation."""
    key = [dataset, family, row["split"], canonical_qid(row["id"]), arm]
    start = time.perf_counter()
    try:
        backend = factory(family)
    except Exception as exc:
        return {"pair": key, "outcome": "error", "em": False, "f1": 0.0,
                "wall_ms": (time.perf_counter()-start)*1000, "error_type": type(exc).__name__}
    def decision(stage):
        return MeteredDecision(backend.decision, ledger, key, stage)
    context_audit = None
    def generate(question, evidence):
        nonlocal context_audit
        prompt, context_audit = serialize_evidence(question, evidence, row.get("supporting_ids", []))
        return ledger.call(key, "generator", backend.generate, prompt)
    grid = GRID.get(dataset, GRID["twowiki"])
    cfg = PipelineConfig(chunk_decision=decision("chunk"), selection_decision=decision("selection"),
                         sufficiency_decision=decision("sufficiency"), abstain_decision=decision("abstain"),
                         cache_decision=decision("cache"), answer_fn=generate, max_rounds=MAX_ROUNDS, oversample=2,
                         sufficiency_threshold=SUFFICIENCY_THRESHOLD,
                         memoize_selection=True, crc_specs={JOINT_ABSTAIN: spec} if spec else {}, **grid)
    # Golds never sent in question state to the model; pipeline uses the gold
    # solely for its evaluation record. Scoring is local, alias-aware.
    chunks = [{"id": p["id"], "title": p["title"], "text": p["text"]} for p in row["paragraphs"]]
    try:
        ctx = build_pipeline_from_chunks(cfg, key[3], chunks)
        history = EvidenceHistory()
        ctx.evidence_log = history
        q = {"id": key[3], "question": row["question"], "answer": row["answer"], "type": row.get("type", "unknown")}
        out = answer_question_fixed(q, ctx, n_rounds=MAX_ROUNDS) if arm == "fixed" else answer_question(q, ctx)
        sc = score_alias_aware(out["prediction"], row["answer"], row.get("aliases", []))
        return {"pair": key, "outcome": out["outcome"], "em": sc["em"], "f1": sc["f1"],
                "confidence": (out.get("abstain") or {}).get("record", {}).get("confidence"),
                "rounds": (out.get("sufficiency") or {}).get("record", {}).get("rounds_used", out.get("rounds_used")),
                "wall_ms": (time.perf_counter()-start)*1000,
                "thresholds": out.get("thresholds"), "prediction": out["prediction"],
                "context_audit": context_audit, "growth": evidence_growth(history),
                "calibration_sha": json_hash({"alpha": spec.alpha, "keys": list(spec.keys),
                                               "scores": list(spec.scores), "correct": list(spec.correct)}) if spec else None}
    except Exception as exc:
        return {"pair": key, "outcome": "error", "em": False, "f1": 0.0,
                "wall_ms": (time.perf_counter()-start)*1000, "error_type": type(exc).__name__}
    finally:
        close = getattr(backend.decision, "close", None)
        if callable(close):
            close()


def calibration_spec(rows):
    """Freeze abstention only using completed calibration gated predictions.

    Early-stop threshold remains fixed. Failed or incomplete calibration must
    not quietly change the denominator; stop before report.
    """
    gated = [r for r in rows if r["pair"][2] == "calibrate" and r["pair"][4] == "gated"]
    if not gated or any(r["outcome"] == "error" or r.get("confidence") is None for r in gated):
        raise ValueError("incomplete calibration, no report run")
    return CrcSpec(alpha=ALPHA, scores=[r["confidence"] for r in gated],
                   correct=[float(r["em"]) for r in gated], keys=[r["pair"][3] for r in gated])


def calibration_summary(spec):
    rule = calibrate_rule(JOINT_ABSTAIN, spec)
    accepted = (0 if rule.abstain_all else sum(bool(v) for v in
                 crc_answered(spec.scores, spec.keys, rule.threshold)))
    n = len(spec.keys)
    coverage = accepted/n
    return {"threshold": None if rule.abstain_all else rule.threshold,
            "abstain_all": rule.abstain_all, "n": n,
            "accepted": accepted, "coverage": coverage,
            "degenerate": accepted in (0, n)}


def execute(rows, dataset, family, factory, ledger, result_file, calibration_file=None):
    """Execute in split order; persist every result, halt on any error.

    No retry/resume: partial file retained and explicitly incomplete. Callers
    must provide a fresh output directory per run and never recycle failed rows.
    """
    results = []
    spec = None
    for split in ("calibrate", "report"):
        if split == "report":
            spec = calibration_spec(results)
            diag = calibration_summary(spec)
            if calibration_file is not None:
                calibration_file.write(json.dumps(diag, allow_nan=False) + "\n")
                calibration_file.flush()
            if diag["degenerate"]:
                return results, False
        for row, arm in schedule(rows, dataset, family, split):
            result = run_pair(row, arm, dataset, family, factory, ledger,
                              spec if arm == "gated" else None)
            results.append(result)
            result_file.write(json.dumps(result, allow_nan=False) + "\n")
            result_file.flush()
            if result["outcome"] == "error":
                return results, False
    return results, True


def metrics(rows):
    n = len(rows)
    served = [r for r in rows if r["outcome"] == "answer"]
    good = sum(r["em"] for r in served)
    return {"n": n, "served": len(served), "errors": sum(r["outcome"] == "error" for r in rows),
            "coverage": len(served)/n, "served_em": good/len(served) if served else None,
            "marginal_risk": (len(served)-good)/n, "served_correct_per_question": good/n,
            "served_f1_per_question": sum(r["f1"] for r in served)/n,
            "wall_ms_mean": sum(r["wall_ms"] for r in rows)/n}


def paired_report(rows, ledger_rows, expected_ids, *, expected_calibrate_ids, bootstrap=2000):
    """Report holdout pairs only, reject missing/duplicate/foreign pairs.

    All error/abstain outcomes stay in the intended denominator. Partial
    runs cannot be read as finished or used for economic comparisons.
    """
    report = [r for r in rows if r["pair"][2] == "report"]
    cal = [r for r in rows if r["pair"][2] == "calibrate"]
    cal_expected = {(qid, arm) for qid in expected_calibrate_ids for arm in ("fixed", "gated")}
    cal_pairs = {(r["pair"][3], r["pair"][4]) for r in cal}
    if (not cal_expected or cal_pairs != cal_expected or len(cal) != len(cal_expected) or
            set(expected_ids) & set(expected_calibrate_ids) or
            any(r["outcome"] == "error" for r in cal)):
        raise ValueError("incomplete or invalid calibration pairs")
    if len({tuple(r["pair"][:2]) for r in rows}) != 1:
        raise ValueError("mixed datasets or model families")
    by = {(r["pair"][3], r["pair"][4]): r for r in report}
    expected = {(qid, arm) for qid in expected_ids for arm in ("fixed", "gated")}
    if len(set(expected_ids)) != len(expected_ids) or len(by) != len(report) or set(by) != expected or not expected:
        raise ValueError("held-out pairs incomplete, duplicate or unexpected")
    spec = calibration_spec(cal)
    cal_sha = json_hash({"alpha": spec.alpha, "keys": list(spec.keys),
                         "scores": list(spec.scores), "correct": list(spec.correct)})
    if any(r.get("calibration_sha") != cal_sha for r in report if r["pair"][4] == "gated"):
        raise ValueError("report gated rows do not match the frozen calibration")
    ids = sorted(expected_ids)
    arms = {arm: [by[qid, arm] for qid in ids] for arm in ("fixed", "gated")}
    out = {arm: metrics(v) for arm, v in arms.items()}
    out["calibration_rule"] = calibration_summary(spec)
    if out["calibration_rule"]["degenerate"]:
        raise ValueError("degenerate calibration cannot produce a report")
    for arm, pairs in arms.items():
        audits = [r.get("context_audit") for r in pairs]
        if any(a is None for a in audits):
            raise ValueError("missing context visibility audit")
        growth = [r.get("growth", {}).get("round3_no_new_passage") for r in pairs]
        eligible = [v for v in growth if v is not None]
        out[arm]["context_visibility"] = {
            "passages_retrieved": sum(a["retrieved"] for a in audits),
            "passages_sent": sum(a["sent"] for a in audits),
            "passages_omitted": sum(a["omitted"] for a in audits),
            "passages_truncated": sum(a["truncated_passages"] for a in audits),
            "pairs_with_supporting_truncation": sum(a["supporting_truncated"] > 0 for a in audits),
            "supporting_omitted": sum(a["supporting_omitted"] for a in audits),
            "round3_eligible_pairs": len(eligible),
            "round3_no_new_passage_pairs": sum(eligible),
            "round3_no_new_passage_rate": sum(eligible)/len(eligible) if eligible else None,
        }
    if not isinstance(bootstrap, int) or bootstrap < 1:
        raise ValueError("positive bootstrap draws required")
    for arm, pairs in arms.items():
        keys = {tuple(r["pair"]) for r in pairs}
        events = [r for r in ledger_rows if tuple(r["pair"]) in keys]
        starts = [r for r in events if r["event"] == "start"]
        ends = [r for r in events if r["event"] == "finish"]
        if (len(starts) != len(ends) or len({r["attempt"] for r in starts}) != len(starts) or
                {(r["attempt"], tuple(r["pair"]), r["stage"]) for r in starts} !=
                {(r["attempt"], tuple(r["pair"]), r["stage"]) for r in ends}):
            raise ValueError("unmatched call ledger")
        if {tuple(r["pair"]) for r in ends} != keys:
            raise ValueError("missing ledger for report pair")
        out[arm]["logical_attempts"] = len(starts)
        out[arm]["failed_attempts"] = sum(r["status"] == "error" for r in ends)
        out[arm]["billed_usd"] = sum_known(r.get("billed_usd") for r in ends)
        out[arm]["unknown_bill_attempts"] = sum(r.get("billed_usd") is None for r in ends)
        out[arm]["stages"] = {stage: {"attempts": len(es), "mean_latency_ms": sum(r["latency_ms"] for r in es)/len(es),
                                        "input_tokens": sum_known(r.get("input_tokens") for r in es),
                                        "output_tokens": sum_known(r.get("output_tokens") for r in es),
                                        "billed_usd": sum_known(r.get("billed_usd") for r in es)}
                              for stage in sorted({r["stage"] for r in ends})
                              for es in [[r for r in ends if r["stage"] == stage]]}
    boot_metrics = ("coverage", "marginal_risk", "served_correct_per_question", "served_f1_per_question", "wall_ms_mean")
    rng = random.Random(SEED)
    draws = {k: [] for k in boot_metrics}
    for _ in range(bootstrap):
        sampled = rng.choices(ids, k=len(ids))
        left, right = (metrics([by[qid, a] for qid in sampled]) for a in ("fixed", "gated"))
        for k in boot_metrics:
            draws[k].append(right[k]-left[k])
    out["paired_delta_gated_minus_fixed"] = {k: {"delta": out["gated"][k]-out["fixed"][k],
                "percentile_95": [sorted(v)[int(.025*(len(v)-1))], sorted(v)[int(.975*(len(v)-1))]]}
                for k, v in draws.items()}
    # Billing deltas are only defined if every attempt has verified actual billing.
    # Never infer it from token counts or historical Jev list-price estimates.
    l, g = out["fixed"]["billed_usd"], out["gated"]["billed_usd"]
    out["billed_delta_gated_minus_fixed"] = g-l if l is not None and g is not None else None
    for arm in ("fixed", "gated"):
        bill = out[arm]["billed_usd"]
        correct = out[arm]["served_correct_per_question"] * out[arm]["n"]
        out[arm]["billed_usd_per_served_correct"] = bill/correct if bill is not None and correct else None
    cal_keys = {tuple(r["pair"]) for r in cal}
    cal_events = [e for e in ledger_rows if e["event"] == "finish" and tuple(e["pair"]) in cal_keys]
    cal_starts = [e for e in ledger_rows if e["event"] == "start" and tuple(e["pair"]) in cal_keys]
    if ({tuple(e["pair"]) for e in cal_events} != cal_keys or len(cal_events) != len(cal_starts) or
        {(e["attempt"], tuple(e["pair"]), e["stage"]) for e in cal_events} !=
        {(e["attempt"], tuple(e["pair"]), e["stage"]) for e in cal_starts}):
        raise ValueError("unmatched calibration ledger")
    out["calibration_overhead"] = {"logical_attempts": len(cal_starts),
                                   "billed_usd": sum_known(e.get("billed_usd") for e in cal_events),
                                   "note": "separate from holdout totals"}
    return out


def fixture_factory(_family):
    class FixtureDecision(StubDecision):
        def ask(self, state, questions):
            question = state.get("question", "") if isinstance(state, dict) else ""
            even = any(f"question {i}?" in question for i in range(0, 8, 2))
            self.confidences.update({q.name: (.1 if q.name == "grounded" and not even else .9)
                                     for q in questions})
            r = super().ask(state, questions)
            r.metadata.update(billed_usd=0.0, transport_attempts=0, request_id="synthetic")
            return r
    def generate(prompt):
        return "fixture", {"input_tokens": 5, "output_tokens": 1, "billed_usd": 0.0, "transport_attempts": 0,
                           "model": "fixture", "request_id": "synthetic"}
    return Backend(FixtureDecision(), generate)


def fixture_rows():
    return [{"id": f"q{i}", "split": "calibrate" if i < 4 else "report",
             "question": f"Fixture question {i}?", "answer": "fixture" if i % 2 == 0 else "other",
             "aliases": [], "supporting_ids": ["p0"], "paragraphs": [{"id": f"p{j}", "title": f"passage {j}", "text": f"fixture question {i} text {j}"} for j in range(10)]}
            for i in range(8)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--dataset", choices=SOURCE, required=True)
    prep.add_argument("--raw", required=True, type=Path)
    prep.add_argument("--records", required=True, type=Path)
    prep.add_argument("--manifest", required=True, type=Path)
    plan = sub.add_parser("plan")
    plan.add_argument("--manifests", type=Path, default=ROOT/"docs/fresh-eval")
    fixture = sub.add_parser("fixture")
    fixture.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.command == "prepare":
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        info = prepare(args.dataset, args.raw, args.records)
        args.manifest.write_text(json.dumps(info, indent=2)+"\n")
    elif args.command == "plan":
        datasets = [json.loads((args.manifests/f"{name}-manifest.json").read_text()) for name in SOURCE]
        print(json.dumps({"design": "paired-pilot-v2", "seed": SEED, "alpha": ALPHA,
                          "primary_metric": "served_correct_per_question",
                          "sufficiency_threshold": SUFFICIENCY_THRESHOLD,
                          "sufficiency_source": "jevrag/primitives/sufficiency.py DEFAULT_THRESHOLD at e713ea5",
                          "sufficiency_source_sha256": sha256_file(ROOT/"jevrag/primitives/sufficiency.py"),
                          "context_policy": {"per_passage_chars": PASSAGE_CHAR_CAP, "max_context_chars": MAX_CONTEXT_CHARS,
                                             "no_aggregate_clipping": True},
                          "prompt_sha256": json_hash(PROMPT), "datasets": datasets,
                          "generator_candidates": GENERATOR_CANDIDATES,
                          "decision_model": None, "live_execution_approved": False,
                          "n_question_arm_pairs": 2 * len(GENERATOR_CANDIDATES) * sum(
                              len(d["calibrate_ids"])+len(d["report_ids"]) for d in datasets),
                          "logical_call_count": None,
                          "actual_billing": None}, indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        rows = fixture_rows()
        with (args.out/"calls.jsonl").open("x") as log, (args.out/"results.jsonl").open("x") as rs, (args.out/"calibration.json").open("x") as cf:
            results, complete = execute(rows, "fixture", "fixture", fixture_factory, Ledger(log, 1000), rs, cf)
        if not complete:
            raise RuntimeError("fixture incomplete")
        events = [json.loads(x) for x in (args.out/"calls.jsonl").read_text().splitlines()]
        summary = paired_report(results, events, [r["id"] for r in rows if r["split"] == "report"],
                                expected_calibrate_ids=[r["id"] for r in rows if r["split"] == "calibrate"])
        (args.out/"summary.json").write_text(json.dumps({"synthetic_only": True, "metrics": summary}, indent=2)+"\n")


if __name__ == "__main__":
    main()
