import io
import json
from pathlib import Path

import pytest
from scripts import fresh_eval as fe


def parsed(f):
    return [json.loads(line) for line in f.getvalue().splitlines()]


def test_real_pipeline_fixture_end_to_end(tmp_path):
    rows = fe.fixture_rows()
    calls, results = io.StringIO(), io.StringIO()
    result, complete = fe.execute(rows, "fixture", "fixture", fe.fixture_factory,
                                  fe.Ledger(calls, 1000), results)
    assert complete and len(result) == 16
    assert len(parsed(results)) == 16
    assert all(r["pair"][2] == "calibrate" for r in result[:8])
    assert all(r["pair"][2] == "report" for r in result[8:])
    assert all(r["calibration_sha"] for r in result[8:] if r["pair"][4] == "gated")
    assert len({r["calibration_sha"] for r in result[8:] if r["pair"][4] == "gated"}) == 1
    ids = [r["id"] for r in rows if r["split"] == "report"]
    summary = fe.paired_report(result, parsed(calls), ids, expected_calibrate_ids=["q0", "q1", "q2", "q3"], bootstrap=100)
    assert summary["fixed"]["coverage"] == 1
    assert summary["fixed"]["n"] == summary["gated"]["n"] == 4
    assert summary["fixed"]["stages"]["generator"]["input_tokens"] == 20
    assert "selection" in summary["fixed"]["stages"]
    assert "sufficiency" not in summary["fixed"]["stages"]
    assert "sufficiency" in summary["gated"]["stages"]
    assert summary["billed_delta_gated_minus_fixed"] == 0
    assert summary["calibration_overhead"]["logical_attempts"] > 0


def test_schedule_seeded_paired_and_no_cross_split():
    rows = fe.fixture_rows()
    a = [(r["id"], arm) for r, arm in fe.schedule(rows, "fixture", "fixture", "report")]
    b = [(r["id"], arm) for r, arm in fe.schedule(list(reversed(rows)), "fixture", "fixture", "report")]
    assert a == b and len(a) == 8
    assert all(a[i][0] == a[i+1][0] and {a[i][1], a[i+1][1]} == {"fixed", "gated"} for i in range(0, 8, 2))
    assert {qid for qid, _ in a} == {"q4", "q5", "q6", "q7"}


def test_attempt_cap_does_not_dispatch_more_calls():
    calls, results = io.StringIO(), io.StringIO()
    rows, complete = fe.execute(fe.fixture_rows(), "fixture", "fixture", fe.fixture_factory,
                               fe.Ledger(calls, 1), results)
    assert not complete and len(rows) == 1 and rows[0]["outcome"] == "error"
    assert len(parsed(calls)) == 2
    assert rows[0]["error_type"] == "AttemptCap"


def test_missing_or_failed_billing_is_not_zero():
    log = io.StringIO()
    ledger = fe.Ledger(log, 3)
    pair = ["fixture", "f", "report", "q", "fixed"]
    ledger.call(pair, "generator", lambda: ("answer", {"input_tokens": 0, "output_tokens": 2}))
    def fail():
        raise ValueError("secret-like error body")
    with pytest.raises(ValueError):
        ledger.call(pair, "generator", fail)
    entries = parsed(log)
    assert entries[1]["input_tokens"] == 0 and entries[1]["billed_usd"] is None
    assert entries[3]["status"] == "error" and entries[3]["billed_usd"] is None
    assert "secret-like" not in log.getvalue()
    assert fe.sum_known([0, None]) is None


def test_calibration_rejects_missing_confidence():
    with pytest.raises(ValueError):
        fe.calibration_spec([{"pair": ["d", "f", "calibrate", "q", "gated"],
                              "outcome": "error", "confidence": None}])


def test_report_fails_closed_on_missing_pair_and_ledger():
    calls, result_file = io.StringIO(), io.StringIO()
    rows = fe.fixture_rows()
    results, _ = fe.execute(rows, "fixture", "fixture", fe.fixture_factory, fe.Ledger(calls, 1000), result_file)
    ids = [r["id"] for r in rows if r["split"] == "report"]
    events = parsed(calls)
    incomplete = results[:-1]
    with pytest.raises(ValueError, match="pairs incomplete"):
        fe.paired_report(incomplete, events, ids, expected_calibrate_ids=["q0", "q1", "q2", "q3"])
    events.pop()  # unbalanced finish/start
    with pytest.raises(ValueError, match="unmatched call ledger"):
        fe.paired_report(results, events, ids, expected_calibrate_ids=["q0", "q1", "q2", "q3"])


def test_abstention_and_errors_not_removed_from_denominator():
    rows = [{"outcome": "answer", "em": True, "f1": 1., "wall_ms": 1.},
            {"outcome": "no_answer", "em": True, "f1": 1., "wall_ms": 2.},
            {"outcome": "error", "em": False, "f1": 0., "wall_ms": 3.},
            {"outcome": "answer", "em": False, "f1": .5, "wall_ms": 4.}]
    m = fe.metrics(rows)
    assert m["coverage"] == .5 and m["served_em"] == .5 and m["marginal_risk"] == .25
    assert m["served_correct_per_question"] == .25 and m["served_f1_per_question"] == .375
    assert m["errors"] == 1 and m["wall_ms_mean"] == 2.5


def test_prepare_rejects_wrong_raw_before_loading(tmp_path):
    raw = tmp_path / "wrong.jsonl"
    raw.write_text("not pinned")
    with pytest.raises(ValueError, match="source hash"):
        fe.prepare("musique", raw, tmp_path / "records.jsonl")


def test_frozen_id_manifests():
    for dataset in fe.SOURCE:
        m = json.loads((Path(fe.ROOT)/"docs/fresh-eval"/f"{dataset}-manifest.json").read_text())
        assert m["source"]["sha256"] == fe.SOURCE_HASHES[dataset]
        assert m["source"]["revision"] == fe.SOURCE[dataset][1]
        assert len(set(m["calibrate_ids"])) == fe.N_CAL
        assert len(set(m["report_ids"])) == fe.N_REPORT
        assert not set(m["calibrate_ids"]) & set(m["report_ids"])


def test_prompt_never_contains_gold_and_caps_evidence():
    q = "What is the answer?"
    prompt = fe.generator_prompt(q, [{"title": "p", "text": "x"*10000, "gold": "SECRET_GOLD"}]*10)
    assert "SECRET_GOLD" not in prompt and q in prompt
    assert len(prompt) < 6200
