"""Deployment/replay parity at tied CRC boundaries, with no model calls."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from jevrag.decision import StubDecision
from jevrag.eval.crc import canonical_qid, crc_answered, crc_calibrate, crc_offsets
from jevrag.pipeline import (
    JOINT_ABSTAIN,
    JOINT_SUFFICIENCY,
    CrcSpec,
    PipelineConfig,
    answer_question,
    build_pipeline_from_chunks,
    calibrate_rule,
    run_pipeline,
)
from scripts.run_suite import build_crc_specs, crc_spec_sha, load_result_rows
from scripts.shift_test import dedupe, signal_rows


def tied_calibration():
    # Synthetic only. Force a nontrivial cutoff inside a tied block to make
    # changes in key identity observable, rather than testing continuous scores.
    keys = [42, "0042", "42.0", " cal ", "é", *[f"cal-{i}" for i in range(7)]]
    order = np.argsort(-crc_offsets(keys))
    correct = set(order[:4])
    return [
        {
            "question_id": key,
            "question": f"Calibration question {i}?",
            "em": i in correct,
            "sufficiency": {"record": {"confidence": 0.7}},
            "abstain": {"record": {"confidence": 0.8}},
        }
        for i, key in enumerate(keys)
    ]


@pytest.mark.parametrize("shared", [False, True])
def test_tied_live_decisions_match_id_keyed_replay(shared):
    class RecordingDecision(StubDecision):
        def __init__(self, name, confidence):
            super().__init__(confidences={name: confidence})
            self.states = []

        def ask(self, state, questions):
            self.states.append(dict(state))
            return super().ask(state, questions)

    suff = RecordingDecision("sufficient", 0.7)
    abst = RecordingDecision("grounded", 0.8)
    specs = build_crc_specs(tied_calibration(), alpha=0.4)
    rules = {joint: calibrate_rule(joint, spec) for joint, spec in specs.items()}
    assert 0 < rules[JOINT_ABSTAIN].k_hat < 12
    assert 0 < rules[JOINT_SUFFICIENCY].k_hat < 12
    assert rules[JOINT_SUFFICIENCY].threshold_score == 0.7
    assert rules[JOINT_ABSTAIN].threshold_score == 0.8

    cfg = PipelineConfig(
        chunk_decision=StubDecision(confidences={"split": 0.1}),
        selection_decision=StubDecision(confidences={"relevant": 0.9}),
        sufficiency_decision=suff, abstain_decision=abst,
        cache_decision=StubDecision(confidences={"serve_from_cache": 0.1}),
        answer_fn=lambda question, evidence: "answer",
        per_round_k=1, max_rounds=2, crc_specs=specs,
    )
    chunks = [{"title": "evidence", "text": "question answer"}]
    context = build_pipeline_from_chunks(cfg, "shared", chunks) if shared else None
    report = [
        {
            "question_id": [13, "013", "13.0", " report ", "e\u0301"][i]
            if i < 5 else f"report-{i}",
            "question": f"Report question {i}?",
            "em": False,
            "sufficiency": {"record": {"confidence": 0.7}},
            "abstain": {"record": {"confidence": 0.8}},
        }
        for i in range(16)
    ]
    scores, _, keys, skipped = signal_rows(report, JOINT_ABSTAIN)
    assert not skipped
    expected = crc_answered(scores, keys, rules[JOINT_ABSTAIN].threshold)
    legacy = crc_answered(scores, [r["question"] for r in report],
                          rules[JOINT_ABSTAIN].threshold)
    assert expected.any() and not expected.all()
    assert not np.array_equal(expected, legacy), "fixture must expose the old bug"

    suff_scores, _, suff_keys, suff_skipped = signal_rows(report, JOINT_SUFFICIENCY)
    assert not suff_skipped
    expected_stop = crc_answered(
        suff_scores, suff_keys, rules[JOINT_SUFFICIENCY].threshold)
    assert expected_stop.any() and not expected_stop.all()
    # Applying the other joint's threshold would make these decisions wrong.
    assert not np.array_equal(expected_stop, crc_answered(
        suff_scores, suff_keys, rules[JOINT_ABSTAIN].threshold))
    assert not np.array_equal(expected, crc_answered(
        scores, keys, rules[JOINT_SUFFICIENCY].threshold))

    for row, pass_it, stop_it in zip(report, expected, expected_stop):
        ctx = context if shared else build_pipeline_from_chunks(
            cfg, canonical_qid(row["question_id"]), chunks)
        out = answer_question({"id": row["question_id"],
                               "question": row["question"],
                               "answer": "answer"}, ctx)
        assert out["question_id"] == str(row["question_id"])
        assert (out["outcome"] == "answer") == bool(pass_it), row["question_id"]
        assert out["sufficiency"]["record"]["rounds_used"] == (
            1 if stop_it else 2), row["question_id"]

    # The ID is local decision metadata, never new text in a backend request.
    assert suff.states and abst.states
    assert all(set(state) == {"question", "round", "evidence"}
               for state in suff.states)
    assert all(set(state) == {"question", "evidence", "answer"}
               for state in abst.states)


@pytest.mark.parametrize("question", [
    {"question": "missing id"},
    {"id": None, "question": "null id"},
    {"id": "", "question": "empty id"},
    {"id": " 	", "question": "blank id"},
    {"id": 1.0, "question": "float id"},
    {"id": float("nan"), "question": "NaN id"},
    {"id": float("inf"), "question": "infinite id"},
    {"id": True, "question": "boolean id"},

])
def test_crc_requires_stable_id_at_both_entry_points(question):
    cfg = PipelineConfig(
        chunk_decision=StubDecision(confidences={"split": 0.1}),
        selection_decision=StubDecision(confidences={"relevant": 0.9}),
        sufficiency_decision=StubDecision(confidences={"sufficient": 0.7}),
        abstain_decision=StubDecision(confidences={"grounded": 0.8}),
        cache_decision=StubDecision(confidences={"serve_from_cache": 0.1}),
        answer_fn=lambda question, evidence: pytest.fail("unexpected answer call"),
        crc_specs=build_crc_specs(tied_calibration(), alpha=0.4),
    )
    ctx = build_pipeline_from_chunks(cfg, "shared", [
        {"title": "evidence", "text": "question answer"}])
    with pytest.raises(ValueError, match="question ID"):
        answer_question(question, ctx)
    with pytest.raises(ValueError, match="question ID"):
        run_pipeline(ctx, [question])


def test_crc_batch_rejects_duplicate_canonical_ids():
    cfg = PipelineConfig(
        chunk_decision=StubDecision(confidences={"split": 0.1}),
        selection_decision=StubDecision(confidences={"relevant": 0.9}),
        sufficiency_decision=StubDecision(confidences={"sufficient": 0.7}),
        abstain_decision=StubDecision(confidences={"grounded": 0.8}),
        cache_decision=StubDecision(confidences={"serve_from_cache": 0.1}),
        answer_fn=lambda question, evidence: pytest.fail("unexpected answer call"),
        crc_specs=build_crc_specs(tied_calibration(), alpha=0.4),
    )
    ctx = build_pipeline_from_chunks(cfg, "shared", [
        {"title": "evidence", "text": "question answer"}])
    with pytest.raises(ValueError, match="unique per run"):
        run_pipeline(ctx, [{"id": 1, "question": "first"},
                           {"id": "1", "question": "second"}])



@pytest.mark.parametrize("value", [
    "001", "1.0", "  42 ", "é", "e\u0301", 0, -1, 42, np.int64(109),
])
def test_valid_id_keeps_original_hash_bytes(value):
    assert canonical_qid(value) == str(value)
    np.testing.assert_array_equal(crc_offsets([canonical_qid(value)]),
                                  crc_offsets([str(value)]))


@pytest.mark.parametrize("bad", [
    None, "", " \t", 1.0, np.float32(1), float("nan"), float("inf"), True, [],
])
def test_invalid_id_fails_every_replay_path(bad, tmp_path):
    row = {"question_id": bad, "arm": "gated", "em": True,
           "sufficiency": {"record": {"confidence": 0.9}},
           "abstain": {"record": {"confidence": 0.8}}}
    with pytest.raises(ValueError, match="question ID"):
        build_crc_specs([row], 0.3)
    for joint in (JOINT_SUFFICIENCY, JOINT_ABSTAIN):
        with pytest.raises(ValueError, match="question ID"):
            signal_rows([row], joint)
        with pytest.raises(ValueError, match="question ID"):
            calibrate_rule(joint, CrcSpec(0.3, [0.8], [1.0], [bad]))
    with pytest.raises(ValueError, match="question ID"):
        dedupe([row])
    # Python's json encoder supports the suite fields but not all numpy scalars.
    if isinstance(bad, np.float32):
        return
    p = tmp_path / "results.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="question ID"):
        load_result_rows(p)


def test_crc_calibration_sha_retains_original_valid_id_serialization():
    rows = tied_calibration()
    specs = build_crc_specs(rows, 0.4)
    rules = {joint: calibrate_rule(joint, spec) for joint, spec in specs.items()}
    for joint, spec in specs.items():
        old = crc_calibrate(spec.scores, spec.correct, spec.alpha,
                            keys=[str(row["question_id"]) for row in rows])
        assert old["threshold"] == rules[joint].threshold
        assert old["k_hat"] == rules[joint].k_hat
    # Exact former string-key hash serialization; no change to historical
    # calibration identity for valid keys. Archived raw rows are unavailable.
    archived = {
        "alpha": 0.4,
        "joints": {
            joint: {
                "keys": [str(row["question_id"]) for row in rows],
                "scores": [float(x) for x in spec.scores],
                "correct": [float(x) for x in spec.correct],
                "threshold": None if rules[joint].abstain_all else rules[joint].threshold,
                "abstain_all": rules[joint].abstain_all,
            }
            for joint, spec in sorted(specs.items())
        },
    }
    expected = hashlib.sha256(json.dumps(archived, sort_keys=True)
                              .encode("utf-8")).hexdigest()
    assert crc_spec_sha(specs, rules, 0.4) == expected


def test_calibration_duplicate_keys_and_replay_last_row():
    left, right = tied_calibration()[:2]
    left = dict(left, question_id=1, arm="gated")
    right = dict(right, question_id="1", arm="gated")
    with pytest.raises(ValueError, match="not unique"):
        build_crc_specs([left, right], 0.4)
    with pytest.raises(ValueError, match="unique"):
        calibrate_rule(JOINT_ABSTAIN, CrcSpec(0.4, [0.8, 0.8], [1., 0.], [1, "1"]))
    assert dedupe([left, right]) == [right]
    assert dedupe([left, dict(right, question_id="01")]) == [
        left, dict(right, question_id="01")]


@pytest.mark.parametrize("joint,filename", [
    (JOINT_ABSTAIN, "doc20_abstain.jsonl"),
    (JOINT_SUFFICIENCY, "doc20_sufficiency.jsonl"),
])
def test_docbench_calibration_uses_recorded_id_not_question(joint, filename,
                                                           tmp_path, monkeypatch):
    from scripts import run_pipeline_doc
    monkeypatch.setattr(run_pipeline_doc, "CALIB_DIR", tmp_path)
    p = tmp_path / filename
    rows = [
        {"question_id": "doc0:4", "question": "same display text",
         "confidence": 0.8, "judge_verdict": True},
        {"question_id": "doc0:5", "question": "same display text",
         "confidence": 0.8, "judge_verdict": False},
    ]
    p.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    assert run_pipeline_doc.load_calibration(joint, 0.3).keys == [
        "doc0:4", "doc0:5"]
    del rows[0]["question_id"]
    p.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="question ID"):
        run_pipeline_doc.load_calibration(joint, 0.3)



def test_standalone_crc_cli_keeps_announced_fallback_for_non_unique_ids(capsys):
    from jevrag.__main__ import _record_keys
    assert _record_keys([{"question_id": 1}, {"question_id": "001"}]) == [
        "1", "001"]
    assert _record_keys([{"question_id": 1}, {"question_id": "1"}]) == [
        "0", "1"]
    assert "fall back to row indices" in capsys.readouterr().err
    with pytest.raises(ValueError, match="question ID"):
        _record_keys([{"question_id": 1.0}])
