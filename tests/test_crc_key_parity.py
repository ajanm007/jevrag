"""Deployment/replay parity at tied CRC boundaries, with no model calls."""
from __future__ import annotations

import numpy as np
import pytest

from jevrag.decision import StubDecision
from jevrag.eval.crc import crc_answered, crc_offsets
from jevrag.pipeline import (
    JOINT_ABSTAIN,
    JOINT_SUFFICIENCY,
    PipelineConfig,
    answer_question,
    build_pipeline_from_chunks,
    calibrate_rule,
    run_pipeline,
)
from scripts.run_suite import build_crc_specs
from scripts.shift_test import signal_rows


def tied_calibration():
    # Synthetic only. Force a nontrivial cutoff inside a tied block to make
    # changes in key identity observable, rather than testing continuous scores.
    keys = [f"cal-{i}" for i in range(12)]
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
            "question_id": f"report-{i}",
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
            cfg, row["question_id"], chunks)
        out = answer_question({"id": row["question_id"],
                               "question": row["question"],
                               "answer": "answer"}, ctx)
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
    with pytest.raises(ValueError, match="non-empty question ID"):
        answer_question(question, ctx)
    with pytest.raises(ValueError, match="non-empty question ID"):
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
