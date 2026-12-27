"""Regression for v0.3 fixed-arm token mixing; synthetic usage only."""
import copy
import json

import pytest

from jevrag.decision import StubDecision
from jevrag.pipeline import (
    PipelineConfig, answer_question, answer_question_fixed,
    build_pipeline_from_chunks,
)
from scripts.run_pipeline_docbench_pilot import stage_split
from scripts.run_suite import (
    ACCOUNTING_SCHEMA, attributed_usage, guard_or_resume, project_cost,
    split_metrics, suite_cost_usd,
)
from scripts.suite_table import markdown_rows, table_for_results


class MeteredDecision(StubDecision):
    def ask(self, state, questions):
        result = super().ask(state, questions)
        result.metadata["input_tokens"] = 17
        return result


def _context(answer_fn):
    def decision():
        return MeteredDecision({"sufficient": 0.99, "grounded": 0.99,
                                "relevant": 0.99, "split": 0.1})
    cfg = PipelineConfig(chunk_decision=decision(),
                         selection_decision=decision(),
                         sufficiency_decision=decision(),
                         abstain_decision=decision(), cache_decision=decision(),
                         answer_fn=answer_fn, per_round_k=1, max_rounds=2)
    return build_pipeline_from_chunks(cfg, "pool", [
        {"title": "x", "text": "relevant apples"},
        {"title": "y", "text": "other bananas"},
    ])


Q = {"id": "q1", "question": "apples?", "answer": "yes"}


def _row(arm, usage):
    ctx = _context(lambda q, ev: ("yes", usage) if usage is not None else "yes")
    r = (answer_question_fixed(Q, ctx, n_rounds=2) if arm == "fixed"
         else answer_question(Q, ctx))
    r.update(arm=arm, split="report", dataset="tiny", em=True, f1=1.0)
    r["stage"] = stage_split(r)
    return r


@pytest.mark.parametrize("arm", ["fixed", "gated"])
def test_prompt_and_completion_usage_stay_separate(arm):
    r = _row(arm, {"input_tokens": 1234, "output_tokens": 9})
    stage = r["stage"]
    # All decision calls cost 17 tokens; provider prompt tokens do not.
    expected_jev = r["jev_calls"] * 17
    assert expected_jev > 0
    assert r["jev_input_tokens"] == expected_jev
    assert stage["sel_toks"] + stage["suff_toks"] + stage["abst_toks"] == expected_jev
    assert r["generator_usage"] == {"input_tokens": 1234, "output_tokens": 9}
    assert stage["gen_toks"] == 1234
    assert stage["gen_output_toks"] == 9
    m = split_metrics([r], 0.5)
    assert m["cost_usd"] == pytest.approx(suite_cost_usd(expected_jev))
    assert m["generator_input_tokens"] == 1234
    assert m["generator_output_tokens"] == 9
    assert m["total_cost_usd"] is None
    assert m["generator_cost_usd"] is None


@pytest.mark.parametrize("arm", ["fixed", "gated"])
def test_missing_vs_measured_zero(arm):
    missing = _row(arm, None)
    zero = _row(arm, {"input_tokens": 0, "output_tokens": 0})
    assert missing["generator_usage"] == {"input_tokens": None, "output_tokens": None}
    assert zero["generator_usage"] == {"input_tokens": 0, "output_tokens": 0}
    mixed = split_metrics([missing, zero], 0.5)
    assert mixed["generator_input_tokens"] is None
    assert mixed["generator_output_tokens"] is None
    assert mixed["generator_usage_unknown_rows"] == 1
    assert split_metrics([zero], 0.5)["generator_input_tokens"] == 0


def test_old_fixed_rows_recovered_or_unavailable(tmp_path):
    legacy = _row("fixed", {"input_tokens": 1234, "output_tokens": 9})
    pure_jev = legacy["jev_input_tokens"]
    legacy.pop("generator_usage")
    legacy["jev_input_tokens"] += 1234  # original bug
    legacy["stage"]["gen_toks"] = 0
    legacy["stage"].pop("gen_output_toks")
    assert attributed_usage(legacy) == {
        "jev": pure_jev, "gen_input": 1234, "gen_output": None,
        "source": "legacy-fixed-recovered",
    }
    m = split_metrics([legacy], None)
    assert m["cost_usd"] == suite_cost_usd(pure_jev)
    assert m["generator_output_tokens"] is None
    incomplete = copy.deepcopy(legacy)
    incomplete["selection"]["rounds"] = []
    incomplete["question_id"] = "q2"
    assert split_metrics([incomplete], None)["cost_usd"] is None
    # The public reporter labels unknown attribution and generator billing.
    p = tmp_path / "old.jsonl"
    p.write_text(json.dumps({"__header__": {"dataset": "tiny"}}) + "\n"
                 + json.dumps(legacy) + "\n" + json.dumps(incomplete) + "\n")
    table = markdown_rows([table_for_results(str(p))])
    assert "Est. Jev USD" in table and "generator billing unknown" in table
    assert "lack attributable Jev usage" in table and "legacy fixed Jev subtotal recovered" in table


def test_budget_projection_never_assumes_unknown_arm_is_free():
    r = _row("fixed", {"input_tokens": 1234, "output_tokens": 9})
    projection = project_cost([r], {"fixed": 2})
    assert projection["total_tokens"] == r["jev_input_tokens"] * 2
    assert project_cost([r], {"gated_crc": 2})["total_usd"] is None


def test_old_accounting_schema_cannot_silently_resume(tmp_path):
    prefix = str(tmp_path / "old")
    (tmp_path / "old.jsonl").write_text(json.dumps({"__header__": {}}) + "\n")
    with pytest.raises(Exception, match="DIFFERENT run"):
        guard_or_resume(prefix, False, {"accounting_schema": ACCOUNTING_SCHEMA})


def test_provider_omits_usage():
    from types import SimpleNamespace
    from scripts.produce_records import make_answer_fn

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="yes"))]
    )
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kw: response)))
    answer, usage = make_answer_fn(client, "stub", "{context}\n{question}")(
        "q", [{"title": "t", "text": "x"}])
    assert answer == "yes"
    assert usage == {"input_tokens": None, "output_tokens": None}
