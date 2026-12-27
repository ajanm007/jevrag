"""No network: the judge and retrieval data are synthetic."""
import copy
import json
import sys
import types

import pytest

from scripts import eval_ragas_faithfulness as ev


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ev, "ragas_version", lambda: "0.4.4")
    rows = [
        {"question_id": "a", "question": "question a", "prediction": "yes",
         "gold": "yes", "correct": 1, "in_evidence": True, "rounds_used": 1,
         "confidence": .9, "mean_logprob": -.1},
        {"question_id": "b", "question": "question b", "prediction": "no",
         "gold": "yes", "correct": 0, "in_evidence": True, "rounds_used": 1,
         "confidence": .1, "mean_logprob": -.9},
    ]
    evidence = [[{"text": "yes"}, {"text": "other"}], [{"text": "no"}]]
    return rows, evidence


def test_fingerprint_changes(fixture):
    rows, evidence = fixture
    original = ev.lineage("judge", rows, evidence, "0.4.4")
    assert original == ev.lineage("judge", copy.deepcopy(rows), evidence, "0.4.4")
    assert original != ev.lineage("judge", rows, evidence, "0.4.3")
    assert original != ev.lineage("other", rows, evidence, "0.4.4")
    for field in ("question", "prediction", "gold"):
        changed = copy.deepcopy(rows)
        changed[0][field] += " changed"
        assert original != ev.lineage("judge", changed, evidence, "0.4.4")
    changed = copy.deepcopy(evidence)
    changed[0].reverse()
    assert original != ev.lineage("judge", rows, changed, "0.4.4")
    with pytest.raises(ValueError, match="duplicate"):
        ev.lineage("judge", [rows[0], rows[0]], evidence, "0.4.4")


def test_resume_and_isolate_legacy(fixture, monkeypatch):
    rows, evidence = fixture
    calls = []

    class FakeFaithfulness:
        def __init__(self, **kwargs):
            pass

        async def ascore(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(value=.7)

    monkeypatch.setitem(sys.modules, "ragas", types.SimpleNamespace(__version__="0.4.4"))
    monkeypatch.setitem(sys.modules, "ragas.llms", types.SimpleNamespace(llm_factory=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", types.SimpleNamespace(Faithfulness=FakeFaithfulness))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=lambda **kw: None))
    monkeypatch.setattr(ev, "load_openrouter_key", lambda: "fake")
    old = ev.REPO_ROOT / "outputs" / "ragas_faithfulness_judge.jsonl"
    old.parent.mkdir()
    old.write_text('{"question_id":"a","faithfulness":0.1}\n')
    ev.score_judge("judge", rows, evidence, 1, False, 1)
    assert len(calls) == 1
    ev.score_judge("judge", rows, evidence, 1, False, 1)
    assert len(calls) == 1
    got = ev.score_judge("judge", rows, evidence, None, False, 1)
    assert [r["question_id"] for r in got] == ["a", "b"]
    assert len(calls) == 2
    report = ev.compare(rows, evidence, ["judge"], 5, 0, "0.4.4")
    assert report["ragas_version"] == "0.4.4"
    changed = copy.deepcopy(rows)
    changed[0]["prediction"] = "different"
    with pytest.raises(ValueError, match="Missing/incomplete"):
        ev.compare(changed, evidence, ["judge"], 5, 0, "0.4.4")
    ev.score_judge("judge", changed, evidence, 1, False, 1)
    assert len(calls) == 3
    assert old.read_text() == '{"question_id":"a","faithfulness":0.1}\n'


def test_repair_interrupted_tail_and_reject_corruption(fixture):
    rows, evidence = fixture
    f = ev.lineage("judge", rows, evidence, "0.4.4")
    path = ev.judge_out_path(f)
    path.parent.mkdir()
    row = {"question_id": "a", "lineage": f, "judge": "judge",
           "ragas_version": "0.4.4", "faithfulness": .7}
    good = json.dumps(row).encode() + b"\n"
    path.write_bytes(good + b'{"question_id"')
    with pytest.raises(ValueError, match="Invalid"):
        ev.read_cache(path, f, "judge", rows)
    assert ev.read_cache(path, f, "judge", rows, repair_tail=True) == {"a": row}
    assert path.read_bytes() == good
    path.write_bytes(good + b"broken\n")
    with pytest.raises(ValueError, match="Invalid"):
        ev.read_cache(path, f, "judge", rows, repair_tail=True)
    path.write_bytes(good + good)
    with pytest.raises(ValueError, match="mismatch"):
        ev.read_cache(path, f, "judge", rows)


def test_compare_and_dry_run_no_spend(fixture, monkeypatch):
    rows, evidence = fixture
    records = ev.REPO_ROOT / "records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(ev, "make_retrieve_fn", lambda: lambda q, n: evidence[0 if q == "question a" else 1])
    monkeypatch.setattr(ev, "openrouter_spend", lambda: pytest.fail("network spend snapshot"))
    monkeypatch.setattr(ev, "score_judge", lambda *a: pytest.fail("live judge"))
    f = ev.lineage("judge", rows, evidence, "0.4.4")
    out = ev.judge_out_path(f)
    out.parent.mkdir()
    out.write_text("".join(json.dumps({"question_id": r["question_id"],
                "lineage": f, "judge": "judge", "ragas_version": "0.4.4",
                "faithfulness": score}) + "\n" for r, score in zip(rows, [.9, .1])))
    monkeypatch.setattr(sys, "argv", ["eval", "--records", str(records),
                    "--judge", "judge", "--dry-run"])
    assert ev.main() == 0
    monkeypatch.setattr(sys, "argv", ["eval", "--records", str(records),
                    "--judge", "judge", "--compare-only", "--n-boot", "5"])
    assert ev.main() == 0
    report = json.loads(next(out.parent.glob("ragas_compare_report_*.json")).read_text())
    assert report["cache_lineage"] == {"judge": f}
    assert report["spend_delta_usd"] is None
