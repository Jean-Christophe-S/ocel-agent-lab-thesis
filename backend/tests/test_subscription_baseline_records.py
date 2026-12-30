import json
from pathlib import Path

import pytest
from experiments import subscription_baseline as baseline


def test_exact_nine_balanced_slots():
    assert len(baseline.SLOTS) == 9
    for dataset in ("forgeflow", "trialversion", "procurechange"):
        assert sorted(r for d, r in baseline.SLOTS.values() if d == dataset) == [
            1,
            2,
            3,
        ]


def test_prepare_copies_only_prompt_and_source(tmp_path, monkeypatch):
    source = tmp_path / "external/forgeflow/source.sqlite"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source snapshot")
    root = tmp_path / "repo"
    prompt = root / "experiments/protocols/codex_benchmark_prompt_v2.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("generic task", encoding="utf8")
    monkeypatch.setattr(baseline, "ROOT", root)
    record = baseline.prepare(tmp_path / "campaign", "b01", source.parents[1])
    assert sorted(p.name for p in Path(record["work"]).iterdir()) == [
        "prompt.txt",
        "source.sqlite",
    ]
    assert record["os_enforced_blindness"] is False
    with pytest.raises(FileExistsError):
        baseline.prepare(tmp_path / "campaign", "b01", source.parents[1])


def test_start_register_finish_preserve_source_hash(tmp_path, monkeypatch):
    source = tmp_path / "external/forgeflow/source.sqlite"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    root = tmp_path / "repo"
    prompt = root / "experiments/protocols/codex_benchmark_prompt_v2.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("generic task")
    monkeypatch.setattr(baseline, "ROOT", root)
    campaign = tmp_path / "campaign"
    baseline.prepare(campaign, "b01", source.parents[1])
    directory = campaign / "b01"
    baseline.start(directory)
    baseline.register(directory, "/fresh/agent")
    (directory / "work/source.sqlite").write_bytes(b"changed")
    result = baseline.finish(directory, "completed")
    assert result["status"] == "failed"
    assert result["usage"] is None
    assert json.loads((directory / "agent.json").read_text())["fork_turns"] == "none"
