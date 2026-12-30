import json

import pytest
from experiments.evaluation import subscription_campaign_report as report


def future(**updates):
    return {"run_id": "new-1", "group": "direct_sol_baseline", "dataset": "forgeflow",
            "status": "failed", "model": "gpt-6.1-sol", "reasoning_effort": "medium",
            "source_documentation_policy": "none", "timeout_seconds": 1800, **updates}


def test_failed_attempt_keeps_null_scores_even_with_export(tmp_path):
    export = tmp_path / "intermediate.sqlite"
    export.write_bytes(b"do not inspect this failed output")
    row = report.score_attempt(future(export=str(export)), tmp_path)
    assert row["primary"] is None
    assert row["qualified"] is None
    assert row["ocdfg"] is None
    assert row["export_success"] is False
    assert export.read_bytes() == b"do not inspect this failed output"


def test_legacy_failure_is_never_replaced_by_continuation(tmp_path):
    original = tmp_path / "score.json"
    payload = json.dumps({"dataset": "procurechange", "export_success": False,
                          "primary": None}).encode()
    original.write_bytes(payload)
    row = report.score_attempt({"run_id": "parent", "group": "native_opus",
                                "dataset": "procurechange", "status": "failed",
                                "original_score": "score.json"}, tmp_path)
    assert row["primary"] is None
    assert original.read_bytes() == payload


def test_scorer_only_receives_disposable_export_copy(tmp_path, monkeypatch):
    from experiments.evaluation import ocel_scoring

    source, reference, export = [
        tmp_path / name for name in ("source", "reference", "export")
    ]
    for item in (source, reference, export):
        item.write_bytes(item.name.encode())
    monkeypatch.setattr(ocel_scoring, "load_profile", lambda _: {
        "source_sha256": "sha256:" + report.digest(source),
        "reference_sha256": "sha256:" + report.digest(reference),
    })
    seen = []
    temporary_directory = report.tempfile.TemporaryDirectory
    cleanup_options = []

    def tracked_directory(*args, **kwargs):
        cleanup_options.append(kwargs.get("ignore_cleanup_errors"))
        return temporary_directory(*args, **kwargs)

    monkeypatch.setattr(report.tempfile, "TemporaryDirectory", tracked_directory)

    def assess(copied, ref, rules):
        assert copied != export
        assert ref == reference
        seen.append(copied)
        copied.write_bytes(b"importer may touch this copy")
        return {"export_success": True, "primary": {"events": {"f1": 0.75}},
                "audit": {"prediction": {"unresolved_objects": 3}}}

    monkeypatch.setattr(ocel_scoring, "assess_export", assess)
    row = report.score_attempt(
        future(
            status="completed",
            source=str(source),
            reference=str(reference),
            export=str(export),
        ),
        tmp_path,
    )
    assert row["primary"]["events"]["f1"] == 0.75
    assert export.read_bytes() == b"export"
    assert not seen[0].exists()
    assert cleanup_options == [True]
    assert (
        row["raw_scoring_diagnostics"]["audit"]["prediction"]["unresolved_objects"] == 3
    )


def test_summary_separates_conditions_and_never_fills_failure_with_zero():
    rows = [dict(group="sol_pipeline", dataset="forgeflow", status="completed",
                 export_success=True, primary={"events": {"f1": 0.8}}),
            dict(group="sol_pipeline", dataset="forgeflow", status="failed",
                 export_success=False, primary=None),
            dict(group="direct_sol_baseline", dataset="forgeflow", status="completed",
                 export_success=True, primary={"events": {"f1": 0.4}})]
    summary = {item["group"]: item for item in report.summarize(rows)}
    assert summary["sol_pipeline"]["primary_f1"]["events"] == {
        "mean": 0.8,
        "n_scored": 1,
    }
    assert summary["sol_pipeline"]["status_counts"] == {"completed": 1, "failed": 1}
    assert summary["direct_sol_baseline"]["primary_f1"]["events"]["mean"] == 0.4


def test_source_documentation_and_effort_are_explicit(tmp_path):
    with pytest.raises(ValueError, match="source_documentation_policy"):
        report.score_attempt(
            future(source_documentation_policy="shared_profile"), tmp_path
        )
    with pytest.raises(ValueError, match="reasoning_effort"):
        report.score_attempt(future(reasoning_effort="high"), tmp_path)


def test_blocked_preflight_is_unexecuted_and_not_a_failed_inference(tmp_path):
    row = report.score_attempt(future(status="preflight_blocked"), tmp_path)
    assert row["execution_started"] is False
    summary = report.summarize([row])[0]
    assert summary["attempted_runs"] == 0
    assert summary["unexecuted_rows"] == 1
    assert summary["status_counts"] == {"preflight_blocked": 1}


def test_changed_source_blocks_scoring(tmp_path, monkeypatch):
    from experiments.evaluation import ocel_scoring

    source = tmp_path / "source"
    source.write_bytes(b"wrong source")
    monkeypatch.setattr(
        ocel_scoring, "load_profile", lambda _: {"source_sha256": "sha256:expected"}
    )
    with pytest.raises(ValueError, match="source hash"):
        report.score_attempt(
            future(status="completed", source=str(source), reference="unused"), tmp_path
        )


def test_duplicate_attempts_rejected_before_any_scoring(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"attempts": [future(), future()]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate run_id"):
        report.build_report(manifest)


def test_output_is_exclusive(tmp_path, monkeypatch):
    output = tmp_path / "old-score.json"
    output.write_text("preserve", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["offline-report", "unused.json", str(output)])
    with pytest.raises(FileExistsError):
        report.main()
    assert output.read_text(encoding="utf-8") == "preserve"


def test_posthoc_sol_continuation_requires_link_and_stays_separate(tmp_path):
    with pytest.raises(ValueError, match="parent_run_id"):
        report.score_attempt(future(group="sol_pipeline_posthoc"), tmp_path)
    row = report.score_attempt(future(group="sol_pipeline_posthoc",
                                     parent_run_id="original-1"), tmp_path)
    assert row["parent_run_id"] == "original-1"
    assert row["primary"] is None
    assert report.summarize([row])[0]["group"] == "sol_pipeline_posthoc"


def test_explicit_pipeline_soft_goal_changes_metadata_only(tmp_path):
    row = report.score_attempt(
        future(
            group="sol_pipeline_posthoc",
            parent_run_id="parent",
            timeout_seconds=None,
            time_goal_seconds=1800,
            time_accounting={"target_seconds": 1800, "abort_at_target": False},
        ),
        tmp_path,
    )
    assert row["primary"] is None
    assert row["timeout_seconds"] is None
    assert row["time_accounting"]["abort_at_target"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"time_goal_seconds": None},
        {"time_accounting": None},
        {"group": "direct_sol_baseline"},
        {"timeout_seconds": 7200},
    ],
)
def test_soft_goal_does_not_admit_undocumented_budget_drift(tmp_path, changes):
    args = {
        "group": "sol_pipeline_posthoc",
        "parent_run_id": "parent",
        "timeout_seconds": None,
        "time_goal_seconds": 1800,
        "time_accounting": {"target_seconds": 1800, "abort_at_target": False},
        **changes,
    }
    with pytest.raises(ValueError, match="timeout_seconds"):
        report.score_attempt(future(**args), tmp_path)
