import json
from pathlib import Path

import pytest

from app.config import REPO_ROOT
from app.domain.models import WorkflowRunState
from app.workflow.runner import WorkflowRunner


def legacy_run(tmp_path):
    run = tmp_path / "runs" / "recorded-run"
    run.mkdir(parents=True)
    state = WorkflowRunState(
        run_id="recorded-run", dataset_id="source", config={},
        current_step="completed", status="completed", total_tokens=456,
        total_actual_cost_usd=1.25,
    )
    (run / "workflow_state.json").write_text(state.to_json(), encoding="utf-8")
    (run / "metadata.json").write_text('{"native": true}', encoding="utf-8")
    (run / "checkpoint.json").write_text('{"unchanged": true}', encoding="utf-8")
    snapshot = run / "ocel" / "snapshot_attributes.json"
    snapshot.parent.mkdir()
    snapshot.write_text('[{"value": 2.5}]', encoding="utf-8")
    return run, snapshot


def test_existing_run_exposes_known_snapshot_file_without_reads_or_mutation(
    tmp_path, monkeypatch
):
    run, snapshot = legacy_run(tmp_path)
    before = {p.name: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    real_read = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == snapshot:
            raise AssertionError("Discovery must not load large snapshot rows")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    runner = WorkflowRunner(output_root=run.parent)
    state = runner.get_run(run.name)
    # Paths inside the repository are displayed relative to its root.
    published = REPO_ROOT / state.output_paths["ocel_snapshot_attributes_json"]
    assert published.resolve() == snapshot.resolve()
    assert state.total_tokens == 456 and state.total_actual_cost_usd == 1.25
    after = {p.name: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert after == before


@pytest.mark.parametrize("target", ["outside_run", "renamed_inside_ocel"])
def test_discovery_rejects_redirected_snapshot_targets(tmp_path, monkeypatch, target):
    run, snapshot = legacy_run(tmp_path)
    outside = (tmp_path / "private.json") if target == "outside_run" else (
        snapshot.parent / "different.json"
    )
    outside.write_text('[{"private": true}]', encoding="utf-8")
    real_resolve = Path.resolve
    redirected = outside.resolve()

    def resolve(path, *args, **kwargs):
        if path == snapshot:
            return redirected  # Simulate a file/directory symlink's resolved target.
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    state = WorkflowRunner(output_root=run.parent).get_run(run.name)
    assert "ocel_snapshot_attributes_json" not in state.output_paths


def test_missing_snapshot_sidecar_is_not_advertised(tmp_path):
    run, snapshot = legacy_run(tmp_path)
    snapshot.unlink()
    state = WorkflowRunner(output_root=run.parent).get_run(run.name)
    assert "ocel_snapshot_attributes_json" not in state.output_paths


def test_snapshot_artifact_is_accessible_with_existing_confined_reader(tmp_path):
    run, _ = legacy_run(tmp_path)
    media, value = WorkflowRunner(output_root=run.parent).read_artifact(
        run.name, "ocel_snapshot_attributes_json"
    )
    assert media == "application/json"
    assert value == json.loads('[{"value": 2.5}]')
