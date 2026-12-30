import json

import pytest
from experiments.subscription_pipeline_presentation import publish_ui_copy


def test_copy_rebases_only_presentation_paths_and_preserves_original(tmp_path):
    original = tmp_path / "outputs/experiments/example/runs/run-id"
    original.mkdir(parents=True)
    artifact = original / "blueprint.json"
    artifact.write_bytes(b'{"generated":"unchanged"}')
    metadata = {
        "run_id": "run-id",
        "status": "completed",
        "semantic": [1, 2, 3],
        "output_paths": {"blueprint": artifact.relative_to(tmp_path).as_posix()},
    }
    (original / "workflow_state.json").write_text(json.dumps(metadata), "utf8")
    before = (original / "workflow_state.json").read_bytes()
    audit = tmp_path / "audit.json"
    result = publish_ui_copy(tmp_path, original, audit_path=audit)
    destination = tmp_path / "outputs/runs/run-id"
    copied = json.loads((destination / "workflow_state.json").read_text("utf8"))
    assert copied["output_paths"]["blueprint"] == "outputs/runs/run-id/blueprint.json"
    assert copied["semantic"] == metadata["semantic"]
    assert (destination / "blueprint.json").read_bytes() == artifact.read_bytes()
    assert (original / "workflow_state.json").read_bytes() == before
    assert result["all_other_bytes_unchanged"] is True
    with pytest.raises(FileExistsError):
        publish_ui_copy(tmp_path, original, audit_path=tmp_path / "second.json")


def test_publish_refuses_source_outside_workspace_outputs(tmp_path):
    source = tmp_path / "other"
    source.mkdir()
    with pytest.raises(ValueError):
        publish_ui_copy(tmp_path, source, audit_path=tmp_path / "audit.json")


def test_publish_recorded_short_transport_child_only(tmp_path):
    segment = tmp_path / ".codex_tmp/short"
    source = segment / "runs/child-id"
    source.mkdir(parents=True)
    (source / "artifact.json").write_bytes(b'{"unchanged":true}')
    receipt = {
        "kind": "transport_reconstruction_same_logical_child",
        "child_id": "child-id",
        "original_attempt": str(tmp_path / "outputs/experiments/attempt"),
        "new_native_child": False,
    }
    (segment / "transport_reconstruction.json").write_text(json.dumps(receipt), "utf8")
    result = publish_ui_copy(tmp_path, source, audit_path=tmp_path / "audit.json")
    assert result["all_other_bytes_unchanged"] is True
    sibling = segment / "runs/unrecorded-id"
    sibling.mkdir()
    with pytest.raises(ValueError):
        publish_ui_copy(tmp_path, sibling, audit_path=tmp_path / "unrecorded.json")
