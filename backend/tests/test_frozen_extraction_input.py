"""Synthetic offline checks: no provider, real dataset, or inference artifacts."""

import json

import pytest
from experiments import freeze_thesis_evaluation as freezer
from experiments.evaluation.frozen_input import (
    CONFIG_FILE,
    PROTOCOL_FILE,
    load_frozen_input,
    request_with_frozen_input,
)
from experiments.evaluation.ocel_scoring import sha256

from app.domain.extraction_input import (
    ExtractionInputContext,
    ExtractionSourceDocument,
    text_sha256,
)
from app.workflow.schemas import WorkflowRunRequest


@pytest.fixture
def frozen(tmp_path, monkeypatch, request):
    document_mode = getattr(request, "param", "checked_source_sections")
    project = tmp_path / "project"
    for name in (
        CONFIG_FILE,
        PROTOCOL_FILE,
        "experiments/run_readiness_attempt.py",
        "experiments/replay_saved_repair_pair.py",
        "experiments/freeze_thesis_evaluation.py",
        "experiments/protocols/thesis_scoring_v2.yaml",
        "experiments/protocols/thesis_relation_equivalences_v1.yaml",
    ):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture", encoding="utf-8")
    (project / PROTOCOL_FILE).write_text(
        "common_conditions:\n"
        "  extraction_assignment_text: Extract observed evidence.\n"
        "  initial_context:\n"
        f"    source_documentation_policy: {document_mode}\n",
        encoding="utf-8",
    )
    implementation = project / "backend/app/example.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_text("# synthetic implementation\n", encoding="utf-8")
    sources = tmp_path / "sources"
    rules = {}
    for dataset in ("forgeflow", "trialversion", "procurechange"):
        source = sources / dataset
        source.mkdir(parents=True)
        (source / "source.sqlite").write_bytes(b"synthetic source")
        (source / "ground_truth.ocel2.sqlite").write_bytes(b"ORACLE_SENTINEL")
        (source / "source_documentation.md").write_text(
            "# Source\n## Purpose oracle pointers\nground_truth ORACLE_SENTINEL\n"
            "## Tables and fields\norders.id identifies an order.\n"
            "## Reproduction\ngenerate_data GENERATOR_SENTINEL\n"
            "## Case views\ncase_views OUTPUT_SENTINEL\n",
            encoding="utf-8",
        )
        rules[dataset] = {
            key + "_sha256": sha256(source / filename)
            for key, filename in (
                ("source", "source.sqlite"),
                ("reference", "ground_truth.ocel2.sqlite"),
                ("source_documentation", "source_documentation.md"),
            )
        }
        config = project / "datasets" / dataset / "dataset.yaml"
        config.parent.mkdir(parents=True)
        config.write_text("synthetic: true", encoding="utf-8")

    class FakeSchema:
        def __init__(self):
            self.metadata = {}

        def to_json_file(self, path):
            path.write_text("{}", encoding="utf-8")

    class FakeManager:
        def __init__(self, **kwargs):
            pass

        def inspect_schema_discovery(self, dataset, sample_limit):
            assert sample_limit == 3
            return FakeSchema()

    monkeypatch.setattr(freezer, "ROOT", project)
    monkeypatch.setattr(
        freezer, "__file__", str(project / "experiments/freeze_thesis_evaluation.py")
    )
    monkeypatch.setattr(freezer, "DatasetManager", FakeManager)
    monkeypatch.setattr(freezer, "SourceOnlyEvaluationDatasetManager", FakeManager)
    monkeypatch.setattr(
        freezer, "build_schema_evidence_catalog", lambda schema: FakeSchema()
    )
    monkeypatch.setattr(freezer, "load_profile", rules.__getitem__)
    monkeypatch.setattr(
        freezer.subprocess, "check_output", lambda *args, **kwargs: "fixture-head"
    )
    monkeypatch.setattr(
        freezer.importlib.metadata, "version", lambda name: "fixture-version"
    )
    output = tmp_path / "freeze"
    freezer.freeze(output, sources)
    return output, sources / "forgeflow", project


def test_exact_source_context_reaches_both_methods(frozen):
    output, source, project = frozen
    codex_context = load_frozen_input(
        output, "forgeflow", source_dir=source, project_root=project
    )
    request = request_with_frozen_input(
        WorkflowRunRequest(dataset_id="forgeflow", sample_limit=3),
        output,
        source_dir=source,
        project_root=project,
    )
    assert (
        request.extraction_input_context.model_dump_json()
        == codex_context.model_dump_json()
    )
    assert request.sample_limit == 3
    assert codex_context.assignment_sha256 == text_sha256(codex_context.assignment)
    document = codex_context.documents[0]
    assert document.sha256 == text_sha256(document.text)
    assert sha256(source / "source_documentation.md") in document.provenance
    for excluded in (
        "ORACLE_SENTINEL",
        "GENERATOR_SENTINEL",
        "OUTPUT_SENTINEL",
        "ground_truth",
        "case_views",
    ):
        assert excluded not in codex_context.model_dump_json()


@pytest.mark.parametrize(
    "target",
    [
        "source.sqlite", "source_documentation.md", CONFIG_FILE, PROTOCOL_FILE,
        "backend/app/example.py", "context", "schema_context",
    ],
)
def test_rejects_changed_inputs(frozen, target):
    output, source, project = frozen
    if target == "context":
        path = output / "context/forgeflow/extraction_input_context.json"
    elif target == "schema_context":
        path = output / "context/forgeflow/schema_context.json"
    elif target in (CONFIG_FILE, PROTOCOL_FILE, "backend/app/example.py"):
        path = project / target
    else:
        path = source / target
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        load_frozen_input(output, "forgeflow", source_dir=source, project_root=project)


def test_old_freeze_is_not_silently_upgraded(frozen):
    output, source, project = frozen
    path = output / "freeze_manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["datasets"]["forgeflow"]["context_files"] = {}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="create a new freeze"):
        load_frozen_input(output, "forgeflow", source_dir=source, project_root=project)
    assert path.read_bytes() == before


def test_rejects_manifest_paths_outside_project(frozen):
    output, source, project = frozen
    path = output / "freeze_manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["implementation_sha256"]["../outside.py"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes the project"):
        load_frozen_input(output, "forgeflow", source_dir=source, project_root=project)


@pytest.mark.parametrize("frozen", ["none"], indirect=True)
def test_source_only_context_is_empty_and_identical_for_both_methods(frozen):
    output, source, project = frozen
    context = load_frozen_input(
        output, "forgeflow", source_dir=source, project_root=project
    )
    request = request_with_frozen_input(
        WorkflowRunRequest(dataset_id="forgeflow"), output,
        source_dir=source, project_root=project,
    )
    assert context.documents == ()
    assert request.extraction_input_context == context
    assert not list((output / "context/forgeflow").glob("*.md"))
    assert "orders.id identifies an order" not in context.model_dump_json()
    # Excluded documentation is not an extraction input or runtime dependency.
    (source / "source_documentation.md").unlink()
    assert load_frozen_input(
        output, "forgeflow", source_dir=source, project_root=project
    ) == context


@pytest.mark.parametrize("frozen", ["none"], indirect=True)
def test_source_only_rejects_document_injection_even_with_updated_hash(frozen):
    output, source, project = frozen
    relative = "context/forgeflow/extraction_input_context.json"
    path = output / relative
    path.write_text(ExtractionInputContext(
        assignment="Extract observed evidence.",
        documents=(ExtractionSourceDocument(
            name="extra.txt", provenance="manual", text="Extra domain meaning.",
        ),),
    ).model_dump_json(), encoding="utf-8")
    manifest_path = output / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["datasets"]["forgeflow"]["context_files"][relative] = sha256(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="forbids additional documents"):
        load_frozen_input(output, "forgeflow", source_dir=source, project_root=project)


@pytest.mark.parametrize("frozen", ["none"], indirect=True)
def test_documentation_mode_cannot_silently_change_in_manifest(frozen):
    output, source, project = frozen
    path = output / "freeze_manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["source_documentation_policy"] = "checked_source_sections"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="documentation policy differs"):
        load_frozen_input(output, "forgeflow", source_dir=source, project_root=project)
