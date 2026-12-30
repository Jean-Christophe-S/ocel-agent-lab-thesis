"""Offline, verified delivery of frozen source context to either extraction method."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from app.domain.extraction_input import ExtractionInputContext
from app.workflow.schemas import WorkflowRunRequest

from experiments.evaluation.ocel_scoring import sha256
from experiments.evaluation.source_context import documentation_policy

PROTOCOL_FILE = "experiments/protocols/thesis_evaluation_plan_20261015.yaml"
CONFIG_FILE = "configs/thesis-evaluation.yaml"


def load_frozen_input(
    freeze_root: Path, dataset_id: str, *, source_dir: Path, project_root: Path
) -> ExtractionInputContext:
    """Return the same source payload for Codex or pipeline, without any inference.

    The caller must point source_dir at the database used by the eventual run and
    use the verified evaluation config. This helper does not launch a workflow or
    configure a DatasetManager. Old freezes without typed context are rejected.
    """
    from experiments.freeze_thesis_evaluation import permitted_documentation

    manifest = json.loads((freeze_root / "freeze_manifest.json").read_bytes())
    entry = manifest["datasets"][dataset_id]
    relative = f"context/{dataset_id}/extraction_input_context.json"
    # Dataset identifiers cannot escape the frozen package.
    if Path(dataset_id).name != dataset_id or dataset_id in {".", ".."}:
        raise ValueError("Invalid frozen dataset identifier")
    path = freeze_root / relative
    hashes = {
        key.replace("\\", "/"): value for key, value in entry["context_files"].items()
    }
    if relative not in hashes:
        raise ValueError("Freeze has no typed extraction input; create a new freeze")
    if sha256(path) != hashes[relative]:
        raise ValueError("Frozen extraction input hash mismatch")
    for name, expected in hashes.items():
        context_path = (freeze_root / name).resolve()
        if not context_path.is_relative_to(
            (freeze_root / "context" / dataset_id).resolve()
        ):
            raise ValueError("Frozen context path escapes the dataset package")
        if not context_path.is_file() or sha256(context_path) != expected:
            raise ValueError(f"Frozen context hash mismatch: {name}")
    if sha256(source_dir / "source.sqlite") != entry["source_sha256"]:
        raise ValueError("Frozen source mismatch: source.sqlite")
    implementation = manifest["implementation_sha256"]
    for filename in (CONFIG_FILE, PROTOCOL_FILE, f"datasets/{dataset_id}/dataset.yaml"):
        if filename not in implementation:
            raise ValueError(f"Freeze lacks required configuration hash: {filename}")
    for filename, expected_hash in implementation.items():
        candidate = (project_root / filename).resolve()
        if not candidate.is_relative_to(project_root.resolve()):
            raise ValueError("Frozen implementation path escapes the project")
        if not candidate.is_file() or sha256(candidate) != expected_hash:
            raise ValueError(f"Frozen implementation/configuration mismatch: {filename}")
    context = ExtractionInputContext.model_validate_json(path.read_bytes())
    protocol = yaml.safe_load((project_root / PROTOCOL_FILE).read_bytes())
    document_mode = documentation_policy(protocol)
    if manifest.get("source_documentation_policy") != document_mode:
        raise ValueError("Frozen documentation policy differs; create a new freeze")
    if (
        context.assignment
        != protocol["common_conditions"]["extraction_assignment_text"]
    ):
        raise ValueError("Frozen assignment differs from protocol")
    if document_mode == "none":
        if context.documents:
            raise ValueError("Source-only evaluation forbids additional documents")
        permitted_files = {
            f"context/{dataset_id}/{filename}" for filename in (
                "schema_context.json", "schema_evidence_catalog.json",
                "extraction_input_context.json",
            )
        }
        if hashes.keys() - permitted_files:
            raise ValueError("Source-only freeze contains an additional document")
    else:
        documentation = source_dir / "source_documentation.md"
        if sha256(documentation) != entry["source_documentation_sha256"]:
            raise ValueError("Frozen source mismatch: source_documentation.md")
        expected_text = permitted_documentation(
            documentation.read_bytes().decode("utf-8")
        )
        if len(context.documents) != 1 or context.documents[0].text != expected_text:
            raise ValueError("Frozen documents differ from permitted source documentation")
    return context


def request_with_frozen_input(
    request: WorkflowRunRequest,
    freeze_root: Path,
    *,
    source_dir: Path,
    project_root: Path,
) -> WorkflowRunRequest:
    """Bind verified context to an existing request, retaining its run settings."""
    context = load_frozen_input(
        freeze_root,
        request.dataset_id,
        source_dir=source_dir,
        project_root=project_root,
    )
    if request.extraction_input_context not in (None, context):
        raise ValueError("Request already contains different extraction input")
    return WorkflowRunRequest.model_validate(
        {**request.model_dump(), "extraction_input_context": context}
    )
