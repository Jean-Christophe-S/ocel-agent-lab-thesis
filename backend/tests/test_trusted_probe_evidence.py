"""Real bounded probes must remain usable after planning, validation and recovery."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from test_complex_sources import blueprint
from test_complex_sources import complex_db as complex_source_fixture

from app.agents.sql_generation import SQLGenerationAgent
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.registry import (
    REGISTRY_KEY,
    SOURCE_KEY,
    completed_probe_outcomes,
    register_probe_outcome,
    trusted_probe_ids,
    validate_activity_abstraction_citations,
)
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore


@pytest.fixture
def complex_db(tmp_path):
    return complex_source_fixture.__wrapped__(tmp_path)


def acquire(complex_db, tmp_path, *, table="records", run_id="run-probe", service=None):
    manager, schema, source = complex_db
    request = EvidenceRequest(
        request_id=f"request-{table}",
        need_id=f"need-{table}",
        run_id=run_id,
        stage=EvidenceStage.AGENT_3,
        dataset_id="unusual",
        dataset_hash="sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
        policy_version="1.0",
        probe_version="1.0",
        probe_type=EvidenceQuestionType.JSON_PROFILE,
        tier=2,
        tables=[table],
        columns={table: ["refs"]},
        expected_result_shape=EvidenceResultShape.DISTRIBUTION,
        access_scope=EvidenceAccessScope(run_id=run_id),
    )
    policy = EvidencePolicy(enabled=True, cache_enabled=True, cache_statistics=True)
    service = service or EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    run = tmp_path / "runs" / run_id
    outcome = service.execute(
        request,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=run,
    )
    return request, outcome, run, service


def test_acquired_json_evidence_survives_compilation_and_serialization(
    complex_db, tmp_path
):
    _, schema, source = complex_db
    before = source.read_bytes()
    request, outcome, _, _ = acquire(complex_db, tmp_path)
    plan = blueprint()
    plan.object_mappings[0].reference_sources[0].evidence_references = [
        outcome.summary.evidence_id
    ]
    restored = type(schema).from_json(schema.to_json())
    result = SQLGenerationAgent().run(restored, plan)
    assert "json_each" in result.extraction_plan.statements[1].sql
    assert outcome.summary.evidence_id in trusted_probe_ids(
        restored, source_table="records", source_column="refs"
    )
    assert schema.metadata[SOURCE_KEY]["dataset_hash"] == request.dataset_hash
    assert source.read_bytes() == before


@pytest.mark.parametrize("citation", ["fabricated", "wrong_column", "wrong_table"])
def test_json_mapping_rejects_unavailable_or_unrelated_dynamic_evidence(
    complex_db,
    tmp_path,
    citation,
):
    _, schema, _ = complex_db
    _, outcome, _, _ = acquire(complex_db, tmp_path, table="archive")
    plan = blueprint()
    plan.object_mappings[0].reference_sources[0].evidence_references = [
        "evidence-" + "f" * 24
        if citation == "fabricated"
        else outcome.summary.evidence_id
    ]
    if citation == "wrong_column":
        source = plan.object_mappings[0].reference_sources[0]
        source.source_table = "archive"
        source.json_column = "id"
        plan.object_mappings[0].source_table = "archive"
        plan.object_mappings[0].object_id_expression = "archive.id"
    with pytest.raises(ValueError, match="unknown evidence"):
        SQLGenerationAgent().run(schema, plan)


def test_changed_source_hash_cannot_reuse_acquired_evidence(complex_db, tmp_path):
    _, schema, _ = complex_db
    request, outcome, _, _ = acquire(complex_db, tmp_path)
    other = request.model_copy(update={"dataset_hash": "sha256:" + "f" * 64})
    with pytest.raises(ValueError, match="source changed"):
        register_probe_outcome(schema, other, outcome)
    schema.metadata[SOURCE_KEY]["dataset_hash"] = other.dataset_hash
    assert trusted_probe_ids(schema) == set()


def test_cached_probe_registers_identical_trusted_evidence(complex_db, tmp_path):
    _, schema, _ = complex_db
    _, first, _, service = acquire(complex_db, tmp_path)
    schema.metadata.pop(REGISTRY_KEY)
    _, cached, _, _ = acquire(complex_db, tmp_path, service=service)
    assert cached.execution.status == "cache_hit"
    assert cached.summary.evidence_id == first.summary.evidence_id
    assert cached.summary.evidence_id in trusted_probe_ids(schema)


def test_recovery_rehydrates_old_probe_artifacts_without_trusting_checkpoint_ids(
    complex_db,
    tmp_path,
):
    _, schema, _ = complex_db
    request, outcome, parent, _ = acquire(complex_db, tmp_path)
    schema.metadata.pop(REGISTRY_KEY)
    child = parent.parent / "recovery-child"
    child.mkdir()
    (parent / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": parent.name,
                "dataset_id": "unusual",
                "dataset_provenance": {"sha256": request.dataset_hash},
            }
        ),
        encoding="utf-8",
    )
    (child / "metadata.json").write_text("{}", encoding="utf-8")
    (child / "recovery.json").write_text(
        json.dumps(
            {
                "parent_run_id": parent.name,
                "source_sha256": request.dataset_hash,
            }
        ),
        encoding="utf-8",
    )
    restored = completed_probe_outcomes(
        child,
        schema=schema,
        dataset_id="unusual",
        dataset_hash=request.dataset_hash,
        register=True,
    )
    assert len(restored) == 1
    assert restored[0][1].summary.evidence_id == outcome.summary.evidence_id
    assert trusted_probe_ids(schema) == {outcome.summary.evidence_id}
    # A linked parent with a different source is ineligible, even if its schema
    # and cited IDs otherwise look plausible.
    schema.metadata.pop(REGISTRY_KEY)
    metadata = json.loads((parent / "metadata.json").read_text())
    metadata["dataset_provenance"]["sha256"] = "sha256:" + "f" * 64
    (parent / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert (
        completed_probe_outcomes(
            child,
            schema=schema,
            dataset_id="unusual",
            dataset_hash=request.dataset_hash,
            register=True,
        )
        == []
    )
    assert trusted_probe_ids(schema) == set()


@pytest.mark.parametrize("damage", ["result", "failed", "citation"])
def test_forged_or_failed_saved_probes_are_not_acquired(complex_db, tmp_path, damage):
    _, schema, _ = complex_db
    request, _, run, _ = acquire(complex_db, tmp_path)
    schema.metadata.pop(REGISTRY_KEY)
    folder = next((run / "evidence" / "probes").iterdir())
    name = "raw_result.json" if damage == "result" else "execution.json"
    record = json.loads((folder / name).read_text())
    if damage == "result":
        record["rows"][0]["frequency"] = 99999
    elif damage == "failed":
        record["status"] = "failed"
    else:
        record["evidence_id"] = "evidence-" + "f" * 24
    (folder / name).write_text(json.dumps(record), encoding="utf-8")
    assert (
        completed_probe_outcomes(
            run,
            schema=schema,
            dataset_id="unusual",
            dataset_hash=request.dataset_hash,
            register=True,
        )
        == []
    )
    assert trusted_probe_ids(schema) == set()


def test_activity_abstraction_cannot_cite_an_unrelated_probe(complex_db, tmp_path):
    _, schema, _ = complex_db
    _, outcome, _, _ = acquire(complex_db, tmp_path)
    event = SimpleNamespace(
        source_table="records",
        activity_abstraction=SimpleNamespace(
            discriminator_columns=["event_type"],
            evidence_references=[outcome.summary.evidence_id],
        ),
    )
    plan = SimpleNamespace(event_mappings=[event])
    with pytest.raises(ValueError, match="unavailable discriminator evidence"):
        validate_activity_abstraction_citations(schema, plan)
    event.activity_abstraction.evidence_references = ["column:records.event_type"]
    validate_activity_abstraction_citations(schema, plan)
