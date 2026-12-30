"""Native, scoped source proofs admit associations; sample coincidences do not."""

# Imported parametrized pytest fixture is consumed through argument injection.
# ruff: noqa: F811

import hashlib
import sqlite3
from types import SimpleNamespace

import pytest
from test_occurrence_associations import _recipe, observations  # noqa: F401

from app.agents.sql_generation import SQLGenerationAgent
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import EvidenceNeed, EvidencePolicy
from app.evidence.profiling import EvidenceProfiler
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.validation.sql_execution import SQLExecutionTool
from app.validation.verified_associations import apply_verified_occurrence_associations


def _native_proof(observations, *, omit=None, wrong_columns=False):
    manager, schema, source, selection, bp, names, _, _ = observations
    recipe = _recipe(observations)
    run_dir = source.parent / "native-associations"
    policy = EvidencePolicy(enabled=True)
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent.parent]),
        store=EvidenceStore(source.parent / "cache"),
    )
    budget = EvidenceBudgetTracker(policy)
    probes = list(recipe["verification_probes"])
    edge = recipe["additional_association_edges"][0]
    probes.append(
        dict(
            question_type="source_overlap",
            tables=[names[1], edge["target_table"]],
            columns={
                names[1]: edge["source_columns"],
                edge["target_table"]: edge["target_columns"],
            },
            expected_result_shape="relation_metrics",
        )
    )
    for i, probe in enumerate(probes):
        if probe["question_type"] == omit:
            continue
        if wrong_columns and probe["question_type"] == "join_cardinality":
            probe = {
                **probe,
                "columns": {k: cols[:2] for k, cols in probe["columns"].items()},
            }
        need = EvidenceNeed(
            **probe,
            need_id=f"native-{i}",
            stage="agent_3",
            requesting_component="occurrence_identity",
            question="Verify raw tuple.",
            rationale="Scoped source match.",
            decision_to_support="Keep references.",
        )
        request = (
            EvidenceProfiler()
            .plan_tier2(
                need=need,
                run_id=run_dir.name,
                dataset_id="unfamiliar",
                dataset_hash="sha256:"
                + hashlib.sha256(source.read_bytes()).hexdigest(),
                policy=policy,
            )
            .requests[0]
        )
        outcome = service.execute(
            request, schema=schema, policy=policy, budget=budget, run_directory=run_dir
        )
        assert outcome.execution.status == "completed"
    state = SimpleNamespace(
        schema_context=schema,
        process_selection=selection,
        dataset_id="unfamiliar",
        dataset_provenance=manager.source_provenance("unfamiliar"),
    )
    return state, run_dir


def test_verified_functional_tuple_restores_all_references_without_new_events(
    observations,
):
    manager, schema, source, _, bp, _, _, _ = observations
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    original = bp.model_dump(mode="json")
    state, run_dir = _native_proof(observations)
    updated, audit = apply_verified_occurrence_associations(state, bp, run_dir)
    assert audit["status"] == "verified_bindings"
    assert len(audit["bindings"]) == 1
    assert audit["bindings"][0]["source_association_rows"] == 4
    assert audit["bindings"][0]["canonical_rows"] == 3
    assert audit["bindings"][0]["unmatched_primary_key_columns"]
    assert not audit["bindings"][0]["semantic_occurrence_equivalence_proven"]
    assert audit["source_queries"] == audit["new_events"] == 0
    assert updated.event_mappings == bp.event_mappings
    assert len(updated.event_to_object_mappings) == len(bp.event_to_object_mappings) + 1
    assert bp.model_dump(mode="json") == original
    outputs = SQLExecutionTool(manager).execute_generated_sql(
        "unfamiliar", SQLGenerationAgent().run(schema, updated)
    )
    assert all(o.success for o in outputs)
    events = next(
        o.materialized_rows for o in outputs if o.intermediate_table_name == "events"
    )
    assert len(events) == 3
    relations = next(
        o.materialized_rows
        for o in outputs
        if o.intermediate_table_name == "event_object_relations"
    )
    assert len([r for r in relations if r["qualifier"] == "reference"]) == 4
    again, recheck = apply_verified_occurrence_associations(state, updated, run_dir)
    assert again == updated
    assert not recheck["bindings"][0]["mapping_added"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("omit", ["source_overlap", "join_cardinality"])
def test_missing_full_pairs_keep_the_original_mapping_and_visible_uncertainty(
    observations, omit
):
    bp = observations[4]
    state, run_dir = _native_proof(observations, omit=omit)
    updated, audit = apply_verified_occurrence_associations(state, bp, run_dir)
    assert updated == bp
    assert not audit["bindings"]


def test_partial_tuple_probe_cannot_certify_identity(observations):
    bp = observations[4]
    state, run_dir = _native_proof(observations, wrong_columns=True)
    updated, audit = apply_verified_occurrence_associations(state, bp, run_dir)
    assert updated == bp and not audit["bindings"]


def test_fabricated_metadata_and_cross_source_proofs_are_not_admitted(observations):
    manager, schema, source, selection, bp, _, _, _ = observations
    state = SimpleNamespace(
        schema_context=schema,
        process_selection=selection,
        dataset_id="unfamiliar",
        dataset_provenance=manager.source_provenance("unfamiliar"),
    )
    schema.metadata["trusted_probe_registry"] = {
        "evidence-fabricated": {
            "status": "verified",
            "source_rows": 4,
            "target_rows": 3,
        }
    }
    updated, audit = apply_verified_occurrence_associations(
        state, bp, source.parent / "empty"
    )
    assert updated == bp and not audit["bindings"]
    state, run_dir = _native_proof(observations)
    state.dataset_provenance = state.dataset_provenance.model_copy(
        update={"sha256": "sha256:" + "f" * 64}
    )
    with pytest.raises(ValueError, match="source changed"):
        apply_verified_occurrence_associations(state, bp, run_dir)


def test_scope_and_later_join_modifications_cannot_gain_certified_links(observations):
    bp, names = observations[4], observations[5]
    state, run_dir = _native_proof(observations)
    state.process_selection.selected_candidate.relevant_tables.remove(names[3])
    updated, audit = apply_verified_occurrence_associations(state, bp, run_dir)
    assert updated == bp and not audit["bindings"]
    state.process_selection.selected_candidate.relevant_tables.append(names[3])
    updated, _ = apply_verified_occurrence_associations(state, bp, run_dir)
    updated.join_paths[-1].joins[0].condition = "1=1"
    with pytest.raises(ValueError, match="renewed source proof"):
        SQLGenerationAgent().run(state.schema_context, updated)


@pytest.mark.parametrize(
    "fault", ["target_fanout", "orphan_reference", "unknown_count"]
)
def test_incomplete_or_ambiguous_actual_source_proofs_cannot_bind(observations, fault):
    manager, schema, source, _, bp, names, columns, related = observations
    if fault == "target_fanout":
        with sqlite3.connect(source) as db:
            row = db.execute(f"SELECT * FROM {names[0]} LIMIT 1").fetchone()
            duplicate = (
                *row[:-1],
                1,
            )  # A real distinct PK, same proposed partial tuple.
            db.execute(f"INSERT INTO {names[0]} VALUES (?,?,?,?,?,?)", duplicate)
        schema.get_table(names[0]).row_count = 4
    elif fault == "orphan_reference":
        with sqlite3.connect(source) as db:
            db.execute(
                f"UPDATE {names[1]} SET resource_ref='missing' WHERE resource_ref='R3'"
            )
    state, run_dir = _native_proof(observations)
    if fault == "unknown_count":
        schema.get_table(names[0]).row_count = None
    updated, audit = apply_verified_occurrence_associations(state, bp, run_dir)
    assert updated == bp and not audit["bindings"]


def test_previously_controller_created_join_requires_reverified_pairs(observations):
    state, run_dir = _native_proof(observations)
    updated, audit = apply_verified_occurrence_associations(
        state, observations[4], run_dir
    )
    assert audit["bindings"]
    state.schema_context.metadata["verified_occurrence_association_bindings"] = []
    with pytest.raises(ValueError, match="source proof"):
        SQLGenerationAgent().run(state.schema_context, updated)
