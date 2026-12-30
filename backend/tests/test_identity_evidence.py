import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.datasets.manager import DatasetManager
from app.domain.models import ObjectMapping, ObjectObjectMapping
from app.validation.identity_evidence import verify_identity_substitutions
from app.validation.o2o_endpoints import analyze_o2o_endpoints


def setup_case(tmp_path, values, *, primary_key=True, enabled=True):
    root = tmp_path / "datasets"
    directory = root / "demo"
    directory.mkdir(parents=True)
    (directory / "dataset.yaml").write_text(
        "id: demo\nname: Demo\ndescription: Test\ndatabase: source.sqlite\ntables: {}\n"
    )
    path = directory / "source.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE models (model_id INTEGER PRIMARY KEY, run_ref TEXT)")
        db.execute(
            "CREATE TABLE runs (run_uuid TEXT "
            + ("PRIMARY KEY" if primary_key else "")
            + ")"
        )
        db.execute("INSERT INTO runs VALUES ('abc')")
        db.executemany(
            "INSERT INTO models (run_ref) VALUES (?)", [(v,) for v in values]
        )
    manager = DatasetManager(root)
    state = SimpleNamespace(
        config={"evidence": {"enabled": enabled}},
        run_id="identity-test",
        dataset_id="demo",
        dataset_provenance=manager.source_provenance("demo"),
        schema_context=manager.inspect_schema_tier0("demo"),
        agent_1_evidence_checkpoint=None,
        agent_3_evidence_checkpoint=None,
    )
    source = ObjectMapping(
        object_type="Model",
        source_table="models",
        object_id_expression="models.model_id",
    )
    target = ObjectMapping(
        object_type="Run", source_table="runs", object_id_expression="runs.run_uuid"
    )
    relation = ObjectObjectMapping(
        source_object_type="Model",
        target_object_type="Run",
        source_object_id_expression="models.model_id",
        target_object_id_expression="models.run_ref",
        qualifier="references",
    )
    blueprint = SimpleNamespace(
        object_mappings=[source, target], object_to_object_mappings=[relation]
    )
    return state, blueprint, manager, path


@pytest.mark.parametrize(
    "values,expected",
    [(["abc", "abc", None], True), (["abc", "missing"], False), ([None], False)],
)
def test_full_coverage_required_and_proof_does_not_create_fk(
    tmp_path, values, expected
):
    state, blueprint, manager, _ = setup_case(tmp_path, values)
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    analysis = analyze_o2o_endpoints(
        state.schema_context,
        blueprint.object_to_object_mappings[0],
        *blueprint.object_mappings,
    )
    assert analysis.target_expression_compatible is expected
    assert state.schema_context.foreign_keys == []
    assert state.schema_context.inferred_relations == []
    audit = json.loads(
        (tmp_path / "run/evidence/identity_verification.json").read_text()
    )
    assert audit["attempts"][0]["verified"] is expected
    assert (
        state.schema_context.metadata["identity_evidence_budget"]["consumed"]["queries"]
        == 1
    )


@pytest.mark.parametrize("primary_key,enabled", [(False, True), (True, False)])
def test_unproved_uniqueness_or_disabled_evidence_cannot_authorize_identity(
    tmp_path, primary_key, enabled
):
    state, blueprint, manager, _ = setup_case(
        tmp_path, ["abc"], primary_key=primary_key, enabled=enabled
    )
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    assert not state.schema_context.metadata.get("verified_identity_pairs")


def test_changed_source_fails_closed_and_is_audited(tmp_path):
    state, blueprint, manager, path = setup_case(tmp_path, ["abc"])
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO models (run_ref) VALUES ('missing')")
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    assert not state.schema_context.metadata["verified_identity_pairs"]
    audit = json.loads(
        (tmp_path / "run/evidence/identity_verification.json").read_text()
    )
    assert "error" in audit["attempts"][0]


def test_existing_budget_is_not_reset_for_validation(tmp_path):
    from app.evidence.models import EvidenceBudgetLedger, EvidenceResourceUsage

    state, blueprint, manager, _ = setup_case(tmp_path, ["abc"])
    # Explicit saved-run limit must survive changes to application defaults.
    state.config["evidence"]["max_queries_per_run"] = 12
    state.agent_3_evidence_checkpoint = {
        "budget_ledger": EvidenceBudgetLedger(
            policy_version="1.0", consumed=EvidenceResourceUsage(queries=12)
        ).model_dump(mode="json")
    }
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    assert not state.schema_context.metadata["verified_identity_pairs"]
    assert (
        state.schema_context.metadata["identity_evidence_budget"]["consumed"]["queries"]
        == 12
    )
    audit = json.loads(
        (tmp_path / "run/evidence/identity_verification.json").read_text()
    )
    assert "budget exhausted" in audit["attempts"][0]["error"]


@pytest.mark.parametrize("prefix,expected", [("run:", True), ("RUN:", False)])
def test_matching_serialization_prefix_is_proved_but_different_prefix_is_not(
    tmp_path, prefix, expected
):
    state, blueprint, manager, _ = setup_case(tmp_path, ["abc"])
    blueprint.object_mappings[
        1
    ].object_id_expression = "'run:' || CAST(runs.run_uuid AS TEXT)"
    blueprint.object_to_object_mappings[
        0
    ].target_object_id_expression = f"'{prefix}' || CAST(models.run_ref AS TEXT)"
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    assert bool(state.schema_context.metadata["verified_identity_pairs"]) is expected


def test_arbitrary_transform_is_not_treated_as_key_serialization(tmp_path):
    state, blueprint, manager, _ = setup_case(tmp_path, ["abc"])
    blueprint.object_mappings[1].object_id_expression = "lower(runs.run_uuid)"
    blueprint.object_to_object_mappings[
        0
    ].target_object_id_expression = "lower(models.run_ref)"
    verify_identity_substitutions(state, blueprint, manager, tmp_path / "run")
    assert not state.schema_context.metadata["verified_identity_pairs"]
