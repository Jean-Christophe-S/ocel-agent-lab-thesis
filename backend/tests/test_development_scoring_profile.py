"""Offline profile selection and exact source-identity regression controls."""

import json
import sys

import pytest
import yaml
from experiments.evaluation import ocel_scoring as scoring


def test_development_profile_is_separate_and_uses_shared_registry():
    path = scoring.PROFILE_PATH.with_name("batteryvault_dev_scoring_v2.yaml")
    rules = scoring.load_profile("batteryvault", path)
    assert rules["global_object_namespace"] == "BV-"
    assert (
        rules["relation_equivalence_registry"]
        == scoring.load_profile("forgeflow")["relation_equivalence_registry"]
    )
    with pytest.raises(scoring.ScoringInputError):
        scoring.load_profile("batteryvault")
    with pytest.raises(scoring.ScoringInputError):
        scoring.load_profile("forgeflow", path)


def test_cli_validates_dataset_against_selected_profile(tmp_path, monkeypatch):
    dataset = tmp_path / "synthetic"
    dataset.mkdir()
    for name in ("source.sqlite", "ground_truth.ocel2.sqlite"):
        (dataset / name).write_bytes(b"hash-checked input")
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "protocol": scoring.PROTOCOL,
                "common": {"global_object_namespace": "S-"},
                "datasets": {
                    "synthetic": {
                        "source_sha256": scoring.sha256(dataset / "source.sqlite"),
                        "reference_sha256": scoring.sha256(
                            dataset / "ground_truth.ocel2.sqlite"
                        ),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scorer",
            "--dataset",
            "synthetic",
            "--profile",
            str(profile),
            "--external-root",
            str(tmp_path),
            "--prediction",
            "prediction.sqlite",
            "--output",
            str(output),
        ],
    )
    calls = []

    def assess(prediction, reference, rules):
        calls.append((prediction, reference, rules))
        return {"export_success": True}

    monkeypatch.setattr(scoring, "assess_export", assess)
    scoring.main()
    assert json.loads(output.read_text())["dataset"] == "synthetic"
    assert calls[0][1] == dataset / "ground_truth.ocel2.sqlite"
    assert calls[0][2]["global_object_namespace"] == "S-"
    (dataset / "source.sqlite").write_bytes(b"changed")
    with pytest.raises(scoring.ScoringInputError, match="source hash mismatch"):
        scoring.main()
    assert len(calls) == 1
    monkeypatch.setattr(sys, "argv", [*sys.argv[:2], "undeclared", *sys.argv[3:]])
    with pytest.raises(scoring.ScoringInputError, match="protocol/dataset"):
        scoring.main()


@pytest.mark.parametrize("namespace", ["BV-", "SYNTHETIC-"])
def test_canonical_object_keys_are_exact_and_wrapper_independent(namespace):
    key = namespace + "ENTITY-000001"
    canonical = ("global_object", key)
    assert (
        scoring._object_identity({"ocel_id": key}, namespace, "reference") == canonical
    )
    assert (
        scoring._object_identity(
            {"ocel_id": "Entity:" + key, "source_pk": key}, namespace, "prediction"
        )
        == canonical
    )
    for partial in ("000001", "Entity:" + key, json.dumps([key])):
        assert (
            scoring._object_identity({"ocel_id": partial}, namespace, "prediction")[0]
            == "unresolved_object"
        )
    assert scoring._object_identity(
        {"ocel_id": "wrapped", "source_table": "entities", "source_pk": "000001"},
        namespace,
        "prediction",
    ) == ("source_object", "entities", "000001")
