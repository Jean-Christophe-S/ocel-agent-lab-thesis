from pathlib import Path

from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft
from app.domain.models import ObjectObjectMapping
from app.validation.json_relation_contract import (
    JSON_COREFERENCE_NAMESPACE,
    JSON_COREFERENCE_QUALIFIER,
)


def test_a3_prompt_names_actual_wire_response_schemas():
    prompt = (
        Path(__file__).resolve().parents[2] / "prompts/agent_3_blueprint.md"
    ).read_text()
    assert "`BlueprintDraft` response" in prompt
    assert "`BlueprintDelta`" in prompt
    assert "returns a `BlueprintPlanningEnvelope`" not in prompt
    assert "finalize" in BlueprintDraft.model_fields
    assert {
        "replacements",
        "additions",
        "removals",
    } <= BlueprintDelta.model_fields.keys()
    assert "`mapped` is not an omission decision" in prompt


def test_a5_reference_o2o_instructions_match_the_supported_source_contracts():
    prompt = (
        Path(__file__).resolve().parents[2] / "prompts/agent_5_validation_repair.md"
    ).read_text(encoding="utf-8")
    normalized = " ".join(prompt.split())

    assert {
        "relation_source",
        "json_relation_source",
    } <= ObjectObjectMapping.model_fields.keys()
    assert "Reference-object O2O is supported" in normalized
    assert "only through a separate typed source operator" in normalized
    assert "reference-object O2O enrichment are not supported" not in normalized
    assert 'semantic_basis: "source_reference"' in prompt
    assert f'qualifier exactly "{JSON_COREFERENCE_QUALIFIER}"' in normalized
    assert f'null or "{JSON_COREFERENCE_NAMESPACE}"' in normalized
    assert "exactly one distinct endpoint per selected family" in normalized
    assert "never bypass a blocker or filter unknown IDs" in normalized
    assert "attribute enrichment are not supported by this operator" in normalized


def test_a5_and_a3_require_source_backing_for_coarse_activity_labels():
    root = Path(__file__).resolve().parents[2] / "prompts"
    for filename in ("agent_3_blueprint.md", "agent_5_validation_repair.md"):
        prompt = (root / filename).read_text(encoding="utf-8")
        normalized = " ".join(prompt.split())
        for required in (
            "source-supported grouping",
            "activity_semantics",
            "source_documentation",
            "source_reference",
            "grouping_rationale",
            "injective source-label lookup",
            "model-written rationale",
        ):
            assert required in normalized, (filename, required)
        assert "raw attribute alone does not justify" in normalized


def test_all_mapping_prompts_preserve_subject_roles_and_supported_o2o_paths():
    root = Path(__file__).resolve().parents[2] / "prompts"
    for filename in (
        "agent_3_blueprint.md",
        "agent_5_validation_repair.md",
        "review_proposal.md",
    ):
        prompt = " ".join((root / filename).read_text(encoding="utf-8").split())
        assert "subject" in prompt and "participant" in prompt
        assert "relation_source" in prompt and "json_relation_source" in prompt
        assert "reference-object O2O enrichment are not supported" not in prompt
        assert (
            "from persistent foreign-key relationships between object mappings"
            not in prompt
        )
    assert (
        "This stage is deterministic"
        in (root / "agent_2_process_selection.md").read_text()
    )


def test_mapping_prompts_separate_interpretations_from_technical_proof():
    root = Path(__file__).resolve().parents[2] / "prompts"
    for filename in (
        "agent_3_blueprint.md",
        "agent_5_validation_repair.md",
        "review_proposal.md",
    ):
        prompt = (root / filename).read_text(encoding="utf-8")
        for term in (
            "model_inferred",
            "activity_interpretations",
            "semantic_interpretation",
            "semantic_uncertainties.txt",
            "uncertainty",
            "confidence",
            "evidence_references",
        ):
            assert term in prompt, (filename, term)
        assert "bypass a blocker" in prompt
