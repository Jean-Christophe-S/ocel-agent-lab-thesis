import pytest

from app.domain.models import ObjectObjectMapping
from app.evidence.agent3_loop import Agent3EvidenceLoopError, _component_payloads
from app.evidence.models import PartialBlueprintProposal


def _daughter(column):
    return ObjectObjectMapping(
        source_object_type="Cell",
        target_object_type="Cell",
        source_object_id_expression="cells.id",
        target_object_id_expression=f"cells.{column}",
        qualifier="daughter",
    )


def test_parallel_daughter_paths_are_distinct_and_reordering_is_detectable():
    left, right = _daughter("left_id"), _daughter("right_id")
    proposal = PartialBlueprintProposal(
        target_process="Cell tracking", object_to_object_mappings=[left, right]
    )
    before = _component_payloads(proposal)
    assert set(before) == {"o2o:Cell:Cell", "o2o:Cell:Cell:2"}
    assert before["o2o:Cell:Cell"]["target_object_id_expression"] == "cells.left_id"
    after = _component_payloads(
        proposal.model_copy(update={"object_to_object_mappings": [right, left]})
    )
    assert {k for k in before if before[k] != after[k]} == set(before)


def test_identical_duplicate_relations_remain_an_error():
    left = _daughter("left_id")
    with pytest.raises(Agent3EvidenceLoopError, match="Duplicate Blueprint"):
        _component_payloads(
            PartialBlueprintProposal(
                target_process="Cell tracking", object_to_object_mappings=[left, left]
            )
        )
