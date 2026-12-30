"""A complete plan can be submitted without declaring its future checks passed."""

from copy import deepcopy

from test_agent3_evidence_loop import agent3_evidence_fixture  # noqa: F401
from test_json_o2o_source import _execute
from test_scalar_json_identity_e2o import scalar_case

from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDraft
from app.agents.execution_checks import execution_check_contract
from app.evidence.agent1_loop import artifact_signature
from app.evidence.models import CompactEvidenceBundle, PartialBlueprintProposal


def test_revision_context_separates_submission_from_passed_identity_proof(request):
    _, _, schema, catalog, selection = request.getfixturevalue(
        'agent3_evidence_fixture'
    )
    signature = artifact_signature(selection)
    plan = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process=selection.selected_process_name,
        ),
        rationale='Unfinished source interpretation remains unfinished.',
    ).to_envelope(signature)
    before = deepcopy(plan)
    payload = BlueprintAgent._blueprint_revision_payload(
        plan, CompactEvidenceBundle(
            bundle_id='empty', stage='agent_3', round_number=1,
            items=[], selection_digest='sha256:' + 'b' * 64,
        ), schema, catalog, selection,
        input_artifact_signature=signature, round_number=1,
    )
    contract = payload['execution_check_contract']
    assert not contract['is_source_evidence']
    assert not contract['checks_already_passed']
    assert plan == before and plan.executable_blueprint is None
    assert 'never' in contract['instruction'].lower()
    assert 'clock_interpretation_work' in payload


def test_delegated_membership_is_still_checked_against_complete_population(tmp_path):
    case = scalar_case(tmp_path, orphan=True)
    before = case[2].model_dump(mode='json')
    contract = execution_check_contract()
    _, results, issues = _execute(case)
    assert case[2].model_dump(mode='json') == before
    required = set(contract['mandatory_after_explicit_finalization'])
    assert any(issue.blocking and issue.code in required for issue in issues)
    assert any(row['object_id'] == 'A-missing'
               for row in results[2].materialized_rows)
    assert not any(row['object_id'] == 'A-missing'
                   for row in results[1].materialized_rows)
