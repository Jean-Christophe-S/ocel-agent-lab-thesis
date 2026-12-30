from copy import deepcopy

from app.agents.occurrence_clocks import occurrence_clock_work
from app.domain.models import EventMapping
from app.evidence.models import PartialBlueprintProposal


def event(name, clock, *, activity='stream.kind'):
    return EventMapping(
        event_type=name, source_table='stream', activity_label=name,
        activity_expression=activity, timestamp_expression=clock,
        event_id_expression="'" + name + "' || stream.id",
        description='An observed candidate, not a proven duplicate.',
    )


def test_competing_clocks_are_reviewed_without_merging_or_deleting_mappings():
    plan = PartialBlueprintProposal(
        target_process='Observed lifecycle', event_mappings=[
        event('Effective', 'stream.effective_at'),
        event('Recorded', 'stream.recorded_at'),
        event('Other', 'stream.effective_at', activity='stream.other_kind'),
    ])
    before = deepcopy(plan)
    work = occurrence_clock_work(plan)
    assert plan == before
    assert not work['automatic_mapping_change']
    assert len(work['items']) == 1
    assert {item['component_key'] for item in work['items'][0]['clock_mappings']} == {
        'event:Effective', 'event:Recorded',
    }
    assert 'name alone does not settle' in work['instructions']


def test_same_clock_or_static_lifecycle_labels_do_not_imply_competing_clocks():
    plan = PartialBlueprintProposal(
        target_process='Observed lifecycle', event_mappings=[
        event('One', 'stream.effective_at'),
        event('Two', 'stream.effective_at'),
        event('Closed', 'stream.closed_at', activity=None),
    ])
    assert occurrence_clock_work(plan)['items'] == []
