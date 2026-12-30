"""Inspect competing clocks without classifying audit names as non-events."""


def occurrence_clock_work(proposal):
    """Group clock interpretations of the same source activity, not occurrences."""
    groups = {}
    for event in proposal.event_mappings:
        if not event.activity_expression:
            continue
        key = (event.source_table, event.activity_expression)
        groups.setdefault(key, []).append({
            'component_key': 'event:' + event.event_type,
            'activity_label': event.activity_label,
            'timestamp_expression': event.timestamp_expression,
            'event_id_expression': event.event_id_expression,
            'description': event.description,
        })
    candidates = [
        {'source_table': table, 'raw_activity_expression': expression,
         'clock_mappings': mappings}
        for (table, expression), mappings in groups.items()
        if len({item['timestamp_expression'] for item in mappings}) > 1
    ]
    return {
        'items': candidates[:24],
        'total_groups': len(candidates),
        'automatic_mapping_change': False,
        'instructions': (
            'These groups map one stored activity discriminator at several clocks. '
            'They do not prove duplicate events. Compare occurrence time with '
            'recording/posting/ingestion time using source context, payload and '
            'the selected process scope. A second timestamp alone does not '
            'establish another lifecycle occurrence; a distinct operational '
            'effect or independently observed transition may establish one. '
            'Keep justified separate events. If a clock is only metadata about '
            'the same occurrence, retain it as a typed attribute/provenance on '
            'the occurrence, with an exact coverage decision and uncertainty, '
            'rather than creating another activity. A posted/updated/enqueued '
            'name alone does not settle the question. Never merge by time or '
            'value coincidence, hide unmatched observations, remove associations '
            'or force a ground-truth process shape. Distinguish a process event '
            'from a recorded observation explicitly in the event description.'
        ),
    }
