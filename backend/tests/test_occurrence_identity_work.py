from types import SimpleNamespace

from app.agents.occurrence_identity import occurrence_identity_work


def test_shared_hint_is_a_hypothesis_not_automatic_identity():
    tables = {
        name: SimpleNamespace(
            row_count=3,
            primary_key=["record_id"],
            columns=[SimpleNamespace(name="clock")],
        )
        for name in ["observations", "observation_associations", "empty_source"]
    }
    tables["empty_source"].row_count = 0
    schema = SimpleNamespace(get_table=tables.__getitem__)
    dispositions = [
        SimpleNamespace(
            disposition="mapped_to_event",
            event_type="Observed reading",
            evidence_id=f"timestamp:{name}:clock",
        )
        for name in tables
    ]
    candidate = SimpleNamespace(
        timestamp_dispositions=dispositions, relevant_tables=list(tables)
    )
    result = occurrence_identity_work(
        schema, SimpleNamespace(selected_candidate=candidate)
    )
    assert len(result["hypotheses"]) == 1
    assert {
        source["source_table"] for source in result["hypotheses"][0]["representations"]
    } == {"observations", "observation_associations"}
    assert "timestamp alone is insufficient" in result["instructions"]
    assert "additional object links" in result["instructions"]
    assert "event_identity_rule" in result["instructions"]


def test_separate_hints_or_exclusions_do_not_suggest_merging():
    table = SimpleNamespace(
        row_count=3, primary_key=["id"], columns=[SimpleNamespace(name="clock")]
    )
    schema = SimpleNamespace(get_table=lambda _: table)
    candidate = SimpleNamespace(
        relevant_tables=["alpha", "beta"],
        timestamp_dispositions=[
            SimpleNamespace(
                disposition="mapped_to_event",
                event_type="Reading started",
                evidence_id="timestamp:alpha:clock",
            ),
            SimpleNamespace(
                disposition="mapped_to_event",
                event_type="Reading ended",
                evidence_id="timestamp:beta:clock",
            ),
            SimpleNamespace(
                disposition="excluded_technical",
                event_type="Reading started",
                evidence_id="timestamp:beta:clock",
            ),
        ],
    )
    assert not occurrence_identity_work(
        schema, SimpleNamespace(selected_candidate=candidate)
    )["hypotheses"]
