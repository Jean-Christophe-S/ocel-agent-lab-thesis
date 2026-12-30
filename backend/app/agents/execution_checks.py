"""Controller duties are not missing source evidence or semantic certification."""


def execution_check_contract():
    """Describe existing fail-closed gates without executing or waiving them."""
    return {
        "version": "execution_checks@1",
        "is_source_evidence": False,
        "checks_already_passed": False,
        "mandatory_after_explicit_finalization": [
            "null_materialized_event_id",
            "duplicate_materialized_event_id",
            "null_materialized_object_id",
            "duplicate_materialized_object_id",
            "dangling_materialized_e2o_event",
            "dangling_materialized_e2o_object",
            "dangling_materialized_o2o_source",
            "dangling_materialized_o2o_target",
            "timestamp_parsing_and_source_operator_validation",
        ],
        "instruction": (
            "Explicit finalization submits a concrete extraction plan to mandatory "
            "validation; it does not certify a passed global key or membership "
            "check. For an existing precise source-bound mapping, full exported-ID "
            "uniqueness and membership in the authored object population are "
            "controller checks. Do not spend a separate evidence need for every "
            "source merely to anticipate these same gates. Retain the pending "
            "check as an uncertainty and explicitly finalize when no other "
            "blocking source interpretation is missing. Never state that an "
            "unexecuted check passed. Source-key meaning, semantic occurrence "
            "equivalence, a choice between incompatible identities, a missing "
            "join/path, an ambiguous source operator and unresolved clock "
            "interpretation remain A3 decisions: request targeted evidence if "
            "needed. Known counterevidence is blocking and cannot be delegated "
            "away. Do not remove mappings, invent IDs or filter away orphans to "
            "make a plan pass. The controller neither auto-finalizes a draft "
            "nor permits export when a mandatory validation gate fails."
        ),
    }
