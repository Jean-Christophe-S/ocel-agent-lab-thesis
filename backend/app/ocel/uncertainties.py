"""Run-local sidecar: model interpretations are proposals, not verified facts."""

from app.validation.semantic_interpretations import interpretation_entries

NOTICE = (
    "Technical validation does not prove semantic correctness. Model interpretations "
    "are explicitly unverified; confidence is self-reported, not a calibrated "
    "probability. An empty list does not certify the remaining mappings."
)


def uncertainty_report(state):
    blueprint = state.extraction_blueprint
    blueprint_source = "extraction_blueprint" if blueprint is not None else "none"
    planning_notes = []
    checkpoint = state.agent_3_evidence_checkpoint or {}
    envelope = checkpoint.get("blueprint_planning_envelope") or {}
    if (
        blueprint is not None
        and isinstance(envelope, dict)
        and isinstance(envelope.get("executable_blueprint"), dict)
    ):
        # A3's final completion caveats live in the envelope, independently of
        # blueprint uncertainty components. After repairs, preserve them as
        # historical caveats, not as unresolved claims about the final artifact.
        same_plan = (
            envelope["executable_blueprint"] == blueprint.model_dump(mode="json")
        )
        planning_notes.extend(
            {
                "scope": "accepted_agent_3_plan" if same_plan else "prior_agent_3_plan",
                "category": "unresolved_decision" if same_plan else "historical_caveat",
                "text": text if same_plan else (
                    "Prior final planning decision (blueprint later changed; "
                    "may already be resolved, not revalidated here): " + text
                ),
            }
            for text in envelope.get("unresolved_decisions", [])
        )
    if blueprint is None and envelope:
        from pydantic import ValidationError

        from app.evidence.models import PartialBlueprintProposal

        try:
            blueprint = PartialBlueprintProposal.model_validate(
                envelope.get("partial_blueprint_proposal")
                if isinstance(envelope, dict) else envelope
            )
        except ValidationError:
            planning_notes.append({
                "scope": "agent_3_checkpoint", "category": "unreadable_proposal",
                "text": "Saved planning proposal could not be read; inspect the "
                "checkpoint. Missing interpretation entries do not imply certainty.",
            })
        else:
            blueprint_source = "agent_3_checkpoint"
            planning_notes.append({
                "scope": "agent_3_checkpoint", "category": "provisional_plan",
                "text": "These interpretations belong to the saved partial plan. "
                "They have not passed final validation or been exported.",
            })
            planning_notes.extend(
                {"scope": "agent_3_checkpoint", "category": "unresolved_decision",
                 "text": text}
                for text in envelope.get("unresolved_decisions", [])
            )
            if checkpoint.get("stop_reason"):
                planning_notes.append({
                    "scope": "agent_3_checkpoint", "category": "stop_reason",
                    "text": str(checkpoint["stop_reason"]),
                })
    interpretations = []
    for kind, key, item, tables, mapping in interpretation_entries(blueprint):
        entry = {
            "kind": kind,
            "mapping_id": key,
            "source_tables": sorted(tables - {""}),
            **item.model_dump(mode="json"),
        }
        if kind == "identity_alias":
            from app.domain.object_identity import canonical_object_mapping

            try:
                owner = canonical_object_mapping(blueprint, mapping.object_type)
            except (KeyError, ValueError):
                # Partial proposals remain reviewable even before validation.
                owner = None
            entry.update(
                object_type=mapping.object_type,
                identity_alias_of=mapping.identity_alias_of,
                owner_source_table=owner.source_table if owner else None,
                owner_id_expression=owner.object_id_expression if owner else None,
                owner_namespace_id=owner.namespace_id if owner else None,
                reference_sources=[
                    s.model_dump(mode="json") for s in mapping.reference_sources
                ],
                technical_limit=(
                    "Complete source membership checks technical identity containment; "
                    "it does not establish business equivalence or semantic "
                    "correctness."
                ),
            )
        elif kind == "activity":
            entry.update(
                raw_expression=mapping.activity_expression,
                original_label=mapping.activity_label,
                exported_label=(
                    f"{item.label} [{item.source_value}]"
                    if mapping.activity_expression
                    else item.label
                ),
                raw_attribute="ocel_raw_activity",
            )
        elif kind in {"e2o", "e2o_activity"}:
            entry.update(
                event_type=mapping.event_type,
                object_type=mapping.object_type,
                qualifier=(item.role_key if kind == "e2o_activity"
                           else mapping.role_key or mapping.qualifier),
            )
            if kind == "e2o_activity":
                entry["condition"] = "exact raw activity source_value"
        elif kind in {
            "time_encoding", "calendar_composition", "attribute_time_encoding"
        }:
            clock = (mapping.attribute_time_contract
                     if kind == "attribute_time_encoding" else mapping.time_contract)
            entry.update(
                event_type=(mapping.target_type if kind == "attribute_time_encoding"
                            else mapping.event_type),
                timestamp_expression=(mapping.attribute_time_expression
                                      if kind == "attribute_time_encoding"
                                      else mapping.timestamp_expression),
                time_contract=clock.model_dump(mode="json") if clock else None,
                technical_limit=(
                    "Sample conversion does not verify source units or epoch. "
                    "Timezone and cross-clock order remain independently unresolved."
                ),
            )
        else:
            entry.update(
                source_object_type=mapping.source_object_type,
                target_object_type=mapping.target_object_type,
                qualifier=mapping.relation_type or mapping.qualifier,
                inverse=mapping.inverse_relation_type,
                direction=mapping.canonical_direction,
            )
        interpretations.append(entry)
    notes = planning_notes

    def add_notes(scope, category, values):
        notes.extend(
            {"scope": scope, "category": category, "text": value} for value in values
        )

    if blueprint is not None:
        add_notes("blueprint", "assumption", blueprint.assumptions)
        add_notes("blueprint", "uncertainty", blueprint.uncertainties)
        for decision in blueprint.coverage_decisions:
            notes.append(
                {
                    "scope": "coverage",
                    "category": decision.disposition,
                    "text": decision.rationale,
                    "item_id": decision.item_id,
                }
            )
        for event in blueprint.event_mappings:
            from app.validation.semantic_interpretations import (
                activity_display_context,
                contextual_activity_column,
            )

            if not event.activity_interpretations and contextual_activity_column(event):
                add_notes(
                    f"event:{event.event_type}", "activity_presentation", [
                        f"Display: {activity_display_context(event)} [raw value]. "
                        f"The raw activity comes from {event.activity_expression}; "
                        "the context prefix does not establish a business meaning. "
                        "The original value is retained as ocel_raw_activity."
                    ],
                )
            contract = event.time_contract
            if contract is not None and contract.timezone_basis == "local_coordinate":
                add_notes(
                    f"event:{event.event_type}",
                    "time_basis",
                    [
                        "Local time coordinate; cross-source ordering "
                        "and timezone are not established."
                    ],
                )
    # Keep selected-scope uncertainty distinct from the final blueprint; before
    # selection, retain candidate risks without pretending they were extracted.
    candidates = []
    if state.final_selected_process_candidate is not None:
        candidates = [state.final_selected_process_candidate]
    elif state.process_selection is not None:
        candidates = [state.process_selection.selected_candidate]
    elif state.process_candidates is not None:
        candidates = state.process_candidates.candidates
    for candidate in candidates:
        if candidate is not None:
            add_notes(
                f"candidate:{candidate.name}", "assumption", candidate.assumptions
            )
            add_notes(f"candidate:{candidate.name}", "risk", candidate.risks)
    if state.validation_report is not None:
        for issue in state.validation_report.all_issues:
            if issue.severity in {"warning", "error", "blocking"}:
                notes.append(
                    {
                        "scope": "validation",
                        "category": issue.code,
                        "text": issue.message,
                        "blocking": issue.blocking,
                    }
                )
    return {
        "report_version": "1.0",
        "run_id": state.run_id,
        "run_status": state.status,
        "scope": "final_export" if state.status == "completed" else "current_proposal",
        "blueprint_source": blueprint_source,
        "notice": NOTICE,
        "interpretations": interpretations,
        "notes": notes,
    }


def uncertainty_text(report):
    lines = [
        "Interpretations and uncertainties",
        f"Run: {report['run_id']}",
        f"Status: {report['run_status']} ({report['scope']})",
        f"Blueprint source: {report.get('blueprint_source', 'unspecified')}",
        "",
        report["notice"],
        "",
        f"Model interpretations: {len(report['interpretations'])}",
    ]
    for item in report["interpretations"]:
        name = item.get("exported_label", item.get("qualifier", ""))
        lines.extend(
            [
                "",
                f"- {item['mapping_id']}: {name}",
                "  Status: model_inferred; "
                f"self-reported confidence: {item['confidence']}",
                f"  Rationale: {item['rationale']}",
                f"  Evidence: {', '.join(item['evidence_references'])}",
                f"  Uncertainty: {item['uncertainty']}",
            ]
        )
        if item["kind"] == "activity":
            if item["raw_expression"]:
                lines.append(
                    f"  Raw source value: {item['source_value']!r}; "
                    "retained as ocel_raw_activity."
                )
            else:
                lines.append(
                    f"  Original static blueprint label: {item['original_label']!r}; "
                    "retained as ocel_raw_activity (not a literal source value)."
                )
        if item["kind"] == "e2o_activity":
            lines.append(f"  Only when raw activity equals {item['source_value']!r}.")
        if item["kind"] == "identity_alias":
            lines.append(
                f"  Identity alias: {item['object_type']} "
                f"-> {item['identity_alias_of']}"
            )
            lines.append(f"  Owner key: {item['owner_id_expression']}")
            lines.append(f"  References: {item['reference_sources']}")
            lines.append(f"  Limit: {item['technical_limit']}")
        if item["kind"] in {
            "time_encoding", "calendar_composition", "attribute_time_encoding"
        }:
            lines.append(f"  Clock: {item['timestamp_expression']}")
            lines.append(f"  Limit: {item['technical_limit']}")
        if item["kind"] == "o2o":
            lines.append(
                f"  Endpoints: {item['source_object_type']} "
                f"-> {item['target_object_type']}; "
                f"direction: {item['direction']}; inverse: {item['inverse']}"
            )
    lines.extend(
        [
            "",
            f"Other assumptions, risks and unresolved coverage: {len(report['notes'])}",
        ]
    )
    lines.extend(
        f"- [{note['scope']}; {note['category']}] {note['text']}"
        for note in report["notes"]
    )
    return "\n".join(lines) + "\n"
