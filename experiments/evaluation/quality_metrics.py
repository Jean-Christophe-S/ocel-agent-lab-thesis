"""Offline checks on stored OCEL; format validity and importer retention are separate."""

import sqlite3
import warnings
from pathlib import Path

from app.validation.timestamps import parse_timestamp


def inspect_export(path: Path) -> dict:
    if not path.is_file():
        return {"stored_valid": False, "reason": "No export"}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        counts = {
            table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            for table in ("event", "object", "event_object", "object_object")
        }
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        timestamps = []
        for (mapped,) in connection.execute("SELECT ocel_type_map FROM event_map_type"):
            table = ("event_" + mapped).replace('"', '""')
            timestamps.extend(
                row[0] for row in connection.execute(f'SELECT ocel_time FROM "{table}"')
            )
        invalid_times = 0
        for value in timestamps:
            try:
                # SQLite TIMESTAMP permits a space between date and clock.
                # Preserve the timezone requirement; never assume UTC for naive data.
                parse_timestamp(str(value).replace(" ", "T", 1))
            except ValueError:
                invalid_times += 1
    import pm4py
    from pm4py.objects.ocel.validation import ocel20_rel_validation

    satisfied, unsatisfied = ocel20_rel_validation.apply(str(path))
    result = {
        "stored_valid": integrity == "ok"
        and not foreign_keys
        and not invalid_times
        and not unsatisfied
        and counts["event"] > 0
        and counts["object"] > 0,
        "counts": counts,
        "invalid_timestamps": invalid_times,
        "distinct_timestamps": len(set(timestamps)),
        "constraints_satisfied": len(satisfied),
        "constraints_unsatisfied": unsatisfied,
        "pm4py_version": pm4py.__version__,
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            log = pm4py.read_ocel2_sqlite(str(path))
        imported = {
            "event": len(log.events),
            "object": len(log.objects),
            "event_object": len(log.relations),
            "object_object": len(log.o2o),
        }
        result.update(import_counts=imported, lossless_import=imported == counts)
    except Exception as exc:
        result.update(lossless_import=False, import_error=str(exc)[:500])
    return result


def inspect_state(state, directory: Path) -> dict:
    issues = state.validation_report.all_issues if state.validation_report else []
    result = {
        "status": state.status,
        "failure_reason": state.failure_reason,
        "failed_or_paused_stage": state.current_step
        if state.status != "completed"
        else None,
        "blocking_codes": sorted({issue.code for issue in issues if issue.blocking}),
        "warning_codes": sorted({issue.code for issue in issues if not issue.blocking}),
        "human_reviewed": state.human_reviewed,
        "recovery_parent": state.recovery_parent_run_id,
        "total_tokens": state.total_tokens,
        "cost_usd": state.total_cost_usd,
        "repair_attempts": len(state.repair_history.attempts),
        "repair_successes": sum(
            attempt.success for attempt in state.repair_history.attempts
        ),
        "export": inspect_export(directory / "ocel" / "ocel2.sqlite"),
    }
    # Export naming is controlled by the product; prefer its persisted path.
    for name, value in state.output_paths.items():
        if name == "ocel2_sqlite":
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = directory / "ocel" / "ocel2.sqlite"
            if candidate.is_file():
                result["export"] = inspect_export(candidate)
    result["automatic_valid"] = (
        state.status == "completed"
        and result["export"]["stored_valid"]
        and not state.human_reviewed
    )
    return result
