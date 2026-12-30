"""One source-scoped registry for controller-acquired, auditable probe evidence.

Registration establishes that a probe was acquired, not that a business mapping
is correct. LLM citations and checkpoint ID lists cannot register evidence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from app.evidence.models import (
    EvidenceProbeExecution,
    EvidenceRequest,
    RawProbeResult,
    StatisticalEvidenceSummary,
)
from app.evidence.signatures import evidence_request_signature, stable_signature

if TYPE_CHECKING:
    from app.domain.models import SchemaContext
    from app.evidence.service import EvidenceProbeOutcome

REGISTRY_KEY = "trusted_probe_registry"
SOURCE_KEY = "trusted_probe_source"
_SIGNATURE_FIELDS = (
    "dataset_id",
    "dataset_hash",
    "policy_version",
    "probe_version",
    "probe_type",
    "tables",
    "columns",
    "parameters",
)


def bind_probe_source(
    schema: SchemaContext, dataset_id: str, dataset_hash: str
) -> None:
    """Bind an inspected schema to workflow-owned source provenance."""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", dataset_hash):
        raise ValueError("Probe registry requires a source SHA-256.")
    if schema.metadata.get("dataset_id", dataset_id) != dataset_id:
        raise ValueError("Probe registry belongs to a different dataset.")
    binding = {"dataset_id": dataset_id, "dataset_hash": dataset_hash}
    if schema.metadata.get(SOURCE_KEY, binding) != binding:
        raise ValueError("Probe registry source changed; inspect the source again.")
    schema.metadata[SOURCE_KEY] = binding


def _schema_signature(schema: SchemaContext) -> str:
    # Mutable profiles, samples and registry entries are deliberately excluded.
    return stable_signature(
        [
            {"table": t.name, "columns": sorted(c.name for c in t.columns)}
            for t in sorted(schema.tables, key=lambda item: item.name)
        ]
    )


def register_probe_outcome(
    schema: SchemaContext,
    request: EvidenceRequest,
    outcome: EvidenceProbeOutcome,
) -> None:
    """Register only a successful, internally consistent source probe outcome."""
    bind_probe_source(schema, request.dataset_id, request.dataset_hash)
    signature = evidence_request_signature(request)
    evidence_id = "evidence-" + signature.removeprefix("sha256:")[:24]
    execution, summary, raw = outcome.execution, outcome.summary, outcome.raw_result
    summary_signature = stable_signature(
        {
            "evidence_id": evidence_id,
            "result_digest": summary.raw_result_digest,
            "method": request.probe_type.value,
            "method_version": summary.method_version,
            "metrics": summary.metrics,
        }
    )
    if (
        execution.status not in {"completed", "cache_hit"}
        or execution.error_code is not None
        or execution.request_id != request.request_id
        or execution.request_signature != signature
        or execution.evidence_id != evidence_id
        or summary.evidence_id != evidence_id
        or execution.summary_id != summary.summary_id
        or summary.summary_id
        != "summary-" + summary_signature.removeprefix("sha256:")[:24]
        or summary.method != f"deterministic-{request.probe_type.value}"
    ):
        raise ValueError(
            "Probe evidence identity or successful execution is unverified."
        )
    if raw is not None and (
        raw.dataset_hash != request.dataset_hash
        or raw.request_signature != signature
        or raw.evidence_id != evidence_id
        or raw.result_digest != summary.raw_result_digest
        or raw.result_digest != stable_signature(raw.rows)
    ):
        raise ValueError("Probe result does not match its source or summary digest.")
    for table in request.tables:
        if table not in schema.table_names or not set(
            request.columns.get(table, [])
        ) <= set(schema.column_names(table)):
            raise ValueError("Probe evidence scope is not part of this schema.")
    payload = request.model_dump(mode="json")
    request_scope = {key: payload[key] for key in _SIGNATURE_FIELDS}
    if request.join_key_columns is not None:
        request_scope["join_key_columns"] = payload["join_key_columns"]
    entry = {
        "evidence_id": evidence_id,
        "request_signature": signature,
        "request_scope": request_scope,
        "schema_signature": _schema_signature(schema),
        "summary_id": summary.summary_id,
        "result_digest": summary.raw_result_digest,
        "run_id": request.run_id,
    }
    entries = schema.metadata.setdefault(REGISTRY_KEY, {})
    if not isinstance(entries, dict):
        raise ValueError("Probe registry is malformed.")
    entries[evidence_id] = entry
    from app.evidence.focused_reference import merge_focused_reference_summary
    from app.evidence.json_pair_profile import merge_pair_summary

    merge_focused_reference_summary(schema, request, summary)
    merge_pair_summary(schema, request, summary)


def trusted_probe_ids(
    schema: SchemaContext,
    *,
    source_table: str | None = None,
    source_column: str | None = None,
) -> set[str]:
    """Return acquired IDs; optional scope prevents unrelated-column citations."""
    binding = schema.metadata.get(SOURCE_KEY)
    entries = schema.metadata.get(REGISTRY_KEY, {})
    if not isinstance(binding, dict) or not isinstance(entries, dict):
        return set()
    if schema.metadata.get("dataset_id", binding.get("dataset_id")) != binding.get(
        "dataset_id"
    ):
        return set()
    schema_signature = _schema_signature(schema)
    accepted = set()
    for evidence_id, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        scope = entry.get("request_scope")
        if not isinstance(scope, dict) or set(scope) not in (
            set(_SIGNATURE_FIELDS),
            {*_SIGNATURE_FIELDS, "join_key_columns"},
        ):
            continue
        if "join_key_columns" in scope:
            from app.evidence.models import (
                EvidenceResultShape,
                _validate_document_flow_join_keys,
            )

            if not isinstance(scope["join_key_columns"], dict):
                continue
            try:
                _validate_document_flow_join_keys(
                    scope["probe_type"],
                    scope["tables"],
                    scope["columns"],
                    scope["join_key_columns"],
                    EvidenceResultShape.ROWS,
                )
                if any(
                    table not in schema.table_names
                    or not set(scope["columns"][table])
                    <= set(schema.column_names(table))
                    for table in scope["tables"]
                ):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
        signature = stable_signature(scope)
        if (
            scope.get("dataset_id") != binding.get("dataset_id")
            or scope.get("dataset_hash") != binding.get("dataset_hash")
            or entry.get("schema_signature") != schema_signature
            or entry.get("request_signature") != signature
            or entry.get("evidence_id") != evidence_id
            or evidence_id != "evidence-" + signature.removeprefix("sha256:")[:24]
        ):
            continue
        tables, columns = scope.get("tables"), scope.get("columns")
        if not isinstance(tables, list) or not isinstance(columns, dict):
            continue
        if source_table is not None and source_table not in tables:
            continue
        if source_column is not None and source_column not in columns.get(
            source_table, []
        ):
            continue
        accepted.add(evidence_id)
    return accepted


def available_evidence_ids(schema, catalog=None) -> set[str]:
    """Shared set for schema IDs and controller-acquired runtime citations."""
    from app.validation.schema_evidence import build_schema_evidence_catalog

    current = build_schema_evidence_catalog(schema)
    return {
        *current.available_evidence_ids,
        *(catalog.available_evidence_ids if catalog is not None else set()),
        *(
            f"column:{table.name}.{column.name}"
            for table in schema.tables
            for column in table.columns
        ),
        *trusted_probe_ids(schema),
    }


def validate_activity_abstraction_citations(schema, blueprint) -> None:
    """Abstraction must cite acquired/column evidence for its discriminators."""
    from app.validation.activity_granularity import (
        _abstraction_columns,
        _lookup_representation,
    )

    for event in blueprint.event_mappings:
        abstraction = getattr(event, "activity_abstraction", None)
        if abstraction is None:
            continue
        if event.source_table not in schema.table_names:
            raise ValueError("Activity abstraction references an unknown source table.")
        resolved = _abstraction_columns(
            schema.get_table(event.source_table), abstraction
        )
        if any(column is None for column in resolved.values()):
            raise ValueError(
                "Activity abstraction references an unknown discriminator."
            )
        columns = set(resolved.values())
        allowed = {f"column:{event.source_table}.{column}" for column in columns}
        for column in columns:
            allowed.update(
                trusted_probe_ids(
                    schema,
                    source_table=event.source_table,
                    source_column=column,
                )
            )
            # A source-backed injective lookup can cite its exact label column,
            # key cardinality and direct path. Unrelated catalog IDs are not
            # discriminator evidence merely because they exist in the schema.
            if getattr(event, "activity_expression", None):
                representation = _lookup_representation(schema, event, column)
                if representation is not None:
                    allowed.update(representation["evidence_references"])
        if not set(abstraction.evidence_references) <= allowed:
            raise ValueError(
                "Activity abstraction cites unavailable discriminator evidence."
            )


def _linked_directories(run_directory: Path, dataset_id: str, dataset_hash: str):
    """Only the current run and its hash-matching, linked ancestors are eligible."""
    directory = run_directory.resolve()
    root = directory.parent
    seen = set()
    for _ in range(3):  # Two supported recovery generations, plus current run.
        if directory in seen or directory.parent != root:
            break
        seen.add(directory)
        yield directory
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            break
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            break
        parent_id = metadata.get("recovery_parent_run_id")
        if parent_id is None and (directory / "recovery.json").is_file():
            try:
                recovery = json.loads(
                    (directory / "recovery.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                break
            if recovery.get("source_sha256") != dataset_hash:
                break
            parent_id = recovery.get("parent_run_id")
        if not isinstance(parent_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", parent_id
        ):
            break
        parent = (root / parent_id).resolve()
        if parent.parent != root or parent in seen:
            break
        try:
            parent_metadata = json.loads(
                (parent / "metadata.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            break
        if (
            parent_metadata.get("run_id") != parent_id
            or parent_metadata.get("dataset_id") != dataset_id
            or (parent_metadata.get("dataset_provenance") or {}).get("sha256")
            != dataset_hash
        ):
            break
        directory = parent


def completed_probe_outcomes(
    run_directory: Path,
    *,
    schema: SchemaContext,
    dataset_id: str,
    dataset_hash: str,
    include_linked_parents: bool = True,
    register: bool = False,
    rebuild: bool = False,
) -> list[tuple[EvidenceRequest, EvidenceProbeOutcome]]:
    """Rehydrate verified saved probes, including old runs without a registry.

    Missing/rejected/forged artifacts are never promoted to acquired evidence.
    This reads saved source evidence only; it does not query or reinterpret data.
    ``rebuild=True`` atomically replaces the acquired registry with only these
    verified outcomes, dropping stale persisted entries at a resumed-worker boundary.
    """
    from app.evidence.service import EvidenceProbeOutcome

    if rebuild and not register:
        raise ValueError("Rebuilding a probe registry requires register=True.")
    bind_probe_source(schema, dataset_id, dataset_hash)
    registration_schema = (
        schema.model_copy(update={"metadata": {**schema.metadata, REGISTRY_KEY: {}}})
        if rebuild
        else schema
    )
    directories = (
        _linked_directories(run_directory, dataset_id, dataset_hash)
        if include_linked_parents
        else [run_directory.resolve()]
    )
    results, seen = [], set()
    for directory in directories:
        probes = directory / "evidence" / "probes"
        if not probes.is_dir() or not probes.resolve().is_relative_to(directory):
            continue
        for folder in sorted(probes.iterdir())[:512]:
            if not folder.is_dir() or folder.resolve().parent != probes.resolve():
                continue
            try:

                def read(name, model, artifact_folder=folder):
                    path = artifact_folder / name
                    if not path.is_file():
                        return None
                    if (
                        path.resolve().parent != artifact_folder.resolve()
                        or path.stat().st_size > 16_777_216
                    ):
                        raise ValueError("Invalid probe artifact path or size.")
                    return model.from_json_file(path)

                request = read("request.json", EvidenceRequest)
                summary = read("summary.json", StatisticalEvidenceSummary)
                executions = [
                    read("execution.json", EvidenceProbeExecution),
                    read("cache_reuse.json", EvidenceProbeExecution),
                ]
                # A new request ID can reuse an earlier request signature. The
                # cache record then belongs to the current request while the
                # original execution file still names the earlier request ID.
                # Prefer the latest matching record, including failures: do not
                # fall back to an older success to conceal a later failed gate.
                execution = max(
                    (
                        item
                        for item in executions
                        if item is not None
                        and request is not None
                        and item.request_id == request.request_id
                    ),
                    key=lambda item: (item.completed_at, item.started_at),
                    default=None,
                )
                raw = read("raw_result.json", RawProbeResult)
                if (
                    request is None
                    or summary is None
                    or execution is None
                    or request.run_id != directory.name
                    or request.dataset_id != dataset_id
                    or request.dataset_hash != dataset_hash
                ):
                    continue
                outcome = EvidenceProbeOutcome(execution, summary, raw)
                # Validate with a temporary registry so reads cannot silently mutate
                # the live schema unless the caller explicitly requested registration.
                target = (
                    registration_schema
                    if register
                    else schema.model_copy(
                        update={
                            "metadata": {
                                **schema.metadata,
                                REGISTRY_KEY: {},
                            },
                        }
                    )
                )
                register_probe_outcome(target, request, outcome)
                if summary.evidence_id not in seen:
                    results.append((request, outcome))
                    seen.add(summary.evidence_id)
            except (OSError, ValueError, TypeError, KeyError):
                continue
    if rebuild:
        schema.metadata[REGISTRY_KEY] = registration_schema.metadata[REGISTRY_KEY]
        # Focused summaries enrich table profiles using copy-on-write. Publish
        # those verified observations alongside the rebuilt acquired-ID registry.
        schema.tables = registration_schema.tables
    return results
