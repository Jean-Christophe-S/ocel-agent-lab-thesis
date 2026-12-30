import json
from collections import Counter
from typing import Any

from app.domain.models import JsonValue
from app.evidence.models import (
    EvidenceQuestionType,
    RawProbeResult,
    StatisticalEvidenceSummary,
)
from app.evidence.signatures import stable_signature
from app.validation.json_references import describe_json


class DeterministicProbeSummarizer:
    VERSION = "1.2"

    def summarize(self, raw: RawProbeResult) -> StatisticalEvidenceSummary:
        builders = {
            EvidenceQuestionType.NULL_DISTRIBUTION: self._column_statistics,
            EvidenceQuestionType.DISTINCT_COUNT: self._column_statistics,
            EvidenceQuestionType.VALUE_DISTRIBUTION: self._frequency,
            EvidenceQuestionType.TOP_VALUES: self._frequency,
            EvidenceQuestionType.RARE_VALUES: self._frequency,
            EvidenceQuestionType.TIMESTAMP_PROFILE: self._timestamp,
            EvidenceQuestionType.JSON_PROFILE: self._json,
            EvidenceQuestionType.VALUE_COOCCURRENCE: self._json_pair,
            EvidenceQuestionType.CANDIDATE_KEY: self._candidate_key,
            EvidenceQuestionType.DUPLICATES: self._duplicates,
            EvidenceQuestionType.DUPLICATE_EVIDENCE: self._duplicates,
            EvidenceQuestionType.RELATION_COVERAGE: self._relation_coverage,
            EvidenceQuestionType.SOURCE_OVERLAP: self._relation_coverage,
            EvidenceQuestionType.ORPHANS: self._orphans,
            EvidenceQuestionType.JOIN_CARDINALITY: self._join_cardinality,
            EvidenceQuestionType.FAN_OUT: self._join_cardinality,
            EvidenceQuestionType.DOCUMENT_FLOW: self._document_flow,
            EvidenceQuestionType.REPRESENTATIVE_VALUES: self._bounded_rows,
            EvidenceQuestionType.VALUE_DIVERSE_SAMPLE: self._bounded_rows,
        }
        builder = builders.get(raw.probe_type, self._bounded_rows)
        metrics = builder(raw)
        payload = {
            "evidence_id": raw.evidence_id,
            "result_digest": raw.result_digest,
            "method": raw.probe_type.value,
            "method_version": self.VERSION,
            "metrics": metrics,
        }
        return StatisticalEvidenceSummary(
            summary_id=f"summary-{stable_signature(payload).removeprefix('sha256:')[:24]}",
            evidence_id=raw.evidence_id,
            raw_result_digest=raw.result_digest,
            method=f"deterministic-{raw.probe_type.value}",
            method_version=self.VERSION,
            metrics=metrics,
            sample_digest=raw.result_digest,
        )

    def _column_statistics(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        row = raw.rows[0] if raw.rows else {}
        total = _integer(row.get("total_rows"))
        non_null = _integer(row.get("non_null_rows"))
        return {
            "total_rows": total,
            "non_null_rows": non_null,
            "null_rows": max(0, total - non_null),
            "null_rate": ((total - non_null) / total if total else None),
            "distinct_values": _integer(row.get("distinct_values")),
            "minimum": row.get("minimum"),
            "maximum": row.get("maximum"),
        }

    def _frequency(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        # columns records source dimensions, not SQL result aliases. Single-column
        # frequency probes return their dimension as "value" regardless of its name.
        joint_columns = list(dict.fromkeys(raw.columns))
        joint = len(joint_columns) > 1
        frequencies = [
            {
                "value": (
                    {column: row.get(column) for column in joint_columns}
                    if joint
                    else row.get("value")
                ),
                "frequency": _integer(row.get("frequency")),
            }
            for row in raw.rows
        ]
        result = {
            "values_returned": len(frequencies),
            "frequency_sum_in_bounded_result": sum(
                _integer(item["frequency"]) for item in frequencies
            ),
            "frequencies": frequencies,
            "truncated": raw.truncated,
        }
        if joint:
            result.update(
                joint_columns=joint_columns, null_policy="complete_cases_only"
            )
        return result

    def _timestamp(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        distributions = [
            {
                "storage_class": row.get("storage_class"),
                "frequency": _integer(row.get("frequency")),
                "minimum": row.get("minimum"),
                "maximum": row.get("maximum"),
            }
            for row in raw.rows
        ]
        return {
            "storage_classes": distributions,
            "non_null_rows_in_profile": sum(
                _integer(item["frequency"]) for item in distributions
            ),
            "truncated": raw.truncated,
        }

    def _json(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        if raw.reference_focus is not None:
            from app.evidence.focused_reference import focused_json_metrics

            return focused_json_metrics(raw)
        top_level_types: Counter[str] = Counter()
        key_weights: Counter[str] = Counter()
        schema_versions: Counter[str] = Counter()
        valid_weight = 0
        invalid_weight = 0
        maximum_payload_bytes = 0
        for row in raw.rows:
            frequency = _integer(row.get("frequency"))
            value = row.get("json_value")
            if not isinstance(value, str):
                invalid_weight += frequency
                continue
            maximum_payload_bytes = max(
                maximum_payload_bytes,
                len(value.encode("utf-8")),
            )
            try:
                payload: Any = json.loads(value)
            except (TypeError, ValueError):
                invalid_weight += frequency
                continue
            valid_weight += frequency
            kind = _json_kind(payload)
            top_level_types[kind] += frequency
            if isinstance(payload, dict):
                for key in sorted(payload):
                    key_weights[str(key)] += frequency
                for version_key in ("schema_version", "schemaVersion", "version"):
                    if version_key in payload:
                        schema_versions[str(payload[version_key])] += frequency
        return {
            "valid_json_weight": valid_weight,
            "invalid_json_weight": invalid_weight,
            "top_level_type_weights": dict(sorted(top_level_types.items())),
            "top_level_key_weights": dict(sorted(key_weights.items())),
            "schema_version_weights": dict(sorted(schema_versions.items())),
            "maximum_sampled_payload_bytes": maximum_payload_bytes,
            "values_returned": len(raw.rows),
            "truncated": raw.truncated,
            "structure": describe_json(
                [row.get("json_value") for row in raw.rows],
                frequencies=[_integer(row.get("frequency")) for row in raw.rows],
            ),
        }

    def _duplicates(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        counts = [_integer(row.get("duplicate_count")) for row in raw.rows]
        return {
            "duplicate_groups_returned": len(counts),
            "duplicate_rows_in_returned_groups": sum(counts),
            "duplicate_excess_rows_in_returned_groups": sum(
                max(0, count - 1) for count in counts
            ),
            "maximum_returned_group_size": max(counts, default=0),
            "truncated": raw.truncated,
        }

    def _candidate_key(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        row = raw.rows[0] if raw.rows else {}
        if "total_rows" not in row:
            # Historical raw results only checked non-null duplicates. Never
            # fabricate a nullness or full-table claim when re-reading them.
            return {**self._duplicates(raw), "key_nullness_checked": False}
        total = _integer(row.get("total_rows"))
        present = _integer(row.get("non_null_key_rows"))
        groups = _integer(row.get("duplicate_groups_total"))
        return {
            "key_nullness_checked": True,
            "total_rows": total,
            "non_null_key_rows": present,
            "null_key_rows": total - present,
            "duplicate_groups_total": groups,
            "duplicate_excess_rows_total": _integer(
                row.get("duplicate_excess_rows_total")
            ),
            "non_empty_unique_non_null_key": (
                total > 0 and total == present and groups == 0
            ),
            "truncated": raw.truncated,
            "interpretation": (
                "Key statistics only; not proof of business identity "
                "or event equivalence."
            ),
        }

    def _json_pair(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        from app.evidence.json_pair_profile import json_pair_metrics

        return json_pair_metrics(raw)

    def _relation_coverage(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        row = raw.rows[0] if raw.rows else {}
        source = _integer(row.get("source_non_null_rows"))
        matched = _integer(row.get("matched_source_rows"))
        return {
            "source_non_null_rows": source,
            "matched_source_rows": matched,
            "orphan_source_rows": max(0, source - matched),
            "value_inclusion_ratio": (matched / source if source else None),
        }

    def _orphans(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        return {
            "orphan_keys_returned": raw.rows_returned,
            "result_digest": raw.result_digest,
            "truncated": raw.truncated,
        }

    def _join_cardinality(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        matches = [_integer(row.get("target_rows")) for row in raw.rows]
        return {
            "target_key_groups_returned": len(matches),
            "maximum_target_rows_per_key": max(matches, default=0),
            "target_keys_with_fan_out_risk": sum(value > 1 for value in matches),
            "mean_target_rows_per_key_in_bounded_result": (
                sum(matches) / len(matches) if matches else None
            ),
            "truncated": raw.truncated,
        }

    def _document_flow(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        metrics = self._bounded_rows(raw)
        # Legacy key-only document_flow keeps its original result shape.
        if 'AS "source_value_1_' not in raw.normalized_query:
            return metrics
        metrics.update(
            sample_only=True,
            full_population_inspected=False,
            query_limit_may_omit_rows=True,
            identity_or_cardinality_proven=False,
            interpretation=(
                "Bounded source context joined on the explicitly requested "
                "ordered equality keys. Duplicate keys may yield many-to-many "
                "row pairs. This sample does not establish full inclusion, "
                "occurrence identity, a relationship, clock units, timezone "
                "or event ordering; truncated=false is not a completeness claim."
            ),
        )
        return metrics

    def _bounded_rows(self, raw: RawProbeResult) -> dict[str, JsonValue]:
        return {
            "rows_returned": raw.rows_returned,
            "columns_returned": len(raw.columns),
            "result_digest": raw.result_digest,
            "truncated": raw.truncated,
        }


def _integer(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def _json_kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)):
        return "number"
    return "unknown"
