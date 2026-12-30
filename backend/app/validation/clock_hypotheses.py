"""Bounded competing conversions, never declarations or automatic unit selection."""

import json
from decimal import Decimal, InvalidOperation

from app.validation.timestamps import normalize_timestamp

CLOCK_INTERPRETATION_GUIDANCE = """Numeric clock units need an explicit
interpretation, not necessarily an external declaration. A supplied declaration
remains authoritative. Otherwise,
consider competing encodings against actual inspected values and independent
source clues; names or magnitude alone do not identify a unit, origin or zone.
clock_hypotheses are alternative calculations, not evidence that an encoding is
correct. When concrete source context supports an uncertain interpretation, put
status=model_inferred, rationale, evidence_references, uncertainty and confidence
in time_contract.semantic_interpretation. Cite actual source columns/probes.
For inspected date plus numeric seconds-of-day, an event.calendar_composition
may carry those same annotation fields plus date_column, time_column,
date_format (%Y%m%d or %Y-%m-%d), time_unit=integer_seconds_since_midnight.
Use exactly ocel_calendar_clock(table.date_column, table.time_column, 'format')
with an iso8601 result contract. Cite both input columns and explain why seconds
rather than other units is defensible. Do not manufacture documentation. Unknown
source zones stay null; preserve_local policy alone permits marked calendar
coordinates. Full-row parse and row-accounting gates still apply. A successful
conversion does not prove the source meaning or cross-clock order. If competing
interpretations cannot be distinguished by source clues, keep that uncertainty.
For actual paired observations, document_flow supports join_key_columns on exactly
two inspected tables, with each join key included in columns and independent
payload fields. Request ROWS shape; key widths must match but payload widths may
differ. A bounded joined sample may have multiple counterparts and does not prove
identity, population coverage, a unit, timezone or order. Without join_key_columns
the legacy columns are equality keys only, not additional payload.
"""


def clock_hypothesis_context(schema, catalog=None):
    """Return small, deterministic alternatives for supplied timestamp candidates."""
    if catalog is None:
        from app.validation.schema_evidence import build_schema_evidence_catalog

        catalog = build_schema_evidence_catalog(schema)
    result = []
    for item in catalog.timestamp_evidence:
        values = []
        for value in item.sample_values:
            if value is None or isinstance(value, bool):
                continue
            try:
                number = Decimal(str(value))
            except InvalidOperation:
                continue
            if number.is_finite() and value not in values:
                values.append(value)
            if len(values) == 3:
                break
        if not values:
            continue
        result.append(
            {
                "source_column": f"{item.source_table}.{item.timestamp_column}",
                "evidence_reference": (
                    f"column:{item.source_table}.{item.timestamp_column}"
                ),
                "inspected_values": values,
                "competing_encodings": {
                    encoding: [
                        normalize_timestamp(v, json.dumps({"encoding": encoding}))
                        for v in values
                    ]
                    for encoding in (
                        "epoch_seconds",
                        "epoch_milliseconds",
                        "epoch_microseconds",
                    )
                },
                "meaning": (
                    "Calculations only; null means unrepresentable at microsecond "
                    "precision. No unit, epoch, timezone or ordering is established."
                ),
            }
        )
        if len(result) == 24:
            break
    return result
