"""Observed reference overlap supports scope, never an invented join or event."""

import json
import re


def observed_reference_edges(schema):
    """Require two exact inspected IDs, not shared names or family prefixes.

    Bounded JSON reference samples seed the graph; matching declared key IDs
    can extend it with one observed match. This proves observed overlap,
    not complete join coverage or
    business semantics. Actual extraction joins remain independently validated.
    """
    references, scalars, key_scalars = {}, {}, {}
    for table in schema.tables:
        refs, cells, keys = set(), set(), set()
        for profile in table.metadata.get("json_structure_profiles", []):
            refs.update(profile.get("reference_identity_samples", [])[:128])
        for row in table.sample_rows or []:
            for name, value in row.items():
                if any(
                    s in name.casefold()
                    for s in ("secret", "password", "token", "private_key")
                ):
                    continue
                if not isinstance(value, str) or len(value) > 16384:
                    continue
                cells.add(value)
                if name in table.primary_key:
                    keys.add(value)
                try:
                    refs.update(_reference_strings(json.loads(value)))
                except (ValueError, TypeError):
                    pass
        references[table.name] = {v for v in refs if _reference_shape(v)}
        scalars[table.name] = cells
        key_scalars[table.name] = keys
    edges, tables = [], sorted(references)
    for i, left in enumerate(tables):
        for right in tables[i + 1 :]:
            shared = (references[left] & (references[right] | scalars[right])) | (
                references[right] & scalars[left]
            )
            key_bridge = (references[left] & key_scalars[right]) | (
                references[right] & key_scalars[left]
            )
            if len(shared) >= 2 or key_bridge:
                edges.append(
                    {
                        "source_table": left,
                        "target_table": right,
                        "relation_basis": "observed_shared_references"
                        if len(shared) >= 2
                        else "observed_key_reference",
                        "observed_shared_id_count": len(shared),
                        "sample_ids": sorted(shared)[:4],
                        "complete_join_coverage": False,
                    }
                )
    return edges


def _reference_strings(value, depth=0):
    if depth > 4:
        return []
    if isinstance(value, list):
        result = [item for item in value[:100] if isinstance(item, str)]
        for item in value[:100]:
            if isinstance(item, dict):
                result.extend(_reference_strings(item, depth + 1))
        return result
    if isinstance(value, dict):
        result = []
        for key, item in list(value.items())[:64]:
            if not any(
                s in key.casefold()
                for s in ("secret", "password", "token", "private_key")
            ):
                result.extend(_reference_strings(item, depth + 1))
        return result
    return []


def _reference_shape(value):
    return (
        isinstance(value, str)
        and len(value) <= 256
        and bool(
            re.fullmatch(r"[A-Za-z][A-Za-z0-9._:/-]*[-:/_][0-9]+", value)
            or re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}", value)
        )
    )
