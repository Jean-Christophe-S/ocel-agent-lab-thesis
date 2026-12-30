"""Discover candidate representations; never silently declare business semantics."""

import json
import re
import sqlite3

from app.validation.activity_granularity import discriminator_role_hint
from app.validation.json_references import describe_json


def annotate_complex_sources(connection, schema):
    """Reuse the caller's progress deadline; samples and output have fixed caps."""
    for table in schema.tables:
        if table.metadata.get("occupancy") == "empty":
            continue
        profiles = []
        discriminators = []
        names = {c.name for c in table.columns}
        for column in table.columns[:64]:
            name = column.name
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                continue
            if any(
                x in name.lower()
                for x in ("secret", "password", "token", "private_key")
            ):
                continue
            samples = [r.get(name) for r in table.sample_rows or []]
            role_hint = discriminator_role_hint(name)
            if role_hint:
                try:
                    quoted_table = '"' + table.name.replace('"', '""') + '"'
                    values = sorted(
                        {
                            str(r[0])
                            for r in _spread_sample(connection, quoted_table, name)
                            if r[0] is not None
                        }
                    )
                    discriminators.append(
                        {
                            "column": name,
                            "role_hint": role_hint,
                            "evidence_id": f"column:{table.name}.{name}",
                            "sample_values": values[:32],
                            "complete": False,
                        }
                    )
                except sqlite3.Error:
                    pass
            if "json" in name.lower() or any(
                isinstance(v, str) and v.lstrip().startswith(("[", "{"))
                for v in samples
            ):
                try:
                    quoted_table = '"' + table.name.replace('"', '""') + '"'
                    rows = _spread_sample(connection, quoted_table, name)
                    profile = describe_json([r[0] for r in rows])
                    profile["reference_identity_samples"] = _reference_identity_samples(
                        [r[0] for r in rows]
                    )
                    profile.update(column=name, evidence_id=f"json:{table.name}:{name}")
                    profiles.append(profile)
                except sqlite3.Error:
                    profiles.append(
                        {"column": name, "status": "budget_exhausted_or_query_failed"}
                    )
                    break
        table.metadata["json_structure_profiles"] = profiles
        table.metadata["activity_discriminator_profiles"] = discriminators
        pairs = []
        for name in sorted(names):
            if name.endswith(("_day", "_date")):
                stem = name.rsplit("_", 1)[0]
                for suffix in ("_clock", "_time", "_seconds"):
                    if stem + suffix in names:
                        pairs.append(
                            {
                                "date_column": name,
                                "time_column": stem + suffix,
                                "status": "requires_format_and_timezone_verification",
                            }
                        )
        table.metadata["composite_time_candidates"] = pairs


def _reference_identity_samples(values):
    """Retain bounded exact IDs for overlap hypotheses, without another query."""
    identities = set()

    def visit(value, depth=0):
        if depth > 4 or len(identities) >= 128:
            return
        if isinstance(value, list):
            for item in value[:100]:
                if (
                    isinstance(item, str)
                    and len(item) <= 256
                    and re.fullmatch(r"(.+?[-:/_])[0-9]+", item)
                ):
                    identities.add(item)
                elif isinstance(item, dict):
                    visit(item, depth + 1)
                if len(identities) >= 128:
                    break
        elif isinstance(value, dict):
            for key, item in list(value.items())[:64]:
                if not any(
                    marker in key.lower()
                    for marker in ("password", "secret", "token", "private_key")
                ):
                    visit(item, depth + 1)

    for value in values[:100]:
        if isinstance(value, str) and len(value) <= 16384:
            try:
                visit(json.loads(value))
            except (TypeError, ValueError):
                pass
    return sorted(identities)


def _spread_sample(connection, table, column):
    """Sample up to 32 cells across rowid ranges; sparse ranges may overlap.

    This is not a uniform sample or proof of complete family discovery. WITHOUT
    ROWID tables fall back to a bounded prefix. All work shares the SQL deadline.
    """
    try:
        lower = connection.execute(
            f"SELECT rowid FROM {table} ORDER BY rowid LIMIT 1"
        ).fetchone()
        upper = connection.execute(
            f"SELECT rowid FROM {table} ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if not lower or not isinstance(lower[0], int) or not isinstance(upper[0], int):
            raise ValueError("No integer rowid")
        rows, seen = [], set()
        for i in range(8):
            start = lower[0] + (upper[0] - lower[0]) * i // 7
            for row in connection.execute(
                f'SELECT rowid, substr("{column}", 1, 16385) FROM {table} '
                "WHERE rowid >= ? ORDER BY rowid LIMIT 4",
                (start,),
            ):
                if row[0] not in seen:
                    rows.append((row[1],))
                    seen.add(row[0])
        return rows
    except (sqlite3.OperationalError, ValueError):
        return connection.execute(
            f'SELECT substr("{column}", 1, 16385) FROM {table} LIMIT 32'
        ).fetchall()
