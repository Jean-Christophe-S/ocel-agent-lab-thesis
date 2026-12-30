import sqlite3

import pytest

from app.datasets.manager import DatasetManager, _identifier_name_compatibility
from app.validation.schema_evidence import build_schema_evidence_catalog


@pytest.mark.parametrize("renamed", [False, True])
def test_direct_undeclared_link_inside_existing_component(tmp_path, renamed):
    folder = tmp_path / "case"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: case\nname: Case\ndescription: Test\ndatabase: source.sqlite\n"
    )
    parent, child = ("a", "b") if renamed else ("executions", "products")
    key = "execution_uuid"
    with sqlite3.connect(folder / "source.sqlite") as c:
        c.executescript(f"""
        create table context(context_id text primary key);
        create table {parent}({key} text primary key,
                             context_id text references context(context_id));
        create table {child}(product_id text primary key,
                             source_execution_uuid text,
                             context_id text references context(context_id));
        insert into context values ('group');
        insert into {parent} values ('run-a','group'),('run-b','group');
        insert into {child} values ('p1','run-a','group'),('p2','run-b','group');
        """)
    manager = DatasetManager(tmp_path)
    schema = manager.inspect_schema_discovery("case")
    relation = next(
        r
        for r in schema.inferred_relations
        if r.source_table == child
        and r.source_columns == ["source_execution_uuid"]
        and r.target_table == parent
    )
    assert relation.value_inclusion_ratio == 1
    assert relation.target_unique and relation.automatic_path_eligible
    assert any(
        p.path_length == 1
        for p in build_schema_evidence_catalog(schema).paths_between(child, parent)
    )


def test_generic_id_name_is_not_semantic_evidence():
    assert _identifier_name_compatibility("a", "id", "b", "id") == 0


def test_large_inventory_count_does_not_make_null_rate_negative(tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: case\nname: Case\ndescription: Test\ndatabase: source.sqlite\n"
    )
    with sqlite3.connect(folder / "source.sqlite") as c:
        c.executescript(
            "create table targets(target_id text primary key); "
            "create table links(id integer, target_id text);"
        )
        c.executemany(
            "insert into targets values (?)", [(str(i),) for i in range(1100)]
        )
        c.executemany(
            "insert into links values (?,?)", [(i, str(i)) for i in range(1100)]
        )
    schema = DatasetManager(tmp_path).inspect_schema_discovery("case")
    assert schema.get_table("links").row_count is None
    relation = next(
        r
        for r in schema.inferred_relations
        if r.source_table == "links" and r.target_table == "targets"
    )
    assert relation.source_null_rate == 0
    assert relation.matching_distinct_values == 1100


def test_existing_foreign_key_is_not_duplicated_as_inferred_inverse():
    from app.validation.schema_evidence import build_schema_evidence_catalog

    schema = DatasetManager().inspect_schema("pilot_order_to_cash")
    paths = build_schema_evidence_catalog(schema).paths_between("payments", "customers")
    assert len(paths) == 1
    assert paths[0].inferred_step_count == 0
