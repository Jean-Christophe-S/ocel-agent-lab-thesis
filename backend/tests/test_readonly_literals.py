import pytest

from app.datasets.manager import DatasetManager, UnsafeQueryError


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 'time in seconds; preserve precision' AS value",
        "SELECT 'don''t split; here -- either' AS value; -- trailing comment",
        "SELECT 1 AS value /* ; this is a comment */",
    ],
)
def test_readonly_literals_are_not_mistaken_for_multiple_statements(sql):
    manager = DatasetManager()
    assert manager.execute_readonly_query("mock_order_to_cash", sql).rows
    assert manager.execute_readonly_query_all("mock_order_to_cash", sql).rows
    batches = []
    manager.stream_readonly_query("mock_order_to_cash", sql, batches.extend)
    assert batches


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DELETE FROM orders",
        "SELECT 'safe; literal'; SELECT 2",
        "SELECT 1;;",
        "SELECT 1; /* comment */ PRAGMA user_version=1",
    ],
)
def test_readonly_guard_still_blocks_multiple_statements(sql):
    with pytest.raises(UnsafeQueryError):
        DatasetManager().execute_readonly_query("mock_order_to_cash", sql)
