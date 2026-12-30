"""Formatting savings must not alter JSON values, contracts or audit traces."""

import json

import pytest
from pydantic import BaseModel, StrictInt

from app.agents.base import (
    COMPACT_JSON_INSTRUCTION,
    _compact_valid_json_whitespace,
)
from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta
from app.llm.providers import MockProvider


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            ' { "empty": [], "null": null, "flag": false } ',
            '{"empty":[],"null":null,"flag":false}',
        ),
        (
            ' { "id": 9007199254740993, "decimal": 0.12345678901234567890, '
            '"exponent": 1.2300e+120, "negative_zero": -0 } ',
            '{"id":9007199254740993,"decimal":0.12345678901234567890,'
            '"exponent":1.2300e+120,"negative_zero":-0}',
        ),
        (' { "duplicate": 1, "duplicate": 2 } ', '{"duplicate":1,"duplicate":2}'),
        (
            ' { "sql": "SELECT  \'a  b\'  FROM source", '
            '"escapes": "a\\t\\n\\"b\\\\c", "unicode": "\\u00e4" } ',
            '{"sql":"SELECT  \'a  b\'  FROM source",'
            '"escapes":"a\\t\\n\\"b\\\\c","unicode":"\\u00e4"}',
        ),
        (
            ' [ { "values": [ 0, false, null, "  " ] } ] ',
            '[{"values":[0,false,null,"  "]}]',
        ),
    ],
)
def test_retry_whitespace_compaction_preserves_every_json_token(source, expected):
    compact = _compact_valid_json_whitespace(source)
    assert compact == expected
    assert json.loads(compact) == json.loads(source)
    assert _compact_valid_json_whitespace(compact) == compact


@pytest.mark.parametrize(
    "source",
    [
        ' { "missing": } ',
        ' { "truncated": "  text ',
        ' { "bad escape": "\\q" } ',
        "not JSON  with spacing",
        '```json\n{ "wrapped": true }\n```',
        ' { "literal newline": "a\nb" } ',
    ],
)
def test_malformed_responses_are_preserved_verbatim_for_diagnosis(source):
    assert _compact_valid_json_whitespace(source) == source


def test_compact_repair_keeps_full_schema_all_errors_and_original_raw_trace():
    class Result(BaseModel):
        count: StrictInt
        expression: str

    expression = "json_extract(source.payload, '$.key') || '  preserved  '"
    invalid = json.dumps({"count": "invalid", "expression": expression}, indent=4)
    valid = json.dumps({"count": 2, "expression": expression})
    provider = MockProvider(response=[invalid, valid])
    agent = BlueprintAgent(provider, execution_mode="llm")
    payload = {"complete_evidence": ["source:all-fields"]}
    result = agent._request_structured_output(
        payload, Result, retry_on_parse_failure=True
    )

    assert result == Result(count=2, expression=expression)
    assert len(provider.requests) == 2
    initial, retry = provider.requests
    assert COMPACT_JSON_INSTRUCTION in initial.prompt
    assert COMPACT_JSON_INSTRUCTION in retry.prompt
    assert initial.system_prompt == retry.system_prompt == agent.prompt_template
    assert (
        initial.response_schema == retry.response_schema == Result.model_json_schema()
    )
    schema = retry.prompt.split("Required schema:\n", 1)[1].split(
        "\n\nPrevious response:\n", 1
    )[0]
    assert json.loads(schema) == Result.model_json_schema()
    assert "\n" not in schema
    previous = retry.prompt.split("Previous response:\n", 1)[1]
    assert json.loads(previous) == json.loads(invalid)
    assert expression in previous
    assert len(previous) < len(invalid)
    errors = retry.prompt.split("Validation errors:\n", 1)[1].split(
        "\n\nRequired schema:\n", 1
    )[0]
    assert "count" in json.loads(errors)[0]
    assert agent.last_trace.input_snapshot == payload
    assert agent.last_trace.raw_response["attempts"][0]["raw_response"] == invalid


def test_blueprint_contract_and_every_error_survive_compact_repair():
    agent = BlueprintAgent(MockProvider(), execution_mode="llm")
    errors = ["missing source expression\n  at additions.0", "invalid event reference"]
    prompt = agent._build_repair_prompt(BlueprintDelta, "{}", errors)
    encoded_errors = prompt.split("Validation errors:\n", 1)[1].split(
        "\n\nRequired schema:\n", 1
    )[0]
    assert json.loads(encoded_errors) == errors
    encoded_schema = prompt.split("Required schema:\n", 1)[1].split(
        "\n\nPrevious response:\n", 1
    )[0]
    from app.evidence.profiling import SUPPORTED_PROBES

    expected_schema = BlueprintDelta.model_json_schema()
    enum = expected_schema["$defs"]["EvidenceQuestionType"]["enum"]
    expected_schema["$defs"]["EvidenceQuestionType"]["enum"] = [
        value for value in enum if value in SUPPORTED_PROBES
    ]
    assert json.loads(encoded_schema) == expected_schema
    assert len(encoded_schema) < len(
        json.dumps(BlueprintDelta.model_json_schema(), indent=2)
    )
