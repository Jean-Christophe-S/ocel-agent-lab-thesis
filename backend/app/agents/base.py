import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import REPO_ROOT
from app.costs import estimate_cost_from_usage
from app.domain.models import (
    AgentStepTrace,
    JsonValue,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.llm.types import LLMProvider, LLMProviderError, LLMRequest, LLMResponse

DEFAULT_PROMPT_ROOT = REPO_ROOT / "prompts"
COMPACT_JSON_INSTRUCTION = (
    "Use compact JSON without indentation or optional whitespace outside strings. "
    "Preserve all fields, values and string contents; do not summarize or truncate."
)
StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


def _inference_response_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Advertise executable probes while keeping legacy artifact models readable."""
    schema = response_model.model_json_schema()
    question_type = schema.get("$defs", {}).get("EvidenceQuestionType")
    if question_type is not None:
        from app.evidence.profiling import SUPPORTED_PROBES

        question_type["enum"] = [
            value for value in question_type["enum"] if value in SUPPORTED_PROBES
        ]
    return schema


class AgentExecutionError(Exception):
    """Raised when an agent cannot produce a valid workflow artifact."""


class StructuredOutputValidationError(ValueError):
    """Report all artifact conflicts with controller-owned correction context."""

    def __init__(
        self,
        validation_errors: list[str],
        *,
        correction_context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__("\n".join(validation_errors))
        self.validation_errors = validation_errors
        self.correction_context = correction_context


class PromptLoader:
    """Loads versioned markdown prompt templates from the repository."""

    def __init__(self, prompt_root: Path | str = DEFAULT_PROMPT_ROOT) -> None:
        self.prompt_root = Path(prompt_root)

    def path_for(self, prompt_file: str) -> Path:
        return self.prompt_root / prompt_file

    def load(self, prompt_file: str) -> str:
        prompt_path = self.path_for(prompt_file)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Agent prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()


class BaseAgent:
    """Shared prompt, parsing, and trace handling for workflow agents."""

    agent_name: str = "base_agent"
    prompt_file: str
    step_name: str | None = None

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_loader: PromptLoader | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.prompt_loader = prompt_loader or PromptLoader()
        self.prompt_template_path = self.prompt_loader.path_for(self.prompt_file)
        self.prompt_template = self.prompt_loader.load(self.prompt_file)
        self.last_trace: AgentStepTrace | None = None

    def _request_structured_output(
        self,
        input_payload: dict[str, Any],
        response_model: type[StructuredModel],
        retry_on_parse_failure: bool = False,
        validate_output: Callable[[StructuredModel], object] | None = None,
        evidence_validation_context: tuple[
            SchemaContext, SchemaEvidenceCatalog | None
        ] | None = None,
    ) -> StructuredModel | None:
        """Call an LLM once, optionally retry JSON repair, and trace the result."""
        input_snapshot = _jsonable(input_payload)
        prompt = self._build_prompt(input_payload, response_model)
        rendered_prompt = self._render_prompt_snapshot(prompt)
        request = LLMRequest(
            prompt=prompt,
            system_prompt=self.prompt_template,
            response_format={"type": "json_object"},
            response_schema=_inference_response_schema(response_model),
        )

        started_at = datetime.now(UTC)
        started = perf_counter()
        attempts: list[dict[str, JsonValue]] = []
        validation_errors: list[str] = []

        def parse_and_validate(content):
            parsed, errors = self._parse_structured_response(content, response_model)
            if parsed is not None:
                try:
                    from app.evidence.models import validate_inference_evidence_needs

                    validate_inference_evidence_needs(
                        getattr(parsed, "evidence_needs", None) or [],
                        schema=(
                            evidence_validation_context[0]
                            if evidence_validation_context is not None
                            else input_payload.get("schema_context")
                        ),
                        catalog=(
                            evidence_validation_context[1]
                            if evidence_validation_context is not None
                            else input_payload.get("schema_evidence_catalog")
                        ),
                    )
                    if validate_output is not None:
                        validate_output(parsed)
                except StructuredOutputValidationError as exc:
                    return None, exc.validation_errors, exc.correction_context
                except ValueError as exc:
                    return None, [str(exc)], None
            return parsed, errors, None

        try:
            response = self.llm_provider.generate(request)
            parsed, errors, correction_context = parse_and_validate(response.content)
            validation_errors.extend(errors)
            attempts.append(_attempt_payload("initial", response, errors))

            if parsed is None and retry_on_parse_failure:
                # Structured agents can recover from formatting mistakes without
                # rerunning the workflow; failed attempts remain visible in the trace.
                from app.domain.extraction_input import extraction_input_payload

                schema_context = input_payload.get("schema_context")
                source_context = (
                    extraction_input_payload(schema_context)
                    if schema_context is not None
                    else {}
                )
                supplied_context = extraction_input_payload({"metadata": input_payload})
                if (
                    source_context
                    and supplied_context
                    and (source_context != supplied_context)
                ):
                    raise ValueError("Conflicting extraction input contexts")
                source_context = source_context or supplied_context
                if source_context:
                    correction_context = {
                        **(correction_context or {}),
                        **source_context,
                    }
                retry_prompt = self._build_repair_prompt(
                    response_model=response_model,
                    previous_response=response.content,
                    validation_errors=errors,
                    correction_context=correction_context,
                )
                rendered_prompt = (
                    f"{rendered_prompt}\n\n"
                    f"Repair prompt after invalid JSON:\n{retry_prompt}"
                )
                retry_request = LLMRequest(
                    prompt=retry_prompt,
                    system_prompt=self.prompt_template,
                    response_format={"type": "json_object"},
                    response_schema=_inference_response_schema(response_model),
                )
                retry_response = self.llm_provider.generate(retry_request)
                retry_parsed, retry_errors, _ = parse_and_validate(
                    retry_response.content
                )
                if retry_errors:
                    validation_errors.extend(retry_errors)
                attempts.append(
                    _attempt_payload("repair", retry_response, retry_errors)
                )
                parsed = retry_parsed

        except Exception as exc:
            finished_at = datetime.now(UTC)
            provider_error = _provider_error_payload(exc)
            self.last_trace = self._build_trace(
                started_at=started_at,
                finished_at=finished_at,
                duration_ms=_duration_ms(started),
                rendered_prompt=rendered_prompt,
                input_snapshot=input_snapshot,
                raw_response=_raw_response_from_attempts(attempts),
                parsed_output=None,
                execution_mode="llm",
                output_source="llm_response",
                parsing_skipped=False,
                llm_call_attempted=True,
                parsing_success=False,
                fallback_used=False,
                validation_errors=validation_errors,
                token_usage=_token_usage_from_attempts(attempts),
                response_metadata=_response_metadata_from_attempts(attempts),
                error_message=_error_message(exc),
                provider_error=provider_error,
                provider_attempt_count=(
                    _provider_attempt_count_from_attempts(attempts) + exc.attempt_count
                    if isinstance(exc, LLMProviderError)
                    else _provider_attempt_count_from_attempts(attempts)
                ),
            )
            raise

        finished_at = datetime.now(UTC)
        self.last_trace = self._build_trace(
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=_duration_ms(started),
            rendered_prompt=rendered_prompt,
            input_snapshot=input_snapshot,
            raw_response=_raw_response_from_attempts(attempts),
            parsed_output=_jsonable(parsed) if parsed is not None else None,
            execution_mode="llm",
            output_source="llm_response",
            parsing_skipped=False,
            llm_call_attempted=True,
            parsing_success=parsed is not None,
            fallback_used=False,
            validation_errors=validation_errors,
            token_usage=_token_usage_from_attempts(attempts),
            response_metadata=_response_metadata_from_attempts(attempts),
            error_message=None,
            provider_error=None,
            provider_attempt_count=_provider_attempt_count_from_attempts(attempts),
        )
        return parsed

    def structured_prompt_utf8_upper_bound(
        self,
        input_payload: dict[str, Any],
        response_model: type[BaseModel],
    ) -> int:
        """Return a conservative local bound for evidence prompt accounting."""
        prompt = self._build_prompt(input_payload, response_model)
        return len((self.prompt_template + prompt).encode("utf-8"))

    def _record_final_output(
        self,
        output: BaseModel,
        fallback_used: bool = False,
    ) -> None:
        """Attach the final parsed artifact to the latest LLM trace."""
        if self.last_trace is not None:
            self.last_trace.parsed_output = _jsonable(output)
            if fallback_used:
                self.last_trace.execution_mode = "fallback"
                self.last_trace.output_source = "fallback_generator"
                self.last_trace.fallback_used = True

    def _record_generated_output(
        self,
        input_payload: dict[str, Any],
        output: BaseModel,
        execution_mode: str,
        output_source: str,
    ) -> None:
        """Trace mock/deterministic artifacts without pretending an LLM parsed them."""
        now = datetime.now(UTC)
        output_json = _jsonable(output)
        self.last_trace = self._build_trace(
            started_at=now,
            finished_at=now,
            duration_ms=0.0,
            rendered_prompt="",
            input_snapshot=_jsonable(input_payload),
            raw_response=output_json,
            parsed_output=output_json,
            execution_mode=execution_mode,
            output_source=output_source,
            parsing_skipped=True,
            llm_call_attempted=False,
            parsing_success=None,
            fallback_used=False,
            validation_errors=[],
            token_usage=None,
            response_metadata=None,
            error_message=None,
            provider_error=None,
            provider_attempt_count=0,
        )

    def _build_prompt(
        self,
        input_payload: dict[str, Any],
        response_model: type[BaseModel],
    ) -> str:
        from app.agents.context import (
            focused_patch_payload,
            intern_prompt_context,
            pack_prompt_records,
            scoped_payload,
        )

        prompt_payload = focused_patch_payload(
            _prompt_jsonable(scoped_payload(input_payload, self.agent_name)),
            self.agent_name,
        )
        payload_json = json.dumps(
            intern_prompt_context(pack_prompt_records(prompt_payload)),
            separators=(",", ":"),
            sort_keys=True,
        )
        schema_json = json.dumps(
            _inference_response_schema(response_model), separators=(",", ":")
        )
        return (
            f"Agent: {self.agent_name}\n\n"
            "Return a JSON object that validates against the response schema.\n\n"
            f"{COMPACT_JSON_INSTRUCTION}\n\n"
            f"Response schema:\n{schema_json}\n\n"
            f"Input artifact JSON:\n{payload_json}"
        )

    def _build_repair_prompt(
        self,
        response_model: type[BaseModel],
        previous_response: str,
        validation_errors: list[str],
        correction_context: dict[str, Any] | None = None,
    ) -> str:
        schema_json = json.dumps(
            _inference_response_schema(response_model), separators=(",", ":")
        )
        errors_json = json.dumps(validation_errors, separators=(",", ":"))
        compact_response = _compact_valid_json_whitespace(previous_response)
        context_section = ""
        if correction_context:
            from app.agents.context import intern_prompt_context, pack_prompt_records

            context_json = json.dumps(
                intern_prompt_context(pack_prompt_records(correction_context)),
                separators=(",", ":"),
                sort_keys=True,
            )
            context_section = f"Correction context JSON:\n{context_json}\n\n"
        return (
            "The previous response failed JSON schema or artifact validation. "
            "Return only corrected JSON. Do not include Markdown, "
            "comments, explanations, or code fences.\n\n"
            f"{COMPACT_JSON_INSTRUCTION}\n\n"
            f"{context_section}"
            f"Validation errors:\n{errors_json}\n\n"
            f"Required schema:\n{schema_json}\n\n"
            f"Previous response:\n{compact_response}"
        )

    def _render_prompt_snapshot(self, prompt: str) -> str:
        return (
            f"Prompt template path: {self.prompt_template_path.as_posix()}\n\n"
            "System prompt:\n"
            f"{self.prompt_template}\n\n"
            "User prompt:\n"
            f"{prompt}"
        )

    def _parse_structured_response(
        self,
        content: str,
        response_model: type[StructuredModel],
    ) -> tuple[StructuredModel | None, list[str]]:
        normalized = _strip_json_fence(content)
        try:
            return response_model.model_validate_json(normalized), []
        except ValidationError as exc:
            return None, [str(exc)]
        except ValueError as exc:
            return None, [str(exc)]

    def _build_trace(
        self,
        *,
        started_at: datetime,
        finished_at: datetime,
        duration_ms: float,
        rendered_prompt: str,
        input_snapshot: dict[str, JsonValue],
        raw_response: JsonValue,
        parsed_output: JsonValue,
        execution_mode: str,
        output_source: str,
        parsing_skipped: bool,
        llm_call_attempted: bool,
        parsing_success: bool | None,
        fallback_used: bool,
        validation_errors: list[str],
        token_usage: dict[str, JsonValue] | None,
        response_metadata: dict[str, JsonValue] | None,
        error_message: str | None,
        provider_error: dict[str, JsonValue] | None,
        provider_attempt_count: int,
    ) -> AgentStepTrace:
        fallback_estimate = estimate_cost_from_usage(token_usage)
        response_cost = response_metadata.get("cost_usd") if response_metadata else None
        cost_usd = (
            float(response_cost)
            if isinstance(response_cost, int | float)
            else fallback_estimate
        )
        cost_source = (
            str(response_metadata.get("cost_source"))
            if response_metadata and response_metadata.get("cost_source")
            else ("estimated" if fallback_estimate is not None else "unavailable")
        )
        return AgentStepTrace(
            step_name=self.step_name or self.agent_name,
            agent_name=self.agent_name,
            provider=_provider_name(self.llm_provider),
            model=_provider_model(self.llm_provider),
            requested_model=_metadata_string(response_metadata, "requested_model"),
            actual_model=_metadata_string(response_metadata, "actual_model"),
            model_provider=_metadata_string(response_metadata, "model_provider"),
            upstream_provider=_metadata_string(response_metadata, "upstream_provider"),
            provider_response_id=_metadata_string(response_metadata, "response_id"),
            temperature=_provider_temperature(self.llm_provider),
            max_tokens=_provider_max_tokens(self.llm_provider),
            prompt_template_path=self.prompt_template_path.as_posix(),
            rendered_prompt=rendered_prompt,
            input_snapshot=input_snapshot,
            raw_response=raw_response,
            parsed_output=parsed_output,
            execution_mode=execution_mode,
            output_source=output_source,
            parsing_skipped=parsing_skipped,
            llm_call_attempted=llm_call_attempted,
            parsing_success=parsing_success,
            fallback_used=fallback_used,
            validation_errors=validation_errors,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            token_usage=token_usage,
            cost_usd=cost_usd,
            cost_source=cost_source,
            pricing_snapshot=(
                response_metadata.get("pricing_snapshot")
                if response_metadata
                and isinstance(response_metadata.get("pricing_snapshot"), dict)
                else None
            ),
            estimated_cost=cost_usd,
            estimated_cost_usd=cost_usd,
            estimated_cost_cents=(cost_usd * 100 if cost_usd is not None else None),
            error_message=error_message,
            provider_error=provider_error,
            provider_attempt_count=provider_attempt_count,
        )


def _provider_error_payload(exc: Exception) -> dict[str, JsonValue] | None:
    if isinstance(exc, LLMProviderError):
        return _jsonable(exc.to_dict())
    return None


def _error_message(exc: Exception) -> str:
    if isinstance(exc, LLMProviderError):
        return exc.user_message
    return str(exc)


def _prompt_jsonable(value: Any) -> Any:
    """Send the complete relation graph without repeating derived path walks.

    Dense schemas can have thousands of enumerated paths sharing the same edges.
    The full catalog remains in trace snapshots and deterministic validation;
    the model receives every directed edge, cardinality and timestamp evidence.
    """
    if isinstance(value, SchemaEvidenceCatalog):
        snapshot = value.model_dump(mode="json")
        snapshot["inferred_relations"] = [
            {
                key: item[key]
                for key in (
                    "evidence_id",
                    "source_table",
                    "source_columns",
                    "target_table",
                    "target_columns",
                    "relationship",
                    "confidence",
                    "automatic_path_eligible",
                    "value_inclusion_ratio",
                    "target_unique",
                    "composite_key_compatible",
                    "potential_fan_out_risk",
                )
                if key in item
            }
            for item in snapshot["inferred_relations"]
        ]
        for item in snapshot["cardinalities"]:
            item.pop("rationale", None)
        if len(snapshot["path_candidates"]) > 100:
            indices = {
                item["evidence_id"]: index + 1
                for index, item in enumerate(snapshot["cardinalities"])
            }
            # Retain every path ID: named joins must cite these IDs during
            # validation. Store walks as references instead of repeating edges.
            if any(
                step["cardinality_evidence_id"] not in indices
                for path in snapshot["path_candidates"]
                for step in path["steps"]
            ):
                return snapshot
            snapshot["path_candidates"] = [
                {
                    "evidence_id": path["evidence_id"],
                    "cardinality_walk": [
                        indices[step["cardinality_evidence_id"]]
                        * (1 if step["direction"] == "forward" else -1)
                        for step in path["steps"]
                    ],
                    "automatic_repair_eligible": path["automatic_repair_eligible"],
                    "ambiguous": path["ambiguous"],
                    "potential_fan_out_risk": path["potential_fan_out_risk"],
                }
                for path in snapshot["path_candidates"]
            ]
            snapshot["path_candidates_prompt_note"] = (
                "Every path evidence_id is retained in a compact representation. "
                "cardinality_walk contains signed ONE-BASED indices into the "
                "cardinalities array: positive traverses source to target, "
                "negative traverses target to source. Construct each join from "
                "that entry's ordered source_columns and target_columns. "
                "The full foreign_key_edges graph is also retained. Cite the "
                "path evidence_id as path_candidate_id; never invent IDs. "
                "Full paths remain in saved catalogs and deterministic validation."
            )
        return snapshot
    if isinstance(value, dict):
        return {key: _prompt_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_prompt_jsonable(item) for item in value]
    return _jsonable(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def _compact_valid_json_whitespace(content: str) -> str:
    """Compact a retry's valid JSON without reserializing any JSON tokens.

    Preserve malformed responses verbatim so their syntax errors remain visible.
    Reserializing parsed JSON could round numbers or discard duplicate keys;
    only whitespace outside complete string literals is removed here instead.
    Raw provider responses in the trace are never changed.
    """
    try:
        json.loads(content)
    except (ValueError, RecursionError):
        return content
    return re.sub(
        r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+',
        lambda match: match[0] if match[0].startswith('"') else "",
        content,
    )


def _strip_json_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _duration_ms(started: float) -> float:
    return max((perf_counter() - started) * 1000, 0.0)


def _provider_name(provider: LLMProvider) -> str:
    value = getattr(provider, "provider_name", None)
    if isinstance(value, str) and value:
        return value
    name = provider.__class__.__name__
    return name.removesuffix("Provider").lower() or "unknown"


def _provider_model(provider: LLMProvider) -> str:
    value = getattr(provider, "model", None)
    if isinstance(value, str) and value:
        return value
    config = getattr(provider, "config", None)
    model = getattr(config, "default_model", None)
    if isinstance(model, str) and model:
        return model
    return "unknown"


def _provider_temperature(provider: LLMProvider) -> float | None:
    value = getattr(provider, "temperature", None)
    return value if isinstance(value, int | float) else None


def _provider_max_tokens(provider: LLMProvider) -> int | None:
    value = getattr(provider, "max_tokens", None)
    return value if isinstance(value, int) else None


def _attempt_payload(
    phase: str,
    response: LLMResponse,
    validation_errors: list[str],
) -> dict[str, JsonValue]:
    return {
        "phase": phase,
        "raw_response": _raw_response_payload(response),
        "validation_errors": validation_errors,
        "token_usage": _extract_token_usage(response),
        "response_metadata": _response_metadata(response),
        "provider_attempt_count": response.provider_attempt_count,
    }


def _provider_attempt_count_from_attempts(
    attempts: list[dict[str, JsonValue]],
) -> int:
    return sum(
        value
        for attempt in attempts
        if isinstance((value := attempt.get("provider_attempt_count")), int)
    )


def _raw_response_from_attempts(attempts: list[dict[str, JsonValue]]) -> JsonValue:
    if not attempts:
        return None
    if len(attempts) == 1:
        return attempts[0]["raw_response"]
    return {"attempts": attempts}


def _token_usage_from_attempts(
    attempts: list[dict[str, JsonValue]],
) -> dict[str, JsonValue] | None:
    usage_items = [attempt.get("token_usage") for attempt in attempts]
    usage_items = [usage for usage in usage_items if isinstance(usage, dict)]
    if not usage_items:
        return None
    if len(usage_items) == 1:
        return usage_items[0]
    return {"attempts": usage_items}


def _response_metadata(response: LLMResponse) -> dict[str, JsonValue]:
    return {
        "requested_model": response.requested_model,
        "actual_model": response.actual_model,
        "model_provider": response.model_provider,
        "upstream_provider": response.upstream_provider,
        "response_id": response.response_id,
        "cost_usd": response.cost_usd,
        "cost_source": response.cost_source,
        "pricing_snapshot": response.pricing_snapshot,
        "response_timestamp": (
            response.response_timestamp.isoformat()
            if response.response_timestamp is not None
            else None
        ),
    }


def _response_metadata_from_attempts(
    attempts: list[dict[str, JsonValue]],
) -> dict[str, JsonValue] | None:
    metadata_items = [
        item
        for attempt in attempts
        if isinstance((item := attempt.get("response_metadata")), dict)
    ]
    if not metadata_items:
        return None
    latest = dict(metadata_items[-1])
    costs = [
        float(value)
        for item in metadata_items
        if isinstance((value := item.get("cost_usd")), int | float)
    ]
    latest["cost_usd"] = sum(costs) if costs else None
    sources = {
        value
        for item in metadata_items
        if isinstance((value := item.get("cost_source")), str)
    }
    if "estimated" in sources:
        latest["cost_source"] = "estimated"
    elif "actual" in sources:
        latest["cost_source"] = "actual"
    else:
        latest["cost_source"] = "unavailable"
    snapshots = [
        value
        for item in metadata_items
        if isinstance((value := item.get("pricing_snapshot")), dict)
    ]
    if len(snapshots) > 1:
        latest["pricing_snapshot"] = {"attempts": snapshots}
    return latest


def _metadata_string(
    metadata: dict[str, JsonValue] | None,
    key: str,
) -> str | None:
    if metadata is None:
        return None
    value = metadata.get(key)
    return value if isinstance(value, str) and value else None


def _raw_response_payload(response: LLMResponse) -> JsonValue:
    if response.raw_response is not None:
        return _jsonable(response.raw_response)
    return response.content


def _extract_token_usage(response: LLMResponse) -> dict[str, JsonValue] | None:
    raw_response = response.raw_response
    if isinstance(raw_response, dict) and isinstance(raw_response.get("usage"), dict):
        return _jsonable(raw_response["usage"])
    return None
