from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.domain.models import JsonValue, TimeContract


class DeclaredCalendarComposition(BaseModel):
    """Source documentation, never an agent's inferred numeric-clock unit."""

    model_config = ConfigDict(extra="forbid")

    date_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    time_column: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    date_format: Literal["%Y%m%d", "%Y-%m-%d"]
    time_unit: Literal["integer_seconds_since_midnight"]
    source_reference: str = Field(min_length=1, max_length=1024)
    source_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_section: str = Field(min_length=1, max_length=1024)


class DatasetTableMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    columns: dict[str, str] = Field(default_factory=dict)
    time_contracts: dict[str, TimeContract] = Field(default_factory=dict)
    calendar_compositions: list[DeclaredCalendarComposition] = Field(
        default_factory=list
    )


class DatasetGroundTruthMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str | None = None
    status: str | None = None
    notes: str | None = None


class DatasetAvailability(BaseModel):
    available: bool
    reason: str | None = None
    expected_relative_path: str | None = None


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str | None = None
    description: str
    database: str
    source_type: Literal["sqlite"] = "sqlite"
    relative_source_path: str | None = None
    development_only: bool = True
    tags: list[str] = Field(default_factory=list)
    ground_truth: DatasetGroundTruthMetadata | None = None
    tables: dict[str, DatasetTableMetadata] = Field(default_factory=dict)
    availability: DatasetAvailability | None = None


class DatasetSummary(BaseModel):
    id: str
    name: str
    description: str
    source_type: Literal["sqlite"] = "sqlite"
    relative_source_path: str | None = None
    development_only: bool
    tags: list[str] = Field(default_factory=list)
    availability: DatasetAvailability


class DatasetQueryRequest(BaseModel):
    sql: str
    limit: int = Field(default=100, ge=1, le=500)


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[dict[str, JsonValue]]
    row_count: int
