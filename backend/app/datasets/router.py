from fastapi import APIRouter, HTTPException, Query

from app.datasets.manager import (
    DatasetError,
    DatasetManager,
    DatasetNotFoundError,
    TableNotFoundError,
    UnsafeQueryError,
)
from app.datasets.models import (
    DatasetAvailability,
    DatasetMetadata,
    DatasetQueryRequest,
    DatasetSummary,
    QueryResult,
)
from app.domain.models import SchemaContext

router = APIRouter(prefix="/datasets", tags=["datasets"])
manager = DatasetManager()


@router.get("", response_model=list[DatasetSummary])
def list_datasets() -> list[DatasetSummary]:
    return manager.list_datasets()


@router.get("/{dataset_id}", response_model=DatasetMetadata)
def get_dataset(dataset_id: str) -> DatasetMetadata:
    try:
        return manager.describe_dataset(dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/availability", response_model=DatasetAvailability)
def get_dataset_availability(
    dataset_id: str,
    quick_check: bool = Query(default=False),
) -> DatasetAvailability:
    try:
        return manager.check_availability(dataset_id, quick_check=quick_check)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/schema", response_model=SchemaContext)
def get_dataset_schema(
    dataset_id: str,
    sample_limit: int = Query(default=5, ge=0, le=25),
) -> SchemaContext:
    try:
        return manager.inspect_schema(dataset_id, sample_limit=sample_limit)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/tables/{table_name}/sample")
def get_table_sample(
    dataset_id: str,
    table_name: str,
    limit: int = Query(default=5, ge=1, le=100),
) -> list[dict[str, object]]:
    try:
        return manager.sample_rows(dataset_id, table_name, limit=limit)
    except (DatasetNotFoundError, TableNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{dataset_id}/query", response_model=QueryResult)
def execute_query(dataset_id: str, request: DatasetQueryRequest) -> QueryResult:
    try:
        return manager.execute_readonly_query(
            dataset_id,
            request.sql,
            limit=request.limit,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except UnsafeQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
