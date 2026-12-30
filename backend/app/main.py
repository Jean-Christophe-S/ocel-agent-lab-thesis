from fastapi import FastAPI

from app.config import load_environment
from app.datasets.router import router as datasets_router
from app.llm.router import router as llm_router
from app.workflow.router import router as workflow_router

load_environment()

app = FastAPI(title="OCEL Agent Lab API")
app.include_router(datasets_router)
app.include_router(llm_router)
app.include_router(workflow_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
