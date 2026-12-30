# OCEL Agent Lab backend

The FastAPI application in [app/main.py](app/main.py) serves the dataset registry and coordinates extraction runs. Use the [development setup](../README.md#development-setup) to run it locally. The running service exposes its [OpenAPI documentation](http://127.0.0.1:8000/docs) on port 8000.

The [workflow guide](../docs/workflow.md) traces a payment from its source row to an event. The [validation guide](../docs/validation-and-repair.md) explains what happens when the mapping fails a check. See [outputs](../docs/outputs.md) for the corresponding SQL and run artifacts.

Run the backend checks from this directory after installing the development and benchmark dependencies.

```sh
python -m ruff check .
python -m pytest
```

The tests use local fixtures and simulated provider responses. They require no API keys.
