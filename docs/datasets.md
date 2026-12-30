# Datasets

## Project examples

The two order-to-cash examples serve different purposes. Start with the four-order example to explore the application. Use the ten-order pilot to check the SQL compiler against known results.

| Dataset | Purpose |
| --- | --- |
| [`mock_order_to_cash`](../datasets/mock_order_to_cash/) | The [quick start](../README.md#quick-start) follows four orders across seven tables. The built-in process candidates and mappings let you run the workflow without an API key. |
| [`pilot_order_to_cash`](../datasets/pilot_order_to_cash/) | A [generator](../experiments/benchmarks/pilot_order_to_cash/generator.py) creates ten orders from a [fixed scenario](../experiments/benchmarks/pilot_order_to_cash/scenario.yaml) with partial deliveries and split payments. The compiler regression test compares query results with [reference facts](../experiments/benchmarks/pilot_order_to_cash/reference/facts/) derived independently from the source records. |

The [evaluation guide](evaluation.md#benchmark-databases) lists the external sources used in the thesis.

## Register a SQLite snapshot

Each entry in the [dataset registry](../datasets/) has its own directory and a `dataset.yaml` file describing the SQLite source.

Keep external databases outside the repository. For example, place a snapshot at `warehouse/source.sqlite` under a directory of your choice. In the project root, set the appropriate variable in `.env` to the **absolute path of the parent directory of `warehouse`**.

| How you run the backend | Variable | How the backend accesses the directory |
| --- | --- | --- |
| Docker Compose | `EXAMPLE_RELATIONAL_DATABASES_DIR` | Compose mounts it read-only at `/app/external-datasets`. |
| Directly on the host | `EXTERNAL_DATASETS_ROOT` | The backend resolves the relative path under this directory. |

Create `datasets/warehouse/dataset.yaml` in the project.

```yaml
id: warehouse
name: Warehouse
description: Stock movements and deliveries
database: source.sqlite
relative_source_path: warehouse/source.sqlite
```

The ID must match the directory name. Use lowercase letters, digits, hyphens or underscores, starting with a letter or digit. The [dataset manager](../backend/app/datasets/manager.py) accepts up to 64 characters. Use forward slashes in relative paths and avoid symbolic links. The filename must match `database`. If you omit `relative_source_path`, place the database next to `dataset.yaml`.

Restart the backend after changing the environment. With Compose, run `docker compose up -d` again to apply the new mount. Check the source before starting a model run.

```sh
curl "http://127.0.0.1:8000/datasets/warehouse/availability?quick_check=true"
curl "http://127.0.0.1:8000/datasets/warehouse/schema?sample_limit=2"
```

The first request checks that SQLite can open the file read-only, finds at least one user table and runs `PRAGMA quick_check`. Look for `"available": true`. A Git LFS pointer must be replaced with the actual SQLite file before the check succeeds. The second returns the schema with up to two sample rows per table. Neither request invokes a language model.

For an unfamiliar schema, [configure a model](../README.md#use-a-language-model) for Agents 1 and 3. The built-in blueprints assume the structure of the order-to-cash example. Review which source data you may send to a model provider, including sample values and any documents you supply.

A registration can also include [table and column descriptions and time conventions](../backend/app/datasets/models.py). For a single run, pass an [assignment and optional supporting documents](../backend/app/domain/extraction_input.py) in the `extraction_input_context` field of `POST /workflow/jobs`.

[Back to the project overview](../README.md)
