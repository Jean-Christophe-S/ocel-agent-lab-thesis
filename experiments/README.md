# Experiment tools

Start with the [evaluation guide](../docs/evaluation.md) for the benchmark data and the command to score an existing OCEL. The [study protocol](protocols/thesis_evaluation_plan_20261015.yaml) summarizes the executed configurations, including the amendments for subscription runs and time limits. It retains the assignment and documentation policy read by the extraction tools.

## Check the development pilot

Run the following commands at the repository root with the backend environment active. Choose a fresh output directory for each run.

```sh
python -m pip install -e "./backend[dev,benchmark]"
python -m experiments.benchmarks.pilot_order_to_cash.harness smoke --protocol-version 3.0-rc1 --output-root outputs/experiments/pilot-check
```

The check compiles the reference blueprint, executes the queries on the [ten-order database](../datasets/pilot_order_to_cash/) and validates the results. It then tests the scorer by comparing the independently constructed reference OCEL with the [reference facts](benchmarks/pilot_order_to_cash/reference/facts/). Both steps run without a model or API key.

The [pilot specification](benchmarks/pilot_order_to_cash/pilot_order_to_cash_spec.md) is a versioned input to the checksum manifest. The pilot plans describe development tests and do not count toward the benchmark attempts.

## Reproduce the input checks

With the [external database snapshot](../docs/evaluation.md#benchmark-databases) in a sibling directory, run this command from a Git checkout.

```sh
python -m experiments.freeze_thesis_evaluation --external-root ../example-relational-databases --output outputs/experiments/input-check
```

The command verifies source and reference file hashes and records the database context and implementation hashes for the current checkout. It starts no extraction. The output contains sample rows and stays local.

The [baseline recorder](subscription_baseline.py) prepares the source and prompt for each direct run. The [pipeline adapter](subscription_pipeline.py) relays individual model requests to a separate Codex session through a file-based mailbox. Both depend on an external coordinator to run the model sessions. The offline checks above work independently of that coordinator.
