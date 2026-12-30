# OCEL Agent Lab

OCEL Agent Lab extracts [object-centric event logs (OCEL 2.0)](docs/outputs.md) from relational databases stored in SQLite. An analyst can follow a payment back to the invoice it settles, the order it belongs to and the customer who paid it. These links let the analyst examine the same process from the perspective of each object.

Language models propose candidate processes and describe how to extract the selected process in an **extraction blueprint**. Analysts can inspect which records represent events, where the timestamps come from and how the events relate to objects. A deterministic compiler translates the validated mappings into read-only SQL. The workflow saves the blueprint alongside the generated queries and their results.

## Master's Thesis

This repository accompanies my master's thesis at the
Process and Data Science (PADS) group at RWTH Aachen University.

*Design and Evaluation of LLM-Based Multi-Agent Workflows for Automated Object-Centric Event Log Extraction* — Jean-Christophe Schmitt

The PDF will be linked here once the thesis has been graded and published.

<!-- [Read the thesis (PDF)](LINK) -->

## Case study logs

The two [OCEL 2.0 files](case-studies/README.md) are ready to inspect in a process mining tool. The [OpenF1 log](case-studies/openf1/ocel2.sqlite) connects race events to drivers and laps in the 2025 Abu Dhabi Grand Prix. The [Chicago Councilmatic log](case-studies/chicago-councilmatic/ocel2.sqlite) is a diagnostic partial export of legislative actions and votes. Download the files using GitHub's **Download raw file** button or open them from a local checkout.

## Quick start

The built-in example runs locally without a provider account. With Docker Compose installed and the Docker engine running, start both services from the repository root. For a setup without Docker, follow the [development instructions](#development-setup).

```sh
docker compose up --build
```

Open the [dashboard](http://127.0.0.1:5174/) and select **Workflow Runs**. The [API documentation](http://127.0.0.1:8000/docs) lists the available endpoints.

### Extract the first log without an API key

1. Choose **Mock Order-to-Cash**. Keep Agent 1 in **Mock** mode and Agent 3 in **Deterministic** mode. Leave the repair settings at their defaults.
2. Enable **Manual process selection** and click **Start run**. Compare the proposed processes, select **Order-to-Cash** and click **Continue workflow**.
3. When the run reaches `completed`, use **Download run artifacts** in the run list. Extract the archive and open `ocel/ocel2.sqlite` in an OCEL 2.0 reader or a SQLite viewer.

The built-in example uses predefined mappings for four orders. The resulting SQLite log contains **21 events and 27 objects**. [Follow payment 4000 through the export](docs/outputs.md#follow-a-payment) to check how a single source row relates to several objects.

The backend also writes the files to `outputs/runs/<run_id>/` on the host. To stop the application, run `docker compose down` from the repository root.

### Run the same example through the API

The API example selects the highest-confidence candidate automatically. With the backend running, use either command below. The response includes `run_id` and `status`.

**Bash**

```sh
curl -X POST 'http://127.0.0.1:8000/workflow/runs?include_artifacts=false' \
  -H 'Content-Type: application/json' \
  -d '{"dataset_id":"mock_order_to_cash","agent_1_mode":"mock","agent_3_mode":"deterministic","manual_process_selection":false}'
```

**PowerShell**

```powershell
$body = @{
    dataset_id = "mock_order_to_cash"
    agent_1_mode = "mock"
    agent_3_mode = "deterministic"
    manual_process_selection = $false
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/workflow/runs?include_artifacts=false" -ContentType "application/json" -Body $body |
    Select-Object run_id, status
```

## Use a language model

For a new source, [register the SQLite database](docs/datasets.md) and copy [`.env.example`](.env.example) to `.env` at the repository root. Set `OPENROUTER_API_KEY` for OpenRouter or `XAI_API_KEY` for xAI. Keep credentials out of version control. Restart the backend after editing the file. With Compose, run `docker compose up -d` to apply the change.

In **Settings**, enable external LLM use for the browser session. In **Workflow Runs**, select **LLM** for the roles you want to run with a model and choose the provider and model for each. Check the repair options as well. Candidate repair and hybrid blueprint repair can make additional model calls.

Model requests may include schema details, sample values and supplied documentation. Review the data you are permitted to share before enabling an external provider. The [thesis experiments](docs/evaluation.md) used a separate configuration from the [application defaults](configs/default.yaml).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Workflow](docs/workflow.md) | How the system selects a process, builds a blueprint and compiles SQL. Includes links to the prompts. |
| [Datasets](docs/datasets.md) | The two order-to-cash examples and how to register your own SQLite database. |
| [Validation and repair](docs/validation-and-repair.md) | What the workflow checks and how to continue a paused or interrupted run. |
| [Outputs](docs/outputs.md) | How to inspect a run and trace an event back to its source. |
| [Evaluation](docs/evaluation.md) | External data sources, the comparison with Codex and how to score a saved export. |

The [prompt index](prompts/README.md) links each template to the stage that uses it. The [experiment tools](experiments/README.md) include a local pilot and the offline scoring procedure.

## Development setup

The backend uses Python and FastAPI. The frontend uses React, TypeScript and Vite. The following setup uses Python 3.12 and Node.js 22. Start both terminals in the repository root.

**Backend.** Create a virtual environment and activate it. In PowerShell, use `.\backend\.venv\Scripts\Activate.ps1` in place of the `source` command.

```sh
python -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install -e "./backend[dev]"
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Frontend.** In the second terminal, start the development server.

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5174
```

Check [backend health](http://127.0.0.1:8000/health) if the dashboard cannot connect. The expected response is `{"status":"ok"}`.

For the backend test suite, install the evaluation dependencies with `python -m pip install -e "./backend[dev,benchmark]"` from the repository root in the active environment. Then run `python -m pytest` and `python -m ruff check .` from `backend/`. In `frontend/`, run `npm test`, `npm run lint` and `npm run build` to check the client.

## Licensing

The original source code and accompanying software documentation are available under the [MIT License](LICENSE). Third-party dependencies retain their own licenses. The optional benchmark tools use [PM4Py 2.7.22](https://pypi.org/project/pm4py/2.7.22/), which is licensed under AGPL-3.0.

The datasets have separate terms.

| Dataset | License or rights notice |
| --- | --- |
| OpenF1, 2025 Abu Dhabi Grand Prix | [CC BY-NC-SA 4.0](case-studies/openf1/LICENSE.md) for the author's contributions. Rights in the underlying race data remain with their holders. |
| Chicago Councilmatic | [Source and rights notice](case-studies/chicago-councilmatic/NOTICE.md). No additional license is granted for the source records. |
| Mock Order-to-Cash and Order-to-Cash pilot, including reference data | [CC BY 4.0](datasets/LICENSE.md#synthetic-test-data) for the author's contributions. |
| Venue Operations | [CC BY-NC 4.0](datasets/LICENSE.md#venue-operations) for the author's contributions. |
| Order Management | [CC BY 4.0 with attribution to the original authors](datasets/order_management_ocel_style/README.md). |

## Contact

For questions about my thesis, you can reach me on [LinkedIn](https://www.linkedin.com/in/jean-christophe-schmitt/).

To report a bug or ask a question about OCEL Agent Lab, [open an issue](https://github.com/Jean-Christophe-S/ocel-agent-lab-thesis/issues/new).
