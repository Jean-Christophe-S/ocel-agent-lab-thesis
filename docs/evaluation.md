# Evaluation

Chapter 7 of the thesis compares OCEL Agent Lab with direct extraction by OpenAI Codex. Both approaches received byte-identical copies of each SQLite database and the task of extracting events and objects across the entire database. The reference OCEL entered the analysis only after extraction.

## Benchmark databases

The benchmarks come from Alessandro Berti’s [Example Relational Databases](https://github.com/fit-alessandro-berti/example-relational-databases/tree/37ffed9de34f19930c5949794c895241edf2f3a6). To use the same snapshot, [configure the external dataset directory](datasets.md#register-a-sqlite-snapshot) to point to the root of the linked checkout. The registry expects `forgeflow/source.sqlite`, `trialversion/source.sqlite` and `procurechange/source.sqlite`. The scorer uses the corresponding `ground_truth.ocel2.sqlite` files offline.

The benchmark excluded the additional documentation available to ordinary application runs. For example, the standard ForgeFlow registration describes how to combine a posting date with seconds since midnight. The agents had to infer this relationship from the database.

## Experimental setup

Codex received only the source database and the [direct extraction prompt](../experiments/protocols/codex_benchmark_prompt_v2.txt), which left the extraction strategy open. OCEL Agent Lab supplied its model roles with schema metadata, profiles and up to three sample rows per table. Agents 1 and 3 could request further observations through the controller.

For the benchmark, the experiment runner selected the candidate covering the most distinct relevant tables, breaking ties by confidence and then by candidate order. In the application’s [automatic mode](workflow.md), confidence alone determines the initial choice. The [experiment tools](../experiments/README.md) include a local pilot to check compilation and scoring independently of the models.

Each database had three direct Codex attempts and three pipeline attempts. Direct Codex used GPT-6.1 Sol (`gpt-6.1-sol`). The pipeline used Sol twice through fresh Codex agents and Claude Opus 5.5 (`anthropic/claude-opus-5.5`) once through OpenRouter. All groups used medium reasoning effort. The [pipeline configuration](../configs/thesis-evaluation.yaml) records the Opus settings and repair budgets. The [Sol protocol](../experiments/protocols/subscription_campaign_20261022.yaml) describes how the experiment runner passed each model request to a fresh Codex agent. The web application exposes xAI and OpenRouter. It does not offer this experiment adapter as a provider.

Both pipeline configurations enabled enhanced profiling, adaptive evidence collection and SQL preview. The repair budgets allowed one candidate repair, up to three blueprint repairs and up to two repairs after SQL execution. The [application defaults](../configs/default.yaml) instead run the small demonstration without external model calls.

## Study configurations and outputs

Each checkpoint continuation has its own run ID and links back to the original attempt. The [time amendment](../experiments/protocols/subscription_time_goal_amendment_20261022.yaml) treats 30 minutes as a target for the second Sol pipeline attempt on ProcureChange. The other Sol benchmark attempts used a 30-minute limit. A diagnostic partial export preserves results from an unfinished run and is recorded separately.

For the executed configurations, see the [study protocol](../experiments/protocols/thesis_evaluation_plan_20261015.yaml). This release packages the application after development. Some continuations used revised validators. The release also preserves the distinction between newly requested source observations and decisions based on saved evidence when the controller updates the Agent 3 budget. Use the protocol to interpret the original experiments.

The two [case study logs](../case-studies/README.md) come from independent extraction runs on public records. They have no benchmark reference scores.

## What the scorer measures

The [export checks](../experiments/evaluation/quality_metrics.py) apply to both approaches. The checks require nonempty event and object tables, SQLite integrity and valid foreign keys. PM4Py 2.7.22 checks 24 OCEL relational constraints and imports the file. Each event timestamp must include a UTC offset or `Z`.

The [offline scorer](../experiments/evaluation/ocel_scoring.py) reads the stored SQLite files because PM4Py can drop objects without event links. It compares each export against the full reference, including facts outside the selected scope.

- **Identity and type.** Events match by source table, record key and normalized time. Objects match by a complete key in the dataset's global namespace or by source table and key. Activities and object types are aligned separately, one to one. Ambiguous assignments receive no credit.
- **Relationships.** Primary F1 scores count event–object links (E2O) without qualifiers and object–object links (O2O) as unordered endpoint pairs. Separate scores use [predefined role and predicate equivalences](../experiments/protocols/thesis_relation_equivalences_v1.yaml).
- **Attributes.** The scorer compares the owner, normalized attribute name and typed value. For changes to object attributes, the time of the change must also match.
- **Process structure.** Each distinct combination of object type and consecutive activities counts once. Tied timestamps interrupt the sequence. The scorer excludes transitions touching the tie and leaves the surrounding events unconnected.

## Score an existing export

Use the Python environment from the [development setup](../README.md#development-setup) and run the commands below from the repository root. The example assumes a sibling checkout of the [benchmark databases](#benchmark-databases). Replace `ocel2.sqlite` with the path to a [ForgeFlow export](outputs.md) and choose a new output filename. The four-order example uses a different source and has no benchmark score.

```sh
python -m pip install -e "./backend[dev,benchmark]"
python -m experiments.evaluation.ocel_scoring --dataset forgeflow --external-root ../example-relational-databases --prediction ocel2.sqlite --output scores/forgeflow.json
```

The scorer verifies the SHA-256 hashes of `source.sqlite` and `ground_truth.ocel2.sqlite` in the dataset subdirectory against the [scoring profile](../experiments/protocols/thesis_scoring_v2.yaml). The other dataset keys are `trialversion` and `procurechange`. In the resulting JSON, check `export_success` and `conformance` first. A null `primary` means that scores are unavailable. For scored exports, `ocdfg.edges` reports the unweighted edge comparison.

To score a saved [repair replay](../experiments/replay_saved_repair_pair.py), replace `--prediction ocel2.sqlite` with `--repair-report` followed by the path to its `report.json`. Both scoring modes run without model calls.

[Back to the project overview](../README.md)
