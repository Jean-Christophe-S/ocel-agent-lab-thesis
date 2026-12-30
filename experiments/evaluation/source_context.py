"""Explicit evaluation context policy, independent of product metadata defaults."""

from app.datasets.manager import DatasetManager


def documentation_policy(protocol: dict) -> str:
    policy = (
        protocol.get("common_conditions", {})
        .get("initial_context", {})
        .get("source_documentation_policy")
    )
    if policy not in {"none", "checked_source_sections"}:
        raise ValueError("An explicit supported source documentation policy is required")
    return policy


class SourceOnlyEvaluationDatasetManager(DatasetManager):
    """Keep source resolution/guards, exclude manually curated semantic hints.

    Database schema, samples, profiles and later source queries remain available.
    This evaluation-only manager never changes the registered product metadata.
    Use it for both the freeze and every source-only pipeline continuation.
    """

    def load_metadata(self, dataset_id):
        metadata = super().load_metadata(dataset_id)
        return metadata.model_copy(update={
            "name": "Relational source database",
            "description": "SQLite source snapshot",
            "version": None,
            "tags": [],
            "tables": {},
            "ground_truth": None,
        })
