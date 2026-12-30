# Pilot Order-to-Cash scoring protocol 3.0-rc1

This development protocol uses the ten orders in the [pilot scenario](scenario.yaml). The [test plan](evaluation_plan_v3.yaml) specifies the conditions and the [scorer](scoring_v3.py) reports process selection, blueprint components and extracted facts separately.

The scorer aligns instances using source keys, explicit correspondences, composite fingerprints or exact identifiers. It resolves type correspondences through a one-to-one assignment and excludes ambiguous matches. Semantic scores use this evidence and the [equivalence registry](reference/semantic_equivalence_registry.yaml). Canonical and exact scores show how naming and representation affect the comparison.

For example, an invoice *settled by* a payment and a payment that *settles* the same invoice express the same relation. The registry permits these inverse predicates for the corresponding object types. They receive the same semantic credit even though their serialized directions differ. An unregistered predicate earns no semantic credit from the endpoint match alone.

The [reference check](../../README.md#check-the-development-pilot) exercises this protocol offline. The [thesis benchmarks](../../../docs/evaluation.md) use a separate scoring profile.
