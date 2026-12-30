# Pilot Order-to-Cash Benchmark Specification

**Specification ID:** `pilot-order-to-cash`

**Version:** `1.0-rc1`

**Seed:** `20260818`

**Status:** The functional and semantic design is approved. Repository compatibility must be verified before implementation. After that audit, any necessary change must be documented and explicitly accepted before version `1.0` is frozen.

## 1. Purpose and Evaluation Role

This specification defines the first synthetic benchmark instance for evaluating the LLM-based workflow that extracts OCEL 2.0 event data from relational databases. The benchmark primarily supports the conditional evaluation of Agent 3, which constructs the extraction blueprint for a fixed reference process. It also supports a secondary end-to-end evaluation beginning with process-candidate identification.

The benchmark is a development and pilot instance. It will remain documented and reported in the thesis, but its results must be reported separately from later held-out benchmark instances because observations from this pilot may influence the implementation, prompts, validation rules, or evaluation code.

The tested workflow must never receive the reference process, reference blueprint, reference facts, reference OCEL, provenance mapping, accepted-alternatives file, or expected counts during normal execution. The reference process may only be supplied explicitly in the conditional Agent-3 evaluation condition.

## 2. Design Goals

The benchmark shall:

1. represent a small, complete, and internally consistent order-to-cash process;
2. exercise all blueprint component categories supported within the thesis scope;
3. contain several object types participating in shared events and relations;
4. contain multiple event types derived from different timestamp columns in the same source row;
5. require direct and multi-hop relational joins;
6. include partial delivery and split-payment variants;
7. contain one process-external table that remains connected to a relevant object;
8. remain small enough for manual inspection;
9. permit deterministic generation and exact provenance tracking; and
10. produce independent reference facts and an independently constructed reference OCEL.

## 3. Explicit Non-Goals

The pilot excludes:

- dynamic object attributes;
- temporally changing O2O relations;
- multiple source mappings that emit the same target type;
- many-to-many bridge tables;
- partial invoicing or multiple invoices per order;
- cancellations, returns, refunds, payment failures, and open orders;
- missing values, broken foreign keys, duplicate source identifiers, and other injected data-quality defects;
- multiple currencies;
- cryptic ERP-style identifiers;
- direct LLM-to-SQL as the normal Agent-4 path; and
- deterministic Agent-1 or Agent-3 fixtures from the scientific LLM evaluation.

These cases may be introduced in later medium or difficult benchmark instances.

## 4. Process Scope

### 4.1 Process name

`Order-to-Cash`

### 4.2 Evaluator-facing process description

The following text is the evaluator-facing description of the accepted process
scope:

> Extract an OCEL 2.0 event log for the order-to-cash process, covering order creation and confirmation through invoicing, complete delivery, and payment.

This text is not runtime input and is not passed to Agent 1, Agent 3,
`WorkflowRunRequest`, prompts, or traces. In normal end-to-end evaluation,
Agent 1 discovers process candidates from `SchemaContext` and Agent 2 performs
automatic top-1 selection. In conditional Agent-3 evaluation, the reviewed
reference `ProcessSelection` is supplied directly to Agent 3. The description
establishes the evaluation boundary without naming source tables, target object
types, target event types, relations, attributes, or join paths to the tested
workflow.

### 4.3 Process boundary

The process begins when an order is created. It ends after the order has been fully delivered and its invoice has been fully paid. Invoicing and fulfillment may progress in different valid orders. The dataset contains only completed process executions.

The connected website-session data lies outside this process boundary.

## 5. Process Variants

The source database contains exactly ten orders with the following distribution:

| Variant | Number of orders | Shipments per order | Payments per invoice |
| --- | ---: | ---: | ---: |
| Standard completion | 6 | 1 | 1 |
| Partial delivery | 2 | 2 | 1 |
| Split payment | 1 | 1 | 2 |
| Partial delivery and split payment | 1 | 2 | 2 |

This yields exactly 13 shipments and 12 payments. A partial delivery is represented by multiple shipment records whose `shipped_quantity` values sum to the ordered quantity. A split payment is represented by multiple payment records whose `amount` values sum to the invoice total.

## 6. Reference Object Types

The reference OCEL contains exactly the following six object types.

| Object type | Identifier source | Static object attributes |
| --- | --- | --- |
| `Customer` | `customers.customer_id` | `name`, `country`, `segment` |
| `Order` | `orders.order_id` | `sales_channel`, `currency`, `total_amount` |
| `OrderItem` | `order_items.order_item_id` | `product_name`, `quantity`, `unit_price` |
| `Shipment` | `shipments.shipment_id` | `carrier`, `shipped_quantity` |
| `Invoice` | `invoices.invoice_id` | `total_amount`, `due_date` |
| `Payment` | `payments.payment_id` | `amount`, `payment_method` |

Identifiers use readable prefixes:

- Customer: `C001`, `C002`, ...
- Order: `O001`, `O002`, ...
- Order item: `OI001`, `OI002`, ...
- Shipment: `S001`, `S002`, ...
- Invoice: `I001`, `I002`, ...
- Payment: `P001`, `P002`, ...

The `WebsiteSession` concept is deliberately not a reference object type.

## 7. Reference Event Types

The reference OCEL contains exactly the following eight event types.

| Event type | Source table | Timestamp source | Event-ID template | Event attributes |
| --- | --- | --- | --- | --- |
| `Order Created` | `orders` | `created_at` | `order:{order_id}:created` | none |
| `Order Confirmed` | `orders` | `confirmed_at` | `order:{order_id}:confirmed` | `confirmed_by` |
| `Item Added` | `order_items` | `added_at` | `order_item:{order_item_id}:added` | none |
| `Invoice Issued` | `invoices` | `issued_at` | `invoice:{invoice_id}:issued` | `issued_by` |
| `Shipment Created` | `shipments` | `created_at` | `shipment:{shipment_id}:created` | none |
| `Shipment Dispatched` | `shipments` | `dispatched_at` | `shipment:{shipment_id}:dispatched` | `dispatch_warehouse` |
| `Shipment Delivered` | `shipments` | `delivered_at` | `shipment:{shipment_id}:delivered` | none |
| `Payment Received` | `payments` | `received_at` | `payment:{payment_id}:received` | `received_via` |

`invoices.due_date`, `website_sessions.started_at`, and `website_sessions.ended_at` are not process events. In particular, the due date is a planned business date rather than an observed activity occurrence.

## 8. Reference E2O Relations

Only objects semantically participating in an event receive an E2O relation. Establishing that participation may require a multi-hop join; merely transitively connected, nonparticipating objects remain represented through O2O relations.

| Event type | Related object type | Canonical qualifier |
| --- | --- | --- |
| `Order Created` | `Customer` | `customer` |
| `Order Created` | `Order` | `order` |
| `Order Confirmed` | `Order` | `order` |
| `Item Added` | `Order` | `order` |
| `Item Added` | `OrderItem` | `order item` |
| `Invoice Issued` | `Order` | `order` |
| `Invoice Issued` | `Invoice` | `invoice` |
| `Shipment Created` | `Order` | `order` |
| `Shipment Created` | `Shipment` | `shipment` |
| `Shipment Dispatched` | `Order` | `order` |
| `Shipment Dispatched` | `Shipment` | `shipment` |
| `Shipment Delivered` | `Order` | `order` |
| `Shipment Delivered` | `Shipment` | `shipment` |
| `Payment Received` | `Customer` | `customer` |
| `Payment Received` | `Order` | `order` |
| `Payment Received` | `Invoice` | `invoice` |
| `Payment Received` | `Payment` | `payment` |

The `Payment Received` relations to `Order` and the semantically participating `Customer` require the join paths `payments -> invoices -> orders` and `payments -> invoices -> orders -> customers`, respectively. The Customer relation uses the canonical `customer` qualifier; `payer` is not an accepted alias in this pilot reference.

Every reference object must participate in at least one reference E2O relation.

## 9. Reference O2O Relations

O2O relations are static and directed as follows.

| Source object type | Target object type | Canonical qualifier | Relational source |
| --- | --- | --- | --- |
| `Customer` | `Order` | `places` | `orders.customer_id` |
| `Order` | `OrderItem` | `contains` | `order_items.order_id` |
| `Order` | `Shipment` | `fulfilled by` | `shipments.order_id` |
| `Order` | `Invoice` | `billed by` | `invoices.order_id` |
| `Invoice` | `Payment` | `settled by` | `payments.invoice_id` |

Inverse directions are not additional reference relations.

## 10. Relational Source Schema

The source is one SQLite database containing seven tables. Primary keys, foreign keys, uniqueness constraints, and non-null constraints shall be declared where applicable. All identifiers are text values.

### 10.1 `customers`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `customer_id` | text | primary key |
| `name` | text | not null |
| `country` | text | not null |
| `segment` | text | not null |

Neutral description: Customer master records used by commercial operations.

### 10.2 `orders`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `order_id` | text | primary key |
| `customer_id` | text | foreign key to `customers.customer_id`, not null |
| `created_at` | timestamp | not null |
| `confirmed_at` | timestamp | not null |
| `confirmed_by` | text | not null |
| `sales_channel` | text | not null |
| `currency` | text | not null, value `EUR` |
| `total_amount` | decimal(12,2) | not null, positive |

Neutral description: Commercial orders placed by customers.

### 10.3 `order_items`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `order_item_id` | text | primary key |
| `order_id` | text | foreign key to `orders.order_id`, not null |
| `added_at` | timestamp | not null |
| `product_name` | text | not null |
| `quantity` | integer | not null, positive |
| `unit_price` | decimal(12,2) | not null, positive |

Neutral description: Line items belonging to commercial orders.

### 10.4 `shipments`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `shipment_id` | text | primary key |
| `order_id` | text | foreign key to `orders.order_id`, not null |
| `created_at` | timestamp | not null |
| `dispatched_at` | timestamp | not null |
| `delivered_at` | timestamp | not null |
| `carrier` | text | not null |
| `shipped_quantity` | integer | not null, positive |
| `dispatch_warehouse` | text | not null |

Neutral description: Shipment records created to fulfill customer orders.

### 10.5 `invoices`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `invoice_id` | text | primary key |
| `order_id` | text | unique foreign key to `orders.order_id`, not null |
| `issued_at` | timestamp | not null |
| `issued_by` | text | not null |
| `total_amount` | decimal(12,2) | not null, positive |
| `due_date` | date | not null |

Neutral description: Invoices issued for commercial orders.

### 10.6 `payments`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `payment_id` | text | primary key |
| `invoice_id` | text | foreign key to `invoices.invoice_id`, not null |
| `received_at` | timestamp | not null |
| `amount` | decimal(12,2) | not null, positive |
| `payment_method` | text | not null |
| `received_via` | text | not null |

Neutral description: Incoming payments allocated to invoices.

### 10.7 `website_sessions`

| Column | Logical type | Constraint |
| --- | --- | --- |
| `session_id` | text | primary key |
| `customer_id` | text | foreign key to `customers.customer_id`, not null |
| `started_at` | timestamp | not null |
| `ended_at` | timestamp | not null |
| `device_type` | text | not null |
| `campaign_source` | text | not null |

Neutral description: Customer website visits collected for digital analytics.

The table is connected to relevant customer records and contains timestamps, but it remains outside the requested order-to-cash scope and must not contribute reference objects, events, relations, or attributes.

## 11. Dataset Population

### 11.1 Exact record counts

| Table | Rows |
| --- | ---: |
| `customers` | 6 |
| `orders` | 10 |
| `order_items` | 20 |
| `shipments` | 13 |
| `invoices` | 10 |
| `payments` | 12 |
| `website_sessions` | 8 |

Orders shall be distributed across customers as `2, 2, 2, 2, 1, 1`, ensuring that several customers participate in multiple order executions. Every order contains exactly two order items.

Data values shall contain at least two distinct values for customer country, customer segment, sales channel, carrier, warehouse, payment method, payment receipt channel, device type, and campaign source. All monetary values use EUR and two decimal places.

### 11.2 Temporal constraints

All timestamps use ISO 8601 in UTC. Dates use `YYYY-MM-DD`.

For every applicable record:

```text
orders.created_at < orders.confirmed_at
orders.created_at <= order_items.added_at
shipments.created_at < shipments.dispatched_at < shipments.delivered_at
invoices.issued_at < invoices.due_date
payments.received_at >= invoices.issued_at
website_sessions.started_at < website_sessions.ended_at
```

At least four orders shall have an invoice issued before shipment creation. At least four other orders shall have a shipment created before invoice issuance. These interleavings are valid and deliberate.

### 11.3 Monetary and quantity constraints

For every order:

```text
orders.total_amount
  = sum(order_items.quantity * order_items.unit_price)
  = invoices.total_amount
  = sum(payments.amount)
```

For every order:

```text
sum(shipments.shipped_quantity) = sum(order_items.quantity)
```

Monetary calculations must use an exact two-decimal representation or an equivalent normalization that prevents binary-floating comparison errors.

### 11.4 Data-quality condition

The pilot is clean by design:

- no null values in required columns;
- no duplicate identifiers;
- no dangling foreign keys;
- no invalid timestamp orderings;
- no inconsistent monetary totals;
- no inconsistent shipped quantities; and
- no incomplete orders, shipments, invoices, or payments.

## 12. Expected Reference Counts

The frozen reference manifest shall contain the following expected counts.

### 12.1 Object and event facts

| Fact category | Expected count |
| --- | ---: |
| Objects | 71 |
| Events | 101 |
| E2O relations | 216 |
| O2O relations | 65 |
| Object-attribute facts | 178 |
| Event-attribute facts | 45 |

### 12.2 Events by type

| Event type | Expected count |
| --- | ---: |
| `Order Created` | 10 |
| `Order Confirmed` | 10 |
| `Item Added` | 20 |
| `Invoice Issued` | 10 |
| `Shipment Created` | 13 |
| `Shipment Dispatched` | 13 |
| `Shipment Delivered` | 13 |
| `Payment Received` | 12 |

### 12.3 Objects by type

| Object type | Expected count |
| --- | ---: |
| `Customer` | 6 |
| `Order` | 10 |
| `OrderItem` | 20 |
| `Shipment` | 13 |
| `Invoice` | 10 |
| `Payment` | 12 |

## 13. Workflow Context

The main pilot condition exposes:

- table and column names;
- logical data types;
- primary-key and foreign-key metadata;
- the neutral table and column descriptions;
- three bounded sample rows per table; and
- null counts, distinct counts, and applicable minimum and maximum values.

The context must not label source elements as OCEL objects, events, relations, attributes, or irrelevant data. A schema-only condition may later be evaluated as an ablation and is not part of the initial pilot configuration.

## 14. Reference-First Construction Protocol

### 14.1 Source of truth

A reviewed `scenario.yaml` is the machine-readable source of truth for process instances, objects, events, relations, attributes, variants, and identifiers. It must conform to this specification.

### 14.2 Deterministic generation

Using seed `20260818`, the generator shall produce:

1. normalized reference facts;
2. the relational SQLite source database derived from those facts;
3. row- and column-level provenance;
4. the expected-count and checksum manifest; and
5. neutral schema descriptions and bounded profiles.

Regeneration from the same source version and seed must yield semantically identical database contents and byte-identical canonical text artifacts. If SQLite file bytes are not stable because of engine metadata, a canonical database-content checksum must be used instead.

### 14.3 Reference blueprint

The reference blueprint shall implement the process, mappings, identifiers, timestamps, E2O relations, O2O relations, attributes, joins, filters, assumptions, and uncertainties defined here using the repository's actual typed blueprint contract.

It may be drafted with coding assistance, but it must be manually reviewed against this specification. It must not be generated by the Agent-3 implementation being evaluated.

Expected assumptions include the explicit interpretation of `due_date` as a non-event business date and the exclusion of `website_sessions` from the selected process. Expected unresolved uncertainties are empty after reference construction.

### 14.4 Independent reference OCEL

The reference OCEL shall be constructed directly from normalized reference facts by a dedicated reference builder. The builder must not call the tested Agent-3, Agent-4, workflow-runner, repair, or production OCEL-assembly path.

The reference OCEL must pass an independent OCEL 2.0 import and conformance check. Its normalized facts must equal the reference CSV facts.

The deterministic Agent-4 compiler may additionally be tested by compiling the reference blueprint and comparing its output with the independent reference facts. This comparison validates the compiler; it does not create the reference.

## 15. Required Benchmark Artifacts

The repository-native location shall be selected after the compatibility audit. Conceptually, the benchmark contains:

```text
pilot_order_to_cash/
├── README.md
├── pilot_order_to_cash_spec.md
├── scenario.yaml
├── source.sqlite
├── schema_descriptions.yaml
├── manifest.json
├── reference/
│   ├── process.json
│   ├── blueprint.json
│   ├── provenance.csv
│   ├── accepted_alternatives.yaml
│   ├── facts/
│   │   ├── objects.csv
│   │   ├── events.csv
│   │   ├── e2o.csv
│   │   ├── o2o.csv
│   │   ├── event_attributes.csv
│   │   └── object_attributes.csv
│   └── ocel/
│       └── reference_ocel.sqlite
└── tests-or-repository-native-test-location/
```

The implementation may adapt this layout to existing repository conventions, but the artifact responsibilities and separation between runtime data and evaluation-only references must be preserved.

## 16. Provenance Requirements

Every reference mapping and emitted fact must be traceable to its origin. Provenance records shall contain, where applicable:

- reference fact category;
- canonical fact identifier;
- source table;
- source primary-key value;
- source column or expression;
- foreign-key or join path;
- target type and target identifier;
- qualifier;
- generator version; and
- scenario version.

Reference files and expected counts must remain inaccessible to the normal workflow and repair loop.

## 17. Canonical Matching and Accepted Alternatives

Primary scoring uses exact canonical matching after deterministic normalization. Allowed normalization includes:

- case normalization;
- trimming and collapsing whitespace;
- normalization of spaces, underscores, and hyphens where recorded in `accepted_alternatives.yaml`; and
- explicitly frozen aliases such as `OrderItem` and `Order Item`.

The following are prohibited for primary scoring:

- post-hoc aliases added after inspecting evaluated outputs;
- Levenshtein thresholds;
- embedding similarity;
- ignoring activity labels, qualifiers, identifiers, timestamps, or source lineage; and
- free manual adjudication for each run.

Legitimate modeling alternatives not covered by deterministic canonicalization must be recorded before the repeated experiment begins. Missing mappings, incorrect join paths, inverse O2O direction, missing qualifiers, or out-of-scope website-session facts are not accepted alternatives.

## 18. Verification and Acceptance Criteria

Before version `1.0` is frozen, automated tests shall verify:

1. all table row counts;
2. all expected object, event, relation, and attribute counts;
3. primary-key uniqueness and non-nullness;
4. foreign-key and referential integrity;
5. identifier-prefix and event-ID uniqueness rules;
6. all temporal constraints;
7. monetary and quantity equalities;
8. complete delivery and complete payment for every order;
9. presence of every required qualifier;
10. participation of every relevant object in at least one E2O relation;
11. absence of website-session facts from all references;
12. structural validity of the reference process and blueprint artifacts;
13. independent OCEL 2.0 import and conformance;
14. equality between normalized reference facts and reference-OCEL facts;
15. semantic equality across repeated generation; and
16. absence of reference-artifact access from the workflow under evaluation.

The reference blueprint must additionally receive a complete manual review against Sections 4 through 10. A second-person review of the process boundary and blueprint is desirable when available.

## 19. Versioning and Freeze Policy

The frozen benchmark release records:

- specification version;
- scenario version;
- generator version and commit;
- seed;
- database-content checksum;
- artifact checksums;
- schema version;
- blueprint-contract version;
- reference fact counts; and
- reference OCEL conformance result.

Any semantic, schema, data, reference, matching, or generator change after an experiment begins creates a new benchmark version. All affected runs must then be repeated. The thesis shall distinguish the pilot results from results on later held-out benchmark instances.

## 20. Use of Coding Assistance

Codex may implement the generator, reference builder, artifacts, and tests from this approved specification. Coding assistance must not determine or silently change reference semantics. All generated reference artifacts remain subject to the deterministic and manual checks defined above. Use of AI assistance shall be documented according to the applicable university and chair requirements.
