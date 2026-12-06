# ADR-000: Project Constraints

Status: Accepted

## Context

NEXUS LAB is a GraphRAG Diagnostics & Evaluation Toolkit built around three pillars: Graph Quality Diagnostics, Retrieval Failure Analysis, and RAG Regression Testing (`nexus test`). To prevent scope creep and keep delivery predictable, core engineering and product constraints are locked upfront.

## Decisions

### 1. Solo Developer, 16-Week Delivery Cadence
NEXUS LAB is developed by a solo contributor over a 16-week timeline.
Every week must end with a working, tested deliverable rather than half-finished subsystems.
High-leverage, deterministic foundations are prioritized ahead of optional integrations such as Neo4j, PostgreSQL, Qdrant, OpenTelemetry, or an LLM judge.
The `nexus test` CLI workflow is a non-negotiable Week 6 milestone, and the HTML report precedes any interactive dashboard.
Features slated for v1.1—hyperparameter optimization, RBAC, SaaS hosting, Kubernetes deployment, temporal graphs, and distributed benchmarking—are explicitly out of scope for v1.0.
This constraint keeps the codebase small, well-tested, and shippable at every checkpoint.

### 2. SQLite as the Default Persistence Backend
SQLite is the default storage engine for traces, baselines, and evaluation state.
It requires zero external services, runs embedded in local developer environments and CI runners, and keeps setup to a single `pip install`.
Using a single-file database simplifies reproducible snapshot sharing and offline regression runs.
Optional external stores such as Neo4j, PostgreSQL, and Qdrant remain deferred adapters behind clean contracts; Redis is deferred entirely.
Defaulting to SQLite ensures first-run ergonomics do not depend on Docker or cloud infrastructure.

### 3. Explicit Exit-Code Contract for `nexus test`
`nexus test` enforces a strict three-state exit code contract for CI automation: `0` for pass, `1` for regression, and `2` for execution or configuration errors.
Separating regressions (`1`) from invalid test conditions (`2`) prevents broken setups from being misread as model regressions or false passes.
Exit code `2` is mandatory for missing baselines, unsupported trace schema versions, dataset hash mismatches, canonicalization mismatches, missing metrics, and configuration mismatches (including differing `K`).
Baselines and evaluation runs must therefore carry explicit metadata, hashes, and frozen, capability-aware semver trace contracts.
Any ambiguity in evaluation comparability fails fast with exit code `2` rather than silently producing misleading scores.

### 4. Three-Valued Evidence States (`SUPPORTED` / `CONTRADICTED` / `UNKNOWN`)
Claim and graph verification strictly uses three evidence states: `SUPPORTED`, `CONTRADICTED`, and `UNKNOWN`.
Missing provenance never defaults to support or contradiction and must resolve to `UNKNOWN`.
Co-mention alone between entities without explicit supporting relation provenance also resolves to `UNKNOWN`.
In v1.0, `CONTRADICTED` is assigned only when structured conflicts are detected, avoiding brittle heuristic guesses over unstructured text.
Adapters are inspected only through documented contracts (where `graph_paths=None` means unprovided and `()` means provided but empty), keeping evidence classification faithful and auditable.

### 5. Deterministic Metrics by Default
Default regression gating relies strictly on deterministic retrieval metrics: `recall@K`, `mrr`, and `precision@K`.
Deterministic metrics make CI gating fast, reproducible, offline-capable, and free from model drift or API costs.
LLM-judge metrics are strictly opt-in and never part of the default gate.
When enabled, LLM-judge evaluations must be cached, pinned to explicit model and prompt versions, and evaluated with tolerance bands to account for residual variance.
Separating deterministic gates from stochastic judges guarantees trustworthy regression signals across runs.
