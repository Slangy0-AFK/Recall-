# Recall and DeepTrace

Recall is a retrieval and memory evaluation framework built on the execution foundations of the Zeta Scaling Toolkit. It brings together persistent external memory, retrieval adapters, source-grounded response handling, and repeatable qualification workflows.

## System capabilities

- Persistent external-memory storage and retrieval.
- Adapter interfaces for connecting retrieval systems and model runtimes.
- Source-linked response evaluation and audit records.
- Qualification workflows for correctness, recovery, resource use, and cross-system integration.
- Reproducible test fixtures and saved run evidence.

## Qualification record

The current repository records a lightweight four-system qualification across Recall/DeepTrace, Zeta, MathMesh, and Deterministic RAG components. The completed qualification reported:

- **151/151** final phase checks passed.
- **15/15** qualification criteria satisfied.
- Approximately **686 MB** peak memory against a 6,144 MB limit.
- MathMesh qualification: **24/48** checks.
- Deterministic RAG native checks: **3/3** passed.
- Fault-isolation checks: **3/3** passed.

The results are tied to the recorded revisions, model configuration, and qualification artifacts. See the repository's test reports and run records for the detailed evidence.

## Development

Use the repository test instructions and pinned model revisions when reproducing qualification runs. Preserve the run configuration, source revisions, and machine-readable outputs with each report.

## Integration with the AI Reliability & Operations Framework

**System role:** Memory and retrieval.

Provides persistent external memory, retrieval adapters, source-linked response handling, and qualification records to the AI Reliability framework.

**Connection contract:** A memory/retrieval adapter maps the framework's task and source contracts to Recall storage and retrieval operations and returns source references with results.

The central integration guide and module inventory are maintained in the [AI Reliability & Operations Framework](https://github.com/Slangy0-AFK/AI-Reliability-Operations-Framework). Each repository retains its own source, version history, and release process.

**Runtime handoff:** The host registers a Recall adapter that maps the shared memory and retrieval request to Recall's storage and retrieval interfaces and returns source references with the result.

**Runtime handoff:** The host registers a Recall adapter that maps the shared memory and retrieval request to Recall's storage and retrieval interfaces and returns source references with the result.
