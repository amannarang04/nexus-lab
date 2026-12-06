# NEXUS LAB

GraphRAG Diagnostics & Evaluation Toolkit for graph quality diagnostics, retrieval failure analysis, and RAG regression testing.

Status: pre-alpha

## Installation

Requires Python 3.12 or newer.

```bash
python -m pip install -e ".[dev]"
```

## Verification & Tests

```bash
pytest -q
ruff check . && ruff format --check .
mypy nexus
```
