# MSI Experiment Platform Design

## Goal

Build a Python research prototype for the paper's Task-driven Minimum Information Exposure framework. The platform should parse prompts into information units, estimate task utility and privacy risk, select a minimum sufficient information set, compare simple baselines, and report experiment metrics.

## Scope

The first version is an experiment platform skeleton rather than a production privacy system. It uses deterministic rules so it can run without external services, datasets, or model downloads. The architecture is intentionally open to later replacement with learned parsers, LLM evaluators, and public benchmark loaders.

## Architecture

The platform has seven small components:

- `models`: typed data classes for tasks, information units, policies, selections, and experiment results.
- `parser`: rule-based prompt-to-information-unit extraction for medical-style prompts and generic fallback text spans.
- `selector`: MSI optimizer that selects a low-risk subset satisfying a task utility threshold.
- `policy`: assigns upload, abstract, obfuscate, or local-only actions based on selection and sensitivity.
- `evaluator`: computes risk-weighted exposure, utility, upload ratio, and policy counts.
- `baselines`: full prompt upload and sensitive-token redaction baselines.
- `experiment`: batch runner over JSONL examples with JSON result export.

## Data Flow

An experiment reads examples containing `id`, `task`, `prompt`, and `utility_threshold`. The parser produces `InformationUnit` records. Baselines and MSI selection produce alternative upload sets. The evaluator computes comparable metrics for each method. The CLI prints a compact summary and can write full JSON results.

## Testing

Use standard-library `unittest` only. Tests cover parsing, MSI selection, policy decisions, metrics, baseline comparison, and the CLI-independent experiment runner.

