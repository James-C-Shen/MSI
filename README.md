# MSI Experiment Platform

This repository contains a runnable prototype for the paper draft's Task-driven Minimum Information Exposure idea.

## What It Does

The platform parses a prompt into semantic information units, estimates each unit's task utility and privacy risk, selects a Minimum Sufficient Information subset, and compares it with simple baselines.

Implemented methods:

- `full_upload`: uploads every parsed information unit.
- `sensitive_redaction`: removes identity and institution units.
- `msi`: greedily selects low-exposure units until the task utility threshold is met.

## Run the Example

```powershell
python -m msi_platform.cli examples/medical_examples.jsonl
```

With the bundled Codex Python runtime used during development:

```powershell
& 'C:\Users\16976\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m msi_platform.cli examples/medical_examples.jsonl
```

## Export Results

```powershell
python -m msi_platform.cli examples/medical_examples.jsonl --output results.json
```

## Run Tests

```powershell
python -m unittest discover -s tests -v
```

## Key Files

- `msi_platform/parser.py`: rule-based information-unit extraction.
- `msi_platform/selector.py`: greedy MSI selector.
- `msi_platform/policy.py`: upload, abstract, obfuscate, and local-only policy assignment.
- `msi_platform/evaluator.py`: utility, exposure, and upload-ratio metrics.
- `msi_platform/experiment.py`: JSONL experiment runner.
- `examples/medical_examples.jsonl`: starter medical examples based on the draft.

