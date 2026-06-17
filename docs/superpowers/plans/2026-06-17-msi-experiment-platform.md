# MSI Experiment Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable Python experiment platform skeleton for Task-driven Minimum Information Exposure.

**Architecture:** Implement a dependency-free Python package under `msi_platform`. Use deterministic parsing and scoring so examples and tests run locally. Provide a JSONL batch runner plus a CLI entry point.

**Tech Stack:** Python 3 standard library, `dataclasses`, `json`, `argparse`, `unittest`.

---

### Task 1: Core Types

**Files:**
- Create: `msi_platform/models.py`
- Test: `tests/test_models.py`

- [ ] Write tests for information-unit validation and aggregate result serialization.
- [ ] Run `python -m unittest tests.test_models -v` and confirm failures before implementation.
- [ ] Implement dataclasses and validation.
- [ ] Run `python -m unittest tests.test_models -v` and confirm pass.

### Task 2: Parsing

**Files:**
- Create: `msi_platform/parser.py`
- Test: `tests/test_parser.py`

- [ ] Write tests proving the medical example is split into patient identity, institution, disease, lab indicator, and task goal.
- [ ] Run parser tests and confirm failures before implementation.
- [ ] Implement rule-based parser with generic fallback.
- [ ] Run parser tests and confirm pass.

### Task 3: Selection, Policy, Metrics, Baselines

**Files:**
- Create: `msi_platform/selector.py`
- Create: `msi_platform/policy.py`
- Create: `msi_platform/evaluator.py`
- Create: `msi_platform/baselines.py`
- Test: `tests/test_selector_policy_evaluator.py`

- [ ] Write tests for MSI threshold selection, policy assignment, metric calculation, and baseline comparison.
- [ ] Run tests and confirm failures before implementation.
- [ ] Implement optimizer, policy engine, evaluator, and baselines.
- [ ] Run tests and confirm pass.

### Task 4: Experiment Runner and CLI

**Files:**
- Create: `msi_platform/experiment.py`
- Create: `msi_platform/cli.py`
- Create: `msi_platform/__init__.py`
- Create: `examples/medical_examples.jsonl`
- Test: `tests/test_experiment.py`

- [ ] Write tests for loading examples and returning method-level results.
- [ ] Run tests and confirm failures before implementation.
- [ ] Implement runner and CLI.
- [ ] Run all tests with `python -m unittest discover -s tests -v`.
- [ ] Run example CLI with `python -m msi_platform.cli examples/medical_examples.jsonl`.

