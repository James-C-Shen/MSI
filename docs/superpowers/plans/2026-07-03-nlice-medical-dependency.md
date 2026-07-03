# NLICE Medical Dependency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `wjwilliam/Pri-Ddxplus_NLICE` into a focused medical diagnosis dependency-training dataset and add evaluation support for seed/masked/remain symptom ranking.

**Architecture:** Keep the current supervised dependency estimator. Improve the NLICE converter so it emits only patient evidence units (`age`, `gender`, `symptom`) with role-filled schema and weak Shapley-style labels derived from NLICE metadata. Add lightweight evaluation metrics that check whether learned or labeled dependency scores rank `seed_evidence` and masked symptoms above remain symptoms.

**Tech Stack:** Python, Hugging Face `datasets`, PyTorch dataset format already used by `te_msi.data.DependencyDataset`, unittest.

---

### Task 1: Normalize NLICE Conversion Output

**Files:**
- Modify: `scripts/convert_nlice_to_dependency.py`
- Test: `tests/test_nlice_conversion.py`

- [ ] **Step 1: Write failing tests**

Add tests that call `convert_row()` directly with a representative NLICE row. Assert that output excludes `task_goal`, includes only `age/gender/symptom`, has non-null roles, includes metadata with NLICE supervision groups, and produces one label per IU.

- [ ] **Step 2: Verify failure**

Run: `conda run -n prism python -m unittest tests.test_nlice_conversion -v`
Expected: FAIL because the current converter includes `task_goal` and null roles.

- [ ] **Step 3: Implement minimal converter changes**

Add converter options for `include_task_goal=False` by default, normalize roles with `age/gender/symptom -> reasoning_evidence`, preserve parser spans/source, and include record metadata:
`dataset=nlice`, `supervision=weak_shapley_style`, `seed_evidence`, `symptoms_mask`, `symptoms_remain`.

- [ ] **Step 4: Verify tests pass**

Run: `conda run -n prism python -m unittest tests.test_nlice_conversion -v`
Expected: PASS.

### Task 2: Add NLICE Dependency Metrics

**Files:**
- Create: `te_msi/training/nlice_metrics.py`
- Test: `tests/test_nlice_metrics.py`

- [ ] **Step 1: Write failing tests**

Add tests for `compute_nlice_ranking_metrics(record, scores)` using fixed IU scores. Assert:
`seed_top1`, `seed_rank`, `masked_mean_score`, `remain_mean_score`, and `masked_above_remain_rate`.

- [ ] **Step 2: Verify failure**

Run: `conda run -n prism python -m unittest tests.test_nlice_metrics -v`
Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement metrics**

Implement text matching against `record["metadata"]["seed_evidence"]`, `symptoms_mask`, and `symptoms_remain`. Use case-insensitive exact/substring matching. Return JSON-serializable floats/ints.

- [ ] **Step 4: Verify tests pass**

Run: `conda run -n prism python -m unittest tests.test_nlice_metrics -v`
Expected: PASS.

### Task 3: Add NLICE Evaluation CLI

**Files:**
- Create: `scripts/evaluate_nlice_dependency.py`
- Test: `tests/test_nlice_evaluation_cli.py`

- [ ] **Step 1: Write failing CLI test**

Create a temporary converted JSONL with labels and metadata. Run the CLI with `--score-field labels` so it evaluates labels without loading a model. Assert JSON output contains aggregate `seed_top1_rate` and `masked_above_remain_rate`.

- [ ] **Step 2: Verify failure**

Run: `conda run -n prism python -m unittest tests.test_nlice_evaluation_cli -v`
Expected: FAIL because the CLI does not exist.

- [ ] **Step 3: Implement CLI**

Support `--input converted.jsonl --score-field labels`. Read records, use `dependency_labels` as scores, aggregate NLICE metrics, print JSON. Leave model-checkpoint evaluation for a later step.

- [ ] **Step 4: Verify tests pass**

Run: `conda run -n prism python -m unittest tests.test_nlice_evaluation_cli -v`
Expected: PASS.

### Task 4: Regression And Smoke Verification

**Files:**
- Existing tests only.

- [ ] **Step 1: Run focused tests**

Run: `conda run -n prism python -m unittest tests.test_nlice_conversion tests.test_nlice_metrics tests.test_nlice_evaluation_cli -v`
Expected: PASS.

- [ ] **Step 2: Run data/parser/training-adjacent tests**

Run: `conda run -n prism python -m unittest tests.test_data tests.test_parser tests.test_medical_template_parser -v`
Expected: PASS.

- [ ] **Step 3: Commit and push**

Commit only tracked implementation/test/plan files and push to `main` unless the user redirects to another branch.
