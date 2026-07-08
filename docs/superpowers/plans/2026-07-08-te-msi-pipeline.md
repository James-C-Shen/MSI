# TE-MSI Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first runnable TE-MSI end-cloud cooperative inference pipeline skeleton on top of the existing parser, router, dependency model, and privacy estimator.

**Architecture:** Reuse `scripts/run_inference.py` by extracting a reusable inference helper, then add allocation modules for actions, candidates, transforms, cloud observation, placeholder exposure/utility, and bootstrap constrained search. Add a pipeline layer that builds a minimal cloud request, optionally calls local HuggingFace models, and returns JSON-serializable results.

**Tech Stack:** Python dataclasses, existing TE-MSI parser/router/model manager, Transformers for optional local model clients, unittest/pytest-compatible tests, CLI script.

---

### Task 1: Add Allocation Tests First

**Files:**
- Create: `tests/test_te_msi_pipeline_actions.py`
- Create: `tests/test_te_msi_cloud_observation.py`

- [ ] **Step 1: Write failing tests for the action enum and candidate generation**

Create tests that import `InformationAction` and `ActionCandidateGenerator`, assert the only action values are `local`, `abstract`, `obfuscate`, and `retain`, and assert one IU produces four candidates.

- [ ] **Step 2: Write failing tests for cloud observation and bootstrap policy**

Create tests that build `AllocatedInformationUnit` objects, assert local units are excluded from cloud observations, and assert bootstrap policy maps identity to local, task goal to retain, high-dependency symptom to retain, medium-dependency age to obfuscate, and low-dependency gender to local.

- [ ] **Step 3: Run tests and verify they fail because modules are missing**

Run:

```bash
python -m pytest -q tests/test_te_msi_pipeline_actions.py tests/test_te_msi_cloud_observation.py
```

Expected: import errors for `te_msi.allocation`.

### Task 2: Implement Allocation Modules

**Files:**
- Create: `te_msi/allocation/__init__.py`
- Create: `te_msi/allocation/actions.py`
- Create: `te_msi/allocation/schemas.py`
- Create: `te_msi/allocation/transforms.py`
- Create: `te_msi/allocation/candidate_generator.py`
- Create: `te_msi/allocation/cloud_observation.py`
- Create: `te_msi/allocation/exposure_estimator.py`
- Create: `te_msi/allocation/utility_estimator.py`
- Create: `te_msi/allocation/searcher.py`

- [ ] **Step 1: Define serializable dataclasses and action enum**

Implement `InformationAction`, `ActionCandidate`, `AllocatedInformationUnit`, `CloudObservation`, `ExposureEstimate`, `UtilityEstimate`, `AllocationPolicy`, and `TEMSIPipelineResult`, each with `to_dict()`.

- [ ] **Step 2: Implement deterministic transforms**

Implement `abstract_information_unit(unit)` and `obfuscate_information_unit(unit)` using category-based deterministic rules without model calls.

- [ ] **Step 3: Implement candidate generation and cloud observation**

Generate four candidates per IU and build observations containing only `visible_to_cloud=True` allocated units plus metadata counts.

- [ ] **Step 4: Implement placeholder estimators and bootstrap searcher**

Return exposure `0.0`, utility `1.0`, and a rule-based allocation policy with metadata declaring `search_algorithm=bootstrap_rule_based_placeholder`.

- [ ] **Step 5: Run allocation tests**

Run:

```bash
python -m pytest -q tests/test_te_msi_pipeline_actions.py tests/test_te_msi_cloud_observation.py
```

Expected: all pass.

### Task 3: Add Pipeline Dry-Run Test

**Files:**
- Create: `tests/test_te_msi_pipeline_dry_run.py`
- Modify: `scripts/run_inference.py`
- Create: `te_msi/pipeline/__init__.py`
- Create: `te_msi/pipeline/model_client.py`
- Create: `te_msi/pipeline/result_fusion.py`
- Create: `te_msi/pipeline/te_msi_pipeline.py`
- Create: `scripts/run_te_msi_pipeline.py`

- [ ] **Step 1: Write failing dry-run test**

Test `TEMSIPipeline(..., dry_run=True).run(...)` on the medical sample. Assert output includes information units, allocation policy, cloud observation, minimal cloud request, dry-run cloud response, dry-run final response, excludes `John Smith` from cloud request, and excludes local units from visible cloud units.

- [ ] **Step 2: Run dry-run test and verify failure**

Run:

```bash
python -m pytest -q tests/test_te_msi_pipeline_dry_run.py
```

Expected: import error for `te_msi.pipeline`.

### Task 4: Implement Pipeline Modules

**Files:**
- Modify: `scripts/run_inference.py`
- Create: `te_msi/pipeline/__init__.py`
- Create: `te_msi/pipeline/model_client.py`
- Create: `te_msi/pipeline/result_fusion.py`
- Create: `te_msi/pipeline/te_msi_pipeline.py`
- Create: `scripts/run_te_msi_pipeline.py`

- [ ] **Step 1: Extract reusable inference helper**

Add `run_dependency_inference(...) -> dict[str, Any]` to `scripts/run_inference.py` and update `main()` to call it without changing CLI behavior.

- [ ] **Step 2: Implement model client and result fusion**

Add `HFChatModelClient.generate()` with deterministic generation args and `unload()`. Add `build_local_refinement_prompt()` and `fuse_with_local_model()`.

- [ ] **Step 3: Implement TE-MSI pipeline**

Run inference, generate candidates, search allocation, build cloud observation, build minimal cloud request, run dry-run placeholders or sequential cloud/local models, and return `TEMSIPipelineResult`.

- [ ] **Step 4: Implement CLI script**

Parse requested arguments, run pipeline, print JSON to stdout, and optionally write `--out`.

- [ ] **Step 5: Run dry-run test**

Run:

```bash
python -m pytest -q tests/test_te_msi_pipeline_dry_run.py
```

Expected: pass.

### Task 5: Verification, Branch, Commit

**Files:**
- All files above

- [ ] **Step 1: Run focused tests**

```bash
python -m pytest -q tests/test_te_msi_pipeline_actions.py tests/test_te_msi_cloud_observation.py tests/test_te_msi_pipeline_dry_run.py
```

- [ ] **Step 2: Run full test suite**

```bash
python -m pytest -q
```

- [ ] **Step 3: Run dry-run CLI smoke test**

```bash
python scripts/run_te_msi_pipeline.py --prompt "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?" --task-type medical_diagnosis --instruction "What is the likely diagnosis?" --checkpoint-dir checkpoints --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 --device cuda --debug-domain --debug-calibration --dry-run
```

- [ ] **Step 4: Create branch and commit**

```bash
git switch -c te-msi-pipeline
git add docs/superpowers/plans/2026-07-08-te-msi-pipeline.md scripts/run_inference.py scripts/run_te_msi_pipeline.py te_msi/allocation te_msi/pipeline tests/test_te_msi_pipeline_actions.py tests/test_te_msi_cloud_observation.py tests/test_te_msi_pipeline_dry_run.py
git commit -m "feat: add TE-MSI pipeline skeleton"
```

Self-review: The plan covers the requested action enum, schemas, transforms, cloud observation, placeholder exposure/utility, bootstrap search, minimal cloud request, model client, result fusion, dry-run behavior, CLI, tests, and branch commit. It intentionally excludes retraining, DependencyModel changes, final optimization, and checkpoint writes.
