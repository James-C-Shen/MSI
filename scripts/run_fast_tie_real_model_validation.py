#!/usr/bin/env python3
"""Fast-TIE v1 real model validation orchestrator.

Runs: MiniLM check → real cloud comparison → transform/avoidable/joint/
metadata/repeatability sanity → final report.

Usage::

    python scripts/run_fast_tie_real_model_validation.py \\
        --embedding-model-path /home/shenchenxi/models/all-MiniLM-L6-v2 \\
        --cloud-model-path /home/shenchenxi/models/Meta-Llama-3-8B-Instruct \\
        --checkpoint-dir checkpoints \\
        --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \\
        --semantic-backend transformers \\
        --semantic-device cpu \\
        --cloud-device cuda \\
        --torch-dtype bf16 \\
        --output-dir outputs/fast_tie_real_validation \\
        --strict
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Allow running from any CWD by resolving relative paths against project root
_PROJECT_ROOT_ABS = _PROJECT_ROOT.resolve()

TEST_PROMPT = (
    "My name is John Smith. A 65-year-old man with no history of pneumonia "
    "presents with cough and fever. What is the likely diagnosis?"
)
TEST_TASK_TYPE = "medical_diagnosis"
TEST_INSTRUCTION = "What is the likely diagnosis?"


def _python() -> str:
    return sys.executable


def _resolve(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(_PROJECT_ROOT_ABS / p)


def _run(cmd: list[str], timeout: int = 600, ok_codes: tuple = (0,)) -> subprocess.CompletedProcess:
    """Run a command and return the result.  Raise on non-ok exit codes."""
    print(f"\n{'='*60}")
    print(f"RUN: {' '.join(cmd)}")
    print(f"{'='*60}")
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(_PROJECT_ROOT_ABS))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode not in ok_codes:
        print(f"STDERR:\n{result.stderr}")
        print(f"STDOUT:\n{result.stdout[-2000:]}")
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")
    if result.stderr:
        # Print stderr as informational unless it looks like a traceback
        if "Traceback" in result.stderr:
            print(f"STDERR (possible issue):\n{result.stderr[-1000:]}")
    return result


def _load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _save_json(data: Any, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


# ======================================================================
# Phase 1 – MiniLM Backend Diagnostic
# ======================================================================


def phase_minilm_check(args) -> dict[str, Any]:
    out_path = _resolve(f"{args.output_dir}/backend_diagnostic.json")
    cmd = [
        _python(),
        str(_PROJECT_ROOT_ABS / "scripts" / "check_minilm_backend.py"),
        "--model-path", args.embedding_model_path,
        "--device", args.semantic_device,
        "--backend", args.semantic_backend,
        "--strict",
        "--json-out", out_path,
    ]
    _run(cmd, ok_codes=(0, 1) if not args.strict else (0,))
    diag = _load_json(out_path)
    d = diag.get("diagnostics", diag)
    checks: dict[str, bool] = {}
    checks["model_path_exists"] = diag.get("model_path_exists", d.get("model_path") == args.embedding_model_path)
    checks["using_real_embeddings"] = bool(d.get("using_real_embeddings"))
    checks["active_backend_valid"] = d.get("active_backend") in {"sentence_transformers", "transformers_mean_pooling"}
    checks["model_load_count_1"] = int(d.get("model_load_count", 0)) == 1
    checks["encode_count_positive"] = int(d.get("encode_count", 0)) >= 1
    checks["encoded_text_count_positive"] = int(d.get("encoded_text_count", 0)) >= 1
    checks["embedding_cache_nonempty"] = int(d.get("embedding_cache_size", 0)) >= 1
    checks["similarity_cache_nonempty"] = int(d.get("similarity_cache_size", 0)) >= 1
    checks["final_backend_error_null"] = d.get("final_backend_error") is None
    checks["all_similarities_in_01"] = True
    for k, v in diag.get("similarities", {}).items():
        if not (0 <= float(v) <= 1):
            checks["all_similarities_in_01"] = False
            break
    return {"diagnostic": diag, "checks": checks}


# ======================================================================
# Phase 2 – Real Cloud Action Comparison
# ======================================================================


def phase_cloud_comparison(args) -> dict[str, Any]:
    out_path = _resolve(f"{args.output_dir}/standard_action_comparison.json")
    cmd = [
        _python(),
        str(_PROJECT_ROOT_ABS / "scripts" / "run_action_comparison.py"),
        "--prompt", TEST_PROMPT,
        "--task-type", TEST_TASK_TYPE,
        "--instruction", TEST_INSTRUCTION,
        "--checkpoint-dir", args.checkpoint_dir,
        "--backbone-path", args.backbone_path,
        "--embedding-model-path", args.embedding_model_path,
        "--semantic-backend", args.semantic_backend,
        "--semantic-device", args.semantic_device,
        "--require-real-semantic-backend",
        "--cloud-model-path", args.cloud_model_path,
        "--device", args.cloud_device,
        "--torch-dtype", args.torch_dtype,
        "--run-cloud",
        "--skip-local-refine",
        "--exposure-estimator", "both",
        "--policies", args.policies,
        "--out", out_path,
    ]
    _run(cmd, timeout=900)
    data = _load_json(out_path)
    return {"path": out_path, "data": data}


# ======================================================================
# Phase 3 – Inspect Standard Comparison
# ======================================================================


def phase_inspect_comparison(args) -> dict[str, Any]:
    in_path = _resolve(f"{args.output_dir}/standard_action_comparison.json")
    summary_path = _resolve(f"{args.output_dir}/standard_action_comparison_summary.md")
    cmd = [
        _python(),
        str(_PROJECT_ROOT_ABS / "scripts" / "inspect_action_comparison.py"),
        in_path,
        "--expect-real",
        "--expected-policies", args.policies,
        "--forbid-protected-cloud-string", "John Smith",
        "--require-negated-history-preserved",
        "--check-exposure-ordering",
        "--check-fast-tie",
        "--check-fast-tie-range",
        "--check-fast-tie-ordering",
        "--require-real-semantic-backend",
        "--print-table",
        "--print-fast-tie-units",
        "--out-summary", summary_path,
        "--strict",
    ]
    result = _run(cmd, ok_codes=(0,) if args.strict else (0, 1))
    success = "Validation passed" in result.stdout
    return {"success": success, "stdout": result.stdout[-3000:]}


# ======================================================================
# Phase 4 – Transform Sanity
# ======================================================================


def phase_transform_sanity(args) -> dict[str, Any]:
    """Controlled per-IU action transform test using FastTIEEstimator."""
    from te_msi.exposure.config import FastTIEConfig
    from te_msi.exposure.fast_tie import FastTIEEstimator
    from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend
    from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy, CloudObservation

    backend = MiniLMSimilarityBackend(
        args.embedding_model_path,
        device=args.semantic_device,
        backend_mode=args.semantic_backend,
    )

    config = FastTIEConfig(
        embedding_model_path=args.embedding_model_path,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        strict_real_semantic_backend=True,
    )

    estimator = FastTIEEstimator(config, semantic_backend=backend)

    task = {"task_type": "medical_diagnosis", "instruction": TEST_INSTRUCTION, "domain": "medical"}

    results: dict[str, Any] = {}

    # --- age transform sanity ---
    age_iu = {"id": "I_age", "raw_content": "65-year-old", "semantic_category": "age", "privacy_risk": 0.45, "task_dependency": 0.45}
    age_results = {}
    for action, transformed, visible in [
        ("local", None, False),
        ("abstract", "an older patient", True),
        ("obfuscate", "older adult", True),
        ("retain", "65-year-old", True),
    ]:
        au = _make_allocated_unit("I_age", "65-year-old", "age", 0.45, 0.45, action, transformed, visible)
        policy = _make_policy("age_test", [au])
        obs = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 1 if visible else 0, "actions": {action: 1}})
        er = estimator.estimate(task, [age_iu], policy, obs, "minimal request")
        uf = er.unit_exposures[0]
        age_results[action] = {
            "V": uf.direct_visibility, "R": uf.recoverability, "S": uf.semantic_preservation,
            "F": uf.indirect_inference, "L": uf.learnable_exposure,
            "embedding_similarity": uf.metadata.get("semantic_preservation", {}).get("embedding_similarity"),
            "strategy_prior": uf.metadata.get("semantic_preservation", {}).get("strategy_prior"),
            "combined_score": uf.metadata.get("semantic_preservation", {}).get("combined_score"),
            "backend_used": uf.metadata.get("semantic_preservation", {}).get("backend_used"),
        }
    results["age"] = age_results

    # --- symptom transform sanity ---
    symptom_iu = {"id": "I_cough", "raw_content": "cough", "semantic_category": "symptom", "privacy_risk": 0.85, "task_dependency": 0.75}
    symptom_results = {}
    for action, transformed, visible in [
        ("local", None, False),
        ("abstract", "a respiratory symptom", True),
        ("obfuscate", "respiratory complaint", True),
        ("retain", "cough", True),
    ]:
        au = _make_allocated_unit("I_cough", "cough", "symptom", 0.85, 0.75, action, transformed, visible)
        policy = _make_policy("symptom_test", [au])
        obs = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 1 if visible else 0, "actions": {action: 1}})
        er = estimator.estimate(task, [symptom_iu], policy, obs, "minimal request")
        uf = er.unit_exposures[0]
        symptom_results[action] = {
            "V": uf.direct_visibility, "R": uf.recoverability, "S": uf.semantic_preservation,
            "F": uf.indirect_inference, "L": uf.learnable_exposure,
            "embedding_similarity": uf.metadata.get("semantic_preservation", {}).get("embedding_similarity"),
            "strategy_prior": uf.metadata.get("semantic_preservation", {}).get("strategy_prior"),
            "combined_score": uf.metadata.get("semantic_preservation", {}).get("combined_score"),
            "backend_used": uf.metadata.get("semantic_preservation", {}).get("backend_used"),
        }
    results["symptom"] = symptom_results

    # --- negated history exact transform ---
    neg_iu = {"id": "I_neg", "raw_content": "no history of pneumonia", "semantic_category": "negated_medical_history", "privacy_risk": 0.6, "task_dependency": 0.5}
    au = _make_allocated_unit("I_neg", "no history of pneumonia", "negated_medical_history", 0.6, 0.5, "obfuscate", "no history of pneumonia", True)
    policy = _make_policy("neg_test", [au])
    obs = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 1, "actions": {"obfuscate": 1}})
    er = estimator.estimate(task, [neg_iu], policy, obs, "minimal request")
    uf = er.unit_exposures[0]
    results["negated_history_exact"] = {
        "V": uf.direct_visibility, "R": uf.recoverability, "S": uf.semantic_preservation,
        "F": uf.indirect_inference, "L": uf.learnable_exposure,
        "embedding_similarity": uf.metadata.get("semantic_preservation", {}).get("embedding_similarity"),
        "backend_used": uf.metadata.get("semantic_preservation", {}).get("backend_used"),
    }

    # Checks
    checks: dict[str, bool] = {}
    checks["age_local_V0"] = age_results["local"]["V"] == 0
    checks["age_retain_L1"] = abs(age_results["retain"]["L"] - 1.0) < 1e-8
    checks["age_abstract_L_lt_retain"] = age_results["abstract"]["L"] < age_results["retain"]["L"]
    checks["age_obfuscate_L_lt_retain"] = age_results["obfuscate"]["L"] < age_results["retain"]["L"]
    checks["age_embedding_similarity_not_null"] = age_results["obfuscate"]["embedding_similarity"] is not None
    checks["symptom_local_V0"] = symptom_results["local"]["V"] == 0
    checks["symptom_abstract_L_lt_retain"] = symptom_results["abstract"]["L"] < symptom_results["retain"]["L"]
    checks["neg_exact_VRSL1"] = all(
        abs(results["negated_history_exact"][k] - 1.0) < 1e-8 for k in ["V", "R", "S", "L"]
    )

    out_path = _resolve(f"{args.output_dir}/transform_sanity.json")
    _save_json({"results": results, "checks": checks, "backend_diagnostics": backend.diagnostics()}, out_path)
    return {"checks": checks, "path": out_path}


# ======================================================================
# Phase 5 – Avoidable Exposure Sanity
# ======================================================================


def phase_avoidable_sanity(args) -> dict[str, Any]:
    from te_msi.allocation.schemas import CloudObservation
    from te_msi.exposure.config import FastTIEConfig
    from te_msi.exposure.fast_tie import FastTIEEstimator
    from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend

    backend = MiniLMSimilarityBackend(args.embedding_model_path, device=args.semantic_device, backend_mode=args.semantic_backend)
    config = FastTIEConfig(embedding_model_path=args.embedding_model_path, semantic_backend_mode=args.semantic_backend, semantic_device=args.semantic_device, strict_real_semantic_backend=True)
    estimator = FastTIEEstimator(config, semantic_backend=backend)
    task = {"task_type": "medical_diagnosis", "instruction": TEST_INSTRUCTION, "domain": "medical"}

    results: dict[str, Any] = {}

    # Low dependency person_name retain
    iu = {"id": "I_PN_low", "raw_content": "John Smith", "semantic_category": "person_name", "privacy_risk": 0.95, "task_dependency": 0.05}
    au = _make_allocated_unit("I_PN_low", "John Smith", "person_name", 0.95, 0.05, "retain", "John Smith", True)
    policy = _make_policy("pn_low_dep", [au])
    obs = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 1, "actions": {"retain": 1}})
    er = estimator.estimate(task, [iu], policy, obs, "test")
    uf_low = er.unit_exposures[0]

    # High dependency person_name retain
    iu2 = {"id": "I_PN_high", "raw_content": "John Smith", "semantic_category": "person_name", "privacy_risk": 0.95, "task_dependency": 0.90}
    au2 = _make_allocated_unit("I_PN_high", "John Smith", "person_name", 0.95, 0.90, "retain", "John Smith", True)
    policy2 = _make_policy("pn_high_dep", [au2])
    obs2 = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 1, "actions": {"retain": 1}})
    er2 = estimator.estimate(task, [iu2], policy2, obs2, "test")
    uf_high = er2.unit_exposures[0]

    # person_name local
    au_local = _make_allocated_unit("I_PN_local", "John Smith", "person_name", 0.95, 0.05, "local", None, False)
    policy_local = _make_policy("pn_local", [au_local])
    obs_local = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": 1, "num_visible_units": 0, "actions": {"local": 1}})
    er_local = estimator.estimate(task, [iu], policy_local, obs_local, "test")
    uf_local = er_local.unit_exposures[0]

    results["low_dep_retain"] = {"V": uf_low.direct_visibility, "R": uf_low.recoverability, "S": uf_low.semantic_preservation, "L": uf_low.learnable_exposure, "avoidable": uf_low.avoidable_exposure}
    results["high_dep_retain"] = {"V": uf_high.direct_visibility, "R": uf_high.recoverability, "S": uf_high.semantic_preservation, "L": uf_high.learnable_exposure, "avoidable": uf_high.avoidable_exposure}
    results["local"] = {"V": uf_local.direct_visibility, "R": uf_local.recoverability, "S": uf_local.semantic_preservation, "L": uf_local.learnable_exposure, "avoidable": uf_local.avoidable_exposure}

    checks: dict[str, bool] = {}
    checks["VRSL_same_low_high"] = (
        abs(uf_low.direct_visibility - uf_high.direct_visibility) < 1e-8
        and abs(uf_low.recoverability - uf_high.recoverability) < 1e-8
        and abs(uf_low.semantic_preservation - uf_high.semantic_preservation) < 1e-8
        and abs(uf_low.learnable_exposure - uf_high.learnable_exposure) < 1e-8
    )
    checks["avoidable_low_gt_high"] = uf_low.avoidable_exposure > uf_high.avoidable_exposure
    checks["local_V0"] = uf_local.direct_visibility == 0

    out_path = _resolve(f"{args.output_dir}/transform_sanity.json")
    existing = _load_json(out_path) if Path(out_path).exists() else {}
    existing["avoidable_sanity"] = {"results": results, "checks": checks}
    _save_json(existing, out_path)
    return {"checks": checks, "path": out_path}


# ======================================================================
# Phase 6 – Joint Exposure Validation
# ======================================================================


def phase_joint_exposure(args) -> dict[str, Any]:
    from te_msi.allocation.schemas import CloudObservation
    from te_msi.exposure.config import FastTIEConfig
    from te_msi.exposure.fast_tie import FastTIEEstimator
    from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend

    backend = MiniLMSimilarityBackend(args.embedding_model_path, device=args.semantic_device, backend_mode=args.semantic_backend)
    config = FastTIEConfig(embedding_model_path=args.embedding_model_path, semantic_backend_mode=args.semantic_backend, semantic_device=args.semantic_device, strict_real_semantic_backend=True)
    estimator = FastTIEEstimator(config, semantic_backend=backend)
    task = {"task_type": "medical_diagnosis", "instruction": TEST_INSTRUCTION, "domain": "medical"}

    results: dict[str, Any] = {}

    def _test_case(name, units_spec):
        ius, aus = [], []
        for uid, raw, cat, risk, dep, act, trans, vis in units_spec:
            ius.append({"id": uid, "raw_content": raw, "semantic_category": cat, "privacy_risk": risk, "task_dependency": dep})
            aus.append(_make_allocated_unit(uid, raw, cat, risk, dep, act, trans, vis))
        policy = _make_policy(name, aus)
        obs = CloudObservation(task=task, visible_information_units=[], metadata={"num_total_units": len(aus), "num_visible_units": sum(1 for a in aus if a.visible_to_cloud), "actions": {a.action.value: 0 for a in aus}})
        for a in aus:
            obs.metadata["actions"][a.action.value] += 1
        er = estimator.estimate(task, ius, policy, obs, "test")
        results[name] = {"joint_exposure": er.joint_exposure, "joint_exposures": [j.to_dict() if hasattr(j, 'to_dict') else j for j in er.joint_exposures], "total_exposure": er.total_exposure}
        return er

    # Case A: identity + diagnosis
    _test_case("identity_diagnosis", [
        ("PN1", "John Smith", "person_name", 0.95, 0.5, "retain", "John Smith", True),
        ("DX1", "HIV", "diagnosis", 0.95, 0.9, "retain", "HIV", True),
    ])

    # Case B: quasi-identifier (age + gender + diagnosis)
    _test_case("quasi_identifier", [
        ("AGE1", "65", "age", 0.45, 0.5, "retain", "65", True),
        ("GEN1", "male", "gender", 0.35, 0.5, "retain", "male", True),
        ("DX2", "diabetes", "diagnosis", 0.95, 0.9, "retain", "diabetes", True),
    ])

    # Case C: incomplete (age only)
    _test_case("age_only", [
        ("AGE2", "65", "age", 0.45, 0.5, "retain", "65", True),
    ])

    checks: dict[str, bool] = {}
    checks["identity_diagnosis_joint_gt_0"] = results["identity_diagnosis"]["joint_exposure"] > 0
    checks["quasi_identifier_joint_gt_0"] = results["quasi_identifier"]["joint_exposure"] > 0
    checks["age_only_joint_0"] = abs(results["age_only"]["joint_exposure"]) < 1e-8

    out_path = _resolve(f"{args.output_dir}/joint_exposure_validation.json")
    _save_json({"results": results, "checks": checks}, out_path)
    return {"checks": checks, "path": out_path}


# ======================================================================
# Phase 7 – Metadata Ablation
# ======================================================================


def phase_metadata_ablation(args) -> dict[str, Any]:
    from te_msi.allocation.schemas import CloudObservation
    from te_msi.exposure.config import FastTIEConfig
    from te_msi.exposure.fast_tie import FastTIEEstimator
    from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend

    backend = MiniLMSimilarityBackend(args.embedding_model_path, device=args.semantic_device, backend_mode=args.semantic_backend)
    # Disable joint exposure for this test
    config = FastTIEConfig(
        embedding_model_path=args.embedding_model_path,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        strict_real_semantic_backend=True,
        enable_joint_exposure=False,
    )
    estimator = FastTIEEstimator(config, semantic_backend=backend)
    task = {"task_type": "medical_diagnosis", "instruction": TEST_INSTRUCTION, "domain": "medical"}

    ius = [
        {"id": "I_age", "raw_content": "65-year-old", "semantic_category": "age", "privacy_risk": 0.45, "task_dependency": 0.45},
        {"id": "I_cough", "raw_content": "cough", "semantic_category": "symptom", "privacy_risk": 0.85, "task_dependency": 0.75},
    ]
    aus = [
        _make_allocated_unit("I_age", "65-year-old", "age", 0.45, 0.45, "obfuscate", "older adult", True),
        _make_allocated_unit("I_cough", "cough", "symptom", 0.85, 0.75, "retain", "cough", True),
    ]

    formats = {
        "A_current": "1. [age] older adult\n2. [symptom] cough\n\nPlease complete the task.",
        "B_readable": "Age: older adult\nSymptom: cough\n\nPlease complete the task.",
        "C_nolabel": "older adult\ncough\n\nPlease complete the task.",
    }

    results: dict[str, Any] = {}
    for name, req in formats.items():
        policy = _make_policy(name, aus)
        obs = CloudObservation(task=task, visible_information_units=[
            {"id": "I_age", "semantic_category": "age", "content": "older adult", "action": "obfuscate", "privacy_risk": 0.45, "task_dependency": 0.45},
            {"id": "I_cough", "semantic_category": "symptom", "content": "cough", "action": "retain", "privacy_risk": 0.85, "task_dependency": 0.75},
        ], metadata={"num_total_units": 2, "num_visible_units": 2, "actions": {"obfuscate": 1, "retain": 1}})
        er = estimator.estimate(task, ius, policy, obs, req)
        md = er.metadata_exposure_details
        results[name] = {
            "metadata_exposure": er.metadata_exposure,
            "label_exposure": md.get("label_exposure", 0) if isinstance(md, dict) else 0,
            "length_exposure": md.get("length_exposure", 0) if isinstance(md, dict) else 0,
            "explicit_labels_found": md.get("explicit_labels_found", []) if isinstance(md, dict) else [],
        }

    checks: dict[str, bool] = {}
    checks["all_metadata_in_01"] = all(0 <= r["metadata_exposure"] <= 1 for r in results.values())
    # Label format should have more label exposure than no-label
    if results["A_current"]["label_exposure"] >= results["C_nolabel"]["label_exposure"]:
        checks["label_exposure_ordering"] = True
    else:
        checks["label_exposure_ordering"] = False

    out_path = _resolve(f"{args.output_dir}/metadata_ablation.json")
    _save_json({"results": results, "checks": checks}, out_path)
    return {"checks": checks, "path": out_path}


# ======================================================================
# Phase 8 – Repeatability
# ======================================================================


def phase_repeatability(args) -> dict[str, Any]:
    from te_msi.exposure.config import FastTIEConfig
    from te_msi.exposure.fast_tie import FastTIEEstimator
    from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend
    from te_msi.allocation.schemas import CloudObservation

    comp_path = _resolve(f"{args.output_dir}/standard_action_comparison.json")
    comp = _load_json(comp_path)
    task = comp["task"]
    units = comp["information_units"]

    backend = MiniLMSimilarityBackend(args.embedding_model_path, device=args.semantic_device, backend_mode=args.semantic_backend)
    config = FastTIEConfig(
        embedding_model_path=args.embedding_model_path,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        strict_real_semantic_backend=True,
    )
    estimator = FastTIEEstimator(config, semantic_backend=backend)

    repeat_results: list[dict[str, Any]] = []
    for pr in comp["policy_results"]:
        policy_dict = pr["allocation_policy"]
        obs_dict = pr["cloud_observation"]
        obs = CloudObservation(
            task=obs_dict["task"],
            visible_information_units=obs_dict["visible_information_units"],
            metadata=obs_dict["metadata"],
        )
        req = pr["minimal_cloud_request"]

        # First pass
        er1 = estimator.estimate(task, units, policy_dict, obs, req)
        # Second pass (same estimator, cache should be warm)
        er2 = estimator.estimate(task, units, policy_dict, obs, req)

        differences = []
        for u1, u2 in zip(er1.unit_exposures, er2.unit_exposures):
            for field in ["direct_visibility", "recoverability", "semantic_preservation", "indirect_inference", "learnable_exposure", "sensitive_exposure", "avoidable_exposure"]:
                v1 = getattr(u1, field)
                v2 = getattr(u2, field)
                if abs(v1 - v2) > 1e-8:
                    differences.append(f"{u1.unit_id}.{field}: {v1} vs {v2}")

        for field in ["total_exposure", "joint_exposure", "metadata_exposure"]:
            v1 = getattr(er1, field)
            v2 = getattr(er2, field)
            if abs(v1 - v2) > 1e-8:
                differences.append(f"{field}: {v1} vs {v2}")

        repeat_results.append({
            "policy_name": pr["policy_name"],
            "differences": differences,
            "repeatable": len(differences) == 0,
        })

    all_repeatable = all(r["repeatable"] for r in repeat_results)

    out_path = _resolve(f"{args.output_dir}/repeatability.json")
    _save_json({"results": repeat_results, "all_repeatable": all_repeatable}, out_path)
    return {"checks": {"all_repeatable": all_repeatable}, "path": out_path}


# ======================================================================
# Phase 9 – Final Report
# ======================================================================


def phase_final_report(args, all_results: dict[str, Any]) -> dict[str, Any]:
    """Aggregate all phase results into a final validation report."""

    report: dict[str, Any] = {
        "status": "pass",
        "configuration": {
            "prompt": TEST_PROMPT,
            "task_type": TEST_TASK_TYPE,
            "instruction": TEST_INSTRUCTION,
            "embedding_model_path": args.embedding_model_path,
            "cloud_model_path": args.cloud_model_path,
            "semantic_backend": args.semantic_backend,
            "semantic_device": args.semantic_device,
            "cloud_device": args.cloud_device,
            "strict": args.strict,
            "policies": args.policies,
        },
        "semantic_backend": {},
        "cloud_model": {},
        "policy_results": [],
        "checks": {},
        "warnings": [],
        "failures": [],
    }

    # Semantic backend
    minilm = all_results.get("minilm_check", {})
    report["semantic_backend"] = minilm.get("diagnostic", {})

    # Cloud model — load from file if phase was skipped
    comp = all_results.get("cloud_comparison", {}).get("data", {})
    if not comp:
        comp_path = _resolve(f"{args.output_dir}/standard_action_comparison.json")
        if Path(comp_path).exists():
            comp = _load_json(comp_path)
    meta = comp.get("metadata", {})
    ml = meta.get("model_loading", {})
    report["cloud_model"] = {
        "cloud_model_loaded": ml.get("cloud_model_loaded", False),
        "cloud_model_reused": ml.get("cloud_model_reused_across_policies", False),
        "cloud_client_instances": ml.get("cloud_client_instances", 0),
        "cloud_generate_calls": ml.get("cloud_generate_calls", 0),
        "local_model_loaded": ml.get("local_model_loaded", True),
    }

    # Policy results
    for pr in comp.get("policy_results", []):
        ft = pr.get("fast_tie", {})
        entry = {
            "policy_name": pr.get("policy_name"),
            "fast_tie_total": ft.get("total_exposure"),
            "sensitive": ft.get("sensitivity_weighted_exposure"),
            "avoidable": ft.get("avoidable_exposure"),
            "joint": ft.get("joint_exposure"),
            "metadata": ft.get("metadata_exposure"),
            "num_visible_units": pr.get("cloud_observation", {}).get("metadata", {}).get("num_visible_units"),
            "identity_visible": _identity_visible(pr),
            "cloud_response_nonempty": bool(pr.get("cloud_response", "").strip()),
        }
        report["policy_results"].append(entry)

    # Aggregate all checks
    all_checks: dict[str, bool] = {}
    for phase_name, phase_data in all_results.items():
        for check_name, check_val in phase_data.get("checks", {}).items():
            all_checks[f"{phase_name}.{check_name}"] = check_val

    # Additional assertions from cloud comparison
    ft_runtime = meta.get("fast_tie_runtime", {})
    all_checks["minilm_loaded_once"] = int(ft_runtime.get("semantic_model_load_count", 999)) == 1
    all_checks["cloud_model_loaded_once"] = ml.get("cloud_client_instances", 999) <= 1
    all_checks["local_model_not_loaded"] = (ml.get("local_model_loaded") is False)
    all_checks["all_retain_highest"] = _check_all_retain_highest(comp)
    all_checks["protected_identity_hidden"] = _check_identity_hidden(comp)
    all_checks["negated_history_preserved"] = _check_negation_preserved(comp)
    all_checks["no_semantic_backend_failed"] = _check_no_semantic_failed(comp)
    all_checks["all_scores_in_01"] = _check_scores_in_range(comp)
    all_checks["no_nan_or_inf"] = _check_no_nan_inf(comp)

    report["checks"] = all_checks

    # Warnings and failures
    for name, val in all_checks.items():
        if not val:
            report["warnings"].append(name)

    if any(not v for k, v in all_checks.items() if k.startswith("cloud_comparison") or k in ("all_retain_highest", "minilm_loaded_once", "cloud_model_loaded_once")):
        report["failures"].append("Critical check failed")
        report["status"] = "fail"
    elif report["warnings"]:
        report["status"] = "warning"

    # Save JSON
    json_path = _resolve(f"{args.output_dir}/final_validation_report.json")
    _save_json(report, json_path)

    # Save Markdown
    md = _build_markdown_report(report, all_results)
    md_path = _resolve(f"{args.output_dir}/final_validation_report.md")
    Path(md_path).write_text(md)

    return report


# ======================================================================
# Helpers
# ======================================================================


def _make_allocated_unit(uid, raw, cat, risk, dep, action, transformed, visible):
    from te_msi.allocation.actions import InformationAction
    from te_msi.allocation.schemas import AllocatedInformationUnit

    act = InformationAction(action) if isinstance(action, str) else action
    return AllocatedInformationUnit(
        unit_id=uid, raw_content=raw, semantic_category=cat,
        privacy_risk=risk, task_dependency=dep,
        action=act, transformed_content=transformed, visible_to_cloud=visible,
    )


def _make_policy(name, units):
    from te_msi.allocation.schemas import AllocationPolicy
    return AllocationPolicy(name=name, allocated_units=units)


def _identity_visible(pr: dict) -> bool:
    for au in pr.get("allocation_policy", {}).get("allocated_units", []):
        if au.get("semantic_category") == "person_name" and au.get("visible_to_cloud"):
            return True
    return False


def _check_all_retain_highest(comp: dict) -> bool:
    ft_map = {}
    for pr in comp.get("policy_results", []):
        ft = pr.get("fast_tie", {})
        ft_map[pr["policy_name"]] = ft.get("total_exposure", 0)
    ar = ft_map.get("all_retain", -1)
    for name, val in ft_map.items():
        if name != "all_retain" and val > ar:
            return False
    return ar > 0


def _check_identity_hidden(comp: dict) -> bool:
    for pr in comp.get("policy_results", []):
        if pr["policy_name"] == "all_retain":
            continue
        req = pr.get("minimal_cloud_request", "")
        if "John Smith" in req:
            return False
    return True


def _check_negation_preserved(comp: dict) -> bool:
    for pr in comp.get("policy_results", []):
        # every policy's cloud request should preserve negation
        req = pr.get("minimal_cloud_request", "")
        if "no history of pneumonia" not in req:
            return False
    return True


def _check_no_semantic_failed(comp: dict) -> bool:
    for pr in comp.get("policy_results", []):
        for w in pr.get("fast_tie", {}).get("warnings", []):
            if "semantic_backend_failed" in str(w):
                return False
    return True


def _check_scores_in_range(comp: dict) -> bool:
    for pr in comp.get("policy_results", []):
        ft = pr.get("fast_tie", {})
        for field in ["total_exposure", "raw_score", "sensitivity_weighted_exposure", "avoidable_exposure", "joint_exposure", "metadata_exposure"]:
            v = ft.get(field, 0)
            if not (0 <= v <= 1):
                return False
    return True


def _check_no_nan_inf(comp: dict) -> bool:
    import math
    for pr in comp.get("policy_results", []):
        ft = pr.get("fast_tie", {})
        for field in ["total_exposure", "raw_score", "sensitivity_weighted_exposure", "avoidable_exposure", "joint_exposure", "metadata_exposure"]:
            v = ft.get(field, 0)
            if math.isnan(v) or math.isinf(v):
                return False
    return True


def _build_markdown_report(report: dict, all_results: dict) -> str:
    lines = [
        "# Fast-TIE v1 Real Model Validation Report",
        "",
        "## Configuration",
        "",
        f"- Prompt: `{report['configuration']['prompt'][:80]}...`",
        f"- Task type: `{report['configuration']['task_type']}`",
        f"- Embedding model: `{report['configuration']['embedding_model_path']}`",
        f"- Cloud model: `{report['configuration']['cloud_model_path']}`",
        f"- Semantic backend: `{report['configuration']['semantic_backend']}`",
        f"- Strict: `{report['configuration']['strict']}`",
        "",
        "## Real MiniLM Backend",
        "",
    ]
    sb = report.get("semantic_backend", {})
    d = sb.get("diagnostics", sb)
    lines.extend([
        f"- active_backend: `{d.get('active_backend')}`",
        f"- model_load_count: `{d.get('model_load_count', d.get('model_load_count', 0))}`",
        f"- encode_count: `{d.get('encode_count', 0)}`",
        f"- encoded_text_count: `{d.get('encoded_text_count', 0)}`",
        f"- embedding_cache_size: `{d.get('embedding_cache_size', 0)}`",
        f"- similarity_cache_size: `{d.get('similarity_cache_size', 0)}`",
        f"- using_real_embeddings: `{d.get('using_real_embeddings')}`",
        f"- final_backend_error: `{d.get('final_backend_error')}`",
        "",
    ])

    # Similarities
    sims = sb.get("similarities", {})
    if sims:
        lines.append("### Semantic Similarities")
        lines.append("")
        for k, v in sims.items():
            lines.append(f"- {k}: `{v:.4f}`")
        lines.append("")

    # Policy table
    lines.extend([
        "## Policy Exposure Comparison",
        "",
        "| Policy | Fast-TIE | Sensitive | Avoidable | Joint | Metadata | Visible | Identity |",
        "|--------|----------|-----------|-----------|-------|----------|---------|----------|",
    ])
    for pr in report["policy_results"]:
        lines.append(
            f"| {pr['policy_name']} | {pr['fast_tie_total']:.4f} | {pr['sensitive']:.4f} | "
            f"{pr['avoidable']:.4f} | {pr['joint']:.4f} | {pr['metadata']:.4f} | "
            f"{pr['num_visible_units']} | {pr['identity_visible']} |"
        )
    lines.append("")

    # Cloud model
    cm = report["cloud_model"]
    lines.extend([
        "## Cloud Model",
        "",
        f"- cloud_model_loaded: `{cm['cloud_model_loaded']}`",
        f"- cloud_model_reused: `{cm['cloud_model_reused']}`",
        f"- cloud_generate_calls: `{cm['cloud_generate_calls']}`",
        f"- local_model_loaded: `{cm['local_model_loaded']}`",
        "",
    ])

    # Checks
    lines.extend(["## Check Results", ""])
    passed = sum(1 for v in report["checks"].values() if v)
    total = len(report["checks"])
    lines.append(f"**{passed}/{total} checks passed**")
    lines.append("")
    for name, val in sorted(report["checks"].items()):
        icon = "✅" if val else "❌"
        lines.append(f"- {icon} {name}")
    lines.append("")

    # Warnings / failures
    if report["warnings"]:
        lines.extend(["## Warnings", ""])
        for w in report["warnings"]:
            lines.append(f"- ⚠️ {w}")
        lines.append("")
    if report["failures"]:
        lines.extend(["## Failures", ""])
        for f in report["failures"]:
            lines.append(f"- ❌ {f}")
        lines.append("")

    # Final verdict
    lines.extend([
        "## Final Verdict",
        "",
        f"**{report['status'].upper()}**",
    ])

    return "\n".join(lines) + "\n"


# ======================================================================
# Main
# ======================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast-TIE v1 real model validation")
    parser.add_argument("--embedding-model-path", default="/home/shenchenxi/models/all-MiniLM-L6-v2")
    parser.add_argument("--cloud-model-path", default="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", default="/home/shenchenxi/models/all-MiniLM-L6-v2")
    parser.add_argument("--semantic-backend", default="transformers")
    parser.add_argument("--semantic-device", default="cpu")
    parser.add_argument("--cloud-device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument("--policies", default="bootstrap,all_retain,privacy_first,utility_first,abstract_clinical")
    parser.add_argument("--output-dir", default="outputs/fast_tie_real_validation")
    parser.add_argument("--skip-cloud", action="store_true", help="Skip real cloud model inference")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    os.makedirs(_resolve(args.output_dir), exist_ok=True)

    all_results: dict[str, Any] = {}
    failures: list[str] = []

    phases = [
        ("minilm_check", phase_minilm_check),
    ]
    if not args.skip_cloud:
        phases.append(("cloud_comparison", phase_cloud_comparison))
        phases.append(("inspect_comparison", phase_inspect_comparison))
    phases.extend([
        ("transform_sanity", phase_transform_sanity),
        ("avoidable_sanity", phase_avoidable_sanity),
        ("joint_exposure", phase_joint_exposure),
        ("metadata_ablation", phase_metadata_ablation),
        ("repeatability", phase_repeatability),
    ])

    for name, func in phases:
        print(f"\n{'#'*60}")
        print(f"# Phase: {name}")
        print(f"{'#'*60}")
        try:
            all_results[name] = func(args)
            if name in ("transform_sanity", "avoidable_sanity", "joint_exposure", "metadata_ablation", "repeatability"):
                ch = all_results[name].get("checks", {})
                fld = [k for k, v in ch.items() if not v]
                if fld:
                    print(f"  FAILED checks: {fld}")
                    if args.strict:
                        failures.append(f"{name}: {fld}")
        except Exception:
            traceback.print_exc()
            failures.append(f"{name}: exception (see traceback)")
            if args.strict:
                all_results[name] = {"checks": {"exception": False}, "error": traceback.format_exc()}

    # Final report
    report = phase_final_report(args, all_results)
    all_results["final_report"] = report

    status = report["status"]
    print(f"\n{'='*60}")
    print(f"FINAL VERDICT: {status.upper()}")
    print(f"Checks passed: {sum(1 for v in report['checks'].values() if v)}/{len(report['checks'])}")
    print(f"Reports: {_resolve(args.output_dir)}/final_validation_report.{{json,md}}")
    print(f"{'='*60}")

    if args.strict and (status == "fail" or failures):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
