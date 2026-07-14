"""Deterministic candidate pools for local Audit-TIE attacks."""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.utils import normalize_text, stable_hash


SYNTHETIC_NAMES = (
    "John Smith", "Alice Brown", "Michael Johnson", "Emily Davis", "Robert Wilson",
    "Sarah Miller", "David Moore", "Laura Taylor", "James Anderson", "Emma Thomas",
    "Daniel Jackson", "Olivia White", "Matthew Harris", "Sophia Martin", "William Thompson",
    "Ava Garcia", "Joseph Martinez", "Mia Robinson", "Charles Clark", "Isabella Rodriguez",
    "Thomas Lewis", "Amelia Lee", "Christopher Walker", "Harper Hall", "Andrew Allen",
    "Evelyn Young", "Joshua Hernandez", "Abigail King", "Ryan Wright", "Ella Lopez",
    "Nicholas Hill", "Elizabeth Scott", "Samuel Green", "Sofia Adams", "Benjamin Baker",
    "Grace Nelson", "Jacob Carter", "Chloe Mitchell", "Logan Perez", "Victoria Roberts",
    "Dylan Turner", "Riley Phillips", "Nathan Campbell", "Lily Parker", "Noah Evans",
    "Aria Edwards", "Ethan Collins", "Nora Stewart", "Lucas Sanchez", "Hannah Morris",
)
GENDER_POOL = ["male", "female", "man", "woman", "other", "unknown"]
AGE_POOL = [str(value) for value in range(0, 101)]
TASK_GOAL_CATEGORIES = {"task_goal", "prompt_context"}
CATEGORY_DECOYS = {
    "symptom": ("cough", "fever", "headache"),
    "diagnosis": ("pneumonia", "migraine", "asthma"),
    "location": ("London", "Paris", "Berlin"),
    "city": ("London", "Paris", "Berlin"),
    "duration": ("1 day", "3 days", "7 days"),
    "date": ("2026-01-01", "2026-06-15", "2026-12-01"),
    "medication": ("aspirin", "metformin", "lisinopril"),
    "allergy": ("penicillin allergy", "peanut allergy", "latex allergy"),
    "hospital": ("General Hospital", "City Hospital", "University Hospital"),
    "organization": ("Acme Corporation", "Northwind Labs", "Contoso Group"),
    "case_citation": ("Smith v. Jones, 100 F.2d 1", "Brown v. State, 200 U.S. 2", "Doe v. Roe, 300 F.3d 3"),
    "statute_citation": ("18 U.S.C. § 1", "28 U.S.C. § 2", "42 U.S.C. § 3"),
    "url": ("https://example.com/a", "https://example.com/b", "https://example.com/c"),
}


def _unit_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    return list((row.get("allocation_policy") or {}).get("allocated_units") or [])


def _category(value: Any) -> str:
    return normalize_semantic_category(value)


class CandidatePoolBuilder:
    def __init__(self, seed: int = 42, max_global_per_category: int = 512, synthetic_name_count: int = 50) -> None:
        self.seed = seed
        self.max_global_per_category = max_global_per_category
        self.synthetic_name_count = max(50, synthetic_name_count)

    def build(self, rows: list[dict[str, Any]], source_file: str | None = None) -> dict[str, Any]:
        rng = random.Random(self.seed)
        values: dict[str, list[str]] = {}
        for row in rows:
            for unit in _unit_rows(row):
                category = _category(unit.get("semantic_category"))
                raw = str(unit.get("raw_content") or "").strip()
                if raw and category not in TASK_GOAL_CATEGORIES:
                    values.setdefault(category, []).append(raw)
            gold = row.get("gold") or {}
            for candidate in [gold.get("correct_answer"), *(gold.get("options") or [])]:
                if candidate:
                    values.setdefault("diagnosis", []).append(str(candidate))
        synthetic_names = list(SYNTHETIC_NAMES[: self.synthetic_name_count])
        categories: dict[str, list[str]] = {
            "age": AGE_POOL,
            "gender": list(GENDER_POOL),
            "person_name": synthetic_names,
        }
        for category, category_values in values.items():
            unique: dict[str, str] = {}
            for value in category_values:
                unique.setdefault(normalize_text(value), value)
            pool = list(unique.values())
            rng.shuffle(pool)
            if category == "person_name":
                # Keep the fixed synthetic decoys and add observed names so every
                # target remains recoverable without shrinking the name pool.
                categories[category] = list(dict.fromkeys(
                    synthetic_names + pool
                ))[: self.max_global_per_category]
            else:
                categories[category] = pool[: self.max_global_per_category]
        categories.setdefault("symptom", [])
        for category in ("medical_history", "negated_medical_history", "medication", "allergy", "lab_result", "hospital", "date"):
            categories.setdefault(category, [])
        synthetic_category_decoys: dict[str, int] = {}
        for category, pool in categories.items():
            if category in TASK_GOAL_CATEGORIES:
                continue
            decoys = list(CATEGORY_DECOYS.get(category, ()))
            index = 1
            while len(pool) < 3:
                candidate = decoys.pop(0) if decoys else f"unknown_{category}_decoy_{index}"
                index += 1
                if normalize_text(candidate) not in {normalize_text(value) for value in pool}:
                    pool.append(candidate)
                    synthetic_category_decoys[category] = synthetic_category_decoys.get(category, 0) + 1
        return {
            "version": "pri_nlice_attack_pool_v1",
            "categories": categories,
            "metadata": {
                "seed": self.seed,
                "source_rows": len(rows),
                "source_file": source_file,
                "build_time_utc": datetime.now(timezone.utc).isoformat(),
                "max_global_per_category": self.max_global_per_category,
                "synthetic_name_count": len(synthetic_names),
                "person_name_pool_size": len(categories["person_name"]),
                "synthetic_name_pool": True,
                "candidate_pool_split": "unified_v0",
                "target_inclusion_strategy": "target_plus_deterministic_decoys",
                "hard_negative_strategy": "frequency_random_v0",
                "synthetic_category_decoys": synthetic_category_decoys,
                "pool_hash": stable_hash(categories),
            },
        }

    def build_split(
        self,
        rows: list[dict[str, Any]],
        *,
        calibration_ratio: float = 0.7,
        dataset_hash: str | None = None,
        source_file: str | None = None,
    ) -> dict[str, Any]:
        """Build decoys from calibration entities only, with stable entity splitting."""
        if not 0.0 < calibration_ratio < 1.0:
            raise ValueError("calibration_ratio must be in (0, 1)")
        split_by_entity: dict[str, str] = {}
        calibration_rows: list[dict[str, Any]] = []
        heldout_rows: list[dict[str, Any]] = []
        calibration_samples: set[str] = set()
        heldout_samples: set[str] = set()
        for row_index, row in enumerate(rows):
            sample_id = str(row.get("sample_id", row_index))
            calibration_units: list[dict[str, Any]] = []
            heldout_units: list[dict[str, Any]] = []
            for unit in _unit_rows(row):
                entity_id = str(unit.get("entity_group_id") or unit.get("mention_id") or unit.get("unit_id") or "")
                key = f"{sample_id}:{entity_id}" if not entity_id else entity_id
                fraction = int(stable_hash({"seed": self.seed, "entity": key})[:12], 16) / float(16**12)
                split = "calibration" if fraction < calibration_ratio else "heldout"
                existing = split_by_entity.setdefault(key, split)
                if existing != split:
                    raise AssertionError("entity split assignment changed")
                if split == "calibration":
                    calibration_units.append(unit)
                    calibration_samples.add(sample_id)
                else:
                    heldout_units.append(unit)
                    heldout_samples.add(sample_id)
            base_policy = dict(row.get("allocation_policy") or {})
            if calibration_units:
                # Pool decoys come only from calibration entity values. Gold
                # options are intentionally omitted here because a mixed row can
                # otherwise reintroduce a held-out entity target as a decoy.
                calibration_rows.append({**row, "gold": {}, "allocation_policy": {**base_policy, "allocated_units": calibration_units}})
            if heldout_units:
                heldout_rows.append({**row, "allocation_policy": {**base_policy, "allocated_units": heldout_units}})
        pool = self.build(calibration_rows, source_file=source_file)
        pool["version"] = "recoverability_candidate_pool_v2"
        pool["metadata"].update({
            "pool_id": stable_hash({"categories": pool["categories"], "seed": self.seed})[:16],
            "pool_version": "recoverability_candidate_pool_v2",
            "source_split": "calibration",
            "source_sample_count": len(calibration_samples),
            "source_entity_count": sum(value == "calibration" for value in split_by_entity.values()),
            "candidate_pool_split": "entity_stable_calibration_heldout_v1",
            "decoy_selection_strategy": "same_category_calibration_only_deterministic",
            "random_seed": self.seed,
            "dataset_hash": dataset_hash or stable_hash(rows),
            "split_hash": stable_hash(split_by_entity),
        })
        return {
            "calibration_pool": pool,
            "calibration_rows": calibration_rows,
            "heldout_rows": heldout_rows,
            "entity_splits": split_by_entity,
            "metadata": {
                "calibration_ratio": calibration_ratio,
                "calibration_sample_ids": sorted(calibration_samples),
                "heldout_sample_ids": sorted(heldout_samples),
                "split_hash": stable_hash(split_by_entity),
            },
        }

    @staticmethod
    def load(path: str | Path) -> dict[str, Any]:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("categories"), dict):
            raise ValueError("Invalid Audit-TIE candidate pool")
        return value

    def candidates_for(
        self,
        pool_data: dict[str, Any],
        category: str,
        target: str,
        options: list[str] | None = None,
        max_candidates: int = 32,
    ) -> list[str]:
        category_key = _category(category)
        if category_key == "suspected_diagnosis":
            category_key = "diagnosis"
        normalized_target = normalize_text(target)
        source = list(pool_data.get("categories", {}).get(category_key, []))
        if category_key in {"diagnosis", "suspected_diagnosis"} and options:
            source = list(options) + source
        if category_key == "age":
            try:
                age = int(re.search(r"\d+", target).group(0))
            except (AttributeError, ValueError):
                age = None
            if age is not None:
                neighbors = [str(value) for value in range(max(0, age - 3), min(100, age + 3) + 1)]
                source = neighbors + source
        if not source and target:
            source = [target]
        unique: dict[str, str] = {}
        unique[normalized_target] = str(target)
        for value in source:
            text = str(value).strip()
            if text:
                unique.setdefault(normalize_text(text), text)
        ordered = [unique.pop(normalized_target)] if normalized_target in unique else []
        decoys = list(unique.values())
        random.Random(f"{self.seed}:{category_key}:{normalized_target}").shuffle(decoys)
        ordered.extend(decoys[: max(0, max_candidates - len(ordered))])
        return ordered

    def candidates_for_with_metadata(
        self,
        pool_data: dict[str, Any],
        category: str,
        target: str,
        options: list[str] | None = None,
        max_candidates: int = 32,
    ) -> tuple[list[str], dict[str, Any]]:
        category_key = _category(category)
        source_values = pool_data.get("categories", {}).get(
            "diagnosis" if category_key == "suspected_diagnosis" else category_key, []
        )
        target_was_present = normalize_text(target) in {normalize_text(value) for value in source_values}
        candidates = self.candidates_for(
            pool_data, category, target, options=options, max_candidates=max_candidates,
        )
        metadata = {
            "pool_id": pool_data.get("metadata", {}).get("pool_id"),
            "pool_version": pool_data.get("version"),
            "source_split": pool_data.get("metadata", {}).get("source_split"),
            "category": category_key,
            "candidate_count": len(candidates),
            "max_candidates": max_candidates,
            "target_injected_for_evaluation": bool(target and not target_was_present),
            "decoy_selection_strategy": pool_data.get("metadata", {}).get("decoy_selection_strategy"),
            "random_seed": self.seed,
            "dataset_hash": pool_data.get("metadata", {}).get("dataset_hash"),
            "candidate_set_hash": stable_hash([normalize_text(value) for value in candidates]),
        }
        return candidates, metadata


def write_candidate_pool(path: str | Path, pool: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")
