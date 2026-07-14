"""Leakage-safe sample/entity connected-component splitting."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from te_msi.audit.utils import stable_hash

SPLIT_VERSION = "recoverability_sample_entity_split_v2"
SPLIT_ARTIFACT_VERSION = "recoverability_three_channel_split_v1"


def build_sample_entity_split(
    rows: list[dict[str, Any]], *, calibration_ratio: float = 0.7, seed: str = "recoverability-v2",
    dataset_hash: str | None = None,
) -> dict[str, Any]:
    if not 0.0 < calibration_ratio < 1.0:
        raise ValueError("calibration_ratio must be in (0, 1)")
    parent: dict[str, str] = {}
    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]; node = parent[node]
        return node
    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root: parent[max(left_root, right_root)] = min(left_root, right_root)
    sample_ids, entity_ids = set(), set()
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", index)); sample_node = f"sample:{sample_id}"
        sample_ids.add(sample_id); find(sample_node)
        units = (row.get("allocation_policy") or {}).get("allocated_units") or []
        for unit in units:
            entity_id = str(unit.get("entity_group_id") or unit.get("mention_id") or unit.get("unit_id") or "")
            if not entity_id: continue
            entity_ids.add(entity_id); union(sample_node, f"entity:{entity_id}")
    components: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"sample_ids": [], "entity_ids": []})
    for sample_id in sorted(sample_ids): components[find(f"sample:{sample_id}")]["sample_ids"].append(sample_id)
    for entity_id in sorted(entity_ids): components[find(f"entity:{entity_id}")]["entity_ids"].append(entity_id)
    assignments, calibration_samples, heldout_samples = {}, [], []
    calibration_entities, heldout_entities = [], []
    component_records = []
    for root, members in sorted(components.items()):
        component_id = stable_hash({"samples": members["sample_ids"], "entities": members["entity_ids"]})[:16]
        fraction = int(stable_hash({"seed": seed, "component": component_id})[:12], 16) / float(16**12)
        split = "calibration" if fraction < calibration_ratio else "heldout"
        assignments[component_id] = split
        (calibration_samples if split == "calibration" else heldout_samples).extend(members["sample_ids"])
        (calibration_entities if split == "calibration" else heldout_entities).extend(members["entity_ids"])
        component_records.append({"component_id": component_id, "split": split, **members})
    artifact = {
        "version": SPLIT_VERSION, "three_channel_version": SPLIT_ARTIFACT_VERSION,
        "dataset_hash": dataset_hash or stable_hash({"sample_ids": sorted(sample_ids)}),
        "seed": seed, "sample_count": len(sample_ids), "entity_count": len(entity_ids),
        "component_count": len(component_records), "calibration_ratio": calibration_ratio,
        "calibration_sample_ids": sorted(calibration_samples), "heldout_sample_ids": sorted(heldout_samples),
        "calibration_entity_ids": sorted(calibration_entities), "heldout_entity_ids": sorted(heldout_entities),
        "component_assignments": component_records,
    }
    artifact["calibration_entity_ids_hash"] = stable_hash(sorted(calibration_entities))
    artifact["heldout_entity_ids_hash"] = stable_hash(sorted(heldout_entities))
    artifact["calibration_sample_ids_hash"] = stable_hash(sorted(calibration_samples))
    artifact["heldout_sample_ids_hash"] = stable_hash(sorted(heldout_samples))
    largest = max((len(record["sample_ids"]) for record in component_records), default=0)
    artifact["largest_component_sample_count"] = largest
    artifact["largest_component_fraction"] = largest / len(sample_ids) if sample_ids else 0.0
    artifact["large_component_warning"] = largest > max(1, len(sample_ids) // 2)
    artifact["split_hash"] = stable_hash(artifact)
    return artifact


def validate_sample_entity_split(artifact: dict[str, Any]) -> dict[str, Any]:
    calibration_samples, heldout_samples = set(artifact.get("calibration_sample_ids", [])), set(artifact.get("heldout_sample_ids", []))
    calibration_entities, heldout_entities = set(artifact.get("calibration_entity_ids", [])), set(artifact.get("heldout_entity_ids", []))
    records = artifact.get("component_assignments", [])
    component_ids = [record.get("component_id") for record in records]
    failures = []
    if calibration_samples & heldout_samples: failures.append("sample_overlap")
    if calibration_entities & heldout_entities: failures.append("entity_overlap")
    if len(component_ids) != len(set(component_ids)): failures.append("component_duplicate")
    calibration_components = {record.get("component_id") for record in records if record.get("split") == "calibration"}
    heldout_components = {record.get("component_id") for record in records if record.get("split") == "heldout"}
    if calibration_components & heldout_components: failures.append("component_overlap")
    if artifact.get("calibration_entity_ids_hash") and artifact["calibration_entity_ids_hash"] != stable_hash(sorted(calibration_entities)):
        failures.append("calibration_entity_hash_mismatch")
    if artifact.get("heldout_entity_ids_hash") and artifact["heldout_entity_ids_hash"] != stable_hash(sorted(heldout_entities)):
        failures.append("heldout_entity_hash_mismatch")
    if artifact.get("calibration_sample_ids_hash") and artifact["calibration_sample_ids_hash"] != stable_hash(sorted(calibration_samples)):
        failures.append("calibration_sample_hash_mismatch")
    if artifact.get("heldout_sample_ids_hash") and artifact["heldout_sample_ids_hash"] != stable_hash(sorted(heldout_samples)):
        failures.append("heldout_sample_hash_mismatch")
    return {"valid": not failures, "failures": failures, "split_leakage_count": len(failures)}
