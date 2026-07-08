"""Constrained action search interface and bootstrap placeholder.

Provides a base class for allocation search (Beam Search / MCTS / RL) and
a bootstrap rule-based placeholder that ensures the pipeline runs end-to-end.
"""

from __future__ import annotations

from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.schemas import (
    ActionCandidate,
    AllocatedInformationUnit,
    AllocationPolicy,
)
from te_msi.allocation.utility_estimator import BaseUtilityEstimator


class BaseConstrainedActionSearcher:
    """Abstract interface for constrained action search.

    TODO: Replace with Beam Search / MCTS / constrained optimization.
    """

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
    ) -> AllocationPolicy:
        """Search for an allocation policy that minimizes exposure subject to utility ≥ threshold."""
        raise NotImplementedError


class BootstrapConstrainedActionSearcher(BaseConstrainedActionSearcher):
    """Rule-based bootstrap policy for initial pipeline integration.

    This is NOT a final optimization algorithm. It applies simple heuristics:

    - identity (person_name, phone, id_doc, address) → Local
    - task_goal → Retain
    - high dependency (≥ 0.70) → Retain
    - medium dependency (0.35 – 0.70) → Obfuscate
    - low dependency (< 0.35) → Local

    TODO: Replace with Beam Search / MCTS / constrained optimization.
    """

    # ------------------------------------------------------------------
    # Categories that should always stay local
    # ------------------------------------------------------------------
    IDENTITY_CATEGORIES: set[str] = {"person_name", "phone", "id_doc", "address"}
    TASK_GOAL_CATEGORY: str = "task_goal"

    # ------------------------------------------------------------------
    # Thresholds
    # ------------------------------------------------------------------
    HIGH_DEPENDENCY_THRESHOLD: float = 0.70
    MEDIUM_DEPENDENCY_THRESHOLD: float = 0.35

    def _select_action(
        self, unit: dict[str, Any]
    ) -> InformationAction:
        """Apply bootstrap rules to select a single action for one unit."""
        category = str(unit.get("semantic_category", "unknown"))
        dependency = float(unit.get("task_dependency", unit.get("dependency", 0.0)))

        # Identity → Local
        if category in self.IDENTITY_CATEGORIES:
            return InformationAction.LOCAL

        # Task goal → Retain
        if category == self.TASK_GOAL_CATEGORY:
            return InformationAction.RETAIN

        # High dependency → Retain
        if dependency >= self.HIGH_DEPENDENCY_THRESHOLD:
            return InformationAction.RETAIN

        # Medium dependency → Obfuscate
        if dependency >= self.MEDIUM_DEPENDENCY_THRESHOLD:
            return InformationAction.OBFUSCATE

        # Low dependency → Local
        return InformationAction.LOCAL

    def _get_transformed_content(
        self,
        unit: dict[str, Any],
        action: InformationAction,
        candidates: dict[str, list[ActionCandidate]],
    ) -> str | None:
        """Resolve transformed content from the candidate set."""
        unit_id = str(unit.get("id", ""))
        unit_candidates = candidates.get(unit_id, [])
        raw_content = str(unit.get("raw_content", ""))

        for c in unit_candidates:
            if c.action == action:
                return c.transformed_content

        # Fallback (should not normally be reached)
        if action == InformationAction.RETAIN:
            return raw_content
        return None

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
    ) -> AllocationPolicy:
        """Execute bootstrap rule-based allocation search."""
        allocated_units: list[AllocatedInformationUnit] = []

        for unit in units:
            unit_id = str(unit.get("id", ""))
            raw_content = str(unit.get("raw_content", ""))
            category = str(unit.get("semantic_category", "unknown"))
            privacy_risk = float(unit.get("privacy_risk", 0.0))
            task_dependency = float(unit.get("task_dependency", unit.get("dependency", 0.0)))
            span = unit.get("span")

            action = self._select_action(unit)
            transformed = self._get_transformed_content(unit, action, candidates)

            allocated_units.append(
                AllocatedInformationUnit(
                    unit_id=unit_id,
                    raw_content=raw_content,
                    semantic_category=category,
                    privacy_risk=privacy_risk,
                    task_dependency=task_dependency,
                    action=action,
                    transformed_content=transformed,
                    visible_to_cloud=(action != InformationAction.LOCAL),
                    span=span,
                )
            )

        # Build policy
        policy = AllocationPolicy(
            name="bootstrap_rule_based_placeholder",
            allocated_units=allocated_units,
            metadata={
                "search_algorithm": "bootstrap_rule_based_placeholder",
                "utility_threshold": utility_threshold,
            },
        )

        # Construct cloud observation and estimate exposure / utility
        cloud_obs = CloudObservationBuilder().build(task, allocated_units)
        exposure = exposure_estimator.estimate(cloud_obs, policy)
        utility = utility_estimator.estimate(cloud_obs, policy)
        policy.exposure = exposure
        policy.utility = utility

        # Check constraint
        if utility.utility < utility_threshold:
            policy.metadata["utility_constraint_satisfied"] = False
            policy.metadata["note"] = "Bootstrap searcher does not optimize constraints yet."
        else:
            policy.metadata["utility_constraint_satisfied"] = True

        return policy
