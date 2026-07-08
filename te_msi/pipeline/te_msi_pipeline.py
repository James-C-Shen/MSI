"""TE-MSI end-to-end pipeline.

Orchestrates:
1. Parse prompt using existing inference pipeline
2. Generate action candidates
3. Bootstrap action search
4. Build cloud observation
5. Construct minimal cloud request
6. Run cloud model inference (Llama 3 8B)
7. Run local refinement (Qwen 2.5 7B)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.run_inference import run_inference_core  # noqa: E402

from te_msi.allocation.actions import InformationAction  # noqa: E402
from te_msi.allocation.candidate_generator import ActionCandidateGenerator  # noqa: E402
from te_msi.allocation.cloud_observation import CloudObservationBuilder  # noqa: E402
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator  # noqa: E402
from te_msi.allocation.schemas import (  # noqa: E402
    AllocationPolicy,
    CloudObservation,
    TEMSIPipelineResult,
)
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher  # noqa: E402
from te_msi.allocation.utility_estimator import PlaceholderUtilityEstimator  # noqa: E402
from te_msi.pipeline.model_client import HFChatModelClient  # noqa: E402
from te_msi.pipeline.result_fusion import (  # noqa: E402
    build_local_refinement_prompt,
    fuse_with_local_model,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reusable parse helper – delegates to the existing run_inference pipeline
# ---------------------------------------------------------------------------


def parse_prompt_with_existing_pipeline(
    prompt: str,
    task_type: str,
    instruction: str,
    checkpoint_dir: str,
    backbone_path: str,
    device: str = "cuda",
    domain: str = "auto",
    debug_domain: bool = False,
    debug_calibration: bool = False,
) -> dict[str, Any]:
    """Run the existing inference parse+dependency pipeline and return structured output.

    Returns:
        dict with keys ``task``, ``prompt``, ``information_units``.
    """
    return run_inference_core(
        prompt=prompt,
        task_type=task_type,
        instruction=instruction,
        checkpoint_dir=checkpoint_dir,
        backbone_path=backbone_path,
        device=device,
        domain=domain,
        debug_domain=debug_domain,
        debug_calibration=debug_calibration,
    )


# ---------------------------------------------------------------------------
# Minimal cloud request builder
# ---------------------------------------------------------------------------


def build_minimal_cloud_request(
    cloud_observation: CloudObservation,
    original_instruction: str,
) -> str:
    """Build the prompt for the cloud model using only visible information units.

    No local/hidden content is included. If no units are visible, a minimal
    prompt is still constructed.
    """
    task = cloud_observation.task
    task_type = task.get("task_type", task.get("type", "unknown"))
    visible_units = cloud_observation.visible_information_units

    # Instruction line
    lines = [
        "You are a cloud LLM helping with the following task.",
        "",
        f"Task type: {task_type}",
        f"Instruction: {original_instruction}",
        "",
    ]

    # Visible information units
    if visible_units:
        lines.append(
            "You can only use the following visible information units. "
            "Some information may be abstracted or obfuscated for privacy."
        )
        lines.append("")
        lines.append("Visible information:")
        for i, vu in enumerate(visible_units, 1):
            category = vu.get("semantic_category", "unknown")
            content = vu.get("content", "")
            lines.append(f"{i}. [{category}] {content}")
    else:
        lines.append(
            "No visible information units are available. "
            "Please complete the task based on your general knowledge."
        )

    lines.append("")
    lines.append(
        "Please complete the task using only the visible information above. "
        "If critical information is missing, state the uncertainty and "
        "provide the best possible answer."
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------


class TEMSIPipeline:
    """End-to-end TE-MSI inference pipeline."""

    def __init__(
        self,
        checkpoint_dir: str,
        backbone_path: str,
        cloud_model_path: str,
        local_model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        utility_threshold: float = 0.8,
        debug_domain: bool = False,
        debug_calibration: bool = False,
        dry_run: bool = False,
        skip_local_refine: bool = False,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.backbone_path = backbone_path
        self.cloud_model_path = cloud_model_path
        self.local_model_path = local_model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.utility_threshold = utility_threshold
        self.debug_domain = debug_domain
        self.debug_calibration = debug_calibration
        self.dry_run = dry_run
        self.skip_local_refine = skip_local_refine

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        task_type: str,
        instruction: str,
        domain: str = "auto",
    ) -> TEMSIPipelineResult:
        """Execute the full TE-MSI pipeline."""
        # 1. Parse using existing pipeline
        parsed = parse_prompt_with_existing_pipeline(
            prompt=prompt,
            task_type=task_type,
            instruction=instruction,
            checkpoint_dir=self.checkpoint_dir,
            backbone_path=self.backbone_path,
            device=self.device,
            domain=domain,
            debug_domain=self.debug_domain,
            debug_calibration=self.debug_calibration,
        )
        task = parsed["task"]
        units = parsed["information_units"]

        # 2. Generate action candidates
        candidates = ActionCandidateGenerator().generate(units, task)

        # 3-4. Bootstrap search
        searcher = BootstrapConstrainedActionSearcher()
        exposure_estimator = PlaceholderExposureEstimator()
        utility_estimator = PlaceholderUtilityEstimator()
        policy = searcher.search(
            task=task,
            units=units,
            candidates=candidates,
            exposure_estimator=exposure_estimator,
            utility_estimator=utility_estimator,
            utility_threshold=self.utility_threshold,
        )

        # 5. Cloud observation
        cloud_obs = CloudObservationBuilder().build(
            task=task, allocated_units=policy.allocated_units
        )

        # 6. Minimal cloud request
        minimal_cloud_request = build_minimal_cloud_request(
            cloud_observation=cloud_obs,
            original_instruction=instruction,
        )

        # 7. Cloud inference
        if self.dry_run:
            cloud_response = "[DRY_RUN] Cloud inference skipped."
            final_response = "[DRY_RUN] Local refinement skipped."
        else:
            # --- Cloud model ---
            logger.info("Loading cloud model: %s", self.cloud_model_path)
            cloud_model = HFChatModelClient(
                model_path=self.cloud_model_path,
                device=self.device,
                torch_dtype=self.torch_dtype,
            )
            try:
                cloud_response = cloud_model.generate(minimal_cloud_request)
            finally:
                cloud_model.unload()
                logger.info("Cloud model unloaded.")

            # --- Local refiner ---
            if self.skip_local_refine:
                final_response = cloud_response
            else:
                logger.info("Loading local model: %s", self.local_model_path)
                local_model = HFChatModelClient(
                    model_path=self.local_model_path,
                    device=self.device,
                    torch_dtype=self.torch_dtype,
                )
                try:
                    final_response = fuse_with_local_model(
                        local_model_client=local_model,
                        original_prompt=prompt,
                        task=task,
                        information_units=units,
                        allocation_policy=policy,
                        cloud_response=cloud_response,
                    )
                finally:
                    local_model.unload()
                    logger.info("Local model unloaded.")

        # 8. Build action candidates summary for output
        candidates_summary: dict[str, Any] = {}
        for uid, cands in candidates.items():
            candidates_summary[uid] = [c.to_dict() for c in cands]

        # 9. Assemble result
        return TEMSIPipelineResult(
            task=task,
            prompt=prompt,
            information_units=units,
            allocation_policy=policy.to_dict(),
            cloud_observation=cloud_obs.to_dict(),
            minimal_cloud_request=minimal_cloud_request,
            cloud_response=cloud_response,
            final_response=final_response,
            metadata={
                "cloud_model_path": self.cloud_model_path,
                "local_model_path": self.local_model_path,
                "dry_run": self.dry_run,
                "skip_local_refine": self.skip_local_refine,
                "utility_threshold": self.utility_threshold,
            },
        )
