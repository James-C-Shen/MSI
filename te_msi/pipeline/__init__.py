"""TE-MSI pipeline module.

End-to-end TE-MSI inference pipeline: parsing, allocation, cloud inference,
and local result fusion.
"""

from te_msi.pipeline.te_msi_pipeline import (
    TEMSIPipeline,
    build_minimal_cloud_request,
    parse_prompt_with_existing_pipeline,
)
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.result_fusion import (
    build_local_refinement_prompt,
    fuse_with_local_model,
)

__all__ = [
    "TEMSIPipeline",
    "build_minimal_cloud_request",
    "parse_prompt_with_existing_pipeline",
    "HFChatModelClient",
    "build_local_refinement_prompt",
    "fuse_with_local_model",
]
