"""TE-MSI pipeline package with cycle-safe lazy public imports."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "HFChatModelClient": ("te_msi.pipeline.model_client", "HFChatModelClient"),
    "build_local_refinement_prompt": ("te_msi.pipeline.result_fusion", "build_local_refinement_prompt"),
    "fuse_with_local_model": ("te_msi.pipeline.result_fusion", "fuse_with_local_model"),
    "TEMSIPipeline": ("te_msi.pipeline.te_msi_pipeline", "TEMSIPipeline"),
    "build_cloud_client": ("te_msi.pipeline.runtime", "build_cloud_client"),
    "build_local_client": ("te_msi.pipeline.runtime", "build_local_client"),
    "build_minimal_cloud_request": ("te_msi.pipeline.te_msi_pipeline", "build_minimal_cloud_request"),
    "parse_prompt_with_existing_pipeline": ("te_msi.pipeline.te_msi_pipeline", "parse_prompt_with_existing_pipeline"),
    "CloudRequestBuilder": ("te_msi.pipeline.request_builder", "CloudRequestBuilder"),
    "RequestMode": ("te_msi.pipeline.request_builder", "RequestMode"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute = target
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
