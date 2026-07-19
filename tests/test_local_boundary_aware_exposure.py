from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import combine_unit_exposure


def _score(config, direct=0.0, indirect=0.0, recovery=0.0):
    return combine_unit_exposure("local", direct, recovery, 0.0, indirect, config)


def test_boundary_aware_local_respects_request_boundary():
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="diagnostic_only",
    )
    assert _score(config) == 0.0
    assert _score(config, direct=1.0) == 1.0
    # Indirect inference remains audit-only and is excluded from main TIE.
    assert _score(config, indirect=0.4) == 0.0


def test_legacy_local_also_excludes_indirect_inference_from_main_tie():
    config = FastTIEConfig(recoverability_mode="legacy_v1")
    assert _score(config, indirect=0.2) == 0.0
    assert _score(config, direct=1.0, indirect=0.2, recovery=1.0) == 1.0
