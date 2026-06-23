from __future__ import annotations

from te_msi.schemas import Action, InformationUnit

ACTION_DIRECT_EXPOSURE = {
    Action.LOCAL: 0.0,
    Action.ABSTRACT: 0.3,
    Action.OBFUSCATE: 0.5,
    Action.CLOUD: 1.0,
}

ACTION_RECONSTRUCTION_EXPOSURE = {
    Action.LOCAL: 0.0,
    Action.ABSTRACT: 0.25,
    Action.OBFUSCATE: 0.45,
    Action.CLOUD: 1.0,
}

ACTION_SEMANTIC_EXPOSURE = {
    Action.LOCAL: 0.0,
    Action.ABSTRACT: 0.35,
    Action.OBFUSCATE: 0.55,
    Action.CLOUD: 1.0,
}

ACTION_INFERENCE_EXPOSURE = {
    Action.LOCAL: 0.05,
    Action.ABSTRACT: 0.20,
    Action.OBFUSCATE: 0.30,
    Action.CLOUD: 0.80,
}


def compute_unit_exposure(unit: InformationUnit, action: Action) -> dict[str, float]:
    ell_dir = ACTION_DIRECT_EXPOSURE[action]
    ell_rec = ACTION_RECONSTRUCTION_EXPOSURE[action]
    ell_sem = ACTION_SEMANTIC_EXPOSURE[action]
    ell_inf = ACTION_INFERENCE_EXPOSURE[action] * unit.rarity
    ell_total = unit.sensitivity * (ell_dir + 0.25 * ell_rec + 0.25 * ell_sem + 0.25 * ell_inf)
    return {
        "ell_dir": ell_dir,
        "ell_rec": ell_rec,
        "ell_sem": ell_sem,
        "ell_inf": ell_inf,
        "ell_total": ell_total,
    }
