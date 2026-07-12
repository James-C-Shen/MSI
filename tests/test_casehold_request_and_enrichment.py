from __future__ import annotations

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit
from te_msi.dependency.runtime_enricher import RuntimeDependencyEnricher
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request


def test_casehold_request_contains_options_and_answer_format() -> None:
    prompt = "Context before <HOLDING> context after."
    unit = AllocatedInformationUnit(
        unit_id="I1",
        raw_content="<HOLDING>",
        semantic_category="holding_slot",
        privacy_risk=0.0,
        task_dependency=0.95,
        action=InformationAction.RETAIN,
        transformed_content="<HOLDING>",
        visible_to_cloud=True,
        span=[15, 24],
    )
    request = build_source_reconstructed_cloud_request(
        prompt,
        {"task_type": "legal_holding_selection"},
        [unit],
        "Select the holding.",
        dataset="casehold",
        options=["holding A", "holding B"],
    )
    assert "A. holding A" in request
    assert "B. holding B" in request
    assert "FINAL ANSWER: <LETTER>" in request


def test_runtime_enricher_adds_nonzero_prior_scores_after_parser() -> None:
    enricher = RuntimeDependencyEnricher(mode="prior")
    task = {
        "task_id": "casehold-1",
        "task_type": "legal_holding_selection",
        "instruction": "Select the legal holding.",
        "domain": "legal",
    }
    units, diagnostics = enricher.enrich(
        task,
        "A rule supports <HOLDING>.",
        [
            {
                "id": "I1",
                "raw_content": "<HOLDING>",
                "span": [15, 24],
                "semantic_category": "holding_slot",
                "role": "target_slot",
                "privacy_risk": 0.0,
                "task_dependency": 0.0,
                "source": ["casehold_marker"],
            }
        ],
        dataset="casehold",
    )
    assert diagnostics["backend"] == "rule_prior"
    assert units[0]["privacy_risk"] > 0.0
    assert units[0]["task_dependency"] == 0.95
    assert units[0]["metadata"]["dependency_enrichment"]["backend"] == "rule_prior"
