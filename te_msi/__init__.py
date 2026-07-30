"""TE-MSI: Task-driven True Exposure-aware Minimum Sufficient Information.

Chapter 3.1–3.3 — Information Unit Parsing, Encoding, and Task Dependency Learning.

Lightweight imports are available at package level.
Heavy modules (encoders, models, training) should be imported explicitly
from their sub-packages.
"""

from te_msi.parser.ner_llm_parser import (
    LLMClient,
    NERLLMInformationParser,
    TransformersLLMClient,
)
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_parser import RuleBasedTaskParser
from te_msi.parser.task_semantic_parser import RuleBasedTaskSemanticParser
from te_msi.allocation.actions import InformationAction
from te_msi.schemas import InformationUnit, Task

# Deprecated public alias preserved for historical imports.
Action = InformationAction

__all__ = [
    # Schemas
    "Action",
    "InformationAction",
    "InformationUnit",
    "Task",
    # Parser
    "LLMClient",
    "NERLLMInformationParser",
    "RuleBasedTaskParser",
    "RuleBasedTaskSemanticParser",
    "RuleInformationParser",
    "TransformersLLMClient",
]
