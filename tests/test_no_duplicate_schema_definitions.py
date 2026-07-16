import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def definitions(class_name):
    found = []
    for path in (ROOT / "te_msi").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                found.append(path.relative_to(ROOT).as_posix())
    return found


def test_single_action_and_cloud_observation_definitions() -> None:
    assert definitions("InformationAction") == ["te_msi/allocation/actions.py"]
    assert definitions("CloudObservation") == ["te_msi/allocation/schemas.py"]
    assert not definitions("Action")


def test_no_duplicate_alias_table_or_formal_cloud_action() -> None:
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "te_msi").rglob("*.py")
    )
    assert "ACTION_ALIASES" not in sources
    assert "Action.CLOUD" not in sources


def test_legacy_request_functions_are_wrappers() -> None:
    pipeline = (ROOT / "te_msi/pipeline/te_msi_pipeline.py").read_text(encoding="utf-8")
    comparison = (ROOT / "te_msi/pipeline/action_comparison.py").read_text(encoding="utf-8")
    assert "CloudRequestBuilder().build(" in pipeline
    assert "CloudRequestBuilder().build(" in comparison
    assert "def _build_source_reconstructed" not in comparison
