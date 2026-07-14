import ast
from pathlib import Path
from te_msi.exposure.recoverability_registry import RECOVERABILITY_STRATEGY_REGISTRY, resolve_recoverability_strategy


def test_every_runtime_transform_strategy_is_registered():
    tree=ast.parse(Path("te_msi/allocation/transforms.py").read_text())
    found=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="_metadata" and len(node.args)>=3 and isinstance(node.args[2],ast.Constant): found.add(node.args[2].value)
        if isinstance(node,ast.Assign):
            targets=[]
            for target in node.targets:
                targets.extend(target.elts if isinstance(target,ast.Tuple) else [target])
            if any(isinstance(target,ast.Name) and target.id=="strategy" for target in targets) and isinstance(node.value,ast.Constant): found.add(node.value.value)
    assert found <= set(RECOVERABILITY_STRATEGY_REGISTRY)
    assert resolve_recoverability_strategy("never_seen")[0] is None
