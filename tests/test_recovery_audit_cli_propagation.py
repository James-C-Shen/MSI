from argparse import Namespace

import pytest

from scripts.run_recoverability_audit import build_command
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile


def test_wrapper_propagates_profile_split_and_candidate_count():
    args = Namespace(
        input="in.jsonl", output_dir="out", candidate_pool="pool.json",
        model_path="model", device="cpu", dtype="fp32", candidate_count=8,
        attacker_profile="medqa_option_aware_white_box_v2", split="heldout",
        recovery_calibration=None, limit=3, sample_ids=["s1"], resume=True,
    )
    command = build_command(args)
    assert command[command.index("--attacker-profile") + 1] == args.attacker_profile
    assert command[command.index("--split") + 1] == "heldout"
    assert command[command.index("--max-candidates") + 1] == "8"


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown attacker"):
        get_attacker_knowledge_profile("not-a-profile")
