from scripts.run_recoverability_three_channel_audit import build_parser


def test_three_channel_cli_resolves_required_protocol_arguments():
    args = build_parser().parse_args([
        "--input", "input.jsonl", "--output-dir", "out", "--model-path", "model",
        "--attacker-profile", "medqa_option_aware_white_box_v3", "--locator-mode", "masked_source",
        "--candidate-count", "8", "--device", "cpu", "--dtype", "fp32", "--max-targets", "10",
    ])
    assert args.attacker_profile.endswith("_v3")
    assert args.locator_mode == "masked_source"
    assert args.candidate_count == 8
    assert args.max_targets == 10


def test_three_channel_cli_accepts_primary_gbt_partition_and_batch_size():
    args = build_parser().parse_args([
        "--input", "rows.jsonl", "--output-dir", "out", "--model-path", "model",
        "--candidate-pools", "pool.json", "--split-artifact", "split.json",
        "--split", "student_test", "--candidate-count", "16", "--attacker-batch-size", "1",
    ])
    assert args.split == "student_test"
    assert args.attacker_batch_size == 1
