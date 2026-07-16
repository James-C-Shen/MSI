from scripts.summarize_action_distribution import summarize_rows


def _row(dataset, status, actions):
    return {
        "status": "ok",
        "dataset": dataset,
        "msi_status": status,
        "allocation_policy": {
            "allocated_units": [
                {"unit_id": f"I{index}", "action": action}
                for index, action in enumerate(actions, 1)
            ]
        },
    }


def test_action_distribution_uses_selected_policy_iu_denominator():
    summary = summarize_rows([
        _row("medqa", "approximate", ["local", "abstract", "retain"]),
        _row("wildchat", "infeasible", ["local", "obfuscate"]),
    ])
    overall = summary["overall"]
    assert overall["total_information_units"] == 5
    assert overall["action_counts"] == {
        "local": 2, "abstract": 1, "obfuscate": 1, "retain": 1,
    }
    assert overall["action_proportions"]["local"] == 0.4
    assert overall["cloud_participation_rate"] == 0.6
    assert summary["by_dataset"]["medqa"]["total_information_units"] == 3
