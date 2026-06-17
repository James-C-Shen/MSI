from __future__ import annotations

import argparse
import json
from pathlib import Path

from msi_platform.dataset import JsonlInformationDataset
from msi_platform.mdp_training import TabularMDPTrainer
from msi_platform.rl import LinearPolicy, PolicyGradientTrainer, RewardConfig


def run_training(
    dataset_path: str | Path,
    algorithm: str = "reinforce",
    epochs: int = 200,
    seed: int = 0,
    learning_rate: float = 0.08,
    exposure_weight: float = 0.8,
    threshold_penalty: float = 2.0,
    output_path: str | Path | None = None,
) -> dict[str, float]:
    examples = list(JsonlInformationDataset(dataset_path))
    if algorithm == "q_learning":
        return _run_q_learning(
            examples=examples,
            epochs=epochs,
            seed=seed,
            learning_rate=learning_rate,
            output_path=output_path,
        )
    if algorithm != "reinforce":
        raise ValueError(f"Unsupported training algorithm: {algorithm}")

    policy = LinearPolicy(seed=seed)
    trainer = PolicyGradientTrainer(
        policy=policy,
        reward_config=RewardConfig(
            exposure_weight=exposure_weight,
            threshold_penalty=threshold_penalty,
        ),
        learning_rate=learning_rate,
        seed=seed,
    )
    before = trainer.evaluate(examples)
    history = trainer.train(examples, epochs=epochs)
    after = trainer.evaluate(examples)

    summary = {
        "algorithm": "reinforce",
        "num_examples": after["num_examples"],
        "epochs": float(epochs),
        "average_reward_before": before["average_reward"],
        "average_reward_after": after["average_reward"],
        "last_sampled_average_reward": history[-1]["average_reward"] if history else before["average_reward"],
    }

    if output_path:
        payload = {
            "summary": summary,
            "weights": policy.to_dict(),
            "history": history,
        }
        Path(output_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def _run_q_learning(
    examples,
    epochs: int,
    seed: int,
    learning_rate: float,
    output_path: str | Path | None,
) -> dict[str, float]:
    trainer = TabularMDPTrainer(learning_rate=learning_rate, seed=seed)
    before = trainer.evaluate(examples)
    history = trainer.train(examples, episodes=epochs)
    after = trainer.evaluate(examples)
    summary = {
        "algorithm": "q_learning",
        "num_examples": after["num_examples"],
        "epochs": float(epochs),
        "average_reward_before": before["average_reward"],
        "average_reward_after": after["average_reward"],
        "last_sampled_average_reward": history[-1]["average_reward"] if history else before["average_reward"],
    }
    if output_path:
        payload = {
            "summary": summary,
            "q_values": {
                f"{category}:{risk_bucket}": values
                for (category, risk_bucket), values in trainer.q.items()
            },
            "history": history,
        }
        Path(output_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an MSI information-selection policy.")
    parser.add_argument("dataset", help="Path to JSONL training data.")
    parser.add_argument("--algorithm", choices=["reinforce", "q_learning"], default="reinforce")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--exposure-weight", type=float, default=0.8)
    parser.add_argument("--threshold-penalty", type=float, default=2.0)
    parser.add_argument("--output", help="Optional JSON path for trained weights and history.")
    args = parser.parse_args()

    summary = run_training(
        dataset_path=args.dataset,
        algorithm=args.algorithm,
        epochs=args.epochs,
        seed=args.seed,
        learning_rate=args.learning_rate,
        exposure_weight=args.exposure_weight,
        threshold_penalty=args.threshold_penalty,
        output_path=args.output,
    )
    print(
        "algorithm={algorithm}\texamples={num_examples:.0f}\tepochs={epochs:.0f}\t"
        "reward_before={average_reward_before:.4f}\t"
        "reward_after={average_reward_after:.4f}".format(**summary)
    )


if __name__ == "__main__":
    main()
