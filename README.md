# MSI Experiment Platform

This repository contains a runnable prototype for Task-driven Minimum Information Exposure (MSI) in cloud-edge LLM inference.

## What It Does

The platform parses a prompt into semantic information units, estimates each unit's task utility and privacy risk, selects or transforms information before upload, and compares simple baselines with reinforcement-learning policies.

Implemented methods:

- `full_upload`: uploads every parsed information unit.
- `sensitive_redaction`: removes identity and institution units.
- `msi`: greedily selects low-exposure units until the task utility threshold is met.
- `reinforce`: a lightweight binary upload policy.
- `q_learning`: a paper-style MDP baseline with four actions.

## Run the Basic Experiment

```powershell
conda run -n prism python -m msi_platform.cli examples/medical_examples.jsonl
```

Export results:

```powershell
conda run -n prism python -m msi_platform.cli examples/medical_examples.jsonl --output results/metrics.json
```

## Train an RL Policy

The MDP environment follows the paper structure:

- State: `(task, selected information units, remaining information units)`.
- Action: `LOCAL`, `ABSTRACT`, `OBFUSCATE`, or `CLOUD`.
- Reward: `alpha * utility - beta * privacy - gamma * communication`.
- Utility: produced by a pluggable utility function over the cloud response.
- Privacy: risk-weighted exposure with action multipliers.
- Communication: uploaded prompt length.

Run the dependency-free MDP baseline:

```powershell
conda run -n prism python -m msi_platform.train examples/rl_training_examples.jsonl --algorithm q_learning --epochs 300 --seed 7 --output q_policy.json
```

Run the older REINFORCE prototype:

```powershell
conda run -n prism python -m msi_platform.train examples/rl_training_examples.jsonl --algorithm reinforce --epochs 250 --seed 7 --output trained_policy.json
```

Training data is JSONL. Each record can provide explicit information units:

```json
{"id":"train-med-001","task":"treatment_advice","description":"generate treatment advice","utility_threshold":0.75,"prompt":"...","units":[{"unit_id":"u1","category":"disease","text":"hiv","task_utility":0.45,"privacy_risk":0.35}]}
```

If `units` is omitted, the dataset loader falls back to the rule-based prompt parser. This keeps the interface ready for annotated datasets while still allowing quick local experiments.

## PPO Integration Hook

The core project does not require Gymnasium or Stable-Baselines3, but it includes a wrapper for future PPO experiments:

- `msi_platform.environment.InformationEnv` is the paper-style MDP.
- `msi_platform.gym_wrapper.ObservationEncoder` converts `(task, selected, remaining, current unit, action history)` into `dict[str, np.ndarray]`.
- `msi_platform.gym_wrapper.InformationGymEnv` exposes Gymnasium's `reset()` and `step()` API for SB3 `MultiInputPolicy`.

After installing optional dependencies in the `prism` environment:

```powershell
conda run -n prism pip install gymnasium stable-baselines3
```

PPO can be attached like this:

```python
from stable_baselines3 import PPO

from msi_platform.gym_wrapper import InformationGymEnv
from msi_platform.models import InformationUnit, TaskSpec

env = InformationGymEnv(
    information_units=[
        InformationUnit("u1", "patient_identity", "alice", 0.05, 0.95),
        InformationUnit("u2", "disease", "hiv", 0.45, 0.35),
        InformationUnit("u3", "lab_indicator", "cd4=123", 0.35, 0.25),
        InformationUnit("u4", "task_goal", "treatment_advice", 0.25, 0.05),
    ],
    task=TaskSpec("treatment_advice", "generate treatment advice", 0.75),
)

model = PPO("MultiInputPolicy", env, learning_rate=3e-4, batch_size=64, gamma=0.99)
model.learn(total_timesteps=500_000)
```

## Run Tests

```powershell
conda run -n prism python -m unittest discover -s tests -v
```

## Key Files

- `msi_platform/parser.py`: rule-based information-unit extraction.
- `msi_platform/selector.py`: greedy MSI selector.
- `msi_platform/policy.py`: upload, abstract, obfuscate, and local-only policy assignment.
- `msi_platform/evaluator.py`: utility, exposure, and upload-ratio metrics.
- `msi_platform/experiment.py`: JSONL experiment runner.
- `msi_platform/dataset.py`: JSONL dataset interface for explicit or parser-derived units.
- `msi_platform/environment.py`: paper-style MDP environment with four information exposure actions.
- `msi_platform/gym_wrapper.py`: Gymnasium adapter and observation encoder for SB3 `MultiInputPolicy`.
- `msi_platform/mdp_training.py`: dependency-free Q-learning trainer over the MDP environment.
- `msi_platform/rl.py`: linear policy and policy-gradient trainer.
- `msi_platform/train.py`: RL training CLI and reusable `run_training` entry point.
- `examples/medical_examples.jsonl`: starter medical examples.
- `examples/rl_training_examples.jsonl`: starter RL training examples with explicit information units.

