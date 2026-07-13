# TE-MSI Experiment Platform

## Local `.env` Experiment Configuration

The experiment scripts load `.env` from the repository root before parsing
command-line arguments. Copy `.env.example` to `.env` on the server and fill
in the local API configuration:

```bash
cp .env.example .env
vi .env
```

`.env` is ignored by Git. `OPENAI_API_KEY` and `OPENAI_BASE_URL` configure the
OpenAI-compatible cloud endpoint. `OPENAI_CLOUD_MODEL` defaults to
`gpt-4.1-nano`, while `OPENAI_UTILITY_JUDGE_MODEL` defaults to `gpt-4o`.
The `MSI_*` entries provide defaults for the local embedding model, local
refinement model, CUDA/dtype, search budget, utility threshold, and actual IU
parser. An explicitly supplied command-line argument takes precedence over
`.env`, and an already exported shell variable takes precedence over `.env`.

For example, after configuring `.env`, the API-backed search can be started
without repeating model and endpoint arguments:

```bash
conda activate msi
python scripts/run_operationalize_dm_search.py \
  --input data/operationalize_dm_40.jsonl \
  --output-dir outputs/operationalize_dm_search_40 \
  --run-local-refine \
  --strict
```

Set `MSI_MAX_EVALUATIONS=0` for an unlimited search budget. Use a small value
while checking the endpoint and parser first, because each searched state can
invoke one cloud generation and one local refinement generation.

The search enriches parser-produced IUs before Fast-TIE. Medical and travel
checkpoints are used when available; unsupported domains use an explicit
`rule_prior` fallback recorded in the output diagnostics. Compare finite
budgets before a formal run:

```bash
python scripts/run_operationalize_dm_budget_sweep.py \
  --input data/operationalize_dm_40.jsonl \
  --output-root outputs/operationalize_dm_budget_sweep_40 \
  --run-local-refine \
  --strict
```

For a visible validation run that checks the production Parser before the
search and writes JSON, CSV, PNG, and HTML artifacts:

```bash
python scripts/run_te_msi_validation.py \
  --input data/operationalize_dm_40.jsonl \
  --output-dir outputs/te_msi_validation_40 \
  --budgets 8 16 32 64 \
  --cloud-model gpt-4.1-nano \
  --embedding-model-path /home/shenchenxi/models/all-MiniLM-L6-v2 \
  --local-model-path /home/shenchenxi/models/Qwen2.5-7B-Instruct \
  --device cuda \
  --torch-dtype bf16 \
  --run-local-refine \
  --visualize \
  --strict
```

Use `--limit 1` for a smoke test. The parser preflight results are written to
`parser_results.jsonl`; budget results are placed under `budget_sweep/`, and
the visual report is `validation_report.html`. Use `--skip-parser-preflight`
or `--skip-search` when inspecting an existing stage without rerunning it.

This repository contains a runnable prototype for True-Exposure-aware Minimum Sufficient Information (TE-MSI) in cloud-edge LLM inference.

## Milestone 1 Status

Milestone 1 is implemented as a rule-based end-to-end system under `te_msi/`.

The complete local-first inference chain is:

1. Rule Information Parser
2. Rule Task Semantic Parser
3. Local / Abstract / Obfuscate / Cloud transforms
4. Rule Utility Estimator
5. Rule Unit Exposure, Joint Exposure, Metadata Exposure, and TIE
6. Progressive Disclosure
7. Backward Minimality Verification
8. Mock Cloud Inference
9. Local Fusion and JSON output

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

## Run TE-MSI Milestone 1 Inference

```powershell
conda run -n prism python scripts/run_inference.py --config configs/debug.yaml --prompt "Zhang San visited Beijing Union Hospital yesterday, diagnosed with HIV, CD4=123, generate treatment advice." --task-type medical_recommendation --threshold 0.8
```

The output includes structured information units, interpretable policy decisions, cloud observation, TIE breakdown, predicted utility, mock cloud output, and final fused output.

Use the optional GLiNER + local LLM Information Unit parser:

```bash
pip install gliner
```

```powershell
conda run -n prism python scripts/run_inference.py --parser ner_llm --llm-model-path "/home/shenchenxi/LLaDA-8B-Instruct" --prompt "张三昨天在北京协和医院确诊HIV CD4=123，请生成治疗建议。" --task-type medical_recommendation --instruction "生成治疗建议" --threshold 0.8
```

The parser first extracts open-category NER candidates with GLiNER, then asks the local LLM to infer the task and return formal Information Units. If GLiNER is not installed or the LLM output is invalid, it falls back to the local rule parser. The extraction-stage IU output remains the five-tuple `id, raw_content, semantic_category, privacy_risk, task_dependency`, with `privacy_risk=0.0` and `task_dependency=0.0`.

Parse Information Units only:

```bash
conda run -n thor python scripts/parse_iu.py \
  --parser ner_llm \
  --model-path /home/shenchenxi/LLaDA-8B-Instruct \
  --gliner-model-path urchade/gliner_multi-v2.1 \
  --gliner-threshold 0.45 \
  --prompt "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"
```

For faster candidate-layer debugging, skip the local LLM and run GLiNER/rule extraction only:

```bash
conda run -n thor python scripts/parse_iu.py \
  --parser ner_llm \
  --skip-llm \
  --gliner-model-path /home/shenchenxi/models/gliner_multi-v2.1 \
  --prompt "赵女士有50万元闲置资金，希望在未来3年内获得稳健收益，但不希望本金出现大幅亏损，请给出投资配置建议。"
```

For interactive use, keep the models loaded and parse prompts until you type `exit`:

```bash
conda run -n thor python scripts/parse_iu.py \
  --parser ner_llm \
  --interactive \
  --model-path /home/shenchenxi/LLaDA-8B-Instruct \
  --gliner-model-path /home/shenchenxi/models/gliner_multi-v2.1 \
  --llm-device cuda \
  --gliner-device cuda
```

In interactive mode, the parser eagerly loads GLiNER and the local LLM before printing the ready message. The first prompt should therefore avoid the cold-start model loading delay. By default the local LLM uses `--llm-device cuda`, which loads the model through the pipeline `device=0` path instead of `device_map=auto`; this avoids known compatibility issues in some custom LLaDA model classes. Use `--llm-device cpu --gliner-device cpu` only for CPU debugging.

`parse_iu.py` first infers the task from the prompt, then extracts Information Units. Its output is:

```json
{
  "task": {
    "task_type": "medical_recommendation",
    "instruction": "生成治疗建议"
  },
  "information_units": [
    {
      "id": "I1",
      "raw_content": "张三",
      "semantic_category": "姓名",
      "privacy_risk": 0.95,
      "task_dependency": 0.05
    }
  ]
}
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

- `te_msi/schemas.py`: TE-MSI core data structures.
- `te_msi/parser/rule_parser.py`: rule-based Information Parser.
- `te_msi/parser/ner_llm_parser.py`: NER + local Llama Information Unit Parser.
- `te_msi/parser/task_semantic_parser.py`: rule-based Task Semantic Parser.
- `te_msi/transforms/`: Local / Abstract / Obfuscate / Cloud observation construction.
- `te_msi/exposure/`: rule-based unit exposure, joint exposure, and TIE.
- `te_msi/utility/utility_estimator.py`: rule-based utility estimator.
- `te_msi/policy/`: progressive disclosure, backward verifier, and policy runner.
- `te_msi/cloud/local_mock_llm.py`: mock cloud inference and local fusion.
- `scripts/run_inference.py`: Milestone 1 end-to-end CLI.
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
