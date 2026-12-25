# TE-MSI

## Requirements

Use Python 3.10+ and Bash. Install the model and API dependencies from the repository root.

```bash
python -m pip install -e '.[models,api]'
```

Supply a trusted medical dependency checkpoint at `checkpoints/medical/best_model.pt` and local copies of MiniLM and Qwen at the paths below. Weights are not included.

## Run locally

This example uses Qwen for both the target model and local refinement. The correct choice is zero-indexed.

```bash
export MSI_DEPENDENCY_BACKBONE_PATH="$HOME/models/all-MiniLM-L6-v2"
export MSI_EMBEDDING_MODEL_PATH="$MSI_DEPENDENCY_BACKBONE_PATH"
export MSI_LOCAL_MODEL_PATH="$HOME/models/Qwen2.5-0.5B-Instruct"

mkdir -p outputs
echo '{"dataset":"medqa","gold":{"options":["Fever","Cough"],"correct_choice":0}}' > outputs/eval.json
python -m te_msi \
  --prompt 'A patient has fever. Which symptom is present? A. Fever B. Cough' \
  --task-type medical_recommendation --instruction 'Choose A or B.' \
  --domain medical --evaluation outputs/eval.json --max-evaluations 2 \
  --cloud-backend hf --cloud-model-path "$MSI_LOCAL_MODEL_PATH" \
  --device cpu --torch-dtype fp32 --cloud-max-new-tokens 12 --local-max-new-tokens 12 \
  --output outputs/result.json
```

For an OpenAI-compatible target, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, `MSI_CLOUD_MODEL` and `MSI_CLOUD_BASE_URL`, then replace the `--cloud-backend hf --cloud-model-path "$MSI_LOCAL_MODEL_PATH"` arguments with `--cloud-backend openai`.
