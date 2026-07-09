#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

mkdir -p outputs

echo "=============================================="
echo "[1/3] Running dry-run TE-MSI pipeline..."
echo "=============================================="
python scripts/run_te_msi_pipeline.py \
  --prompt "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?" \
  --task-type medical_diagnosis \
  --instruction "What is the likely diagnosis?" \
  --checkpoint-dir checkpoints \
  --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \
  --device cuda \
  --debug-domain \
  --debug-calibration \
  --dry-run \
  --out outputs/te_msi_dry_run.json

echo ""
echo ">>> Inspecting dry-run output..."
python scripts/inspect_te_msi_output.py outputs/te_msi_dry_run.json \
  --expect-dry-run \
  --forbid-sensitive-string "John Smith" \
  --require-string "no history of pneumonia"

echo ""
echo "=============================================="
echo "[2/3] Running cloud-only TE-MSI pipeline..."
echo "=============================================="
python scripts/run_te_msi_pipeline.py \
  --prompt "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?" \
  --task-type medical_diagnosis \
  --instruction "What is the likely diagnosis?" \
  --checkpoint-dir checkpoints \
  --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \
  --cloud-model-path /home/shenchenxi/models/Meta-Llama-3-8B-Instruct \
  --device cuda \
  --debug-domain \
  --debug-calibration \
  --skip-local-refine \
  --out outputs/te_msi_cloud_only.json

echo ""
echo ">>> Inspecting cloud-only output..."
python scripts/inspect_te_msi_output.py outputs/te_msi_cloud_only.json \
  --expect-real \
  --forbid-sensitive-string "John Smith" \
  --require-string "no history of pneumonia"

echo ""
echo "=============================================="
echo "[3/3] Running full TE-MSI pipeline with local refinement..."
echo "=============================================="
python scripts/run_te_msi_pipeline.py \
  --prompt "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?" \
  --task-type medical_diagnosis \
  --instruction "What is the likely diagnosis?" \
  --checkpoint-dir checkpoints \
  --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \
  --cloud-model-path /home/shenchenxi/models/Meta-Llama-3-8B-Instruct \
  --local-model-path /home/shenchenxi/models/Qwen2.5-7B-Instruct \
  --device cuda \
  --debug-domain \
  --debug-calibration \
  --out outputs/te_msi_full.json

echo ""
echo ">>> Inspecting full pipeline output..."
python scripts/inspect_te_msi_output.py outputs/te_msi_full.json \
  --expect-real \
  --require-local-refine \
  --forbid-sensitive-string "John Smith" \
  --require-string "no history of pneumonia"

echo ""
echo "=============================================="
echo "Done. All smoke tests passed."
echo "Outputs saved to outputs/"
echo "=============================================="
