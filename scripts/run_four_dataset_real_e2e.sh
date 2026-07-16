#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

INPUT="${INPUT:-data/operationalize_dm_four.jsonl}"
OUT="${OUT:-outputs/te_msi_four_real_local_refine_v1}"
CUDA_DEVICE="${CUDA_DEVICE:-7}"
MAX_EVALUATIONS="${MAX_EVALUATIONS:-16}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
UTILITY_THRESHOLD="${UTILITY_THRESHOLD:-0.8}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-/home/shenchenxi/models/all-MiniLM-L6-v2}"
LOCAL_MODEL="${LOCAL_MODEL:-/home/shenchenxi/models/Qwen2.5-7B-Instruct}"
GLINER_MODEL="${GLINER_MODEL:-/home/shenchenxi/models/gliner_multi-v2.1}"
ENABLE_GLINER="${ENABLE_GLINER:-1}"
RESUME="${RESUME:-1}"
STRICT="${STRICT:-0}"

if [[ ! -f "$INPUT" ]]; then
  echo "Missing prepared four-dataset input: $INPUT" >&2
  echo "Run scripts/prepare_operationalize_dm_benchmark.py first." >&2
  exit 2
fi

mkdir -p "$OUT"

search_args=(
  scripts/run_operationalize_dm_search.py
  --input "$INPUT"
  --output-dir "$OUT"
  --embedding-model-path "$EMBEDDING_MODEL"
  --local-model-path "$LOCAL_MODEL"
  --device cuda
  --torch-dtype bf16
  --max-new-tokens "$MAX_NEW_TOKENS"
  --max-evaluations "$MAX_EVALUATIONS"
  --neighbor-mode ordered_forward
  --utility-threshold "$UTILITY_THRESHOLD"
  --cloud-response-cache "$OUT/cloud_response_cache.jsonl"
  --utility-cache "$OUT/gpt4o_utility_cache.jsonl"
  --dependency-mode learned_or_prior
  --dependency-checkpoint-dir checkpoints
  --dependency-backbone-path "$EMBEDDING_MODEL"
  --dependency-device cpu
  --iu-source parser_fast
  --run-local-refine
)

if [[ "$ENABLE_GLINER" == "1" ]]; then
  if ! python -c "import gliner" >/dev/null 2>&1; then
    echo "GLiNER was requested but the Python package is missing." >&2
    echo "Install the models extra or gliner==0.2.27 before this real run." >&2
    exit 3
  fi
  search_args+=(
    --enable-gliner
    --gliner-model-path "$GLINER_MODEL"
    --gliner-device cuda
  )
fi

if [[ -n "${LIMIT:-}" ]]; then
  search_args+=(--limit "$LIMIT")
fi
if [[ "${EVALUATE_ALL_RETAIN_ANCHOR:-0}" == "1" ]]; then
  search_args+=(--evaluate-all-retain-anchor)
fi
if [[ "$RESUME" == "1" ]]; then
  search_args+=(--resume)
fi
if [[ "$STRICT" == "1" ]]; then
  search_args+=(--strict)
fi

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python "${search_args[@]}"

python scripts/summarize_action_distribution.py \
  --input "$OUT/search_results.jsonl" \
  --output "$OUT/action_distribution.json" \
  --csv "$OUT/action_distribution.csv"

echo "Full results: $OUT/search_results.jsonl"
echo "Search summary: $OUT/search_summary.json"
echo "Action summary: $OUT/action_distribution.json"
