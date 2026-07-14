# Manual held-out Recoverability audit

Do not run this command as part of static acceptance. After preparing a calibration-only candidate pool, a first bounded local-model run is:

```bash
conda run -n msi python scripts/run_recoverability_audit.py \
  --input outputs/medqa_recoverability_v2_consistency/e2e_results.jsonl \
  --limit 20 \
  --attacker-profile medqa_calibration_pool_white_box_v2 \
  --model-path /home/shenchenxi/models/Qwen2.5-7B-Instruct \
  --candidate-pool data/audit/medqa_recoverability_calibration_pool_v2.json \
  --candidate-count 16 \
  --split heldout \
  --output-dir outputs/recoverability_v2_audit_smoke/request_only \
  --dtype bf16 --device cuda --resume --no-progress
```

The scorer is teacher-forced and ignores `--max-new-tokens`; no cloud API is used.
