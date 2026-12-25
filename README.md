# TE-MSI

《Only What Matters》中的离线搜索与云边协同推理主流程。系统在本地解析信息单元、估计任务依赖度和隐私风险，按 TIE 从低到高尝试候选策略。数值信息可分桶，其他信息可抽象。每次请求通过边界校验后交给目标模型，再由本地模型结合原文修正。首个达到效用阈值的策略结束搜索。

## 安装

使用 Python 3.10+。在项目根目录执行以下命令。

```bash
python -m pip install -e '.[models,api]'
cp -n .env.example .env
```

将可信的领域权重放在 `checkpoints/<domain>/best_model.pt`，在 `.env` 中填写 MiniLM 和本地修正模型路径。权重和数据需自行准备。已配置好依赖的服务器可直接激活 `msi` 环境。

## 快速检查

下面的 Bash 示例只加载本地依赖度模型和嵌入模型，不请求大语言模型。示例使用合成数据。

```bash
export MSI_DEPENDENCY_BACKBONE_PATH="$HOME/models/all-MiniLM-L6-v2"
export MSI_EMBEDDING_MODEL_PATH="$MSI_DEPENDENCY_BACKBONE_PATH"
args=(--prompt 'A patient has fever. Which symptom is present? A. Fever B. Cough'
      --task-type medical_recommendation --instruction 'Choose A or B.'
      --domain medical --device cpu --max-evaluations 2)
python -m te_msi "${args[@]}" --dry-run
```

## 端到端推理

继续在同一终端运行。下面用本地 Qwen 分别模拟目标模型和修正模型。选择题的正确选项从 0 开始编号。

```bash
mkdir -p outputs
echo '{"dataset":"medqa","gold":{"options":["Fever","Cough"],"correct_choice":0}}' > outputs/eval.json
export MSI_LOCAL_MODEL_PATH="$HOME/models/Qwen2.5-0.5B-Instruct"
python -m te_msi "${args[@]}" --evaluation outputs/eval.json \
  --cloud-backend hf --cloud-model-path "$MSI_LOCAL_MODEL_PATH" \
  --torch-dtype fp32 --cloud-max-new-tokens 12 --local-max-new-tokens 12 \
  --output outputs/result.json
```

使用真实云端时，在 `.env` 设置 `OPENAI_API_KEY`、`MSI_CLOUD_MODEL` 和网关地址 `MSI_CLOUD_BASE_URL`，把上面的 `--cloud-backend hf --cloud-model-path "$MSI_LOCAL_MODEL_PATH"` 换成 `--cloud-backend openai`。每个候选都可能发起请求。示例的生成长度仅用于快速检查。

- MedQA 和 CaseHOLD 使用本地选项评分。WildChat 和 ShareGPT 需要在评估 JSON 中填写 `dataset` 和完整提示词对应的 `reference_response`，并显式启用 `--allow-external-judge`。该选项会将原文、参考答案和修正答案发给评测服务，请仅用于允许外发的数据。
- `--utility-threshold` 默认 0.8，`--max-evaluations` 默认 16。查看 `final_response` 和 `msi_status`。演练结果为 `unevaluated`，预算内未达标为 `infeasible`，回退答案不能作为 MSI。输出含原文，请在本地保管。
