# TE-MSI 旅游 Privacy Dependency 模型 — 服务器部署与训练指南

## 一、代码拉取与环境配置

```bash
git clone https://github.com/James-C-Shen/MSI.git
cd MSI
pip install torch transformers datasets sentencepiece pyyaml scipy tqdm
```

## 二、项目结构速查

| 文件 | 用途 |
|------|------|
| `te_msi/parser/rule_parser.py` | 旅游 + 医疗规则解析器（200+ 行旅游规则） |
| `te_msi/parser/task_semantic_parser.py` | 类别 → dependency/sensitivity/rarity 先验表 |
| `te_msi/models/dependency_model.py` | Cross-Attention Dependency 模型 |
| `te_msi/training/trainer.py` | 训练器（warmup + AMP + gradient accumulation） |
| `scripts/generate_privacy_prompts.py` | 生成带隐私信息的英文旅游 prompt |
| `scripts/shapley_label.py` | 用 LLM + ROUGE 生成 Shapley 依赖度标签 |
| `scripts/train_dependency.py` | 训练入口 |
| `scripts/run_inference.py` | 推理入口 |
| `scripts/hybrid_parse.py` | 规则 + LLM 混合解析 |
| `data/travel_privacy_prompts.txt` | 2000 条隐私注入旅游 prompt（可直接用） |

## 三、核心工作流

### Step 1：解析 prompt → Information Units

```bash
# 用规则解析器（最快）
python scripts/parse_iu.py \
  --prompt "Hi, my name is James. I need a hotel in Cambridge, 4-star, budget 500." \
  --task-type travel_planning \
  --parser rule
```

输出 JSON：每个 semantic_category 对应的 raw_content 就是 Information Unit。

### Step 2（可选）：生成更多隐私 prompt

```bash
python scripts/generate_privacy_prompts.py \
  --num-samples 5000 \
  --output data/travel_privacy_prompts.txt \
  --seed 42
```

也可以用已有的 `data/travel_privacy_prompts.txt`（2000 条）。

### Step 3：用大模型生成 Shapley 依赖度标签 ★ 关键步骤 ★

这是整个 pipeline 最核心的一步。当前 `shapley_label.py` 用的是 Qwen2.5-0.5B + ROUGE，**太小了，标签噪声严重**。在服务器上用大模型重做。

**方案 A — GPT-4o / Claude API（推荐）**

写一个评估脚本，对每个 prompt：
1. 用规则解析器生成 IU 列表
2. 将完整 prompt 发给 GPT-4o，生成旅行计划 P_full
3. 逐个删除 IU，将删改后的 prompt 发给 GPT-4o，生成 P_without_i
4. 让 GPT-4o 评分："这个旅行计划是否仍然满足了用户的全部约束？"（0-10 分）
5. Δ_i = Score(P_full) - Score(P_without_i)
6. 归一化：d_i = Δ_i / ΣΔ

关键代码框架：

```python
from openai import OpenAI
client = OpenAI()

def evaluate_plan(prompt: str, plan: str) -> float:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "system",
            "content": "Rate how well this travel plan addresses ALL constraints in the original request (destination, date, budget, hotel requirements, companions, health needs). Scale 0-10. Output ONLY the number."
        }, {
            "role": "user",
            "content": f"Original request:\n{prompt}\n\nTravel plan:\n{plan}\n\nScore:"
        }]
    )
    return float(response.choices[0].message.content.strip())

# For each IU removed, generate plan and evaluate delta
```

10 条 prompt × ~10 IU = 100 次 API 调用 × (~$0.01/次) = ~$1。

**方案 B — 本地大模型（Qwen2.5-7B / LLaMA-3-8B）**

修改 `shapley_label.py` 中的模型路径：

```python
model_path = "Qwen/Qwen2.5-7B-Instruct"
```

7B 模型显存需求约 16GB（fp16），确保服务器 GPU 内存足够。

**方案 C — 功能正确性模拟（快速验证，无需 API）**

用模板匹配代替 LLM 评分：
- 检查生成的旅行计划中是否包含目的地城市名 → 2 分
- 是否包含日期 → 2 分
- 是否包含预算 → 2 分
- 是否包含酒店要求 → 2 分
- 是否包含同行人/健康说明 → 2 分
- 总分 / 10 作为评分

### Step 4：生成训练数据

将 Shapley 标签写入 JSONL：

```json
{
  "task": {"task_id": "s001", "task_type": "travel_planning", "instruction": "help the user plan their trip"},
  "prompt": "Hi, my name is Rachel...",
  "information_units": [
    {"uid": "I1", "text": "Rachel Okonkwo", "category": "person_name", "start": 14, "end": 29},
    {"uid": "I2", "text": "I'm looking to book a trip", "category": "task_goal", "start": 31, "end": 57}
  ],
  "dependency_labels": [0.02, 0.95]
}
```

### Step 5：训练 Dependency 模型

```bash
python scripts/train_dependency.py \
  --train data/shapley_train.jsonl \
  --model-config configs/model.yaml \
  --train-config configs/train.yaml \
  --device cuda
```

configs/train.yaml 中建议调整：
- `epochs`: 50 → 可以设大点，early stopping 会自动停
- `batch_size`: 16 → 按显存调整，不够可以 8 或 4
- `lr.mlp_head`: 1e-4 → head 学习率可以大一点

### Step 6：推理验证

```bash
python scripts/run_inference.py \
  --prompt "你的测试旅游 prompt" \
  --task-type travel_planning \
  --instruction "help the user plan their trip" \
  --checkpoint checkpoints/best_model.pt \
  --device cuda
```

## 四、论文 A 点建议

1. **对比实验**：Prior 标签模型 vs Shapley 标签模型 — 用同一个测试集对比 dependency 排序的一致性（Kendall τ）

2. **Ablation**：去掉 Cross-Attention（换成 concat+MLP）→ 看排序质量下降多少

3. **定性分析**：选 3-5 个 prompt，可视化 attention weights（模型学到了「task 关注 destination 而非 name」）

4. **讨论 limitation**：Shapley 标签的质量取决于评估器。给论文审稿人诚实说明：GPT-4 评估 vs 模板匹配 vs 小模型 ROUGE 的优劣

## 五、常见问题

**Q: 训练数据太少怎么办？**
A: 先用 rule-based priors（task_semantic_parser.py 中的 TRAVEL_DEPENDENCY 表）做预训练（2000 条已有），再用 Shapley 标签（50-100 条）做 fine-tune。

**Q: 要不要自己写评估器？**
A: 推荐 GPT-4o API。如果不方便用 API，用方案 C（模板匹配）也能跑通整个 pipeline，论文里标注为 "Simulated Shapley" 即可。

**Q: parser 对陌生旅游 prompt 不准怎么办？**
A: rule_parser.py 中的所有旅游 pattern 都在 `_common_travel_slots` 和 `_hotel_slots` 里，按 regex 格式新增即可。不需要改其他代码。
