# TE-MSI 项目完整结构文档

## 一、项目概述

TE-MSI (Task-driven True Exposure-aware Minimum Sufficient Information) 是一个
**隐私保护的云-边 LLM 推理系统**的学术论文代码实现。

核心流程：
```
用户 Prompt → 解析为 Information Units → 预测每个 IU 的 Task Dependency
→ 根据 Dependency 分配隐私动作 (LOCAL/ABSTRACT/OBFUSCATE/RETAIN)
→ 构建隐私过滤后的云端观测 → 云端 LLM 推理 → 本地融合 → 最终输出
```

论文的核心理念：在端到端任务效用约束下，选择 TIE 最低的云端可见表示；
“minimum” 指暴露度而不是 Information Unit 数量。
Dependency 不是 IU 的固有属性，而是 **Task-conditioned** 的。

---

## 二、目录树

```
MSI/
├── configs/
│   ├── model.yaml              # 模型架构超参 (d_model, n_heads, mlp_hidden_dim...)
│   └── train.yaml              # 训练超参 (lr, batch_size, warmup, scheduler...)
├── scripts/
│   ├── parse_iu.py             # 纯 IU 解析 CLI (不预测 dependency)
│   ├── run_inference.py        # 解析 + dependency 预测 + post-calibration CLI
│   ├── run_te_msi_pipeline.py  # 完整管线: 解析→依赖→动作分配→云端→融合
│   ├── train_dependency.py     # DependencyModel 训练 CLI
│   ├── train_domain_model.py   # 按领域训练 CLI (medical/travel)
│   ├── shapley_label.py        # Shapley 伪标签生成 (LOO/MC + LLM Judge + schema)
│   ├── generate_privacy_prompts.py  # 生成带隐私信息的英文旅游 prompt
│   ├── generate_medical_prompts.py  # 生成医疗 prompt
│   ├── hybrid_parse.py         # 规则 + LLM 混合解析
│   ├── convert_nlice_to_dependency.py   # NLICE 医疗数据集 → 训练格式
│   ├── convert_multiwoz_to_dependency.py # MultiWOZ 旅游数据集 → 训练格式
│   ├── convert_travelplanner_to_dependency.py # TravelPlanner → 训练格式
│   ├── evaluate_nlice_dependency.py  # NLICE 评估
│   └── inspect_te_msi_output.py # 输出检查工具
├── te_msi/
│   ├── __init__.py             # 顶层导出 (InformationUnit, Task, parsers)
│   ├── schemas.py              # 核心数据结构 (InformationUnit, Task, Action 等)
│   │
│   ├── parser/                 # (1) IU 解析层
│   │   ├── rule_parser.py      # 规则解析器 (630行, 医疗/旅游/法律/中文)
│   │   ├── ner_llm_parser.py   # NER + LLM 两阶段解析器
│   │   ├── iu_pipeline.py      # 解析流水线编排
│   │   ├── task_parser.py      # Task type/instruction 推断
│   │   ├── task_semantic_parser.py  # 类别→dependency/sensitivity/rarity 先验
│   │   ├── gliner_extractor.py     # GLiNER 开放类别 NER
│   │   ├── semantic_parser.py      # Llama 语义解析器
│   │   ├── medical_template_parser.py # 医疗模板快速解析
│   │   ├── legal_parser.py         # 法律文本解析
│   │   ├── legal_casehold_parser.py # CaseHOLD 解析
│   │   ├── merger.py               # IU 合并去重
│   │   ├── regex_extractor.py      # 正则提取器封装
│   │   └── few_shot_examples.py    # LLM few-shot 样例
│   │
│   ├── models/                 # (2) 神经网络层 (Chapter 3.3)
│   │   ├── dependency_model.py # 顶层模型: TaskEncoder+IUEncoder+CrossAttention+MLP
│   │   ├── cross_attention.py  # Q=Task, K/V=IUs 的交叉注意力
│   │   └── mlp_head.py         # 两层 MLP + Sigmoid
│   │
│   ├── encoders/               # (3) 编码器
│   │   ├── task_encoder.py     # Task → embedding
│   │   └── iu_encoder.py       # IUs → embedding 序列
│   │
│   ├── dependency/             # (4) 依赖度标注与校准 (NEW - 核心模块)
│   │   ├── medical_schema.py   # 医疗诊断任务 Schema
│   │   ├── medical_schema_utility.py # 医疗 slot 覆盖率评估
│   │   ├── medical_shapley.py  # 医疗 Shapley (LOO + Monte Carlo)
│   │   ├── medical_slot_aligner.py  # 医疗 IU → schema slot 映射
│   │   ├── medical_context_rewriter.py # 否定病史检测 + 文本重写
│   │   │
│   │   ├── travel_schema.py    # 旅游任务 Schema (动态检测 hotel/train/restaurant)
│   │   ├── schema_utility.py   # 旅游 slot 覆盖率评估 (含 combo bonus)
│   │   ├── schema_shapley.py   # 旅游 Shapley (LOO + Monte Carlo)
│   │   ├── slot_aligner.py     # 旅游 IU → schema slot 映射 (含上下文城市检测)
│   │   │
│   │   ├── category_normalizer.py  # 解析器类别 → schema 类别归一化
│   │   ├── constraint_strength.py  # 约束强度 (must=1.2x, preferably=0.85x)
│   │   ├── label_calibrator.py     # 标签校准: schema*0.6 + judge*0.25 + prior*0.15
│   │   ├── post_calibration.py     # 推理后 floor/cap 校准
│   │   └── semantic_dedupe.py      # Shapley 前语义去重
│   │
│   ├── allocation/             # (5) 动作分配层 (NEW)
│   │   ├── actions.py          # InformationAction 枚举 (LOCAL/ABSTRACT/OBFUSCATE/RETAIN)
│   │   ├── schemas.py          # AllocationPolicy, MSI outcome/representation, Pipeline result
│   │   ├── msi_representation.py # 从正式搜索结果和实际云边界物化 MSI
│   │   ├── candidate_generator.py  # 为每个 IU 生成 4 种动作候选
│   │   ├── searcher.py         # BootstrapConstrainedActionSearcher (规则策略)
│   │   ├── transforms.py       # 变换引擎 (500行, 50+ 类别特定策略)
│   │   ├── cloud_observation.py # 构建隐私过滤后的云端观测
│   │   ├── exposure_estimator.py # TIE 暴露度评估 (占位)
│   │   └── utility_estimator.py  # 效用评估 (占位)
│   │
│   ├── pipeline/               # (6) 端-云协作管线 (NEW)
│   │   ├── te_msi_pipeline.py  # TEMSIPipeline: 全流程编排
│   │   ├── model_client.py     # HFChatModelClient: HF 模型加载/生成/卸载
│   │   └── result_fusion.py    # 本地模型融合修正
│   │
│   ├── router/                 # (7) 领域检测与模型路由 (NEW)
│   │   ├── domain_detector.py  # 规则检测 travel/medical/mixed 领域
│   │   ├── model_registry.py   # DomainModelConfig: 每领域 checkpoint 路径
│   │   └── model_manager.py    # DependencyModelManager: 懒加载缓存
│   │
│   ├── privacy/                # (8) 隐私风险评估 (NEW)
│   │   └── privacy_risk.py     # 领域专用 priors + 敏感文本检测
│   │
│   ├── evaluation/             # (9) 评估指标 (NEW)
│   │   └── dependency_metrics.py # Spearman, Kendall, NDCG, identity suppression...
│   │
│   ├── training/               # (10) 训练基础设施
│   │   ├── trainer.py          # 训练循环 (warmup, AMP, gradient accumulation)
│   │   ├── config.py           # ModelConfig + TrainConfig
│   │   ├── metrics.py          # MSE, MAE, Pearson r
│   │   └── nlice_metrics.py    # NLICE 专用评估
│   │
│   └── data/                   # (11) 数据加载
│       ├── dataset.py          # DependencyDataset, collate_fn, IU-dropout
│       └── split.py            # 数据分割
│
└── tests/                      # ~50个测试文件，覆盖全部模块
```

---

## 三、核心数据结构 (schemas.py)

```python
InformationUnit {
    uid: str              # 唯一ID
    text: str             # 原始内容 (论文: x_i)
    category: str         # 语义类别 (论文: c_i), 如 "person_name", "city"
    start: int | None     # 在prompt中的起始位置
    end: int | None       # 在prompt中的结束位置
    role: str | None      # 语义角色: "identifier", "core_evidence", "task_goal"
    sensitivity: float    # 隐私敏感度 [0,1]
    task_dependency: float # 任务依赖度 [0,1]
    rarity: float         # 稀有度 [0,1]
    abstract_text: str | None  # 抽象化后的文本
    obfuscated_text: str | None # 模糊化后的文本
}

Task {
    task_id: str
    task_type: str        # "travel_planning", "medical_diagnosis", ...
    instruction: str      # 自然语言指令
    domain: str | None    # "travel", "medical", ...
    utility_threshold: float
}

Action (IntEnum): LOCAL=0, ABSTRACT=1, OBFUSCATE=2, CLOUD=3
ProcessedUnit: IU + action + exposure metrics (ell_dir, ell_rec, ell_sem, ell_inf)
Policy: dict[uid → Action]
CloudObservation: text + list[ProcessedUnit]
ExposureBreakdown: direct_exposure, avoidable_exposure, joint_exposure, TIE
InferenceResult: task, prompt, units, policy, cloud_observation, exposure, final_output
```

## 四、完整数据流

### 推理管线：Prompt → Final Response

```
1. DOMAIN DETECTION
   router/domain_detector.detect_domain(prompt) → "travel" | "medical" | "mixed"
   router/model_registry → 选择对应领域的 checkpoint

2. IU PARSING
   parser/rule_parser.RuleInformationParser.parse(prompt, task)
   → list[InformationUnit]  (每个有 uid, text, category, start, end)

3. CATEGORY NORMALIZATION
   dependency/category_normalizer.normalize_information_units()
   → 将解析器类别映射到 schema 级别 (stars→hotel_stars, 等)
   医疗领域: medical_context_rewriter 检测否定病史

4. PRIVACY RISK ESTIMATION
   privacy/privacy_risk.estimate_privacy_risk(category, text, domain) → [0,1]

5. DEPENDENCY PREDICTION (神经网络)
   models/dependency_model.DependencyModel.forward(task, ius)
   → TaskEncoder(task) → task_embedding
   → IUEncoder(ius) → iu_embeddings
   → CrossAttention(Q=task, K=IUs, V=IUs) → task-aware IU reps
   → MLPHead → sigmoid → scores [0,1]

6. POST-CALIBRATION
   dependency/post_calibration.apply_post_inference_calibration()
   → 硬约束 floor: route_origin≥0.70, destination≥0.70, symptom≥0.70
   → 身份 cap: person_name≤0.05, phone≤0.05, id_doc≤0.05
   → 医疗动态 floor: 心血管/老年/儿科场景

7. ACTION ALLOCATION
   allocation/candidate_generator → 每个 IU 生成 4 个候选动作
   allocation/searcher.BootstrapConstrainedActionSearcher:
     - identity (name, phone, id, address) → LOCAL
     - dependency ≥ 0.70 → RETAIN
     - dependency ≥ 0.35 → OBFUSCATE
     - else → LOCAL

8. CLOUD OBSERVATION
   allocation/cloud_observation → 过滤 visible_to_cloud=true 的 IU
   allocation/transforms → 按动作执行抽象化/模糊化变换

9. CLOUD INFERENCE
   pipeline/model_client.HFChatModelClient.generate(cloud_request) → response

10. LOCAL FUSION
    pipeline/result_fusion → 本地模型用原始 IU + 云端响应修正输出

11. OUTPUT
    allocation/schemas.TEMSIPipelineResult → JSON
```

### 标签生成管线：训练数据生成

```
Prompt → Parser → IU list
  → Category Normalization
  → Schema Detection (travel/medical)
  → [Semantic Dedup: 合并重叠 IU]
  → Schema Shapley (LOO: 逐个删除 IU, 计算 schema 覆盖率降幅)
  → [可选: LLM Judge 评分]
  → Label Calibration (schema_score*0.6 + judge_delta*0.25 + prior*0.15)
  → Constraint strength multiplier (must=1.2x, preferably=0.85x)
  → Floor/cap enforcement
  → dependency_labels [0,1] per IU → JSONL
```

---

## 五、模块详解

### (1) parser/ — IU 解析层

**rule_parser.py** (630行): 核心规则解析器
- `RuleInformationParser.parse(prompt, task)` → list[InformationUnit]
- 领域路由:
  - `_contains_chinese()` → 中文医疗/文档解析
  - `task_type=="medical_diagnosis"` → `_parse_english_medical_diagnosis_prompt()`
  - `_is_travel_prompt()` → `_parse_travel_prompt()`
- 旅游解析内部流程:
  1. `_detect_travel_domains()` — hotel/restaurant/train/taxi/attraction/general
  2. `_extract_travel_task_goal()` — 4 策略提取意图短语
  3. 领域专用 slot 扫描 (`_hotel_slots`, `_restaurant_slots`, 等)
  4. 跨领域通用 slot 扫描 (`_common_travel_slots`): 26 个正则
  5. `_dedupe_travel()` — 6 阶段跨类别去重
- 旅游类别: person_name, address, id_doc, phone, route_origin, route_destination,
  destination, travel_date, departure_time, trip_duration, companions,
  travelling_with_baby, budget, budget_level, hotel_stars, hotel_feature,
  hotel_location_constraint, attraction_preference, restaurant_food,
  transport_need, health_cond, health_negation, accessibility_need, city, day

### (2) models/ — 神经网络 (Chapter 3.3)

**dependency_model.py**: DependencyModel
- `forward(task, ius, return_attention=False)`: 单样本推理 → (N,) scores
- `forward_batch(tasks, ius_batch, labels)`: 批量训练 → dict(loss, scores, attn)
- Backbone: `sentence-transformers/all-MiniLM-L6-v2` → 384-dim
- d_model: 256 (默认), n_heads: 8, mlp_hidden_dim: 128
- Loss: MSELoss (可配置 Huber)
- 支持 ModelConfig 对象配置所有超参

**cross_attention.py**: CrossAttention
- Query=Task embedding (B,1,d), Key/Value=IU embeddings (B,N,d)
- Per-IU gating: attention_weight × task_signal (不再是广播)
- Residual: LayerNorm(value + attn_weight * task_signal)
- 返回 (task_aware_output, attention_weights)

**mlp_head.py**: MLPHead
- Linear(d→hidden) → ReLU/GELU → Dropout → Linear(hidden→1) → Sigmoid

### (3) dependency/ — 依赖度标注与校准 (核心新增)

这是论文创新的中心。包含 Shapley 伪标签、schema 评分、标签校准、推理后校准。

**travel_schema.py**: 旅游任务 Schema
- `detect_travel_task_schema(prompt, units)`:
  关键词检测 → hotel_booking | train_booking | restaurant_recommendation |
  general_trip_planning | mixed_travel_planning
- 每种 schema 定义了 required/optional 槽位及其权重
- 支持组合 bonus (route pair +0.05, date+duration +0.05)

**medical_schema.py**: 医疗任务 Schema
- 25 个 required + 15 个 optional 槽位
- 症状比例覆盖评分
- 组合 bonus (symptom+duration +0.04)

**schema_shapley.py** / **medical_shapley.py**:
- `compute_schema_loo_labels()`: Leave-One-Out 删除每个 IU, 计算 schema 覆盖率下降
- `compute_monte_carlo_schema_shapley()`: 随机排列样本 Monte Carlo Shapley
- 归一化模式: none / max / sum

**slot_aligner.py** / **medical_slot_aligner.py**:
- 将 IU 映射到 schema slot
- 上下文城市检测: 判断 city 是 origin/destination/day-trip/address

**label_calibrator.py**: 标签校准
- `calibrate_dependency_label()`: schema_score*0.60 + judge_delta*0.25 + category_prior*0.15
- 医疗: schema*0.75 + prior*0.25 (无 judge delta)
- Floor/cap 强制

**post_calibration.py**: 推理后校准
- 旅游硬槽 floor: route_origin≥0.70, destination≥0.70, budget≥0.60 等
- 身份 cap: person_name≤0.05, phone≤0.05, id_doc≤0.05
- 医疗动态 floor: 心血管≥0.85, 老年≥0.80, 儿科≥0.75

**constraint_strength.py**: 约束强度
- HARD ("must", "need") → 1.20x
- WEAK ("preferably", "if possible") → 0.85x
- VERY_WEAK ("worth visiting?") → 0.75x

**semantic_dedupe.py**: Shapley 前语义去重
- 合并 containment overlap, same slot alignment, high span overlap (>60%)

**category_normalizer.py**: 类别归一化
- "stars" → "hotel_stars", "trip_duration" → "duration", 等
- 医疗: "chief_complaint" → "symptom", 等

**medical_context_rewriter.py**: 医疗上下文重写
- 否定病史检测: "no history of X" → category="negated_medical_history"
- 阳性病史: "history of X" 保持 category="medical_history"

### (4) allocation/ — 动作分配

**actions.py**: InformationAction (LOCAL, ABSTRACT, OBFUSCATE, RETAIN)

**transforms.py** (500行): 变换引擎
- `abstract_information_unit()`: 标识符→语义标签, 症状→临床组, 疾病→系统映射
- `obfuscate_information_unit()`: 年龄 bucketing, 日期 bucketing, 预算范围,
  位置泛化, 同行人泛化, 健康否定短语保留原文

**searcher.py**: 规则策略
- identity → LOCAL, task_goal → RETAIN, dependency≥0.70 → RETAIN,
  dependency≥0.35 → OBFUSCATE, else → LOCAL

**candidate_generator.py**: 每个 IU 生成 4 种动作候选

**cloud_observation.py**: 构建云端可见的观测文本

### (5) pipeline/ — 端-云协作

**te_msi_pipeline.py**: TEMSIPipeline.run()
- 串联全部 10 步: 解析 → 依赖 → 动作 → 云端 → 融合
- 支持 `dry_run` (跳过云端和融合)
- 支持 `skip_local_refine` (跳过本地修正)

**model_client.py**: HFChatModelClient
- 加载任意 HF chat 模型
- generate(messages) → response
- unload() 释放显存

**result_fusion.py**: 本地融合
- 构建融合 prompt: 原始 IU + 云端响应 → 本地模型修正

### (6) router/ — 领域检测与路由

**domain_detector.py**: detect_domain(prompt, task_type)
- 旅游关键词 22 个: trip, hotel, train, flight, budget, ...
- 医疗关键词 28 个: patient, symptom, diagnosis, -year-old, cough, fever, ...
- 返回 DomainDetectionResult(domain, confidence)

**model_registry.py**: 静态注册表
- travel → checkpoints/travel/best_model.pt
- medical → checkpoints/medical/best_model.pt

**model_manager.py**: DependencyModelManager
- 懒加载多领域 checkpoint
- predict(task, ius) → scores, attn_weights
- 支持 attention 权重返回

### (7) privacy/ — 隐私风险

**privacy_risk.py**: estimate_privacy_risk(category, text, domain)
- 旅游 18 类 priors: person_name=0.95, address=1.0, id_doc=1.0, ...
- 医疗 22 类 priors
- 敏感文本模式: passport号, email, UK邮编, 信用卡号
- 健康高风险词 boost: "allergy"→0.90, "pregnant"→0.88, "blood pressure"→0.85

### (8) evaluation/ — 评估指标

**dependency_metrics.py**:
- spearman_corr, kendall_tau, ndcg_at_k
- topk_recall: 高依赖 IU 在 top-k 中的召回
- identity_suppression_accuracy: 身份 IU 被评 <0.1 的比例
- hard_slot_recall: 硬槽 (route, dest, date, budget) 评分 >0.6 的比例

### (9) training/ — 训练

**trainer.py**: Trainer
- AdamW 三组学习率: backbone=1e-5, projection=5e-5, head=1e-4
- Linear warmup (3 epochs) → ReduceLROnPlateau / CosineAnnealingLR
- Gradient clipping, early stopping, best-model checkpointing
- IU-dropout 数据增强
- Mixed precision (AMP) + Gradient accumulation
- 评估: MSE, MAE, Spearman, NDCG@5, TopK Recall, Identity Suppression, Hard Slot Recall

### (10) data/ — 数据

**dataset.py**:
- DependencyDataset: 从 JSONL 加载 `{task, prompt, information_units, dependency_labels}`
- DatasetRecord: 验证 IU 数与标签数一致
- collate_fn: 填充标签到 max_N (用 0.0)
- collate_fn_with_dropout(dropout_prob): 训练时随机丢弃 IU

**split.py**: 随机/模板分割

---

## 六、关键脚本速查

| 脚本 | 用途 | 示例命令 |
|------|------|---------|
| `parse_iu.py` | 纯 IU 解析 | `python scripts/parse_iu.py --prompt "..." --task-type travel_planning --parser rule` |
| `run_inference.py` | 解析+依赖预测 | `python scripts/run_inference.py --prompt "..." --checkpoint checkpoints/best_model.pt --device cuda` |
| `run_te_msi_pipeline.py` | 完整管线 | `python scripts/run_te_msi_pipeline.py --prompt "..." --dependency-checkpoint checkpoints/travel/best_model.pt --device cuda` |
| `train_dependency.py` | 训练模型 | `python scripts/train_dependency.py --train data/travel_privacy_train.jsonl --device cuda` |
| `shapley_label.py` | Shapley 伪标签 | `python scripts/shapley_label.py --num-prompts 50 --device cuda --judge --output data/labels.jsonl` |
| `generate_privacy_prompts.py` | 生成旅游隐私 prompt | `python scripts/generate_privacy_prompts.py --num-samples 2000` |
| `hybrid_parse.py` | 规则+LLM混合解析 | `python scripts/hybrid_parse.py --device cuda --max-llm-samples 50` |

---

## 七、training/ 训练系统参数

### ModelConfig (configs/model.yaml)

```yaml
backbone_name: "sentence-transformers/all-MiniLM-L6-v2"
freeze_backbone: true
d_model: 256
n_heads: 8
attn_dropout: 0.1
mlp_hidden_dim: 128
mlp_dropout: 0.1
mlp_activation: "relu" | "gelu"
loss_type: "mse" | "huber"
```

### TrainConfig (configs/train.yaml)

```yaml
lr_backbone: 1e-5
lr_projection: 5e-5
lr_head: 1e-4
warmup_epochs: 3
scheduler_type: "plateau" | "cosine" | "none"
epochs: 50
batch_size: 16
grad_clip_norm: 1.0
early_stop_patience: 10
val_split: 0.2
iu_dropout: 0.0  # 训练时IU丢弃概率
mixed_precision: false
```

---

## 八、当前状态与后续工作

### 已完成
- [x] 英语旅游规则解析器 (20+ 类别)
- [x] 医疗诊断规则解析器
- [x] Cross-Attention Dependency 模型
- [x] 完整 Shapley 伪标签管线 (schema LOO + MC + LLM Judge + 校准)
- [x] 动作分配框架 (500行变换引擎)
- [x] 领域路由 (travel/medical/mixed)
- [x] 隐私风险评估器
- [x] 2000 条旅游隐私 prompt 生成
- [x] 混合解析 (规则 + LLM)
- [x] 医疗/旅游语义 priors

### 待完成
- [ ] 用 GPT-4 / Claude API 做真正的 Shapley 依赖度评估 (而非 0.5B/8B 小模型 ROUGE)
- [ ] 训练高质量旅游 + 医疗 dependency 模型
- [ ] 完成 allocation/ 中 exposure_estimator 和 utility_estimator 的真实实现
- [ ] 训练 domain-specific dependency checkpoint (checkpoints/travel/best_model.pt)
- [ ] 端到端 pipeline 测试
- [ ] 医疗领域的 negation detection 集成到解析管线
- [ ] post_calibration 的医学动态 floor 完善

### 关键注意事项
1. **Shapley 标签质量取决于评估器**: LLaMA-3-8B + ROUGE-L 的标签噪声很大。
   推荐: GPT-4o API 做 0-10 功能评分, 或使用 schema 覆盖率作为快速替代方案。
2. **checkpoints/ 目录**: 存储训练好的模型。按领域分: best_model.pt (通用),
   prior_model.pt (规则标签), shapley_model.pt (Shapley 标签),
   应组织为 checkpoints/travel/best_model.pt 和 checkpoints/medical/best_model.pt。
3. **解析器的类别名可能不一致**: 始终通过 category_normalizer 归一化后再输入模型。
4. **InformationUnit 有 start/end span 字段**: 去重和变换时务必保留。
5. **训练数据格式**: JSONL, 每行 `{"task": {...}, "prompt": "...", "information_units": [...], "dependency_labels": [...]}`
