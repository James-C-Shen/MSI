# TE-MSI 端到端推理

本目录提供一条正式的 TE-MSI 推理链路：用户提示词在本地解析为
Information Units（IU），本地估计任务依赖与隐私暴露，搜索满足任务效用阈值的
最小云端表示，经过云边界一致性校验后只发送该表示，最后由可信本地模型结合
原始提示词完成结果融合。

## 推理链路

```text
Prompt
  -> Domain routing / IU parsing
  -> Dependency and privacy scoring
  -> Action candidate generation
  -> Fast-TIE constrained allocation search
  -> Canonical cloud request + emission validation
  -> OpenAI-compatible cloud model (or local HF backend)
  -> Trusted local refinement
  -> JSON result
```

云端请求的唯一权威来源是 `CloudRequestArtifact`。在请求生成前，系统会检查
可见 IU、变换后的文本、来源 span、request hash 和 emission manifest；校验失败时
直接终止，不发送云请求。原始提示词只用于本地解析和本地融合，不会作为云端请求
的隐式上下文发送。

## 安装

```bash
python -m pip install -e '.[models,api]'
```

模型权重、依赖模型 checkpoint 和 embedding 模型需要预先放在服务器本地路径。
推理运行时不会自动下载模型；需要离线运行时，应把所有模型路径配置为本地目录。

## 配置

复制 `.env.example` 为 `.env`。环境变量不会覆盖已经由 shell 显式导出的值。

```bash
cp .env.example .env
```

生产默认使用 OpenAI-compatible 云端后端：

```dotenv
MSI_CLOUD_BACKEND=openai
OPENAI_API_KEY=...
MSI_CLOUD_MODEL=gpt-4.1-nano
MSI_CLOUD_BASE_URL=https://api.openai.com/v1
MSI_LOCAL_MODEL_PATH=/models/local-refiner
MSI_DEPENDENCY_BACKBONE_PATH=/models/all-MiniLM-L6-v2
```

如使用 DashScope、DeepSeek 或其他兼容网关，填写对应的 `MSI_CLOUD_BASE_URL`、
`MSI_CLOUD_API_KEY_ENV` 和 `MSI_CLOUD_THINKING_PARAMETER`。需要完全本地运行时，
将 `MSI_CLOUD_BACKEND` 改为 `hf` 并设置 `MSI_CLOUD_MODEL_PATH`。

## 单条推理

推荐使用安装后的 CLI：

```bash
te-msi-infer \
  --prompt '张三昨天在北京协和医院确诊 HIV，CD4=123，请生成治疗建议。' \
  --task-type medical_recommendation \
  --instruction '生成治疗建议' \
  --domain medical \
  --checkpoint-dir checkpoints \
  --output outputs/inference.json
```

也可以通过模块入口运行：

```bash
python -m te_msi --prompt-file request.txt \
  --task-type travel_planning \
  --instruction '根据用户约束生成旅行方案'
```

`--skip-local-refine` 只跳过可信本地融合，仍会执行完整的解析、分配、边界校验和
云端推理。正式使用时建议保留本地融合，以便本地可信信息修正云端回答。

## 输出

结果 JSON 至少包含以下字段：

- `information_units`：IU、依赖分数和隐私风险；
- `allocation_policy`：每个 IU 的动作及其可见性；
- `minimal_cloud_request`：实际发送到云端的请求文本；
- `request_emission_manifest`：源 IU 到云请求的逐项映射；
- `request_emission_consistency`：云边界校验结果；
- `msi_status` / `msi_representation`：MSI 状态与正式表示；
- `cloud_response`：云端回答；
- `final_response`：本地可信融合后的最终回答；
- `metadata`：模型后端、请求 hash、Fast-TIE 配置和运行诊断。

当搜索不可行或任务效用不可评估时，结果会显式标记状态，不会把 dry-run、占位
效用或不可行策略伪装成正式 MSI。

## 安全边界

1. 云端只接收经过 `CloudRequestBuilder` 生成并校验的请求。
2. 本地 IU 被标记为 `LOCAL` 时，源提示词中的重复出现也会被清理。
3. 云端返回不会自动获得本地私有上下文；本地融合是单独的可信阶段。
4. API key 只从环境变量读取，不写入结果 JSON 或仓库。
5. 云端空响应、模型身份不匹配和不可重试错误会失败关闭。
