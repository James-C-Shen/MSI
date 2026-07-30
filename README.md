# TE-MSI 端到端推理

本仓库只保留 TE-MSI（True-Exposure-aware Minimum Sufficient Information）
端到端推理所需的核心代码、冻结配置和命令行入口，不包含实验脚本、训练脚本、
测试接口、样例数据或历史文档。

## 推理链路

```text
用户 Prompt
  -> 本地领域路由与 Information Unit（IU）解析
  -> 本地任务依赖度与隐私风险估计
  -> IU 类型判定与动作候选生成
  -> Fast-TIE 约束搜索
  -> 云请求构造与边界一致性校验
  -> OpenAI-compatible API 或本地 Hugging Face 模型
  -> 可信本地模型融合
  -> JSON 结果
```

原始 Prompt 仅用于本地解析与最终融合。发往云端的唯一内容是经过
`CloudRequestBuilder` 构造并通过一致性校验的最小请求。

## 两分支动作空间

每个 IU 只允许进入一条三状态分支：

| IU 类型 | 合法状态链 |
| --- | --- |
| 数值型 | `local -> obfuscate -> Disclose` |
| 其他类型 | `local -> abstract -> Disclose` |

搜索从 `local` 开始，邻居生成和穷举搜索都只能在该 IU 的合法分支内移动。
终止动作统一使用 `disclose` 序列化；代码中不再保留旧的终止状态名。

命名在所有层级保持一致：

- 枚举：`InformationAction.DISCLOSE`
- 状态值与 JSON：`disclose`
- 全量披露基准：`AllDisclosePolicy` / `all_disclose`
- 搜索锚点、审计字段、效用对比字段和请求边界原因码均使用 `disclose`

旧状态字符串不再作为合法输入，历史结果需要先迁移为 `disclose` 再读取。

数值型判定按以下优先级执行：

1. IU 或 `metadata` 中的 `is_numeric=true`；
2. `value_type`、`data_type`、`information_type` 或 `scalar_type` 明确标记为
   number、integer、float、decimal、quantity、measurement、amount、currency、
   percentage 等；
3. 原始值本身是 Python 数值；
4. 语义类别属于年龄、日期、时长、出发时间、预算、酒店星级、化验结果、
   生命体征、收入、债务或资产。

电话号码、账号和证件号属于标识符，不会仅因包含数字而进入数值分支。

## 安装

Python 版本要求为 3.10 或更高。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[models,api]"
```

Windows PowerShell 激活命令：

```powershell
.\.venv\Scripts\Activate.ps1
```

模型权重和依赖度 checkpoint 需要预先放在服务器本地。正式推理不会自动下载
模型；离线部署时请确保所有路径均指向本地目录。

## 配置

复制环境变量模板并填写密钥、模型和 checkpoint 路径：

```bash
cp .env.example .env
```

关键配置：

```dotenv
MSI_CLOUD_BACKEND=openai
OPENAI_API_KEY=...
MSI_CLOUD_MODEL=gpt-4.1-nano
MSI_CLOUD_BASE_URL=https://api.openai.com/v1
MSI_LOCAL_MODEL_PATH=/models/local-refiner
MSI_DEPENDENCY_BACKBONE_PATH=/models/all-MiniLM-L6-v2
MSI_DEVICE=cuda
MSI_ACTION_SEARCH=operationalize_pq
```

如使用兼容 OpenAI 协议的其他服务，只需调整 API key 环境变量、base URL 和
模型名。完全本地推理可设置 `MSI_CLOUD_BACKEND=hf`，并提供
`MSI_CLOUD_MODEL_PATH`。

## 运行

安装后推荐使用正式 CLI：

```bash
te-msi-infer \
  --prompt "患者 65 岁，血压 165/95，请给出诊疗建议。" \
  --task-type medical_recommendation \
  --instruction "给出诊疗建议" \
  --domain medical \
  --checkpoint-dir /models/checkpoints \
  --output outputs/result.json
```

也可以直接运行模块入口：

```bash
python -m te_msi \
  --prompt-file request.txt \
  --task-type travel_planning \
  --instruction "根据用户约束生成旅行方案" \
  --domain travel
```

可用 `--skip-local-refine` 跳过可信本地融合，但仍会执行解析、动作搜索、Fast-TIE
估计、云边界校验和云端推理。

## 输出

结果 JSON 的主要字段包括：

- `information_units`：解析后的 IU、依赖度和隐私风险；
- `allocation_policy`：每个 IU 的动作、变换文本和云端可见性；
- `minimal_cloud_request`：实际发送到云端的请求；
- `request_emission_manifest`：源 IU 到云请求的逐项映射；
- `request_emission_consistency`：云边界一致性结果；
- `msi_status` 与 `msi_representation`：MSI 状态和正式表示；
- `cloud_response`：云模型响应；
- `final_response`：可信本地融合后的最终响应；
- `metadata`：模型、配置哈希、Fast-TIE 和运行诊断信息。

若搜索不可行或效用无法正式评估，结果会显式标记为 `infeasible` 或
`unevaluated`，不会把占位效用或 dry-run 结果报告成正式 MSI。

## 核心目录

```text
te_msi/
  allocation/   动作分支、候选生成和约束搜索
  parser/       IU 与任务解析
  dependency/   任务依赖度推理和校准
  privacy/      隐私风险估计
  exposure/     Fast-TIE 暴露估计
  pipeline/     云请求、模型客户端和端到端编排
  utility/      任务效用估计
  config/       环境变量与打包后的冻结配置
```

核心入口为 `te_msi.cli:main`，程序化入口为
`te_msi.pipeline.te_msi_pipeline.TEMSIPipeline`。
