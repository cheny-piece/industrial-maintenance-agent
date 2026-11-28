# 数据流、模型与接口设计（v0.1）

本文件是实现契约。`source_file_id`、阈值数值与加速度单位须在原始数据验证后冻结。对外 JSON 统一 UTF-8、snake_case、ISO 8601 UTC 时间；浮点值必须有限，不接受 NaN/Infinity。

## 数据边界与流转

```mermaid
flowchart LR
  A[CWRU .mat 原始文件] --> B[离线导入与窗口切分]
  B --> C[本地样例清单与窗口文件]
  C --> D[FastAPI 样例查询]
  D --> E[单页前端趋势图]
  D --> F[LangGraph 分析]
  G[SKF PDF] --> H[离线解析 分块 embedding]
  H --> I[本地向量索引]
  I --> F
  F --> J[DeepSeek 报告草稿]
  J --> K[确定性引用校验]
  K --> L[SQLite 分析记录]
  L --> E
  E --> M[人工确认或驳回]
  M --> L
```

原始 `.mat`、手册 PDF、完整窗口数组及向量索引都留在本机，不进入 DeepSeek 请求。DeepSeek 只接收窗口统计摘要、检索片段和片段 ID；不接收评估标签、原始文件路径或全部采样点。API 返回趋势图下采样点，计算始终使用完整窗口。

## 离线导入

1. 读取指定 `.mat`，显式选择驱动端时间序列键；验证一维、有限数值、采样率为 12,000 Hz。
2. 按 12,000 点不重叠切窗；不足一窗的尾部舍弃并记录数量。不得跨文件切窗。
3. 将窗口写入未追踪的 `data/processed/`，生成样例清单。`sample_id` 由数据源、文件 ID、通道和窗口序号构成；窗口内容另存 SHA-256。清单的 `condition_label` 只供评估加载器读取，运行时 API 白名单排除。
4. 正常基线与演示样例按文件或不重叠窗口明确分组，避免同一窗口既参与阈值拟合又参与演示评估。
5. PDF 按页抽取、切分，写入 `manual_id`、`page_number`（PDF 页号，从 1 开始）、`chunk_id`、`text_hash` 和原文。空页跳过并记录。

## 核心模型

| 模型 | 字段与类型 | 约束 |
| --- | --- | --- |
| `SampleManifest` | `sample_id: str`, `source_file_id: str`, `source_url: str`, `sample_rate_hz: int`, `load_hp: int`, `channel: str`, `window_index: int`, `start_sample: int`, `sample_count: int`, `values_sha256: str`, `condition_label: str` | `condition_label` 仅存在离线清单；运行时仅投影其他字段 |
| `SampleView` | `sample_id`, `sample_rate_hz`, `load_hp`, `channel`, `duration_s: float`, `plot_points: list[{time_s: float, value: float}]` | 最多 600 个绘图点；不含标签和完整波形 |
| `DetectionResult` | `sample_id`, `rms: float`, `baseline_rms: float`, `rms_ratio: float`, `threshold_ratio: float`, `is_anomaly: bool`, `method_version: str` | 同单位、同负载基线；阈值未就绪则不调用模型并返回错误 |
| `EvidenceChunk` | `chunk_id: str`, `manual_id: str`, `title: str`, `page_number: int`, `text: str`, `text_hash: str`, `score: float` | 原文和页码从索引读取，LLM 不得生成或修改 |
| `Report` | `status: normal|anomaly|insufficient_evidence`, `observations: list[str]`, `possible_causes: list[{text, evidence_ids}]`, `recommended_checks: list[{text, evidence_ids}]`, `limitations: list[str]` | `evidence_ids` 必须是本次检索到的 `chunk_id`；正常状态不得列确定故障 |
| `AnalysisRecord` | `analysis_id: uuid`, `sample_id`, `created_at`, `run_status: completed|failed`, `detection`, `evidence: list[EvidenceChunk]`, `report`, `error_code: str|null`, `model_id`, `prompt_version`, `latency_ms`, `token_usage` | 失败时 `report=null`；不保存密钥 |
| `ReviewRecord` | `analysis_id`, `decision: confirmed|rejected`, `note: str|null`, `reviewed_at` | 每次分析至多一条审阅；决定不可用模型代填 |

`DetectionResult` 的输入是完整窗口数组，计算公式为 `sqrt(mean(value²))`。`baseline_rms` 和 `threshold_ratio` 来自版本化的基线配置，不从页面传入。原始数据未核实单位前，UI 只写“原始振动数值 / RMS（原始单位）”，不标成 g 或 mm/s。

## LangGraph 状态与具体节点

状态字段：`analysis_id`、`sample_id`、`sample_metadata`、`detection`、`query`、`evidence`、`draft_report`、`final_report`、`error_code`、`trace`。状态不放 12,000 个原始点或评估标签；节点需要波形时按 `sample_id` 从本地读。

| 顺序 | 节点 | 输入 | 输出及失败处理 |
| --- | --- | --- | --- |
| 1 | `detect` | `sample_id`、本地完整窗口、基线配置 | `DetectionResult`；样例或阈值无效则结束为 `invalid_sample` / `baseline_unavailable` |
| 2 | `retrieve` | 检测摘要、固定任务查询、手册索引 | 最多 4 个 `EvidenceChunk`；无可用证据时直接构造 `insufficient_evidence`，不调用 LLM |
| 3 | `generate` | 检测摘要、查询、证据片段及 ID | DeepSeek 输出符合 `Report` 草稿；超时或格式错误仅重试一次，仍失败则 `llm_failed` |
| 4 | `verify` | 草稿与本次证据集合 | 确认 ID 存在、每项建议有引用、无确定根因措辞；不合格时转 `insufficient_evidence`，记录校验原因 |
| 5 | `persist` | 最终报告与轨迹 | SQLite 写入 `AnalysisRecord`；写入失败返回 `storage_failed`，不显示“已保存” |

前端的确认/驳回是独立 API 操作，不占用 LangGraph 中断态。首版一次点击对应一次有限图运行，不进行自主工具循环。对模型无法机械判断的“引用是否语义支持建议”，用固定评估集人工核查并记录，不把 ID 校验误称为事实验证。

## HTTP 契约

| 方法与路径 | 请求 | 成功响应 | 主要错误 |
| --- | --- | --- | --- |
| `GET /api/samples` | 无 | `SampleView` 摘要列表，不含 `plot_points` | `503 data_unavailable` |
| `GET /api/samples/{sample_id}` | 无 | `SampleView` | `404 sample_not_found` |
| `POST /api/analyses` | `{ "sample_id": "..." }` | `AnalysisRecord`，HTTP 201 | `400 invalid_sample`, `503 baseline_unavailable`, `502 llm_failed` |
| `GET /api/analyses/{analysis_id}` | 无 | `AnalysisRecord` 与可选 `review` | `404 analysis_not_found` |
| `POST /api/analyses/{analysis_id}/review` | `{ "decision": "confirmed", "note": "..." }` | `ReviewRecord`，HTTP 201 | `404 analysis_not_found`, `409 already_reviewed` |

错误统一形状：`{ "error": { "code": "llm_failed", "message": "分析服务暂时不可用" }, "analysis_id": "..." }`。`POST /api/analyses` 以单次同步请求实现，设置服务端超时；超时后返回失败记录，避免页面无限等待。前端提交期间禁用重复点击；审阅接口通过数据库唯一键防重复写入。

示例响应（数值仅示意，不作为已验证阈值）：

```json
{
  "analysis_id": "5a1c3d77-9dd4-4c46-971a-30b578354831",
  "sample_id": "cwru-ir007-0-de-w002",
  "run_status": "completed",
  "detection": {"rms": 0.28, "baseline_rms": 0.10, "rms_ratio": 2.8, "threshold_ratio": 2.0, "is_anomaly": true, "method_version": "rms-v1"},
  "evidence": [{"chunk_id": "skf-p12-c03", "manual_id": "skf-maintenance", "title": "Troubleshooting", "page_number": 12, "text": "<本地抽取的原文>", "text_hash": "<sha256>", "score": 0.82}],
  "report": {"status": "anomaly", "observations": ["RMS 高于同负载基线。"], "possible_causes": [{"text": "润滑或配合问题需进一步排查。", "evidence_ids": ["skf-p12-c03"]}], "recommended_checks": [{"text": "检查润滑状态与轴承安装配合。", "evidence_ids": ["skf-p12-c03"]}], "limitations": ["仅凭 RMS 无法确认根因。"]}
}
```

## SQLite 与文件职责

`analyses` 保存 ID、样例 ID、状态、检测 JSON、报告 JSON、模型及版本、耗时和用量；`analysis_evidence` 以 `(analysis_id, chunk_id)` 保存引用快照；`reviews` 以 `analysis_id` 为主键保存决定与备注。手册原文不复制进 Git，但分析时使用的短证据片段存入本地数据库，便于回看。原始波形和向量索引保留在可重建的本地文件中，数据库不存整段波形。

## 待实测冻结

具体 `.mat` 文件 ID、信号单位、阈值比、embedding 模型、向量库和 DeepSeek 模型名仍待实际下载及本机运行后写入配置；字段名和流程先按本契约实现。
