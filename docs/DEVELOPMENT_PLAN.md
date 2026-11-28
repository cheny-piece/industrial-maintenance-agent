# 开发文档

## 1. 目标与边界

做一个用于求职展示的工业设备维护 Agent 原型：用户在单页 Web 界面选择一段历史轴承振动数据，查看趋势与异常指标，获得有维护手册出处的排查建议，并确认或驳回报告。页面始终标注“历史数据回放”。系统只给可能原因和下一步检查项，不宣称确认根因。

首版只做正常、异常、证据不足三个固定样例。暂不做真实设备接入、实时流、多 Agent、预测模型或工单系统。

## 2. 技术结构

Python + FastAPI 提供接口；LangGraph 执行有限流程；DeepSeek API 生成结构化报告；本地 embedding 模型与一个向量库检索手册；SQLite 保存分析与人工确认。前端是简洁单页，不引入复杂前端框架。模型名、阈值和依赖版本写入配置，密钥只从环境变量读取。

```text
CWRU .mat ──离线导入/切窗──> 本地样例 ──> 页面趋势图
                                  │
                                  ▼
                           LangGraph: 检测 → 检索 → 生成 → 校验 → 保存
                                           ▲
SKF 手册 PDF ──按页分块/embedding──> 本地向量索引
                                  │
                                  ▼
                        页面报告 → 人工确认/驳回 → SQLite
```

原始波形、PDF 和索引不提交 Git。DeepSeek 只接收检测摘要和少量检索片段，不接收全部波形、评估标签或本地路径。

## 3. 数据源与输入

候选数据为 [CWRU 官方轴承数据](https://engineering.case.edu/bearingdatacenter/download-data-file) 的正常基线和 12 kHz 驱动端故障文件；实验故障为人工制备，不能当作现场自然故障。[实验说明](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures) 候选知识库为 [SKF 官方维护手册](https://www.skf.com/binaries/pub12/Images/0901d1968013be94-SKF-bearing-maintenance-handbook---10001_1-EN%281%29_tcm_12-463040.pdf) 的检查与排查章节。原始文件从官方来源下载到本地，不重新分发。

离线导入显式选择 `.mat` 驱动端通道，验证一维、有限数值和 12,000 Hz；按 12,000 点切成不重叠的 1 秒窗口，尾部不足一窗舍弃。每窗记录来源文件、负载、通道、窗口序号和 SHA-256。`condition_label` 仅供离线评估，运行时接口和提示词不得读取。图表可下采样至最多 600 点，RMS 必须使用完整窗口。单位未核实前，界面标为“原始振动数值”，不擅自标成 g 或 mm/s。

## 4. 检测、检索与报告规则

每窗计算 `RMS = sqrt(mean(value²))`，与同负载正常基线 RMS 中位数比较。阈值由不参与演示的正常窗口固定；再用独立窗口检查误报、漏报。若 RMS 不足以区分选定样例，记录结果后调整样例或增加一个特征，不为了演示反向调参。RMS 只能说明振动水平变化，不能定位故障部位。

手册按页分块，片段保留 `chunk_id`、文件名、PDF 页码、原文和哈希。检索最多返回 4 段。生成报告时，每个可能原因和建议检查项引用本次检索的片段 ID。程序校验 ID 存在、建议有引用、未宣称确定根因；引用是否在语义上支持建议由固定评估案例人工核查。无证据、检索失败或引用不合格时输出 `insufficient_evidence`，不强行归因。

## 5. 数据模型与流转

对外 JSON 使用 `snake_case`、UTF-8、UTC ISO 8601 时间；数值不可为 NaN/Infinity。

| 模型 | 必需字段 | 用途 |
| --- | --- | --- |
| `Sample` | `sample_id`, `source_file_id`, `sample_rate_hz`, `load_hp`, `channel`, `window_index`, `values_sha256` | 定位完整本地窗口；评估标签另存 |
| `SampleView` | `sample_id`, `duration_s`, `plot_points[{time_s,value}]` | 前端趋势图，不含完整波形和标签 |
| `Detection` | `rms`, `baseline_rms`, `rms_ratio`, `threshold_ratio`, `is_anomaly`, `method_version` | 确定性异常判断 |
| `Evidence` | `chunk_id`, `title`, `page_number`, `text`, `text_hash`, `score` | 可核对的手册证据 |
| `Report` | `status`, `observations[]`, `possible_causes[{text,evidence_ids}]`, `recommended_checks[{text,evidence_ids}]`, `limitations[]` | `status` 为 `normal`、`anomaly` 或 `insufficient_evidence` |
| `Analysis` | `analysis_id`, `sample_id`, `run_status`, `detection`, `evidence[]`, `report`, `error_code`, `created_at`, `model_id`, `latency_ms`, `token_usage` | 一次完整分析及失败状态 |
| `Review` | `analysis_id`, `decision`, `note`, `reviewed_at` | 一次确认或驳回；每次分析最多一条 |

LangGraph 状态只保存样例 ID、检测、证据、报告及错误，不放完整波形。节点顺序：`detect` 读取样例并计算指标；`retrieve` 查手册；`generate` 调 DeepSeek（失败最多重试一次）；`verify` 校验引用与措辞；`persist` 写 SQLite。输入或阈值无效时直接结束；检索无证据时跳过模型并生成证据不足报告。人工确认由独立接口处理，不放进图中断态。

SQLite 用 `analyses` 保存结果与元数据、`analysis_evidence` 保存引用快照、`reviews` 以 `analysis_id` 为唯一键保存人工决定。波形与索引留在可重建的本地文件中。

## 6. API 与页面

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `GET /api/samples` | 无 | 样例摘要列表 |
| `GET /api/samples/{sample_id}` | 无 | `SampleView` |
| `POST /api/analyses` | `{ "sample_id": "..." }` | `Analysis`，含报告或明确错误 |
| `GET /api/analyses/{analysis_id}` | 无 | `Analysis` 和可选 `Review` |
| `POST /api/analyses/{analysis_id}/review` | `{ "decision": "confirmed|rejected", "note": "..." }` | `Review`；重复审阅返回 409 |

分析使用同步请求与服务端超时。失败时保存 `run_status=failed`、`error_code`，返回错误和 `analysis_id`，便于前端查询；存储本身失败时返回错误且不声称已保存。页面有样例选择、趋势图、指标、证据卡、报告和确认按钮；提交期间禁用重复点击。

## 7. 验收与实施顺序

固定演示：正常样例不报警；异常样例展示数据与手册支持的排查建议；证据不足样例拒绝具体归因。第三个样例需要在界面上提供预置的“具体根因问题”入口，不能只靠改变数据触发。评估记录窗口来源和哈希、检测值、检索命中、引用语义核查、报告状态、耗时和 token 用量。三个演示样例不构成统计性能证明。

实施顺序：① 实测并锁定数据文件、手册、单位和许可；② 导入与检测；③ 手册索引、DeepSeek 与 LangGraph；④ API、单页前端和审阅记录；⑤ 固定样例评估与三分钟演示脚本。具体文件 ID、阈值、embedding 模型、向量库和 DeepSeek 模型名在第一阶段验证后冻结。

## 8. Git 与开源约定

`main` 保持可演示版本，`develop` 集成已验证工作；任务从 `develop` 创建 `feature/*`、`fix/*`、`docs/*` 分支。合入前检查功能、固定案例结果、数据来源及密钥。API Key、原始大数据、PDF、索引、SQLite 和日志均不提交。仓库：[cheny-piece/industrial-maintenance-agent](https://github.com/cheny-piece/industrial-maintenance-agent)。正式对外称为开源前，补充明确许可证。
