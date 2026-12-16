# 开发文档

## 1. 目标与边界

做一个用于求职展示的工业设备维护 Agent 原型：用户在单页 Web 界面选择一段历史轴承振动数据，查看趋势与异常指标，获得有维护手册出处的排查建议，并确认或驳回报告。页面始终标注“历史数据回放”。系统只给可能原因和下一步检查项，不宣称确认根因。

首版以正常、异常、证据不足三个 CWRU 固定样例建立流程；现已加入 VIT 录制文件案例和 Zenodo 指标案例。暂不做真实设备接入、实时流、多 Agent、预测模型或工单系统。

## 2. 技术结构

Python + FastAPI 提供接口；LangGraph 执行有限流程；DeepSeek API 生成结构化报告；本地 embedding 模型与向量索引检索手册；SQLite 保存分析与人工确认。前端是简洁单页，不引入复杂前端框架。首版检索已选 FastEmbed 的 `BAAI/bge-small-en-v1.5` 与本地 NumPy 余弦索引，避免额外运行向量数据库。模型名和密钥从环境变量读取，密钥不入库；阈值由本地基线文件按代码中的规则计算，依赖版本由项目依赖文件约束。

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

实测数据为 [CWRU 正常基线 `Normal_0`（97.mat）](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) 和 [12 kHz 驱动端内圈缺陷 `IR007_0`（105.mat）](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data)。两者均为 0 HP，记录转速分别为 1796、1797 rpm；故障是试验台人工制备的单点缺陷，不能当作现场自然故障。[实验说明](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures) 知识库采用 [SKF 官方媒体库的轴承检查与排查 PDF](https://cdn.skfmediahub.skf.com/api/public/093168a92d25cc46/pdf_preview_medium/093168a92d25cc46_pdf_preview_medium.pdf)。原始文件从官方来源下载到本地，不重新分发；CWRU 数据的再分发授权尚未核实。

离线导入显式选择 `.mat` 驱动端通道，验证一维、有限数值和 12,000 Hz；按 12,000 点切成不重叠的 1 秒窗口，尾部不足一窗舍弃。每窗记录来源文件、负载、通道、窗口序号和 SHA-256。`condition_label` 仅供离线评估，运行时接口和提示词不得读取。图表可下采样至最多 600 点，RMS 必须使用完整窗口。单位未核实前，界面标为“原始振动数值”，不擅自标成 g 或 mm/s。

## 4. 检测、检索与报告规则

检索时逐片段核对 `text_hash = SHA-256(UTF-8 文本)`，哈希不符则要求重建索引；三套固定案例评估也核对已保存证据快照的文本哈希。该检查发现文本意外变化，不能代替人工判断引用是否在语义上支持报告。
开发者对照手册发现，模型可能把额外的工况信息需求附在只引用 Table 1c 的检查动作后。波形报告提示词现要求每条建议的全部动作和附加条件均由其引用片段直接支持；缺少的载荷、转速等信息只能作为分析限制说明。此约束仍须通过人工复核检验，不能视作自动语义证明。

每窗计算 `RMS = sqrt(mean(value²))`，与同负载正常基线 RMS 中位数比较。实测 `97.mat` 的 20 个完整窗口 RMS 为 0.07126–0.07603；`105.mat` 的 10 个完整窗口为 0.28930–0.29398。演示版用 `97.mat` 前 10 窗拟合：基线中位数 0.0731819，阈值取拟合窗口最大 RMS 的 1.1 倍，即 RMS 比值 1.11535、绝对值 0.0816234。剩余 10 个正常窗口 0 次报警，10 个故障窗口全部报警。这只是两个实验文件上的演示检查，且正常拟合与检查窗口来自同一文件，不能据此声称跨设备泛化性能。阈值版本记为 `cwru-0hp-rms-v1`。RMS 只能说明振动水平变化，不能定位故障部位。

SKF PDF 已验证可解析，共 106 页；“Symptom C: Excessive vibration levels”出现在 PDF 第 12 页。手册按页分块，片段保留 `chunk_id`、文件名、PDF 页码、原文和哈希。当前固定振动检索从候选片段中选第 12 页症状表和第 9 页监测说明，最多返回 2 段。生成报告时，每个可能原因和建议检查项引用本次检索的片段 ID。程序校验 ID 存在、建议有引用、`anomaly` 状态与 RMS 检测一致，并固定附上不能确定根因和剩余寿命的限制；自动校验无法证明模型正文措辞或引用的语义正确，仍须人工核查。无相关证据或引用不合格时输出 `insufficient_evidence`，不强行归因；索引损坏、检索服务报错是系统失败，不伪装成证据不足。

当前检索采用 **BM25 + 单位向量余弦相似度（RRF 融合）**，并设置经验校准的 `MIN_SCORE = 0.65` 与 `DEFAULT_TOP_K = 4`。固定英文排查问题命中 PDF 第 12 页、排名第 1，得分约 0.768；英文同域问题（0.733–0.776）与经词表映射的受控中文维护提问（0.754–0.768）通过筛选，域外及越界问题（如剩余寿命、确定根因或无关话题）被门控或门槛过滤返回空列表，不调用 DeepSeek。`scripts/evaluate_retrieval.py` 输出中英文多问题检索评估到 `logs/retrieval_evaluation.json`。波形特征层除 RMS 外，还确定性计算 FFT 峰值、≥1000 Hz 高频能量占比、Hilbert 包络主频、峭度与波峰因数。未加载基线或索引时返回系统错误，不调用 DeepSeek。

## 5. 数据模型与流转

对外 JSON 使用 `snake_case`、UTF-8、UTC ISO 8601 时间；数值不可为 NaN/Infinity。

| 模型 | 必需字段 | 用途 |
| --- | --- | --- |
| `Sample` | `sample_id`, `source_file_id`, `sample_rate_hz`, `load_hp`, `channel`, `window_index`, `values_sha256`, `default_question` | 定位完整本地窗口；预置问题随样例保存，评估标签另存 |
| `SampleView` | `sample_id`, `duration_s`, `plot_points[{time_s,value}]` | 前端趋势图，不含完整波形和标签 |
| `Detection` | `rms`, `baseline_rms`, `rms_ratio`, `threshold_ratio`, `is_anomaly`, `method_version` | 确定性异常判断 |
| `Evidence` | `chunk_id`, `title`, `page_number`, `text`, `text_hash`, `score` | 可核对的手册证据 |
| `Report` | `status`, `observations[]`, `possible_causes[{text,evidence_ids}]`, `recommended_checks[{text,evidence_ids}]`, `limitations[]` | `status` 为 `normal`、`anomaly` 或 `insufficient_evidence` |
| `Analysis` | `analysis_id`, `sample_id`, `question`, `run_status`, `detection`, `evidence[]`, `report`, `error_code`, `error_detail`, `created_at`, `model_id`, `latency_ms`, `token_usage` | 一次完整分析及失败状态；开放案例另含来源信息 |
| `Review` | `analysis_id`, `decision`, `note`, `reviewed_at` | 一次确认或驳回；每次分析最多一条 |

LangGraph 状态保存样例 ID、问题、检测、频谱包络摘要、证据和报告，不放完整波形。节点顺序：`detect` 读取样例并计算 RMS 与频谱/包络指标；越界提问（如剩余寿命/确定根因）或非异常样例下的自定义提问直接进入 `insufficient`；正常且使用默认问题时，直接生成规则化 `normal` 报告；其他预置或受控中文问题进入 `retrieve`（混合检索并过滤 `MIN_SCORE`）、`generate` 调 DeepSeek（可恢复错误最多重试一次）、`verify` 校验结构、引用 ID、RMS 状态和已知不当因果表述。图执行结束后由 `run_analysis` 保存 SQLite；没有独立 `persist` 节点。检索无相关证据时跳过模型并生成 `insufficient_evidence` 报告。人工确认由独立接口处理，不放进图中断态。

SQLite 用 `analyses.payload` 保存完整结果及引用片段快照，`reviews` 以 `analysis_id` 为唯一键保存人工决定；当前没有独立的 `analysis_evidence` 表。波形与索引留在可重建的本地文件中。

## 6. API 与页面

模型调用失败的分析记录另存 `error_detail`，只取 `http_状态码`、`timeout`、`transport_error` 或 `invalid_model_response` 等类别，不保存响应正文、请求内容或 API Key。超时、连接错误、HTTP 408/429/5xx 最多重试一次；认证和请求格式等不可恢复的 4xx 错误不重试。历史记录没有该字段时视为未知原因。

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `GET /api/samples` | 无 | 样例摘要列表 |
| `GET /api/samples/{sample_id}` | 无 | `SampleView` |
| `POST /api/analyses` | `{ "sample_id": "...", "question": null }` | `question` 为 `null` 时使用样例的 `default_question`；也可传 1–300 字的问题（支持受控中文维护提问，越界或未命中证据返回 `insufficient_evidence`）。返回 `Analysis` 或明确错误 |
| `GET /api/analyses/{analysis_id}` | 无 | `Analysis` 和可选 `Review` |
| `POST /api/analyses/{analysis_id}/review` | `{ "decision": "confirmed|rejected", "note": "..." }` | `Review`；重复审阅返回 409 |

分析使用同步请求与服务端超时。成功完成（包括 `insufficient_evidence`）返回 HTTP 201、`run_status=completed`、`error_code=null`。模型超时或检索故障返回 502/503，并在可写时保存 `run_status=failed`、`report=null`、`error_code`，响应附 `analysis_id` 便于查询；存储本身失败返回 503、`analysis_id=null`，不声称已保存。输入无效返回 400，不创建分析记录。页面有样例选择、预置或自填问题、趋势图、指标、证据卡、报告和确认按钮；提交期间禁用重复点击。仅 `completed` 的分析可审阅。

成功响应示例（数值、ID 和片段文本均为格式示意，不是实测结果）：

```json
{
  "analysis_id": "5a1c3d77-9dd4-4c46-971a-30b578354831",
  "sample_id": "cwru-ir007-0-de-w002",
  "question": "振动异常时应该检查什么？",
  "run_status": "completed",
  "detection": {"rms": 0.28, "baseline_rms": 0.10, "rms_ratio": 2.8, "threshold_ratio": 2.0, "is_anomaly": true, "method_version": "rms-v1"},
  "evidence": [{"chunk_id": "skf-p12-c03", "title": "Troubleshooting", "page_number": 12, "text": "<本地手册片段>", "text_hash": "<sha256>", "score": 0.82}],
  "report": {"status": "anomaly", "observations": ["RMS 高于同负载基线。"], "possible_causes": [{"text": "需排查润滑或安装因素。", "evidence_ids": ["skf-p12-c03"]}], "recommended_checks": [{"text": "检查润滑状态与轴承配合。", "evidence_ids": ["skf-p12-c03"]}], "limitations": ["仅凭 RMS 不能确认根因。"]},
  "error_code": null,
  "created_at": "2026-11-28T08:00:00Z",
  "model_id": "<配置的模型名>",
  "latency_ms": 2300,
  "token_usage": {"input_tokens": 600, "output_tokens": 180}
}
```

证据不足同样返回 201：`report.status="insufficient_evidence"`、`possible_causes=[]`、`recommended_checks=[]`、`limitations` 写明缺少什么；`evidence` 可为空。正常规则路径返回 `evidence=[]`、`model_id=null`、token 数均为 0。系统失败示例：HTTP 502，`{"error":{"code":"llm_failed","message":"分析服务暂时不可用"},"analysis_id":"5a1c3d77-9dd4-4c46-971a-30b578354831"}`；查询该 ID 得到 `run_status="failed"`、`report=null`。存储失败时 `analysis_id=null`。

## 7. 验收与实施顺序

### 三分钟演示走查

演示前按 README 的快速运行步骤下载并校验 VIT 1100 rpm 数据、获取 SKF PDF、建立索引、配置本机 DeepSeek Key，然后启动页面。先运行 `python -m scripts.audit_taper_speed --download` 和 `python -m scripts.evaluate_taper_cases --live`；后者会对异常案例调用 DeepSeek，生成最新的来源与引用复核包。页面只自动恢复浏览器里最后一次分析，因此现场仍需分别点击两个案例的“开始分析”；为模型调用预留数秒，网络不可用时改用复核包展示已保存报告。

1. **0:00–0:40**：选择 `case-d`，指出这是历史健康录制的留出窗口；展示去均值 RMS、1100 rpm 基线、阈值与不报警结果。强调基线来自另一份健康录制。
2. **0:40–1:35**：选择 `case-e`，展示同转速故障试次的窗口和越线结果；打开 Agent 报告，逐项对照 SKF 原文片段、PDF 页码和引用 ID。把“可能原因”表述为待排查方向，不宣称识别出滚动体故障。
3. **1:35–2:15**：展示来源 URL、官方 MD5、匿名录制 ID 和窗口 SHA-256；说明文件名中的公开故障标签不进入提示词。打开 `logs/taper_review_packet.md`，说明自动检查与独立工程师语义复核的分工。
4. **2:15–3:00**：打开 `logs/taper_speed_audit.json`，说明按录制文件分组的 1100 rpm 留出结果，以及固定阈值在 1300 rpm 健康录制上的 4/10 窗口误报。结尾指出案例来自少量实验录制，尚无跨设备或现场诊断准确率证明。

演示时不要把页面“确认”按钮当作已获得独立工程师认可；只有实际审阅人逐条核对并记录理由，才能计入独立复核。

### 独立工程师复核

运行 `python -m scripts.evaluate_taper_cases`，打开 `logs/taper_review_packet.md`（机器可读版本为 `logs/taper_case_evaluation.json`）。对 `case-d`、`case-e` 逐项核对来源链接、官方 MD5、窗口哈希和 RMS；再按每个引用 ID 阅读手册原文，尤其核对 SKF PDF 第 12 页 Table 1c 与第 9 页监测说明。分别判断每条原因是否只作为待排查方向、检查动作是否由所引片段支持、是否把表格层级误写成因果链，以及是否越界断言根因或剩余寿命。通过页面对每份最新报告确认或驳回并写明具体依据；开发者自查不计作独立审阅。当前系统不验证审阅者身份，因此独立审阅完成状态仍需外部证据确认。

固定案例评估均读取每个案例最新一次分析；若最新运行失败，输出 `run_status`、`error_code` 和可用的脱敏 `error_detail`，并判定该案例未通过，不用较早的成功报告替代。
对 CWRU 与 VIT 固定案例还须核对保存的 `question` 与当前预置问题完全一致；用户自由提问的报告不能作为固定案例的验收结果，需用 `--live` 重新生成预置问题报告。

固定演示：正常样例不报警；异常样例展示数据与手册支持的排查建议；证据不足样例使用有效振动窗口与预置的具体根因问题，拒绝无依据归因。问题存于样例的 `default_question`，前端可编辑，但评估时使用预置文本。评估记录窗口来源和哈希、检测值、检索命中、引用语义核查、报告状态、耗时和 token 用量。三个演示样例不构成统计性能证明。

实施状态：样例 API、RMS 检测、SKF 索引、LangGraph、DeepSeek 报告、SQLite 审阅和单页前端均已实现。CWRU、VIT 和 Zenodo 指标案例已有自动评估；VIT 另有按录制文件分组的审计和供独立工程师使用的复核包。自动结构检查不能替代引用语义复核，VIT 独立复核覆盖仍为 0/2。下一阶段是独立语义复核、检索门槛选择、CWRU 单位及再分发条件核实，以及三分钟演示脚本。`python scripts/validate_sources.py` 可复核 CWRU RMS 与 PDF 页码（依赖 `numpy scipy pypdf`）。

固定案例评估（2026-11-28）：`python -m scripts.evaluate` 对三个已保存案例的状态、引用 ID 和检索页码检查均通过。人工复核最新异常报告 `795ed374-658f-4a84-9658-48bcddc62ec5`：三条可能原因和三条检查建议均指向 SKF PDF 第 12 页的振动过高表；该页的“配合过松、污染、表面损伤”等条目支持其作为待排查方向。检查动作是基于表中原因作出的建议，并非故障已被确诊。先前的报告曾把相邻症状表混入振动原因，现通过按版面分离第 12 页左右两栏、只检索振动表及监测说明予以修正。自动检查仍不能证明语义正确，后续模型或手册版本变化后须重新人工核查。

## 8. 后续数据来源与开源边界

已核验 [Zenodo 轴承状态数据集](https://zenodo.org/records/16842422)：`Machines_Data.csv` 可直接下载，约 3.8 MB、21,645 行、16 列，无空值。标签 1–7 分别对应正常润滑、无润滑、过润滑、内圈故障、外圈故障、滚动体故障和磨粒污染；字段包含振动速度 RMS、加速度 RMS/峰值、峰值因子及温度，另有两组相邻时刻特征。官方许可为 CC BY 4.0，可在署名、附许可证链接并注明修改的条件下再分发。它适合扩展原因类别与多指标分析，但只有指标，没有原始波形、工况变化、维修工单或单条记录的时间/设备 ID；相邻时刻特征还可能造成随机划分训练/测试时的数据泄漏，不能把随机行准确率当作跨设备泛化效果。

[帕德博恩大学轴承数据集](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download)提供振动、电流、转速、扭矩、径向载荷、温度、损伤事实表和测量记录，适合第二阶段验证工况感知分析。官网公开下载单个约 150–178 MB 的压缩包，但许可为 CC BY-NC 4.0，非商业限制与开源仓库中的自由复用目标不一致。项目只提供官方获取脚本/说明和适配器，不将原始数据或衍生样本放进仓库；若后续需要商业使用，先向权利人申请许可。

当前 CWRU 数据继续用于最小演示。Zenodo 数据已下载并通过官方 MD5 校验；`scripts/fetch_open_data.py` 可复现下载，`scripts/evaluate_open_data.py` 输出独立数据审计。实测 21,644 对相邻行中有 21,638 对的 `_2` 五项特征与下一行主特征完全相同；7 类标签各自连续成块，缺少设备/实验 ID，不能用随机行划分估计泛化性能。当前仅将其用于独立案例与数据质量研究；界面明确标出指标数据与 CWRU 原始波形的区别。不同数据集的数值、单位和阈值不能直接混用。任何新增案例均保留来源 URL、版本/DOI、许可、字段映射及原始文件哈希。

指标案例现有独立 `LangGraph` 路径：读取五项指标（不传公开标签）→ 检索 SKF 振动手册 → DeepSeek 生成 `exploratory` 报告 → 校验引用 → 保存 SQLite，记录来源、行号和官方文件 MD5。目录 API 和案例 ID 不暴露标签；页面要求先记录确认或驳回理由，再从独立接口揭示公开标签。官方 CSV 可查阅，因此这是演示盲评流程，不是保密机制。评估导出人工复核覆盖数。无基线和工况，因此不执行异常检测或故障分类，也不复用 CWRU 阈值。案例 ID 盲化后已重跑七种状态的最新案例，需调用模型的三例实际调用 DeepSeek，七例结构与引用自动检查通过。人工阅读旧报告发现相近的条件性检查方向，不能据此区分七种真实标签；这不构成模型诊断能力证明。评估不做随机行切分，不计算分类准确率。

后续审计发现公开状态 4–7 的 13,082 行全部出现 `a-Peak < a-RMS`，且 `Crest` 与数据页描述的 `a-Peak / a-RMS` 不符。字段单位或处理口径尚未核实，不能断言原始数据错误；当前质量门槛对这四类案例直接返回 `insufficient_evidence`，不检索手册或调用 DeepSeek。其余三类继续探索性分析。案例 ID 盲化后最新七案例自动评估为 7/7：四例为质量门槛触发，三例实际调用 DeepSeek；复核备注 0/7。旧 ID 的报告仍保留在 SQLite，但不替代新案例的最新结果。独立工程师语义复核仍未完成。

[该系列较早的原始数据说明](https://zenodo.org/records/7589904)明确将 `a-RMS` 和 `a-Peak` 都标为 m/s²、`Crest` 定义为 Peak/RMS；但不能据此直接证明扩展版 CSV 的处理过程一致。当前门槛是保守暂停解释，须由数据作者或原始采集说明澄清字段后才能移除。

下一候选是[渥太华大学 UORED-VAFCLS v5](https://data.mendeley.com/datasets/y2px5tg92h/5)，官方许可 CC BY 4.0，20 个轴承各有健康、发展中、故障三个阶段，共 60 组 42 kHz、10 秒原始数据，包含振动、声学、载荷、速度及温度信息。该结构允许按物理轴承 ID 分组评估，避免同一轴承不同阶段或窗口跨训练与测试。尚未下载和核查文件布局；本环境访问 Mendeley 文件 API 时 TLS 握手失败。迁移前必须取得至少一组原始文件，核对通道单位、标签和轴承 ID，并明确训练/评估按轴承分组。当前 Zenodo 指标数据保留为质量门槛示例，不再作为诊断性能依据。

可下载的备选原始波形为[VIT 锥滚子轴承数据](https://zenodo.org/records/22109737)，CC BY 4.0。已获取健康和滚动体故障在 1100 rpm 下各两个试次共四份文件，官方 MD5 均匹配。`scripts.validate_taper_data` 验证 `Time`（秒）与 `x/y/z`（g）列、12800 Hz 采样且无缺失或非有限数值。健康两次分别有 140985、137180 行，故障两次分别有 130410、130846 行；去均值后 x 轴 RMS 分别约为健康 0.201g/0.207g、故障 0.597g/0.566g。健康文件另有 `EXI` 力列，不能按固定列位置读入。1100 rpm 的留出试次按完整录制文件分组审计，不能据此宣称跨设备泛化。1300 与 1500 rpm 健康第二试次经下载后确认字节完全相同，真实转速不明，跨速审计已排除该文件；剩余的 1300 rpm 健康第一试次在 1100 rpm 阈值下有 4/10 个窗口越线。

## 9. Git 与开源约定

`develop` 集成已验证工作，默认 `main` 仍是早期文档版本；完整实现通过草稿 PR #1 等待发布审阅。任务从 `develop` 创建 `feature/*`、`fix/*`、`docs/*` 分支。合入前检查功能、固定案例结果、数据来源及密钥。API Key、原始大数据、PDF、索引、SQLite 和日志均不提交。仓库：[cheny-piece/industrial-maintenance-agent](https://github.com/cheny-piece/industrial-maintenance-agent)。代码已采用 MIT 许可证，原始数据与手册遵循各自来源的许可和使用条件。
