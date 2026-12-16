# 工业设备维护 Agent

一个用于求职展示的工业设备维护原型：从历史轴承振动样例生成有手册出处的排查建议，并在简洁单页界面由人确认。当前已实现首版端到端流程。

完整目标、数据流、模型、接口与验收标准见 [开发文档](docs/DEVELOPMENT_PLAN.md)。

项目代码采用 [MIT 许可证](LICENSE)。CWRU、VIT、Zenodo 指标数据及 SKF 手册均由原发布方提供，本仓库不包含这些原始文件；使用时遵循各自来源与许可说明。

## 快速运行

需要 Python 3.10 或更新版本；CI 使用 Python 3.12。完整实现目前位于 `develop`，默认 `main` 仍是早期开发文档。以 WSL 为例，从公开仓库检出后运行：

```bash
git clone --branch develop --single-branch https://github.com/cheny-piece/industrial-maintenance-agent.git
cd industrial-maintenance-agent
python3 --version
sudo apt update && sudo apt install -y python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.validate_taper_data --download
```

从下文链接获取 SKF 手册 PDF，保存到 `data/raw/skf-troubleshooting.pdf`，然后运行：

```bash
python -m scripts.build_index
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
uvicorn app.main:app --reload
```

打开 `http://127.0.0.1:8000/` 即可选择 VIT 波形案例。原始数据与索引只保存在本地，不进入 Git。`/api/samples` 只返回已有文件的轻量目录；选中样例时才解析波形、校验文件并计算指标。直接访问缺少数据的单个案例返回 `503 data_unavailable`。

## 可选 CWRU 案例

从 [CWRU 正常基线](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) 下载 `Normal_0`（`97.mat`），从 [12k Drive End Bearing Fault Data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) 下载 `IR007_0`（`105.mat`），放入 `data/raw/`。`case-a` 是正常窗口，`case-b` 和 `case-c` 使用故障文件的不同窗口；标签仅用于评估，API 不向分析流程提供标签。可访问 `/api/samples` 和 `/api/samples/case-b` 检查样例。CWRU 原始文件不进入 Git。

## 本地维护手册索引

从 [SKF 官方媒体库](https://cdn.skfmediahub.skf.com/api/public/093168a92d25cc46/pdf_preview_medium/093168a92d25cc46_pdf_preview_medium.pdf)下载 PDF 到 `data/raw/skf-troubleshooting.pdf`，随后运行：

```bash
python -m scripts.build_index
```

首次运行会下载本地 embedding 模型到 `models/`。索引位于 `indexes/`，两者均不提交 Git。启动 API 后访问 `/api/evidence/vibration`，可以查看带 PDF 页码、片段 ID 及来源 SHA-256 的检索结果。检索层采用 **BM25 + 向量 RRF 混合检索** 与 `MIN_SCORE = 0.65` 门槛；分析流程除预置问题外，还支持受控中文维护提问（振动、温升、噪声、润滑、配合松动、对中/不平衡），而越界或未映射问题直接返回证据不足，不调用模型。运行 `python -m scripts.evaluate_retrieval` 可复核中英文多问题检索与域外拦截结果（`logs/retrieval_evaluation.json`）。此外，波形样例还会确定性计算 FFT 主频、高频能量占比、Hilbert 包络主频、峭度与波峰因数，并在页面展示。

## 启动完整演示

复制 `.env.example` 为 `.env`，在本机填入 `DEEPSEEK_API_KEY`；不要提交或分享密钥。完成波形数据与手册准备后运行 `uvicorn app.main:app --reload`，打开 `http://127.0.0.1:8000/`。CWRU 三个样例分别演示正常、振动异常和无法确定具体根因；准备 VIT 数据后还会显示两个锥滚子轴承样例。页面确认或驳回报告时须记录复核理由，刷新后会恢复上次分析和理由。报告基于实验数据和手册片段，只提供排查辅助。

开发验证：`pip install -r requirements-dev.txt && pytest -q`。自动测试使用合成窗口和模拟模型，不需要 DeepSeek Key；真实模型调用需自行配置 Key。

固定案例评估：`python -m scripts.evaluate` 复核本地已保存的三条分析，输出 `logs/evaluation.json`；加 `--live` 会重新分析并调用一次 DeepSeek。自动检查状态、引用 ID、来源窗口指纹、重算 RMS 和排查表页码，引用是否真正支持建议仍需人工阅读导出的片段与报告。

## 可开源轴承数据案例集

运行 `python -m scripts.fetch_open_data` 下载 [Zenodo 轴承状态数据集](https://zenodo.org/records/16842422)到 `data/raw/zenodo-bearing/`，脚本会校验官方 MD5。原始数据作者：Vasileios Vlachou、Theoklitos Karakatsanis、Stavros Vologiannidis、Dimitrios Efstathiou、Elisavet Karapalidou、Efstathios Antoniou、Agisilaos Efraimidis、Vassiliki Balaska、Eftychios Vlachou；DOI：10.5281/zenodo.16842422；许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目没有修改下载的 CSV；使用或再分发时须保留作者、来源、许可证及修改说明。随后运行 `python -m scripts.evaluate_open_data`，审计结果保存在 `logs/open_data_audit.json`。

该 CSV 有 21,645 行、7 种轴承状态，提供振动指标与温度，不提供原始波形。`GET /api/open-cases` 返回每类一条接近该类 a-RMS 中位数的原始记录，但不返回公开标签；案例 ID 也不编码状态。页面在记录人工复核后才通过独立接口揭示标签。这是演示中的盲评流程，不是数据保密机制；官方 CSV 仍可公开查阅。相邻行的特征高度重叠，且没有可用于跨设备划分的实验 ID，因此当前仅用作独立案例与数据质量研究，不把随机行切分的分类准确率作为诊断能力。原有 CWRU 波形流程保持独立；两套数据的单位和阈值不混用。

数据质量审计还发现：公开状态 4–7 的全部 13,082 行均有 `a-Peak < a-RMS`，且 `Crest` 与数据页描述的 `a-Peak / a-RMS` 关系明显不符。字段可能采用不同单位或处理口径，尚未核实。页面在选择这些案例时提前提示；分析流程直接返回 `insufficient_evidence`，不调用 DeepSeek。这表示数据定义待核实，不表示原始数据一定错误。

“探索排查方向”调用独立的 LangGraph 流程：只把该行五个指标交给 DeepSeek，不传公开标签；检索 SKF 手册后生成有引用的待检查方向，不做异常阈值判断。`POST /api/open-cases/{case_id}/analyses` 创建并保存报告，记录官方来源、CSV 行号和文件 MD5。页面确认或驳回指标报告时要求写明理由，刷新后恢复记录；公开标签需在复核后主动揭示。运行 `python -m scripts.evaluate_feature_cases --live` 可对 7 条固定案例重新调用 DeepSeek，去掉 `--live` 则复核已保存报告，结果在 `logs/feature_case_evaluation.json`，包含复核备注覆盖数。自动评估只检查结构、引用、来源和标签隔离；目前的备注包含开发验收记录，尚无独立工程师语义评估，结果不能解释为故障分类准确率。

## VIT 原始波形对照

每份新分析记录包含 Zenodo 来源链接、官方原文件 MD5、匿名文件 ID 与 1 秒窗口 SHA-256；评估会从本地校验过的原文件重算并核对这些字段。原文件名含试验故障标签，因此不送入 Agent 提示词。

分组审计除逐窗口越线数外，还给出逐录制文件结果：任一完整 1 秒窗口越线即记该录制报警；1100 rpm 的健康第一试次仅用于定阈值，不计入留出录制。文件数很少，这些结果只作描述性检查，不构成现场准确率估计。

[Vellore Institute of Technology 锥滚子轴承数据](https://zenodo.org/records/22109737)采用 CC BY 4.0，作者 T. Narendiranath Babu，DOI：10.5281/zenodo.22109737。运行 `python -m scripts.validate_taper_data --download` 获取同为 1100 rpm 的健康与滚动体故障各两个试次，共四份原始 XLSX，并核对官方 MD5、时间列、三轴振动列及单位；也可以手动从官方页面下载到 `data/raw/vit-taper/` 再运行不带 `--download` 的命令。审计输出在 `logs/taper_data_validation.json`，原始文件不提交 Git。

四份文件已实测可解析，采样间隔为 1/12800 秒，振动单位为 g。应用读取 VIT 文件时也会核对官方 MD5；文件改变会返回数据不可用，避免把被替换的波形沿用旧基线分析。去均值后 x 轴 RMS：健康两次约 0.201g、0.207g，故障两次约 0.597g、0.566g。

下载后，页面会增加 `case-d`（健康第二试次）和 `case-e`（故障第二试次）。两者均取 x 轴首个完整 1 秒窗口；仅用健康第一试次的完整 1 秒窗口建立去均值 RMS 基线，阈值为其中最大值的 1.1 倍。页面不向 Agent 提供故障标签；分析记录保存来源文件的匿名 ID、窗口 SHA-256、采样率和通道。`python -m scripts.evaluate_taper_cases` 默认复核已保存的两例；加 `--live` 才重新分析，其中异常例会调用 DeepSeek。状态、引用 ID、来源指纹和复核备注覆盖数写入 `logs/taper_case_evaluation.json`；备注覆盖数不代表独立工程师的语义审阅。

这是同转速、两个留出录制文件的 Agent 报告检查，不代表跨速度或跨设备诊断准确率。引用是否真正支持建议、建议是否适合现场，仍待独立工程师审阅。

复核前运行 `python -m scripts.evaluate_taper_cases`，除 JSON 外会生成 `logs/taper_review_packet.md`：包含两例来源指纹、报告表述、引用原文与空白工程师检查项。填写该文件不会自动改变应用中的审阅状态；确认或驳回仍须在页面中对对应最新分析记录操作。

录制文件分组审计：运行 `python -m scripts.audit_taper_speed --download` 会校验 1100 rpm 的四份文件，并额外获取 1300 rpm 的四份文件及用于重复性核对的 1500 rpm 健康第二试次。审计结果在 `logs/taper_speed_audit.json`。在 1100 rpm，健康第一试次只用于定阈值；留出的健康第二试次 0/10 个窗口越线，滚动体故障两试次分别 10/10、10/10 个窗口越线。按录制文件分组是为了避免把同一录制的相邻窗口当作独立试验。

官方标作 1300 rpm 与 1500 rpm 的健康第二试次文件字节完全相同，真实转速无法从这两份文件判定，审计将其排除。将 1100 rpm 阈值用于剩余的 1300 rpm 健康第一试次时，4/10 个窗口越线，已足以说明固定阈值不能直接跨转速使用；两个滚动体故障试次分别 9/9、10/10 个窗口越线。现在没有可信的第二份 1300 rpm 健康录制来评估该转速专属阈值。页面因此只提供 1100 rpm 的波形案例。这些窗口同属少数录制文件，不能据此估算现场诊断准确率。
