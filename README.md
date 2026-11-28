# 工业设备维护 Agent

一个用于求职展示的工业设备维护原型：从历史轴承振动样例生成有手册出处的排查建议，并在简洁单页界面由人确认。当前已实现首版端到端流程。

完整目标、数据流、模型、接口与验收标准见 [开发文档](docs/DEVELOPMENT_PLAN.md)。

## 本地运行样例 API

从 [CWRU 正常基线](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) 下载 `Normal_0`（`97.mat`），从 [12k Drive End Bearing Fault Data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) 下载 `IR007_0`（`105.mat`），放入 `data/raw/`。原始文件不进入 Git。

在 WSL 中运行：

```bash
cd /mnt/e/workspace/industrial-maintenance-agent
sudo apt update && sudo apt install -y python3.12-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

打开 `http://127.0.0.1:8000/docs`，或访问 `/api/samples` 和 `/api/samples/case-b`。`case-a` 是正常窗口，`case-b` 和 `case-c` 使用故障文件的不同窗口；标签仅用于评估，API 不向分析流程提供标签。缺少原始文件时接口返回 `503 data_unavailable`。

## 本地维护手册索引

从 [SKF 官方媒体库](https://cdn.skfmediahub.skf.com/api/public/093168a92d25cc46/pdf_preview_medium/093168a92d25cc46_pdf_preview_medium.pdf)下载 PDF 到 `data/raw/skf-troubleshooting.pdf`，随后运行：

```bash
python -m scripts.build_index
```

首次运行会下载本地 embedding 模型到 `models/`。索引位于 `indexes/`，两者均不提交 Git。启动 API 后访问 `/api/evidence/vibration`，可以查看带 PDF 页码和片段 ID 的检索结果。当前检索针对固定的振动排查任务；自由提问的跨语言检索尚未评估。

## 启动完整演示

复制 `.env.example` 为 `.env`，在本机填入 `DEEPSEEK_API_KEY`；不要提交或分享密钥。完成上述数据与手册准备后运行 `uvicorn app.main:app --reload`，打开 `http://127.0.0.1:8000/`。三个样例分别演示正常、振动异常和无法确定具体根因；页面可确认或驳回报告，刷新后会恢复上次分析。报告基于实验数据和手册片段，只提供排查辅助。

开发验证：`pip install -r requirements-dev.txt && pytest -q`。自动测试使用合成窗口和模拟模型，不需要 DeepSeek Key；真实模型调用需自行配置 Key。

固定案例评估：`python -m scripts.evaluate` 复核本地已保存的三条分析，输出 `logs/evaluation.json`；加 `--live` 会重新分析并调用一次 DeepSeek。自动检查状态、引用 ID 和排查表页码，引用是否真正支持建议仍需人工阅读导出的片段与报告。
