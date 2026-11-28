# 工业设备维护 Agent

一个用于求职展示的工业设备维护原型：从历史轴承振动样例生成有手册出处的排查建议，并在简洁单页界面由人确认。目前已实现数据层与样例 API，Agent 和界面尚在开发中。

完整目标、数据流、模型、接口与验收标准见 [开发文档](docs/DEVELOPMENT_PLAN.md)。

## 本地运行样例 API

从 [CWRU 正常基线](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) 下载 `Normal_0`（`97.mat`），从 [12k Drive End Bearing Fault Data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) 下载 `IR007_0`（`105.mat`），放入 `data/raw/`。原始文件不进入 Git。

在 WSL 中运行：

```bash
cd /mnt/e/workspace/industrial-maintenance-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

打开 `http://127.0.0.1:8000/docs`，或访问 `/api/samples` 和 `/api/samples/case-b`。`case-a` 是正常窗口，`case-b` 和 `case-c` 使用故障文件的不同窗口；标签仅用于评估，API 不向分析流程提供标签。缺少原始文件时接口返回 `503 data_unavailable`。
