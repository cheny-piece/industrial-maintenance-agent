# Git 工作流

仓库使用 `main` 和 `develop` 两条长期分支。`main` 只接收可演示版本；`develop` 集成已完成的功能。每项工作从 `develop` 创建短期分支：`feature/<topic>`、`fix/<topic>` 或 `docs/<topic>`。

## 提交流程

1. 从最新 `develop` 创建任务分支，尽量让每个分支只解决一个问题。
2. 提交包含代码、必要文档和验证结果；提交信息用 `feat: ...`、`fix: ...`、`docs: ...` 等前缀。
3. 合入 `develop` 前检查功能、测试或手工验证记录、数据来源与密钥泄露风险。涉及检索或报告逻辑的改动要对照固定样例评估。
4. 一个可演示阶段完成后，从 `develop` 合入 `main` 并打 `v0.x.0` 标签，写明演示能力与已知限制。

API Key 通过环境变量或未追踪的 `.env` 注入。原始大数据、生成索引、运行日志和本地数据库不提交 Git；仅提交许可允许的小样例及下载说明。

远程仓库为 `https://github.com/cheny-piece/industrial-maintenance-agent`，`main` 和 `develop` 均已推送。日常开发从 `develop` 创建任务分支。
