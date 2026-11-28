# 工业设备维护 Agent

一个面向求职展示的开源实践项目：使用公开设备数据回放，结合维护文档检索，为工程师提供有证据的异常分析与处理建议。当前处于文档设计阶段。

项目使用 DeepSeek API 生成分析，LangGraph 编排流程，本地 embedding 模型完成 RAG 检索。所有设备数据均标明为历史数据回放；维修决定由人确认。

开发约定见 [Git 工作流](docs/GIT_WORKFLOW.md)，方案与验收标准见 [开发计划](docs/DEVELOPMENT_PLAN.md)。
