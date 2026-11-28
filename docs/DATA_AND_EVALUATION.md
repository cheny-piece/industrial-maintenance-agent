# 数据与验证细则

## 数据源

候选采用 [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file) 的正常基线与 12 kHz 驱动端故障数据。官方说明数据为 MATLAB `.mat`，包含驱动端振动序列及转速信息；故障是试验台上人工制备的单点缺陷，不代表现场自然发生的故障。[试验说明](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures)

首版只选同一电机负载、同一采样率的正常与故障文件。原始文件由用户从官方页面下载到 `data/raw/`，不提交仓库；具体文件 ID 和可用性在导入脚本验证后锁定。公开可下载不等于允许重新分发，尚未找到明确的再分发许可。

## 输入契约

每个样例包含 `sample_id`、`source_url`、`condition_label`（仅评估使用）、`sample_rate_hz`、`load_hp`、`channel`、`values`。分析流程不得读取 `condition_label`。首版只处理单通道等长振动窗口，拒绝空值、采样率缺失和长度不足的数据。界面上的横轴是样本时间，不伪装成连续设备运行时间。

## 异常检测

窗口长度暂定 12,000 点，即 12 kHz 下 1 秒。每窗计算 `RMS = sqrt(mean(x²))`，同时展示与同负载正常基线 RMS 中位数的比值。异常阈值不预设成行业标准：在锁定训练/展示文件后，用独立正常窗口计算基线分布并固定阈值，再用未参与阈值设置的窗口检查误报和漏报。若单一 RMS 无法稳定区分所选样例，则调整样例或增加峰值因子，但必须记录原因，不能按演示结果反向调参。这里只判断振动水平是否异常，不从 RMS 推断故障部位。

## 知识库与报告

知识来源暂定 [SKF 轴承维护手册](https://www.skf.com/binaries/pub12/Images/0901d1968013be94-SKF-bearing-maintenance-handbook---10001_1-EN%281%29_tcm_12-463040.pdf) 中检查、状态监测和故障排查章节。手册从官方链接下载到本地并建立索引；仓库只提交下载说明与索引脚本，不重新发布 PDF 或大段原文。SKF 指出振动升高可能对应多种原因，排查提示仅作指导。[SKF 检查与监测说明](https://www.skf.com/mena/products/rolling-bearings/principles-of-rolling-bearing-selection/bearing-selection-process/sealing-mounting-and-dismounting/inspection-and-monitoring)

报告字段固定为 `status`、`observations`、`possible_causes`、`recommended_checks`、`evidence`、`limitations`。`possible_causes` 是待验证假设，不输出确定根因；每项检查建议须引用可定位的手册页码与片段 ID。证据缺失、检索失败或引用无法核对时，状态为 `insufficient_evidence`，不生成具体故障归因。数据集文件标签只用于离线评估，绝不作为模型提示中的“已知答案”。

## 固定样例与评估

- 正常：同负载正常基线中的独立窗口，预期不报警。
- 异常：同负载、官方标注故障文件中的独立窗口，预期检测振动异常；官方故障类型不等同于系统识别出的根因。
- 证据不足：使用有效振动窗口，但将检索测试问题设为手册不能支持的具体根因请求，预期明确拒绝断言，并建议补充检查数据。

评估至少记录窗口来源与哈希、检测值和阈值、检索前几条及页码、引用是否真实支持建议、报告状态、耗时及 DeepSeek token 用量。三个样例是演示案例，不宣称统计显著的模型性能；另取未参与阈值设置的正常与故障窗口做小规模检测检查。

## 开工前验证

实际下载并检查 `.mat` 字段、单位和文件许可说明；确认 PDF 可解析出页码；跑通本地 embedding 模型。这三项通过后冻结具体文件 ID、阈值算法及依赖版本。
