# 文献目录简要分析（中文摘要）

本目录从 `蒸馏与轻量化综述_ASOC投稿版_20261212.docx` 提取 **118 条参考文献**。主题分类是按规则自动整理的导航标签，不能替代论文正文中的手工分类。

## 覆盖情况

- 文献总数：**118**
- 带 DOI：**104** 条
- 带任意 URL：**118** 条
- 年份范围：**2015–2027**
- 2024 年及以后：**79** 条（66.9%）

## 主题分布

| 主题 | 数量 |
| --- | ---: |
| Route 1: lightweight architecture and deployment | 32 |
| General deepfake detection and robustness | 19 |
| Route 2: knowledge distillation | 19 |
| Route 3: model and representation compression | 17 |
| Surveys, methodology and reporting frameworks | 12 |
| Foundation models and SSL representations | 9 |
| Benchmarks, datasets and evaluation protocols | 7 |
| Adjacent tasks and boundary references | 3 |

## 初步观察

1. 文献整体非常新，2024 年及以后的文献占 66.9%，适合支撑面向当前部署需求的综述。
2. Route 1（轻量化架构与部署）数量最多，覆盖紧凑模型、Mamba/Conformer 高效序列建模、参数高效 SSL 适配、浏览器/边缘端与实时应用。
3. Route 2（知识蒸馏）是第二大技术主题，覆盖输出蒸馏、特征蒸馏、自蒸馏、多教师、在线蒸馏与任务感知联合压缩。
4. Route 3 不只包括剪枝和量化，还包括早退、层截断、信息瓶颈、PCA/表示分析、神经拼接和证据子空间诊断。
5. 基准与协议文献虽然数量不多，但对公平比较至关重要；引用时建议同时核对训练/测试语料暴露、EER/min-tDCF、输入时长、批大小和计时边界。

详细英文分析见 `literature_analysis.md`。
