# 5-shot 分类：已知范围与证据边界

[项目首页](../README.md) · [实验 Notebook](../paper_reproduction.ipynb) · [多种子启动脚本](../code/classification/scripts/MIM_linear/main.sh) · [分类训练器](../code/classification/trainers/MIM_linear.py)

![历史记录的测试错误率约 44.9%–47.8%，宏平均 F1 约 49.2%–51.7%。两条线只表示范围。](figures/few-shot-range.png)

5-shot、种子 0–9 的运行方式可由启动脚本核对。F1 49.2%–51.7%、错误率 44.9%–47.8% 是原有项目说明保存的历史区间，公开副本没有逐种子指标日志，因此本次未独立重算区间，不补均值、置信区间或散点。保留既有区间图，不将两个端点冒充配对测量。

我的工作是环境与数据流程整理、少样本实验运行，以及检测配置适配；骨干、训练框架和上游成果归属 [SARATR-X](https://github.com/waterdisappear/SARATR-X)。论文为 [SARATR-X: Toward Building a Foundation Model for SAR Target Recognition](https://doi.org/10.1109/TIP.2025.3531988)。保留仓内上游许可证。六类检测只保留配置与运行步骤，没有可报告的最终 mAP。
