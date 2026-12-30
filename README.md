# SARATR-X 复现 · HiViT 少样本分类与检测迁移

**中文摘要**　在合成孔径雷达（SAR）图像上复现 SARATR-X 的少样本分类流程。冻结 HiViT 骨干的大部分参数，每类用 5 个标注样本训练。10 个随机种子的历史测试记录中，宏平均 F1 约为 **49.2%–51.7%**。

**Abstract**　This reproduction evaluates pretrained HiViT features on synthetic aperture radar images with five labeled examples per class. Only the final normalization layer and classification head are trainable. Across ten seeds, reported test macro-F1 ranged from approximately 49.2% to 51.7%.

**个人工作**　我在本机和 OpenBayes GPU 环境中整理了训练流程，运行少样本分类实验，并为六类目标检测调整数据路径、批大小和数据加载进程数。模型主体及训练框架来自 [SARATR-X 原项目](https://github.com/waterdisappear/SARATR-X)。

[实验 Notebook](paper_reproduction.ipynb) · [分类训练器](code/classification/trainers/MIM_linear.py#L51-L124) · [检测配置](code/detection/configs/_hivit_/hivit_base_SSDD.py) · [相关 YOLO 实验](https://github.com/MISAKI2636/sar-oriented-detection)

## 实验结果 · 5-shot 分类

![十次运行的测试错误率约 44.9% 至 47.8%，宏平均 F1 约 49.2% 至 51.7%。](docs/figures/few-shot-range.png)

测试错误率约 **44.9%–47.8%**，宏平均 F1 约 **49.2%–51.7%**。图中线段连接各自的最小值和最大值。公开仓库未保留逐种子日志，无法从这些范围反推出均值、方差或两项指标之间的对应关系。

[启动脚本](code/classification/MIM_linear.sh)指定 `MyDataset`、`vit_b16` 和 5-shot。[批量实验脚本](code/classification/scripts/MIM_linear/main.sh)依次使用种子 0–9，为每个种子建立独立输出目录。

## 技术方案 · 预训练特征迁移

### 冻结骨干与分类头训练

| 实验要素 | 实际实现 |
|---|---|
| 图像输入 | [前向函数](code/classification/trainers/MIM_linear.py#L123-L126)沿通道维复制单通道 SAR 图像，组成骨干网络接收的三通道输入。 |
| 视觉骨干 | [训练器](code/classification/trainers/MIM_linear.py#L61-L92)实际实例化 HiViT，加载 `mae_hivit_base_1600ep.pth` 并插值位置嵌入。`vit_b16` 是配置文件名。 |
| 可训练参数 | [先冻结全部参数](code/classification/trainers/MIM_linear.py#L95-L119)，再开放 `fc_norm` 与分类头 `head`，其余骨干保持冻结。 |
| 优化 | [训练配置](code/classification/configs/trainers/MIM_linear/vit_b16.yaml)使用 AdamW、余弦学习率调度和 30 个训练轮次。[训练步骤](code/classification/trainers/MIM_linear.py#L164-L179)使用交叉熵损失。 |

### 掩码自编码训练

[预训练入口](code/pretrain/main_pretrain.py#L160-L215)加载已有的 HiViT 权重，继续进行掩码图像建模。[模型实现](code/pretrain/models/models_hivit_mae.py)与[训练循环](code/pretrain/engine_pretrain.py)分开组织。代码支持 PyTorch DistributedDataParallel 和梯度累积，有效批大小由单卡批大小、累积步数和进程数共同决定。

历史记录显示训练运行到第 300 轮，在第 100、200、300 轮保存检查点。分类实验加载的是文件名带 `1600ep` 的上游权重。这两组记录对应不同的模型文件，不能由此推断继续训练带来的分类增益。

### 六类目标检测

在 MMDetection 中使用 [HiViT 骨干](code/detection/mmdet/models/backbones/hivit.py)、FPN 和 Faster R-CNN。[配置文件](code/detection/configs/_hivit_/hivit_base_SSDD.py#L119-L166)沿用了 SSDD 的命名，当前配置指向六类目标任务，训练和验证分别读取 `train/train.json` 与 `test_A/test.json`。

根据显存调整后，训练使用 `batch_size=4` 和 `num_workers=8`，验证使用 1 和 2。检测实验保留了配置与启动步骤，未取得可报告的最终 mAP。

## 代码结构

| 路径 | 职责 |
|---|---|
| [paper_reproduction.ipynb](paper_reproduction.ipynb) · [scripts](scripts) | 环境配置、平台数据准备与实验记录 |
| [code/pretrain](code/pretrain) | HiViT 掩码自编码、训练循环与检查点保存 |
| [code/classification](code/classification) | 少样本数据加载、分类训练器与多种子启动脚本 |
| [code/detection](code/detection) | MMDetection 检测框架、骨干网络和六类目标配置 |

## 技术栈

- **训练**　Python 3.10、PyTorch 2.1.1、CUDA 12.1、timm 0.5.4。
- **分类与检测**　Dassl、MMDetection、MMCV 2.1.0、MMEngine 0.10.7。
- **实验环境**　OpenBayes GPU、Jupyter Notebook。完整依赖见 [requirements.txt](requirements.txt)。

## 复现条件

原始 Notebook 使用平台挂载目录。数据集和权重需另行准备。

| 任务 | 入口与前置条件 |
|---|---|
| 继续预训练 | 在 [code/pretrain](code/pretrain) 下运行 `python main_pretrain.py`。核对数据目录、权重路径和输出目录。 |
| 少样本分类 | [train.py](code/classification/train.py) 依赖 [Dassl](code/classification/Dassl.pytorch)、数据集注册模块和对应 YAML。公开副本缺少 `datasets/` 与 `configs/datasets/MyDataset.yaml`，需先补齐匹配的数据集定义。然后在 [code/classification](code/classification) 下执行 `bash scripts/MIM_linear/main.sh MyDataset vit_b16 5`。脚本会跳过已有输出目录。 |
| 检测微调 | 核对 COCO 格式的类别映射、标注和图像路径，在 [code/detection](code/detection) 下执行 `python tools/train.py configs/_hivit_/hivit_base_SSDD.py`。 |

## 来源

Li et al., [*SARATR-X: Toward Building a Foundation Model for SAR Target Recognition*](https://doi.org/10.1109/TIP.2025.3531988), IEEE Transactions on Image Processing, 2025, 34, 869–884.

`code/` 中的模型和框架代码整理自 [waterdisappear/SARATR-X](https://github.com/waterdisappear/SARATR-X)。个人整理内容包括[实验流程](paper_reproduction.ipynb)、[平台数据准备脚本](scripts)和运行配置。使用与分发需遵循原项目和各组件的许可条件。
