# SARATR-X 复现 · Reproduction of SARATR-X Foundation Model for SAR Target Recognition

> **English** — A reproduction study of *SARATR-X* (Li et al., IEEE TIP 2025), a foundation model for synthetic-aperture-radar (SAR) automatic target recognition. It covers three pipelines from the paper: MAE-style self-supervised pretraining (HiViT backbone), few-shot classification (CLIP/CoOp/CoCoOp MIM linear probing), and detection finetuning (mmdetection 3.0 + HiViT on SSDD). Code is adapted from the [official repository](https://github.com/waterdisappear/SARATR-X).

## 这是什么

本仓库是对论文 **《SARATR-X: Towards Building a Foundation Model for SAR Target Recognition》** 的复现记录，代码整理自 OpenBayes GPU 平台与本机（Dell 笔记本）的运行环境导出。

- **论文**：Li, Weijie, Wei Yang, Yuenan Hou, Li Liu, Yongxiang Liu, Xiang Li. *SARATR-X: Toward Building a Foundation Model for SAR Target Recognition*. IEEE Transactions on Image Processing, vol. 34, pp. 869–884, 2025. DOI: [10.1109/TIP.2025.3531988](https://doi.org/10.1109/TIP.2025.3531988)
- **原代码**：[waterdisappear/SARATR-X](https://github.com/waterdisappear/SARATR-X)
- **任务**：SAR 图像自动目标识别（ATR）基础模型——从大规模无标注 SAR 目标图像学习通用感知能力，适配分类、检测等下游任务。

## 目录结构

```
saratrx-reproduction/
├── paper_reproduction.ipynb   # 复现 notebook（代码、环境、预训练/分类/检测步骤）
├── requirements.txt           # 运行依赖清单
├── scripts/
│   ├── jieya.py               # OpenBayes 上解压数据集的脚本
│   └── jieyamodel.py          # OpenBayes 上解压代码包(saratrx_mmdet3.0.zip)的脚本
└── code/                      # 代码（来自 waterdisappear/SARATR-X，已清理二进制产物）
    ├── classification/        #   少样本分类（CoOp / CoCoOp / Dassl）
    ├── detection/             #   mmdetection 3.0 检测微调（含 HiViT 骨干）
    └── pretrain/              #   MAE 自监督预训练
```

## 三条复现路线

| 路线 | 入口 | 说明 |
|---|---|---|
| 自监督预训练 | `code/pretrain/main_pretrain.py` | MAE 风格预训练，HiViT 骨干，多阶段训练；输出 `mae_hivit_base_1600ep.pth` |
| 少样本分类 | `code/classification/MIM_linear.sh` | 基于 CLIP / CoOp / CoCoOp 的少样本分类微调（MIM linear probing） |
| 目标检测微调 | `code/detection/configs/_hivit_/hivit_base_SSDD.py` | mmdetection 3.0 Faster R-CNN + HiViT 骨干，SSDD 数据集微调 |

复现 notebook（`paper_reproduction.ipynb`）里按上述顺序给出了完整步骤。

## 环境要求

- **Linux + CUDA 12.1 GPU**（`code/` 内的编译依赖为 Linux/CUDA，本 Windows 机器无法直接运行）
- 核心依赖：`torch==2.1.1+cu121`、`torchvision==0.16.1+cu121`、`mmcv==2.1.0`、`mmengine==0.10.7`、`timm==0.5.4`、`opencv-python`、`clip`、`pycocotools`
- 完整清单见 `requirements.txt`

```bash
conda create -n saratrx python=3.10 -y
conda activate saratrx
pip install torch==2.1.1 torchvision==0.16.1  # CUDA 12.1 版本
# 其余依赖见 requirements.txt
```

## 数据与权重

- **数据集未包含在本仓库**：检测用 **SSDD**、分类用 **SAR_VSA**，需从原 GitHub 或对应公开来源获取（`code/` 中相关目录为占位）。
- **预训练权重** `mae_hivit_base_1600ep.pth`（约 251 MB）及预训练中间 checkpoint（checkpoint-100/200/300.pth）体积较大，未纳入仓库，可从原 GitHub 下载。
- 检测微调前需把 `hivit_base_SSDD.py` 中的 `data_root` / `ann_file` 指向自己的数据路径。

## 复现结果（据日志记录）

| 路线 | 结果 |
|---|---|
| 预训练 | 已运行至 300 epoch，保存了 checkpoint-100/200/300（见 `pretrain/output_dir/`，权重未入库） |
| 少样本分类 | 5-shot MIM linear probing（ViT-B/16）跑完 10 个随机种子；测试错误率约 **44.9% ~ 47.8%**，macro-F1 约 **49.2% ~ 51.7%**（见 `classification/output/MyDataset/MIM_linear/` 日志） |
| 目标检测 | 多次尝试（本机 Windows 训练过慢、ETA 约 37 天；OpenBayes Linux 多次启动），本次导出中**未记录到最终 mAP**；配置按显存调整过 batch_size |

> 以上为训练日志中的原始记录，未经额外复算；检测线尚未得到可报告的最终精度。

## 复现工作说明（我的部分）

- 搭建运行环境（本机 Anaconda + OpenBayes Linux GPU），下载并解压代码与数据集（`scripts/jieya.py`、`jieyamodel.py`）。
- 编写 `paper_reproduction.ipynb`，梳理预训练、分类、检测三条路线的完整流程。
- 调整 `detection/configs/_hivit_/hivit_base_SSDD.py`：数据路径指向平台挂载目录、按显存调整 `batch_size` / `num_workers`。
- 运行少样本分类（10 个 seed）并记录结果。

## 许可与来源声明

- `code/` 下的分类、检测、预训练代码来自 [waterdisappear/SARATR-X](https://github.com/waterdisappear/SARATR-X)，其仓库许可证为 **Other（未采用标准开源协议）**。
- 本仓库仅作为**个人复现学习**使用。如需公开分发，请先确认原作者许可，或改为在 GitHub 上 **fork** 原仓库（fork 保留原始署名与许可证），再叠加本复现内容。
- `paper_reproduction.ipynb`、`scripts/`、`README.md` 为本人复现整理内容。
