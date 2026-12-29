#!/bin/bash
# === 激活 Anaconda 环境 ===
source "S:/Users/20744/anaconda3/etc/profile.d/conda.sh"
conda activate try  # 把 "try" 换成你的实际环境名（此处是 try）

# === 运行原始命令 ===
bash scripts/MIM_linear/main.sh MyDataset vit_b16 5
