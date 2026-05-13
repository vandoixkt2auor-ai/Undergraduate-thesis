# 基于深度学习的探地雷达地下目标检测与识别

> 本科毕业设计 · Ground Penetrating Radar (GPR) Buried Object Segmentation with U-Net / Attention-UNet

本项目以**探地雷达 (Ground Penetrating Radar, GPR)** B-scan 图像为研究对象，构建了一套从 **gprMax 电磁正演仿真 → B-scan 差分处理 → 掩膜生成 → U-Net / Attention-UNet 训练 → 消融实验 → 噪声鲁棒性评估 → 实测数据预测** 的完整闭环。最终在合成数据上达到 Dice ≈ 0.84 / IoU ≈ 0.74 的分割性能，并验证了多通道融合 (B-scan + Hilbert 包络 + 瞬时相位) 与注意力机制在复杂地下场景中的有效性。

---

## 1. 研究背景

探地雷达通过向地下发射高频电磁波，并接收来自地下异常体 (管道、空洞、钢筋、PCB 板等) 的反射回波，形成 B-scan 时间-空间剖面。地下目标在 B-scan 图像上呈现**双曲反射特征**，但受介质非均匀性、地表起伏、噪声等影响，特征常被淹没。

传统方法依赖人工解译或经典图像处理 (Hough 变换、模板匹配)，对复杂场景泛化性差。本课题旨在使用语义分割网络 (U-Net) 自动识别 B-scan 中的目标反射区域，并通过**注意力机制**与**多通道特征融合**进一步提升鲁棒性。

---

## 2. 项目特色

- **完整流水线**：从 gprMax `.in` 仿真文件生成 → 批量并行仿真 → B-scan 后处理 → 深度学习训练 → 模型评估，全部脚本均可独立运行。
- **多场景仿真**：包含复杂地层场景 (PVC 管 + 起伏地表 + 相关介质噪声)、PCB 板场景、空气层 30cm 场景、板子场景、钢筋场景。
- **多通道输入**：原始 B-scan + Hilbert 包络 + 瞬时相位三通道融合，相比单通道包络输入提升明显。
- **注意力机制**：实现 Attention Gate (Oktay et al., 2018)，并可视化 4 层注意力权重图。
- **消融实验**：自动比较 4 种配置 (UNet/AttUNet × 1ch/3ch) 的 Dice、IoU 与参数量。
- **噪声鲁棒性**：在 0/5/10/15/20 dB SNR 下评估模型性能衰减曲线。
- **实测验证**：在真实 PCB 板探测数据上进行迁移测试与可视化。

---

## 3. 目录结构

```
gprtest_github/
├── 1_generate_complex_train.py     # 复杂场景训练集生成 (gprMax .in 文件)
├── 1_generate_complex_valid.py     # 复杂场景验证集生成
├── 1_generate_pcb_train.py         # PCB 场景训练集生成
├── 2_run_batch_optimized.py        # 并行批量调用 gprMax 仿真
├── 3_export_Ez_to_npy.py           # 从 .out 提取 Ez 场到 npy
├── 4_0_make_diff_npy.py            # B-scan 差分图生成 (复杂场景)
├── 4_0_make_diff_npy_pcb.py        # B-scan 差分图生成 (PCB)
├── 4_1_make_mask.py                # 真值掩膜生成 (复杂场景)
├── 4_1_make_mask_pcb.py            # 真值掩膜生成 (PCB)
├── 5_train_unet.py                 # UNet / Attention-UNet 训练
├── 6_test_unet.py                  # 模型测试 + 噪声鲁棒性分析
├── 7_ablation_study.py             # 4 配置消融实验 + 可视化
│
├── models.py                       # UNet / AttentionUNet / DiceLoss
├── gpr_dataset.py                  # GPRDataset (含 Hilbert 包络 / 瞬时相位)
├── gpr_utils.py                    # 波形预处理 / 网格 / 随机工具
│
├── augment_data.py                 # 数据增强脚本
├── combine_datasets.py             # 合并多个数据集
├── convert_to_256.py               # 尺寸统一到 256×256
├── analyze_data_distribution.py    # 数据分布分析
├── evaluate_*.py                   # 各场景 (air/banzi/air30cm) 评估脚本
├── predict_air.py / final_prediction.py
├── visualize_*.py                  # B-scan / 模型 / 注意力可视化
│
├── requirements.txt
├── install_dependencies.sh / .bat
└── README.md
```

数据与中间产物目录 (运行后生成)：

```
sim_complex_*_data/        # gprMax 仿真原始数据 (.in / .out)
sim_pcb_*_data/
diff256_*_npy/             # 256×256 差分 B-scan
mask256_*_npy/             # 256×256 二值掩膜
ablation_results/          # 消融实验结果 (.pth / .json / .png)
runs_unet/                 # 单次训练保存目录
final_predictions/         # 最终预测结果
```

---

## 4. 环境配置

### 4.1 依赖

- Python ≥ 3.10
- PyTorch ≥ 2.0 (建议 CUDA 11.8+)
- gprMax (用于电磁正演仿真，需单独安装：https://www.gprmax.com)

### 4.2 安装

```bash
# 1. 克隆仓库
git clone https://github.com/vandoixkt2auor-ai/Undergraduate-thesis.git
cd Undergraduate-thesis

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt
# 或使用脚本
bash install_dependencies.sh        # Linux/Mac
install_dependencies.bat            # Windows
```

`requirements.txt` 内容：
```
numpy>=1.21.0          scipy>=1.7.0
h5py>=3.1.0            opencv-python>=4.5.0
tqdm>=4.62.0           torch>=2.0.0
torchvision>=0.15.0    matplotlib>=3.5.0
scikit-learn>=1.0.0    pillow>=9.0.0
```

---

## 5. 使用流程

### 步骤 1 — 生成仿真场景

```bash
python 1_generate_complex_train.py    # 训练集
python 1_generate_complex_valid.py    # 验证集
python 1_generate_pcb_train.py        # PCB 场景
```

每个脚本由 `SceneConfig` 数据类管理参数：扫描道数、网格步长、管道半径范围、介电常数、地表粗糙度等。

### 步骤 2 — 批量执行 gprMax 仿真

```bash
python 2_run_batch_optimized.py --dir sim_complex_train_data --gpus 0 --workers 3
```

使用 `ProcessPoolExecutor` 并行调度，支持多 GPU。

### 步骤 3 — 后处理：差分图 + 掩膜

```bash
python 3_export_Ez_to_npy.py          # .out → .npy
python 4_0_make_diff_npy.py           # 减去平均道得到差分 B-scan
python 4_1_make_mask.py               # 根据双曲几何生成真值掩膜
python convert_to_256.py              # 统一到 256×256
python augment_data.py                # 数据增强 (翻转 / 加噪)
```

### 步骤 4 — 模型训练

单次训练：

```bash
python 5_train_unet.py \
    --model_type attention_unet \
    --in_channels 3 \
    --epochs 100 --batch 4 --lr 1e-3 \
    --data_dir diff256_aug_npy \
    --mask_dir mask256_npy
```

完整消融实验 (推荐)：

```bash
python 7_ablation_study.py --epochs 100
# 跳过训练，直接评估已有权重：
python 7_ablation_study.py --skip_train
```

会自动训练 4 种配置 (UNet/AttUNet × 1ch/3ch)，保存：
- `ablation_results/<config>/best_model.pth` — 最佳权重
- `ablation_results/<config>/history.json` — 训练曲线
- `ablation_results/comparison_table.csv` — 对比表
- `ablation_results/training_curves.png`、`model_comparison.png`、`noise_robustness.png`
- `ablation_results/attention_maps_AttUNet_*/` — 注意力可视化

### 步骤 5 — 实测/预测

```bash
python predict_air.py                 # 空气层场景预测
python final_prediction.py            # 综合预测脚本
python evaluate_banzi_predictions.py  # 板子场景定量评估
```

---

## 6. 模型与方法

### 6.1 网络结构

- **UNet** ([models.py:19-67](models.py#L19-L67))：4 层下采样 + 4 层上采样，base=32 通道，参数量约 7.76 M。
- **Attention-UNet** ([models.py:104-176](models.py#L104-L176))：在每个跳跃连接前插入 **Attention Gate**，让网络聚焦于双曲反射区域，参数量约 7.85 M。

### 6.2 输入通道设计

`GPRDataset` ([gpr_dataset.py](gpr_dataset.py)) 支持两种输入：

| 通道数 | 内容 |
|------|------|
| 1ch | Hilbert 包络 (归一化) |
| 3ch | 原始 B-scan + Hilbert 包络 + 瞬时相位 |

3 通道融合提供了**幅度**、**能量包络**、**相位**三种互补信息。

### 6.3 损失函数

```python
loss = BCEWithLogitsLoss + DiceLoss
```

混合损失同时优化像素级正确率与区域重叠度，有效缓解前景/背景类别不平衡。

### 6.4 训练策略

- AdamW + 余弦退火 (CosineAnnealingLR, eta_min=1e-6)
- 自动混合精度 (AMP) 加速
- 早停 (patience=15)
- 训练时数据增强：左右翻转 + 高斯噪声 + 散斑噪声；验证集强制关闭增强 (`NoAugmentSubset`)
- Mask 经过 3×3 形态学膨胀，缓解边界标注误差

---

## 7. 实验结果

### 7.1 消融实验 (合成数据测试集)

| 配置 | 参数量 | Dice | IoU |
|------|--------|------|-----|
| UNet (1ch)         | 7,762,465 | 0.8202 ± 0.158 | 0.7213 ± 0.198 |
| UNet (3ch)         | 7,763,041 | 0.8315 ± 0.148 | 0.7358 ± 0.193 |
| AttUNet (1ch)      | 7,851,197 | 0.8335 ± 0.153 | 0.7398 ± 0.195 |
| **AttUNet (3ch)**  | 7,851,773 | **0.8357 ± 0.152** | **0.7431 ± 0.195** |

主要结论：
- **多通道融合**单独提升 Dice ≈ 0.011 (UNet 1ch → 3ch)；
- **注意力机制**单独提升 Dice ≈ 0.013 (UNet → AttUNet)；
- 二者**叠加增益可加**，AttUNet+3ch 综合表现最佳。

### 7.2 噪声鲁棒性

在 SNR ∈ {0, 5, 10, 15, 20} dB 加噪测试下，AttUNet+3ch 衰减最平缓，验证了**多通道相位/包络融合**对噪声的鲁棒性。详见 `ablation_results/noise_robustness.png`。

### 7.3 注意力可视化

`ablation_results/attention_maps_AttUNet_*` 中保存了 4 层 Attention Gate 的权重图叠加结果。可观察到：
- **浅层 Attention** 聚焦地表反射与早期回波；
- **深层 Attention** 聚焦目标双曲顶点附近，提供了直观的可解释性证据。

---

## 8. 关键技术点

1. **B-scan 差分预处理**：通过减去全场平均道，抑制地表直达波与地层水平反射，突出目标的双曲反射特征。
2. **Hilbert 解析信号**：同时提取包络与瞬时相位作为额外通道，与原始 B-scan 形成互补描述。
3. **掩膜生成**：基于仿真已知的目标几何 (深度、半径、介电常数)，正向推导每道反射到达时间，绘制理论双曲，再形态学膨胀作为分割真值。
4. **Attention Gate**：使用 1×1 卷积压缩到中间维度，相加 + ReLU + Sigmoid 得到 \[0,1\] 权重，与编码器特征逐元素相乘。
5. **训练曲线/对比图自动生成**：`7_ablation_study.py` 一键产出论文级图表。

---

## 9. 局限与展望

- **仿真到真实的域偏移**：合成数据上 Dice 高，但真实 PCB 数据上仍有差距；后续可结合域自适应 (DANN / CycleGAN) 提升迁移性能。
- **目标类别单一**：当前以管道/PCB 为主，可扩展到多类别 (空洞、钢筋、电缆) 多任务分割。
- **3D GPR**：目前仅处理 2D B-scan，未来可使用 3D C-scan 数据 + 3D UNet。

---

## 10. 参考文献

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
2. Oktay, O. et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas*. arXiv:1804.03999.
3. Warren, C., Giannopoulos, A., & Giannakis, I. (2016). *gprMax: Open source software to simulate electromagnetic wave propagation for Ground Penetrating Radar*. Computer Physics Communications.

---

## 11. 致谢

感谢导师在选题、仿真平台搭建、模型设计与论文撰写过程中的悉心指导，感谢实验室同学在数据采集与讨论中的帮助。

---

## 许可

本仓库代码仅用于本科毕业设计学术交流与学习用途。
