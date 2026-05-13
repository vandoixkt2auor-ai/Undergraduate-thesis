import numpy as np
import matplotlib.pyplot as plt
import glob

# 加载测试数据
data_dir = r"e:\gprMax-master\gprtest_claude\diff256_aug_npy"
data_files = sorted(glob.glob(f"{data_dir}/*.npy"))

# 获取样本4（idx=4）
sample4_path = data_files[4]
print(f"加载文件: {sample4_path}")

# 加载原始B-scan数据
raw_bscan = np.load(sample4_path).astype(np.float32)

# 归一化到[0,1]（与GPRDataset中channel 0的处理一致）
raw_bscan_norm = (raw_bscan - raw_bscan.min()) / (raw_bscan.max() - raw_bscan.min() + 1e-8)

print(f"原始B-scan形状: {raw_bscan_norm.shape}")
print(f"归一化后数值范围: [{raw_bscan_norm.min():.4f}, {raw_bscan_norm.max():.4f}]")

# 生成灰度图，无坐标
plt.figure(figsize=(12, 6))
plt.imshow(raw_bscan, aspect='auto', cmap='gray', interpolation='bilinear')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig('sample4_raw_input.png', dpi=150, bbox_inches='tight', pad_inches=0)
plt.show()

print("已保存为 sample4_raw_input.png")
