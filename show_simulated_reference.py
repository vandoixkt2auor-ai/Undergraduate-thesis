"""
显示仿真数据样本作为参考
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# 查找仿真数据
data_dir = "diff256_aug_npy"
mask_dir = "mask256_npy"

# 获取第一个样本
files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
if len(files) == 0:
    print("未找到仿真数据")
    exit()

# 加载一个样本
sample_file = files[0]
data_path = os.path.join(data_dir, sample_file)
# 移除_aug后缀来找对应的mask
mask_file = sample_file.replace('_aug', '')
mask_path = os.path.join(mask_dir, mask_file)

data = np.load(data_path)
mask = np.load(mask_path)

print(f"仿真数据样本: {sample_file}")
print(f"数据形状: {data.shape}")
print(f"数据范围: [{data.min():.3f}, {data.max():.3f}]")

# 可视化
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 原始差分图
axes[0].imshow(data, cmap='gray', aspect='auto')
axes[0].set_title('Simulated GPR B-scan\n(Difference Image)', fontsize=12)
axes[0].set_xlabel('Trace (spatial position)')
axes[0].set_ylabel('Time sample')

# 标注的mask
axes[1].imshow(mask, cmap='gray', aspect='auto')
axes[1].set_title('Ground Truth Mask\n(Hyperbolic Region)', fontsize=12)
axes[1].set_xlabel('Trace (spatial position)')
axes[1].set_ylabel('Time sample')

# 叠加显示
axes[2].imshow(data, cmap='gray', aspect='auto')
axes[2].imshow(mask, cmap='Reds', alpha=0.5, aspect='auto')
axes[2].set_title('Overlay\n(Data + Mask)', fontsize=12)
axes[2].set_xlabel('Trace (spatial position)')
axes[2].set_ylabel('Time sample')

plt.tight_layout()
plt.savefig('simulated_data_reference.png', dpi=150)
print("\n✅ 已保存: simulated_data_reference.png")
print("\n这就是正确的GPR B-scan格式 - 应该看到清晰的双曲线特征")
