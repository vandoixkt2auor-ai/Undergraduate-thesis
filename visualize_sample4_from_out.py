import h5py
import numpy as np
import matplotlib.pyplot as plt

# 读取样本5的B.out文件（对应样本4，因为索引从0开始）
file_path = 'sim_complex_train_data/train_0005_B.out'

with h5py.File(file_path, 'r') as f:
    # 读取原始Ez数据
    rx_data = f['rxs']['rx1']['Ez'][:]

print(f"原始数据形状: {rx_data.shape}")
print(f"数值范围: [{rx_data.min():.4e}, {rx_data.max():.4e}]")

# 归一化到[0,1]
rx_norm = (rx_data - rx_data.min()) / (rx_data.max() - rx_data.min() + 1e-8)

# 生成灰度图，无坐标
plt.figure(figsize=(12, 6))
plt.imshow(rx_norm, aspect='auto', cmap='gray', interpolation='bilinear')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig('sample4_B_out_raw.png', dpi=150, bbox_inches='tight', pad_inches=0)
plt.show()

print("已保存为 sample4_B_out_raw.png")
