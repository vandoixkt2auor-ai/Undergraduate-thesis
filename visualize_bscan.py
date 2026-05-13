import h5py
import numpy as np
import matplotlib.pyplot as plt

# 读取.out文件（HDF5格式）
file_path = 'sim_complex_300_train_data/300_train_0001_B.out'

with h5py.File(file_path, 'r') as f:
    # 读取接收器数据
    rx_data = f['rxs']['rx1']['Ez'][:]  # Ez分量

    # 获取时间和空间信息
    dt = f.attrs['dt']
    iterations = f.attrs['Iterations']

    print(f"数据形状: {rx_data.shape}")
    print(f"时间步长: {dt} s")
    print(f"迭代次数: {iterations}")

# 可视化B-scan（灰度图，无坐标）
plt.figure(figsize=(12, 6))
plt.imshow(rx_data, aspect='auto', cmap='gray', interpolation='bilinear')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig('bscan_visualization.png', dpi=150, bbox_inches='tight', pad_inches=0)
plt.show()

print("B-scan图已保存为 bscan_visualization.png")
