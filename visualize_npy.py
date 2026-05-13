"""
将 npy 文件可视化为图片
"""
import numpy as np
import cv2
import glob

# 输入目录
npy_dir = r"E:\gprMax-master\gprtest_claude\train_sim_complex_100_data\bscan_npy_Ez"
npy_files = sorted(glob.glob(f"{npy_dir}/*_A.npy"))

print(f"找到 {len(npy_files)} 个文件")

for npy_file in npy_files:
    # 读取数据
    data = np.load(npy_file)

    # 归一化到 [0, 255]
    data_norm = (data - data.min()) / (data.max() - data.min() + 1e-8)
    data_uint8 = (data_norm * 255).astype(np.uint8)

    # 调整为 256x256
    data_resized = cv2.resize(data_uint8, (256, 256), interpolation=cv2.INTER_LINEAR)

    # 保存灰度图
    output_file = npy_file.replace(".npy", ".png")
    cv2.imwrite(output_file, data_resized)
    print(f"✅ {npy_file.split('\\')[-1]} -> {output_file.split('\\')[-1]}")

print(f"\n完成！共生成 {len(npy_files)} 张图片")
