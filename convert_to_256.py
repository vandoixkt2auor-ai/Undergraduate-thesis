"""
从中间切开重复的B-scan，还原为256×256
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
from scipy.ndimage import gaussian_filter
import os

def process_to_256(xlsx_path, h=220, w=181):
    """处理Excel文件：使用220×181格式，去除黑边，resize到256×256"""
    df = pd.read_excel(xlsx_path, header=None)
    data = df.values.flatten()
    n = len(data)

    print(f"  Data points: {n}, Using shape: {h}×{w}")

    # Reshape为220×181
    data_2d = data[:h*w].reshape(h, w)

    # 去除底部黑边
    # 计算每行的平均值，找出黑边的起始位置
    row_means = data_2d.mean(axis=1)
    threshold = row_means.max() * 0.05  # 阈值：最大值的5%（更激进）

    # 从底部向上找第一个非黑边行
    valid_rows = np.where(row_means > threshold)[0]
    if len(valid_rows) > 0:
        last_valid_row = valid_rows[-1]
        data_cropped = data_2d[:last_valid_row+1, :]
        print(f"  Remove black border: {data_2d.shape[0]} → {data_cropped.shape[0]} rows")
    else:
        data_cropped = data_2d
        print(f"  No black border detected")

    # 归一化
    data_norm = (data_cropped - data_cropped.min()) / (data_cropped.max() - data_cropped.min() + 1e-10)

    # Resize到256×256
    data_256 = cv2.resize(data_norm, (256, 256), interpolation=cv2.INTER_CUBIC)

    # 平滑
    data_final = gaussian_filter(data_256, sigma=0.5)

    return data_final, data_2d, data_cropped

# 主程序
real_data_dir = "real_data"
xlsx_files = sorted([f for f in os.listdir(real_data_dir) if f.endswith('.xlsx')])

print(f"Found {len(xlsx_files)} files: {xlsx_files}\n")

for xlsx_file in xlsx_files:
    xlsx_path = os.path.join(real_data_dir, xlsx_file)

    # 处理
    data_256, data_original, data_cropped = process_to_256(xlsx_path)

    # 可视化对比
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(data_original, cmap='gray', aspect='auto')
    axes[0].set_title(f'1. Original 220×181\n{data_original.shape}')
    axes[0].axis('off')

    axes[1].imshow(data_cropped, cmap='gray', aspect='auto')
    axes[1].set_title(f'2. Remove black border\n{data_cropped.shape}')
    axes[1].axis('off')

    axes[2].imshow(data_256, cmap='gray', aspect='auto')
    axes[2].set_title('3. Final 256×256')
    axes[2].axis('off')

    plt.suptitle(f'{xlsx_file} - Processing Pipeline', fontsize=12)
    plt.tight_layout()

    output_name = xlsx_file.replace('.xlsx', '_256x256.png')
    plt.savefig(output_name, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ {xlsx_file} → {output_name}\n")

print("All 256×256 images saved!")

