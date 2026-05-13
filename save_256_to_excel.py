"""
将处理后的256×256数据保存为新的Excel文件
"""
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import gaussian_filter
import os

def process_and_save(xlsx_path, h=220, w=181):
    """处理数据并保存为256×256的Excel文件"""
    # 读取原始数据
    df = pd.read_excel(xlsx_path, header=None)
    data = df.values.flatten()
    n = len(data)

    print(f"\nProcessing: {os.path.basename(xlsx_path)}")
    print(f"  Total points: {n}")

    # Reshape为220×181
    data_2d = data[:h*w].reshape(h, w)
    print(f"  Reshaped to: {h}×{w}")

    # 去除底部黑边
    row_means = data_2d.mean(axis=1)
    threshold = row_means.max() * 0.05
    valid_rows = np.where(row_means > threshold)[0]

    if len(valid_rows) > 0:
        last_valid_row = valid_rows[-1]
        data_cropped = data_2d[:last_valid_row+1, :]
        print(f"  Removed black border: {h} → {data_cropped.shape[0]} rows")
    else:
        data_cropped = data_2d
        print(f"  No black border detected")

    # 归一化
    data_norm = (data_cropped - data_cropped.min()) / (data_cropped.max() - data_cropped.min() + 1e-10)

    # Resize到256×256
    data_256 = cv2.resize(data_norm, (256, 256), interpolation=cv2.INTER_CUBIC)

    # 平滑
    data_final = gaussian_filter(data_256, sigma=0.5)

    # 反归一化到原始数值范围（0-255）
    data_output = (data_final * 255).astype(np.uint8)

    print(f"  Final shape: 256×256")

    return data_output

# 主程序
real_data_dir = "raw_real_data"
xlsx_files = ['sand1.xlsx', 'sand2.xlsx']

print("="*60)
print("Converting to 256×256 and saving to Excel")
print("="*60)

for xlsx_file in xlsx_files:
    xlsx_path = os.path.join(real_data_dir, xlsx_file)

    if not os.path.exists(xlsx_path):
        print(f"\n❌ File not found: {xlsx_path}")
        continue

    # 处理数据
    data_256 = process_and_save(xlsx_path)

    # 保存为Excel（256行×256列）
    df_output = pd.DataFrame(data_256)
    output_name = xlsx_file.replace('.xlsx', '_256x256.xlsx')
    output_path = os.path.join(real_data_dir, output_name)

    df_output.to_excel(output_path, index=False, header=False)
    print(f"  ✅ Saved to: {output_path}")

print("\n" + "="*60)
print("All files processed!")
print("="*60)

