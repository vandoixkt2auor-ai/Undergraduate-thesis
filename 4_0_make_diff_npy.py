"""
优化版差分图像生成脚本
- 使用公共工具函数
- 添加进度条
- 改进错误处理
- 支持相对路径
"""
import os
import re
import glob
from pathlib import Path
from typing import Tuple
import numpy as np
import h5py
import cv2
from tqdm import tqdm

from gpr_utils import decimate_to_size, normalize_minmax


# ===== 配置 =====
OUT_DIR = "train_sim_complex_100_data"
SAVE_NPY = "diff256_gray01_npy"
SAVE_PNG = "diff256_gray01_png"
RX_NAME = "rx1"
COMP = "Ez"
TARGET_SIZE = (256, 256)


def read_field(out_path: str, rx: str = RX_NAME, comp: str = COMP) -> np.ndarray:
    """从 gprMax .out(HDF5) 读取场数据"""
    try:
        with h5py.File(out_path, "r") as f:
            return f["rxs"][rx][comp][()].astype(np.float32)
    except Exception as e:
        raise IOError(f"读取 {out_path} 失败: {e}")


def process_pair(a_path: str, b_path: str, target_size: Tuple[int, int]) -> Tuple[np.ndarray, str]:
    """处理 A/B 文件对，返回差分图像和样本名"""
    if not os.path.exists(b_path):
        raise FileNotFoundError(f"找不到配对文件: {b_path}")

    key = re.sub(r"_A\.out$", "", os.path.basename(a_path))

    A = read_field(a_path)
    B = read_field(b_path)

    if A.shape != B.shape:
        raise ValueError(f"形状不匹配: A={A.shape}, B={B.shape}")

    # 差分
    D = (B - A).astype(np.float32)

    # 下采样
    D_resized = decimate_to_size(D, target_size[0], target_size[1])

    # 归一化
    I_norm = normalize_minmax(D_resized).astype(np.float32)

    return I_norm, key


def main():
    # 创建输出目录
    os.makedirs(SAVE_NPY, exist_ok=True)
    os.makedirs(SAVE_PNG, exist_ok=True)

    # 查找所有 A 文件
    pattern = os.path.join(OUT_DIR, "**", "*_A.out")
    A_files = sorted(glob.glob(pattern, recursive=True))

    if not A_files:
        print(f"❌ 未找到任何 *_A.out 文件在 {OUT_DIR}")
        return

    print(f"📂 找到 {len(A_files)} 个 A 文件")
    print(f"🎯 目标尺寸: {TARGET_SIZE}")

    success_count = 0
    error_count = 0

    # 带进度条处理
    for a_path in tqdm(A_files, desc="处理差分图像", unit="对"):
        b_path = a_path.replace("_A.out", "_B.out")

        try:
            img, key = process_pair(a_path, b_path, TARGET_SIZE)

            # 保存
            np.save(os.path.join(SAVE_NPY, f"{key}.npy"), img)
            cv2.imwrite(os.path.join(SAVE_PNG, f"{key}.png"), (img * 255).astype(np.uint8))

            success_count += 1

        except Exception as e:
            error_count += 1
            tqdm.write(f"⚠️  跳过 {os.path.basename(a_path)}: {e}")

    print(f"\n✅ 完成: {success_count} 成功, {error_count} 失败")
    print(f"📁 NPY: {SAVE_NPY}")
    print(f"📁 PNG: {SAVE_PNG}")


if __name__ == "__main__":
    main()
