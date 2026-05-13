"""
PCB 差分图像生成脚本
- 读取 sim_pcb_train_data 中的 A/B 成对 .out 文件
- 计算差分 (B-A)，下采样到 256x256，归一化到 [0,1]
- 输出 NPY + PNG

CLI:
  python 4_0_make_diff_npy_pcb.py                       # 默认 sim_pcb_train_data
  python 4_0_make_diff_npy_pcb.py --in_dir sim_pcb_air30_data --out_npy diff256_pcb_air30_npy --out_png diff256_pcb_air30_png
"""
import argparse
import os
import re
import glob
from typing import Tuple
import numpy as np
import h5py
import cv2
from tqdm import tqdm

from gpr_utils import decimate_to_size, normalize_minmax


DEFAULT_IN_DIR = "sim_pcb_train_data"
DEFAULT_SAVE_NPY = "diff256_pcb_npy"
DEFAULT_SAVE_PNG = "diff256_pcb_png"
RX_NAME = "rx1"
COMP = "Ez"
TARGET_SIZE = (256, 256)


def read_field(out_path: str) -> np.ndarray:
    with h5py.File(out_path, "r") as f:
        return f["rxs"][RX_NAME][COMP][()].astype(np.float32)


def process_pair(a_path: str, b_path: str, target_size: Tuple[int, int]) -> Tuple[np.ndarray, str]:
    if not os.path.exists(b_path):
        raise FileNotFoundError(f"找不到配对文件: {b_path}")

    key = re.sub(r"_A\.out$", "", os.path.basename(a_path))

    A = read_field(a_path)  # shape (time_samples, traces)
    B = read_field(b_path)

    if A.shape != B.shape:
        raise ValueError(f"形状不匹配: A={A.shape}, B={B.shape}")

    D = (B - A).astype(np.float32)
    D_resized = decimate_to_size(D, target_size[0], target_size[1])
    I_norm = normalize_minmax(D_resized).astype(np.float32)

    return I_norm, key


def main():
    parser = argparse.ArgumentParser(description="PCB 差分图像生成（支持多场景目录）")
    parser.add_argument("--in_dir", type=str, default=DEFAULT_IN_DIR,
                        help=f"仿真输出目录（含 *_A.out / *_B.out），默认 {DEFAULT_IN_DIR}")
    parser.add_argument("--out_npy", type=str, default=DEFAULT_SAVE_NPY,
                        help=f"NPY 输出目录，默认 {DEFAULT_SAVE_NPY}")
    parser.add_argument("--out_png", type=str, default=DEFAULT_SAVE_PNG,
                        help=f"PNG 预览输出目录，默认 {DEFAULT_SAVE_PNG}")
    args = parser.parse_args()

    in_dir = args.in_dir
    save_npy = args.out_npy
    save_png = args.out_png

    os.makedirs(save_npy, exist_ok=True)
    os.makedirs(save_png, exist_ok=True)

    A_files = sorted(glob.glob(os.path.join(in_dir, "*_A.out")))
    if not A_files:
        print(f"❌ 未找到任何 *_A.out 文件在 {in_dir}")
        return

    print(f"📂 找到 {len(A_files)} 个 A 文件 (来源: {in_dir})")
    print(f"🎯 目标尺寸: {TARGET_SIZE}")

    success = 0
    error = 0
    for a_path in tqdm(A_files, desc="生成差分图", unit="对"):
        b_path = a_path.replace("_A.out", "_B.out")
        try:
            img, key = process_pair(a_path, b_path, TARGET_SIZE)
            np.save(os.path.join(save_npy, f"{key}.npy"), img)
            cv2.imwrite(os.path.join(save_png, f"{key}.png"), (img * 255).astype(np.uint8))
            success += 1
        except Exception as e:
            error += 1
            tqdm.write(f"⚠️  跳过 {os.path.basename(a_path)}: {e}")

    print(f"\n✅ 完成: {success} 成功, {error} 失败")
    print(f"📁 NPY: {save_npy}")
    print(f"📁 PNG: {save_png}")


if __name__ == "__main__":
    main()
