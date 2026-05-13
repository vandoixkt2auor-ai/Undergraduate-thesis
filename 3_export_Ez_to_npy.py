"""
优化版 Ez 场导出脚本
- 添加进度条
- 改进错误处理
- 支持相对路径
- 添加类型注解
"""
import os
import glob
from pathlib import Path
from typing import Optional
import numpy as np
import h5py
from tqdm import tqdm


# ===== 配置 =====
IN_DIR = "sim_complex_100_data"
OUT_SUBDIR = "bscan_npy_Ez"
RX_NAME = "rx1"
COMP = "Ez"


def export_field(
    out_path: str,
    save_dir: str,
    rx: str = RX_NAME,
    comp: str = COMP
) -> Optional[tuple]:
    """
    从 .out 文件导出场数据到 .npy

    Args:
        out_path: .out 文件路径
        save_dir: 保存目录
        rx: 接收器名称
        comp: 场分量名称

    Returns:
        (文件名, shape) 或 None（失败时）
    """
    try:
        name = Path(out_path).stem
        save_path = os.path.join(save_dir, f"{name}.npy")

        with h5py.File(out_path, "r") as f:
            ez = f["rxs"][rx][comp][...].astype(np.float32)

        np.save(save_path, ez)
        return name, ez.shape

    except Exception as e:
        return None


def main():
    # 创建输出目录
    out_dir = os.path.join(IN_DIR, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    # 查找所有 .out 文件
    pattern = os.path.join(IN_DIR, "*.out")
    out_files = sorted(glob.glob(pattern))

    if not out_files:
        print(f"❌ 未找到任何 .out 文件在 {IN_DIR}")
        return

    print(f"📂 找到 {len(out_files)} 个 .out 文件")
    print(f"🎯 导出: rxs/{RX_NAME}/{COMP}")

    success = 0
    failed = 0

    for out_path in tqdm(out_files, desc="导出场数据", unit="文件"):
        result = export_field(out_path, out_dir)

        if result:
            success += 1
        else:
            failed += 1
            tqdm.write(f"⚠️  失败: {Path(out_path).name}")

    print(f"\n✅ 完成: {success} 成功, {failed} 失败")
    print(f"📁 输出目录: {out_dir}")


if __name__ == "__main__":
    main()
