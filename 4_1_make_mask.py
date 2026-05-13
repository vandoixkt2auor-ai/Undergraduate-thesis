"""
优化版 Mask 生成脚本
- 使用相对路径
- 添加进度条
- 改进错误处理
"""
import os
import re
import glob
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
from tqdm import tqdm

# ========= 配置 =========
IN_DIR = "train_sim_complex_100_data"
OUT_NPY = "mask256_npy"
OUT_PNG = "mask256_png"

# ========= 目标尺寸 =========
H, W = 256, 256

# ========= ⭐ 物理参数 ⭐ =========
C0 = 299792458.0
# EPS_R 不再由这里指定，而是从文件读取
# TIME_SHIFT_NS 依然需要手动校准（确保所有数据 TimeZero 一致）
TIME_SHIFT_NS = 22.64

# ========= 画线参数 =========
LINE_THICK = 3
USE_TOP_OF_PIPE = True

# ========= 调试开关 =========
DEBUG = False


def parse_in_file(path: str) -> Dict:
    """
    解析 .in 文件，提取几何参数和动态介电常数

    Returns:
        包含所有必要参数的字典
    """
    params = {
        "time_window": None,
        "x_rx0": None, "y_rx": None,
        "x_tx0": None, "y_tx": None,
        "dx_scan": None,
        "pvc_list": [],
        "eps_r": None
    }

    # 临时存储所有材质，以便后续查找 pipe 所在的介质
    materials = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s: continue

            # 分割命令
            parts_raw = s.split()
            cmd = parts_raw[0].lower()

            # 1. 解析材质行: #material: 9.252 0.001 1 0 trench
            if cmd.startswith("#material:"):
                # parts_raw: ['#material:', '9.252', '0.000...', '1', '0', 'trench']
                if len(parts_raw) >= 6:
                    eps = float(parts_raw[1])
                    name = parts_raw[5].lower()  # material name (e.g., trench, soil_l1)
                    materials[name] = eps

            # 2. Time Window
            elif cmd.startswith("#time_window"):
                try:
                    params["time_window"] = float(s.split(":")[1].strip().split()[0])
                except:
                    pass

            # 3. Rx
            elif cmd.startswith("#rx:"):
                parts = s.split(":")[1].split()
                if len(parts) >= 2:
                    params["x_rx0"] = float(parts[0])
                    params["y_rx"] = float(parts[1])

            # 4. Tx
            elif cmd.startswith("#hertzian_dipole"):
                parts = s.split(":")[1].split()
                if len(parts) >= 3:
                    params["x_tx0"] = float(parts[1])
                    params["y_tx"] = float(parts[2])

            # 5. Steps
            elif cmd.startswith("#rx_steps") or cmd.startswith("#src_steps"):
                parts = s.split(":")[1].split()
                if len(parts) >= 1:
                    params["dx_scan"] = float(parts[0])

            # 6. Cylinder (PVC)
            elif cmd.startswith("#cylinder"):
                parts = s.split(":")[1].split()
                if len(parts) >= 8:
                    mat = parts[7].lower()
                    if "pvc" in mat:
                        x1, y1 = float(parts[0]), float(parts[1])
                        x2, y2 = float(parts[3]), float(parts[4])
                        r = float(parts[6])
                        x0 = 0.5 * (x1 + x2)
                        y0 = 0.5 * (y1 + y2)
                        params["pvc_list"].append((x0, y0, r))

    # ✅ 智能判断使用哪个介电常数
    # 如果使用了 Trench 且 Trench 存在，优先使用 Trench 的 Eps
    # 否则使用 soil_l1 或其他逻辑
    if "trench" in materials:
        params["eps_r"] = materials["trench"]
    elif "soil_l1" in materials:
        params["eps_r"] = materials["soil_l1"]
    else:
        # 兜底默认值
        params["eps_r"] = 9.0
        print(f"⚠️ Warning: No trench/soil_l1 found in {os.path.basename(path)}, using default 9.0")

    return params


def make_mask256_bistatic(p, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)

    # 检查必要参数
    required = ["time_window", "x_rx0", "x_tx0", "y_tx", "dx_scan", "eps_r"]
    if not p["pvc_list"] or any(p[k] is None for k in required):
        return mask

    # ✅ 使用该文件特定的 Eps 计算波速
    v_dynamic = C0 / np.sqrt(p["eps_r"])

    scan_steps = np.arange(width, dtype=np.float32) * p["dx_scan"]
    tx_xs = p["x_tx0"] + scan_steps
    rx_xs = p["x_rx0"] + scan_steps

    half = LINE_THICK // 2
    time_shift = TIME_SHIFT_NS * 1e-9

    for (target_x, target_y, r) in p["pvc_list"]:
        if USE_TOP_OF_PIPE:
            depth = p["y_tx"] - (target_y + r)
        else:
            depth = p["y_tx"] - target_y

        if depth <= 0: continue

        # Bistatic delay
        dist_tx = np.sqrt((tx_xs - target_x) ** 2 + depth ** 2)
        dist_rx = np.sqrt((rx_xs - target_x) ** 2 + depth ** 2)

        # ✅ 使用动态波速
        t_total = (dist_tx + dist_rx) / v_dynamic + time_shift

        rows = np.round(t_total / p["time_window"] * (height - 1)).astype(np.int32)

        for j in range(width):
            r0 = rows[j]
            if 0 <= r0 < height:
                r1 = max(0, r0 - half)
                r2 = min(H - 1, r0 + half)
                mask[r1:r2 + 1, j] = 1  # Label 1 for pipe

    return mask


def main():
    # 创建输出目录
    os.makedirs(OUT_NPY, exist_ok=True)
    os.makedirs(OUT_PNG, exist_ok=True)

    # 查找所有 B 文件
    B_files = sorted(glob.glob(os.path.join(IN_DIR, "**", "*_B.in"), recursive=True))

    if not B_files:
        print(f"❌ 未找到任何 *_B.in 文件在 {IN_DIR}")
        return

    print(f"📂 找到 {len(B_files)} 个文件")
    print(f"🎯 目标尺寸: {W}x{H}")
    print(f"⏱️  时间偏移: {TIME_SHIFT_NS}ns")

    success_count = 0
    error_count = 0

    # 带进度条处理
    for b_in in tqdm(B_files, desc="生成Mask", unit="个"):
        key = re.sub(r"_B\.in$", "", os.path.basename(b_in))
        a_in = b_in.replace("_B.in", "_A.in")

        try:
            if not os.path.exists(a_in):
                raise FileNotFoundError(f"找不到配对文件: {a_in}")

            # 解析参数
            params = parse_in_file(a_in)

            # 生成 Mask
            mask = make_mask256_bistatic(params, W, H)

            # 保存
            np.save(os.path.join(OUT_NPY, f"{key}.npy"), mask.astype(np.uint8))
            cv2.imwrite(os.path.join(OUT_PNG, f"{key}.png"), (mask * 255).astype(np.uint8))

            success_count += 1

            # 定期打印日志
            if success_count % 20 == 0:
                tqdm.write(f"  已处理 {success_count}: {key}, Eps={params['eps_r']:.2f}")

        except Exception as e:
            error_count += 1
            tqdm.write(f"⚠️  跳过 {key}: {e}")

    print(f"\n✅ 完成: {success_count} 成功, {error_count} 失败")
    print(f"📁 NPY: {OUT_NPY}")
    print(f"📁 PNG: {OUT_PNG}")


if __name__ == "__main__":
    main()