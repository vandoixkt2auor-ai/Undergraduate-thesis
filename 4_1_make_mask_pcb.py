"""
PCB 自动标注脚本
- 解析 _A.in 文件，提取天线位置、墙体参数、PCB 盒子坐标
- 根据双程走时（含墙体延时）生成 256x256 的 0/1 Mask
- PCB 是水平 PEC 盒子，反射在 B-scan 中表现为"水平段 + 两边衍射双曲线"
- 若 .in 中不含 pec 盒子（zougou 负样本），自动返回全零 mask

CLI:
  python 4_1_make_mask_pcb.py                           # 默认 sim_pcb_train_data
  python 4_1_make_mask_pcb.py --in_dir sim_pcb_air30_data --out_npy mask256_pcb_air30_npy --out_png mask256_pcb_air30_png
"""
import argparse
import os
import re
import glob
from typing import Dict
import numpy as np
import cv2
from tqdm import tqdm

DEFAULT_IN_DIR = "sim_pcb_train_data"
DEFAULT_OUT_NPY = "mask256_pcb_npy"
DEFAULT_OUT_PNG = "mask256_pcb_png"

H, W = 256, 256
C0 = 299792458.0
LINE_THICK = 3
TIME_SHIFT_NS = 22.89   # 波形文件系统延时（通过差分能量峰位校准得到）


def parse_in_file(path: str) -> Dict:
    """解析 .in 文件，提取几何 + 材料"""
    p = {
        "time_window": None,
        "x_rx0": None, "y_rx": None,
        "x_tx0": None, "y_tx": None,
        "dx_scan": None,
        "wall_top_y": None, "wall_bot_y": None, "wall_eps": None,
        "pcb_x1": None, "pcb_x2": None, "pcb_top_y": None,
    }
    materials = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # 先收集材料
    for s in lines:
        s = s.strip()
        if s.startswith("#material:"):
            parts = s.split()
            if len(parts) >= 6:
                materials[parts[5].lower()] = float(parts[1])

    # 解析其他命令
    box_lines = []
    for s in lines:
        s = s.strip()
        if not s:
            continue
        cmd = s.split()[0].lower()

        if cmd.startswith("#time_window"):
            p["time_window"] = float(s.split(":")[1].strip().split()[0])

        elif cmd.startswith("#rx:"):
            vals = s.split(":")[1].split()
            p["x_rx0"] = float(vals[0])
            p["y_rx"] = float(vals[1])

        elif cmd.startswith("#hertzian_dipole"):
            vals = s.split(":")[1].split()
            p["x_tx0"] = float(vals[1])
            p["y_tx"] = float(vals[2])

        elif cmd.startswith("#rx_steps") or cmd.startswith("#src_steps"):
            vals = s.split(":")[1].split()
            p["dx_scan"] = float(vals[0])

        elif cmd.startswith("#box:"):
            box_lines.append(s)

    # 识别 box：材质名==wall 的是墙；材质名==pec 的是 PCB
    for s in box_lines:
        vals = s.split(":")[1].split()
        if len(vals) < 7:
            continue
        x1, y1, _, x2, y2, _, mat = vals[:7]
        x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
        mat = mat.lower()

        if mat == "wall":
            p["wall_bot_y"] = y1
            p["wall_top_y"] = y2
        elif mat == "pec":
            p["pcb_x1"] = min(x1, x2)
            p["pcb_x2"] = max(x1, x2)
            p["pcb_top_y"] = max(y1, y2)  # PCB 顶面

    p["wall_eps"] = materials.get("wall", 1.0)

    return p


def travel_time(x_ant: float, y_ant: float, x_tgt: float, y_tgt: float,
                wall_top: float, wall_bot: float, wall_eps: float) -> float:
    """
    从 (x_ant, y_ant) 到 (x_tgt, y_tgt) 的单程时间
    近似：直线传播，按 air/wall 分段计算时间（不考虑折射）
    """
    # 直线参数
    dx = x_tgt - x_ant
    dy = y_tgt - y_ant
    r = np.sqrt(dx * dx + dy * dy)

    # 直线在 y=wall_top 和 y=wall_bot 的交点参数 t ∈ [0,1]（t=0 天线, t=1 目标）
    # y(t) = y_ant + t * dy = wall_top → t = (wall_top - y_ant) / dy
    if dy == 0:
        # 水平，不穿墙
        return r / C0

    t_top = (wall_top - y_ant) / dy
    t_bot = (wall_bot - y_ant) / dy

    # 墙体内 t 区间
    t_lo, t_hi = sorted([t_top, t_bot])
    t_lo = max(0.0, t_lo)
    t_hi = min(1.0, t_hi)

    if t_hi <= t_lo:
        # 路径不穿墙
        return r / C0

    wall_frac = t_hi - t_lo
    r_wall = r * wall_frac
    r_air = r * (1.0 - wall_frac)

    v_wall = C0 / np.sqrt(max(wall_eps, 1.0))
    return r_air / C0 + r_wall / v_wall


def make_mask(p: Dict, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)

    req = ["time_window", "x_rx0", "x_tx0", "y_tx", "dx_scan",
           "pcb_x1", "pcb_x2", "pcb_top_y", "wall_top_y", "wall_bot_y", "wall_eps"]
    if any(p[k] is None for k in req):
        return mask

    scan_steps = np.arange(w, dtype=np.float32) * p["dx_scan"]
    tx_xs = p["x_tx0"] + scan_steps
    rx_xs = p["x_rx0"] + scan_steps

    pcb_x1, pcb_x2 = p["pcb_x1"], p["pcb_x2"]
    pcb_y = p["pcb_top_y"]
    y_ant = p["y_tx"]
    wall_top, wall_bot = p["wall_top_y"], p["wall_bot_y"]
    eps = p["wall_eps"]

    half = LINE_THICK // 2
    time_shift = TIME_SHIFT_NS * 1e-9

    for j in range(w):
        x_tx = tx_xs[j]
        x_rx = rx_xs[j]
        # 中点近似：反射点 x_ref 为 PCB 上距离 x_tx, x_rx 中点最近的点
        x_mid = 0.5 * (x_tx + x_rx)
        x_ref = np.clip(x_mid, pcb_x1, pcb_x2)

        t_tx = travel_time(x_tx, y_ant, x_ref, pcb_y, wall_top, wall_bot, eps)
        t_rx = travel_time(x_rx, y_ant, x_ref, pcb_y, wall_top, wall_bot, eps)
        t_total = t_tx + t_rx + time_shift

        row = int(round(t_total / p["time_window"] * (h - 1)))
        if 0 <= row < h:
            r1 = max(0, row - half)
            r2 = min(h - 1, row + half)
            mask[r1:r2 + 1, j] = 1

    return mask


def main():
    parser = argparse.ArgumentParser(description="PCB mask 生成（支持多场景目录）")
    parser.add_argument("--in_dir", type=str, default=DEFAULT_IN_DIR,
                        help=f".in 文件所在目录，默认 {DEFAULT_IN_DIR}")
    parser.add_argument("--out_npy", type=str, default=DEFAULT_OUT_NPY,
                        help=f"NPY mask 输出目录，默认 {DEFAULT_OUT_NPY}")
    parser.add_argument("--out_png", type=str, default=DEFAULT_OUT_PNG,
                        help=f"PNG mask 预览目录，默认 {DEFAULT_OUT_PNG}")
    args = parser.parse_args()

    in_dir = args.in_dir
    out_npy = args.out_npy
    out_png = args.out_png

    os.makedirs(out_npy, exist_ok=True)
    os.makedirs(out_png, exist_ok=True)

    A_in_files = sorted(glob.glob(os.path.join(in_dir, "*_A.in")))
    if not A_in_files:
        print(f"❌ 未找到任何 *_A.in 文件在 {in_dir}")
        return

    print(f"📂 找到 {len(A_in_files)} 个 A.in 文件 (来源: {in_dir})")
    print(f"🎯 目标尺寸: {W}x{H}")

    success = 0
    error = 0
    empty = 0

    for a_in in tqdm(A_in_files, desc="生成Mask", unit="个"):
        key = re.sub(r"_A\.in$", "", os.path.basename(a_in))
        try:
            params = parse_in_file(a_in)
            mask = make_mask(params, W, H)
            np.save(os.path.join(out_npy, f"{key}.npy"), mask.astype(np.uint8))
            cv2.imwrite(os.path.join(out_png, f"{key}.png"), (mask * 255).astype(np.uint8))
            success += 1
            if mask.sum() == 0:
                empty += 1
        except Exception as e:
            error += 1
            tqdm.write(f"⚠️  跳过 {key}: {e}")

    print(f"\n✅ 完成: {success} 成功 (其中全零 mask {empty} 个), {error} 失败")
    print(f"📁 NPY: {out_npy}")
    print(f"📁 PNG: {out_png}")


if __name__ == "__main__":
    main()
