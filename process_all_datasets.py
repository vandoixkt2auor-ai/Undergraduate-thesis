"""
统一处理所有仿真数据集 → 差分图 + mask，合并到统一训练集
支持：
  1. train_sim_complex_100_data (PVC+trench)
  2. sim_complex_train_data (PVC+trench)
  3. sim_complex_300_train_data (metal+soil_l1, 仅完成对)
  4. sim_pcb_train_data (PCB+wall)
"""
import os
import re
import glob
import shutil
from typing import List, Dict
import numpy as np
import h5py
import cv2
from tqdm import tqdm

from gpr_utils import decimate_to_size, normalize_minmax

W = H = 256
C0 = 299792458.0
LINE_THICK = 3


def read_field(out_path: str) -> np.ndarray:
    with h5py.File(out_path, "r") as f:
        return f["rxs"]["rx1"]["Ez"][()].astype(np.float32)


# ---------- 差分 ----------
def make_diff(a_path: str, b_path: str) -> np.ndarray:
    A = read_field(a_path)
    B = read_field(b_path)
    if A.shape != B.shape:
        raise ValueError(f"shape不匹配")
    D = decimate_to_size((B - A).astype(np.float32), H, W)
    return normalize_minmax(D).astype(np.float32)


# ---------- 圆柱 mask (PVC/metal) ----------
def parse_in_cylinder(path: str, target_mat: str, medium_priority: List[str]) -> Dict:
    p = {
        "time_window": None, "x_rx0": None, "x_tx0": None, "y_tx": None,
        "dx_scan": None, "cyls": [], "eps_r": None,
    }
    materials = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            cmd = parts[0].lower()
            if cmd.startswith("#material:"):
                if len(parts) >= 6:
                    materials[parts[5].lower()] = float(parts[1])
            elif cmd.startswith("#time_window"):
                p["time_window"] = float(s.split(":")[1].split()[0])
            elif cmd.startswith("#rx:"):
                v = s.split(":")[1].split()
                p["x_rx0"] = float(v[0])
            elif cmd.startswith("#hertzian_dipole"):
                v = s.split(":")[1].split()
                p["x_tx0"] = float(v[1])
                p["y_tx"] = float(v[2])
            elif cmd.startswith("#rx_steps") or cmd.startswith("#src_steps"):
                p["dx_scan"] = float(s.split(":")[1].split()[0])
            elif cmd.startswith("#cylinder"):
                v = s.split(":")[1].split()
                if len(v) >= 8 and target_mat in v[7].lower():
                    x0 = 0.5 * (float(v[0]) + float(v[3]))
                    y0 = 0.5 * (float(v[1]) + float(v[4]))
                    r = float(v[6])
                    p["cyls"].append((x0, y0, r))
    for m in medium_priority:
        if m in materials:
            p["eps_r"] = materials[m]
            break
    if p["eps_r"] is None:
        p["eps_r"] = 9.0
    return p


def make_cylinder_mask(p: Dict, time_shift_ns: float = 22.64) -> np.ndarray:
    mask = np.zeros((H, W), np.uint8)
    if not p["cyls"] or any(p[k] is None for k in ["time_window", "x_rx0", "x_tx0", "y_tx", "dx_scan"]):
        return mask
    v = C0 / np.sqrt(p["eps_r"])
    scan = np.arange(W, dtype=np.float32) * p["dx_scan"]
    tx_x = p["x_tx0"] + scan
    rx_x = p["x_rx0"] + scan
    half = LINE_THICK // 2
    ts = time_shift_ns * 1e-9

    for (tx, ty, r) in p["cyls"]:
        depth = p["y_tx"] - (ty + r)
        if depth <= 0:
            continue
        d_tx = np.sqrt((tx_x - tx) ** 2 + depth ** 2)
        d_rx = np.sqrt((rx_x - tx) ** 2 + depth ** 2)
        t = (d_tx + d_rx) / v + ts
        rows = np.round(t / p["time_window"] * (H - 1)).astype(np.int32)
        for j in range(W):
            r0 = rows[j]
            if 0 <= r0 < H:
                mask[max(0, r0 - half):min(H - 1, r0 + half) + 1, j] = 1
    return mask


# ---------- PCB box mask ----------
def parse_in_pcb(path: str) -> Dict:
    p = {
        "time_window": None, "x_rx0": None, "x_tx0": None, "y_tx": None,
        "dx_scan": None, "wall_top": None, "wall_bot": None, "wall_eps": None,
        "pcb_x1": None, "pcb_x2": None, "pcb_top": None,
    }
    mats = {}
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    for s in lines:
        s = s.strip()
        if s.startswith("#material:"):
            parts = s.split()
            if len(parts) >= 6:
                mats[parts[5].lower()] = float(parts[1])
    boxes = []
    for s in lines:
        s = s.strip()
        if not s:
            continue
        cmd = s.split()[0].lower()
        if cmd.startswith("#time_window"):
            p["time_window"] = float(s.split(":")[1].split()[0])
        elif cmd.startswith("#rx:"):
            v = s.split(":")[1].split()
            p["x_rx0"] = float(v[0])
        elif cmd.startswith("#hertzian_dipole"):
            v = s.split(":")[1].split()
            p["x_tx0"] = float(v[1])
            p["y_tx"] = float(v[2])
        elif cmd.startswith("#rx_steps") or cmd.startswith("#src_steps"):
            p["dx_scan"] = float(s.split(":")[1].split()[0])
        elif cmd.startswith("#box:"):
            boxes.append(s)
    for s in boxes:
        v = s.split(":")[1].split()
        if len(v) < 7:
            continue
        x1, y1, _, x2, y2, _, mat = v[:7]
        x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
        m = mat.lower()
        if m == "wall":
            p["wall_bot"] = y1
            p["wall_top"] = y2
        elif m == "pec":
            p["pcb_x1"] = min(x1, x2)
            p["pcb_x2"] = max(x1, x2)
            p["pcb_top"] = max(y1, y2)
    p["wall_eps"] = mats.get("wall", 1.0)
    return p


def travel_time(x1, y1, x2, y2, wall_top, wall_bot, eps):
    dx, dy = x2 - x1, y2 - y1
    r = np.sqrt(dx * dx + dy * dy)
    if dy == 0:
        return r / C0
    t_top = (wall_top - y1) / dy
    t_bot = (wall_bot - y1) / dy
    lo, hi = sorted([t_top, t_bot])
    lo, hi = max(0.0, lo), min(1.0, hi)
    if hi <= lo:
        return r / C0
    wf = hi - lo
    vw = C0 / np.sqrt(max(eps, 1.0))
    return r * wf / vw + r * (1 - wf) / C0


def make_pcb_mask(p: Dict, time_shift_ns: float = 22.89) -> np.ndarray:
    mask = np.zeros((H, W), np.uint8)
    req = ["time_window", "x_rx0", "x_tx0", "y_tx", "dx_scan",
           "pcb_x1", "pcb_x2", "pcb_top", "wall_top", "wall_bot", "wall_eps"]
    if any(p[k] is None for k in req):
        return mask
    scan = np.arange(W, dtype=np.float32) * p["dx_scan"]
    tx_x = p["x_tx0"] + scan
    rx_x = p["x_rx0"] + scan
    half = LINE_THICK // 2
    ts = time_shift_ns * 1e-9
    for j in range(W):
        x_mid = 0.5 * (tx_x[j] + rx_x[j])
        x_ref = np.clip(x_mid, p["pcb_x1"], p["pcb_x2"])
        t1 = travel_time(tx_x[j], p["y_tx"], x_ref, p["pcb_top"],
                         p["wall_top"], p["wall_bot"], p["wall_eps"])
        t2 = travel_time(rx_x[j], p["y_tx"], x_ref, p["pcb_top"],
                         p["wall_top"], p["wall_bot"], p["wall_eps"])
        t = t1 + t2 + ts
        row = int(round(t / p["time_window"] * (H - 1)))
        if 0 <= row < H:
            mask[max(0, row - half):min(H - 1, row + half) + 1, j] = 1
    return mask


# ---------- 处理一个数据集 ----------
def process_dataset(src_dir: str, prefix: str, out_diff: str, out_mask: str,
                    scene_type: str):
    """
    scene_type:
      'cyl_pvc'   : PVC管+trench 场景 (train_sim_complex_100, sim_complex_train)
      'cyl_metal' : metal管+soil_l1 场景 (sim_complex_300_train)
      'pcb'       : PCB+wall 场景
    """
    os.makedirs(out_diff, exist_ok=True)
    os.makedirs(out_mask, exist_ok=True)

    A_files = sorted(glob.glob(os.path.join(src_dir, "*_A.out")))
    # 仅保留有B配对的
    pairs = []
    for a in A_files:
        b = a.replace("_A.out", "_B.out")
        a_in = a.replace("_A.out", "_A.in")
        if os.path.exists(b) and os.path.exists(a_in):
            pairs.append((a, b, a_in))

    print(f"\n[{prefix}] {src_dir}: {len(pairs)} 对完整样本")
    success = 0
    for a_out, b_out, a_in in tqdm(pairs, desc=f"处理{prefix}"):
        key = re.sub(r"_A\.out$", "", os.path.basename(a_out))
        # 去掉已有前缀(如 300_train_)
        key_clean = re.sub(r"^\d+_train_", "", key)
        out_name = f"{prefix}_{key_clean}"
        try:
            diff = make_diff(a_out, b_out)
            np.save(os.path.join(out_diff, f"{out_name}.npy"), diff)

            if scene_type == "cyl_pvc":
                p = parse_in_cylinder(a_in, "pvc", ["trench", "soil_l1"])
                mask = make_cylinder_mask(p)
            elif scene_type == "cyl_metal":
                p = parse_in_cylinder(a_in, "metal", ["soil_l1", "trench"])
                mask = make_cylinder_mask(p)
            elif scene_type == "pcb":
                p = parse_in_pcb(a_in)
                mask = make_pcb_mask(p)
            else:
                raise ValueError(f"未知场景: {scene_type}")

            np.save(os.path.join(out_mask, f"{out_name}.npy"), mask)
            success += 1
        except Exception as e:
            tqdm.write(f"  跳过 {out_name}: {e}")
    print(f"  完成 {success}/{len(pairs)}")
    return success


def main():
    OUT_DIFF = "diff256_all_orig_npy"
    OUT_MASK = "mask256_all_npy"

    for d in [OUT_DIFF, OUT_MASK]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    # 依次处理所有数据集
    process_dataset("train_sim_complex_100_data", "c1", OUT_DIFF, OUT_MASK, "cyl_pvc")
    process_dataset("sim_complex_train_data", "c2", OUT_DIFF, OUT_MASK, "cyl_pvc")
    process_dataset("sim_complex_300_train_data", "c3", OUT_DIFF, OUT_MASK, "cyl_metal")
    process_dataset("sim_pcb_train_data", "pcb", OUT_DIFF, OUT_MASK, "pcb")

    total = len(glob.glob(os.path.join(OUT_DIFF, "*.npy")))
    print(f"\n=== 汇总: 统一数据集 {OUT_DIFF} 共 {total} 样本 ===")


if __name__ == "__main__":
    main()
