"""
穿墙PCB检测训练集生成脚本
==============================
场景说明（gprMax坐标系，等效于旋转90°的穿墙雷达）：
  - 背景：空气（εr=1, σ=0）
  - 墙体：水平混凝土板（wall_bottom_y ~ wall_top_y=1.50m）
  - 目标：PCB板 40×50cm，1.6mm厚，表面大面积铺铜 → 建模为PEC薄板
  - 天线：y=2.50m，沿x轴扫描，256道，步进0.02m

随机化参数（100组）：
  1. 墙厚：0.08~0.25m
  2. 墙体εr：4.0~8.0（混凝土/砖）
  3. 墙体σ：1e-4~1e-2 S/m
  4. PCB距墙背面距离：0.40~0.60m（实测~50cm）
  5. PCB水平中心偏移：扫描中心 ±0.80m

波形参数：复用 my_waves.txt（与原场景相同）
输出：A文件（有PCB）+ B文件（无PCB参考）+ metadata.json
"""
import argparse
import json
import os
import random
import shutil
from dataclasses import dataclass, field, asdict
from typing import Tuple

import numpy as np

from gpr_utils import (
    prepare_clean_waveform,
    snap_to_grid,
    cells,
    auto_pml,
    loguniform,
)


SCENARIO_PRESETS = {
    "air50": {
        "dataset_dir": "sim_pcb_train_data",
        "pcb_depth_range": (0.40, 0.60),
        "has_pcb": True,
        "has_person": False,
        "seed_base": 30000,
    },
    "air30": {
        "dataset_dir": "sim_pcb_air30_data",
        "pcb_depth_range": (0.25, 0.35),
        "has_pcb": True,
        "has_person": False,
        "seed_base": 40000,
    },
    "banzitieqiang": {
        "dataset_dir": "sim_pcb_banzi_data",
        "pcb_depth_range": (0.02, 0.06),
        "has_pcb": True,
        "has_person": False,
        "seed_base": 50000,
    },
    "zougou": {
        "dataset_dir": "sim_pcb_zougou_data",
        "pcb_depth_range": (0.25, 0.35),     # 板距墙 ~30cm（= 一个人身厚）
        "has_pcb": True,
        "has_person": True,
        "seed_base": 60000,
    },
}


@dataclass
class PCBSceneConfig:
    """PCB穿墙场景参数配置"""
    # ── 场景选择 ──
    scenario: str = "air50"                              # air50 / air30 / banzitieqiang / zougou

    # ── 输出 ──
    dataset_dir: str = "sim_pcb_train_data"
    num_samples: int = 100

    # ── 波形（与原有场景保持一致） ──
    raw_wave_file: str = "my_waves.txt"
    wave_filename: str = "tx_wave.txt"
    wave_id: str = "tx"
    sampling_rate: float = 3e9
    time_window: float = 80e-9       # 80ns（缩短时间窗加速仿真）
    gauss_sigma: float = 2.5
    lowpass_hz: float = 300e6

    # ── 扫描（网络输入要求256×256） ──
    traces: int = 256
    step: float = 0.02       # 2cm/道
    grid: float = 0.02       # 2cm 网格（加速：21格/波长@εr=8仍满足精度）
    pml_target: int = 10

    # ── 天线几何（天线贴墙，直达波时间差由后处理对齐） ──
    tx_start_x: float = 0.50
    rx_separation: float = 0.10
    tx_y: float = 1.22       # 天线贴墙面（墙顶+1格间距）
    domain_y: float = 1.44

    # ── 墙体 ──
    wall_top_y: float = 1.20                             # 墙顶位置
    wall_thick_range: Tuple[float, float] = (0.08, 0.25)  # 墙厚
    wall_epsr_range: Tuple[float, float] = (4.0, 8.0)    # 混凝土/砖
    wall_sig_range: Tuple[float, float] = (1e-4, 1e-2)   # S/m

    # ── PCB板 ──
    pcb_width: float = 0.40                              # 40cm（x方向）
    pcb_thick: float = 0.02                              # 2cm = 1格（对齐网格最小分辨率）
    pcb_depth_range: Tuple[float, float] = (0.40, 0.60)  # 距墙背面~50cm（实测固定间距，加小扰动）
    pcb_x_offset_range: Tuple[float, float] = (-0.80, 0.80)  # 相对扫描中心偏移（缩短扫描距离后收窄）

    # ── 场景开关（由 scenario preset 覆盖） ──
    has_pcb: bool = True
    has_person: bool = False

    # ── Person（zougou 场景：位于墙和板之间，作为干扰物） ──
    person_r_range: Tuple[float, float] = (0.08, 0.12)       # 半径 8-12cm（两倍径 ≈ 16-24cm，人身厚典型值）
    person_gap_from_wall_range: Tuple[float, float] = (0.02, 0.05)  # person 顶缘距墙背面 2-5cm
    person_x_offset_range: Tuple[float, float] = (-0.60, 0.60)
    person_epsr: float = 50.0        # 人体湿组织介电常数（GPR频段）
    person_sig: float = 0.5          # S/m

    seed_base: int = 30000

    def apply_preset(self, scenario: str) -> None:
        if scenario not in SCENARIO_PRESETS:
            raise ValueError(f"未知 scenario: {scenario}；可选: {list(SCENARIO_PRESETS)}")
        preset = SCENARIO_PRESETS[scenario]
        self.scenario = scenario
        self.dataset_dir = preset["dataset_dir"]
        self.pcb_depth_range = preset["pcb_depth_range"]
        self.has_pcb = preset["has_pcb"]
        self.has_person = preset["has_person"]
        self.seed_base = preset["seed_base"]


def snap(v: float, g: float) -> float:
    """对齐到网格"""
    return round(round(v / g) * g, 6)


def generate_scene(
    cfg: PCBSceneConfig,
    sample_id: int,
    rng: random.Random,
) -> Tuple[str, str, dict]:
    """
    生成单个穿墙PCB场景的A/B文件内容

    Returns:
        (a_content, b_content, metadata)
        A = 有PCB，B = 无PCB参考
    """
    g = cfg.grid

    # ── 域尺寸 ──
    scan_distance = (cfg.traces - 1) * cfg.step
    rx_start_x = cfg.tx_start_x + cfg.rx_separation
    domain_x = snap_to_grid(rx_start_x + scan_distance + 1.0, g)
    domain_y = snap_to_grid(cfg.domain_y, g)
    domain_z = g  # 2D：单格厚度

    nx = cells(domain_x, g)
    ny = cells(domain_y, g)
    pml_x = auto_pml(nx, cfg.pml_target)
    pml_y = auto_pml(ny, cfg.pml_target)
    pml_z = 0

    # ── 墙体参数（对齐网格）──
    wall_thick_raw = rng.uniform(*cfg.wall_thick_range)
    wall_thick = snap(wall_thick_raw, g)
    wall_thick = max(g, wall_thick)              # 至少1格
    wall_top_y = snap(cfg.wall_top_y, g)
    wall_bot_y = snap(wall_top_y - wall_thick, g)

    wall_epsr = rng.uniform(*cfg.wall_epsr_range)
    wall_sig = loguniform(rng, *cfg.wall_sig_range)

    scan_center_x = rx_start_x + scan_distance / 2.0

    # ── PCB位置（仅 has_pcb=True 时使用）──
    pcb_x1 = pcb_x2 = pcb_top_y = pcb_bot_y = None
    if cfg.has_pcb:
        # 深度：距墙背面距离
        pcb_depth = rng.uniform(*cfg.pcb_depth_range)
        pcb_top_y = snap(wall_bot_y - pcb_depth, g)
        pcb_bot_y = snap(pcb_top_y - cfg.pcb_thick, g)

        # 安全检查：PCB底部必须高于PML
        min_y = pml_y * g + g
        if pcb_bot_y < min_y:
            pcb_bot_y = min_y
            pcb_top_y = snap(pcb_bot_y + cfg.pcb_thick, g)

        # 水平位置：PCB中心在扫描中心附近随机偏移
        x_offset = rng.uniform(*cfg.pcb_x_offset_range)
        pcb_cx = snap(scan_center_x + x_offset, g)

        half_w = cfg.pcb_width / 2.0
        pcb_x1 = snap(pcb_cx - half_w, g)
        pcb_x2 = snap(pcb_cx + half_w, g)

        # 水平方向防止越出PML
        x_min_safe = pml_x * g + g
        x_max_safe = domain_x - pml_x * g - g
        pcb_x1 = max(pcb_x1, x_min_safe)
        pcb_x2 = min(pcb_x2, x_max_safe)
        if pcb_x2 - pcb_x1 < g:
            pcb_x2 = pcb_x1 + g  # 至少1格宽

    # ── Person 位置（仅 has_person=True 时使用）──
    person_cx = person_cy = person_r = None
    if cfg.has_person:
        person_r = rng.uniform(*cfg.person_r_range)
        # person 顶缘紧贴墙背面（留 2-5cm 气隙），person 整体位于墙和 PCB 之间
        gap_wall = rng.uniform(*cfg.person_gap_from_wall_range)
        person_cy = snap(wall_bot_y - gap_wall - person_r, g)

        # 保证 person 底部不与 PCB 接触（留 2cm 间距）
        if cfg.has_pcb and pcb_top_y is not None:
            min_person_bot = pcb_top_y + 0.02
            if person_cy - person_r < min_person_bot:
                person_cy = snap(min_person_bot + person_r, g)

        p_offset = rng.uniform(*cfg.person_x_offset_range)
        person_cx = snap(scan_center_x + p_offset, g)

        # 水平安全：确保 person 在域内且不越 PML
        person_cx = max(person_cx, pml_x * g + person_r + g)
        person_cx = min(person_cx, domain_x - pml_x * g - person_r - g)
        # 垂直安全：确保 person 不越底部 PML
        person_cy = max(person_cy, pml_y * g + person_r + g)

    # ── gprMax文件内容 ──
    common = _build_common(
        cfg, sample_id, domain_x, domain_y, domain_z,
        pml_x, pml_y, pml_z,
        wall_top_y, wall_bot_y, wall_epsr, wall_sig,
        rx_start_x,
    )

    # A 文件：含目标（PCB 或 person）；B 文件：无目标参考
    target_lines = ""
    if cfg.has_pcb:
        target_lines += (
            f"#box: {pcb_x1:.3f} {pcb_bot_y:.3f} 0"
            f" {pcb_x2:.3f} {pcb_top_y:.3f} {domain_z:.3f} pec\n"
        )
    if cfg.has_person:
        target_lines += (
            f"#cylinder: {person_cx:.3f} {person_cy:.3f} 0"
            f" {person_cx:.3f} {person_cy:.3f} {domain_z:.3f} {person_r:.3f} person\n"
        )

    a_content = common + target_lines
    b_content = common          # 无目标参考

    meta = {
        "sample_id": sample_id,
        "scenario": cfg.scenario,
        # 墙
        "wall_thick": wall_thick,
        "wall_epsr": wall_epsr,
        "wall_sig": wall_sig,
        "wall_top_y": wall_top_y,
        "wall_bot_y": wall_bot_y,
        # PCB
        "has_pcb": cfg.has_pcb,
        "pcb_depth_behind_wall": (wall_bot_y - pcb_top_y) if cfg.has_pcb else None,
        "pcb_top_y": pcb_top_y,
        "pcb_bot_y": pcb_bot_y,
        "pcb_x1": pcb_x1,
        "pcb_x2": pcb_x2,
        "pcb_cx": ((pcb_x1 + pcb_x2) / 2.0) if cfg.has_pcb else None,
        # Person
        "has_person": cfg.has_person,
        "person_cx": person_cx,
        "person_cy": person_cy,
        "person_r": person_r,
        "person_depth_behind_wall": (wall_bot_y - person_cy) if cfg.has_person else None,
        # 域
        "domain_x": domain_x,
        "domain_y": domain_y,
        "rx_start_x": rx_start_x,
        "scan_center_x": scan_center_x,
    }

    return a_content, b_content, meta


def _build_common(
    cfg: PCBSceneConfig,
    sample_id: int,
    domain_x: float,
    domain_y: float,
    domain_z: float,
    pml_x: int,
    pml_y: int,
    pml_z: int,
    wall_top_y: float,
    wall_bot_y: float,
    wall_epsr: float,
    wall_sig: float,
    rx_start_x: float,
) -> str:
    """构建A/B文件共有部分（不含PCB目标行）"""

    lines = []
    lines.append(f"#title: ThroughWall_PCB_250MHz_{sample_id:04d}")
    lines.append(f"#domain: {domain_x:.3f} {domain_y:.3f} {domain_z:.3f}")
    lines.append(f"#dx_dy_dz: {cfg.grid:.3f} {cfg.grid:.3f} {cfg.grid:.3f}")
    lines.append(f"#time_window: {cfg.time_window:.12e}")
    lines.append(
        f"#pml_cells: {pml_x} {pml_y} {pml_z} {pml_x} {pml_y} {pml_z}"
    )
    lines.append("")

    # ── 材料 ──
    # air: 内置，但显式声明方便理解
    lines.append("#material: 1.000 0.000000e+00 1 0 air")
    lines.append(
        f"#material: {wall_epsr:.3f} {wall_sig:.6e} 1 0 wall"
    )
    if cfg.has_person:
        lines.append(
            f"#material: {cfg.person_epsr:.3f} {cfg.person_sig:.6e} 1 0 person"
        )
    lines.append("")

    # ── 几何：全域填充空气 ──
    lines.append(
        f"#box: 0 0 0 {domain_x:.3f} {domain_y:.3f} {domain_z:.3f} air"
    )

    # ── 墙体（水平板，全x跨越） ──
    lines.append(
        f"#box: 0 {wall_bot_y:.3f} 0"
        f" {domain_x:.3f} {wall_top_y:.3f} {domain_z:.3f} wall"
    )
    lines.append("")

    # ── 激励与接收 ──
    lines.append(
        f"#excitation_file: {cfg.wave_filename} linear extrapolate"
    )
    lines.append(
        f"#hertzian_dipole: z {cfg.tx_start_x:.3f} {cfg.tx_y:.3f} 0 {cfg.wave_id}"
    )
    lines.append(f"#rx: {rx_start_x:.3f} {cfg.tx_y:.3f} 0")
    lines.append(f"#src_steps: {cfg.step:.3f} 0 0")
    lines.append(f"#rx_steps: {cfg.step:.3f} 0 0")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="穿墙PCB检测训练集生成器")
    parser.add_argument("--scenario", type=str, default="air50",
                        choices=list(SCENARIO_PRESETS.keys()),
                        help="场景预设：air50 / air30 / banzitieqiang / zougou")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="生成样本数（默认 100）")
    args = parser.parse_args()

    cfg = PCBSceneConfig()
    cfg.apply_preset(args.scenario)
    cfg.num_samples = args.num_samples

    # ── 清理/创建输出目录 ──
    if os.path.exists(cfg.dataset_dir):
        shutil.rmtree(cfg.dataset_dir)
    os.makedirs(cfg.dataset_dir, exist_ok=True)

    # ── 波形预处理 ──
    prepare_clean_waveform(
        cfg.raw_wave_file,
        cfg.dataset_dir,
        cfg.wave_filename,
        cfg.sampling_rate,
        cfg.time_window,
        cfg.wave_id,
        cfg.gauss_sigma,
        cfg.lowpass_hz,
    )

    tag_bits = []
    if cfg.has_pcb:
        tag_bits.append(f"PCB @ {cfg.pcb_depth_range[0]*100:.0f}-{cfg.pcb_depth_range[1]*100:.0f}cm")
    if cfg.has_person:
        tag_bits.append(f"Person r={cfg.person_r_range[0]*100:.0f}-{cfg.person_r_range[1]*100:.0f}cm (gap {cfg.person_gap_from_wall_range[0]*100:.0f}-{cfg.person_gap_from_wall_range[1]*100:.0f}cm)")
    print(f"\n生成 {cfg.num_samples} 组 [{cfg.scenario}] 训练样本...")
    print(f"输出目录: {cfg.dataset_dir}")
    print(f"场景：空气背景 | 混凝土墙 | {' + '.join(tag_bits) or '仅墙体'} | 256道@250MHz\n")

    all_meta = []

    for i in range(1, cfg.num_samples + 1):
        rng = random.Random(cfg.seed_base + i)
        a_content, b_content, meta = generate_scene(cfg, i, rng)

        fname_a = os.path.join(cfg.dataset_dir, f"train_{i:04d}_A.in")
        fname_b = os.path.join(cfg.dataset_dir, f"train_{i:04d}_B.in")

        with open(fname_a, "w", encoding="utf-8") as f:
            f.write(a_content)
        with open(fname_b, "w", encoding="utf-8") as f:
            f.write(b_content)

        all_meta.append(meta)

        pcb_txt = (f"PCB距墙={meta['pcb_depth_behind_wall']*100:.0f}cm "
                   f"y=[{meta['pcb_bot_y']:.2f},{meta['pcb_top_y']:.2f}]m") if cfg.has_pcb else "无PCB"
        person_txt = (f" | 人距墙={meta['person_depth_behind_wall']*100:.0f}cm "
                      f"cx={meta['person_cx']:.2f}m r={meta['person_r']*100:.0f}cm") if cfg.has_person else ""
        print(
            f"  {i:04d}: 墙厚={meta['wall_thick']*100:.0f}cm "
            f"εr={meta['wall_epsr']:.1f} σ={meta['wall_sig']:.2e} | "
            f"{pcb_txt}{person_txt}"
        )

    # ── 保存元数据JSON（供后续mask生成使用）──
    meta_path = os.path.join(cfg.dataset_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)

    print(f"\n完成！元数据已保存: {meta_path}")
    print(
        f"\n运行仿真示例:\n"
        f"  cd {cfg.dataset_dir}\n"
        f"  python -m gprMax train_0001_A.in -n {cfg.traces} -gpu 0\n"
    )
    print(
        f"批量运行（参考脚本）:\n"
        f"  python 2_run_batch_optimized.py --dir {cfg.dataset_dir}"
    )


if __name__ == "__main__":
    main()
