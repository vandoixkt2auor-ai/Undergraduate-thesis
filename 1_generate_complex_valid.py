"""
优化版复杂场景生成脚本
- 使用公共工具模块
- 改进代码结构
- 添加类型注解
- 配置类管理参数
"""
import os
import random
import shutil
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from gpr_utils import (
    prepare_clean_waveform,
    snap_to_grid,
    cells,
    auto_pml,
    loguniform,
    correlated_profile
)


@dataclass
class SceneConfig:
    """场景生成配置"""
    # 输出
    dataset_type: str = "300_train"  # "train" 或 "valid"
    num_samples: int = 100
    fast_mode: bool = True

    # 波形
    raw_wave_file: str = os.path.join(os.path.dirname(__file__), "my_waves.txt")
    wave_filename: str = "tx_wave.txt"
    wave_id: str = "tx"
    sampling_rate: float = 3e9
    time_window: float = 170e-9
    center_freq: float = 250e6

    @property
    def dataset_dir(self) -> str:
        """根据类型返回数据集目录"""
        return f"sim_complex_{self.dataset_type}_data"

    # 扫描
    traces: int = 256
    step: float = 0.02
    grid: float = 0.01

    # 几何
    tx_start_x: float = 0.5
    rx_separation: float = 0.1
    tx_y: float = 1.55
    air_layer_y: float = 1.5
    domain_y: float = 2.0
    pml_target: int = 10

    # 管道 (PVC)
    pipe_depth_range: Tuple[float, float] = (0.6, 0.9)
    pipe_radius_range: Tuple[float, float] = (0.09, 0.11)
    pvc_epsr: float = 3.0
    pvc_sig: float = 1e-6

    @property
    def gauss_sigma(self) -> float:
        return 2.5 if self.fast_mode else 2.0

    @property
    def lowpass_hz(self) -> float:
        return 300e6 if self.fast_mode else 400e6

    @property
    def ground_rough_amp(self) -> float:
        return 0.02 if self.fast_mode else 0.03

    @property
    def seg_x(self) -> float:
        return 0.08 if self.fast_mode else 0.05

    @property
    def n_stones_range(self) -> Tuple[int, int]:
        return (40, 120) if self.fast_mode else (80, 280)

    @property
    def n_clay_range(self) -> Tuple[int, int]:
        return (10, 25) if self.fast_mode else (20, 60)

    @property
    def n_voids_range(self) -> Tuple[int, int]:
        return (5, 15) if self.fast_mode else (10, 45)


# 材料参数常量
SOIL_LAYERS = {
    'l1': {'epsr': (3.5, 7.0), 'sig': (1e-5, 5e-4), 'thick': (0.10, 0.25)},
    'l2': {'epsr': (4.5, 9.0), 'sig': (3e-5, 1e-3), 'depth': (0.25, 0.55)},
    'l3': {'epsr': (6.0, 12.0), 'sig': (1e-4, 3e-3)}
}

CLUTTER = {
    'stone': {'r': (0.03, 0.12), 'epsr': (4.0, 9.0), 'sig': (1e-5, 5e-4)},
    'clay': {'r': (0.04, 0.12), 'epsr': (15.0, 30.0), 'sig': (5e-3, 5e-2)},
    'void': {'r': (0.03, 0.08)},
    'metal': {'r': (0.02, 0.06), 'epsr': (1.0, 1.0), 'sig': (1e7, 1e7)},
    'root': {'r': (0.02, 0.08), 'epsr': (8.0, 20.0), 'sig': (1e-3, 1e-2)},
    'water': {'r': (0.03, 0.10), 'epsr': (70.0, 81.0), 'sig': (1e-3, 5e-3)}
}

TRENCH = {
    'enabled': True,
    'width': 0.8,
    'epsr': (4.5, 10.0),
    'sig': (5e-5, 2e-3)
}


def check_pipe_valid(pipe_y: float, pipe_r: float, air_layer_y: float) -> bool:
    """检查管道是否在有效范围内"""
    return (pipe_y + pipe_r < air_layer_y - 0.01) and (pipe_y - pipe_r > 0.01)


def build_materials(rng: random.Random, cfg: SceneConfig) -> str:
    """生成材料定义"""
    lines = []

    # 土壤分层
    l1_eps = rng.uniform(*SOIL_LAYERS['l1']['epsr'])
    l1_sig = loguniform(rng, *SOIL_LAYERS['l1']['sig'])
    l2_eps = rng.uniform(*SOIL_LAYERS['l2']['epsr'])
    l2_sig = loguniform(rng, *SOIL_LAYERS['l2']['sig'])
    l3_eps = rng.uniform(*SOIL_LAYERS['l3']['epsr'])
    l3_sig = loguniform(rng, *SOIL_LAYERS['l3']['sig'])

    # 杂质
    stone_eps = rng.uniform(*CLUTTER['stone']['epsr'])
    stone_sig = loguniform(rng, *CLUTTER['stone']['sig'])
    clay_eps = rng.uniform(*CLUTTER['clay']['epsr'])
    clay_sig = loguniform(rng, *CLUTTER['clay']['sig'])
    metal_eps = CLUTTER['metal']['epsr'][0]
    metal_sig = CLUTTER['metal']['sig'][0]
    root_eps = rng.uniform(*CLUTTER['root']['epsr'])
    root_sig = loguniform(rng, *CLUTTER['root']['sig'])
    water_eps = rng.uniform(*CLUTTER['water']['epsr'])
    water_sig = loguniform(rng, *CLUTTER['water']['sig'])

    # 沟槽
    trench_eps = rng.uniform(*TRENCH['epsr'])
    trench_sig = loguniform(rng, *TRENCH['sig'])

    lines.append("#material: 1.000 0.000000e+00 1 0 air")
    lines.append(f"#material: {l1_eps:.3f} {l1_sig:.6e} 1 0 soil_l1")
    lines.append(f"#material: {l2_eps:.3f} {l2_sig:.6e} 1 0 soil_l2")
    lines.append(f"#material: {l3_eps:.3f} {l3_sig:.6e} 1 0 soil_l3")
    lines.append(f"#material: {stone_eps:.3f} {stone_sig:.6e} 1 0 stone")
    lines.append(f"#material: {clay_eps:.3f} {clay_sig:.6e} 1 0 clay")
    lines.append(f"#material: {metal_eps:.3f} {metal_sig:.6e} 1 0 metal")
    lines.append(f"#material: {root_eps:.3f} {root_sig:.6e} 1 0 root")
    lines.append(f"#material: {water_eps:.3f} {water_sig:.6e} 1 0 water")
    lines.append(f"#material: {cfg.pvc_epsr:.3f} {cfg.pvc_sig:.6e} 1 0 pvc")
    lines.append(f"#material: {trench_eps:.3f} {trench_sig:.6e} 1 0 trench")

    return "\n".join(lines)


def build_layered_soil(
    rng: random.Random,
    cfg: SceneConfig,
    domain_x: float,
    domain_y: float,
    domain_z: float
) -> str:
    """生成分层土壤结构"""
    lines = []

    # x 分段
    x_edges = np.arange(0.0, domain_x + cfg.seg_x, cfg.seg_x)
    x_edges[-1] = domain_x

    # 粗糙地表
    g_rough = correlated_profile(rng, x_edges, cfg.ground_rough_amp, 0.25)
    y_ground = cfg.air_layer_y + g_rough
    y_ground = np.clip(y_ground, cfg.air_layer_y - 0.08, cfg.tx_y - 0.02)

    # 分层界面
    l1_thick = rng.uniform(*SOIL_LAYERS['l1']['thick'])
    l2_depth = rng.uniform(*SOIL_LAYERS['l2']['depth'])

    b1 = correlated_profile(rng, x_edges, 0.02, 0.35)
    b2 = correlated_profile(rng, x_edges, 0.03, 0.45)

    y_b1 = np.clip(y_ground - l1_thick + b1, 0.15, y_ground - 0.05)
    y_b2 = np.clip(y_ground - l2_depth + b2, 0.05, y_b1 - 0.05)

    # 分段 box
    for j in range(len(x_edges) - 1):
        x1, x2 = x_edges[j], x_edges[j + 1]
        yg, y1, y2 = float(y_ground[j]), float(y_b1[j]), float(y_b2[j])

        lines.append(f"#box: {x1:.3f} 0 0 {x2:.3f} {y2:.3f} {domain_z:.3f} soil_l3")
        lines.append(f"#box: {x1:.3f} {y2:.3f} 0 {x2:.3f} {y1:.3f} {domain_z:.3f} soil_l2")
        lines.append(f"#box: {x1:.3f} {y1:.3f} 0 {x2:.3f} {yg:.3f} {domain_z:.3f} soil_l1")
        lines.append(f"#box: {x1:.3f} {yg:.3f} 0 {x2:.3f} {domain_y:.3f} {domain_z:.3f} air")

    return "\n".join(lines)


def add_clutter(
    rng: random.Random,
    cfg: SceneConfig,
    domain_x: float,
    domain_z: float,
    y_max: float
) -> str:
    """添加杂质（石块、黏土、空洞、金属、根系、水袋）"""
    lines = []

    # 石块
    for _ in range(rng.randint(*cfg.n_stones_range)):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['stone']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} stone")

    # 黏土
    for _ in range(rng.randint(*cfg.n_clay_range)):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['clay']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} clay")

    # 空洞
    for _ in range(rng.randint(*cfg.n_voids_range)):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['void']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} air")

    # 金属碎片
    n_metal = rng.randint(3, 15) if cfg.fast_mode else rng.randint(8, 30)
    for _ in range(n_metal):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['metal']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} metal")

    # 根系/有机物
    n_root = rng.randint(5, 20) if cfg.fast_mode else rng.randint(10, 40)
    for _ in range(n_root):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['root']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} root")

    # 水袋
    n_water = rng.randint(2, 8) if cfg.fast_mode else rng.randint(5, 20)
    for _ in range(n_water):
        x = rng.uniform(0.20, domain_x - 0.20)
        y = rng.uniform(0.05, y_max)
        r = rng.uniform(*CLUTTER['water']['r'])
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {domain_z:.3f} {r:.3f} water")

    return "\n".join(lines)


def add_trench(
    pipe_x: float,
    pipe_y: float,
    domain_x: float,
    domain_z: float,
    air_layer_y: float
) -> str:
    """添加沟槽（可选）"""
    if not TRENCH['enabled']:
        return ""

    x1 = max(0.0, pipe_x - TRENCH['width'] / 2)
    x2 = min(domain_x, pipe_x + TRENCH['width'] / 2)
    y1 = max(0.0, pipe_y - 0.20)
    y2 = air_layer_y

    if x2 > x1 + 1e-6 and y2 > y1 + 1e-6:
        return f"#box: {x1:.3f} {y1:.3f} 0 {x2:.3f} {y2:.3f} {domain_z:.3f} trench"
    return ""


def generate_scene(cfg: SceneConfig, sample_id: int, rng: random.Random) -> Tuple[str, str, dict]:
    """生成单个场景的 A/B 文件内容"""
    scan_distance = (cfg.traces - 1) * cfg.step
    rx_start_x = cfg.tx_start_x + cfg.rx_separation
    domain_x = snap_to_grid(rx_start_x + scan_distance + 1.0, cfg.grid)
    domain_y = snap_to_grid(cfg.domain_y, cfg.grid)
    domain_z = snap_to_grid(cfg.grid, cfg.grid)

    nx, ny, nz = cells(domain_x, cfg.grid), cells(domain_y, cfg.grid), cells(domain_z, cfg.grid)
    pml_x, pml_y, pml_z = auto_pml(nx, cfg.pml_target), auto_pml(ny, cfg.pml_target), 0

    for _ in range(50):
        depth = rng.uniform(*cfg.pipe_depth_range)
        pipe_y = round(cfg.air_layer_y - depth, 3)
        pipe_r = rng.uniform(*cfg.pipe_radius_range)
        if check_pipe_valid(pipe_y, pipe_r, cfg.air_layer_y):
            break
    else:
        raise RuntimeError("管道参数采样失败")

    pipe_x = round(rx_start_x + scan_distance / 2, 3)

    materials = build_materials(rng, cfg)
    soil = build_layered_soil(rng, cfg, domain_x, domain_y, domain_z)
    trench = add_trench(pipe_x, pipe_y, domain_x, domain_z, cfg.air_layer_y)
    clutter = add_clutter(rng, cfg, domain_x, domain_z, cfg.air_layer_y - 0.10)

    header = f"""#title: ComplexPipe_250MHz_{sample_id}
#domain: {domain_x:.3f} {domain_y:.3f} {domain_z:.3f}
#dx_dy_dz: {cfg.grid:.3f} {cfg.grid:.3f} {cfg.grid:.3f}
#time_window: {cfg.time_window:.12e}
#pml_cells: {pml_x} {pml_y} {pml_z} {pml_x} {pml_y} {pml_z}

{materials}

{soil}

{trench}

{clutter}

#excitation_file: {cfg.wave_filename} linear extrapolate
#hertzian_dipole: z {cfg.tx_start_x:.3f} {cfg.tx_y:.3f} 0 {cfg.wave_id}
#rx: {rx_start_x:.3f} {cfg.tx_y:.3f} 0
#src_steps: {cfg.step:.3f} 0 0
#rx_steps: {cfg.step:.3f} 0 0
"""

    a_content = header + f"\n#cylinder: {pipe_x:.3f} {pipe_y:.3f} 0 {pipe_x:.3f} {pipe_y:.3f} {domain_z:.3f} {pipe_r:.3f} pvc\n"
    b_content = header

    metadata = {'depth': cfg.air_layer_y - pipe_y, 'radius': pipe_r}
    return a_content, b_content, metadata


def main():
    # 生成第300组训练集 (100 组)
    print("=" * 50)
    print("生成第300组训练集 (100 samples)")
    print("=" * 50)
    cfg = SceneConfig(dataset_type="300_train", num_samples=100)
    generate_dataset(cfg)


def generate_dataset(cfg: SceneConfig):
    """生成数据集"""
    if os.path.exists(cfg.dataset_dir):
        shutil.rmtree(cfg.dataset_dir)
    os.makedirs(cfg.dataset_dir, exist_ok=True)

    prepare_clean_waveform(
        cfg.raw_wave_file, cfg.dataset_dir, cfg.wave_filename,
        cfg.sampling_rate, cfg.time_window, cfg.wave_id,
        cfg.gauss_sigma, cfg.lowpass_hz
    )

    print(f"\n🚀 生成 {cfg.num_samples} 个场景 ({'快速' if cfg.fast_mode else '完整'}模式)")

    for i in range(1, cfg.num_samples + 1):
        rng = random.Random(10000 + i if cfg.dataset_type == "train" else 20000 + i)
        a_content, b_content, meta = generate_scene(cfg, i, rng)

        with open(os.path.join(cfg.dataset_dir, f"{cfg.dataset_type}_{i:04d}_A.in"), "w") as f:
            f.write(a_content)
        with open(os.path.join(cfg.dataset_dir, f"{cfg.dataset_type}_{i:04d}_B.in"), "w") as f:
            f.write(b_content)

        print(f"✅ {i:04d}: depth={meta['depth']:.2f}m, r={meta['radius']:.3f}m")

    print(f"\n✅ 完成！运行: cd {cfg.dataset_dir} && python -m gprMax {cfg.dataset_type}_0001_A.in -n {cfg.traces} -gpu 0")


if __name__ == "__main__":
    main()
