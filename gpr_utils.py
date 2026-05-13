"""
GPR 项目公共工具函数
包含：波形处理、网格计算、数据处理、随机工具
"""
import os
import re
import numpy as np
from typing import Tuple, Optional
from scipy.ndimage import gaussian_filter1d

try:
    from scipy.signal import butter, filtfilt
    HAS_SIGNAL = True
except ImportError:
    HAS_SIGNAL = False


# ==================== 波形处理 ====================

def load_raw_int_wave(path: str) -> np.ndarray:
    """
    从文本文件读取整数波形序列（正则提取所有整数）

    Args:
        path: 波形文件路径

    Returns:
        整数数组（转为 float）
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到波形文件：{path}")

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    nums = re.findall(r"-?\d+", txt)
    if len(nums) < 20:
        raise ValueError(f"波形文件 {path} 提取到的整数太少（<20），请检查文件内容")

    return np.array([int(x) for x in nums], dtype=float)


def lowpass_filter(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    """
    Butterworth 低通滤波

    Args:
        x: 输入信号
        fs: 采样率 (Hz)
        cutoff: 截止频率 (Hz)
        order: 滤波器阶数

    Returns:
        滤波后的信号
    """
    if not HAS_SIGNAL:
        return x

    nyq = 0.5 * fs
    wn = min(0.99, cutoff / nyq)
    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, x)


def prepare_clean_waveform(
    raw_wave_file: str,
    out_dir: str,
    out_name: str,
    fs: float,
    time_window_s: float,
    wave_id: str,
    gauss_sigma: float = 2.0,
    lowpass_hz: Optional[float] = None,
    lowpass_order: int = 4,
    baseline: float = 128.0
) -> None:
    """
    波形预处理：读取 -> 去基线 -> 平滑 -> 低通 -> 裁剪 -> 保存

    Args:
        raw_wave_file: 原始整数波形文件路径
        out_dir: 输出目录
        out_name: 输出文件名
        fs: 采样率 (Hz)
        time_window_s: 时间窗 (秒)
        wave_id: 波形 ID（表头列名）
        gauss_sigma: 高斯平滑强度
        lowpass_hz: 低通截止频率（None 则跳过）
        lowpass_order: 低通滤波器阶数
        baseline: 基线值
    """
    raw = load_raw_int_wave(raw_wave_file)

    dt = 1.0 / fs
    times = np.arange(len(raw)) * dt

    # 去基线
    raw[:5] = baseline
    amp = raw - baseline

    # 平滑
    amp = gaussian_filter1d(amp, sigma=gauss_sigma)

    # 低通滤波
    if lowpass_hz is not None:
        amp = lowpass_filter(amp, fs=fs, cutoff=lowpass_hz, order=lowpass_order)

    # 裁剪到时间窗
    mask = times <= time_window_s
    times2 = times[mask]
    amp2 = amp[mask]

    if len(times2) < 2:
        raise ValueError("裁剪后波形点数太少：TIME_WINDOW 太短或采样率不对")

    # 保证最后一点精确等于 time_window 且幅值=0
    if times2[-1] < time_window_s - 1e-15:
        times2 = np.append(times2, time_window_s)
        amp2 = np.append(amp2, 0.0)
    else:
        times2[-1] = time_window_s
        amp2[-1] = 0.0

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"time {wave_id}\n")
        for t, a in zip(times2, amp2):
            f.write(f"{t:.12e} {a:.6f}\n")

    print(f"✅ 波形已保存: {out_path} (点数={len(times2)}, tmax={times2[-1]*1e9:.1f}ns)")


# ==================== 网格工具 ====================

def snap_to_grid(val_m: float, dx_m: float) -> float:
    """对齐到网格整数倍"""
    return round(val_m / dx_m) * dx_m


def cells(val_m: float, dx_m: float) -> int:
    """计算网格 cell 数"""
    return int(round(val_m / dx_m))


def auto_pml(n: int, target: int) -> int:
    """
    自动计算 PML 厚度（单侧 cell 数）
    规则：至少留 4 个 cell 的核心区域
    """
    if n <= 8:
        return 0
    max_side = (n - 4) // 2
    return max(0, min(target, max_side))


# ==================== 数据处理 ====================

def decimate_to_size(x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    等间隔下采样到目标尺寸

    Args:
        x: 输入数组 (H, W)
        target_h: 目标高度
        target_w: 目标宽度

    Returns:
        下采样后的数组 (target_h, target_w)
    """
    h, w = x.shape
    idx_h = np.linspace(0, h - 1, target_h).round().astype(np.int32)
    idx_w = np.linspace(0, w - 1, target_w).round().astype(np.int32)
    return x[idx_h, :][:, idx_w]


def normalize_minmax(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """灰度归一化到 [0, 1]"""
    mn, mx = float(x.min()), float(x.max())
    return (x - mn) / (mx - mn + eps)


# ==================== 随机工具 ====================

def loguniform(rng, lo: float, hi: float) -> float:
    """对数均匀分布采样"""
    return 10 ** rng.uniform(np.log10(lo), np.log10(hi))


def correlated_profile(
    rng, x: np.ndarray, amp: float, corr_m: float, dx: Optional[float] = None
) -> np.ndarray:
    """
    生成相关噪声轮廓

    Args:
        rng: 随机数生成器
        x: x 坐标数组
        amp: 振幅
        corr_m: 相关长度 (米)
        dx: 网格间距（None 则自动计算）

    Returns:
        相关噪声数组
    """
    n = len(x)
    noise = np.array([rng.uniform(-1, 1) for _ in range(n)], dtype=float)

    if dx is None:
        dx = float(np.mean(np.diff(x))) if n > 1 else 0.05

    sigma = max(1.0, corr_m / max(dx, 1e-6))
    prof = gaussian_filter1d(noise, sigma=sigma, mode="nearest")
    prof = prof / (np.max(np.abs(prof)) + 1e-9)
    return amp * prof
