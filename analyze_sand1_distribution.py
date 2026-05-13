"""
分析sand1_256×256真实数据与模拟数据的统计差异
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
from scipy import stats
from openpyxl import load_workbook

# 配置
REAL_DATA_FILE = "raw_real_data/sand1_256x256.xlsx"
SIM_DATA_DIR = "diff256_aug_npy"
OUTPUT_DIR = "distribution_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_256_excel(xlsx_path):
    """加载256×256 Excel数据"""
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    data = []
    for row in ws.iter_rows(values_only=True):
        data.append(list(row))
    wb.close()
    return np.array(data, dtype=np.float32)

def remove_direct_wave(data_2d):
    """去直达波"""
    mean_trace = data_2d.mean(axis=1, keepdims=True)
    return data_2d - mean_trace

def remove_background_noise(data_2d):
    """背景去噪"""
    data_uint8 = (data_2d * 255).astype(np.uint8)
    background = cv2.medianBlur(data_uint8, 31).astype(np.float32) / 255.0
    diff = data_2d - background
    diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-10)
    return diff_norm.astype(np.float32)

def preprocess_real_data(data_raw):
    """完整预处理流程"""
    # 去直达波
    data_no_direct = remove_direct_wave(data_raw)
    # 背景去噪
    data_denoised = remove_background_noise(data_no_direct)
    # 归一化
    data_norm = (data_denoised - data_denoised.min()) / (data_denoised.max() - data_denoised.min() + 1e-10)
    # 平滑
    data_smooth = gaussian_filter(data_norm, sigma=0.5)
    return data_smooth.astype(np.float32)

def extract_hilbert_features(data_2d):
    """提取Hilbert特征"""
    analytic = hilbert(data_2d, axis=0)
    envelope = np.abs(analytic)
    envelope_norm = (envelope - envelope.min()) / (envelope.max() - envelope.min() + 1e-10)
    phase = np.angle(analytic)
    phase_norm = (phase - phase.min()) / (phase.max() - phase.min() + 1e-10)
    return envelope_norm.astype(np.float32), phase_norm.astype(np.float32)

def compute_statistics(data, name):
    """计算统计特征"""
    stats_dict = {
        'name': name,
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'min': float(np.min(data)),
        'max': float(np.max(data)),
        'median': float(np.median(data)),
        'q25': float(np.percentile(data, 25)),
        'q75': float(np.percentile(data, 75)),
        'skewness': float(stats.skew(data.flatten())),
        'kurtosis': float(stats.kurtosis(data.flatten())),
    }
    return stats_dict

print("分析sand1_256×256数据与模拟数据的统计差异\n")

# 1. 加载模拟数据样本
sim_files = sorted([f for f in os.listdir(SIM_DATA_DIR) if f.endswith('.npy')])[:20]
sim_data_list = []
for f in sim_files:
    data = np.load(os.path.join(SIM_DATA_DIR, f))
    sim_data_list.append(data)

sim_data_stack = np.stack(sim_data_list, axis=0)
print(f"已加载 {len(sim_data_list)} 个模拟数据样本")

# 2. 加载真实数据（sand1_256×256.xlsx）
print(f"加载真实数据: {REAL_DATA_FILE}")
real_data_raw = load_256_excel(REAL_DATA_FILE)
real_data_processed = preprocess_real_data(real_data_raw)
print(f"真实数据形状: {real_data_processed.shape}\n")

# 3. 统计分析对比
print("="*60)
print("原始差分图像统计对比")
print("="*60)

sim_stats = compute_statistics(sim_data_stack, "Simulated")
real_stats = compute_statistics(real_data_processed, "Real (sand1)")

for key in ['mean', 'std', 'min', 'max', 'median', 'skewness', 'kurtosis']:
    print(f"{key:12s}: Sim={sim_stats[key]:8.4f}  Real={real_stats[key]:8.4f}  Diff={abs(sim_stats[key]-real_stats[key]):8.4f}")

# 4. Hilbert包络特征统计
print("\n" + "="*60)
print("Hilbert包络特征统计对比")
print("="*60)

sim_envelopes = []
for data in sim_data_list:
    env, _ = extract_hilbert_features(data)
    sim_envelopes.append(env)

real_env, real_phase = extract_hilbert_features(real_data_processed)

sim_env_stats = compute_statistics(np.stack(sim_envelopes), "Simulated Envelope")
real_env_stats = compute_statistics(real_env, "Real Envelope")

for key in ['mean', 'std', 'skewness', 'kurtosis']:
    print(f"{key:12s}: Sim={sim_env_stats[key]:8.4f}  Real={real_env_stats[key]:8.4f}  Diff={abs(sim_env_stats[key]-real_env_stats[key]):8.4f}")

# 5. 可视化对比
print("\n生成可视化对比图...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 5.1 像素值分布直方图
axes[0, 0].hist(sim_data_stack.flatten(), bins=100, alpha=0.6, label='Simulated', density=True, color='blue')
axes[0, 0].hist(real_data_processed.flatten(), bins=100, alpha=0.6, label='Real (sand1)', density=True, color='red')
axes[0, 0].set_xlabel('Pixel Value')
axes[0, 0].set_ylabel('Density')
axes[0, 0].set_title('Pixel Value Distribution Comparison')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# 5.2 箱线图对比
box_data = [sim_data_stack.flatten(), real_data_processed.flatten()]
axes[0, 1].boxplot(box_data, labels=['Simulated', 'Real (sand1)'])
axes[0, 1].set_ylabel('Pixel Value')
axes[0, 1].set_title('Pixel Value Box Plot Comparison')
axes[0, 1].grid(alpha=0.3)

# 5.3 累积分布函数
sim_sorted = np.sort(sim_data_stack.flatten())
real_sorted = np.sort(real_data_processed.flatten())
sim_cdf = np.arange(1, len(sim_sorted)+1) / len(sim_sorted)
real_cdf = np.arange(1, len(real_sorted)+1) / len(real_sorted)
axes[0, 2].plot(sim_sorted, sim_cdf, label='Simulated', alpha=0.7, linewidth=2)
axes[0, 2].plot(real_sorted, real_cdf, label='Real (sand1)', alpha=0.7, linewidth=2)
axes[0, 2].set_xlabel('Pixel Value')
axes[0, 2].set_ylabel('Cumulative Probability')
axes[0, 2].set_title('Cumulative Distribution Function')
axes[0, 2].legend()
axes[0, 2].grid(alpha=0.3)

# 5.4 Hilbert包络分布直方图
sim_env_flat = np.concatenate([e.flatten() for e in sim_envelopes])
axes[1, 0].hist(sim_env_flat, bins=100, alpha=0.6, label='Simulated', density=True, color='blue')
axes[1, 0].hist(real_env.flatten(), bins=100, alpha=0.6, label='Real (sand1)', density=True, color='red')
axes[1, 0].set_xlabel('Envelope Value')
axes[1, 0].set_ylabel('Density')
axes[1, 0].set_title('Hilbert Envelope Distribution')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# 5.5 模拟数据样本
axes[1, 1].imshow(sim_data_list[0], cmap='gray', aspect='auto')
axes[1, 1].set_title('Simulated Data Sample')
axes[1, 1].axis('off')

# 5.6 真实数据样本
axes[1, 2].imshow(real_data_processed, cmap='gray', aspect='auto')
axes[1, 2].set_title('Real Data (sand1_256×256)')
axes[1, 2].axis('off')

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, 'sand1_distribution_comparison.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ 可视化对比图已保存: {output_path}")

# 6. 保存统计结果
import json
results = {
    'simulated': sim_stats,
    'real_sand1': real_stats,
    'simulated_envelope': sim_env_stats,
    'real_sand1_envelope': real_env_stats,
}

json_path = os.path.join(OUTPUT_DIR, 'sand1_statistics_comparison.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"✅ 统计结果已保存: {json_path}")
print(f"\n分析完成！结果保存在 {OUTPUT_DIR}/ 目录")
