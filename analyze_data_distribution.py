"""
Analyze statistical differences between real and simulated data
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
from scipy import stats

# 配置
REAL_DATA_DIR = "real_data"
SIM_DATA_DIR = "diff256_aug_npy"
OUTPUT_DIR = "distribution_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_real_data(txt_path, target_size=256):
    """加载真实数据 - 与训练脚本一致的预处理"""
    data = np.loadtxt(txt_path)
    n = len(data)
    n_samples = n // 256
    if n_samples * 256 > n:
        n_samples -= 1

    data_2d = data[:n_samples*256].reshape(n_samples, 256).T
    data_norm = (data_2d - data_2d.min()) / (data_2d.max() - data_2d.min() + 1e-10)
    data_resized = cv2.resize(data_norm, (target_size, target_size),
                              interpolation=cv2.INTER_CUBIC)
    data_smooth = gaussian_filter(data_resized, sigma=0.5)
    return data_smooth.astype(np.float32)

def remove_background(data_2d):
    """背景去除"""
    data_uint8 = (data_2d * 255).astype(np.uint8)
    kernel_size = 31
    background = cv2.medianBlur(data_uint8, kernel_size).astype(np.float32) / 255.0
    diff = data_2d - background
    diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-10)
    return diff_norm.astype(np.float32)

def extract_hilbert_features(data_2d):
    """提取Hilbert特征"""
    analytic = hilbert(data_2d, axis=0)
    envelope = np.abs(analytic)
    envelope_norm = (envelope - envelope.min()) / (envelope.max() - envelope.min() + 1e-10)
    phase = np.angle(analytic)
    phase_norm = (phase - phase.min()) / (phase.max() - phase.min() + 1e-10)
    return envelope_norm.astype(np.float32), phase_norm.astype(np.float32)

def compute_statistics(data, name):
    """计算数据的统计特征"""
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

print("Analyzing statistical differences between real and simulated data\n")

# 1. Load simulated data samples
sim_files = sorted([f for f in os.listdir(SIM_DATA_DIR) if f.endswith('.npy')])[:10]
sim_data_list = []
for f in sim_files:
    data = np.load(os.path.join(SIM_DATA_DIR, f))
    sim_data_list.append(data)

sim_data_stack = np.stack(sim_data_list, axis=0)
print(f"Loaded {len(sim_data_list)} simulated data samples")

# 2. Load real data samples
real_files = [f for f in os.listdir(REAL_DATA_DIR) if f.endswith('.txt')]
real_data_list = []
for f in real_files:
    data = load_real_data(os.path.join(REAL_DATA_DIR, f))
    data_diff = remove_background(data)
    real_data_list.append(data_diff)

real_data_stack = np.stack(real_data_list, axis=0)
print(f"Loaded {len(real_data_list)} real data samples\n")

# 3. Compute statistics
print("="*60)
print("Original Difference Image Statistics Comparison")
print("="*60)

sim_stats = compute_statistics(sim_data_stack, "Simulated")
real_stats = compute_statistics(real_data_stack, "Real")

for key in ['mean', 'std', 'min', 'max', 'median', 'skewness', 'kurtosis']:
    print(f"{key:12s}: Sim={sim_stats[key]:8.4f}  Real={real_stats[key]:8.4f}  Diff={abs(sim_stats[key]-real_stats[key]):8.4f}")

# 4. Hilbert envelope statistics
print("\n" + "="*60)
print("Hilbert Envelope Feature Statistics Comparison")
print("="*60)

sim_envelopes = []
real_envelopes = []

for data in sim_data_list:
    env, _ = extract_hilbert_features(data)
    sim_envelopes.append(env)

for data in real_data_list:
    env, _ = extract_hilbert_features(data)
    real_envelopes.append(env)

sim_env_stats = compute_statistics(np.stack(sim_envelopes), "Simulated Envelope")
real_env_stats = compute_statistics(np.stack(real_envelopes), "Real Envelope")

for key in ['mean', 'std', 'skewness', 'kurtosis']:
    print(f"{key:12s}: Sim={sim_env_stats[key]:8.4f}  Real={real_env_stats[key]:8.4f}  Diff={abs(sim_env_stats[key]-real_env_stats[key]):8.4f}")

# 5. Visualization comparison
print("\nGenerating visualization comparison...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 5.1 Histogram comparison - original data
axes[0, 0].hist(sim_data_stack.flatten(), bins=100, alpha=0.6, label='Simulated', density=True, color='blue')
axes[0, 0].hist(real_data_stack.flatten(), bins=100, alpha=0.6, label='Real', density=True, color='red')
axes[0, 0].set_xlabel('Pixel Value')
axes[0, 0].set_ylabel('Density')
axes[0, 0].set_title('Pixel Value Distribution Comparison')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# 5.2 Box plot comparison - original data
box_data = [sim_data_stack.flatten(), real_data_stack.flatten()]
axes[0, 1].boxplot(box_data, labels=['Simulated', 'Real'])
axes[0, 1].set_ylabel('Pixel Value')
axes[0, 1].set_title('Pixel Value Box Plot Comparison')
axes[0, 1].grid(alpha=0.3)

# 5.3 Cumulative distribution function comparison
sim_sorted = np.sort(sim_data_stack.flatten())
real_sorted = np.sort(real_data_stack.flatten())
sim_cdf = np.arange(1, len(sim_sorted)+1) / len(sim_sorted)
real_cdf = np.arange(1, len(real_sorted)+1) / len(real_sorted)
axes[0, 2].plot(sim_sorted, sim_cdf, label='Simulated', alpha=0.7, linewidth=2)
axes[0, 2].plot(real_sorted, real_cdf, label='Real', alpha=0.7, linewidth=2)
axes[0, 2].set_xlabel('Pixel Value')
axes[0, 2].set_ylabel('Cumulative Probability')
axes[0, 2].set_title('Cumulative Distribution Function Comparison')
axes[0, 2].legend()
axes[0, 2].grid(alpha=0.3)

# 5.4 Hilbert envelope histogram comparison
sim_env_flat = np.concatenate([e.flatten() for e in sim_envelopes])
real_env_flat = np.concatenate([e.flatten() for e in real_envelopes])
axes[1, 0].hist(sim_env_flat, bins=100, alpha=0.6, label='Simulated', density=True, color='blue')
axes[1, 0].hist(real_env_flat, bins=100, alpha=0.6, label='Real', density=True, color='red')
axes[1, 0].set_xlabel('Envelope Value')
axes[1, 0].set_ylabel('Density')
axes[1, 0].set_title('Hilbert Envelope Distribution Comparison')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# 5.5 Sample visualization comparison
axes[1, 1].imshow(sim_data_list[0], cmap='gray', aspect='auto')
axes[1, 1].set_title('Simulated Data Sample')
axes[1, 1].axis('off')

axes[1, 2].imshow(real_data_list[0], cmap='gray', aspect='auto')
axes[1, 2].set_title('Real Data Sample')
axes[1, 2].axis('off')

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, 'distribution_comparison.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"✅ Visualization comparison saved: {output_path}")

# 6. Save statistics results
import json
results = {
    'simulated': sim_stats,
    'real': real_stats,
    'simulated_envelope': sim_env_stats,
    'real_envelope': real_env_stats,
}

json_path = os.path.join(OUTPUT_DIR, 'statistics_comparison.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"✅ Statistics results saved: {json_path}")
print(f"\nAnalysis complete! Results saved in {OUTPUT_DIR}/ directory")



