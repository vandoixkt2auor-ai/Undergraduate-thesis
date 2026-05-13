"""
从256×256 Excel文件预测：预处理 + 模型预测 + 可视化
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import cv2
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
from models import build_model

# 配置
DATA_FILE = "raw_real_data/sand1_256x256.xlsx"
MODEL_DIR = "ablation_results"
OUTPUT_DIR = "final_predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIGS = [
    {"name": "UNet_1ch", "model_type": "unet", "in_channels": 1},
    {"name": "UNet_3ch", "model_type": "unet", "in_channels": 3},
    {"name": "AttUNet_1ch", "model_type": "attention_unet", "in_channels": 1},
    {"name": "AttUNet_3ch", "model_type": "attention_unet", "in_channels": 3},
]

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============ 数据加载 ============
def load_256_excel(xlsx_path):
    """加载256×256 Excel文件"""
    df = pd.read_excel(xlsx_path, header=None)
    return df.values.astype(np.float32)

# ============ 预处理 ============
def crop_top_reflection(data_2d, crop_rows=40):
    """裁掉顶部强反射区 - 置为0"""
    data_copy = data_2d.copy()
    data_copy[:crop_rows, :] = 0
    return data_copy

def remove_direct_wave(data_2d):
    """去直达波 - 减去平均道"""
    mean_trace = data_2d.mean(axis=1, keepdims=True)
    return data_2d - mean_trace

def remove_background_noise(data_2d, kernel_size=31):
    """背景去噪 - median blur"""
    data_norm = (data_2d - data_2d.min()) / (data_2d.max() - data_2d.min() + 1e-10)
    data_uint8 = (data_norm * 255).astype(np.uint8)
    background = cv2.medianBlur(data_uint8, kernel_size).astype(np.float32) / 255.0
    return data_norm - background

def preprocess(data_raw, crop_rows=40):
    """完整预处理"""
    data_cropped = crop_top_reflection(data_raw, crop_rows)
    data_no_direct = remove_direct_wave(data_cropped)
    data_denoised = remove_background_noise(data_no_direct)
    data_norm = (data_denoised - data_denoised.min()) / (data_denoised.max() - data_denoised.min() + 1e-10)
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

def remove_horizontal_artifacts(pred_mask, top_ratio=0.4, aspect_ratio_thresh=3.0):
    """删除顶部水平长条连通域

    Args:
        pred_mask: 二值预测掩码 (H, W)
        top_ratio: 顶部区域比例（0-1）
        aspect_ratio_thresh: 宽高比阈值，超过此值视为水平长条

    Returns:
        cleaned_mask: 清理后的掩码
    """
    pred_uint8 = (pred_mask * 255).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_uint8, connectivity=8)

    cleaned_mask = np.zeros_like(pred_mask)
    h, w = pred_mask.shape
    top_boundary = int(h * top_ratio)

    for i in range(1, num_labels):  # 跳过背景（label=0）
        x, y, width, height, area = stats[i]

        # 计算宽高比
        aspect_ratio = width / (height + 1e-6)

        # 判断是否为顶部水平长条
        is_top = y < top_boundary
        is_horizontal = aspect_ratio > aspect_ratio_thresh

        # 保留非顶部或非水平长条的连通域
        if not (is_top and is_horizontal):
            cleaned_mask[labels == i] = 1

    return cleaned_mask.astype(np.float32)

# ============ 改进方法 ============
def ensemble_predictions(prob_maps, weights=None):
    """模型集成：加权融合多个概率图

    Args:
        prob_maps: 概率图列表 [(H, W), ...]
        weights: 权重列表，默认为均等权重

    Returns:
        ensemble_prob: 集成后的概率图
    """
    if weights is None:
        weights = [1.0 / len(prob_maps)] * len(prob_maps)

    ensemble_prob = np.zeros_like(prob_maps[0])
    for prob, w in zip(prob_maps, weights):
        ensemble_prob += prob * w

    return ensemble_prob

def adaptive_threshold_otsu(prob_map):
    """自适应阈值：使用Otsu方法

    Args:
        prob_map: 概率图 (H, W)

    Returns:
        binary_mask: 二值掩码
    """
    prob_uint8 = (prob_map * 255).astype(np.uint8)
    _, binary_mask = cv2.threshold(prob_uint8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_mask.astype(np.float32)

def enhance_confidence(prob_map, high_conf_thresh=0.3, kernel_size=3):
    """置信度增强：对高置信度区域进行形态学膨胀

    Args:
        prob_map: 概率图 (H, W)
        high_conf_thresh: 高置信度阈值
        kernel_size: 膨胀核大小

    Returns:
        enhanced_prob: 增强后的概率图
    """
    # 提取高置信度区域
    high_conf_mask = (prob_map > high_conf_thresh).astype(np.uint8)

    # 形态学膨胀
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated_mask = cv2.dilate(high_conf_mask, kernel, iterations=1)

    # 增强：在膨胀区域内提升概率值
    enhanced_prob = prob_map.copy()
    enhanced_prob[dilated_mask > 0] = np.maximum(enhanced_prob[dilated_mask > 0], high_conf_thresh)

    return enhanced_prob

# ============ 主程序 ============
print(f"Loading: {DATA_FILE}")
data_raw = load_256_excel(DATA_FILE)
print(f"Raw data shape: {data_raw.shape}\n")

# 预处理
print("Preprocessing...")
data_preprocessed = preprocess(data_raw)
print("Done\n")

# 模型预测
print("="*60)
print("Model Predictions")
print("="*60)

predictions = {}
metrics = {}

for config in CONFIGS:
    model_path = os.path.join(MODEL_DIR, config['name'], 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"⚠️  {config['name']}: Model not found")
        continue

    model = build_model(config['model_type'], in_ch=config['in_channels'],
                      out_ch=1, base=32).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    if config['in_channels'] == 1:
        input_data = data_preprocessed[np.newaxis, :, :]
    else:
        envelope, phase = extract_hilbert_features(data_preprocessed)
        input_data = np.stack([data_preprocessed, envelope, phase], axis=0)

    input_tensor = torch.from_numpy(input_data).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output)[0, 0].cpu().numpy()
        pred_raw = (prob > 0.1).astype(np.float32)
        pred = remove_horizontal_artifacts(pred_raw)

    predictions[config['name']] = {'prob': prob, 'pred': pred, 'pred_raw': pred_raw}

    detected = int(pred.sum())
    ratio = detected / pred.size * 100
    mean_conf = float(prob.mean())
    max_conf = float(prob.max())

    metrics[config['name']] = {
        'detected': detected,
        'ratio': ratio,
        'mean_conf': mean_conf,
        'max_conf': max_conf
    }

    print(f"{config['name']:15s}: {detected:4d}px ({ratio:5.2f}%), conf={mean_conf:.4f}/{max_conf:.4f}")

# ============ 改进方法应用 ============
print("\n" + "="*60)
print("Applying Improvements")
print("="*60)

# 方案1：模型集成（加权融合）
if len(predictions) >= 2:
    prob_maps = [pred['prob'] for pred in predictions.values()]
    ensemble_prob = ensemble_predictions(prob_maps)

    # 方案2：自适应阈值（Otsu）
    ensemble_pred_otsu = adaptive_threshold_otsu(ensemble_prob)
    ensemble_pred_otsu_clean = remove_horizontal_artifacts(ensemble_pred_otsu)

    # 方案3：置信度增强 + 自适应阈值
    enhanced_prob = enhance_confidence(ensemble_prob, high_conf_thresh=0.3, kernel_size=3)
    ensemble_pred_enhanced = adaptive_threshold_otsu(enhanced_prob)
    ensemble_pred_enhanced_clean = remove_horizontal_artifacts(ensemble_pred_enhanced)

    # 计算改进后的指标
    detected_otsu = int(ensemble_pred_otsu_clean.sum())
    ratio_otsu = detected_otsu / ensemble_pred_otsu_clean.size * 100
    mean_conf_ensemble = float(ensemble_prob.mean())
    max_conf_ensemble = float(ensemble_prob.max())

    detected_enhanced = int(ensemble_pred_enhanced_clean.sum())
    ratio_enhanced = detected_enhanced / ensemble_pred_enhanced_clean.size * 100
    mean_conf_enhanced = float(enhanced_prob.mean())
    max_conf_enhanced = float(enhanced_prob.max())

    print(f"{'Ensemble':15s}: {detected_otsu:4d}px ({ratio_otsu:5.2f}%), conf={mean_conf_ensemble:.4f}/{max_conf_ensemble:.4f}")
    print(f"{'Enhanced':15s}: {detected_enhanced:4d}px ({ratio_enhanced:5.2f}%), conf={mean_conf_enhanced:.4f}/{max_conf_enhanced:.4f}")

    # 保存改进结果
    predictions['Ensemble'] = {
        'prob': ensemble_prob,
        'pred': ensemble_pred_otsu_clean,
        'pred_raw': ensemble_pred_otsu
    }
    predictions['Enhanced'] = {
        'prob': enhanced_prob,
        'pred': ensemble_pred_enhanced_clean,
        'pred_raw': ensemble_pred_enhanced
    }
    metrics['Ensemble'] = {
        'detected': detected_otsu,
        'ratio': ratio_otsu,
        'mean_conf': mean_conf_ensemble,
        'max_conf': max_conf_ensemble
    }
    metrics['Enhanced'] = {
        'detected': detected_enhanced,
        'ratio': ratio_enhanced,
        'mean_conf': mean_conf_enhanced,
        'max_conf': max_conf_enhanced
    }
else:
    print("⚠️  需要至少2个模型才能进行集成")

# ============ 可视化 ============
print("\n" + "="*60)
print("Generating Visualizations")
print("="*60)

# 1. 预处理步骤可视化
fig1, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

data_cropped = crop_top_reflection(data_raw, crop_rows=40)
data_no_direct = remove_direct_wave(data_cropped)
data_denoised = remove_background_noise(data_no_direct)

axes[0].imshow(data_raw, cmap='gray', aspect='auto')
axes[0].set_title('1. Raw Data (256×256)')
axes[0].axis('off')

axes[1].imshow(data_cropped, cmap='gray', aspect='auto')
axes[1].set_title('2. Top Reflection Masked (top 40 rows = 0)')
axes[1].axis('off')

axes[2].imshow(data_no_direct, cmap='gray', aspect='auto')
axes[2].set_title('3. Remove Direct Wave')
axes[2].axis('off')

axes[3].imshow(data_denoised, cmap='gray', aspect='auto')
axes[3].set_title('4. Background Denoising')
axes[3].axis('off')

axes[4].imshow(data_preprocessed, cmap='gray', aspect='auto')
axes[4].set_title('5. Final Preprocessed (256×256)')
axes[4].axis('off')

axes[5].axis('off')

plt.suptitle('Preprocessing Pipeline', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'preprocessing_steps.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: preprocessing_steps.png")

# 2. 模型预测可视化
fig2, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for idx, config in enumerate(CONFIGS):
    if config['name'] not in predictions:
        continue

    pred_data = predictions[config['name']]
    metric_data = metrics[config['name']]

    # 叠加显示：预处理图像 + 预测掩码
    axes[idx].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[idx].imshow(pred_data['pred'], cmap='Reds', alpha=0.4, aspect='auto')

    title = f"{config['name']}\n"
    title += f"Detected: {metric_data['detected']}px ({metric_data['ratio']:.2f}%)\n"
    title += f"Confidence: {metric_data['mean_conf']:.3f} / {metric_data['max_conf']:.3f}"
    axes[idx].set_title(title, fontsize=10)
    axes[idx].axis('off')

plt.suptitle('Model Predictions on Real Data', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: model_predictions.png")

# 2.5. 后处理对比可视化
fig2_5, axes = plt.subplots(len(CONFIGS), 2, figsize=(12, 3*len(CONFIGS)))
if len(CONFIGS) == 1:
    axes = axes.reshape(1, -1)

for idx, config in enumerate(CONFIGS):
    if config['name'] not in predictions:
        continue

    pred_data = predictions[config['name']]

    # 左：后处理前
    axes[idx, 0].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[idx, 0].imshow(pred_data['pred_raw'], cmap='Reds', alpha=0.4, aspect='auto')
    axes[idx, 0].set_title(f"{config['name']} - Before Post-processing", fontsize=10)
    axes[idx, 0].axis('off')

    # 右：后处理后
    axes[idx, 1].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[idx, 1].imshow(pred_data['pred'], cmap='Reds', alpha=0.4, aspect='auto')
    removed = int(pred_data['pred_raw'].sum() - pred_data['pred'].sum())
    axes[idx, 1].set_title(f"{config['name']} - After (removed {removed}px)", fontsize=10)
    axes[idx, 1].axis('off')

plt.suptitle('Post-processing: Remove Horizontal Artifacts', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'postprocessing_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: postprocessing_comparison.png")

# 2.6. 改进方法对比可视化
if 'Ensemble' in predictions and 'Enhanced' in predictions:
    fig2_6, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 找出最佳单模型（根据mean_conf）
    best_model_name = max(
        [name for name in metrics.keys() if name not in ['Ensemble', 'Enhanced']],
        key=lambda x: metrics[x]['mean_conf']
    )

    # 第一行：概率图对比
    axes[0, 0].imshow(predictions[best_model_name]['prob'], cmap='hot', aspect='auto', vmin=0, vmax=1)
    axes[0, 0].set_title(f'{best_model_name}\nProb Map (conf={metrics[best_model_name]["mean_conf"]:.3f})', fontsize=10)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(predictions['Ensemble']['prob'], cmap='hot', aspect='auto', vmin=0, vmax=1)
    axes[0, 1].set_title(f'Ensemble (4 models)\nProb Map (conf={metrics["Ensemble"]["mean_conf"]:.3f})', fontsize=10)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(predictions['Enhanced']['prob'], cmap='hot', aspect='auto', vmin=0, vmax=1)
    axes[0, 2].set_title(f'Enhanced (Ensemble + Morph)\nProb Map (conf={metrics["Enhanced"]["mean_conf"]:.3f})', fontsize=10)
    axes[0, 2].axis('off')

    # 第二行：预测结果叠加
    axes[1, 0].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[1, 0].imshow(predictions[best_model_name]['pred'], cmap='Reds', alpha=0.4, aspect='auto')
    axes[1, 0].set_title(f'{best_model_name}\nDetected: {metrics[best_model_name]["detected"]}px ({metrics[best_model_name]["ratio"]:.2f}%)', fontsize=10)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[1, 1].imshow(predictions['Ensemble']['pred'], cmap='Reds', alpha=0.4, aspect='auto')
    axes[1, 1].set_title(f'Ensemble\nDetected: {metrics["Ensemble"]["detected"]}px ({metrics["Ensemble"]["ratio"]:.2f}%)', fontsize=10)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[1, 2].imshow(predictions['Enhanced']['pred'], cmap='Reds', alpha=0.4, aspect='auto')
    axes[1, 2].set_title(f'Enhanced\nDetected: {metrics["Enhanced"]["detected"]}px ({metrics["Enhanced"]["ratio"]:.2f}%)', fontsize=10)
    axes[1, 2].axis('off')

    plt.suptitle('Improvement Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'improvement_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: improvement_comparison.png")

# 3. 指标对比表
fig3, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')

table_data = [['Model', 'Detected (px)', 'Ratio (%)', 'Mean Conf', 'Max Conf']]
num_base_models = 0

# 添加基础模型
for config in CONFIGS:
    if config['name'] in metrics:
        m = metrics[config['name']]
        table_data.append([
            config['name'],
            f"{m['detected']}",
            f"{m['ratio']:.2f}",
            f"{m['mean_conf']:.4f}",
            f"{m['max_conf']:.4f}"
        ])
        num_base_models += 1

# 添加改进方法
if 'Ensemble' in metrics:
    m = metrics['Ensemble']
    table_data.append([
        'Ensemble ⭐',
        f"{m['detected']}",
        f"{m['ratio']:.2f}",
        f"{m['mean_conf']:.4f}",
        f"{m['max_conf']:.4f}"
    ])

if 'Enhanced' in metrics:
    m = metrics['Enhanced']
    table_data.append([
        'Enhanced ⭐⭐',
        f"{m['detected']}",
        f"{m['ratio']:.2f}",
        f"{m['mean_conf']:.4f}",
        f"{m['max_conf']:.4f}"
    ])

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.25, 0.2, 0.15, 0.2, 0.2])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# 表头样式
for i in range(len(table_data[0])):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

# 改进方法高亮
if 'Ensemble' in metrics:
    for i in range(len(table_data[0])):
        table[(num_base_models + 1, i)].set_facecolor('#FFF9C4')

if 'Enhanced' in metrics:
    for i in range(len(table_data[0])):
        table[(num_base_models + 2, i)].set_facecolor('#FFECB3')

plt.title('Model Performance Metrics (with Improvements)', fontsize=14, fontweight='bold', pad=20)
plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_table.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: metrics_table.png")

print("\n" + "="*60)
print("All Done!")
print("="*60)

