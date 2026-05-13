"""
预测 air.xlsx：处理500×184格式 -> 256×256 -> 模型预测 -> 可视化
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import openpyxl
import cv2
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
from models import build_model

# 配置
DATA_FILE = "raw_real_data/air.xlsx"
MODEL_DIR = "ablation_results"
OUTPUT_DIR = "final_predictions/air"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIGS = [
    {"name": "UNet_1ch",    "model_type": "unet",           "in_channels": 1},
    {"name": "UNet_3ch",    "model_type": "unet",           "in_channels": 3},
    {"name": "AttUNet_1ch", "model_type": "attention_unet", "in_channels": 1},
    {"name": "AttUNet_3ch", "model_type": "attention_unet", "in_channels": 3},
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ============ 数据加载 ============
def load_air_xlsx(xlsx_path):
    """加载air.xlsx（500×184），裁掉底部零值行，resize到256×256"""
    print(f"Reading {xlsx_path}...")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb.active
    data = []
    for row in ws.iter_rows(values_only=True):
        data.append(list(row))
    wb.close()

    arr = np.array(data, dtype=np.float32)
    print(f"  Raw shape: {arr.shape}, min={arr.min():.1f}, max={arr.max():.1f}")

    # 裁掉底部零值区域
    row_means = np.abs(arr).mean(axis=1)
    threshold = row_means.max() * 0.01
    last_valid = np.where(row_means > threshold)[0][-1] + 1
    arr_cropped = arr[:last_valid, :]
    print(f"  After crop: {arr_cropped.shape} (removed {arr.shape[0]-last_valid} zero rows)")

    # 归一化到 [0, 1]
    arr_norm = (arr_cropped - arr_cropped.min()) / (arr_cropped.max() - arr_cropped.min() + 1e-10)

    # Resize 到 256×256
    arr_256 = cv2.resize(arr_norm, (256, 256), interpolation=cv2.INTER_CUBIC)
    arr_256 = arr_256.astype(np.float32)
    print(f"  After resize: {arr_256.shape}")

    return arr_256, arr_cropped

# ============ 预处理（与 final_prediction.py 一致）============
def crop_top_reflection(data_2d, crop_rows=40):
    data_copy = data_2d.copy()
    data_copy[:crop_rows, :] = 0
    return data_copy

def remove_direct_wave(data_2d):
    mean_trace = data_2d.mean(axis=1, keepdims=True)
    return data_2d - mean_trace

def remove_background_noise(data_2d, kernel_size=31):
    data_norm = (data_2d - data_2d.min()) / (data_2d.max() - data_2d.min() + 1e-10)
    data_uint8 = (data_norm * 255).astype(np.uint8)
    background = cv2.medianBlur(data_uint8, kernel_size).astype(np.float32) / 255.0
    return data_norm - background

def preprocess(data_raw, crop_rows=40):
    data_cropped = crop_top_reflection(data_raw, crop_rows)
    data_no_direct = remove_direct_wave(data_cropped)
    data_denoised = remove_background_noise(data_no_direct)
    data_norm = (data_denoised - data_denoised.min()) / (data_denoised.max() - data_denoised.min() + 1e-10)
    data_smooth = gaussian_filter(data_norm, sigma=0.5)
    return data_smooth.astype(np.float32)

def extract_hilbert_features(data_2d):
    analytic = hilbert(data_2d, axis=0)
    envelope = np.abs(analytic)
    envelope_norm = (envelope - envelope.min()) / (envelope.max() - envelope.min() + 1e-10)
    phase = np.angle(analytic)
    phase_norm = (phase - phase.min()) / (phase.max() - phase.min() + 1e-10)
    return envelope_norm.astype(np.float32), phase_norm.astype(np.float32)

def remove_horizontal_artifacts(pred_mask, top_ratio=0.4, aspect_ratio_thresh=3.0):
    pred_uint8 = (pred_mask * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_uint8, connectivity=8)
    cleaned_mask = np.zeros_like(pred_mask)
    h, w = pred_mask.shape
    top_boundary = int(h * top_ratio)
    for i in range(1, num_labels):
        x, y, width, height, area = stats[i]
        aspect_ratio = width / (height + 1e-6)
        is_top = y < top_boundary
        is_horizontal = aspect_ratio > aspect_ratio_thresh
        if not (is_top and is_horizontal):
            cleaned_mask[labels == i] = 1
    return cleaned_mask.astype(np.float32)

def ensemble_predictions(prob_maps, weights=None):
    if weights is None:
        weights = [1.0 / len(prob_maps)] * len(prob_maps)
    ensemble_prob = np.zeros_like(prob_maps[0])
    for prob, w in zip(prob_maps, weights):
        ensemble_prob += prob * w
    return ensemble_prob

def adaptive_threshold_otsu(prob_map):
    prob_uint8 = (prob_map * 255).astype(np.uint8)
    _, binary_mask = cv2.threshold(prob_uint8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_mask.astype(np.float32)

def enhance_confidence(prob_map, high_conf_thresh=0.3, kernel_size=3):
    high_conf_mask = (prob_map > high_conf_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated_mask = cv2.dilate(high_conf_mask, kernel, iterations=1)
    enhanced_prob = prob_map.copy()
    enhanced_prob[dilated_mask > 0] = np.maximum(enhanced_prob[dilated_mask > 0], high_conf_thresh)
    return enhanced_prob

# ============ 主程序 ============
print(f"\nLoading: {DATA_FILE}")
data_256, data_original_crop = load_air_xlsx(DATA_FILE)

print("\nPreprocessing...")
data_preprocessed = preprocess(data_256)
print("Done\n")

# 预处理步骤可视化
data_cropped_top = crop_top_reflection(data_256, crop_rows=40)
data_no_direct = remove_direct_wave(data_cropped_top)
data_denoised = remove_background_noise(data_no_direct)

fig1, axes = plt.subplots(1, 5, figsize=(20, 5))
axes[0].imshow(data_original_crop, cmap='gray', aspect='auto')
axes[0].set_title(f'0. Raw air.xlsx\n({data_original_crop.shape[0]}×{data_original_crop.shape[1]})')
axes[0].axis('off')

axes[1].imshow(data_256, cmap='gray', aspect='auto')
axes[1].set_title('1. Resized (256×256)')
axes[1].axis('off')

axes[2].imshow(data_cropped_top, cmap='gray', aspect='auto')
axes[2].set_title('2. Top Reflection Masked')
axes[2].axis('off')

axes[3].imshow(data_no_direct, cmap='gray', aspect='auto')
axes[3].set_title('3. Remove Direct Wave')
axes[3].axis('off')

axes[4].imshow(data_preprocessed, cmap='gray', aspect='auto')
axes[4].set_title('4. Final Preprocessed')
axes[4].axis('off')

plt.suptitle('air.xlsx Preprocessing Pipeline', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'preprocessing_steps.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: preprocessing_steps.png")

# ============ 模型预测 ============
print("=" * 60)
print("Model Predictions on air.xlsx")
print("=" * 60)

predictions = {}
metrics = {}

for config in CONFIGS:
    model_path = os.path.join(MODEL_DIR, config['name'], 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"  {config['name']}: Model not found at {model_path}")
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
        pred_raw = (prob > 0.5).astype(np.float32)
        pred = remove_horizontal_artifacts(pred_raw)

    predictions[config['name']] = {'prob': prob, 'pred': pred, 'pred_raw': pred_raw}

    detected = int(pred.sum())
    ratio = detected / pred.size * 100
    mean_conf = float(prob.mean())
    max_conf = float(prob.max())

    metrics[config['name']] = {
        'detected': detected, 'ratio': ratio,
        'mean_conf': mean_conf, 'max_conf': max_conf
    }
    print(f"  {config['name']:15s}: {detected:4d}px ({ratio:5.2f}%), conf={mean_conf:.4f}/{max_conf:.4f}")

# ============ 集成方法 ============
if len(predictions) >= 2:
    prob_maps = [pred['prob'] for pred in predictions.values()]
    ensemble_prob = ensemble_predictions(prob_maps)

    ensemble_pred_otsu = adaptive_threshold_otsu(ensemble_prob)
    ensemble_pred_otsu_clean = remove_horizontal_artifacts(ensemble_pred_otsu)

    enhanced_prob = enhance_confidence(ensemble_prob, high_conf_thresh=0.3, kernel_size=3)
    ensemble_pred_enhanced = adaptive_threshold_otsu(enhanced_prob)
    ensemble_pred_enhanced_clean = remove_horizontal_artifacts(ensemble_pred_enhanced)

    for name, prob, pred, pred_raw in [
        ('Ensemble', ensemble_prob, ensemble_pred_otsu_clean, ensemble_pred_otsu),
        ('Enhanced', enhanced_prob, ensemble_pred_enhanced_clean, ensemble_pred_enhanced),
    ]:
        detected = int(pred.sum())
        ratio = detected / pred.size * 100
        mean_conf = float(prob.mean())
        max_conf = float(prob.max())
        predictions[name] = {'prob': prob, 'pred': pred, 'pred_raw': pred_raw}
        metrics[name] = {'detected': detected, 'ratio': ratio, 'mean_conf': mean_conf, 'max_conf': max_conf}
        print(f"  {name:15s}: {detected:4d}px ({ratio:5.2f}%), conf={mean_conf:.4f}/{max_conf:.4f}")

# ============ 模型预测对比图（2×2）============
fig2, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for idx, config in enumerate(CONFIGS):
    name = config['name']
    if name not in predictions:
        axes[idx].axis('off')
        continue
    pred_data = predictions[name]
    m = metrics[name]
    axes[idx].imshow(data_preprocessed, cmap='gray', aspect='auto')
    axes[idx].imshow(pred_data['pred'], cmap='Reds', alpha=0.4, aspect='auto')
    axes[idx].set_title(
        f"{name}\nDetected: {m['detected']}px ({m['ratio']:.2f}%)\n"
        f"Confidence: {m['mean_conf']:.3f} / {m['max_conf']:.3f}", fontsize=10)
    axes[idx].axis('off')

plt.suptitle('Model Predictions on air.xlsx', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: model_predictions.png")

# ============ 集成方法对比图 ============
if 'Ensemble' in predictions and 'Enhanced' in predictions:
    best_model_name = max(
        [n for n in metrics if n not in ('Ensemble', 'Enhanced')],
        key=lambda x: metrics[x]['mean_conf']
    )

    fig3, axes = plt.subplots(2, 3, figsize=(18, 12))

    for col, name in enumerate([best_model_name, 'Ensemble', 'Enhanced']):
        m = metrics[name]
        # 上行：概率图
        axes[0, col].imshow(predictions[name]['prob'], cmap='hot', aspect='auto', vmin=0, vmax=1)
        axes[0, col].set_title(f'{name}\nProb Map (mean={m["mean_conf"]:.3f}, max={m["max_conf"]:.3f})', fontsize=10)
        axes[0, col].axis('off')
        # 下行：预测叠加
        axes[1, col].imshow(data_preprocessed, cmap='gray', aspect='auto')
        axes[1, col].imshow(predictions[name]['pred'], cmap='Reds', alpha=0.4, aspect='auto')
        axes[1, col].set_title(f'{name}\nDetected: {m["detected"]}px ({m["ratio"]:.2f}%)', fontsize=10)
        axes[1, col].axis('off')

    plt.suptitle('air.xlsx - Improvement Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'improvement_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: improvement_comparison.png")

# ============ 指标汇总表 ============
print("\n" + "=" * 60)
print("Summary - air.xlsx")
print("=" * 60)
print(f"{'Model':15s} {'Detected':>10s} {'Ratio':>8s} {'MeanConf':>10s} {'MaxConf':>10s}")
print("-" * 60)
for name in list(metrics.keys()):
    m = metrics[name]
    print(f"{name:15s} {m['detected']:>10d} {m['ratio']:>7.2f}% {m['mean_conf']:>10.4f} {m['max_conf']:>10.4f}")

print(f"\nAll results saved to: {OUTPUT_DIR}/")
