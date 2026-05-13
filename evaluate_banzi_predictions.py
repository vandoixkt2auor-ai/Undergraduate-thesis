"""
1_banzitieqiang / 2_banzitieqiang / qianghourenzougou 预测效果评估 (无真值)
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import openpyxl
import cv2
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
from models import build_model

FILES = [
    ("raw_real_data/1_banzitieqiang.xlsx",  "final_predictions/1_banzitieqiang"),
    ("raw_real_data/2_banzitieqiang.xlsx",  "final_predictions/2_banzitieqiang"),
    ("raw_real_data/qianghourenzougou.xlsx","final_predictions/qianghourenzougou"),
]

CONFIGS = [
    {"name": "UNet_1ch",    "model_type": "unet",           "in_channels": 1},
    {"name": "UNet_3ch",    "model_type": "unet",           "in_channels": 3},
    {"name": "AttUNet_1ch", "model_type": "attention_unet", "in_channels": 1},
    {"name": "AttUNet_3ch", "model_type": "attention_unet", "in_channels": 3},
]
device = "cuda" if torch.cuda.is_available() else "cpu"
THRESH = 0.5


def load_xlsx(path):
    wb = openpyxl.load_workbook(path, read_only=True); ws = wb.active
    data = [list(r) for r in ws.iter_rows(values_only=True)]; wb.close()
    arr = np.array(data, dtype=np.float32)
    last = np.where(np.abs(arr).mean(axis=1) > np.abs(arr).mean(axis=1).max() * 0.01)[0][-1] + 1
    arr = arr[:last]
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-10)
    return cv2.resize(arr, (256, 256), cv2.INTER_CUBIC).astype(np.float32)


def preprocess(d, crop=40):
    d = d.copy(); d[:crop] = 0
    d = d - d.mean(axis=1, keepdims=True)
    dn = (d - d.min()) / (d.max() - d.min() + 1e-10)
    bg = cv2.medianBlur((dn * 255).astype(np.uint8), 31).astype(np.float32) / 255.0
    r = dn - bg
    r = (r - r.min()) / (r.max() - r.min() + 1e-10)
    return gaussian_filter(r, 0.5).astype(np.float32)


def hilbert_feats(d):
    a = hilbert(d, axis=0)
    env = np.abs(a); env = (env - env.min()) / (env.max() - env.min() + 1e-10)
    ph = np.angle(a); ph = (ph - ph.min()) / (ph.max() - ph.min() + 1e-10)
    return env.astype(np.float32), ph.astype(np.float32)


def predict(cfg, data):
    m = build_model(cfg["model_type"], in_ch=cfg["in_channels"], out_ch=1, base=32).to(device)
    ckpt = torch.load(os.path.join("ablation_results", cfg["name"], "best_model.pth"), map_location=device)
    m.load_state_dict(ckpt["model_state_dict"]); m.eval()
    if cfg["in_channels"] == 1:
        x = data[np.newaxis]
    else:
        env, ph = hilbert_feats(data); x = np.stack([data, env, ph], axis=0)
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(m(xt))[0, 0].cpu().numpy()
    return prob


def detect_reflection_band(data):
    energy = np.abs(data - 0.5).sum(axis=1)
    energy_smooth = gaussian_filter(energy, 3)
    peak_row = int(np.argmax(energy_smooth))
    std = np.std(np.where(energy_smooth > energy_smooth.max() * 0.5)[0])
    return peak_row, max(int(std), 10)


def evaluate_prediction(prob, pred, data, peak_row, band_half):
    if pred.sum() == 0:
        return {'centroid_row': None, 'row_deviation': None, 'in_band_ratio': 0,
                'max_cc_ratio': 0, 'width_cover': 0, 'detected': 0}
    rows, cols = np.where(pred > 0)
    centroid = float(rows.mean())
    deviation = abs(centroid - peak_row)
    in_band = np.sum((rows >= peak_row - band_half) & (rows <= peak_row + band_half))
    in_band_ratio = in_band / len(rows)
    num, lbl, st, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    areas = st[1:, 4] if num > 1 else np.array([0])
    max_cc_ratio = float(areas.max()) / pred.sum() if pred.sum() else 0
    unique_cols = len(set(cols.tolist()))
    width_cover = unique_cols / 256
    return {'centroid_row': centroid, 'row_deviation': float(deviation),
            'in_band_ratio': float(in_band_ratio), 'max_cc_ratio': float(max_cc_ratio),
            'width_cover': float(width_cover), 'detected': int(pred.sum())}


def run_one(xlsx_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name_tag = os.path.splitext(os.path.basename(xlsx_path))[0]
    print(f"\n==== 评估 {xlsx_path} ====")
    raw = load_xlsx(xlsx_path)
    data = preprocess(raw)
    peak_row, band_half = detect_reflection_band(data)
    print(f"反射带中心行: {peak_row} (±{band_half} 行窗口)\n")

    probs, preds, evals = {}, {}, {}
    for cfg in CONFIGS:
        p = predict(cfg, data)
        bin_pred = (p > THRESH).astype(np.float32)
        probs[cfg['name']] = p
        preds[cfg['name']] = bin_pred
        evals[cfg['name']] = evaluate_prediction(p, bin_pred, data, peak_row, band_half)

    names = [c['name'] for c in CONFIGS]
    iou_matrix = np.zeros((4, 4))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            a, b = preds[ni], preds[nj]
            inter = (a * b).sum(); union = ((a + b) > 0).sum()
            iou_matrix[i, j] = inter / union if union else 1.0

    print(f"{'模型':<15} {'检出px':>8} {'质心行':>8} {'偏差':>8} {'带内%':>8} {'最大域%':>8} {'列覆盖%':>8}")
    print("-" * 75)
    for n in names:
        e = evals[n]
        if e['centroid_row'] is None:
            print(f"{n:<15} {e['detected']:>8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
        else:
            print(f"{n:<15} {e['detected']:>8} {e['centroid_row']:>8.1f} {e['row_deviation']:>8.1f} "
                  f"{e['in_band_ratio']*100:>7.1f}% {e['max_cc_ratio']*100:>7.1f}% {e['width_cover']*100:>7.1f}%")
    print("\n模型间 IoU 矩阵:")
    print("           " + "".join(f"{n:>14}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:<12}" + "".join(f"{iou_matrix[i, j]:>14.3f}" for j in range(4)))

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    ax = axes[0, 0]
    ax.imshow(data, cmap='gray')
    ax.axhline(peak_row, color='lime', linewidth=2, label=f'反射带中心 row={peak_row}')
    ax.axhline(peak_row - band_half, color='yellow', linestyle='--', label=f'±{band_half} 窗口')
    ax.axhline(peak_row + band_half, color='yellow', linestyle='--')
    ax.set_title('预处理输入 + 物理反射带')
    ax.legend(fontsize=9); ax.axis('off')

    ax = axes[0, 1]
    energy = np.abs(data - 0.5).sum(axis=1)
    energy_s = gaussian_filter(energy, 3)
    en_norm = (energy_s - energy_s.min()) / (energy_s.max() - energy_s.min() + 1e-10)
    ax.plot(en_norm, range(256), color='black', linewidth=2, label=f'输入能量 (peak={peak_row})')
    ax.axhline(peak_row, color='black', linestyle=':', alpha=0.5)
    colors_4 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for n, c in zip(names, colors_4):
        prob_row = probs[n].sum(axis=1)
        prob_row_norm = (prob_row - prob_row.min()) / (prob_row.max() - prob_row.min() + 1e-10)
        pk = int(np.argmax(prob_row))
        ax.plot(prob_row_norm, range(256), color=c, linewidth=1.5, alpha=0.8,
                label=f'{n} (peak={pk})')
        ax.scatter([prob_row_norm[pk]], [pk], color=c, s=40, zorder=5)
    ax.invert_yaxis()
    ax.set_xlabel('归一化强度'); ax.set_ylabel('行号')
    ax.set_title('按行能量分布：输入 vs 4模型预测'); ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    im = ax.imshow(iou_matrix, cmap='YlGn', vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{iou_matrix[i, j]:.2f}", ha='center', va='center',
                    color='black' if iou_matrix[i, j] > 0.3 else 'white', fontsize=9)
    ax.set_title('模型间 IoU (预测一致性)')
    plt.colorbar(im, ax=ax, fraction=0.046)

    metric_names = ['质心偏差(行)', '带内比例(%)', '最大连通域(%)', '列覆盖率(%)']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for idx, (mkey, mtitle) in enumerate(zip(
            ['row_deviation', 'in_band_ratio', 'max_cc_ratio', 'width_cover'],
            metric_names)):
        if idx >= 3: break
        ax = axes[1, idx]
        vals = []
        for n in names:
            v = evals[n][mkey]
            if v is None: v = 0
            if mkey in ('in_band_ratio', 'max_cc_ratio', 'width_cover'): v *= 100
            vals.append(v)
        bars = ax.bar(names, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}',
                    ha='center', va='bottom', fontsize=10)
        ax.set_title(mtitle, fontsize=12)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(axis='y', alpha=0.3)
        if mkey == 'row_deviation':
            ax.set_ylabel('像素行')
        else:
            ax.set_ylabel('%')

    plt.suptitle(f'{name_tag}.xlsx 预测效果评估 (无真值)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(out_dir, 'evaluation_report.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {out}")


if __name__ == "__main__":
    for xlsx, outdir in FILES:
        run_one(xlsx, outdir)
