"""
1_banzitieqiang / 2_banzitieqiang / qianghourenzougou 4模型综合可视化
3行×5列: 输入特征 | 4模型概率图 | 4模型预测叠加 (阈值=0.5)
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

MODEL_DIR = "ablation_results"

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


def load_xlsx(path):
    wb = openpyxl.load_workbook(path, read_only=True); ws = wb.active
    data = [list(r) for r in ws.iter_rows(values_only=True)]; wb.close()
    arr = np.array(data, dtype=np.float32)
    row_means = np.abs(arr).mean(axis=1)
    last = np.where(row_means > row_means.max() * 0.01)[0][-1] + 1
    arr = arr[:last, :]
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
    ckpt = torch.load(os.path.join(MODEL_DIR, cfg["name"], "best_model.pth"), map_location=device)
    m.load_state_dict(ckpt["model_state_dict"]); m.eval()
    if cfg["in_channels"] == 1:
        x = data[np.newaxis]
    else:
        env, ph = hilbert_feats(data)
        x = np.stack([data, env, ph], axis=0)
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(m(xt))[0, 0].cpu().numpy()
    return prob


def run_one(xlsx_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name_tag = os.path.splitext(os.path.basename(xlsx_path))[0]
    print(f"\n==== 处理 {xlsx_path} ====")
    raw = load_xlsx(xlsx_path)
    data = preprocess(raw)

    probs, preds = [], []
    for cfg in CONFIGS:
        p = predict(cfg, data)
        probs.append(p)
        preds.append((p > 0.5).astype(np.float32))
        print(f"  {cfg['name']}: max={p.max():.3f}, >0.5 pixels={int((p>0.5).sum())}")

    env, ph = hilbert_feats(data)

    fig, axes = plt.subplots(3, 5, figsize=(20, 14))

    axes[0, 0].imshow(data, cmap='gray')
    axes[0, 0].set_title('输入 (预处理后)', fontsize=12, fontweight='bold'); axes[0, 0].axis('off')
    axes[0, 1].imshow(raw, cmap='gray')
    axes[0, 1].set_title('原始 (resize后)', fontsize=11); axes[0, 1].axis('off')
    axes[0, 2].imshow(data, cmap='jet')
    axes[0, 2].set_title('预处理 (伪彩)', fontsize=11); axes[0, 2].axis('off')
    axes[0, 3].imshow(env, cmap='jet')
    axes[0, 3].set_title('Hilbert 包络', fontsize=11); axes[0, 3].axis('off')
    axes[0, 4].imshow(ph, cmap='hsv')
    axes[0, 4].set_title('瞬时相位', fontsize=11); axes[0, 4].axis('off')

    axes[1, 0].text(0.5, 0.5, '概率图\n(Sigmoid输出)', ha='center', va='center',
                    fontsize=14, fontweight='bold', transform=axes[1, 0].transAxes)
    axes[1, 0].axis('off')
    for i, (cfg, prob) in enumerate(zip(CONFIGS, probs)):
        ax = axes[1, i + 1]
        ax.imshow(prob, cmap='hot', vmin=0, vmax=1)
        ax.set_title(f"{cfg['name']}\nmax={prob.max():.3f}, mean={prob.mean():.4f}", fontsize=10)
        ax.axis('off')

    axes[2, 0].text(0.5, 0.5, '预测叠加\n(阈值=0.5)', ha='center', va='center',
                    fontsize=14, fontweight='bold', transform=axes[2, 0].transAxes)
    axes[2, 0].axis('off')
    for i, (cfg, pred) in enumerate(zip(CONFIGS, preds)):
        ax = axes[2, i + 1]
        ax.imshow(data, cmap='gray')
        overlay = np.zeros((256, 256, 4))
        overlay[pred > 0] = [1, 0, 0, 0.6]
        ax.imshow(overlay)
        cnt = int(pred.sum())
        ax.set_title(f"{cfg['name']}\n检出 {cnt}px ({cnt/pred.size*100:.2f}%)", fontsize=10)
        ax.axis('off')

    plt.suptitle(f'4 个模型对 {name_tag}.xlsx 实测数据的预测对比', fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    out = os.path.join(out_dir, f'{name_tag}_models_summary.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {out}")


if __name__ == "__main__":
    for xlsx, outdir in FILES:
        run_one(xlsx, outdir)
