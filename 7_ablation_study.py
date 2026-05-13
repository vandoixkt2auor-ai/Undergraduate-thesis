"""
消融实验 — 4 配置自动训练 + 评估 + 噪声鲁棒性分析 + 可视化
  1) UNet + 1ch      (baseline)
  2) UNet + 3ch      (多特征融合)
  3) AttUNet + 1ch   (注意力机制)
  4) AttUNet + 3ch   (融合 + 注意力)

用法:
  python 7_ablation_study.py --epochs 100
  python 7_ablation_study.py --skip_train              # 跳过训练，直接评估
  python 7_ablation_study.py --test_data_dir xxx --test_mask_dir yyy  # 独立测试集
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

from gpr_dataset import GPRDataset, NoAugmentSubset
from models import build_model, DiceLoss, dice_coeff_from_logits, dice_score, iou_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2


# ===================== 配置 =====================
CONFIGS = [
    {"name": "UNet_1ch",    "model_type": "unet",           "in_channels": 1},
    {"name": "UNet_3ch",    "model_type": "unet",           "in_channels": 3},
    {"name": "AttUNet_1ch", "model_type": "attention_unet",  "in_channels": 1},
    {"name": "AttUNet_3ch", "model_type": "attention_unet",  "in_channels": 3},
]

SNR_LEVELS = [0, 5, 10, 15, 20]


# ===================== 训练 (带曲线记录) =====================
def train_one_config(config, data_dir, mask_dir, epochs, batch, lr, base,
                     num_workers, device, save_dir, patience=15):
    """训练单个配置，返回 (best_dice, n_params, history)"""
    ds = GPRDataset(data_dir, mask_dir, mode='train', augment=True,
                    n_channels=config["in_channels"])
    n_val = int(len(ds) * 0.2)
    n_train = len(ds) - n_val
    train_ds, val_ds_raw = random_split(ds, [n_train, n_val])
    val_ds = NoAugmentSubset(val_ds_raw)  # 验证集关闭增强

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=num_workers)

    model = build_model(config["model_type"], in_ch=config["in_channels"],
                        out_ch=1, base=base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,} | Train: {n_train} | Val: {n_val} | Patience: {patience}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    bce = nn.BCEWithLogitsLoss()
    dice_loss_fn = DiceLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best_dice = -1.0
    no_improve = 0
    model_path = os.path.join(save_dir, "best_model.pth")

    # 训练曲线记录
    history = {'loss': [], 'val_dice': [], 'val_loss': []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).float().unsqueeze(1)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = bce(logits, y) + dice_loss_fn(logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            train_loss += loss.item()

        avg_loss = train_loss / len(train_loader)
        current_lr = opt.param_groups[0]['lr']
        scheduler.step()

        model.eval()
        val_dice = 0
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device).unsqueeze(1)
                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    logits = model(x)
                    loss = bce(logits, y) + dice_loss_fn(logits, y)
                val_dice += dice_coeff_from_logits(logits, y).item()
                val_loss += loss.item()

        avg_dice = val_dice / len(val_loader)
        avg_val_loss = val_loss / len(val_loader)

        # 记录曲线
        history['loss'].append(avg_loss)
        history['val_dice'].append(avg_dice)
        history['val_loss'].append(avg_val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Val Dice: {avg_dice:.4f} | LR: {current_lr:.2e}")

        if avg_dice > best_dice:
            best_dice = avg_dice
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': config["model_type"],
                'in_channels': config["in_channels"],
                'base': base,
                'epoch': epoch,
                'best_dice': best_dice,
                'n_params': n_params,
            }, model_path)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (no improve for {patience} epochs)")
                break

    # 保存训练历史
    with open(os.path.join(save_dir, "history.json"), 'w') as f:
        json.dump(history, f)

    print(f"  Best Val Dice: {best_dice:.4f}")
    return best_dice, n_params, history


# ===================== 评估 =====================
def evaluate_one_config(config, model_path, data_dir, mask_dir, base, device):
    model = build_model(config["model_type"], in_ch=config["in_channels"],
                        out_ch=1, base=base).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = GPRDataset(data_dir, mask_dir, mode='test', augment=False,
                    n_channels=config["in_channels"])
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    dice_list, iou_list = [], []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            probs = torch.sigmoid(model(images))
            for i in range(images.size(0)):
                dice_list.append(dice_score(probs[i], masks[i]).item())
                iou_list.append(iou_score(probs[i], masks[i]).item())

    return {
        'dice_mean': np.mean(dice_list), 'dice_std': np.std(dice_list),
        'iou_mean': np.mean(iou_list),   'iou_std': np.std(iou_list),
        'n_params': ckpt.get('n_params', 0),
    }


# ===================== 噪声鲁棒性 =====================
def noise_robustness_one_config(config, model_path, data_dir, mask_dir, base, device):
    model = build_model(config["model_type"], in_ch=config["in_channels"],
                        out_ch=1, base=base).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = GPRDataset(data_dir, mask_dir, mode='test', augment=False,
                    n_channels=config["in_channels"])

    results = {}
    for snr_db in SNR_LEVELS:
        dice_list, iou_list = [], []
        for idx in range(len(ds)):
            img, mask = ds[idx]
            img_np = img.numpy()
            sig_power = np.mean(img_np ** 2) + 1e-10
            noise_power = sig_power / (10 ** (snr_db / 10))
            noise = np.random.normal(0, np.sqrt(noise_power), img_np.shape)
            img_noisy = np.clip(img_np + noise, 0, 1).astype(np.float32)

            img_t = torch.from_numpy(img_noisy).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.sigmoid(model(img_t))
            mask_t = mask.unsqueeze(0).unsqueeze(0).float().to(device)
            dice_list.append(dice_score(prob, mask_t).item())
            iou_list.append(iou_score(prob, mask_t).item())

        results[snr_db] = {
            'dice_mean': np.mean(dice_list), 'dice_std': np.std(dice_list),
            'iou_mean': np.mean(iou_list),   'iou_std': np.std(iou_list),
        }
        print(f"    SNR={snr_db:3d}dB | Dice={results[snr_db]['dice_mean']:.4f} | "
              f"IoU={results[snr_db]['iou_mean']:.4f}")

    return results


# ===================== 1. 训练曲线绘图 =====================
def plot_training_curves(all_histories, save_dir):
    """绘制 4 模型的 Loss 和 Val Dice 训练曲线"""
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # 检查是否有 val_loss 数据
    has_val_loss = any('val_loss' in hist for hist in all_histories.values())

    if has_val_loss:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for i, (name, hist) in enumerate(all_histories.items()):
        epochs = range(1, len(hist['loss']) + 1)
        ax1.plot(epochs, hist['loss'], color=colors[i], label=name, linewidth=1.5)
        ax2.plot(epochs, hist['val_dice'], color=colors[i], label=name, linewidth=1.5)
        if has_val_loss and 'val_loss' in hist:
            ax3.plot(epochs, hist['val_loss'], color=colors[i], label=name, linewidth=1.5)

    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Curves Comparison', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.set_ylabel('Validation Dice', fontsize=12)
    if not has_val_loss:
        ax2.set_xlabel('Epoch', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    if has_val_loss:
        ax3.set_ylabel('Validation Loss', fontsize=12)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ===================== 2. 注意力热力图 =====================
def visualize_attention_maps(config, model_path, data_dir, mask_dir, base, device,
                             save_dir, n_samples=5):
    """提取 AttentionUNet 的注意力权重并可视化"""
    if config["model_type"] != "attention_unet":
        return

    model = build_model(config["model_type"], in_ch=config["in_channels"],
                        out_ch=1, base=base).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = GPRDataset(data_dir, mask_dir, mode='test', augment=False,
                    n_channels=config["in_channels"])

    att_dir = os.path.join(save_dir, f"attention_maps_{config['name']}")
    os.makedirs(att_dir, exist_ok=True)

    for idx in range(min(n_samples, len(ds))):
        img, mask = ds[idx]
        img_t = img.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_t)
            prob = torch.sigmoid(output)
            att_maps = model.get_attention_maps()

        # 取包络通道显示
        if img.shape[0] > 1:
            display_img = img[1].numpy()
        else:
            display_img = img[0].numpy()

        pred = (prob[0, 0].cpu().numpy() > 0.5).astype(np.float32)
        gt = mask.numpy().astype(np.float32)

        # 6 列: 输入 | Att1(256) | Att2(128) | Att3(64) | Att4(32) | 预测
        fig, axes = plt.subplots(1, 6, figsize=(24, 4))

        # 输入 B-scan
        axes[0].imshow(display_img, cmap='gray', aspect='auto')
        axes[0].set_title('Input (Envelope)', fontsize=10)
        axes[0].axis('off')

        # 4 层注意力图 (上采样到 256x256 叠加)
        level_names = ['Att1 (256)', 'Att2 (128)', 'Att3 (64)', 'Att4 (32)']
        for j, (att, lname) in enumerate(zip(att_maps, level_names)):
            att_np = att[0, 0].cpu().numpy()
            # 上采样到输入尺寸
            att_resized = cv2.resize(att_np, (256, 256), interpolation=cv2.INTER_LINEAR)
            # 叠加在输入图上
            axes[j + 1].imshow(display_img, cmap='gray', aspect='auto')
            axes[j + 1].imshow(att_resized, cmap='jet', alpha=0.5, aspect='auto',
                               vmin=0, vmax=1)
            axes[j + 1].set_title(lname, fontsize=10)
            axes[j + 1].axis('off')

        # 预测 vs GT
        overlay = np.zeros((256, 256, 3))
        overlay[:, :, 1] = pred        # 预测 = 绿色
        overlay[:, :, 0] = gt          # GT = 红色
        axes[5].imshow(display_img, cmap='gray', aspect='auto')
        axes[5].imshow(overlay, alpha=0.4, aspect='auto')
        d = dice_score(prob[0], mask.unsqueeze(0).float().to(device)).item()
        axes[5].set_title(f'Pred (Dice:{d:.3f})', fontsize=10)
        axes[5].axis('off')

        plt.suptitle(f'{config["name"]} - Sample {idx}', fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(att_dir, f"attention_sample_{idx:03d}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    print(f"  Saved {min(n_samples, len(ds))} attention maps to {att_dir}/")


# ===================== 3. 预测结果对比图 =====================
def visualize_prediction_comparison(configs, output_dir, data_dir, mask_dir,
                                    base, device, n_samples=8):
    """同一样本，4 个模型的预测并排展示"""
    # 加载所有模型
    models_dict = {}
    for config in configs:
        model_path = os.path.join(output_dir, config['name'], "best_model.pth")
        if not os.path.exists(model_path):
            print(f"  Skip {config['name']}: model not found")
            continue
        model = build_model(config["model_type"], in_ch=config["in_channels"],
                            out_ch=1, base=base).to(device)
        ckpt = torch.load(model_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models_dict[config['name']] = (model, config)

    if len(models_dict) < 2:
        print("  Not enough models for comparison, skipping.")
        return

    # 用 1ch 数据集加载输入显示，用各自通道数做推理
    datasets = {}
    for name, (model, config) in models_dict.items():
        datasets[name] = GPRDataset(data_dir, mask_dir, mode='test', augment=False,
                                    n_channels=config["in_channels"])

    # 取第一个数据集确定样本数
    first_ds_name = list(datasets.keys())[0]
    total_samples = len(datasets[first_ds_name])
    n_show = min(n_samples, total_samples)

    comp_dir = os.path.join(output_dir, "prediction_comparison")
    os.makedirs(comp_dir, exist_ok=True)

    n_models = len(models_dict)

    for idx in range(n_show):
        # 列: Input | GT | Model1 | Model2 | Model3 | Model4
        fig, axes = plt.subplots(1, n_models + 2, figsize=(4 * (n_models + 2), 4))

        # 获取显示用输入和 GT
        first_ds = datasets[first_ds_name]
        img_first, mask_first = first_ds[idx]
        if img_first.shape[0] > 1:
            display_img = img_first[1].numpy()
        else:
            display_img = img_first[0].numpy()
        gt = mask_first.numpy().astype(np.float32)

        # 输入
        axes[0].imshow(display_img, cmap='jet', aspect='auto')
        axes[0].set_title('Input', fontsize=11)
        axes[0].axis('off')

        # GT
        axes[1].imshow(gt, cmap='gray', aspect='auto')
        axes[1].set_title('Ground Truth', fontsize=11)
        axes[1].axis('off')

        # 各模型预测
        for j, (name, (model, config)) in enumerate(models_dict.items()):
            ds = datasets[name]
            img, mask = ds[idx]
            img_t = img.unsqueeze(0).to(device)
            mask_t = mask.unsqueeze(0).float().to(device)

            with torch.no_grad():
                prob = torch.sigmoid(model(img_t))

            pred = (prob[0, 0].cpu().numpy() > 0.5).astype(np.float32)
            d = dice_score(prob[0], mask_t).item()

            # 预测叠加在输入上
            overlay = np.zeros((256, 256, 3))
            overlay[:, :, 1] = pred  # 预测绿色
            overlay[:, :, 0] = gt    # GT 红色 (重叠部分=黄色)
            axes[j + 2].imshow(display_img, cmap='gray', aspect='auto')
            axes[j + 2].imshow(overlay, alpha=0.4, aspect='auto')
            axes[j + 2].set_title(f'{name}\nDice: {d:.3f}', fontsize=10)
            axes[j + 2].axis('off')

        plt.suptitle(f'Sample {idx}', fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(comp_dir, f"comparison_{idx:03d}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Saved {n_show} comparison images to {comp_dir}/")


# ===================== 原有绘图函数 =====================
def plot_noise_curves(all_noise, save_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']
    for i, (name, results) in enumerate(all_noise.items()):
        dice_means = [results[snr]['dice_mean'] for snr in SNR_LEVELS]
        iou_means = [results[snr]['iou_mean'] for snr in SNR_LEVELS]
        ax1.plot(SNR_LEVELS, dice_means, color=colors[i], marker=markers[i],
                 label=name, linewidth=2, markersize=8)
        ax2.plot(SNR_LEVELS, iou_means, color=colors[i], marker=markers[i],
                 label=name, linewidth=2, markersize=8)
    ax1.set_ylabel('Dice Score', fontsize=12)
    ax1.set_title('Noise Robustness: Performance vs SNR', fontsize=14)
    ax1.legend(fontsize=10); ax1.grid(True, alpha=0.3)
    ax2.set_xlabel('SNR (dB)', fontsize=12)
    ax2.set_ylabel('IoU Score', fontsize=12)
    ax2.legend(fontsize=10); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def plot_bar_comparison(all_results, save_path):
    names = list(all_results.keys())
    dice_means = [all_results[n]['dice_mean'] for n in names]
    iou_means = [all_results[n]['iou_mean'] for n in names]
    dice_stds = [all_results[n]['dice_std'] for n in names]
    iou_stds = [all_results[n]['iou_std'] for n in names]
    x = np.arange(len(names)); width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, dice_means, width, yerr=dice_stds,
                   label='Dice', color='#2196F3', capsize=5)
    bars2 = ax.bar(x + width/2, iou_means, width, yerr=iou_stds,
                   label='IoU', color='#FF9800', capsize=5)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: Dice & IoU', fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01, f'{h:.3f}',
                ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01, f'{h:.3f}',
                ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved: {save_path}")


def generate_comparison_table(all_results, save_path):
    lines = ["Configuration,Parameters,Dice_Mean,Dice_Std,IoU_Mean,IoU_Std"]
    for name, r in all_results.items():
        lines.append(f"{name},{r.get('n_params', 0)},{r['dice_mean']:.4f},"
                     f"{r['dice_std']:.4f},{r['iou_mean']:.4f},{r['iou_std']:.4f}")
    with open(save_path, 'w') as f:
        f.write("\n".join(lines))
    print(f"Saved: {save_path}")
    print("\n" + "=" * 70)
    print(f"{'Configuration':<18} {'Params':>10} {'Dice':>16} {'IoU':>16}")
    print("-" * 70)
    for name, r in all_results.items():
        print(f"{name:<18} {r.get('n_params', 0):>10,} "
              f"{r['dice_mean']:.4f}+/-{r['dice_std']:.4f}  "
              f"{r['iou_mean']:.4f}+/-{r['iou_std']:.4f}")
    print("=" * 70)


# ===================== Main =====================
def main():
    parser = argparse.ArgumentParser(description="Ablation Study")
    parser.add_argument("--data_dir", default=r"E:\gprMax-master\gprtest_claude\diff256_aug_npy")
    parser.add_argument("--mask_dir", default=r"E:\gprMax-master\gprtest_claude\mask256_npy")
    parser.add_argument("--test_data_dir", default=None)
    parser.add_argument("--test_mask_dir", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--output_dir", default="ablation_results")
    args = parser.parse_args()

    test_data = args.test_data_dir or args.data_dir
    test_mask = args.test_mask_dir or args.mask_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device} | Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"Train data: {args.data_dir}")
    print(f"Test data:  {test_data}")

    all_results = {}
    all_noise = {}
    all_histories = {}

    for config in CONFIGS:
        print(f"\n{'=' * 60}")
        print(f"[{config['name']}] model={config['model_type']}, channels={config['in_channels']}")
        print(f"{'=' * 60}")

        cfg_dir = os.path.join(args.output_dir, config['name'])
        os.makedirs(cfg_dir, exist_ok=True)
        model_path = os.path.join(cfg_dir, "best_model.pth")

        # 1) Train
        if not args.skip_train:
            print("  Training...")
            best_dice, n_params, history = train_one_config(
                config, args.data_dir, args.mask_dir,
                args.epochs, args.batch, args.lr, args.base,
                args.num_workers, device, cfg_dir, args.patience)
            all_histories[config['name']] = history
        else:
            # 尝试加载已有的训练历史
            hist_path = os.path.join(cfg_dir, "history.json")
            if os.path.exists(hist_path):
                with open(hist_path) as f:
                    all_histories[config['name']] = json.load(f)

        # 2) Evaluate
        if os.path.exists(model_path):
            print("  Evaluating...")
            metrics = evaluate_one_config(config, model_path,
                                          test_data, test_mask, args.base, device)
            all_results[config['name']] = metrics
            print(f"  Dice={metrics['dice_mean']:.4f} | IoU={metrics['iou_mean']:.4f}")

            # 3) Noise robustness
            print("  Noise robustness test...")
            noise_res = noise_robustness_one_config(
                config, model_path, test_data, test_mask, args.base, device)
            all_noise[config['name']] = noise_res

            # 4) Attention heatmap (仅 attention_unet)
            if config["model_type"] == "attention_unet":
                print("  Generating attention maps...")
                visualize_attention_maps(config, model_path, test_data, test_mask,
                                         args.base, device, args.output_dir)
        else:
            print(f"  Model not found: {model_path}, skipping.")

    # ---- 生成所有输出 ----
    if all_results:
        generate_comparison_table(all_results,
                                  os.path.join(args.output_dir, "comparison_table.csv"))
        plot_bar_comparison(all_results,
                            os.path.join(args.output_dir, "model_comparison.png"))
    if all_noise:
        plot_noise_curves(all_noise,
                          os.path.join(args.output_dir, "noise_robustness.png"))

    # 训练曲线
    if all_histories:
        plot_training_curves(all_histories, args.output_dir)

    # 预测对比图
    if len(all_results) >= 2:
        print("\nGenerating prediction comparison...")
        visualize_prediction_comparison(CONFIGS, args.output_dir,
                                        test_data, test_mask, args.base, device)

    # 保存原始数据
    raw = {
        'metrics': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in all_results.items()},
        'noise': {k: {str(snr): {kk: float(vv) for kk, vv in v.items()}
                       for snr, v in nr.items()} for k, nr in all_noise.items()},
        'histories': all_histories,
    }
    with open(os.path.join(args.output_dir, "raw_results.json"), 'w') as f:
        json.dump(raw, f, indent=2)

    print(f"\nAll results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
