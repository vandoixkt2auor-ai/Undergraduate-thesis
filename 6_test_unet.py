"""
UNet / Attention-UNet 测试脚本 - 评估 + 噪声鲁棒性分析
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2

from gpr_dataset import GPRDataset
from models import build_model, dice_score, iou_score


# ========= 噪声鲁棒性工具 =========
def add_noise_at_snr(signal, snr_db):
    """在指定 SNR (dB) 下添加高斯噪声"""
    signal_power = np.mean(signal ** 2) + 1e-10
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    return signal + noise


def test_noise_robustness(model, dataset, device, snr_levels):
    """在不同噪声级别下评估模型性能"""
    model.eval()
    results = {}

    for snr_db in snr_levels:
        dice_list, iou_list = [], []

        for idx in range(len(dataset)):
            img, mask = dataset[idx]
            img_np = img.numpy()
            img_noisy = add_noise_at_snr(img_np, snr_db)
            img_noisy = np.clip(img_noisy, 0, 1).astype(np.float32)
            img_tensor = torch.from_numpy(img_noisy).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor)
                prob = torch.sigmoid(output)

            mask_tensor = mask.unsqueeze(0).unsqueeze(0).float().to(device)
            dice_list.append(dice_score(prob, mask_tensor).item())
            iou_list.append(iou_score(prob, mask_tensor).item())

        results[snr_db] = {
            'dice_mean': np.mean(dice_list),
            'dice_std': np.std(dice_list),
            'iou_mean': np.mean(iou_list),
            'iou_std': np.std(iou_list),
        }
        print(f"  SNR={snr_db:3d}dB | "
              f"Dice={results[snr_db]['dice_mean']:.4f}+/-{results[snr_db]['dice_std']:.4f} | "
              f"IoU={results[snr_db]['iou_mean']:.4f}+/-{results[snr_db]['iou_std']:.4f}")

    return results


# ========= 可视化函数 =========
def create_comparison_image(input_img, pred_mask, gt_mask, dice_val, original_img=None):
    """创建四图对比：原始图、差分灰度图、差分JET图、预测"""
    input_img = np.squeeze(input_img)
    pred_mask = np.squeeze(pred_mask)
    gt_mask = np.squeeze(gt_mask)

    # 多通道时取包络通道显示
    if input_img.ndim == 3:
        input_img = input_img[1] if input_img.shape[0] >= 2 else input_img[0]

    if input_img.ndim == 1:
        input_img = input_img.reshape(-1, 1)
    if pred_mask.ndim == 1:
        pred_mask = pred_mask.reshape(-1, 1)
    if gt_mask.ndim == 1:
        gt_mask = gt_mask.reshape(-1, 1)

    h, w = input_img.shape

    if original_img is not None:
        original_img = np.squeeze(original_img)
        if original_img.ndim == 2:
            original_color = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        else:
            original_color = original_img

    input_vis = (input_img * 255).astype(np.uint8)
    input_gray = cv2.cvtColor(input_vis, cv2.COLOR_GRAY2BGR)
    input_jet = cv2.applyColorMap(input_vis, cv2.COLORMAP_JET)

    pred_vis = (pred_mask * 255).astype(np.uint8)
    pred_color = cv2.cvtColor(pred_vis, cv2.COLOR_GRAY2BGR)

    title_height = 50
    gap_width = 10

    images = []
    if original_img is not None:
        title0 = np.ones((title_height, w, 3), dtype=np.uint8) * 255
        cv2.putText(title0, "Original", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        images.append(np.vstack([title0, original_color]))

    title1 = np.ones((title_height, w, 3), dtype=np.uint8) * 255
    title2 = np.ones((title_height, w, 3), dtype=np.uint8) * 255
    title3 = np.ones((title_height, w, 3), dtype=np.uint8) * 255

    cv2.putText(title1, "Diff (Gray)", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(title2, "Diff (JET)", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(title3, f"Prediction (Dice: {dice_val:.3f})", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    images.extend([
        np.vstack([title1, input_gray]),
        np.vstack([title2, input_jet]),
        np.vstack([title3, pred_color])
    ])

    gap = np.ones((images[0].shape[0], gap_width, 3), dtype=np.uint8) * 255
    result = images[0]
    for img in images[1:]:
        result = np.hstack([result, gap, img])

    return result


# ========= 测试函数 =========
def test_model(model, test_loader, device, dataset, save_dir=None):
    """测试模型并计算指标"""
    model.eval()

    dice_scores = []
    iou_scores_list = []

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    sample_idx = 0
    with torch.no_grad():
        for idx, (images, masks) in enumerate(tqdm(test_loader, desc="Testing")):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            probs = torch.sigmoid(outputs)

            for i in range(images.size(0)):
                dice = dice_score(probs[i], masks[i])
                iou = iou_score(probs[i], masks[i])
                dice_scores.append(dice.item())
                iou_scores_list.append(iou.item())

            if save_dir and idx < 10:
                for i in range(images.size(0)):
                    # 多通道时取包络通道显示
                    if images.shape[1] > 1:
                        input_img = images[i, 1].cpu().numpy()
                    else:
                        input_img = images[i, 0].cpu().numpy()
                    pred_mask = probs[i, 0].cpu().numpy()
                    gt_mask = masks[i, 0].cpu().numpy()
                    dice_val = dice_scores[sample_idx]

                    original_img = None
                    try:
                        data_file = dataset.data_files[sample_idx]
                        filename = os.path.basename(data_file)
                        file_num = filename.split('_')[1]
                        original_path = f"train_sim_complex_100_data/bscan_npy_Ez/train_{file_num}_A.png"
                        if os.path.exists(original_path):
                            original_img = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
                    except:
                        pass

                    comparison = create_comparison_image(input_img, pred_mask, gt_mask, dice_val, original_img)
                    save_name = f"test_{sample_idx:03d}_{dice_val:.3f}.png"
                    cv2.imwrite(os.path.join(save_dir, save_name), comparison)
                    sample_idx += 1

    return {
        "dice_mean": np.mean(dice_scores),
        "dice_std": np.std(dice_scores),
        "iou_mean": np.mean(iou_scores_list),
        "iou_std": np.std(iou_scores_list),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="runs_unet/best_model.pth", help="Model weights path")
    parser.add_argument("--data_dir", type=str, default="diff256_aug_npy")
    parser.add_argument("--mask_dir", type=str, default="mask256_npy")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--save_dir", type=str, default="test_predictions")
    parser.add_argument("--model_type", type=str, default="unet",
                        choices=["unet", "attention_unet"])
    parser.add_argument("--in_channels", type=int, default=1, choices=[1, 3])
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--noise_test", action="store_true",
                        help="Run noise robustness test at SNR 0/5/10/15/20 dB")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 加载模型
    model = build_model(model_type=args.model_type, in_ch=args.in_channels,
                        out_ch=1, base=args.base).to(device)

    checkpoint = torch.load(args.model, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded: {args.model} (type={checkpoint.get('model_type')}, "
              f"ch={checkpoint.get('in_channels')}, dice={checkpoint.get('best_dice', '?'):.4f})")
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded: {args.model} (legacy format)")

    # 加载测试数据
    test_dataset = GPRDataset(args.data_dir, args.mask_dir, mode='test',
                              augment=False, n_channels=args.in_channels)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"Test samples: {len(test_dataset)}")

    # 标准测试
    metrics = test_model(model, test_loader, device, test_dataset, args.save_dir)

    print("\n" + "=" * 50)
    print("Test Results:")
    print(f"  Dice: {metrics['dice_mean']:.4f} +/- {metrics['dice_std']:.4f}")
    print(f"  IoU:  {metrics['iou_mean']:.4f} +/- {metrics['iou_std']:.4f}")
    print("=" * 50)

    # 噪声鲁棒性测试
    if args.noise_test:
        print("\n" + "=" * 50)
        print("Noise Robustness Test")
        print("=" * 50)
        snr_levels = [0, 5, 10, 15, 20]
        noise_results = test_noise_robustness(model, test_dataset, device, snr_levels)

    if args.save_dir:
        print(f"Predictions saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
