"""
可视化PCB模型的预测效果 - 高/中/低Dice样本对比
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

from gpr_dataset import GPRDataset
from models import build_model, dice_score


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model('unet', in_ch=1, out_ch=1, base=32).to(device)
    ckpt = torch.load('runs_unet/best_unet_ch1.pth', map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    ds = GPRDataset('diff256_pcb_npy', 'mask256_pcb_npy',
                    mode='test', augment=False, n_channels=1)

    dices = []
    with torch.no_grad():
        for i in range(len(ds)):
            img, mask = ds[i]
            pred = torch.sigmoid(model(img.unsqueeze(0).to(device)))
            d = dice_score(pred[0], mask.unsqueeze(0).float().to(device)).item()
            dices.append(d)

    dices = np.array(dices)
    sorted_idx = np.argsort(dices)
    top3 = sorted_idx[-3:][::-1]
    mid3 = sorted_idx[len(sorted_idx) // 2 - 1: len(sorted_idx) // 2 + 2]
    bot3 = sorted_idx[:3]

    groups = [(top3, '高Dice'), (mid3, '中Dice'), (bot3, '低Dice')]

    fig, axes = plt.subplots(9, 4, figsize=(16, 32))
    row = 0
    for group, label in groups:
        for idx in group:
            img, mask = ds[idx]
            with torch.no_grad():
                pred = torch.sigmoid(model(img.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
            pred_bin = (pred > 0.5).astype(np.float32)
            img_np = img.squeeze().numpy()
            mask_np = mask.numpy()
            d = dices[idx]
            fname = os.path.basename(ds.data_files[idx])

            axes[row][0].imshow(img_np, cmap='gray')
            axes[row][0].set_title(f'{label}: {fname}\n输入(包络)')
            axes[row][1].imshow(mask_np, cmap='gray')
            axes[row][1].set_title('真实Mask')
            axes[row][2].imshow(pred, cmap='jet', vmin=0, vmax=1)
            axes[row][2].set_title(f'预测概率(Dice={d:.3f})')
            overlay = np.stack([img_np] * 3, axis=-1)
            overlay[pred_bin > 0] = [1, 0, 0]
            overlay[mask_np > 0] = [0, 1, 0]
            axes[row][3].imshow(overlay)
            axes[row][3].set_title('叠加(绿=真 红=预)')
            row += 1

    plt.tight_layout()
    plt.savefig('model_predictions_overview.png', dpi=100)
    print('已保存: model_predictions_overview.png')
    print(f'Dice分布: mean={dices.mean():.3f}, median={np.median(dices):.3f}')
    print(f'  >=0.8: {(dices >= 0.8).sum()}/100')
    print(f'  >=0.5: {(dices >= 0.5).sum()}/100')
    print(f'  >=0.3: {(dices >= 0.3).sum()}/100')


if __name__ == '__main__':
    main()
