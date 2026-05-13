# ---------------- 训练Unet / Attention-UNet ----------------
import os
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

from gpr_dataset import GPRDataset, NoAugmentSubset
from models import build_model, DiceLoss, dice_coeff_from_logits


def main():
    DATA_DIR = r"E:\gprMax-master\gprtest_claude\diff256_aug_npy"
    MASK_DIR = r"E:\gprMax-master\gprtest_claude\mask256_npy"

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--model_type", type=str, default="unet",
                        choices=["unet", "attention_unet"])
    parser.add_argument("--in_channels", type=int, default=1, choices=[1, 3])
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (0=disabled)")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--mask_dir", type=str, default=None)
    args = parser.parse_args()

    if args.data_dir:
        DATA_DIR = args.data_dir
    if args.mask_dir:
        MASK_DIR = args.mask_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("runs_unet", exist_ok=True)

    full_ds = GPRDataset(data_dir=DATA_DIR, mask_dir=MASK_DIR,
                         mode='train', augment=True, n_channels=args.in_channels)

    n_val = int(len(full_ds) * 0.2)
    n_train = len(full_ds) - n_val
    train_ds, val_ds_raw = random_split(full_ds, [n_train, n_val])
    val_ds = NoAugmentSubset(val_ds_raw)  # 验证集关闭增强

    print(f"Device: {device} | Model: {args.model_type} | Channels: {args.in_channels}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} (no augment) | Patience: {args.patience}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    model = build_model(model_type=args.model_type, in_ch=args.in_channels,
                        out_ch=1, base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    bce = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    best_dice = -1.0
    no_improve = 0
    save_name = f"best_{args.model_type}_ch{args.in_channels}.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).float().unsqueeze(1)

            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = bce(logits, y) + dice_loss(logits, y)

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss += loss.item()

        avg_loss = train_loss / len(train_loader)
        current_lr = opt.param_groups[0]['lr']
        scheduler.step()

        # ---- Validation ----
        model.eval()
        val_dice = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device).unsqueeze(1)

                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    logits = model(x)

                val_dice += dice_coeff_from_logits(logits, y).item()

        avg_dice = val_dice / len(val_loader)
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Val Dice: {avg_dice:.4f} | LR: {current_lr:.2e}")

        if avg_dice > best_dice:
            best_dice = avg_dice
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': args.model_type,
                'in_channels': args.in_channels,
                'base': args.base,
                'epoch': epoch,
                'best_dice': best_dice,
            }, os.path.join("runs_unet", save_name))
            print(f"  Saved Best Model (Dice: {best_dice:.4f}) -> {save_name}")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch} (no improve for {args.patience} epochs)")
                break

    print(f"\nTraining complete. Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
