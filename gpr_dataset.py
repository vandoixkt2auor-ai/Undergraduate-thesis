import os
import re
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.signal import hilbert
import cv2


class GPRDataset(Dataset):
    def __init__(self, data_dir, mask_dir, mode='train', augment=True, n_channels=1,
                 file_list=None):
        """
        Args:
            data_dir: B-scan npy 文件夹路径
            mask_dir: Mask npy 文件夹路径
            mode: 'train' 或 'val' 或 'test'
            augment: 是否启用数据增强 (训练集True, 验证/测试集False)
            n_channels: 1 = 仅包络 (原始行为), 3 = B-scan + 包络 + 瞬时相位
            file_list: 可选，直接指定文件路径列表 (用于手动 train/val 分割)
        """
        if file_list is not None:
            self.data_files = file_list
        else:
            self.data_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        self.mask_dir = mask_dir
        self.mode = mode
        self.augment = augment
        self.n_channels = n_channels
        self.need_transpose = False

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        # 1. 读取路径
        d_path = self.data_files[idx]
        filename = os.path.basename(d_path)

        # 尝试匹配 Mask 文件名
        m_path = os.path.join(self.mask_dir, filename)
        if not os.path.exists(m_path):
            m_path = os.path.join(self.mask_dir, filename.replace("_A.npy", ".npy"))
        if not os.path.exists(m_path):
            m_path = os.path.join(self.mask_dir, filename.replace("_aug.npy", ".npy"))
        if not os.path.exists(m_path):
            # 剥离 _aug, _aug1, _aug2, ... 后缀
            stripped = re.sub(r"_aug\d*\.npy$", ".npy", filename)
            m_path = os.path.join(self.mask_dir, stripped)

        # 2. 加载数据
        image = np.load(d_path).astype(np.float32)
        mask = np.load(m_path).astype(np.float32)

        # 3. 方向修正
        if self.need_transpose:
            image = image.T

        # 4. Hilbert 变换 (只计算一次)
        analytic_signal = hilbert(image, axis=0)
        envelope = np.abs(analytic_signal)
        envelope = (envelope - envelope.min()) / (envelope.max() - envelope.min() + 1e-8)

        if self.n_channels == 3:
            # Channel 0: 原始 B-scan 归一化
            bscan_norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
            # Channel 1: Hilbert 包络 (已计算)
            # Channel 2: 瞬时相位 [-pi, pi] -> [0, 1]
            inst_phase = np.angle(analytic_signal)
            phase_norm = (inst_phase + np.pi) / (2 * np.pi)
            # 堆叠为 (3, H, W)
            data = np.stack([bscan_norm, envelope, phase_norm], axis=0)
        else:
            # 原始行为: 仅包络 (H, W)
            data = envelope

        # 5. 数据增强 (仅训练模式)
        if self.mode == 'train' and self.augment:
            if self.n_channels == 3:
                for c in range(3):
                    noise = np.random.normal(0, 0.05, data[c].shape)
                    speckle = np.random.randn(*data[c].shape) * 0.05 * data[c]
                    data[c] = np.clip(data[c] + noise + speckle, 0, 1)
                if np.random.rand() > 0.5:
                    data = data[:, :, ::-1].copy()
                    mask = np.fliplr(mask).copy()
            else:
                noise = np.random.normal(0, 0.05, data.shape)
                speckle = np.random.randn(*data.shape) * 0.05 * data
                data = np.clip(data + noise + speckle, 0, 1)
                if np.random.rand() > 0.5:
                    data = np.fliplr(data).copy()
                    mask = np.fliplr(mask).copy()

        # 6. Mask 膨胀
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)

        # 7. 转为 Tensor
        if self.n_channels == 3:
            img_tensor = torch.from_numpy(data.copy()).float()  # [3, H, W]
        else:
            img_tensor = torch.from_numpy(data.copy()).unsqueeze(0).float()  # [1, H, W]
        mask_tensor = torch.from_numpy(mask_dilated).long()

        return img_tensor, mask_tensor


class NoAugmentSubset(torch.utils.data.Dataset):
    """包装 Subset，强制关闭数据增强（用于验证集）"""
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        # 临时关闭增强
        ds = self.subset.dataset
        orig_augment = ds.augment
        orig_mode = ds.mode
        ds.augment = False
        ds.mode = 'val'
        item = self.subset[idx]
        ds.augment = orig_augment
        ds.mode = orig_mode
        return item


# ================= 测试代码 =================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt

    D_DIR = r"E:\gprMax-master\gprtest_claude\diff256_aug_npy"
    M_DIR = r"E:\gprMax-master\gprtest_claude\mask256_npy"

    # 测试 1 通道
    ds1 = GPRDataset(D_DIR, M_DIR, mode='train', n_channels=1)
    img1, msk1 = ds1[0]
    print(f"1-ch: Image={img1.shape}, Mask={msk1.shape}")

    # 测试 3 通道
    ds3 = GPRDataset(D_DIR, M_DIR, mode='train', n_channels=3)
    img3, msk3 = ds3[0]
    print(f"3-ch: Image={img3.shape}, Mask={msk3.shape}")

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(img1.squeeze().numpy(), cmap='jet')
    axes[0].set_title("1ch: Envelope")
    axes[1].imshow(img3[0].numpy(), cmap='gray')
    axes[1].set_title("3ch-0: B-scan")
    axes[2].imshow(img3[1].numpy(), cmap='jet')
    axes[2].set_title("3ch-1: Envelope")
    axes[3].imshow(img3[2].numpy(), cmap='hsv')
    axes[3].set_title("3ch-2: Phase")
    axes[4].imshow(msk3.numpy(), cmap='gray')
    axes[4].set_title("Mask")
    plt.tight_layout()
    plt.show()
