"""
GPR训练数据增强程序
支持：翻转、噪声、缩放、平移、希尔伯特变换等增强方法
"""
import os
import numpy as np
from pathlib import Path
import argparse
from scipy.signal import hilbert


def add_noise(data, noise_level=0.02):
    """添加高斯噪声"""
    noise = np.random.randn(*data.shape) * noise_level * np.std(data)
    return data + noise


def horizontal_flip(data):
    """水平翻转"""
    return np.fliplr(data)


def amplitude_scale(data, scale_range=(0.8, 1.2)):
    """幅度缩放"""
    scale = np.random.uniform(*scale_range)
    return data * scale


def time_shift(data, max_shift=5):
    """时间轴平移"""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift > 0:
        return np.pad(data, ((shift, 0), (0, 0)), mode='edge')[:-shift, :]
    elif shift < 0:
        return np.pad(data, ((0, -shift), (0, 0)), mode='edge')[-shift:, :]
    return data


def trace_shift(data, max_shift=3):
    """道平移"""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift > 0:
        return np.pad(data, ((0, 0), (shift, 0)), mode='edge')[:, :-shift]
    elif shift < 0:
        return np.pad(data, ((0, 0), (0, -shift)), mode='edge')[:, -shift:]
    return data


def hilbert_transform(data, mode='envelope'):
    """希尔伯特变换增强
    mode: 'envelope' (瞬时振幅) 或 'imaginary' (虚部)
    """
    analytic = hilbert(data, axis=0)
    if mode == 'envelope':
        return np.abs(analytic)
    elif mode == 'imaginary':
        return np.imag(analytic)
    return data


def augment_sample(data, aug_config):
    """对单个样本应用增强 - 只增强输入数据"""
    aug_data = data.copy()

    # 翻转（只对数据）
    if aug_config.get('flip', False):
        aug_data = horizontal_flip(aug_data)

    # 噪声
    if aug_config.get('noise', 0) > 0:
        aug_data = add_noise(aug_data, aug_config['noise'])

    # 幅度缩放
    if aug_config.get('amp_scale', False):
        aug_data = amplitude_scale(aug_data)

    # 时间平移（只对数据）
    if aug_config.get('time_shift', 0) > 0:
        shift = aug_config['time_shift']
        aug_data = time_shift(aug_data, shift)

    # 道平移（只对数据）
    if aug_config.get('trace_shift', 0) > 0:
        shift = aug_config['trace_shift']
        aug_data = trace_shift(aug_data, shift)

    # 希尔伯特变换
    if aug_config.get('hilbert', None):
        aug_data = hilbert_transform(aug_data, aug_config['hilbert'])

    return aug_data


def main():
    parser = argparse.ArgumentParser(description='GPR数据增强')
    parser.add_argument('--data_dir', default='diff256_gray01_npy', help='输入数据目录')
    parser.add_argument('--out_data', default='diff256_aug_npy', help='输出数据目录')
    parser.add_argument('--aug_per_sample', type=int, default=1, help='每个样本增强数量')
    parser.add_argument('--flip', action='store_true', help='启用翻转')
    parser.add_argument('--noise', type=float, default=0.02, help='噪声强度')
    parser.add_argument('--amp_scale', action='store_true', help='启用幅度缩放')
    parser.add_argument('--time_shift', type=int, default=3, help='时间平移最大值')
    parser.add_argument('--trace_shift', type=int, default=2, help='道平移最大值')
    parser.add_argument('--hilbert', choices=['envelope', 'imaginary'], help='希尔伯特变换模式')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_data_dir = Path(args.out_data)

    out_data_dir.mkdir(exist_ok=True)

    aug_config = {
        'flip': args.flip,
        'noise': args.noise,
        'amp_scale': args.amp_scale,
        'time_shift': args.time_shift,
        'trace_shift': args.trace_shift,
        'hilbert': args.hilbert
    }

    data_files = sorted(data_dir.glob('*.npy'))
    print(f"找到 {len(data_files)} 个样本")

    for data_file in data_files:
        data = np.load(data_file)

        # 生成增强
        for i in range(args.aug_per_sample):
            aug_data = augment_sample(data, aug_config)
            # 如果只生成一个，命名为 _aug.npy；否则 _aug1.npy, _aug2.npy
            if args.aug_per_sample == 1:
                aug_name = data_file.stem + '_aug.npy'
            else:
                aug_name = data_file.stem + f'_aug{i+1}.npy'
            np.save(out_data_dir / aug_name, aug_data)

        print(f"✅ {data_file.name} -> {args.aug_per_sample} 个增强样本")

    total = len(data_files) * args.aug_per_sample
    print(f"\n完成！总计 {total} 个增强样本")


if __name__ == '__main__':
    main()
