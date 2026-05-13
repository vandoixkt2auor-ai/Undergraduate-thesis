"""
合并旧的复杂场景数据集 + 多个PCB场景数据集，用前缀区分避免命名冲突。
- 旧数据: train_XXXX → old_XXXX
- PCB 50cm (air):     train_XXXX → pcb50_XXXX
- PCB 30cm (air30):   train_XXXX → pcb30_XXXX
- PCB 0cm  (banzi):   train_XXXX → pcbtq_XXXX
- PCB zougou:         train_XXXX → pcbzg_XXXX
输出:
  diff256_all_aug_npy/  (原始 + 增强样本)
  mask256_all_npy/      (原始mask，对应原始样本名)
"""
import os
import shutil
import re
import glob

OLD_DATA_ORIG = "diff256_gray01_npy"
OLD_DATA_AUG = "diff256_aug_npy"
OLD_MASK = "mask256_npy"

# PCB 4 场景（aug 目录包含原始 + 增强）
PCB_SOURCES = [
    # (diff_aug_dir, mask_dir, prefix)
    ("diff256_pcb_aug_npy",        "mask256_pcb_npy",        "pcb50"),
    ("diff256_pcb_air30_aug_npy",  "mask256_pcb_air30_npy",  "pcb30"),
    ("diff256_pcb_banzi_aug_npy",  "mask256_pcb_banzi_npy",  "pcbtq"),
    ("diff256_pcb_zougou_aug_npy", "mask256_pcb_zougou_npy", "pcbzg"),
]

OUT_DATA = "diff256_all_aug_npy"
OUT_MASK = "mask256_all_npy"


def copy_with_prefix(src_dir, dst_dir, prefix):
    if not os.path.isdir(src_dir):
        return 0, False
    os.makedirs(dst_dir, exist_ok=True)
    count = 0
    for f in sorted(glob.glob(os.path.join(src_dir, "*.npy"))):
        name = os.path.basename(f)
        new_name = re.sub(r"^train_", f"{prefix}_", name)
        shutil.copy(f, os.path.join(dst_dir, new_name))
        count += 1
    return count, True


def main():
    # 清理输出目录
    for d in [OUT_DATA, OUT_MASK]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    # 旧数据：原始 + aug
    n_old_orig, _ = copy_with_prefix(OLD_DATA_ORIG, OUT_DATA, "old")
    n_old_aug, _ = copy_with_prefix(OLD_DATA_AUG, OUT_DATA, "old")
    m_old, _ = copy_with_prefix(OLD_MASK, OUT_MASK, "old")
    total_data = n_old_orig + n_old_aug
    total_mask = m_old

    print(f"旧数据: 原始 {n_old_orig}, aug {n_old_aug} | mask {m_old}")

    # PCB 4 场景
    for diff_dir, mask_dir, prefix in PCB_SOURCES:
        n_d, ok_d = copy_with_prefix(diff_dir, OUT_DATA, prefix)
        n_m, ok_m = copy_with_prefix(mask_dir, OUT_MASK, prefix)
        status = "✅" if ok_d and ok_m else "⚠️ 跳过"
        print(f"{status} [{prefix}] diff={n_d} ({diff_dir}), mask={n_m} ({mask_dir})")
        total_data += n_d
        total_mask += n_m

    print(f"\n数据集: {OUT_DATA}  总计 {total_data} 个 npy")
    print(f"Mask:   {OUT_MASK}  总计 {total_mask} 个 npy")


if __name__ == "__main__":
    main()
