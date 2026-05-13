"""补全 comparison_table.csv 的 Parameters 列"""
import torch
from models import build_model

CFGS = [
    ("UNet_1ch", "unet", 1),
    ("UNet_3ch", "unet", 3),
    ("AttUNet_1ch", "attention_unet", 1),
    ("AttUNet_3ch", "attention_unet", 3),
]

params_map = {}
for name, mtype, inch in CFGS:
    m = build_model(mtype, in_ch=inch, out_ch=1, base=32)
    params_map[name] = sum(p.numel() for p in m.parameters())
    print(f"{name}: {params_map[name]:,}")

# 读 -> 改 -> 写回
with open("ablation_results/comparison_table.csv") as f:
    lines = f.read().splitlines()
new = [lines[0]]
for line in lines[1:]:
    parts = line.split(",")
    parts[1] = str(params_map[parts[0]])
    new.append(",".join(parts))
with open("ablation_results/comparison_table.csv", "w") as f:
    f.write("\n".join(new))
print("updated comparison_table.csv")
