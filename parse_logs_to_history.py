"""从 runs_unet 日志解析 Loss/Val Dice -> history.json，放入 ablation_results/<name>/"""
import os
import re
import json

MAPPING = {
    "log_unet_ch1.txt": "UNet_1ch",
    "log_unet_ch3.txt": "UNet_3ch",
    "log_attn_ch1.txt": "AttUNet_1ch",
    "log_attn_ch3.txt": "AttUNet_3ch",
}
PAT = re.compile(r"Epoch\s+(\d+)\s*\|\s*Loss:\s*([\d.]+)\s*\|\s*Val Dice:\s*([\d.]+)")

for log_name, cfg_name in MAPPING.items():
    log_path = os.path.join("runs_unet", log_name)
    out_dir = os.path.join("ablation_results", cfg_name)
    hist = {"loss": [], "val_dice": []}
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                hist["loss"].append(float(m.group(2)))
                hist["val_dice"].append(float(m.group(3)))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(hist, f)
    print(f"{cfg_name}: {len(hist['loss'])} epochs")
