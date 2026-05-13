#!/bin/bash
# 训练4个模型变体：UNet/Attention-UNet x 1ch/3ch
set -e

DATA=diff256_all_aug_npy
MASK=mask256_all_npy
EPOCHS=100
BATCH=8
LR=1e-3
BASE=32
PATIENCE=15

echo "=== [1/4] UNet 1-channel ==="
/e/py/python.exe 5_train_unet.py --data_dir $DATA --mask_dir $MASK \
    --epochs $EPOCHS --batch $BATCH --lr $LR --base $BASE \
    --model_type unet --in_channels 1 --patience $PATIENCE 2>&1 | tee runs_unet/log_unet_ch1.txt | tail -3

echo "=== [2/4] UNet 3-channel ==="
/e/py/python.exe 5_train_unet.py --data_dir $DATA --mask_dir $MASK \
    --epochs $EPOCHS --batch $BATCH --lr $LR --base $BASE \
    --model_type unet --in_channels 3 --patience $PATIENCE 2>&1 | tee runs_unet/log_unet_ch3.txt | tail -3

echo "=== [3/4] Attention-UNet 1-channel ==="
/e/py/python.exe 5_train_unet.py --data_dir $DATA --mask_dir $MASK \
    --epochs $EPOCHS --batch $BATCH --lr $LR --base $BASE \
    --model_type attention_unet --in_channels 1 --patience $PATIENCE 2>&1 | tee runs_unet/log_attn_ch1.txt | tail -3

echo "=== [4/4] Attention-UNet 3-channel ==="
/e/py/python.exe 5_train_unet.py --data_dir $DATA --mask_dir $MASK \
    --epochs $EPOCHS --batch $BATCH --lr $LR --base $BASE \
    --model_type attention_unet --in_channels 3 --patience $PATIENCE 2>&1 | tee runs_unet/log_attn_ch3.txt | tail -3

echo "=== 全部训练完成 ==="
