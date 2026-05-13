#!/bin/bash

echo "========================================"
echo "自动安装 gprtest_claude 项目依赖"
echo "========================================"
echo

echo "[1/3] 升级 pip..."
python -m pip install --upgrade pip

echo
echo "[2/3] 安装基础库和数据处理库..."
pip install numpy scipy h5py opencv-python tqdm matplotlib scikit-learn pillow

echo
echo "[3/3] 安装深度学习框架 (PyTorch)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

echo
echo "========================================"
echo "✅ 安装完成！"
echo "========================================"
echo

echo "验证安装："
python -c "import numpy, scipy, h5py, cv2, tqdm, torch; print('所有库导入成功！')"
