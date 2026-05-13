@echo off
chcp 65001 >nul
echo ========================================
echo 自动安装 gprtest_claude 项目依赖
echo ========================================
echo.

echo [1/4] 检测 CUDA 版本...
nvcc --version 2>nul | findstr "release" >nul
if %errorlevel%==0 (
    for /f "tokens=5 delims=, " %%a in ('nvcc --version ^| findstr "release"') do set CUDA_VER=%%a
    echo 检测到 CUDA 版本: !CUDA_VER!
) else (
    echo 未检测到 CUDA，将安装 CPU 版本
    set CUDA_VER=cpu
)

echo.
echo [2/4] 升级 pip...
python -m pip install --upgrade pip

echo.
echo [3/4] 安装基础库和数据处理库...
pip install numpy scipy h5py opencv-python tqdm matplotlib scikit-learn pillow

echo.
echo [4/4] 安装深度学习框架 (PyTorch)...
if "%CUDA_VER%"=="cpu" (
    pip install torch torchvision
) else (
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

echo.
echo ========================================
echo ✅ 安装完成！
echo ========================================
echo.
echo 验证安装：
python -c "import numpy, scipy, h5py, cv2, tqdm, torch; print('✅ 所有库导入成功！'); print(f'PyTorch 版本: {torch.__version__}'); print(f'CUDA 可用: {torch.cuda.is_available()}')"

pause
