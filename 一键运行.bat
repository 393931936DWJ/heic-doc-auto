@echo off
chcp 65001 >nul
title HEIC 资料图自动处理
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo   [X] 没有找到 Python。
    echo       请先安装 Python 3.9 或更高版本： https://www.python.org/downloads/
    echo       安装时务必勾选 "Add Python to PATH"
    echo.
    pause
    exit /b 1
)

python -c "import PIL, cv2, numpy, pillow_heif" >nul 2>nul
if errorlevel 1 (
    echo.
    echo   首次运行，正在安装所需组件，大约 1-2 分钟，请稍等...
    echo.
    python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo.
        echo   [!] 组件安装失败，请检查网络后重试，或手动执行：
        echo       python -m pip install -r requirements.txt
        echo.
        pause
        exit /b 1
    )
)

python heic_doc_auto.py %*

echo.
pause
