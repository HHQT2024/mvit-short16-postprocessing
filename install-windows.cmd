@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
if defined MVIT_PYTHON goto explicit
py -3.10 -m venv .venv
if errorlevel 1 exit /b 1
goto install

:explicit
"%MVIT_PYTHON%" -m venv .venv
if errorlevel 1 exit /b 1

:install
set "PYTHON=%CD%\.venv\Scripts\python.exe"
"%PYTHON%" -c "import struct, sys; assert sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8, 'Use 64-bit Python 3.10'"
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip install --index-url https://download.pytorch.org/whl/cu128 --no-deps torch==2.10.0+cu128 torchvision==0.25.0+cu128
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip install --index-url https://pypi.org/simple -r requirements-win-cu128.txt
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip check
if errorlevel 1 exit /b 1
"%PYTHON%" -c "import torch; assert torch.cuda.is_available() and torch.version.cuda == '12.8', 'NVIDIA CUDA 12.8 is unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
exit /b %ERRORLEVEL%
