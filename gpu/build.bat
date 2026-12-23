@echo off
REM Build the CUDA Haar benchmark on this machine.
REM Adjust the two paths if the toolchain moves.
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
set NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe

call "%VCVARS%" >nul
"%NVCC%" -O3 -arch=sm_89 "%~dp0haar_gpu.cu" -o "%~dp0haar_gpu.exe"
