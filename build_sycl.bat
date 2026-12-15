@echo off
rem Build the SYCL engine + dequant validation for Intel Arc B580 (Xe2, Level Zero).
rem Sets oneAPI + MSVC env, then compiles with icx -fsycl.
setlocal
set "PATH=C:\Windows\System32;C:\Windows;%PATH%"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul 2>&1
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\source\qwen4_fast
set "ICX=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\icx.exe"

"%ICX%" -fsycl -O3 -std=c++17 -Icsrc csrc/sycl/engine_sycl.cpp     -o qwen4_fast_sycl.exe
if errorlevel 1 ( echo === engine build FAILED & exit /b 1 )

"%ICX%" -fsycl -O3 -std=c++17 -Icsrc csrc/sycl/test_dequant.cpp    -o test_dequant.exe
if errorlevel 1 ( echo === test_dequant build FAILED & exit /b 1 )

echo === build OK: qwen4_fast_sycl.exe + test_dequant.exe
exit /b 0