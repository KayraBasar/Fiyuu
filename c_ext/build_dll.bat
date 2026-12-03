@echo off
setlocal EnableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%"

echo [Fiyuu] Compiling win_control.c ...

where gcc >nul 2>nul
if not errorlevel 1 (
    echo [Fiyuu] Found GCC, building win_control.dll ...
    gcc -shared -O2 -o "%SCRIPT_DIR%win_control.dll" "%SCRIPT_DIR%win_control.c" -luser32 -lshell32
    if not errorlevel 1 (
        echo [OK] win_control.dll built with GCC.
        popd
        exit /b 0
    )
)

set "VCVARS="
for %%E in (Community Professional Enterprise BuildTools) do (
    if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
    )
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
    )
)

if defined VCVARS (
    echo [Fiyuu] Found MSVC: "!VCVARS!"
    set "VSCMD_START_DIR=%SCRIPT_DIR%"
    call "!VCVARS!" >nul
    pushd "%SCRIPT_DIR%"
    cl /nologo /O2 /LD "%SCRIPT_DIR%win_control.c" /Fe:"%SCRIPT_DIR%win_control.dll" user32.lib shell32.lib
    if not errorlevel 1 (
        del /q "%SCRIPT_DIR%win_control.obj" "%SCRIPT_DIR%win_control.exp" "%SCRIPT_DIR%win_control.lib" 2>nul
        echo [OK] win_control.dll built with MSVC.
        popd
        exit /b 0
    )
    popd
)

echo [WARN] No C compiler found.
popd
exit /b 1
