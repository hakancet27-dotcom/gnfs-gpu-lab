@echo off
setlocal
cd /d "%~dp0"
title GNFS GPU Lab (127.0.0.1:8795)

netstat -ano | findstr ":8795 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [GNFS GPU Lab] Sunucu zaten 127.0.0.1:8795 uzerinde calisiyor. Tarayici aciliyor...
    start "" "http://127.0.0.1:8795"
    exit /b 0
)

echo [GNFS GPU Lab] FastAPI sunucusu baslatiliyor: http://127.0.0.1:8795
echo [GNFS GPU Lab] Durdurmak icin bu pencerede Ctrl+C tusuna basin.
start "" cmd /c "timeout /t 2 /nobreak >nul & start "" "http://127.0.0.1:8795""
python run.py
if errorlevel 1 (
    echo.
    echo [HATA] Sunucu baslatilamadi. Python ve bagimliliklari kontrol edin.
    pause
)
