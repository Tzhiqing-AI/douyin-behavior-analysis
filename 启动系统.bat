@echo off
chcp 936 >nul
cd /d "%~dp0"
title ��������Ƶ�Ƽ����û���Ϊ����ϵͳ
echo ============================================================
echo   ��������ϵͳ������رմ˴���
echo   ���ʵ�ַ:  http://127.0.0.1:8000
echo   ֹͣ����:  �� Ctrl+C
echo ============================================================
echo.
"D:\miniconda3\envs\TeamWork\python.exe" -m uvicorn webService.api:app --host 127.0.0.1 --port 8000
echo.
echo [��ʾ] �������˳����˳���: %ERRORLEVEL%
echo ��������رմ��ڡ�
pause >nul
