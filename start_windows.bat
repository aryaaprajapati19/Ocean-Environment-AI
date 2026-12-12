@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
  set "PYTHON=py -3"
) else (
  set "PYTHON=python"
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  %PYTHON% -m venv .venv
  if errorlevel 1 goto :fail
)
echo Installing / updating Python requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
echo Starting Aryaa Prajapati's Ocean Environment AI Streamlit App...
".venv\Scripts\python.exe" -m streamlit run app.py
goto :end
:fail
echo Something went wrong. Make sure Python 3.11+ is installed.
pause
:end
endlocal
