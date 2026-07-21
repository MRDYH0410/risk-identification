@echo off
setlocal
cd /d "%~dp0\..\.."
python -m identification.stats_performance
if errorlevel 1 (
  echo.
  echo Analysis failed. Review the error message above.
  pause
  exit /b 1
)
echo.
echo Analysis completed. Outputs are in identification\stats_performance\output\
pause
