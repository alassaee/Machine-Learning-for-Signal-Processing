@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement Python absent. Voir la section Setup du README.
  pause
  exit /b 1
)
echo Garde cette fenetre ouverte pendant le test. Arret avec Ctrl+C.
".venv\Scripts\python.exe" scripts\listening_test.py --ridge --admin-port 8771 --open
if errorlevel 1 pause
