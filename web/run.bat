@echo off
rem builds a program as a page in WSL and shows it in the browser: web\run.bat program.cpp [web/build.py options]
rem Visual Studio: Tools, External Tools, Command = this file, Arguments = "$(ItemPath)"
setlocal
rem no file is open in Visual Studio: the program is looked for from the folder this was started in
if "%~1"=="" (set "app=%CD%") else set "app=%~f1"
set "app=%app:\=/%"
wsl --cd "%~dp0." -- bash ./run.sh "%app%" %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 pause
