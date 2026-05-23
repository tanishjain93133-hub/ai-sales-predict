@echo off
title AETHER Git Uploader
color 0A
cls
echo ===================================================
echo             AETHER GIT PROJECT UPLOADER            
echo ===================================================
echo.
echo This script will help you push your AI Sales Forecasting
echo Dashboard to your GitHub repository TanisJain93133-hub.
echo.
echo PREREQUISITE: Ensure you have installed Git!
echo If you haven't, run: winget install --id Git.Git -e
echo in Command Prompt and restart your shell first.
echo.
echo ===================================================
echo.

set /p repo_url="Enter your GitHub Repository URL (e.g., https://github.com/tanishjain93133-hub/ai-sales-forecasting-dashboard.git): "

if "%repo_url%"=="" (
    echo.
    color 0C
    echo ERROR: You must provide a valid repository URL!
    pause
    exit /b
)

echo.
echo [1/5] Initializing local Git repository...
git init
if %errorlevel% neq 0 (
    echo.
    color 0C
    echo ERROR: Git is not installed or not in PATH! Please install Git first.
    pause
    exit /b
)

echo.
echo [2/5] Staging project files...
git add .

echo.
echo [3/5] Committing changes...
git commit -m "Initial commit: AI Sales Forecasting Dashboard with dynamic INR/USD formatting and live data editing"

echo.
echo [4/5] Configuring remote origin...
git branch -M main
git remote remove origin >nul 2>&1
git remote add origin %repo_url%

echo.
echo [5/5] Pushing files to GitHub...
echo (A login or browser window might pop up to authenticate with GitHub)
git push -u origin main

if %errorlevel% eq 0 (
    echo.
    echo ===================================================
    echo SUCCESS: Project pushed successfully to GitHub!
    echo ===================================================
) else (
    echo.
    color 0C
    echo ERROR: Failed to push to repository. Please verify your URL and permissions.
)

pause
