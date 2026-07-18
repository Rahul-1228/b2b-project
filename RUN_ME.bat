@echo off
echo ================================================
echo   B2B Lead Scoring - Windows Setup Script
echo ================================================
echo.

echo [1/3] Installing required libraries...
pip install -r requirements.txt
echo.

echo [2/3] Running the Streamlit dashboard...
streamlit run dashboard.py
echo.

echo [3/3] The dashboard should open in your browser automatically.
echo.
echo ================================================
echo   DONE! The application is running.
echo ================================================
pause
