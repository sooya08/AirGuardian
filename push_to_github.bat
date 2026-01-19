@echo off
echo ========================================================
echo       UPLOADING TO GITHUB - ACTION REQUIRED
echo ========================================================
echo.
echo A window will pop up asking you to Sign In to GitHub.
echo Please look for it and click "Sign in with your browser".
echo.
git push -u origin main
echo.
echo ========================================================
echo If you see "Everything up-to-date" or "branch main set up",
echo then it worked! Check your GitHub page now.
echo ========================================================
pause
