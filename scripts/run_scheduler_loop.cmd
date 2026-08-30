@echo off
REM Continuous supervisor for the QuantAlgo paper-trading scheduler.
REM Launched at logon (no admin needed) by a hidden .vbs in the Windows Startup
REM folder; the loop relaunches run_scheduler.py ~30s after it ever exits, so a
REM crash auto-restarts. A dashboard/CLI "Stop" exits the process and the loop
REM brings it back PAUSED (idle) -- so Stop stays effective until you Resume.
REM To fully disable: delete the .vbs from the Startup folder and kill python.exe.
cd /d C:\QuantAlgo2
:loop
"C:\QuantAlgo2\.venv\Scripts\python.exe" "C:\QuantAlgo2\scripts\run_scheduler.py"
ping -n 31 127.0.0.1 >nul
goto loop
