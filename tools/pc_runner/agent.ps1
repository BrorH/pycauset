# Keeps GitHub's runner online while this PC is free, and offline otherwise (README.md). CI asks
# GitHub whether the runner is online and idle, and compiles on GitHub's machine when it is not.
# Started by the scheduled task setup.ps1 makes. A job that has begun is never stopped from here.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$calm = 0
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'  # (inherited: compilers and tests give way to the desktop)
while ($true) {
    if (-not (Get-Process Runner.Worker -ErrorAction SilentlyContinue)) {  # (Worker: a job is running)
        $listener = Get-Process Runner.Listener -ErrorAction SilentlyContinue
        $now = Get-Date
        $load = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
        # Another build is a reason to stay away even in its quiet moments (linking, configuring).
        $building = Get-Process ninja, cl -ErrorAction SilentlyContinue
        $held = Get-ChildItem "$root\hold" -File
        # No job starts from 23:00: it is done well before midnight.
        $free = -not $held -and -not $building -and $load -lt 25 -and $now.Hour -ge 9 -and $now.Hour -lt 23
        $calm = if ($free) { $calm + 1 } else { 0 }
        if ($listener -and -not $free) { $listener | Stop-Process -Force }
        elseif (-not $listener -and $calm -ge 6) {  # (free for three minutes)
            Start-Process "$root\runner\run.cmd" -WorkingDirectory "$root\runner" -WindowStyle Hidden
        }
    }
    Start-Sleep 30
}
