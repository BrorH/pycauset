<#
.SYNOPSIS
  Keep CI off this PC during a timing run: `hold.ps1 on NAME`, the timings, `hold.ps1 off NAME`.
  `on` returns once no CI job runs here (at most one job's length); each run holds under its own NAME.
#>
param([Parameter(Mandatory)][ValidateSet('on', 'off')][string]$State, [Parameter(Mandatory)][string]$Name)
$ErrorActionPreference = 'Stop'
$file = "C:\pycauset-ci\hold\$Name"
if ($State -eq 'off') { Remove-Item $file; exit 0 }
New-Item -Force $file | Out-Null
Start-Sleep 35  # (one turn of agent.ps1: the runner is offline, or in a job)
while (Get-Process Runner.Worker -ErrorAction SilentlyContinue) { Start-Sleep 5 }
