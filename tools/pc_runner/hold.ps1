<#
.SYNOPSIS
  Have this PC alone, for timings or a build: `hold.ps1 on NAME`, the work, `hold.ps1 off NAME`.
  NAME is the thread's own. One holder at a time, in the order they asked: `on` waits for the holders
  before it, then until no CI job runs here. Interrupted while waiting, it keeps its place: run it again,
  or `off` to give the place up.
#>
param([Parameter(Mandatory)][ValidateSet('on', 'off')][string]$State, [Parameter(Mandatory)][string]$Name)
$ErrorActionPreference = 'Stop'
$folder = 'C:\pycauset-ci\hold'
$file = "$folder\$Name"
if ($State -eq 'off') { Remove-Item $file; exit 0 }
if (-not (Test-Path $file)) { New-Item $file | Out-Null }
$said = ''
while ($true) {  # (by the time written: Windows gives a file made again soon after its removal the old creation time)
    if (-not (Test-Path $file)) { throw "'$Name' was given up while it waited" }
    $first = Get-ChildItem $folder -File | Sort-Object LastWriteTimeUtc, Name | Select-Object -First 1
    if ($first.Name -eq $Name) { break }
    if ($first.Name -ne $said) { $said = $first.Name; "waiting for '$said', which asked for this PC at $($first.LastWriteTime)" }
    Start-Sleep 5
}
Start-Sleep 35  # (one turn of agent.ps1: the runner is offline, or in a job)
while (Get-Process Runner.Worker -ErrorAction SilentlyContinue) { Start-Sleep 5 }
