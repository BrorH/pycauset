<#
.SYNOPSIS
  Make this PC a build machine for the repository's own pull requests. Run once, as administrator.
.DESCRIPTION
  -Token: from GitHub, Settings > Actions > Runners > New self-hosted runner (valid for an hour).
  Downloads GitHub's runner (it updates itself) and a Python of its own, each checked against the hash below.
  Needs Git and Visual Studio's C++ tools, installed for all users.
  Everything lives in C:\pycauset-ci. Jobs run as the local account `pycauset-ci`, which is not an
  administrator and can write only the runner's folder there.
#>
#Requires -RunAsAdministrator
param([Parameter(Mandatory)][string]$Token)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # (Windows PowerShell downloads many times slower with the bar)
$root = 'C:\pycauset-ci'; $user = 'pycauset-ci'

function Expand-Download([string]$Url, [string]$Sha256, [string]$To) {
    $zip = "$To.zip"
    Write-Host "Downloading $Url (a few minutes, with nothing shown)"
    Invoke-WebRequest $Url -OutFile $zip -UseBasicParsing
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $Sha256) { throw "$Url does not match its known hash" }
    Expand-Archive -Force $zip $To
    Remove-Item $zip
}

function Grant([string]$Path, [string[]]$Rights) {
    icacls $Path @Rights | Out-Null
    if ($LASTEXITCODE) { throw "the rights of $Path could not be set" }
}

# Run again: the runner stops first, and stays registered.
if (Get-ScheduledTask 'PyCauset CI' -ErrorAction SilentlyContinue) { Stop-ScheduledTask 'PyCauset CI' }
Get-Process Runner.Worker, Runner.Listener -ErrorAction SilentlyContinue | Stop-Process -Force

$bytes = New-Object byte[] 24
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$password = [Convert]::ToBase64String($bytes) + 'aA1!'
$secure = ConvertTo-SecureString $password -AsPlainText -Force
if (Get-LocalUser $user -ErrorAction SilentlyContinue) { Set-LocalUser $user -Password $secure }
else { New-LocalUser $user -Password $secure -PasswordNeverExpires -Description 'PyCauset CI jobs' | Out-Null }
# This group may log on as a batch job, which a scheduled task needs; it gives no other write access.
$group = Get-LocalGroup -SID 'S-1-5-32-559'
if (-not (Get-LocalGroupMember $group | Where-Object Name -like "*\$user")) { Add-LocalGroupMember $group $user }

New-Item -ItemType Directory -Force $root, "$root\runner", "$root\hold", "$root\bin" | Out-Null
# Locked before anything is put there: nothing under $root is writable by other accounts. The job's
# account writes the runner's folder only, and never the hook, the agent, or the file that names the hook.
Grant $root '/inheritance:r', '/grant:r', '*S-1-5-32-544:(OI)(CI)F', '*S-1-5-18:(OI)(CI)F', "${user}:(OI)(CI)RX"
Grant $root '/grant', "${env:USERNAME}:RX"
Grant "$root\hold" '/grant', "${env:USERNAME}:(OI)(CI)M"
Copy-Item "$PSScriptRoot\agent.ps1", "$PSScriptRoot\only_ours.ps1" "$root\bin"
Expand-Download 'https://github.com/actions/runner/releases/download/v2.338.2/actions-runner-win-x64-2.338.2.zip' `
    'a1f17aa987fc8158bc7521d284912267a0d01b7c2c4684b33c86783b5e8221cc' "$root\runner"
Expand-Download 'https://www.nuget.org/api/v2/package/python/3.12.10' `
    '0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8' "$root\python"
# (The policy line: a new account may run no script at all, the hook and the jobs' steps included.)
Set-Content "$root\runner\.env" "ACTIONS_RUNNER_HOOK_JOB_STARTED=$root\bin\only_ours.ps1", "PC_PYTHON=$root\python\tools\python.exe", 'PSExecutionPolicyPreference=RemoteSigned'
Push-Location "$root\runner"
if (-not (Test-Path .runner)) {
    & .\config.cmd --unattended --replace --url https://github.com/BrorH/pycauset --token $Token --name bror-pc --labels pycauset-pc
    if ($LASTEXITCODE) { throw 'the runner could not be registered' }
}
Pop-Location

Grant "$root\runner" '/grant', "${user}:(OI)(CI)M"
Grant "$root\runner\.env" '/inheritance:r', '/grant:r', '*S-1-5-32-544:F', "${user}:R"

$run = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -File $root\bin\agent.ps1"
$keep = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -Force 'PyCauset CI' -Action $run -Trigger (New-ScheduledTaskTrigger -AtStartup) -Settings $keep -User $user -Password $password | Out-Null
Start-ScheduledTask 'PyCauset CI'
Start-Sleep 5
if ((Get-ScheduledTask 'PyCauset CI').State -ne 'Running') { throw 'the scheduled task did not start (may the account log on as a batch job?)' }
Write-Host 'Done. The runner goes online once the PC has been quiet for three minutes.'
