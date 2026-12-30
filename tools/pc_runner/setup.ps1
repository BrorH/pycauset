<#
.SYNOPSIS
  Make this PC a build machine for the repository's own pull requests. Run once, as administrator.
.DESCRIPTION
  -Token: from GitHub, Settings > Actions > Runners > New self-hosted runner (valid for an hour).
  -RunnerZip: the Windows x64 runner that page links, downloaded and checked against its SHA-256.
  Everything lives in C:\pycauset-ci. Jobs run as the local account `pycauset-ci`, which is not an
  administrator and can write only the runner's folder, its cache and its own profile there.
#>
#Requires -RunAsAdministrator
param([Parameter(Mandatory)][string]$Token, [Parameter(Mandatory)][string]$RunnerZip)
$ErrorActionPreference = 'Stop'
$root = 'C:\pycauset-ci'; $user = 'pycauset-ci'
foreach ($tool in 'git', 'py', 'sccache') { Get-Command $tool | Out-Null }  # (installed for all users: README.md)

$password = [Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(24)) + 'aA1!'
$secure = ConvertTo-SecureString $password -AsPlainText -Force
if (Get-LocalUser $user -ErrorAction SilentlyContinue) { Set-LocalUser $user -Password $secure }
else { New-LocalUser $user -Password $secure -PasswordNeverExpires -Description 'PyCauset CI jobs' | Out-Null }
# This group may log on as a batch job, which a scheduled task needs; it gives no other write access.
$group = Get-LocalGroup -SID 'S-1-5-32-559'
if (-not (Get-LocalGroupMember $group | Where-Object Name -like "*\$user")) { Add-LocalGroupMember $group $user }

New-Item -ItemType Directory -Force $root, "$root\runner", "$root\cache", "$root\hold", "$root\bin" | Out-Null
Copy-Item "$PSScriptRoot\agent.ps1", "$PSScriptRoot\only_ours.ps1" "$root\bin"
Expand-Archive -Force $RunnerZip "$root\runner"
Set-Content "$root\runner\.env" "ACTIONS_RUNNER_HOOK_JOB_STARTED=$root\bin\only_ours.ps1", "SCCACHE_DIR=$root\cache", 'SCCACHE_CACHE_SIZE=20G'
Push-Location "$root\runner"
& .\config.cmd --unattended --replace --url https://github.com/BrorH/pycauset --token $Token --name bror-pc --labels pycauset-pc
if ($LASTEXITCODE) { throw 'the runner could not be registered' }
Pop-Location

# Nothing under $root is writable by other accounts; the job's account writes the runner and the cache
# only, and never the hook, the agent, or the file that names the hook.
icacls $root /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' "${user}:(OI)(CI)RX" | Out-Null
icacls "$root\hold" /grant "${env:USERNAME}:(OI)(CI)M" | Out-Null
icacls $root /grant "${env:USERNAME}:RX" | Out-Null
icacls "$root\cache" /grant "${user}:(OI)(CI)M" | Out-Null
icacls "$root\runner" /grant "${user}:(OI)(CI)M" | Out-Null
icacls "$root\runner\.env" /inheritance:r /grant:r '*S-1-5-32-544:F' "${user}:R" | Out-Null

$run = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -File $root\bin\agent.ps1"
$keep = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -Force 'PyCauset CI' -Action $run -Trigger (New-ScheduledTaskTrigger -AtStartup) -Settings $keep -User $user -Password $password | Out-Null
Start-ScheduledTask 'PyCauset CI'
