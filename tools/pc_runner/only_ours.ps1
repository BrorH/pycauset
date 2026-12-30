# The runner's pre-job hook (ACTIONS_RUNNER_HOOK_JOB_STARTED): any exit but 0 and GitHub's job does
# not run here. It is the copy setup.ps1 put on the PC, which the runner's account cannot write, so
# no pull request can change the rule that judges it. The event file is written by GitHub.
$ErrorActionPreference = 'Stop'
$repo = 'BrorH/pycauset'
$pr = (Get-Content -Raw $env:GITHUB_EVENT_PATH | ConvertFrom-Json).pull_request
$ours = $env:GITHUB_REPOSITORY -ceq $repo -and $env:GITHUB_EVENT_NAME -ceq 'pull_request' -and
        $env:GITHUB_ACTOR -ceq 'BrorH' -and $pr.head.repo.full_name -ceq $repo
if (-not $ours) {
    Write-Host "refused: this PC runs only $repo's own branches, pushed by BrorH (actor $env:GITHUB_ACTOR, from $($pr.head.repo.full_name))"
    exit 1
}
exit 0
