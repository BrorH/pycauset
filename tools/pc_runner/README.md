# The maintainer's PC as a Windows build machine

CI's Windows job runs on the maintainer's PC when it is free, and on GitHub's Windows runner
otherwise. The same steps and tests run in both places. Linux, r2's cache builds and the batch stay on GitHub.

- **Which machine**: `ci.yml`'s `scope` job asks GitHub whether the runner `pycauset-pc` is online and
  idle. Off, busy, or no answer: GitHub's runner. A re-run always goes to GitHub's, so if the PC is
  switched off in the middle of a job, re-run the job.
- **When the PC is free** (`agent.ps1`, every 30 s): 09:00 to 23:00, processor load under 25% and no
  compiler running for three minutes, and nobody holding it. Jobs run below normal
  priority, the tests under the machine guard (`benchmarks/guard.py`).
- **Timing runs**: `hold.ps1 on NAME` before, `hold.ps1 off NAME` after. `on` waits for a running job.
- **Whose code**: only this repository's own branches, pushed by BrorH (`only_ours.ps1`, checked on
  the PC before a job's first step). The repository is public, so this is what keeps a stranger's
  pull request off the PC: a fork can edit `ci.yml`, but not the copy of the rule on the PC. The
  jobs' account is not an administrator and cannot write that copy.

## Setting it up (once)

1. Installed for all users: Git, Python 3.12 with the `py` launcher, sccache on the PATH,
   PowerShell 7, and Visual Studio's C++ tools.
2. GitHub, Settings > Actions > General: require approval for **all external contributors**.
3. A fine-grained token for this repository alone with **Administration: read-only**, saved as the
   Actions secret `PC_RUNNER_READ`. Without it every job goes to GitHub's runner.
4. Settings > Actions > Runners > New self-hosted runner (Windows, x64): download the zip and check
   its SHA-256, then in an administrator PowerShell 7: `tools\pc_runner\setup.ps1 -Token ... -RunnerZip ...`.

To stop: disable the scheduled task `PyCauset CI`. To remove: also delete the runner on GitHub, the
account `pycauset-ci` and `C:\pycauset-ci`.
