# The maintainer's PC as a Windows build machine

The PC compiles the Windows build of a pull request when it is free, about four times faster than
GitHub's runner. GitHub's Windows runner then tests that build, and so does the PC. Everything else stays on GitHub.

- **How** (`ci.yml`): for a pull request that changes what is compiled (anything else is in GitHub's
  compiler cache), `scope` asks GitHub whether the runner `pycauset-pc` is online and idle. If so,
  the job `pc-build` compiles there and the Windows test job waits for its wheel.
- **When it does not deliver** (off, busy, a failed build, switched off half-way): the Windows test job
  compiles by itself, as without a PC. No check depends on the PC.
- **The PC's own tests** (`pc-test`): the same tests also run on the PC, as the check "Windows tests on
  the PC (not required)". It is red when a test fails there. A failure GitHub's machine does not show
  is a finding about real desktops: it goes on the bug list with an owner, never skipped to get green.
- **When the PC is free** (`agent.ps1`, every 30 s): 09:00 to 23:00, processor load under 25% and no
  compiler running for three minutes, and nobody holding it. Jobs run below normal
  priority, the tests under the machine guard (`benchmarks/guard.py`).
- **Timing runs and builds by hand**: `hold.ps1 on NAME` before, `hold.ps1 off NAME` after. `on` waits for
  whoever held the PC before, one at a time, and for a running job; NAME is the thread's own.
- **Whose code**: only this repository's own branches, pushed by BrorH (`only_ours.ps1`, checked on
  the PC before a job's first step). The repository is public, so this is what keeps a stranger's
  pull request off the PC: a fork can edit `ci.yml`, but not the copy of the rule on the PC. The
  jobs' account is not an administrator and cannot write that copy.

## Setting it up (once)

1. Git and Visual Studio's C++ tools, installed for all users.
2. GitHub, Settings > Actions > General: require approval for **all external contributors**.
3. A fine-grained token for this repository alone with **Administration: read-only**, saved as the
   Actions secret `PC_RUNNER_READ`. Without it every job goes to GitHub's runner.
4. Settings > Actions > Runners > New self-hosted runner: copy the token after `--token` (valid for an
   hour), then in an administrator PowerShell: `tools\pc_runner\setup.ps1 -Token ...`.

To stop: disable the scheduled task `PyCauset CI`. To remove: also delete the runner on GitHub, the
account `pycauset-ci` and `C:\pycauset-ci`.
