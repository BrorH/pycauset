# Release Process

This page describes how PyCauset is released to PyPI, and the rules that keep the
PyPI project within its storage quota.

## The rule: only real releases go to PyPI

PyPI caps the **total** size of a project at 10 GB. Every version ever uploaded counts
toward that limit. Yanking a version does not free space; only deleting it does. One
PyCauset release is about eight wheels (64-bit Linux and Windows, one for each Python the
package supports, `requires-python` 3.10+) plus the sdist; the last releases, with macOS wheels
too, were about 270 MB each. `tools/check_pypi_release.py preflight` shows the actual usage.

In August 2026 the quota filled up because every push to `main` uploaded a new
`0.6.2.devN` build. To make sure that never happens again:

| Action | What happens |
| :-- | :-- |
| Push to `main`, push a tag, open a PR | Nothing is uploaded to PyPI. |
| Publish a GitHub **pre-release** | Wheels are built as downloadable artifacts. Nothing is uploaded. |
| Click **Run workflow** on "Publish to PyPI." in the Actions tab | Same: build-only test run, nothing is uploaded. |
| Push a change to the build to `main`, or **Run workflow** on "Wheels" | Linux and Windows wheels (Python 3.12) are built and tested. Nothing is uploaded. |
| Publish a GitHub **Release** with tag `vX.Y.Z` | Wheels are built and version `X.Y.Z` is uploaded to PyPI. |

The workflow (`.github/workflows/publish.yml`) enforces this with two checks from
`tools/check_pypi_release.py`:

- **Preflight**, before the ~25 minutes of wheel builds: the tag must look like `vX.Y.Z`
  (no `dev`, `rc`, or other suffix), and PyPI must have room for one more release
  below 95% of the quota. It also writes current PyPI usage to the run summary and
  warns above 75%.
- **Verify-dist**, right before upload: every file must be exactly version `X.Y.Z`, and
  the whole upload must be under 450 MB.

## How to release

0. The release's round of [[project/protocols/Docs Dogfooding|Docs Dogfooding]] is merged: one
   new thing built from the documents alone, its guess log fixed in the same PR, and its entry in
   `documentation/dev/DOGFOOD_LOG.md` (which names the kind due next).
1. Make sure CI is green on `main`: `ci.yml` (the suites on Linux and Windows, the C++ tests;
   macOS is not supported in Release 1 and has no job) and the
   sanitizers (`asan.yml`, a separate workflow that does not run for a push of prose only: look
   at the run of the last commit that changed code), the operation atlas has no wrong cells, and `CHANGELOG.md`'s
   Unreleased section has become the new version's section.
2. Check the wheels: the "Wheels" workflow (`.github/workflows/wheels.yml`) builds the Linux
   and Windows wheels for Python 3.12 and runs the engine and block-matrix suites against each
   installed wheel (`tools/test_wheel.py`). It runs on pushes to `main` that change the build
   and by hand (**Run workflow**). "Publish to PyPI." uses the same workflow for every Python
   on Linux and Windows: **Run workflow** on it is a build-only run whose wheels can be
   downloaded from the run's artifacts.
3. Choose the version. The latest release is v0.8.0 (Release 1, 2026-12-15). Release 2 is built
   on the `r2` branch and reaches `main` by a merge before it is released (`release.ps1` works on
   `main` only; merging r2 into main does not publish its docs, `docs.yml`). `CHANGELOG.md`'s
   Unreleased heading takes the number. `release.ps1` takes the next patch version
   unless it is given `-Type minor` / `major` or `-SetVersion`.
4. Create the release in one of these ways:
    - **Helper script** (Windows, from the repo root, needs a clean working tree):
      ```powershell
      .\tools\release.ps1              # next patch version, e.g. 0.7.1 -> 0.7.2
      .\tools\release.ps1 -Type minor  # 0.7.1 -> 0.8.0
      .\tools\release.ps1 -SetVersion 1.0.0
      ```
      The script pushes the tag. If the GitHub CLI (`gh`) is installed it also creates the
      GitHub Release; otherwise it prints the link to create it yourself.
    - **By hand:** `git tag v0.7.2 && git push origin v0.7.2`, then on GitHub go to
      *Releases → Draft a new release*, pick the tag, and click **Publish release**.
5. Watch the "Publish to PyPI." run in the Actions tab, then check
   `pip install --upgrade pycauset` in a fresh virtual environment.
6. The documentation site deploys from the same Release: "publish-docs"
   (`.github/workflows/docs.yml`) builds the docs at the tag and pushes them to GitHub Pages, so
   the site always matches the newest release on PyPI. Pushes to `main` or `r2` never deploy.
   To redeploy (a failed run, or a site-only fix after tagging a patch release), click
   **Run workflow** on "publish-docs" with the newest tag; an older tag is refused, so the site
   never rolls back.

Versions come from the latest git tag (`vX.Y.Z`) through `setuptools_scm` in
scikit-build-core, so there is no version number to edit in the source; untagged commits build
as `X.Y.(Z+1).devN`. Wheels are built with `cibuildwheel` and uploaded with PyPI
Trusted Publishing (OIDC), so no API token is stored in the repository.

## Checking and freeing PyPI space

See the current usage at any time:

```bash
python tools/check_pypi_release.py preflight
```

To free space, delete old versions you no longer need. Dev builds (`X.Y.Z.devN`) are the
first candidates. On pypi.org, go to *Your projects → pycauset → Manage → Releases*, open a
version, and choose **Delete**. Deleting cannot be undone, and a deleted version number can
never be uploaded again. This can only be done in the web interface, not from CI.

If the project genuinely needs more room, PyPI accepts quota increase requests:
<https://docs.pypi.org/project-management/storage-limits#requesting-a-project-size-limit-increase>.

## Reducing the size of each release

Each wheel's size is mostly the engine and its OpenBLAS. The cheapest saving is building for
fewer Python versions (`requires-python` in `pyproject.toml`, which `publish.yml` follows).
