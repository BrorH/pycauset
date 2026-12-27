#!/usr/bin/env bash
# Land a workflow's own commit on r2 through a pull request (catalog.yml, batch-bench.yml).
#
#     tools/bot_pr.sh BRANCH "TITLE"     # HEAD: one commit on top of origin/r2
#
# r2 takes no direct push: its ruleset requires "R2 rules", "Layer guards", "Bror's sign-off" and "tests" to pass,
# with no bypass for anyone. So a workflow that commits to r2 (a rebuilt page, the benchmark database's
# runs) pushes its commit to BRANCH, opens a PR into r2, starts the required checks on it, and
# squash-merges it when all pass. The checks are started with workflow_dispatch because a PR
# opened with the workflow's GITHUB_TOKEN starts no pull_request workflow (GitHub's rule against
# loops); pr-rules.yml, layer-guards.yml and ci.yml take `pr` as an input for this. Nothing is skipped: a
# check that fails leaves the PR open and this script fails, so the run is red and the PR says why.
# Needs the repository setting "Allow GitHub Actions to create and approve pull requests" (Settings >
# Actions > General), GH_TOKEN and REPO, and the permissions contents: write, pull-requests: write, actions: write.
set -euo pipefail
branch=$1
title=$2
body="Opened by the workflow run ${RUN_URL:-(unknown)}: its own commit, landed through the required checks."
sha=$(git rev-parse HEAD)
git push -q -f origin "HEAD:refs/heads/$branch"
pr=$(gh api "repos/$REPO/pulls" -f title="$title" -f head="$branch" -f base=r2 -f body="$body" --jq .number) || {
    echo "::error::no PR for $branch: the commit is kept on that branch, not on r2. If the answer above is \"not permitted to create or approve pull requests\", turn on Settings > Actions > General > \"Allow GitHub Actions to create and approve pull requests\""
    exit 1
}
echo "PR #$pr: $title"
for wf in pr-rules.yml layer-guards.yml bror-signoff.yml ci.yml; do
    gh workflow run "$wf" --repo "$REPO" --ref "$branch" -f pr="$pr"
done
# The required checks, as the four commit statuses GitHub counts on such a PR (each workflow writes its own;
# "Bror's sign-off" pending: a workflow's own commit holds no exception, so waiting for him stops it too):
# merge when all pass, stop when one fails (about 20 min at most).
for _ in $(seq 1 60); do
    sleep 20
    states=$(gh api "repos/$REPO/commits/$sha/status?per_page=100" --jq '[.statuses[]
        | select(.context | IN("R2 rules", "Layer guards", "Bror'"'"'s sign-off", "tests"))
        | {context, state: (if .context != "tests" and .state == "pending" then "failure" else .state end)}]')
    failed=$(jq -r '[.[] | select(.state == "failure" or .state == "error") | .context] | join(", ")' <<<"$states")
    if [ -n "$failed" ]; then
        echo "::error::PR #$pr: $failed did not pass; the PR stays open"; exit 1
    fi
    if [ "$(jq '[.[] | select(.state == "success")] | length' <<<"$states")" = 4 ]; then
        gh api -X PUT "repos/$REPO/pulls/$pr/merge" -f merge_method=squash -f sha="$sha" \
            -f commit_title="$title" -f commit_message="" > /dev/null
        gh api -X DELETE "repos/$REPO/git/refs/heads/$branch" > /dev/null || true
        echo "PR #$pr merged"; exit 0
    fi
done
echo "::error::PR #$pr: the required checks did not finish in time; the PR stays open"; exit 1
