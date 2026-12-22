"""Move the R2 board's cards to "In progress" when a pull request starts work on them.

Run by .github/workflows/board-status.yml on a pull request. A PR whose description says
"Part of #74" (or "Closes #74", "Fixes #74", "Resolves #74") moves issue #74's card on every
project board that holds it to "In progress", unless it is already there or in "Done".
"Done" needs no help: the board's built-in "Item closed" / "Pull request merged" workflows set it.

Needs PROJECT_TOKEN: a classic token with the `project` scope (GitHub Actions' own token cannot
write to a user's project). Without it the script says so and exits 0, so a missing token never
fails a PR.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

_REFS = re.compile(r"\b(?:part\s+of|close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+#(\d+)", re.IGNORECASE)
_STATUS = "in progress"  # compared without case: the default board says "In Progress"

_ITEMS = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      projectItems(first: 20) {
        nodes {
          id
          fieldValueByName(name: "Status") { ... on ProjectV2ItemFieldSingleSelectValue { name } }
          project {
            id
            title
            field(name: "Status") { ... on ProjectV2SingleSelectField { id options { id name } } }
          }
        }
      }
    }
  }
}
"""

_SET = """
mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
  updateProjectV2ItemFieldValue(input: {projectId: $project, itemId: $item, fieldId: $field,
                                        value: {singleSelectOptionId: $option}}) {
    projectV2Item { id }
  }
}
"""


def _graphql(token: str, query: str, **variables) -> dict:
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.load(response)
    if reply.get("errors"):
        raise RuntimeError(json.dumps(reply["errors"]))
    return reply["data"]


def referenced_issues(text: str) -> list[int]:
    return sorted({int(n) for n in _REFS.findall(text or "")})


def main() -> int:
    token = os.environ.get("PROJECT_TOKEN", "")
    owner, name = os.environ["GITHUB_REPOSITORY"].split("/")
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        body = json.load(f)["pull_request"].get("body") or ""
    issues = referenced_issues(body)
    if not issues:
        print("No 'Part of #N' or closing reference: nothing to move.")
        return 0
    if not token:
        print(f"::warning::PROJECT_TOKEN is not set; issues {issues} were not moved to '{_STATUS}'.")
        return 0
    for number in issues:
        issue = _graphql(token, _ITEMS, owner=owner, name=name, number=number)["repository"]["issue"]
        if issue is None:  # a pull request number, or no such issue
            print(f"#{number}: not an issue")
            continue
        if not issue["projectItems"]["nodes"]:
            print(f"#{number}: on no board the token can see")
        for item in issue["projectItems"]["nodes"]:
            current = (item["fieldValueByName"] or {}).get("name")
            field = item["project"]["field"]
            options = [o["name"] for o in (field or {}).get("options", [])]
            option = next((o["id"] for o in (field or {}).get("options", []) if o["name"].lower() == _STATUS), None)
            if (current or "").lower() in (_STATUS, "done") or option is None:
                print(f"#{number}: left at '{current}' on {item['project']['title']} (options {options})")
                continue
            _graphql(token, _SET, project=item["project"]["id"], item=item["id"], field=field["id"], option=option)
            print(f"#{number}: '{current}' -> '{_STATUS}' on {item['project']['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
