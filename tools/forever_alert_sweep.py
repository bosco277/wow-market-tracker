"""Failure alerts for the Forever jobs that another job starts (v0.7.78).

The workflow "Forever failure alert" runs when a watched job completes, but GitHub does not start it after a run that was started by another workflow. That is how
tools/forever_clock.py starts the daily jobs and how the fetch starts the quick derive, so their failures would pass unnoticed. This script runs inside "Hourly Auction Extractor"
every 30 minutes instead, looks at the newest finished run of each of those jobs on main, and does what the alert does: open the issue "Forever job failed: <job>", add a comment
when the job fails again, close the issue when it works again. A run that is already mentioned in the newest issue is never reported twice, also when that issue was closed by hand.

Nothing here touches the dataset or Blizzard, and a message holds only the job's name, the time and a link to the run. Needs GITHUB_TOKEN (permissions: actions read, issues write)
and GITHUB_REPOSITORY, both given by GitHub Actions.

    python tools/forever_alert_sweep.py              # open, comment, close
    python tools/forever_alert_sweep.py --dry-run    # only say what it would do
"""
import argparse
import json
import os
import sys
import urllib.request

# workflow file, its name: every job that tools/forever_clock.py or the fetch starts
WATCHED = (
    ("forever_derive.yml", "Forever derive"),
    ("forever_compact.yml", "Forever compact"),
    ("forever_tables.yml", "Forever tables"),
    ("forever_daily.yml", "Forever daily tables"),
    ("forever_forecast.yml", "Forever forecasts"),
)
BAD = ("failure", "timed_out", "startup_failure")
BOT = "github-actions[bot]"


def newest_verdict(runs):
    """The newest finished run that says something; cancelled and skipped runs do not."""
    done = [r for r in runs if r.get("conclusion") == "success" or r.get("conclusion") in BAD]
    return max(done, key=lambda r: r["created_at"], default=None)


def sweep(api, dry=False):
    """One line per job. (lines, 1 if a job could not be checked else 0)"""
    lines, code = [], 0
    issues = [i for i in api.call("issues?state=all&sort=created&direction=desc&per_page=100") if "pull_request" not in i and (i.get("user") or {}).get("login") == BOT]
    for wf, name in WATCHED:
        try:
            run = newest_verdict(api.call(f"actions/workflows/{wf}/runs?branch=main&status=completed&per_page=20")["workflow_runs"])
            if run is None:
                lines.append(f"{name}: no finished run yet")
                continue
            title, url, when = f"Forever job failed: {name}", run["html_url"], run["created_at"]
            mine = [i for i in issues if i["title"] == title]
            opened = next((i for i in mine if i["state"] == "open"), None)
            if run["conclusion"] == "success":
                if opened is None:
                    lines.append(f"{name}: fine")
                    continue
                if not dry:
                    api.call(f"issues/{opened['number']}/comments", {"body": f"Recovered: '{name}' succeeded again (run started {when}). {url}"})
                    api.call(f"issues/{opened['number']}", {"state": "closed"}, "PATCH")
                lines.append(f"{name}: works again, issue closed")
                continue
            if mine:
                newest = max(mine, key=lambda i: i["number"])
                said = [newest.get("body") or ""] + [c.get("body") or "" for c in api.call(f"issues/{newest['number']}/comments?per_page=100")]
                if any(url in s for s in said):
                    lines.append(f"{name}: FAILED, already reported")
                    continue
            body = (f"'{name}' ended with **{run['conclusion']}** (run started {when}).\n\nRun and its log: {url}\n\n"
                    "What to do: open the run, read the failing step's last lines (or the report in the run's summary), and send them over. "
                    f"This issue closes by itself the next time '{name}' succeeds.")
            if not dry:
                if opened is not None:
                    api.call(f"issues/{opened['number']}/comments", {"body": body})
                else:
                    api.call("issues", {"title": title, "body": body})
            lines.append(f"{name}: FAILED, {'comment added' if opened is not None else 'issue opened'}")
        except Exception as e:                                     # one job that cannot be checked must not hide the others
            code = 1
            lines.append(f"{name}: could not be checked ({type(e).__name__}: {e})")
    return lines, code


class GitHub:
    def __init__(self, repo, token, opener=urllib.request.urlopen):
        self.base, self.token, self.open = f"https://api.github.com/repos/{repo}", token, opener

    def call(self, path, body=None, method=None):
        req = urllib.request.Request(f"{self.base}/{path}", data=None if body is None else json.dumps(body).encode(), method=method or ("GET" if body is None else "POST"),
                                     headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "forever-clock"})
        with self.open(req, timeout=30) as r:
            data = r.read()
        return json.loads(data) if data else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", dest="dry")
    args = ap.parse_args(argv)
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not repo or not token:
        print("forever_alert_sweep needs GITHUB_REPOSITORY and GITHUB_TOKEN.")
        return 1
    lines, code = sweep(GitHub(repo, token), args.dry)
    print("\n".join(lines) + ("\n(dry run: nothing was changed)" if args.dry else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
