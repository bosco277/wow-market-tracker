"""Forever's clock (v0.7.75): starts the daily Forever jobs on time.

GitHub's own timers start jobs hours late or not at all (the daily tables, set for 18:47 UTC, started between 22:00 and 02:00). The owner's Cloudflare Worker starts the workflow
"Hourly Auction Extractor" every 30 minutes, reliably, and that workflow runs this script each time. For each job below: once its time of day has passed, and if it has not been
started since then, start it with save = yes. So a missed or failed check is made up 30 minutes later, and a job never starts twice from here.

A job is only started while its own repository variable is yes, the same switch its GitHub timer uses. The GitHub timers stay as a backup; a repeat run stores only what changed.
Nothing here touches the dataset or Blizzard. Needs GITHUB_TOKEN (permission: actions write) and GITHUB_REPOSITORY, both given by GitHub Actions.

    python tools/forever_clock.py              # start what is due
    python tools/forever_clock.py --dry-run    # only say what is due
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

# workflow file, time or times of day (UTC), the repository variable that switches it on
JOBS = (
    ("forever_compact.yml", "06:30", "FOREVER_COMPACT_BUILD"),
    ("forever_tables.yml", "09:30", "FOREVER_TABLES_DAILY"),
    ("forever_daily.yml", "18:30", "FOREVER_DAILY_BUILD"),          # 1:30 PM Eastern: the previous Eastern day is complete by then
    ("forever_forecast.yml", "05:00,11:00,17:00,23:00", "FOREVER_FORECAST_BUILD"),       # midnight, 6, noon and 6 PM Eastern in winter (an hour later in summer)
)


def slot(now, hhmm):
    """The newest of the job's times that has passed today; its first time when none has."""
    ts = [now.replace(hour=int(x[:2]), minute=int(x[3:]), second=0, microsecond=0) for x in hhmm.split(",")]
    return max([t for t in ts if t <= now], default=ts[0])


def check(now, env, started_since, start):
    """One line per job. started_since(workflow, time) -> bool; start(workflow) starts it. (lines, 1 if anything failed else 0)"""
    lines, code = [], 0
    for wf, hhmm, var in JOBS:
        at = slot(now, hhmm)
        try:
            if env.get(var) != "yes":
                lines.append(f"{wf}: off ({var} is not yes)")
            elif now < at:
                lines.append(f"{wf}: not before {at:%H:%M} UTC")
            elif started_since(wf, at):
                lines.append(f"{wf}: already started since {at:%H:%M} UTC")
            else:
                start(wf)
                lines.append(f"{wf}: STARTED")
        except Exception as e:                                     # one job failing must not stop the others
            code = 1
            lines.append(f"{wf}: could not be checked or started ({type(e).__name__}: {e})")
    return lines, code


class GitHub:
    def __init__(self, repo, token, opener=urllib.request.urlopen):
        self.base, self.token, self.open = f"https://api.github.com/repos/{repo}/actions/workflows", token, opener

    def call(self, path, body=None):
        req = urllib.request.Request(f"{self.base}/{path}", data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST",
                                     headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "forever-clock"})
        with self.open(req, timeout=30) as r:
            data = r.read()
        return json.loads(data) if data else {}

    def started_since(self, wf, at):
        q = urllib.parse.urlencode({"branch": "main", "per_page": 1, "created": ">=" + at.strftime("%Y-%m-%dT%H:%M:%SZ")})
        return self.call(f"{wf}/runs?{q}")["total_count"] > 0

    def start(self, wf):
        self.call(f"{wf}/dispatches", {"ref": "main", "inputs": {"save": "yes"}})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", dest="dry")
    args = ap.parse_args(argv)
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not repo or not token:
        print("forever_clock needs GITHUB_REPOSITORY and GITHUB_TOKEN.")
        return 1
    gh, now = GitHub(repo, token), datetime.now(timezone.utc)
    lines, code = check(now, os.environ, gh.started_since, (lambda wf: None) if args.dry else gh.start)
    print(f"{now:%Y-%m-%d %H:%M} UTC" + (" (dry run: nothing is started)" if args.dry else ""))
    print("\n".join("  " + x for x in lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
