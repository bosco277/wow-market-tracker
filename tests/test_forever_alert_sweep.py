"""tools/forever_alert_sweep.py (v0.7.78): a job started by another job is watched too, and nothing is reported twice."""
import json
import os
import sys
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import forever_alert_sweep as S
import forever_clock as C

NAME = "Forever derive"
TITLE = "Forever job failed: Forever derive"


def run(n, conclusion):
    return dict(created_at=f"2027-01-01T{n:02d}:00:00Z", conclusion=conclusion, html_url=f"https://example.test/runs/{n}/")


class Api:
    """GitHub in memory: runs of the derive, and issues that really open, close and collect comments."""
    def __init__(self, runs=(), broken=()):
        self.runs, self.issues, self.comments, self.writes, self.broken = list(runs), [], {}, [], broken

    def call(self, path, body=None, method=None):
        if body is not None:
            self.writes.append((path, body))
        if path.startswith("actions/workflows/"):
            wf = path.split("/")[2]
            if wf in self.broken:
                raise OSError("no answer")
            return {"workflow_runs": self.runs if wf == "forever_derive.yml" else []}
        if path.startswith("issues?"):
            return json.loads(json.dumps(self.issues))
        if path == "issues":
            n = len(self.issues) + 1
            self.issues.insert(0, dict(number=n, title=body["title"], body=body["body"], state="open", user={"login": S.BOT}))
            return {}
        n = int(path.split("/")[1].split("?")[0])
        if "/comments" in path:
            if body is None:
                return self.comments.get(n, [])
            self.comments.setdefault(n, []).append(body)
            return {}
        next(i for i in self.issues if i["number"] == n).update(body)
        return {}


class TestSweep(unittest.TestCase):
    def test_a_failure_opens_one_issue_then_comments_then_closes(self):
        api = Api([run(1, "success"), run(2, "failure")])
        self.assertIn(f"{NAME}: FAILED, issue opened", S.sweep(api)[0])
        self.assertEqual([(i["title"], i["state"]) for i in api.issues], [(TITLE, "open")])
        self.assertIn("runs/2/", api.issues[0]["body"])
        n = len(api.writes)
        self.assertIn(f"{NAME}: FAILED, already reported", S.sweep(api)[0])          # half an hour later, the same run
        self.assertEqual(len(api.writes), n)
        api.runs.append(run(3, "timed_out"))
        self.assertIn(f"{NAME}: FAILED, comment added", S.sweep(api)[0])
        self.assertIn(f"{NAME}: FAILED, already reported", S.sweep(api)[0])          # found in the comment
        self.assertEqual((len(api.issues), len(api.comments[1])), (1, 1))
        api.runs.append(run(4, "success"))
        self.assertIn(f"{NAME}: works again, issue closed", S.sweep(api)[0])
        self.assertEqual(api.issues[0]["state"], "closed")
        n = len(api.writes)
        self.assertIn(f"{NAME}: fine", S.sweep(api)[0])
        self.assertEqual(len(api.writes), n)

    def test_an_issue_closed_by_hand_stays_closed_until_a_new_failure(self):
        api = Api([run(2, "failure")])
        S.sweep(api)
        api.issues[0]["state"] = "closed"
        S.sweep(api)
        self.assertEqual(len(api.issues), 1)
        api.runs.append(run(3, "failure"))
        S.sweep(api)
        self.assertEqual([i["state"] for i in api.issues], ["open", "closed"])

    def test_cancelled_and_skipped_runs_say_nothing(self):
        api = Api([run(2, "failure"), run(3, "cancelled"), run(4, "skipped")])
        self.assertIn(f"{NAME}: FAILED, issue opened", S.sweep(api)[0])
        self.assertEqual(S.sweep(Api([run(3, "cancelled")]))[0][0], f"{NAME}: no finished run yet")

    def test_other_peoples_issues_and_pull_requests_are_left_alone(self):
        api = Api([run(2, "success")])
        api.issues = [dict(number=8, title=TITLE, body="", state="open", user={"login": "someone"}),
                      dict(number=9, title=TITLE, body="", state="open", user={"login": S.BOT}, pull_request={})]
        self.assertIn(f"{NAME}: fine", S.sweep(api)[0])
        self.assertEqual(api.writes, [])

    def test_a_dry_run_changes_nothing(self):
        api = Api([run(2, "failure")])
        self.assertIn(f"{NAME}: FAILED, issue opened", S.sweep(api, dry=True)[0])
        self.assertEqual(api.writes, [])

    def test_one_job_that_cannot_be_checked_does_not_hide_the_others(self):
        api = Api([run(2, "failure")], broken=("forever_compact.yml",))
        lines, code = S.sweep(api)
        self.assertEqual((code, len(lines), len(api.issues)), (1, len(S.WATCHED), 1))


class TestCoverage(unittest.TestCase):
    def load(self, name):
        with open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8") as f:
            return yaml.safe_load(f)

    def test_every_job_started_by_the_clock_or_the_fetch_is_watched_by_its_right_name(self):
        watched = dict(S.WATCHED)
        for wf in [j[0] for j in C.JOBS] + ["forever_derive.yml"]:
            self.assertIn(wf, watched)
        for wf, name in S.WATCHED:
            self.assertEqual(self.load(wf)["name"], name)

    def test_the_clock_job_runs_the_sweep_even_when_the_clock_step_failed(self):
        job = self.load("extract.yml")["jobs"]["clock"]
        step = next(s for s in job["steps"] if "forever_alert_sweep.py" in s.get("run", ""))
        self.assertEqual(step["if"], "${{ always() }}")
        self.assertIn("GITHUB_TOKEN", step["env"])
        self.assertEqual(job["permissions"], {"actions": "write", "contents": "read", "issues": "write"})


if __name__ == "__main__":
    unittest.main()
