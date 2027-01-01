import json
import os
import sys
import unittest
from datetime import datetime, timezone

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import forever_clock as C  # noqa: E402

ON = {var: "yes" for _, _, var in C.JOBS}


def at(h, m):
    return datetime(2027, 1, 1, h, m, 56, tzinfo=timezone.utc)


class World:
    """Remembers when each job was started."""
    def __init__(self):
        self.runs, self.now = [], None

    def started_since(self, wf, t):
        return any(w == wf and r >= t for w, r in self.runs)

    def start(self, wf):
        self.runs.append((wf, self.now))

    def tick(self, now, env=ON):
        self.now = now
        return C.check(now, env, self.started_since, self.start)


class TestClock(unittest.TestCase):
    def test_a_whole_day_of_half_hour_checks_starts_each_job_once_and_on_time(self):
        w = World()
        for h in range(24):
            for m in (0, 30):
                w.tick(at(h, m))
        self.assertEqual([(wf, f"{t:%H:%M}") for wf, t in w.runs], [("forever_forecast.yml", "05:00"), ("forever_compact.yml", "06:30"), ("forever_tables.yml", "09:30"),
                                                                             ("forever_forecast.yml", "11:00"), ("forever_forecast.yml", "17:00"), ("forever_daily.yml", "18:30"),
                                                                             ("forever_forecast.yml", "23:00")])

    def test_a_missed_check_is_made_up_by_the_next_one(self):
        w = World()
        w.tick(at(19, 0))
        self.assertIn(("forever_daily.yml", at(19, 0)), w.runs)

    def test_a_late_run_of_yesterdays_github_timer_does_not_count_as_today(self):
        w = World()
        w.runs.append(("forever_daily.yml", at(2, 4)))
        w.tick(at(18, 30))
        self.assertEqual(sum(wf == "forever_daily.yml" for wf, _ in w.runs), 2)

    def test_a_job_whose_switch_is_off_is_left_alone(self):
        w = World()
        w.tick(at(23, 0), {})
        self.assertEqual(w.runs, [])

    def test_one_failure_does_not_stop_the_others(self):
        started = []

        def since(wf, t):
            if wf == "forever_compact.yml":
                raise OSError("no answer")
            return False
        lines, code = C.check(at(23, 0), ON, since, started.append)
        self.assertEqual((started, code), (["forever_tables.yml", "forever_daily.yml", "forever_forecast.yml"], 1))

    def test_what_is_sent_to_github(self):
        sent = []

        class Reply:
            def __init__(self, b): self.b = b
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return self.b

        def opener(req, timeout):
            sent.append(req)
            return Reply(b"" if req.get_method() == "POST" else b'{"total_count": 0}')
        gh = C.GitHub("o/r", "T", opener)
        self.assertFalse(gh.started_since("forever_daily.yml", C.slot(at(18, 31), "18:30")))
        gh.start("forever_daily.yml")
        self.assertIn("created=%3E%3D2027-01-01T18%3A30%3A00Z", sent[0].full_url)
        self.assertEqual(json.loads(sent[1].data), {"ref": "main", "inputs": {"save": "yes"}})
        self.assertTrue(sent[1].full_url.endswith("/forever_daily.yml/dispatches"))


class TestWiring(unittest.TestCase):
    def wf(self, name):
        with open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8") as f:
            return yaml.safe_load(f)

    def test_the_clock_job_may_start_workflows_and_passes_every_switch(self):
        job = self.wf("extract.yml")["jobs"]["clock"]
        self.assertEqual(job["permissions"], {"actions": "write", "contents": "read", "issues": "write"})
        step = next(s for s in job["steps"] if "forever_clock.py" in s.get("run", ""))
        for _, _, var in C.JOBS:
            self.assertEqual(step["env"][var], "${{ vars.%s }}" % var)

    def test_every_job_exists_takes_save_and_uses_that_switch(self):
        for name, _, var in C.JOBS:
            d = self.wf(name)
            on = d.get("on", d.get(True))
            self.assertIn("save", on["workflow_dispatch"]["inputs"])
            self.assertEqual(on["workflow_dispatch"]["inputs"]["save"]["default"], "no")
            if "schedule" in on:                                  # a job with its own GitHub timer as well is switched by the same variable
                self.assertIn(var, next(iter(d["jobs"].values()))["if"])


if __name__ == "__main__":
    unittest.main()
