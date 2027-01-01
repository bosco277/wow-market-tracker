"""The failure alert workflow (v0.7.72): it watches the real Forever jobs by their exact names, can open / comment on / close issues, and its copy in tools/ matches."""
import glob
import os
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WF = os.path.join(ROOT, ".github", "workflows")


class TestAlert(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(WF, "forever_alert.yml")) as fh:
            self.wf = yaml.safe_load(fh)
        self.on = self.wf.get(True) or self.wf.get("on")
        self.names = {}
        for f in glob.glob(os.path.join(WF, "*.yml")):
            with open(f) as fh:
                self.names[yaml.safe_load(fh)["name"]] = os.path.basename(f)

    def test_every_watched_name_is_a_real_workflow(self):
        for w in self.on["workflow_run"]["workflows"]:
            self.assertIn(w, self.names, f"{w!r} is not a workflow name: a typo would silently never alert")

    def test_the_jobs_that_feed_the_app_are_watched(self):
        watched = set(self.on["workflow_run"]["workflows"])
        for w in ("Forever Auction Extractor", "Forever derive", "Forever daily tables", "Forever compact", "Forever tables"):
            self.assertIn(w, watched)

    def test_it_can_manage_issues_and_runs_on_failure_and_success(self):
        self.assertEqual(self.wf["permissions"]["issues"], "write")
        cond = self.wf["jobs"]["alert"]["if"]
        for c in ("'failure'", "'timed_out'", "'success'"):
            self.assertIn(c, cond)
        script = self.wf["jobs"]["alert"]["steps"][0]["run"]
        for verb in ("gh issue create", "gh issue comment", "gh issue close"):
            self.assertIn(verb, script)

    def test_the_copy_in_tools_matches(self):
        with open(os.path.join(WF, "forever_alert.yml")) as a, open(os.path.join(ROOT, "tools", "forever_alert.yml")) as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main()
