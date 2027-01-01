"""The retail jobs share one switch (repository variable RETAIL_JOBS = off), and Forever keeps running when they are off."""
import os
import unittest

import yaml

WF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "workflows")


def load(name):
    with open(os.path.join(WF, name), encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return d, d.get("on", d.get(True))


class TestRetailSwitch(unittest.TestCase):
    def test_the_switch_covers_every_automatic_retail_job(self):
        for name, job in (("extract.yml", "extract-data"), ("compact.yml", "compact-data"), ("daily_chain.yml", "chain")):
            self.assertIn("vars.RETAIL_JOBS != 'off'", load(name)[0]["jobs"][job]["if"], name)

    def test_compaction_and_the_chain_can_still_be_run_by_hand(self):
        for name, job in (("compact.yml", "compact-data"), ("daily_chain.yml", "chain")):
            d, on = load(name)
            self.assertEqual(on["workflow_dispatch"]["inputs"]["force"]["default"], "no")          # the Cloudflare Worker does not send it
            self.assertIn("inputs.force == 'yes'", d["jobs"][job]["if"])

    def test_forevers_clock_runs_whether_retail_is_on_or_off(self):
        d, _ = load("extract.yml")
        self.assertNotIn("if", d["jobs"]["clock"])
        self.assertNotIn("needs", d["jobs"]["clock"])
        fetch, on = load("forever_fetch.yml")
        self.assertEqual(on["workflow_run"]["workflows"], [d["name"]])
        self.assertNotIn("RETAIL", fetch["jobs"]["extract-data"]["if"])

    def test_no_forever_job_looks_at_the_retail_switch(self):
        for name in os.listdir(WF):
            if name.startswith("forever_"):
                with open(os.path.join(WF, name), encoding="utf-8") as f:
                    self.assertNotIn("RETAIL_JOBS", f.read(), name)


if __name__ == "__main__":
    unittest.main()
