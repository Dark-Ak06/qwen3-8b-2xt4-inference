from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.gpu_monitor import summarize


class GpuSummaryTests(unittest.TestCase):
    def test_short_organizer_batch_does_not_include_idle_or_next_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run.json"
            timing = root / "scenario_timing.json"
            samples = root / "gpu_util.csv"
            run.write_text(json.dumps({"windows_s": {"S2": 600, "S4": 120}, "records": {}}), encoding="utf-8")
            timing.write_text(json.dumps({
                "S2": {"start_ts": 100, "end_ts": 130},
                "S4": {"start_ts": 135, "end_ts": 260},
            }), encoding="utf-8")
            samples.write_text(
                "timestamp_unix,gpu_index,utilization_gpu_pct\n"
                "99,0,100\n100,0,30\n129,0,50\n130,0,100\n134,0,100\n"
                "135,0,60\n254,0,60\n255,0,0\n",
                encoding="utf-8",
            )
            report = io.StringIO()
            with redirect_stdout(report):
                summarize(samples, run, timing)

        self.assertEqual(report.getvalue().splitlines()[1:], [
            "S2\t0\t40.00%\t2\tBELOW 50%",
            "S4\t0\t60.00%\t2\t",
        ])
