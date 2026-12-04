import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.experiment_history import quality_passes, update_history


class ExperimentHistoryTests(unittest.TestCase):
    def test_recovers_archive_and_directory_once_and_keeps_previous_sessions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            history = root / "comparison.csv"
            missing_reference = root / "empty.csv"
            attempt = "H6.1-20261204T090000Z-abcdef01"
            run = root / attempt
            run.mkdir()
            summary = {"attempt": attempt, "experiment": "H6.1", "mode": "quality-only",
                       "status": "complete", "quality": {"acc": 222 / 300, "n": 300}, "rows": []}
            members = {"diagnostic_summary.json": json.dumps(summary), "git_commit.txt": "commit-1\n"}
            for name, contents in members.items():
                (run / name).write_text(contents, encoding="utf-8")
            zipped = root / (attempt + " (1).zip")
            with ZipFile(zipped, "w") as archive:
                for name, contents in members.items():
                    archive.writestr(name, contents)
            sidecar = zipped.with_suffix(".zip.sha256")
            sidecar.write_text(hashlib.sha256(zipped.read_bytes()).hexdigest() + "\n", encoding="ascii")
            rows = update_history(history, [run, zipped], reference=missing_reference)
            self.assertEqual(len(rows), 1)
            self.assertEqual(quality_passes(rows, "H6.1", "commit-1"), 1)
            self.assertEqual(quality_passes(rows, "H6.1", "other-commit"), 0)
            self.assertEqual(update_history(history, [], reference=missing_reference), rows)
            sidecar.write_text("0" * 64 + "\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                update_history(history, [zipped], reference=missing_reference)
            self.assertEqual(update_history(history, [], reference=missing_reference), rows)
