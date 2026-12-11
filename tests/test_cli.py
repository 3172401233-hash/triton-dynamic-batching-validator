import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "triton_dynamic_batching_validator", *args],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )

    def test_full_validation_json(self):
        result = self.run_cli("--jobs", "64")
        self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["checks"]), 7)
        self.assertTrue(report["metrics"]["benchmark"]["ok"])

    def test_benchmark_only_json(self):
        result = self.run_cli("--benchmark", "--jobs", "64")
        self.assertEqual(result.returncode, 0, msg=result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"])
        self.assertGreaterEqual(report["throughput_ratio"], 0.75)


if __name__ == "__main__":
    unittest.main()
