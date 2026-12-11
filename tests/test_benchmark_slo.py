import unittest

from triton_dynamic_batching_validator.benchmark import run_benchmark, run_workload
from triton_dynamic_batching_validator.limits import Limits


class BenchmarkSloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_benchmark(jobs=64, limits=Limits())

    def test_benchmark_reports_success(self):
        self.assertTrue(
            self.report["ok"],
            msg=str(self.report["slo"]) + str(self.report["resilient"]["violations"]),
        )

    def test_queue_p95_and_switch_limits(self):
        slo = self.report["slo"]
        self.assertLessEqual(
            slo["resilient_queue_p95_ms"], slo["queue_p95_limit_ms"]
        )
        self.assertLessEqual(slo["resilient_switch_max_ms"], slo["switch_limit_ms"])

    def test_throughput_ratio_meets_75_percent(self):
        self.assertGreaterEqual(
            self.report["throughput_ratio"],
            self.report["limits"]["throughput_ratio_limit"],
        )

    def test_memory_and_invariants_hold(self):
        self.assertTrue(self.report["slo"]["memory_limits_ok"])
        self.assertTrue(self.report["slo"]["invariants_ok"])
        self.assertEqual(self.report["resilient"]["violations"], [])
        self.assertEqual(self.report["baseline"]["violations"], [])

    def test_chaos_exercises_restart_replay_and_reuse(self):
        resilient = self.report["resilient"]
        self.assertGreaterEqual(resilient["backend_restarts"], 1)
        self.assertGreaterEqual(resilient["batch_replays_cached"], 1)
        self.assertGreaterEqual(resilient["mixed_version_attempts_rejected"], 1)
        self.assertGreaterEqual(resilient["timeout_requests"], 1)

    def test_baseline_all_requests_succeed(self):
        baseline = run_workload(jobs=32, chaos=False)
        self.assertEqual(baseline["successful_primary"], 32)
        self.assertTrue(baseline["invariants_ok"])

    def test_metrics_are_deterministic(self):
        first = run_benchmark(jobs=32)
        second = run_benchmark(jobs=32)
        self.assertEqual(first["throughput_ratio"], second["throughput_ratio"])
        self.assertEqual(
            first["resilient"]["queue_wait_p95_ms"],
            second["resilient"]["queue_wait_p95_ms"],
        )


if __name__ == "__main__":
    unittest.main()
