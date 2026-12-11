import unittest

from triton_dynamic_batching_validator.errors import CapacityExceeded
from triton_dynamic_batching_validator.limits import Limits
from triton_dynamic_batching_validator.models import RequestSpec
from triton_dynamic_batching_validator.scenarios import run_all_scenarios
from triton_dynamic_batching_validator.server import DynamicBatchingServer


class ChaosScenarioTests(unittest.TestCase):
    def test_all_scripted_scenarios_pass(self):
        checks = run_all_scenarios()
        failed = [check for check in checks if not check.ok]
        self.assertEqual(
            failed,
            [],
            msg="\n".join(
                f"{check.name}: {check.summary} {check.details}"
                for check in failed
            ),
        )
        self.assertEqual(len(checks), 6)

    def test_queue_and_cancellation_caps_are_enforced(self):
        server = DynamicBatchingServer(Limits.tiny())
        handles = []
        for index in range(4):
            handles.append(server.submit(RequestSpec(request_id=f"queued-{index}")))
        with self.assertRaises(CapacityExceeded):
            server.submit(RequestSpec(request_id="queue-overflow"))
        self.assertEqual(server.queue.usage().entries, 4)

        for handle in handles:
            self.assertTrue(server.cancel(handle))
        self.assertEqual(len(server.cancellations), 4)

        replacement_handles = []
        for index in range(4):
            replacement_handles.append(
                server.submit(RequestSpec(request_id=f"replacement-{index}"))
            )
        with self.assertRaises(CapacityExceeded):
            server.cancel(replacement_handles[0])
        self.assertEqual(len(server.cancellations), 4)
        self.assertTrue(server.memory_within_limits())


if __name__ == "__main__":
    unittest.main()
