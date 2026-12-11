import unittest

from triton_dynamic_batching_validator.benchmark import percentile
from triton_dynamic_batching_validator.errors import CapacityExceeded
from triton_dynamic_batching_validator.limits import BoundedQueue, BoundedRegistry, Limits
from triton_dynamic_batching_validator.models import InputConfig, ModelVersion


class DomainModelTests(unittest.TestCase):
    def test_input_config_key_is_exact_and_stable(self):
        first = InputConfig(name="default", dtype="fp32", shape=(1, 8))
        second = InputConfig(name="default", dtype="fp32", shape=(1, 8))
        changed_dtype = InputConfig(name="default", dtype="fp16", shape=(1, 8))
        changed_shape = InputConfig(name="default", dtype="fp32", shape=(1, 9))

        self.assertEqual(first.compatibility_key, second.compatibility_key)
        self.assertNotEqual(
            first.compatibility_key, changed_dtype.compatibility_key
        )
        self.assertNotEqual(
            first.compatibility_key, changed_shape.compatibility_key
        )
        self.assertEqual(len(first.fingerprint), 16)

    def test_invalid_input_config_rejected(self):
        with self.assertRaises(ValueError):
            InputConfig(shape=(1, 0))
        with self.assertRaises(ValueError):
            InputConfig(name="", dtype="fp32")

    def test_model_switch_cost_must_fit_slo(self):
        with self.assertRaises(ValueError):
            ModelVersion(
                model_name="m",
                version="v",
                supported_config_keys=("default|fp32|1,1",),
                switch_cost_ms=3001.0,
            )


class BoundedContainerTests(unittest.TestCase):
    def test_registry_enforcement_and_update(self):
        registry = BoundedRegistry("test", max_entries=2, max_bytes=1024)
        registry.put("a", b"a")
        registry.put("b", b"bb")
        with self.assertRaises(CapacityExceeded):
            registry.put("c", b"ccc")
        registry.put("a", b"aaaa")
        self.assertEqual(len(registry), 2)
        self.assertEqual(registry.get("a"), b"aaaa")
        usage = registry.usage()
        self.assertTrue(usage.within_limits)
        self.assertEqual(usage.entries, 2)

    def test_registry_single_record_byte_cap(self):
        registry = BoundedRegistry("test", max_entries=10, max_bytes=8)
        with self.assertRaises(CapacityExceeded):
            registry.put("big", b"0123456789")

    def test_queue_cap_reorder_and_remove(self):
        queue = BoundedQueue("queue", max_items=3, max_bytes=4096)
        queue.enqueue({"id": 1, "deadline": 3})
        queue.enqueue({"id": 2, "deadline": 1})
        queue.enqueue({"id": 3, "deadline": 2})
        with self.assertRaises(CapacityExceeded):
            queue.enqueue({"id": 4, "deadline": 4})
        queue.reorder(lambda item: item["deadline"])
        self.assertEqual([item["id"] for item in queue.items()], [2, 3, 1])
        self.assertTrue(queue.remove({"id": 2, "deadline": 1}))
        self.assertEqual(len(queue), 2)
        removed = queue.remove_if(lambda item: item["id"] == 3)
        self.assertEqual([item["id"] for item in removed], [3])
        self.assertEqual([item["id"] for item in queue.items()], [1])

    def test_tiny_limits_are_positive_hard_caps(self):
        limits = Limits.tiny()
        self.assertLessEqual(limits.max_queue_requests, 4)
        self.assertLessEqual(limits.max_response_mappings, 8)
        self.assertEqual(limits.queue_p95_limit_ms, 25.0)
        self.assertEqual(limits.switch_limit_ms, 3000.0)
        self.assertEqual(limits.throughput_ratio_limit, 0.75)


class PercentileTests(unittest.TestCase):
    def test_percentile_interpolation(self):
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([10], 95), 10)
        self.assertAlmostEqual(percentile([0, 10], 95), 9.5)
        self.assertLessEqual(percentile(list(range(100)), 95), 95.0)


if __name__ == "__main__":
    unittest.main()
