import unittest

from benchmarks.reproducibility import measure_repeated, runtime_metadata


class BenchmarkReproducibilityTests(unittest.TestCase):
    def test_measure_repeated_reports_bounded_statistics(self):
        calls = []
        result = measure_repeated(lambda: calls.append(1), warmup=2, repeats=5)
        self.assertEqual(len(calls), 7)
        self.assertEqual(result["samples"], 5)
        self.assertLessEqual(
            result["min_seconds"],
            result["median_seconds"],
        )
        self.assertLessEqual(
            result["median_seconds"],
            result["max_seconds"],
        )
        self.assertGreaterEqual(result["stdev_seconds"], 0)

    def test_measure_repeated_rejects_invalid_sample_configuration(self):
        invalid = [
            {"warmup": -1},
            {"warmup": 101},
            {"warmup": True},
            {"repeats": 1},
            {"repeats": 1001},
            {"repeats": True},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                measure_repeated(lambda: None, **kwargs)

    def test_measure_repeated_runs_hooks_around_each_measured_sample(self):
        events = []
        measure_repeated(
            lambda: events.append("run"),
            warmup=1,
            repeats=2,
            before_sample=lambda: events.append("before"),
            after_sample=lambda: events.append("after"),
        )
        self.assertEqual(
            events,
            ["run", "before", "run", "after", "before", "run", "after"],
        )

    def test_runtime_metadata_is_explicit_without_torch(self):
        metadata = runtime_metadata()
        self.assertTrue(metadata["python"])
        self.assertTrue(metadata["platform"])
        self.assertTrue(metadata["machine"])
        self.assertIsNone(metadata["torch"])


if __name__ == "__main__":
    unittest.main()
