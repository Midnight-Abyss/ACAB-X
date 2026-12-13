import unittest

from benchmarks.remote_job import create_remote_benchmark_job


class RemoteBenchmarkJobTests(unittest.TestCase):
    def test_remote_job_pins_image_and_workload_and_bounds_execution(self):
        job = create_remote_benchmark_job(
            provider="modal",
            image_digest="a" * 64,
            workload=b"benchmark-manifest-v1",
            command=["python", "benchmarks/profile_engine.py"],
            timeout_seconds=600,
            output_prefix="kestrel/benchmarks/run-001",
        )
        self.assertEqual(job["image_digest"], "a" * 64)
        self.assertEqual(len(job["workload_digest"]), 64)
        self.assertEqual(job["timeout_seconds"], 600)
        self.assertEqual(job["command"][0], "python")

    def test_remote_job_rejects_unsafe_or_unbounded_configuration(self):
        cases = [
            {"provider": "unknown"},
            {"image_digest": "latest"},
            {"workload": b""},
            {"command": []},
            {"timeout_seconds": 0},
            {"timeout_seconds": 7201},
            {"output_prefix": "../escape"},
        ]
        base = {
            "provider": "runpod",
            "image_digest": "b" * 64,
            "workload": b"manifest",
            "command": ["python", "bench.py"],
            "timeout_seconds": 300,
            "output_prefix": "kestrel/output",
        }
        for changes in cases:
            values = {**base, **changes}
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    create_remote_benchmark_job(**values)


if __name__ == "__main__":
    unittest.main()
